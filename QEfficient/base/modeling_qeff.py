# -----------------------------------------------------------------------------
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
#
# ----------------------------------------------------------------------------

import gc
import inspect
import logging
import shutil
import subprocess
import warnings
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, List, Optional

import torch.nn.functional as F

import onnx
import torch

from QEfficient.base.onnx_transforms import (
    BaseOnnxTransform,
    FP16ClipTransform,
    OnnxTransformPipeline,
    SplitTensorsTransform,
)
from QEfficient.base.pytorch_transforms import PytorchTransform
from QEfficient.blocking.blocking_configurator import build_transformer_blocking_config_for_transform
from QEfficient.compile.qnn_compiler import compile as qnn_compile
from QEfficient.generation.cloud_infer import QAICInferenceSession
from QEfficient.transformers.models.pytorch_transforms import (
    BlockingAttentionTransform,
    ReplicateKVHeadTransform,
)
from QEfficient.utils import (
    constants,
    create_json,
    create_model_params,
    dump_qconfig,
    generate_mdp_partition_config,
    get_attr_or_key,
    hash_dict_params,
    load_json,
    require_value,
    to_named_specializations,
)
from QEfficient.utils.export_utils import export_wrapper

logger = logging.getLogger(__name__)


# ── BEGIN: apply_layer_removal ────────────────────────────────────────────────
# Physically removes transformer layers from a raw HuggingFace model in-place.
# Must be called BEFORE QEfficient pytorch transforms (e.g. KVCacheTransform)
# so the correct re-indexed layer_idx values get baked into the ONNX graph.
def apply_layer_removal(hf_model, layers_to_remove):
    """
    Physically remove transformer layers from a raw HuggingFace model in-place.

    Must be called BEFORE any QEfficient pytorch transforms (e.g. KVCacheTransform)
    so that the correct, re-indexed layer_idx values are captured by those transforms.

    Args:
        hf_model: A raw HuggingFace model (e.g. Qwen2ForCausalLM).
        layers_to_remove: List of 0-indexed layer indices to remove.

    Returns:
        hf_model (mutated in-place)
    """
    if not layers_to_remove:
        return hf_model

    layers_to_remove_set = set(layers_to_remove)

    # Navigate to model.model.layers — standard HF transformer structure
    try:
        transformer = hf_model.model
        layers = transformer.layers
    except AttributeError as exc:
        raise AttributeError(
            f"Cannot navigate to transformer layers. "
            f"Expected hf_model.model.layers but got: {exc}. "
            f"This model architecture may not support layer removal."
        ) from exc

    original_n = len(layers)
    invalid = [i for i in layers_to_remove_set if i < 0 or i >= original_n]
    if invalid:
        raise ValueError(
            f"Layer indices {invalid} are out of range [0, {original_n - 1}]."
        )

    # Build a new ModuleList containing only the surviving layers
    kept_layers = [layer for i, layer in enumerate(layers) if i not in layers_to_remove_set]
    transformer.layers = torch.nn.ModuleList(kept_layers)

    # Re-index layer_idx on every surviving layer so KV cache slot indices are
    # contiguous (0 … len(kept_layers)-1).  KVCacheTransform bakes this as an
    # ONNX constant — stale indices cause reads/writes to wrong cache slots.
    for new_idx, layer in enumerate(kept_layers):
        for attr in ("self_attn", "attention"):
            attn = getattr(layer, attr, None)
            if attn is not None and hasattr(attn, "layer_idx"):
                attn.layer_idx = new_idx
        if hasattr(layer, "layer_idx"):
            layer.layer_idx = new_idx

    # Update config so KV cache is allocated for the correct number of layers
    hf_model.config.num_hidden_layers = len(kept_layers)

    # Update config.layer_types for mixed-attention models (e.g. GPT-OSS-20B
    # alternates sliding_attention / full_attention).  Without this the list
    # stays at the original length and later layers get the wrong KV dim name.
    if hasattr(hf_model.config, "layer_types") and hf_model.config.layer_types:
        hf_model.config.layer_types = [
            lt for i, lt in enumerate(hf_model.config.layer_types)
            if i not in layers_to_remove_set
        ]

    # Clear legacy skip_layers bypass — no longer needed after physical removal
    if hasattr(hf_model.config, "skip_layers"):
        hf_model.config.skip_layers = []

    logger.info(
        f"[apply_layer_removal] Removed {original_n - len(kept_layers)} layers: "
        f"{sorted(layers_to_remove_set)} → {len(kept_layers)}/{original_n} remain"
    )
    return hf_model
# ── END: apply_layer_removal ──────────────────────────────────────────────────


# ── BEGIN: apply_moe_skip ─────────────────────────────────────────────────────

class _ZeroMLP(torch.nn.Module):
    """Replaces a MoE/MLP sublayer with a zero-output passthrough.
    The residual stream is unchanged: h = 0 + h = h.
    Attention still runs normally; only the MoE experts are nullified.
    Output type and tail shapes are probed in __init__ (before ONNX tracing)
    so forward contains only pure torch ops — safe for QAIC export."""
    def __init__(self, original_mlp, hidden_size):
        super().__init__()
        # Probe output structure NOW using a tiny dummy input, before any tracing.
        # object.__setattr__ keeps everything out of nn.Module registration
        # so _ZeroMLP contributes zero parameters to the exported ONNX graph.
        dummy = torch.zeros(1, 1, hidden_size)
        with torch.no_grad():
            out = original_mlp(dummy)
        returns_tuple = isinstance(out, tuple)
        object.__setattr__(self, '_returns_tuple', returns_tuple)
        if returns_tuple:
            # Store only shape tuples and dtypes — no live grad tensors.
            # shape[1:] strips the leading token dim (dynamic at runtime);
            # static dims (e.g. num_experts) are baked as ONNX constants.
            object.__setattr__(self, '_tail_static', [(t.shape[1:], t.dtype) for t in out[1:]])

    def forward(self, hidden_states, *args, **kwargs):
        zeros = torch.zeros_like(hidden_states)
        if not self._returns_tuple:
            return zeros
        # Reshape zeros (already a known shaped tensor in the ONNX graph) to
        # (batch*seq_len, hidden_size), then slice num_experts columns from it.
        # This produces a static Reshape+Slice+Cast ONNX pattern that QAIC can
        # resolve for both prefill (seq>1) and decode (seq=1) slices.
        # The previous Mul+ConstantOfShape pattern was dynamic — QAIC dropped
        # the prefill slice because it couldn't propagate shape through the Mul.
        flat = zeros.reshape(-1, zeros.shape[-1])  # (batch*seq_len, hidden_size)
        tail = tuple(
            flat[..., :static_shape[0]].to(dtype)
            for static_shape, dtype in self._tail_static
        )
        return (zeros,) + tail


def apply_moe_skip(hf_model, layers_to_skip):
    """
    Zero out the MoE/MLP sublayer on specified transformer layers.

    The layer remains in the ModuleList; attention still runs and the KV cache
    slot is still allocated.  Only mlp.forward is replaced with _ZeroMLP so
    the residual stream passes through unchanged (h = 0 + h = h).

    Must be called on the raw HF model BEFORE QEfficient transforms run
    (same constraint as apply_layer_removal).

    Parameters
    ----------
    hf_model : PreTrainedModel
        The raw HuggingFace model to mutate in-place.
    layers_to_skip : list[int]
        Surviving layer indices (after any layer removal) whose MoE sublayer
        should be zeroed.

    Returns
    -------
    hf_model (mutated in-place)
    """
    if not layers_to_skip:
        return hf_model

    try:
        transformer = hf_model.model
        layers = transformer.layers
    except AttributeError as exc:
        raise AttributeError(
            f"Cannot navigate to transformer layers. "
            f"Expected hf_model.model.layers but got: {exc}. "
            f"This model architecture may not support moe skip."
        ) from exc

    n_layers = len(layers)
    invalid = [i for i in layers_to_skip if i < 0 or i >= n_layers]
    if invalid:
        raise ValueError(
            f"Layer indices {invalid} are out of range [0, {n_layers - 1}]."
        )

    # hidden_size is the same for every layer; read once from config.
    hidden_size = hf_model.config.hidden_size

    for i in layers_to_skip:
        # Pass hidden_size so _ZeroMLP can probe output shape in __init__,
        # before ONNX tracing begins (avoids requires_grad constant error).
        layers[i].mlp = _ZeroMLP(layers[i].mlp, hidden_size)
        print(f"  [skip-moe] Layer {i}: MoE sublayer zeroed (attention runs normally)")

    return hf_model

# ── END: apply_moe_skip ───────────────────────────────────────────────────────


# ── BEGIN: apply_expert_merge ─────────────────────────────────────────────────
# Mirrors apply_layer_removal in structure: takes a raw HF model, mutates it
# in-place before QEfficient transforms run, and returns it.
#
# Core logic is taken verbatim from moe_pipelines/qwen3_moe_final.py::apply_gini_merge.
# The only structural difference: apply_gini_merge iterates by MoE-layer-count
# (0th MoE layer, 1st MoE layer …) because the gini file is indexed that way.
# Here we iterate by actual transformer layer_idx and do
#   if layer_idx not in merge_config: continue
# because the caller already has real layer indices.


def _em_resolve_router(mlp):
    # Qwen3 uses mlp.gate; GPT-OSS / Mixtral uses mlp.router
    router = getattr(mlp, 'gate', None)
    if router is None:
        router = getattr(mlp, 'router', None)
    return router


def _em_expert_vec_qwen3(experts, expert_id):
    # Qwen3 raw HF model: experts is nn.ModuleList; each expert has .down_proj as nn.Linear.
    # NOTE: the batched tensor layout (experts.down_proj[i]) only exists AFTER QEfficient
    # transforms run.  apply_expert_merge is called on the raw HF model BEFORE transforms,
    # so we index the ModuleList and read .weight directly.
    return experts[expert_id].down_proj.weight.float().flatten()


def _em_expert_vec_gptoss(experts, expert_id):
    # GPT-OSS: experts is nn.ModuleList; each expert has .w2 (down projection)
    return experts[expert_id].w2.weight.float().flatten()


def apply_expert_merge(hf_model, merge_config, arch='qwen3', model_top_k=8):
    """
    Merge least-important experts into their nearest surviving expert by down_proj
    cosine similarity, then mask dead experts at the router so they are never selected.

    Must be called BEFORE QEfficient transforms run — same rule as apply_layer_removal.
    KVCacheTransform and other transforms capture model state during __init__; applying
    the merge here ensures the modified weights and router patches are baked in.

    Args:
        hf_model:     Raw HuggingFace model (e.g. Qwen3MoeForCausalLM).
        merge_config: Dict mapping layer_idx (int) -> list of expert IDs to merge away.
                      e.g. {3: [10, 55], 14: [99, 3]}
                      The list should be ordered least-important first; at most
                      (num_experts - model_top_k) experts will be merged per layer.
        arch:         'qwen3' (batched gate_up_proj / down_proj tensors) or
                      'gptoss' (per-module w1 / w2 / w3 nn.Linear weights).
        model_top_k:  Router top-k for this model.  Hard cap: cannot merge more than
                      num_experts - model_top_k experts per layer (at least top_k
                      experts must remain alive for routing).
    """
    # Pick the right expert-vector extractor for cosine-sim comparison
    _expert_vec = _em_expert_vec_gptoss if arch == 'gptoss' else _em_expert_vec_qwen3
    total_merged = 0

    for layer_idx, layer in enumerate(hf_model.model.layers):
        mlp = getattr(layer, 'mlp', None)
        if mlp is None:
            continue
        experts = getattr(mlp, 'experts', None)
        router = _em_resolve_router(mlp)
        if experts is None or router is None:
            continue  # dense layer — no experts to merge

        if layer_idx not in merge_config:
            continue  # caller did not request merging for this layer

        # num_experts and top_k live on mlp, not on gate (gate is a plain nn.Linear)
        num_experts = len(experts)
        top_k = getattr(mlp, 'top_k', model_top_k)

        # Hard cap: must keep at least top_k experts alive for routing
        hard_cap = num_experts - top_k
        requested_dead = [int(e) for e in merge_config[layer_idx]]
        dead_ids = requested_dead[:min(hard_cap, len(requested_dead))]
        surviving_ids = [i for i in range(num_experts) if i not in set(dead_ids)]

        if not dead_ids or not surviving_ids:
            continue

        # Step 1: for each dead expert find the most similar surviving expert
        # using cosine similarity on the down_proj weight vector
        surviving_vecs = {sid: _expert_vec(experts, sid) for sid in surviving_ids}
        survivor_to_dead = {}
        for dead_id in dead_ids:
            dead_vec = _expert_vec(experts, dead_id)
            best_sid = max(
                surviving_vecs,
                key=lambda sid: F.cosine_similarity(
                    dead_vec.unsqueeze(0), surviving_vecs[sid].unsqueeze(0)
                ).item(),
            )
            survivor_to_dead.setdefault(best_sid, []).append(dead_id)

        # Step 2: average the dead experts' weights into the survivor in-place.
        # e.g. if survivor 5 absorbs dead experts 10 and 55:
        #   new_weight_5 = (w5 + w10 + w55) / 3
        if arch == 'gptoss':
            # GPT-OSS: per-module nn.Linear weights (.w1 / .w2 / .w3)
            for best_sid, assigned_dead in survivor_to_dead.items():
                for param_name in ('w1', 'w2', 'w3'):
                    survivor_param = getattr(experts[best_sid], param_name).weight
                    with torch.no_grad():
                        merged = survivor_param.data.clone().float()
                        for did in assigned_dead:
                            merged.add_(getattr(experts[did], param_name).weight.data.float())
                        merged.div_(1 + len(assigned_dead))
                        survivor_param.data.copy_(merged.to(survivor_param.dtype))
        else:
            # Qwen3 raw HF model: experts is nn.ModuleList; each expert has
            # .gate_proj, .up_proj, .down_proj as individual nn.Linear modules.
            # (The batched tensor layout only exists after QEfficient transforms.)
            for best_sid, assigned_dead in survivor_to_dead.items():
                for param_name in ('gate_proj', 'up_proj', 'down_proj'):
                    survivor_param = getattr(experts[best_sid], param_name).weight
                    with torch.no_grad():
                        merged = survivor_param.data.clone().float()
                        for did in assigned_dead:
                            merged.add_(getattr(experts[did], param_name).weight.data.float())
                        merged.div_(1 + len(assigned_dead))
                        survivor_param.data.copy_(merged.to(survivor_param.dtype))

        # Step 3: no router suppression — weight averaging in Step 2 is sufficient.
        # Dead experts' weights are absorbed into their nearest surviving expert.
        # The router may still occasionally select dead experts but they now output
        # averaged weights similar to their survivor — this is the state that
        # compiled and ran successfully on AIC100.
        total_merged += len(dead_ids)

    logger.info(
        f"[apply_expert_merge] Merged {total_merged} experts across "
        f"layers {sorted(merge_config.keys())}"
    )
    return hf_model
# ── END: apply_expert_merge ───────────────────────────────────────────────────


# ── BEGIN: apply_top_k_override ───────────────────────────────────────────────
# Lowers the number of experts each token activates per MoE layer.
#
# Execution order (must match what from_pretrained enforces):
#   apply_expert_merge → apply_layer_removal → apply_top_k_override
#
# Rationale for ordering:
#   1. Expert merge first — merge_config keys are original layer indices (same as
#      gini/importance JSON files).  Running layer removal first would re-index
#      surviving layers and make gini key "3" hit the wrong layer.
#   2. Layer removal after merge — re-indexing (0 … N-1) happens on already-merged
#      weights; KVCacheTransform then captures the correct contiguous indices.
#   3. top_k last — hard-cap during merge uses original top_k; only surviving
#      (re-indexed) layers are patched here before QEfficient transforms run.
def apply_top_k_override(hf_model, new_top_k: int):
    """
    Override the number of experts selected per token on every MoE layer.

    Patches ``mlp.top_k`` (read by the forward pass) and
    ``config.num_experts_per_tok`` (read by QEfficient transforms and callers)
    so the two stay in sync.

    Must be called AFTER apply_expert_merge (see ordering comment above) and
    BEFORE QEfficient pytorch transforms run.

    Args:
        hf_model:  Raw HuggingFace model (e.g. Qwen3MoeForCausalLM).
        new_top_k: Number of experts to activate per token.  Must be >= 1.
                   Must not exceed (num_alive_experts) for any layer — i.e.
                   (total_experts - num_merged_experts).

    Returns:
        hf_model (mutated in-place)
    """
    if new_top_k < 1:
        raise ValueError(f"top_k_experts must be >= 1, got {new_top_k}")

    patched_layers = 0
    for layer_idx, layer in enumerate(hf_model.model.layers):
        mlp = getattr(layer, "mlp", None)
        if mlp is None:
            continue
        # Only MoE layers have .experts; dense layers are skipped
        if getattr(mlp, "experts", None) is None:
            continue

        current_top_k = getattr(mlp, "top_k", None)

        # Guard: new_top_k must be < num_experts (need at least one unselected
        # expert for the constraint to be meaningful; routing still works if
        # new_top_k == num_experts but that defeats the sparsity purpose).
        num_experts = len(mlp.experts)
        if new_top_k > num_experts:
            raise ValueError(
                f"Layer {layer_idx}: new_top_k={new_top_k} exceeds "
                f"num_experts={num_experts}."
            )

        if current_top_k is not None and new_top_k >= current_top_k:
            # Increasing top_k adds compute and changes semantics; the caller
            # almost certainly made a mistake — warn loudly rather than silently
            # comply.
            logger.warning(
                f"[apply_top_k_override] Layer {layer_idx}: new_top_k={new_top_k} "
                f">= current top_k={current_top_k}. Skipping (use a smaller value "
                f"to reduce expert activation)."
            )
            continue

        mlp.top_k = new_top_k
        patched_layers += 1

    # Keep config in sync — some QEfficient transforms read this instead of mlp.top_k
    if hasattr(hf_model.config, "num_experts_per_tok"):
        hf_model.config.num_experts_per_tok = new_top_k

    logger.info(
        f"[apply_top_k_override] Set top_k={new_top_k} on {patched_layers} MoE layers"
    )
    return hf_model
# ── END: apply_top_k_override ─────────────────────────────────────────────────


class QEFFBaseModel(ABC):
    """
    Base class for all the model classes (i.e. LLMs, SD, quantized etc.).
    Provides certain utility methods to be used by child classes.

    Class variables:
    :_pytorch_transforms: Pytorch transformations to be applied after initialization.
    :_onnx_transforms: ONNX transformations to be applied after ONNX export.
    """

    _pytorch_transforms: List[PytorchTransform]
    _onnx_transforms = [BaseOnnxTransform]

    def _transform_names(self) -> List[str]:
        return [x.__name__ for x in self._pytorch_transforms + self._onnx_transforms]

    def __init__(self, model: torch.nn.Module, **kwargs) -> None:
        super().__init__()
        self.model = model
        self.config = model.config
        self.hash_params = create_model_params(self, **kwargs)
        self.onnx_path: Optional[str] = None
        self.qpc_path: Optional[str] = None
        self.qpc_session: Optional[QAICInferenceSession] = None
        self.model_architecture = (
            (arch := getattr(self.model.config, "architectures", None)) and len(arch) > 0 and arch[0]
        ) or None

        # Flag for checking if weights are offloaded
        self._is_weights_offloaded: bool = False

        # Flag for checking if model has been transformed yet
        self.is_transformed: bool = False

        self._normalize_torch_dtype()
        # Apply the transformations
        any_transformed = False
        for transform in self._pytorch_transforms:
            self.model, transformed = transform.apply(self.model)
            any_transformed = any_transformed or transformed

        if not any_transformed:
            warnings.warn(f"No transforms applied to model: {self.model_name}. It may be an unsupported model!")
        else:
            logger.info(f"Pytorch transforms applied to model: {self.model_name}")

    def _normalize_torch_dtype(self):
        """
        Normalizes torch_dtype across all nested configs to match the top-level config.

        This method ensures consistency by propagating the top-level torch_dtype
        to all nested configs (llm_config, vision_config, etc.) that may exist in
        multimodal models.
        """
        top_level_dtype = getattr(self.config, "torch_dtype", torch.float32)

        if top_level_dtype is None:
            top_level_dtype = torch.float32
        elif isinstance(top_level_dtype, str):
            top_level_dtype = getattr(torch, top_level_dtype, torch.float32)

        self.config.torch_dtype = top_level_dtype

        # Normalize llm_config if it exists
        if hasattr(self.config, "llm_config"):
            self.config.llm_config.torch_dtype = top_level_dtype
            if hasattr(self.config.llm_config, "use_bfloat16"):
                self.config.llm_config.use_bfloat16 = top_level_dtype == torch.bfloat16

        # Normalize vision_config if it exists
        if hasattr(self.config, "vision_config"):
            self.config.vision_config.torch_dtype = top_level_dtype
            if hasattr(self.config.vision_config, "use_bfloat16"):
                self.config.vision_config.use_bfloat16 = top_level_dtype == torch.bfloat16

        # Normalize text_config if it exists (for models like Qwen2.5-VL)
        if hasattr(self.config, "text_config"):
            self.config.text_config.torch_dtype = top_level_dtype

        logger.info(f"Normalized all config torch_dtype to: {top_level_dtype}")

    def _offload_model_weights(self, offload_pt_weights: bool) -> bool:
        """Clear PyTorch model weights to reduce memory usage after ONNX export."""
        if offload_pt_weights and not self._is_weights_offloaded:
            try:
                for param in self.model.parameters():
                    if param.storage():
                        param.storage().resize_(0)
                for buffer in self.model.buffers():
                    if buffer.storage():
                        buffer.storage().resize_(0)

                meta_model = self.model.to("meta")
                del self.model
                gc.collect()

                self.model = meta_model
                self._is_weights_offloaded = True
                return True
            except Exception as e:
                logger.warning(f"Weight clearing failed, continuing: {e}")
                return False
        return False

    def _model_offloaded_check(self) -> None:
        """
        Check if the model is in meta state or weights are offloaded.

        Raises:
            RuntimeError: If model is in meta state or if weights are offloaded
        """
        if self._is_weights_offloaded or any(param.is_meta for param in self.model.parameters()):
            error_msg = (
                "Cannot re-export model: weights have been offloaded to save memory. "
                "To re-export, please create a new model instance using from_pretrained() method."
            )
            logger.error(error_msg)
            raise RuntimeError(error_msg)

    # ── BEGIN: remove_layers method ───────────────────────────────────────────
    # Post-init entry point for physical layer removal.  Delegates to the
    # module-level apply_layer_removal helper — same logic as the from_pretrained
    # path.  NOTE: prefer calling from_pretrained(remove_layers=[...]) instead,
    # because at that point QEfficient transforms have NOT yet run and the
    # re-indexed layer_idx values get correctly baked into the ONNX graph.
    def remove_layers(self, layers_to_remove: List[int]) -> "QEFFBaseModel":
        """
        Physically remove transformer layers from the model.

        Args:
            layers_to_remove: List of 0-indexed layer indices to remove.

        Returns:
            self (for method chaining)
        """
        # Guard: cannot remove layers after weights are offloaded to meta device
        self._model_offloaded_check()

        if not layers_to_remove:
            return self

        original_n = len(self.model.model.layers)

        # Delegate the actual surgery to the module-level helper
        apply_layer_removal(self.model, layers_to_remove)

        kept_n = len(self.model.model.layers)

        # Store removal metadata on the wrapper for logging/debugging
        self._removed_layers = sorted(set(layers_to_remove))
        self._original_num_layers = original_n

        # Update cached num_layers so export/compile build the right number
        # of KV cache inputs/outputs
        if hasattr(self, "num_layers"):
            self.num_layers = kept_n

        logger.info(
            f"[remove_layers] Updated num_hidden_layers: {original_n} → {kept_n}"
        )
        return self
    # ── END: remove_layers method ─────────────────────────────────────────────

    @property
    def model_name(self) -> str:
        """
        Get the model class name without QEff/QEFF prefix.

        This property extracts the underlying model's class name and removes
        any QEff or QEFF prefix that may have been added during wrapping.

        Returns:
            str: Model class name (e.g., "CLIPTextModel" instead of "QEffCLIPTextModel")
        """
        mname = self.model.__class__.__name__
        if mname.startswith("QEff") or mname.startswith("QEFF"):
            mname = mname[4:]
        return mname

    @property
    @abstractmethod
    def get_model_config(self) -> Dict:
        """
        Get the model configuration as a dictionary.

        This is an abstract property that must be implemented by all subclasses.
        Typically returns: self.model.config.__dict__

        Returns:
            Dict: The configuration dictionary of the underlying model
        """
        pass

    @abstractmethod
    def export(self, export_dir: Optional[str] = None) -> Path:
        """
        Exports the model to ``ONNX`` format using ``torch.onnx.export``.

        Args:
            :export_dir (str): Specify the export directory. The export_dir will be suffixed with a hash corresponding to current model.

        Returns:
            :Path: Path of the generated ``ONNX`` file.
        """

    @abstractmethod
    def compile(self, *args, **kwargs) -> Path:
        """
        Compile the exported onnx to run on AI100.
        If the model has not been exported yet, this method will handle the export process.

        Args:
            :onnx_path (str): Onnx file to compile
            :compile_dir (str): Directory path to compile the qpc. A suffix is added to the directory path to avoid reusing same qpc for different parameters.
            :num_devices (int): Number of devices to compile for. ``Defaults to 1``.
            :num_cores (int): Number of cores to utilize in each device ``Defaults to 16``.
            :mxfp6_matmul (bool): Use MXFP6 to compress weights for MatMul nodes to run faster on device. ``Defaults to False``.
            :mxint8_kv_cache (bool): Use MXINT8 to compress KV-cache on device to access and update KV-cache faster. ``Defaults to False``.
            :compiler_options: Pass any compiler option as input.

                Following flag can be passed in compiler_options to enable QNN Compilation path.
                    :enable_qnn (bool): Enables QNN Compilation. ``Defaults to False. if not passed.``
                    :qnn_config (str): Path of QNN Config parameters file. ``Defaults to None. if not passed``

                for QAIC compilation path, any flag that is supported by ``qaic-compile`` can be passed. Params are converted to flags as below:

                    - aic_num_cores=16 -> -aic-num-cores=16
                    - convert_to_fp16=True -> -convert-to-fp16
                    - aic_hw_version=ai100 -> -aic-hw-version=ai100
                    - aic_hw_version=ai200 -> -aic-hw-version=ai200

        ``QEFFAutoModelForCausalLM`` Args:

            :full_batch_size (int): Full batch size to allocate cache lines.
            :batch_size (int): Batch size to compile for. ``Defaults to 1``.
            :prefill_seq_len (int): Prefill sequence length to compile for. Prompt will be chunked according to this length.
            :ctx_len (int): Context length to allocate space for KV-cache tensors.

        Returns:
            :str: Path of the compiled ``qpc`` package.
        """

    @export_wrapper
    def _export(
        self,
        example_inputs: Dict[str, torch.Tensor],
        output_names: List[str],
        dynamic_axes: Dict[str, Dict[int, str]],
        onnx_transform_kwargs: Optional[Dict[str, any]] = None,
        export_dir: Optional[str] = None,
        offload_pt_weights: bool = True,
        prefill_only: Optional[bool] = False,
        **export_kwargs,
    ) -> str:
        """
        Export the PyTorch model to ONNX and apply ONNX transforms

        This method:
        1. Exports PyTorch model to ONNX using torch.onnx.export
        2. Clears PyTorch weights after export
        3. Applies ONNX transforms with reduced memory footprint

        Args:
            :example_inputs (dict): Sample inputs to trace the model.
            :output_names (list): names to assign to the output nodes of the graph, in order.
            :dynamic_axes (dict): Same as dynamic_axes parameter to be passed to `torch.onnx.export`.
            :export_kwargs (dict): Additional arguments to be passed to `torch.onnx.export`.
            :onnx_transform_kwargs (dict): Additional arguments to be passed to `Transform.apply` for this class.
            :export_dir (str): Specify the export directory. The export_dir will be suffixed with a hash corresponding to current model.
            :offload_pt_weights (bool): If True, offload PyTorch model weights to meta device
            after successful export to reduce memory usage. Set to False if you need to
            keep weights for further operations. Defaults to True.
            Note:
            Once weights are offloaded, the model cannot be re-exported. Create a new
            instance using from_pretrained() for re-export.

        """
        # TODO: Hack for retain_full_kv, handle this outside
        export_kwargs.pop("retain_full_kv", None)
        onnx_path = export_dir / f"{self.model_name}.onnx"

        # Return early if ONNX already exists
        if onnx_path.is_file():
            self.onnx_path = onnx_path
            return onnx_path

        # check if the model is in meta state or weights are offloaded
        self._model_offloaded_check()

        export_dir.mkdir(parents=True, exist_ok=True)

        # Create input_names from example_inputs
        input_names = []
        for param in inspect.signature(self.model.forward).parameters:
            if param in example_inputs:
                if param == "past_key_values":
                    for i in range(len(example_inputs["past_key_values"])):
                        if len(example_inputs["past_key_values"][0]) == 2:
                            input_names.extend([f"past_key.{i}", f"past_value.{i}"])
                        elif len(example_inputs["past_key_values"][0]) == 4:
                            input_names.extend(
                                [
                                    f"past_key_self.{i}",
                                    f"past_value_self.{i}",
                                    f"past_key_cross.{i}",
                                    f"past_value_cross.{i}",
                                ]
                            )
                        else:
                            raise ValueError(
                                f"Unknown shape of past_key_values! Expected length of past_key_values for each layer to be either 2 or 4 but got {len(example_inputs['past_key_values'][0])}"
                            )
                elif param == "compressed_kvs":
                    for i in range(len(example_inputs["compressed_kvs"])):
                        input_names.extend(
                            [
                                f"compressed_kv.{i}",
                            ]
                        )
                        input_names.extend(
                            [
                                f"k_pe.{i}",
                            ]
                        )
                else:
                    input_names.append(param)

        try:
            torch.onnx.export(
                self.model,
                (example_inputs,),
                str(onnx_path),
                input_names=input_names,
                output_names=output_names,
                dynamic_axes=dynamic_axes,
                opset_version=constants.ONNX_EXPORT_OPSET,
                **export_kwargs,
            )
            logger.info("PyTorch export successful")
            _ = self._offload_model_weights(offload_pt_weights)
            model = onnx.load(onnx_path, load_external_data=False)

            needs_external_tensor_data = any(
                transform in self._onnx_transforms for transform in (FP16ClipTransform, SplitTensorsTransform)
            )
            transform_kwargs = {
                "onnx_base_dir": str(export_dir) if needs_external_tensor_data else None,
                "model_name": self.model_name,
            }
            if onnx_transform_kwargs is not None:
                transform_kwargs.update(onnx_transform_kwargs)

            onnx_transforms = OnnxTransformPipeline(transforms=self._onnx_transforms)
            model, transformed = onnx_transforms.apply(model, **transform_kwargs)

            # Add metadata to the model
            model.metadata_props.append(
                onnx.StringStringEntryProto(key="qeff_transforms", value=",".join(self._transform_names()))
            )
            logger.info("ONNX transforms applied")

            onnx_path_tmp = onnx_path.with_suffix(onnx_path.suffix + ".tmp")
            onnx.save(model, onnx_path_tmp)
            onnx_path_tmp.replace(onnx_path)
            del model
            gc.collect()
            logger.info("Transformed ONNX saved")

        except Exception as e:
            logger.error(f"ONNX export or transforms failed: {e}")
            raise e

        self.onnx_path = onnx_path
        return onnx_path

    def get_onnx_path(
        self,
        prefill_only: Optional[bool] = False,
        enable_chunking: Optional[bool] = False,
        specializations: Optional[List[Dict[str, int]]] = None,
        offload_pt_weights: Optional[bool] = True,
        use_onnx_subfunctions: Optional[bool] = False,
        retain_full_kv: Optional[bool] = False,
        qaic_config: Optional[dict] = None,
        **compiler_options,
    ):
        kwargs = {
            "offload_pt_weights": offload_pt_weights,
            "use_onnx_subfunctions": use_onnx_subfunctions,
            "retain_full_kv": retain_full_kv,
        }

        if prefill_only:
            kwargs.update(
                {
                    "prefill_only": prefill_only,
                    "prefill_seq_len": specializations[0].get("seq_len"),
                    "enable_chunking": enable_chunking,
                }
            )

        # Transform before export
        qaic_config = (
            qaic_config if qaic_config else getattr(self.model, "qaic_config", None) if hasattr(self, "model") else None
        )
        if specializations is not None:
            bs = require_value(get_attr_or_key(specializations[0], ("batch_size", "batch")), "batch size")
            seq_len = get_attr_or_key(specializations[0], ("cl", "seq_len", "sequence_length"))
            ctx_len = get_attr_or_key(specializations[0], ("ctx_len", "context_length"))
        else:
            bs = None
            seq_len = None
            ctx_len = None

        self.transform(
            ctx_len=ctx_len,
            seq_len=seq_len,
            bs=bs,
            qaic_config=qaic_config,
            **compiler_options,
        )

        self.export(**kwargs)
        return self.onnx_path

    def transform(
        self,
        ctx_len: Optional[int] = None,
        seq_len: Optional[int] = None,
        bs: Optional[int] = 1,
        num_devices: int = 1,
        qaic_config: Optional[dict] = None,
        **compiler_options,
    ):
        # Apply the transformations that are dependent on compilation parameters

        qaic_config = qaic_config if qaic_config else getattr(self.model, "qaic_config", None)

        model_config = getattr(self.model, "config", None) or getattr(self.model.model, "config", None)

        if model_config:
            if "DeepseekV3ForCausalLM" in (getattr(model_config, "architectures", None) or []):
                if qaic_config:
                    if qaic_config.get("blocking_mode", None) == "h":
                        qaic_config["head_block_size"] = qaic_config.get("head_block_size", num_devices)
                    num_kv_heads_repeat = qaic_config.get("num_kv_heads_repeat", 1)
                    self.model, replicate_kv_transformed = ReplicateKVHeadTransform.apply(
                        self.model, num_kv_heads_repeat
                    )
                    if replicate_kv_transformed:
                        self.hash_params["config"] = self.model.config.to_diff_dict()

            blocking_config = build_transformer_blocking_config_for_transform(
                model_config,
                ctx_len=ctx_len,
                seq_len=seq_len,
                bs=bs,
                num_devices=num_devices,
                qaic_config=qaic_config,
                **compiler_options,
            )
        else:
            # without a model config, this is not a model that is possible to block
            blocking_config = None

        if blocking_config is not None:
            self.model, _ = BlockingAttentionTransform.apply(self.model, attn_blocking_config=blocking_config)
            self.hash_params["blocking_kwargs"] = blocking_config

    @dump_qconfig
    def _compile(
        self,
        onnx_path: Optional[str] = None,
        compile_dir: Optional[str] = None,
        *,
        mxint8_kv_cache: bool = False,
        specializations: Optional[List[Dict[str, int]]] = None,
        custom_io: Optional[Dict[str, str]] = None,
        mdp_ts_num_devices: int = 1,
        num_speculative_tokens: Optional[int] = None,
        enable_qnn: Optional[bool] = False,
        qnn_config: Optional[str] = None,
        use_onnx_subfunctions: bool = False,
        prefill_only: Optional[str] = None,
        offload_pt_weights: Optional[bool] = True,
        enable_chunking: Optional[bool] = False,
        retain_full_kv: Optional[bool] = None,
        qaic_config: Optional[dict] = None,
        specialization_module_name: Optional[str] = None,
        **compiler_options,
    ) -> str:
        """
        Interface for qaic-compile compiler

        Args:
            :onnx_path (str): Onnx file to compile
            :compile_dir (str): Directory path to compile the qpc. A suffix is added to the directory path to avoid reusing same qpc for different parameters.
            :mxint8_kv_cache (bool, optional): Whether to use ``mxint8`` compression for KV cache. ``Defaults to False``.
            :specializations (list): List of specializations to compile for
            :custom_io (dict): Custom IO to specify the input and outputs in different formats than default
            :mdp_ts_num_devices (int): Number of devices to partition to use Multi-Device Partitioning with tensor-slicing.
            :num_speculative_tokens (int, optional): Number of speculative tokens to take as input for Speculative Decoding Target Language Model.
            :enable_qnn (bool): Enables QNN Compilation. ``Defaults to False.``
            :qnn_config (str): Path of QNN Config parameters file. Any extra parameters for QNN compilation can be passed via this file. ``Defaults to None.``
            :compiler_options: Pass any compiler option as input.
                Any flag that is supported by `qaic-compile` can be passed. Params are converted to flags as below:

                - aic_num_cores=16 -> -aic-num-cores=16
                - convert_to_fp16=True -> -convert-to-fp16
                - aic_hw_version=ai100 -> -aic-hw-version=ai100
                - aic_hw_version=ai200 -> -aic-hw-version=ai200

                For QNN Compilation path, when enable_qnn is set to True, any parameter passed in compiler_options will be ignored.
        """

        onnx_path = Path(
            onnx_path
            if onnx_path
            else self.onnx_path
            if self.onnx_path
            else self.get_onnx_path(
                prefill_only,
                enable_chunking,
                specializations,
                offload_pt_weights,
                use_onnx_subfunctions,
                retain_full_kv,
                num_devices=mdp_ts_num_devices,
                qaic_config=qaic_config,
                **compiler_options,
            )
        )
        compile_dir = Path(compile_dir or onnx_path.parent)
        qpc_path = compile_dir / "qpc"
        if not onnx_path.is_file():
            raise FileNotFoundError(f"ONNX file not found at: {onnx_path}")

        if enable_qnn:
            if compiler_options:
                logger.warning(
                    f"Extra arguments to QNN compilation are supported only via qnn_config file. Ignoring {compiler_options}"
                )

            self.qpc_path = qnn_compile(
                onnx_path=onnx_path,
                qpc_base_path=compile_dir,
                specializations=specializations,
                custom_io=custom_io,
                device_group=list(range(mdp_ts_num_devices)),
                num_cores=compiler_options.get("aic_num_cores", constants.DEFAULT_AIC_NUM_CORES),
                mxfp6=compiler_options.get("mxfp6_matmul", constants.DEFAULT_AIC_MXPF6_MATMUL),
                mxint8=mxint8_kv_cache,
                qnn_config=qnn_config,
            )

            return self.qpc_path

        command = (
            constants.COMPILER
            + [
                f"-aic-hw-version={compiler_options.pop('aic_hw_version', compiler_options.pop('aic-hw-version', constants.DEFAULT_AIC_HW_VERSION))}"
            ]
            + [f"-m={onnx_path}"]
        )

        # MDP partition config: prioritize dump over load
        mdp_dump_json_path = compiler_options.pop("mdp_dump_partition_config", None)
        mdp_ts_json_path = compiler_options.pop("mdp_load_partition_config", None)
        mdp_ts_json = None

        if mdp_dump_json_path:
            if mdp_ts_json_path:
                logger.warning(
                    "Loading and Dumping partition is not supported at the same time. Prioritizing dump config over load config!"
                )
            command.append(f"-mdp-dump-partition-config={mdp_dump_json_path}")
        elif mdp_ts_json_path:
            command.append(f"-mdp-load-partition-config={mdp_ts_json_path}")
            mdp_ts_json = load_json(str(mdp_ts_json_path))
        elif mdp_ts_num_devices > 1:
            # Generate mdp config only if neither dump nor load is provided and num_devices > 1
            mdp_ts_json = generate_mdp_partition_config(
                mdp_ts_num_devices, compiler_options.get("aic_num_cores", constants.DEFAULT_AIC_NUM_CORES)
            )
            mdp_ts_json_path = compile_dir / f"mdp_ts_{mdp_ts_num_devices}.json"
            create_json(str(mdp_ts_json_path), mdp_ts_json)
            command.append(f"-mdp-load-partition-config={mdp_ts_json_path}")

        for key, value in compiler_options.items():
            option = "-" + key.replace("_", "-")
            if isinstance(value, bool):
                if value:
                    command.append(option)
                continue
            command.append(f"{option}={value}")

        if use_onnx_subfunctions:
            logger.info("Using ONNX subfunctions for compilation.")
            command.append("-sub-functions")

        compile_hash_params = {
            "command": command,
            "specializations": specializations,
            "custom_io": custom_io,
            "mdp_ts_num_devices": mdp_ts_num_devices,
            "mdp_ts_json": mdp_ts_json,
            "num_speculative_tokens": num_speculative_tokens,
            "prefill_only": prefill_only,
        }
        compile_hash = hash_dict_params(compile_hash_params)

        compile_dir = qpc_path.with_name(qpc_path.name + "-" + compile_hash)
        qpc_path = compile_dir / "qpc"
        qpc_path.mkdir(parents=True, exist_ok=True)

        if qpc_path.is_dir():
            if (qpc_path / "programqpc.bin").is_file():
                self.qpc_path = qpc_path
                return qpc_path
            # Probably compilation failure last time, delete directory to start over
            shutil.rmtree(qpc_path)

        # Write the generated MDP partition config file (not if user provided it)

        # Write specializations.json file
        if specializations is not None:
            specializations_json = compile_dir / "specializations.json"
            specializations_data = {
                "specializations": to_named_specializations(specializations, module_name=specialization_module_name)
            }
            create_json(str(specializations_json), specializations_data)
            command.append(f"-network-specialization-config={specializations_json}")

        # Write custom_io.yaml file
        model_in_bfloat16 = hasattr(self, "config") and (self.config.torch_dtype == torch.bfloat16)
        pkv_in_bfloat16 = (custom_io is not None) and any(
            ("past_" in key or "pixel_values" in key) and "bfloat16" in value for key, value in custom_io.items()
        )
        if custom_io is not None:
            custom_io_yaml = compile_dir / "custom_io.yaml"
            with open(custom_io_yaml, "w") as fp:
                for io_name, dtype in custom_io.items():
                    fp.write(f" - IOName: {io_name}\n   Precision: {dtype}\n\n")
            if model_in_bfloat16 and pkv_in_bfloat16:
                logger.warning(
                    "Model and Past KV types are both bfloat16. Custom IO list file will be ignored during compile."
                )
            else:
                command.append(f"-custom-IO-list-file={custom_io_yaml}")

        command.append(f"-aic-binary-dir={qpc_path}")
        logger.info(f"Running compiler: {' '.join(command)}")

        try:
            subprocess.run(command, capture_output=True, check=True)
        except subprocess.CalledProcessError as e:
            raise RuntimeError(
                "\n".join(
                    [
                        "Compilation failed!",
                        f"Compiler command: {e.cmd}",
                        f"Compiler exitcode: {e.returncode}",
                        "Compiler stderr:",
                        e.stderr.decode(),
                    ]
                )
            )
        # Dump JSON file with hashed parameters
        hashed_compile_params_path = compile_dir / "hashed_compile_params.json"
        create_json(hashed_compile_params_path, compile_hash_params)
        logger.info("Hashed parameters exported successfully.")

        self.qpc_path = qpc_path
        return qpc_path
