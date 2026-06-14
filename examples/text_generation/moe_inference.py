# -----------------------------------------------------------------------------
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
#
# -----------------------------------------------------------------------------


import argparse
import json
import os

from transformers import AutoTokenizer

from QEfficient import QEFFAutoModelForCausalLM


def main():
    parser = argparse.ArgumentParser(description="MoE model inference")
    parser.add_argument(
        "--model-name",
        type=str,
        default="Qwen/Qwen3-30B-A3B-Instruct-2507",
        help="HuggingFace MoE model ID",
    )
    parser.add_argument("--prompt", type=str, default="Explain quantum computing", help="Input prompt")
    parser.add_argument("--prefill-seq-len", type=int, default=32, help="Prefill sequence length")
    parser.add_argument("--ctx-len", type=int, default=256, help="Context length")
    parser.add_argument("--generation-len", type=int, default=None, help="Number of tokens to generate")
    parser.add_argument("--num-cores", type=int, default=16, help="Number of cores")
    parser.add_argument(
        "--device-group",
        type=lambda device_ids: [int(x) for x in device_ids.strip("[]").split(",")],
        default=None,
        help="Device IDs (comma-separated) e.g. [0,1]",
    )
    parser.add_argument(
        "--remove-layers",
        type=lambda s: [int(x) for x in s.strip("[]").split(",")],
        default=None,
        help="Comma-separated layer indices to physically remove e.g. [3,14,17]",
    )
    parser.add_argument(
        "--skip-moe-layers",
        type=lambda s: [int(x) for x in s.strip("[]").split(",")],
        default=None,
        help=(
            "Comma-separated layer indices whose MoE sublayer is zeroed out "
            "(attention still runs, KV cache still allocated). "
            "Applied after --remove-layers; uses surviving layer indices. "
            "e.g. [3,14,17]"
        ),
    )

    def _load_merge_experts(value):
        if os.path.isfile(value):
            with open(value) as f:
                return json.load(f)
        return json.loads(value)

    parser.add_argument(
        "--merge-experts",
        type=_load_merge_experts,
        default=None,
        help=(
            "Path to a JSON file or inline JSON string mapping layer_idx to list of "
            "expert IDs to merge away. "
            "e.g. /path/to/experts.json  or  '{\"3\": [10, 55], \"14\": [99, 3]}'"
        ),
    )
    parser.add_argument(
        "--use-onnx-subfunctions",
        action="store_true",
        default=False,
        help="Use ONNX subfunctions during compilation (experimental, may cause output quality regressions).",
    )
    parser.add_argument(
        "--top-k-experts",
        type=int,
        default=None,
        help=(
            "Override the number of experts activated per token (e.g. 5, 6, 7). "
            "Must be less than the model's default top_k (typically 8 for Qwen3-MoE). "
            "Applied after --merge-experts; each value produces a distinct compiled QPC."
        ),
    )
    parser.add_argument(
        "--mxfp6-matmul",
        action="store_true",
        default=False,
        help="Quantize matmuls to MX float6 during compilation to reduce device memory pressure.",
    )
    args = parser.parse_args()

    if args.use_onnx_subfunctions:
        print(
            "Warning: --use-onnx-subfunctions is experimental and may cause output quality regressions for some models."
        )

    print(f"Loading MoE model: {args.model_name}")

    # load tokenizer and model (pruning/merging applied before ONNX export)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = QEFFAutoModelForCausalLM.from_pretrained(
        args.model_name,
        remove_layers=args.remove_layers,
        merge_experts={int(k): v for k, v in args.merge_experts.items()} if args.merge_experts else None,
        top_k_experts=args.top_k_experts,
        skip_moe_layers=args.skip_moe_layers,
    )

    # compile: mxfp6_matmul reduces device memory pressure on pruned models
    qpc_path = model.compile(
        prefill_seq_len=args.prefill_seq_len,
        ctx_len=args.ctx_len,
        num_cores=args.num_cores,
        num_devices=(1 if args.device_group is None else len(args.device_group)),
        use_onnx_subfunctions=args.use_onnx_subfunctions,
        mxfp6_matmul=args.mxfp6_matmul,
    )
    print(f"Model compiled to: {qpc_path}")

    exec_info = model.generate(
        tokenizer=tokenizer,
        prompts=[args.prompt],
        device_id=args.device_group,
        generation_len=args.generation_len,
    )

    print(f"\nPrompt: {args.prompt}")
    print(f"Generated: {exec_info.generated_texts[0]}")


if __name__ == "__main__":
    main()
