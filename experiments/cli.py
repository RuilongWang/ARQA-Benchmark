"""
VW AR QA Experiments CLI

Usage examples (base vs enhanced prompts):

1) GPT‑4o via myframework (S1, first 10 packs)
   Base:
     python -m experiments.cli run_experiment --setup S1 --model myframework:openai:gpt-4o --limit_packs 10 --out experiments/out
   Enhanced (few-shot CoT prompts enabled):
     python -m experiments.cli run_experiment --setup S1 --model myframework:openai:gpt-4o --limit_packs 10 --out experiments/out --enhanced

2) Llama 3.3 70B (Transformers, multi‑GPU shard) – S2
   Base:
     CUDA_VISIBLE_DEVICES=0,1,2,3 python -m experiments.cli run_experiment --setup S2 --model transformers:meta-llama/Llama-3.3-70B-Instruct --limit_packs 10 --out experiments/out
   Enhanced:
     CUDA_VISIBLE_DEVICES=0,1,2,3 python -m experiments.cli run_experiment --setup S2 --model transformers:meta-llama/Llama-3.3-70B-Instruct --limit_packs 10 --out experiments/out --enhanced

3) Qwen3 (Transformers) – S3
   Base:
     python -m experiments.cli run_experiment --setup S3 --model transformers:Qwen/Qwen3-30B-A3B-Instruct-2507 --limit_packs 10 --out experiments/out
   Enhanced:
     python -m experiments.cli run_experiment --setup S3 --model transformers:Qwen/Qwen3-30B-A3B-Instruct-2507 --limit_packs 10 --out experiments/out --enhanced

Process control:
- Omit --limit_packs to run all packs.
- The runner appends to JSONL as it goes and resumes if rerun.

Outputs:
- Predictions: pred_<model>_<setup>_{base|enhanced}_<split>.jsonl and .json in --out
"""
from __future__ import annotations

import argparse
from pathlib import Path

from .runner import run_experiment, score_predictions


def main() -> None:
    parser = argparse.ArgumentParser(description="VW AR QA Experiments")
    sub = parser.add_subparsers(dest="cmd", required=True)

    run_p = sub.add_parser("run_experiment", help="Run an experiment")
    run_p.add_argument("--model", required=False, default="myframework:openai:gpt-4o")
    run_p.add_argument("--setup", required=True, choices=["S1", "S2", "S3"])
    run_p.add_argument("--split", required=False, default="dev")
    run_p.add_argument("--out", required=False, default="experiments/out")
    run_p.add_argument("--config", required=False)
    run_p.add_argument("--seed", required=False, type=int, default=36)
    run_p.add_argument("--limit_packs", required=False, type=int, default=None)
    run_p.add_argument("--enhanced", action="store_true", help="Enable enhanced few-shot CoT prompts")
    run_p.add_argument(
        "--qa_range",
        required=False,
        default=None,
        help="Global QA index slice, e.g., ':1000', '1000:', or '100:200'. Brackets optional.",
    )

    score_p = sub.add_parser("score_predictions", help="Score predictions (placeholder)")
    score_p.add_argument("--gold", required=True)
    score_p.add_argument("--pred", required=True)
    score_p.add_argument("--out", required=True)

    args = parser.parse_args()
    if args.cmd == "run_experiment":
        pred_path = run_experiment(
            model=args.model,
            setup=args.setup,
            split=args.split,
            out_dir=args.out,
            cfg_path=args.config,
            seed=args.seed,
            limit_packs=args.limit_packs,
            enhanced=args.enhanced,
            qa_range=args.qa_range,
        )
        print(pred_path)
    elif args.cmd == "score_predictions":
        out_path = score_predictions(args.gold, args.pred, args.out)
        print(out_path)


if __name__ == "__main__":
    main()


