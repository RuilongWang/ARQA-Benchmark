from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

# Support both `python -m evaluation.batch_eval` and `python evaluation/batch_eval.py`
try:
    from .eval import evaluate  # type: ignore
except Exception:
    try:
        from evaluation.eval import evaluate  # type: ignore
    except Exception:
        from eval import evaluate  # type: ignore


def find_prediction_files(root: str, pattern: str = "*.jsonl") -> List[Path]:
    base = Path(root)
    if not base.exists():
        return []
    return sorted([p for p in base.rglob(pattern) if p.is_file()])


def run_batch(
    gold_path: str = "data/merged_packs_validated.json",
    pred_dir: str = "experiments/out_enhanced_tmp4",
    out_dir: str = "evaluation/out_final2",
    pattern: str = "*.jsonl",
) -> List[str]:
    outp = Path(out_dir)
    outp.mkdir(parents=True, exist_ok=True)
    preds = find_prediction_files(pred_dir, pattern=pattern)
    results: List[str] = []
    for p in preds:
        out_name = f"eval_{p.name}.json"
        out_path = str(outp / out_name)
        results.append(evaluate(gold_path, str(p), out_path))
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description="Batch evaluate all prediction JSONL files with eval.py")
    ap.add_argument("--pred_dir", required=False, default="experiments/out_enhanced_tmp4", help="Directory to scan for .jsonl predictions (recursive)")
    ap.add_argument("--out_dir", required=False, default="evaluation/out_final2", help="Directory to write evaluation JSON files")
    ap.add_argument("--gold", required=False, default="data/merged_packs_validated.json", help="Path to benchmark packs JSON")
    ap.add_argument("--pattern", required=False, default="*.jsonl", help="Glob pattern for prediction files")
    args = ap.parse_args()
    results = run_batch(gold_path=args.gold, pred_dir=args.pred_dir, out_dir=args.out_dir, pattern=args.pattern)
    for r in results:
        print(r)


if __name__ == "__main__":
    main()


