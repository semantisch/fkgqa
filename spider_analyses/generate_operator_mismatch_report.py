#!/usr/bin/env python3
import argparse
import json
import os
from collections import Counter, defaultdict
from pathlib import Path


def load_queries(queries_path: Path) -> tuple[dict, dict]:
    data = json.loads(queries_path.read_text())
    op_map = {}
    question_map = {}
    for entry in data:
        try:
            key = (
                entry.get("kg_name"),
                int(entry.get("query_id")),
                int(entry.get("question_version")),
            )
        except Exception:
            continue
        op_map[key] = list(entry.get("operators") or [])
        question_map[key] = entry.get("question")
    return op_map, question_map


def build_report(
    eval_logs_root: Path,
    model_name: str,
    op_map: dict,
    question_map: dict,
) -> dict:
    pattern = str(eval_logs_root / "**" / model_name / "eval_final_result_analysis.json")
    files = list(Path(eval_logs_root).glob(f"**/{model_name}/eval_final_result_analysis.json"))

    stats = defaultdict(lambda: Counter())
    mismatches = defaultdict(list)

    for path in files:
        parts = path.parts
        try:
            idx = parts.index("evaluation_logs")
            dataset = parts[idx + 1]
            mode = parts[idx + 2]
        except Exception:
            continue

        data = json.loads(path.read_text())
        try:
            qid = int(data.get("query_id"))
            qv = int(data.get("question_version"))
        except Exception:
            continue

        key = (dataset, qid, qv)
        ops = op_map.get(key)
        if not ops:
            continue
        ops_set = set(ops)

        gt_rows = data.get("ground_truth_result_rows")
        final_rows = data.get("final_query_result_rows")
        gt_count = data.get("ground_truth_row_count")
        final_count = data.get("final_query_result_row_count")

        for op in ops_set:
            stats[op]["total"] += 1
            if not data.get("matches_ground_truth"):
                stats[op]["failed"] += 1
                if isinstance(gt_count, int) and isinstance(final_count, int):
                    if final_count == 0 and gt_count > 0:
                        stats[op]["empty_when_gt_nonempty"] += 1
                    if final_count != gt_count:
                        stats[op]["rowcount_mismatch"] += 1
                    if final_count == gt_count:
                        stats[op]["same_rowcount_failed"] += 1
                if data.get("all_potentially_needed_shards_addressed") is False:
                    stats[op]["missing_potential_shards"] += 1
                if data.get("all_minimally_needed_shards_addressed") is False:
                    stats[op]["missing_min_shards"] += 1
                if data.get("all_available_shards_addressed") is False:
                    stats[op]["missing_available_shards"] += 1

                mismatches[op].append(
                    {
                        "dataset": dataset,
                        "mode": mode,
                        "query_id": qid,
                        "question_version": qv,
                        "question": question_map.get(key),
                        "ground_truth_row_count": gt_count,
                        "final_query_result_row_count": final_count,
                        "ground_truth_result_rows": gt_rows,
                        "final_query_result_rows": final_rows,
                        "eval_path": str(path),
                    }
                )

    items = []
    for op, s in stats.items():
        total = s.get("total", 0)
        failed = s.get("failed", 0)
        failure_pct = (failed / total * 100) if total else 0.0
        payload = {
            "stats": {
                "total": total,
                "failed": failed,
                "failure_pct": round(failure_pct, 4),
                "rowcount_mismatch": s.get("rowcount_mismatch", 0),
                "same_rowcount_failed": s.get("same_rowcount_failed", 0),
                "empty_when_gt_nonempty": s.get("empty_when_gt_nonempty", 0),
                "missing_potential_shards": s.get("missing_potential_shards", 0),
                "missing_min_shards": s.get("missing_min_shards", 0),
                "missing_available_shards": s.get("missing_available_shards", 0),
            },
            "mismatches": mismatches.get(op, []),
        }
        items.append((op, payload, len(payload["mismatches"])))

    items.sort(key=lambda x: (-x[2], x[0]))
    return {op: payload for op, payload, _ in items}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate per-operator mismatch report for a given model."
    )
    parser.add_argument(
        "--model",
        required=True,
        help="Model directory name under evaluation_logs (e.g., gpt_5_2_2025_12_11).",
    )
    parser.add_argument(
        "--queries",
        default="spider_analyses/dev_queries_with_ids_versions.json",
        help="Path to dev_queries_with_ids_versions.json.",
    )
    parser.add_argument(
        "--eval-logs",
        default="spider_evaluations/evaluation_logs",
        help="Root of evaluation_logs.",
    )
    parser.add_argument(
        "--output",
        default="spider_analyses/operator_mismatch_report.json",
        help="Output JSON path.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    queries_path = Path(args.queries)
    eval_logs_root = Path(args.eval_logs)
    output_path = Path(args.output)

    op_map, question_map = load_queries(queries_path)
    report = build_report(eval_logs_root, args.model, op_map, question_map)
    output_path.write_text(json.dumps(report, indent=2, sort_keys=False))
    print(str(output_path))


if __name__ == "__main__":
    main()
