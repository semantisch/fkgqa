import argparse
import json
from collections import defaultdict
from typing import Any, Dict, List, Set, Tuple


def _normalize_iri(value: str) -> str:
    return value.replace("\\#", "#")


def _load_solution_map(root: str, kg: str) -> Tuple[Dict[str, int], Set[str], int]:
    path = f"{root}/{kg}/{kg}_solution.json"
    with open(path, "r") as f:
        sol = json.load(f)
    solutions = sol.get("solutions") or []
    if not solutions:
        raise ValueError(f"No solutions for {kg}")
    labels = solutions[0].get("selected_rule_labels") or []
    label_to_shard: Dict[str, int] = {}
    horiz_labels: Set[str] = set()
    for idx, label in enumerate(labels, start=1):
        label_to_shard[label] = idx
        if label.startswith("horiz:"):
            horiz_labels.add(label)
    return label_to_shard, horiz_labels, len(labels)


def _load_inferred_classes(path: str) -> Dict[Tuple[str, int, int], List[str]]:
    with open(path, "r") as f:
        data = json.load(f)
    inferred: Dict[Tuple[str, int, int], List[str]] = {}
    for item in data:
        kg = item.get("kg_name")
        qid = item.get("query_id")
        qv = item.get("question_version")
        if kg is None or qid is None or qv is None:
            continue
        appl = item.get("applicability") or {}
        horiz = appl.get("horizontal") or {}
        classes = horiz.get("inferred_classes") or []
        inferred[(kg, qid, qv)] = [_normalize_iri(c) for c in classes]
    return inferred


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute potential endpoint fan-out from selected rules.")
    parser.add_argument(
        "--algebra-json",
        default="spider_analyses/dev_queries_algebra.json",
        help="Path to dev_queries_algebra.json",
    )
    parser.add_argument(
        "--sharding-json",
        default="spider_analyses/dev_queries_sharding.json",
        help="Path to dev_queries_sharding.json",
    )
    parser.add_argument(
        "--solutions-root",
        default="spider_analyses/asp_problem_definitions",
        help="Root folder with per-kg solution JSON",
    )
    parser.add_argument(
        "--output-json",
        default="spider_analyses/query_potential_fanout.json",
        help="Output JSON path",
    )
    args = parser.parse_args()

    with open(args.algebra_json, "r") as f:
        algebra = json.load(f)

    inferred_classes = _load_inferred_classes(args.sharding_json)

    by_kg: Dict[str, List[dict]] = defaultdict(list)
    for entry in algebra:
        kg = entry.get("kg_name")
        if kg:
            by_kg[kg].append(entry)

    results: Dict[str, Any] = {"datasets": {}, "global": {}}
    global_counts: List[int] = []

    for kg, entries in sorted(by_kg.items()):
        try:
            label_to_shard, horiz_labels, shard_count = _load_solution_map(args.solutions_root, kg)
        except FileNotFoundError:
            continue

        per_query = []
        for entry in entries:
            qid = entry.get("query_id")
            qv = entry.get("question_version")
            classes = inferred_classes.get((kg, qid, qv), [])
            shard_ids: Set[int] = set()
            for tp in entry.get("triple_patterns") or []:
                pred = tp.get("predicate")
                pred_type = tp.get("predicate_type")
                subj_type = tp.get("subject_type")
                obj = tp.get("object")
                obj_type = tp.get("object_type")

                if pred_type == "iri" and pred:
                    pred_norm = _normalize_iri(pred)
                    label = f"vert:{pred_norm}"
                    if label in label_to_shard:
                        shard_ids.add(label_to_shard[label])

                if pred_type == "iri" and pred == "http://www.w3.org/1999/02/22-rdf-syntax-ns#type":
                    if obj_type == "iri" and obj:
                        obj_norm = _normalize_iri(obj)
                        label = f"sem:{obj_norm}"
                        if label in label_to_shard:
                            shard_ids.add(label_to_shard[label])

                if subj_type == "variable":
                    for c in classes:
                        sem_label = f"sem:{c}"
                        if sem_label in label_to_shard:
                            shard_ids.add(label_to_shard[sem_label])
                        horiz_label = f"horiz:{c}"
                        if horiz_label in horiz_labels:
                            shard_ids.update(range(1, shard_count + 1))

            count = len(shard_ids)
            per_query.append({
                "query_id": qid,
                "question_version": qv,
                "potential_endpoint_count": count,
                "potential_endpoint_ids": sorted(shard_ids),
            })
            global_counts.append(count)

        if per_query:
            counts = [item["potential_endpoint_count"] for item in per_query]
            results["datasets"][kg] = {
                "query_count": len(per_query),
                "potential_endpoint_stats": {
                    "mean": sum(counts) / len(counts),
                    "median": float(sorted(counts)[len(counts)//2]) if counts else 0.0,
                    "min": min(counts),
                    "max": max(counts),
                },
                "per_query": per_query,
            }

    if global_counts:
        sorted_counts = sorted(global_counts)
        results["global"] = {
            "query_count": len(global_counts),
            "potential_endpoint_stats": {
                "mean": sum(global_counts) / len(global_counts),
                "median": float(sorted_counts[len(sorted_counts)//2]),
                "min": min(global_counts),
                "max": max(global_counts),
            },
        }

    with open(args.output_json, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=True)


if __name__ == "__main__":
    main()
