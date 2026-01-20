import argparse
import json
import os
import statistics
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Optional, Tuple

from rdflib import BNode, Graph, Literal, URIRef


def _normalize_iri(value: str) -> str:
    # Fix escaped hash fragments from algebra output (e.g., "\\#").
    return value.replace("\\#", "#")


def _term(value: Optional[str], value_type: Optional[str]):
    if not value_type or value_type == "variable":
        return None
    if value is None:
        return None
    if value_type == "iri":
        return URIRef(_normalize_iri(value))
    if value_type == "literal":
        return Literal(value)
    if value_type == "bnode":
        if value.startswith("_:"):
            return BNode(value[2:])
        return BNode(value)
    return None


def _iter_shard_paths(shard_dir: str) -> List[str]:
    shards = []
    for name in os.listdir(shard_dir):
        if not name.endswith(".ttl"):
            continue
        if name.startswith("shard"):
            shards.append(os.path.join(shard_dir, name))
    return sorted(shards)


def _has_any_triple(graph: Graph) -> bool:
    return any(graph.triples((None, None, None)))


def _pattern_shards(
    triple_pattern: Dict[str, Any],
    shard_graphs: List[Graph],
    shard_has_any: List[bool],
) -> Iterable[int]:
    s = _term(triple_pattern.get("subject"), triple_pattern.get("subject_type"))
    p = _term(triple_pattern.get("predicate"), triple_pattern.get("predicate_type"))
    o = _term(triple_pattern.get("object"), triple_pattern.get("object_type"))

    if s is None and p is None and o is None:
        return [idx for idx, has_any in enumerate(shard_has_any) if has_any]

    hits = []
    for idx, graph in enumerate(shard_graphs):
        if any(graph.triples((s, p, o))):
            hits.append(idx)
    return hits


def _compute_stats(values: List[int]) -> Dict[str, float]:
    if not values:
        return {"mean": 0.0, "median": 0.0, "min": 0.0, "max": 0.0}
    return {
        "mean": float(sum(values) / len(values)),
        "median": float(statistics.median(values)),
        "min": float(min(values)),
        "max": float(max(values)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute shard coverage per query.")
    parser.add_argument(
        "--algebra-json",
        default="spider_analyses/dev_queries_algebra.json",
        help="Path to dev_queries_algebra.json",
    )
    parser.add_argument(
        "--federated-root",
        default="spider_analyses/federated_datasets",
        help="Root directory of federated datasets",
    )
    parser.add_argument(
        "--output-json",
        default="spider_analyses/query_shard_coverage.json",
        help="Path to output JSON",
    )
    args = parser.parse_args()

    with open(args.algebra_json, "r") as f:
        queries = json.load(f)

    by_kg: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for entry in queries:
        kg = entry.get("kg_name")
        if not kg:
            continue
        by_kg[kg].append(entry)

    results: Dict[str, Any] = {"datasets": {}, "global": {}}
    global_counts: List[int] = []

    for kg, entries in sorted(by_kg.items()):
        shard_dir = os.path.join(args.federated_root, kg)
        if not os.path.isdir(shard_dir):
            continue
        shard_paths = _iter_shard_paths(shard_dir)
        if not shard_paths:
            continue
        shard_names = [os.path.basename(path) for path in shard_paths]

        shard_graphs = []
        for path in shard_paths:
            g = Graph()
            g.parse(path)
            shard_graphs.append(g)
        shard_has_any = [_has_any_triple(g) for g in shard_graphs]

        per_query = []
        for entry in entries:
            triple_patterns = entry.get("triple_patterns") or []
            shard_ids = set()
            for tp in triple_patterns:
                for sid in _pattern_shards(tp, shard_graphs, shard_has_any):
                    shard_ids.add(sid)
            count = len(shard_ids)
            per_query.append({
                "query_id": entry.get("query_id"),
                "question_version": entry.get("question_version"),
                "shard_count": count,
                "shard_names": sorted({shard_names[sid] for sid in shard_ids}),
            })
            global_counts.append(count)

        counts = [item["shard_count"] for item in per_query]
        results["datasets"][kg] = {
            "query_count": len(per_query),
            "shard_count_stats": _compute_stats(counts),
            "per_query": per_query,
        }

    results["global"] = {
        "query_count": len(global_counts),
        "shard_count_stats": _compute_stats(global_counts),
    }

    with open(args.output_json, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=True)


if __name__ == "__main__":
    main()
