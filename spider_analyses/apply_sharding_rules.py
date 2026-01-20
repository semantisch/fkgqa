import argparse
import hashlib
import json
import os
from collections import defaultdict
from typing import Dict, List, Set, Tuple

from rdflib import Graph, URIRef
from rdflib.namespace import RDF


def _stable_hash(text: str) -> int:
    return int(hashlib.md5(text.encode("utf-8")).hexdigest(), 16)


def _normalize_iri(value: str) -> str:
    # Fix escaped hash fragments from algebra output (e.g., "\\#").
    return value.replace("\\#", "#")


def load_rules(solution_json: str) -> List[str]:
    with open(solution_json, "r") as f:
        sol = json.load(f)
    solutions = sol.get("solutions") or []
    if not solutions:
        raise ValueError("No solutions found in solution JSON")
    labels = solutions[0].get("selected_rule_labels")
    if not labels:
        raise ValueError("Solution has no selected_rule_labels")
    return labels


def parse_rules(labels: List[str]) -> Tuple[Dict[str, int], Dict[str, int], Set[str]]:
    vert: Dict[str, int] = {}
    sem: Dict[str, int] = {}
    horiz: Set[str] = set()
    for idx, label in enumerate(labels, start=1):
        if label.startswith("vert:"):
            vert[_normalize_iri(label[len("vert:"):])] = idx
        elif label.startswith("sem:"):
            sem[_normalize_iri(label[len("sem:"):])] = idx
        elif label.startswith("horiz:"):
            horiz.add(_normalize_iri(label[len("horiz:"):]))
        else:
            raise ValueError(f"Unknown rule label: {label}")
    return vert, sem, horiz


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply sharding rules to a TTL dataset.")
    parser.add_argument("--kg", required=True, help="KG name (e.g., concert_singer)")
    parser.add_argument("--ttl", required=True, help="Path to input TTL")
    parser.add_argument("--solution", required=True, help="Path to solution JSON with selected_rule_labels")
    parser.add_argument("--output-dir", required=True, help="Output directory for shards")
    args = parser.parse_args()

    labels = load_rules(args.solution)
    vert, sem, horiz = parse_rules(labels)
    shard_count = len(labels)

    os.makedirs(args.output_dir, exist_ok=True)

    g = Graph()
    g.parse(args.ttl)

    subject_classes: Dict[str, Set[str]] = defaultdict(set)
    for s, _, o in g.triples((None, RDF.type, None)):
        if isinstance(s, URIRef) and isinstance(o, URIRef):
            subject_classes[str(s)].add(str(o))

    shard_graphs: Dict[int, Graph] = {i: Graph() for i in range(1, shard_count + 1)}
    base_graph = Graph()

    shard_stats = {i: {"rule": labels[i - 1], "triple_count": 0} for i in range(1, shard_count + 1)}
    base_count = 0

    for s, p, o in g:
        s_str = str(s)
        p_str = str(p)
        assigned = False

        if p_str in vert:
            sid = vert[p_str]
            shard_graphs[sid].add((s, p, o))
            shard_stats[sid]["triple_count"] += 1
            assigned = True
        elif s_str in subject_classes:
            # semantic class rule takes precedence over horizontal
            matched_class = next((c for c in subject_classes[s_str] if c in sem), None)
            if matched_class:
                sid = sem[matched_class]
                shard_graphs[sid].add((s, p, o))
                shard_stats[sid]["triple_count"] += 1
                assigned = True
            else:
                # horizontal class-based hashing across all shards
                if any(c in horiz for c in subject_classes[s_str]):
                    sid = (_stable_hash(s_str) % shard_count) + 1
                    shard_graphs[sid].add((s, p, o))
                    shard_stats[sid]["triple_count"] += 1
                    assigned = True

        if not assigned:
            base_graph.add((s, p, o))
            base_count += 1

    # write shards
    for sid, sg in shard_graphs.items():
        shard_path = os.path.join(args.output_dir, f"shard{sid}.ttl")
        sg.serialize(destination=shard_path, format="turtle")

    base_path = os.path.join(args.output_dir, "shard_base.ttl")
    base_graph.serialize(destination=base_path, format="turtle")

    stats = {
        "kg": args.kg,
        "input_ttl": args.ttl,
        "total_triples": len(g),
        "shards_total_triples": sum(s["triple_count"] for s in shard_stats.values()) + base_count,
        "shards": shard_stats,
        "base_shard": {"triple_count": base_count, "path": "shard_base.ttl"},
    }
    stats_path = os.path.join(args.output_dir, "stats.json")
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2, ensure_ascii=True)


if __name__ == "__main__":
    main()
