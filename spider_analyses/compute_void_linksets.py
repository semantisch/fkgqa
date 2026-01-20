import argparse
import os
from collections import defaultdict
from typing import Dict, Iterable, List, Set, Tuple

from rdflib import BNode, Graph, Literal, Namespace, URIRef
from rdflib.namespace import RDF

VOID = Namespace("http://rdfs.org/ns/void#")


def _dataset_iri(kg: str, shard_name: str) -> URIRef:
    return URIRef(f"urn:void:{kg}:{shard_name}")


def _iter_shard_paths(root: str) -> Iterable[Tuple[str, str]]:
    for kg in sorted(os.listdir(root)):
        kg_dir = os.path.join(root, kg)
        if not os.path.isdir(kg_dir):
            continue
        for name in sorted(os.listdir(kg_dir)):
            if not name.endswith(".ttl"):
                continue
            if not name.startswith("shard"):
                continue
            yield kg, os.path.join(kg_dir, name)


def _load_shards(root: str) -> Dict[str, Dict[str, Graph]]:
    shards: Dict[str, Dict[str, Graph]] = defaultdict(dict)
    for kg, path in _iter_shard_paths(root):
        g = Graph()
        g.parse(path)
        shards[kg][os.path.basename(path)] = g
    return shards


def _write_linksets(kg: str, shards: Dict[str, Graph], in_root: str, out_root: str) -> None:
    if not shards:
        return

    # Precompute subjects/objects per shard.
    shard_subjects: Dict[str, Set[str]] = {}
    shard_objects: Dict[str, Set[str]] = {}
    for shard_name, g in shards.items():
        shard_subjects[shard_name] = {str(s) for s in g.subjects(None, None)}
        shard_objects[shard_name] = {str(o) for o in g.objects(None, None)}

    # Compute linksets based on cross-shard subject/object membership.
    linksets: Dict[Tuple[str, str, str], Dict[str, int]] = defaultdict(lambda: {
        "triples": 0,
        "subjects": set(),
        "objects": set(),
    })

    shard_names = sorted(shards.keys())
    for src_name in shard_names:
        g = shards[src_name]
        for s, p, o in g:
            s_str = str(s)
            o_str = str(o)
            if o_str is None:
                continue
            for tgt_name in shard_names:
                if tgt_name == src_name:
                    continue
                if o_str in shard_subjects[tgt_name] or o_str in shard_objects[tgt_name]:
                    key = (src_name, tgt_name, str(p))
                    entry = linksets[key]
                    entry["triples"] += 1
                    entry["subjects"].add(s_str)
                    entry["objects"].add(o_str)

    # Merge linksets into each shard's VoID file.
    for shard_name in shard_names:
        in_path = os.path.join(in_root, kg, f"{shard_name[:-4]}_void.ttl")
        if not os.path.exists(in_path):
            continue
        void_graph = Graph()
        void_graph.parse(in_path)
        void_graph.bind("void", VOID)

        src_dataset = _dataset_iri(kg, shard_name)

        for (src, tgt, pred), stats in linksets.items():
            if src != shard_name:
                continue
            linkset = BNode()
            void_graph.add((linkset, RDF.type, VOID.Linkset))
            void_graph.add((linkset, VOID.subjectsTarget, src_dataset))
            void_graph.add((linkset, VOID.objectsTarget, _dataset_iri(kg, tgt)))
            void_graph.add((linkset, VOID.linkPredicate, URIRef(pred)))
            void_graph.add((linkset, VOID.triples, Literal(stats["triples"])))
            void_graph.add((linkset, VOID.distinctSubjects, Literal(len(stats["subjects"])) ))
            void_graph.add((linkset, VOID.distinctObjects, Literal(len(stats["objects"])) ))

        out_dir = os.path.join(out_root, kg)
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, f"{shard_name[:-4]}_void.ttl")
        void_graph.serialize(destination=out_path, format="turtle")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute VoID linksets across shards per dataset.")
    parser.add_argument(
        "--shards-root",
        default="spider_analyses/federated_datasets",
        help="Root folder with per-kg shard TTLs",
    )
    parser.add_argument(
        "--void-root",
        default="spider_analyses/void_descriptions",
        help="Root folder with existing VoID descriptions",
    )
    parser.add_argument(
        "--out-root",
        default="spider_analyses/void_descriptions_with_linksets",
        help="Root folder for VoID descriptions with linksets",
    )
    args = parser.parse_args()

    shards_by_kg = _load_shards(args.shards_root)
    for kg, shards in shards_by_kg.items():
        _write_linksets(kg, shards, args.void_root, args.out_root)


if __name__ == "__main__":
    main()
