import argparse
import os
from collections import defaultdict
from typing import Dict, Iterable, List, Set, Tuple

from rdflib import BNode, Graph, Literal, Namespace, URIRef
from rdflib.namespace import RDF

VOID = Namespace("http://rdfs.org/ns/void#")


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


def _add_literal(graph: Graph, subj: BNode, pred: URIRef, value: int) -> None:
    graph.add((subj, pred, Literal(value)))


def _dataset_iri(kg: str, shard_name: str) -> URIRef:
    return URIRef(f"urn:void:{kg}:{shard_name}")

def _namespace(uri: str) -> str:
    if "#" in uri:
        return uri.rsplit("#", 1)[0] + "#"
    if "/" in uri:
        return uri.rsplit("/", 1)[0] + "/"
    return uri


def _compute_void_for_shard(shard_path: str, kg: str, out_path: str) -> None:
    data = Graph()
    data.parse(shard_path)

    dataset = _dataset_iri(kg, os.path.basename(shard_path))
    out = Graph()
    out.bind("void", VOID)
    out.add((dataset, RDF.type, VOID.Dataset))

    # dataset-level stats
    subjects: Set[str] = set()
    predicates: Set[str] = set()
    objects: Set[str] = set()
    classes: Set[str] = set()
    vocabularies: Set[str] = set()
    example_resource = None

    # class membership: subject -> classes
    subject_classes: Dict[str, Set[str]] = defaultdict(set)
    for s, p, o in data:
        subjects.add(str(s))
        predicates.add(str(p))
        objects.add(str(o))
        if example_resource is None and isinstance(s, URIRef):
            example_resource = str(s)
        vocabularies.add(_namespace(str(p)))
        if p == RDF.type and isinstance(o, URIRef):
            subject_classes[str(s)].add(str(o))
            classes.add(str(o))
            vocabularies.add(_namespace(str(o)))

    out.add((dataset, VOID.triples, Literal(len(data))))
    out.add((dataset, VOID.distinctSubjects, Literal(len(subjects))))
    out.add((dataset, VOID.distinctObjects, Literal(len(objects))))
    out.add((dataset, VOID.entities, Literal(len(subjects))))
    out.add((dataset, VOID.classes, Literal(len(classes))))
    out.add((dataset, VOID.properties, Literal(len(predicates))))
    if example_resource is not None:
        out.add((dataset, VOID.exampleResource, URIRef(example_resource)))
    for vocab in sorted(vocabularies):
        out.add((dataset, VOID.vocabulary, URIRef(vocab)))

    # property partitions
    prop_triples = defaultdict(int)
    prop_subjects: Dict[str, Set[str]] = defaultdict(set)
    prop_objects: Dict[str, Set[str]] = defaultdict(set)

    # class partitions
    class_triples = defaultdict(int)
    class_subjects: Dict[str, Set[str]] = defaultdict(set)
    class_objects: Dict[str, Set[str]] = defaultdict(set)
    class_properties: Dict[str, Set[str]] = defaultdict(set)

    # nested class-property partitions
    class_prop_triples = defaultdict(int)
    class_prop_subjects: Dict[Tuple[str, str], Set[str]] = defaultdict(set)
    class_prop_objects: Dict[Tuple[str, str], Set[str]] = defaultdict(set)

    for s, p, o in data:
        s_str = str(s)
        p_str = str(p)
        o_str = str(o)

        prop_triples[p_str] += 1
        prop_subjects[p_str].add(s_str)
        prop_objects[p_str].add(o_str)

        for c in subject_classes.get(s_str, set()):
            class_triples[c] += 1
            class_subjects[c].add(s_str)
            class_objects[c].add(o_str)
            class_properties[c].add(p_str)

            key = (c, p_str)
            class_prop_triples[key] += 1
            class_prop_subjects[key].add(s_str)
            class_prop_objects[key].add(o_str)

    for p_str, count in prop_triples.items():
        part = BNode()
        out.add((dataset, VOID.propertyPartition, part))
        out.add((part, VOID.property, URIRef(p_str)))
        _add_literal(out, part, VOID.triples, count)
        _add_literal(out, part, VOID.distinctSubjects, len(prop_subjects[p_str]))
        _add_literal(out, part, VOID.distinctObjects, len(prop_objects[p_str]))

    for c_str, count in class_triples.items():
        cpart = BNode()
        out.add((dataset, VOID.classPartition, cpart))
        out.add((cpart, VOID['class'], URIRef(c_str)))
        _add_literal(out, cpart, VOID.triples, count)
        _add_literal(out, cpart, VOID.distinctSubjects, len(class_subjects[c_str]))
        _add_literal(out, cpart, VOID.distinctObjects, len(class_objects[c_str]))
        _add_literal(out, cpart, VOID.properties, len(class_properties[c_str]))

        # nested property partitions for this class
        for p_str in sorted(class_properties[c_str]):
            key = (c_str, p_str)
            ppart = BNode()
            out.add((cpart, VOID.propertyPartition, ppart))
            out.add((ppart, VOID.property, URIRef(p_str)))
            _add_literal(out, ppart, VOID.triples, class_prop_triples[key])
            _add_literal(out, ppart, VOID.distinctSubjects, len(class_prop_subjects[key]))
            _add_literal(out, ppart, VOID.distinctObjects, len(class_prop_objects[key]))

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    out.serialize(destination=out_path, format="turtle")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute VoID descriptions for each shard.")
    parser.add_argument(
        "--shards-root",
        default="spider_analyses/federated_datasets",
        help="Root folder with per-kg shard TTLs",
    )
    parser.add_argument(
        "--out-root",
        default="spider_analyses/void_descriptions",
        help="Output root folder",
    )
    args = parser.parse_args()

    for kg, shard_path in _iter_shard_paths(args.shards_root):
        shard_name = os.path.basename(shard_path)
        out_dir = os.path.join(args.out_root, kg)
        out_path = os.path.join(out_dir, f"{shard_name[:-4]}_void.ttl")
        _compute_void_for_shard(shard_path, kg, out_path)


if __name__ == "__main__":
    main()
