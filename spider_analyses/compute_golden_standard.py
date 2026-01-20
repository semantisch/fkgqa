import argparse
import json
import os
import re
import multiprocessing as mp
import signal
from typing import Any, Dict, Iterable, List, Optional

from rdflib import BNode, Graph, Literal, URIRef
from rdflib.plugins.sparql.processor import SPARQLResult


def _term_to_json(value: Any) -> Dict[str, Any]:
    if isinstance(value, URIRef):
        return {"type": "uri", "value": str(value)}
    if isinstance(value, BNode):
        return {"type": "bnode", "value": str(value)}
    if isinstance(value, Literal):
        data = {"type": "literal", "value": str(value)}
        if value.datatype:
            data["datatype"] = str(value.datatype)
        if value.language:
            data["lang"] = value.language
        return data
    return {"type": "unknown", "value": str(value)}


def _result_to_json(result: SPARQLResult) -> Dict[str, Any]:
    data: Dict[str, Any] = {
        "vars": [str(v) for v in result.vars] if result.vars else [],
        "rows": [],
    }
    for row in result:
        row_data = {}
        for var in data["vars"]:
            value = row.get(var)
            if value is None:
                continue
            row_data[var] = _term_to_json(value)
        data["rows"].append(row_data)
    return data


def _oxigraph_term_to_json(value: Any) -> Dict[str, Any]:
    from pyoxigraph import BlankNode as OxBNode
    from pyoxigraph import Literal as OxLiteral
    from pyoxigraph import NamedNode as OxURIRef

    if isinstance(value, OxURIRef):
        return {"type": "uri", "value": value.value}
    if isinstance(value, OxBNode):
        return {"type": "bnode", "value": value.value}
    if isinstance(value, OxLiteral):
        data = {"type": "literal", "value": value.value}
        if value.datatype:
            data["datatype"] = value.datatype.value
        if value.language:
            data["lang"] = value.language
        return data
    return {"type": "unknown", "value": str(value)}


def _oxigraph_result_to_json(result: Any) -> Dict[str, Any]:
    data: Dict[str, Any] = {
        "vars": [str(v) for v in result.variables] if result.variables else [],
        "rows": [],
    }
    for row in result:
        row_data = {}
        for var in data["vars"]:
            try:
                value = row.get(var)  # type: ignore[attr-defined]
            except AttributeError:
                try:
                    value = row[var]
                except Exception:
                    value = None
            if value is None:
                continue
            row_data[var] = _oxigraph_term_to_json(value)
        data["rows"].append(row_data)
    return data


def _prefix_block(prefixes: Dict[str, str]) -> str:
    if not prefixes:
        return ""
    lines = []
    for prefix, uri in sorted(prefixes.items()):
        prefix_label = prefix if prefix != ":" else ":"
        lines.append(f"PREFIX {prefix_label} <{uri}>")
    return "\n".join(lines) + "\n"


def _normalize_query(query: str, prefixes: Dict[str, str]) -> str:
    # Ensure PREFIX declarations are valid and escape invalid IRIs.
    if ":" not in prefixes:
        if re.search(r"(?<!<):[A-Za-z_]", query):
            prefixes = dict(prefixes)
            prefixes[":"] = "http://valuenet/ontop/"
    query = query.replace("\\#", "#")
    # rdflib parser is strict about a space between COUNT and '('
    query = query.replace("count( *)", "count(*)").replace("count( * )", "count(*)")
    query = query.replace("COUNT( *)", "COUNT(*)").replace("COUNT( * )", "COUNT(*)")
    # Replace IN with a single variable by equality to avoid slow/buggy evaluation.
    query = re.sub(
        r"FILTER\s*\(\s*(\?[A-Za-z0-9_]+)\s+IN\s*\(\s*(\?[A-Za-z0-9_]+)\s*\)\s*\)",
        r"FILTER(\1 = \2)",
        query,
        flags=re.IGNORECASE,
    )
    if "prefix" not in query.lower():
        query = _prefix_block(prefixes) + query
    # rdflib SPARQL parser expects 'PREFIX pfx:' form, not 'PREFIX pfx'
    query = query.replace("PREFIX owl <", "PREFIX owl: <")
    query = query.replace("PREFIX rdf <", "PREFIX rdf: <")
    query = query.replace("PREFIX rdfs <", "PREFIX rdfs: <")
    query = query.replace("PREFIX skos <", "PREFIX skos: <")
    query = query.replace("PREFIX xsd <", "PREFIX xsd: <")
    # Expand prefixed names that contain '#' into full IRIs, since they are invalid prefixed names.
    for pfx, base in prefixes.items():
        if pfx == ":":
            pattern = r"(?<![\\w:]):([A-Za-z0-9_\\-]+#[A-Za-z0-9_\\-]+)"
            query = re.sub(pattern, lambda m: f"<{base}{m.group(1)}>", query)
        else:
            pattern = rf"(?<![\\w:]){re.escape(pfx)}:([A-Za-z0-9_\\-]+#[A-Za-z0-9_\\-]+)"
            query = re.sub(pattern, lambda m: f"<{base}{m.group(1)}>", query)
    return query.strip()


class QueryTimeout(Exception):
    pass


def _query_worker(ttl_path: str, query: str, engine: str, queue: mp.Queue) -> None:
    try:
        if engine == "oxigraph":
            from pyoxigraph import RdfFormat, Store

            store = Store()
            store.load(path=ttl_path, format=RdfFormat.TURTLE)
            result = store.query(query)
            queue.put({"results": _oxigraph_result_to_json(result)})
        else:
            g = Graph()
            g.parse(ttl_path)
            result = g.query(query)
            queue.put({"results": _result_to_json(result)})
    except Exception as exc:
        queue.put({"error": str(exc)})


def _run_with_timeout(
    seconds: Optional[int],
    ttl_path: str,
    query: str,
    engine: str,
    graph: Optional[Graph] = None,
    store: Optional[Any] = None,
):
    if not seconds:
        if engine == "oxigraph":
            if store is None:
                raise ValueError("Store must be provided when no timeout is set.")
            return _oxigraph_result_to_json(store.query(query))
        if graph is None:
            raise ValueError("Graph must be provided when no timeout is set.")
        return _result_to_json(graph.query(query))
    if seconds <= 0:
        raise ValueError("Timeout must be positive.")

    queue: mp.Queue = mp.Queue()
    proc = mp.Process(target=_query_worker, args=(ttl_path, query, engine, queue))
    proc.start()
    proc.join(timeout=seconds)
    if proc.is_alive():
        proc.terminate()
        proc.join()
        raise QueryTimeout(f"Query timed out after {seconds}s")
    if queue.empty():
        raise RuntimeError("Query failed without returning results.")
    payload = queue.get()
    if "error" in payload:
        raise RuntimeError(payload["error"])
    return payload["results"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Execute full SPARQL queries over unfederated datasets.")
    parser.add_argument(
        "--ttl-root",
        default="dev_set_clean/materialized_triples",
        help="Root folder with full dataset TTLs",
    )
    parser.add_argument(
        "--queries-json",
        default="spider_analyses/dev_queries_with_ids_versions.json",
        help="Path to dev_queries_with_ids_versions.json",
    )
    parser.add_argument(
        "--out-root",
        default="spider_analyses/golden_standard_results",
        help="Output folder for golden standard results",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip queries with existing output files",
    )
    parser.add_argument(
        "--rerun-errors",
        action="store_true",
        help="Re-run queries that previously errored",
    )
    parser.add_argument(
        "--kg",
        help="Process a single dataset (kg_name)",
    )
    parser.add_argument(
        "--stop-on-error",
        action="store_true",
        help="Stop processing the dataset on the first query error",
    )
    parser.add_argument(
        "--query-timeout",
        type=int,
        help="Timeout per query in seconds (optional)",
    )
    parser.add_argument(
        "--engine",
        choices=["rdflib", "oxigraph"],
        default="rdflib",
        help="SPARQL engine to use for evaluation",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print progress for each query",
    )
    args = parser.parse_args()

    os.makedirs(args.out_root, exist_ok=True)

    with open(args.queries_json, "r") as f:
        queries = json.load(f)

    queries_by_kg: Dict[str, List[Dict[str, Any]]] = {}
    for item in queries:
        kg = item.get("kg_name")
        if not kg:
            continue
        queries_by_kg.setdefault(kg, []).append(item)

    for kg, items in sorted(queries_by_kg.items()):
        if args.kg and kg != args.kg:
            continue
        ttl_path = os.path.join(args.ttl_root, f"{kg}.ttl")
        if not os.path.exists(ttl_path):
            continue
        g = None
        store = None
        if not args.query_timeout:
            if args.engine == "oxigraph":
                try:
                    from pyoxigraph import RdfFormat, Store

                    store = Store()
                    store.load(path=ttl_path, format=RdfFormat.TURTLE)
                except Exception as exc:
                    kg_dir = os.path.join(args.out_root, kg)
                    os.makedirs(kg_dir, exist_ok=True)
                    error_path = os.path.join(kg_dir, "parse_error.json")
                    with open(error_path, "w") as f:
                        json.dump({"kg": kg, "ttl": ttl_path, "error": str(exc)}, f, indent=2, ensure_ascii=True)
                    continue
            else:
                g = Graph()
                try:
                    g.parse(ttl_path)
                except Exception as exc:
                    kg_dir = os.path.join(args.out_root, kg)
                    os.makedirs(kg_dir, exist_ok=True)
                    error_path = os.path.join(kg_dir, "parse_error.json")
                    with open(error_path, "w") as f:
                        json.dump({"kg": kg, "ttl": ttl_path, "error": str(exc)}, f, indent=2, ensure_ascii=True)
                    continue

        kg_dir = os.path.join(args.out_root, kg)
        os.makedirs(kg_dir, exist_ok=True)

        for item in items:
            qid = item.get("query_id")
            qv = item.get("question_version")
            query = item.get("query")
            if not query or qid is None or qv is None:
                continue
            out_path = os.path.join(kg_dir, f"q{qid}_v{qv}.json")
            if args.skip_existing and os.path.exists(out_path):
                continue
            if args.rerun_errors and os.path.exists(out_path):
                try:
                    with open(out_path, "r") as existing:
                        existing_payload = json.load(existing)
                    if "error" not in existing_payload:
                        continue
                except Exception:
                    pass
            payload = {
                "kg": kg,
                "query_id": qid,
                "question_version": qv,
                "question": item.get("question"),
                "query": query,
            }
            try:
                if args.verbose:
                    print(f"[{kg}] q{qid}_v{qv}")
                prefixes = item.get("prefixes") or {}
                query = _normalize_query(query, prefixes)
                payload["results"] = _run_with_timeout(
                    args.query_timeout,
                    ttl_path,
                    query,
                    args.engine,
                    graph=g,
                    store=store,
                )
            except Exception as exc:
                payload["error"] = str(exc)
            with open(out_path, "w") as f:
                json.dump(payload, f, indent=2, ensure_ascii=True)
            if args.stop_on_error and "error" in payload:
                return


if __name__ == "__main__":
    main()
