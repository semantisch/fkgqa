import argparse
import json
import logging
import os
import re
import textwrap
import warnings
from collections import Counter
from typing import Iterable, List, Dict, Any, Optional, Tuple

from rdflib.plugins.sparql.parser import parseQuery
from rdflib.plugins.sparql.algebra import translateQuery
from rdflib.plugins.sparql.parserutils import CompValue
from rdflib import Graph
from rdflib.namespace import RDFS
from rdflib.term import Variable, URIRef, Literal, BNode

# rdflib warns on IRIs with '#' in local names; suppress to keep output clean.
warnings.filterwarnings(
    "ignore",
    message=".*does not look like a valid URI.*",
)
logging.getLogger("rdflib").setLevel(logging.ERROR)
logging.getLogger("rdflib.term").setLevel(logging.ERROR)

DEFAULT_PREFIXES = {
    "rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
    "rdfs": "http://www.w3.org/2000/01/rdf-schema#",
    "owl": "http://www.w3.org/2002/07/owl#",
    "skos": "http://www.w3.org/2004/02/skos/core#",
    "xsd": "http://www.w3.org/2001/XMLSchema#",
}

SCRIPT_GUIDE = """\
SPARQL Query Analysis Script

Tasks (use --task multiple times):
- assign_ids_versions: add query_id + question_version based on normalized query text.
- add_operators: add operators list based on keyword detection.
- add_triple_counts: count triple patterns via rdflib algebra.
- add_parsed_algebra: add parsed_algebra (JSON algebra tree).
- add_variable_usage: add variable_usage with used/projected variables.
- add_triple_patterns: add triple_patterns (s/p/o + term types + algebra_path).
- add_triple_graph: add triple_pattern_graph_edges (edge list from triples).
- add_join_variables: add join_variables (vars appearing in 2+ triple patterns).
- add_sharding_susceptibility: add sharding_susceptibility annotations.
- add_applicability: add applicability annotations for sharding strategies.
- export_algebra: write parsed algebra + related fields to a separate JSON file.
- export_sharding_applicability: write applicability annotations to a separate JSON file.
- visualize_query_graph: render a graph image for a single query_id.
- add_prefixes_from_ttl: add prefixes from KG TTL files to each query item.

Examples:
python3 sparql_query_analysis.py --input spider_analyses/dev_queries_with_ids_versions.json --task add_triple_counts
python3 sparql_query_analysis.py --input spider_analyses/dev_queries_with_ids_versions.json --task visualize_query_graph --query-id 42 --graph-format png
python3 sparql_query_analysis.py --input spider_analyses/dev_queries_with_ids_versions.json --task add_prefixes_from_ttl --ttl-dir dev_set_clean/materialized_triples

Notes:
- visualize_query_graph needs: pip install networkx matplotlib
"""

####### IO HELPERS #######


def load_json(path: str) -> List[Dict[str, Any]]:
    with open(path, "r") as f:
        return json.load(f)


def save_json(path: str, data: List[Dict[str, Any]]) -> None:
    with open(path, "w") as f:
        json.dump(data, f, indent=2, ensure_ascii=True)


####### NORMALIZATION #######

def normalize_query(query: str) -> str:
    return re.sub(r"\s+", " ", query.strip())


####### BASIC AUGMENTATIONS #######

def assign_query_ids_versions(
    data: List[Dict[str, Any]],
    query_key: str = "query",
    id_key: str = "query_id",
    version_key: str = "question_version",
) -> List[Dict[str, Any]]:
    query_id_map: Dict[str, int] = {}
    version_counters: Dict[int, int] = {}
    next_id = 1
    for item in data:
        q = normalize_query(item.get(query_key, ""))
        if q not in query_id_map:
            query_id_map[q] = next_id
            next_id += 1
        qid = query_id_map[q]
        version_counters[qid] = version_counters.get(qid, 0) + 1
        item[id_key] = qid
        item[version_key] = version_counters[qid]
    return data


####### OPERATOR DETECTION #######

def add_operators(
    data: List[Dict[str, Any]],
    query_key: str = "query",
    operators_key: str = "operators",
    operator_list: Optional[Iterable[str]] = None,
) -> List[Dict[str, Any]]:
    ops = list(operator_list) if operator_list else [
        "SELECT", "DISTINCT", "WHERE", "FILTER",
        "GROUP BY", "ORDER BY", "LIMIT", "OFFSET", "HAVING",
        "UNION", "OPTIONAL", "MINUS", "EXISTS", "NOT EXISTS",
        "COUNT", "AVG", "MIN", "MAX", "SUM",
        "ASC", "DESC", "IN", "CONTAINS", "REGEX", "BOUND",
    ]
    patterns = [(op, re.compile(r"\b" + re.escape(op) + r"\b", re.IGNORECASE)) for op in ops]
    for item in data:
        q = item.get(query_key, "")
        found = [op for op, pat in patterns if pat.search(q)]
        item[operators_key] = found
    return data


####### TRIPLE PATTERN COUNTING #######

def _count_triples_from_algebra(node: Any) -> int:
    if isinstance(node, CompValue):
        if node.name == "BGP" and hasattr(node, "triples"):
            return len(node.triples)
        return sum(_count_triples_from_algebra(v) for v in node.values())
    if isinstance(node, dict):
        return sum(_count_triples_from_algebra(v) for v in node.values())
    if isinstance(node, (list, tuple, set)):
        return sum(_count_triples_from_algebra(v) for v in node)
    return 0


####### ALGEBRA SERIALIZATION #######

def _term_to_str(term: Any) -> str:
    if isinstance(term, Variable):
        return f"?{term}"
    if isinstance(term, URIRef):
        return str(term)
    if isinstance(term, Literal):
        return term.n3()
    if isinstance(term, BNode):
        return f"_:{term}"
    return str(term)


def _term_type(term: Any) -> str:
    if isinstance(term, Variable):
        return "variable"
    if isinstance(term, URIRef):
        return "iri"
    if isinstance(term, Literal):
        return "literal"
    if isinstance(term, BNode):
        return "bnode"
    return "unknown"


def _algebra_to_json(node: Any) -> Any:
    if isinstance(node, CompValue):
        out: Dict[str, Any] = {"type": node.name}
        for k, v in node.items():
            out[k] = _algebra_to_json(v)
        return out
    if isinstance(node, dict):
        return {k: _algebra_to_json(v) for k, v in node.items()}
    if isinstance(node, (list, tuple, set)):
        return [_algebra_to_json(v) for v in node]
    if isinstance(node, (Variable, URIRef, Literal, BNode)):
        return _term_to_str(node)
    return node


####### VARIABLE EXTRACTION #######

def _collect_projected_vars(node: Any) -> List[str]:
    vars_out: List[str] = []
    if isinstance(node, CompValue):
        if "PV" in node and isinstance(node["PV"], list):
            vars_out.extend(_term_to_str(v) for v in node["PV"])
        for v in node.values():
            vars_out.extend(_collect_projected_vars(v))
    elif isinstance(node, dict):
        for v in node.values():
            vars_out.extend(_collect_projected_vars(v))
    elif isinstance(node, (list, tuple, set)):
        for v in node:
            vars_out.extend(_collect_projected_vars(v))
    return vars_out


def _collect_used_vars(node: Any) -> List[str]:
    vars_out: List[str] = []
    if isinstance(node, CompValue):
        if "_vars" in node and isinstance(node["_vars"], set):
            vars_out.extend(_term_to_str(v) for v in node["_vars"])
        for v in node.values():
            vars_out.extend(_collect_used_vars(v))
    elif isinstance(node, dict):
        for v in node.values():
            vars_out.extend(_collect_used_vars(v))
    elif isinstance(node, (list, tuple, set)):
        for v in node:
            vars_out.extend(_collect_used_vars(v))
    return vars_out


####### TRIPLE PATTERN EXTRACTION #######

def _collect_triples_with_path(node: Any, path: Optional[List[str]] = None) -> List[Dict[str, Any]]:
    path = path or []
    triples: List[Dict[str, Any]] = []
    if isinstance(node, CompValue):
        next_path = path + [node.name]
        if node.name == "BGP" and hasattr(node, "triples"):
            for s, p, o in node.triples:
                triples.append({
                    "subject": _term_to_str(s),
                    "predicate": _term_to_str(p),
                    "object": _term_to_str(o),
                    "subject_type": _term_type(s),
                    "predicate_type": _term_type(p),
                    "object_type": _term_type(o),
                    "algebra_path": next_path,
                })
        for v in node.values():
            triples.extend(_collect_triples_with_path(v, next_path))
    elif isinstance(node, dict):
        for v in node.values():
            triples.extend(_collect_triples_with_path(v, path))
    elif isinstance(node, (list, tuple, set)):
        for v in node:
            triples.extend(_collect_triples_with_path(v, path))
    return triples


def _extract_join_variables_from_triples(triples: List[Dict[str, Any]]) -> Dict[str, Any]:
    counts: Counter[str] = Counter()
    for t in triples:
        for role in ("subject", "predicate", "object"):
            term = t.get(role)
            if isinstance(term, str) and term.startswith("?"):
                counts[term] += 1
    join_vars = sorted([var for var, count in counts.items() if count >= 2])
    return {
        "variables": join_vars,
        "counts": {var: counts[var] for var in join_vars},
    }


def _iri_namespace(iri: str) -> str:
    if "#" in iri:
        return iri.rsplit("#", 1)[0] + "#"
    if "/" in iri:
        return iri.rsplit("/", 1)[0] + "/"
    return iri


def _owl_path_for_kg(owl_dir: str, kg_name: Optional[str]) -> Optional[str]:
    if not owl_dir or not kg_name:
        return None
    candidate = os.path.join(
        owl_dir,
        f"bootstrapper.spider_{kg_name}",
        f"mpboot_spider_{kg_name}.owl",
    )
    if os.path.exists(candidate):
        return candidate
    return None


def _load_predicate_domains_ranges(owl_path: str) -> Dict[str, Dict[str, set[str]]]:
    pred_map: Dict[str, Dict[str, set[str]]] = {}
    if not owl_path or not os.path.exists(owl_path):
        return pred_map
    g = Graph()
    g.parse(owl_path)
    for pred, _, domain in g.triples((None, RDFS.domain, None)):
        if isinstance(pred, URIRef) and isinstance(domain, URIRef):
            pred_map.setdefault(str(pred), {"domain": set(), "range": set()})
            pred_map[str(pred)]["domain"].add(str(domain))
    for pred, _, range_obj in g.triples((None, RDFS.range, None)):
        if isinstance(pred, URIRef) and isinstance(range_obj, URIRef):
            pred_map.setdefault(str(pred), {"domain": set(), "range": set()})
            pred_map[str(pred)]["range"].add(str(range_obj))
    return pred_map


####### PARSING HELPERS #######

def _ensure_prefixes(query: str, prefixes: Optional[Dict[str, str]] = None) -> str:
    if re.search(r"(?im)^\\s*prefix\\b", query):
        return query
    if prefixes and ":" in prefixes:
        return f"PREFIX : <{prefixes[':']}>\n" + query
    # Add a default empty prefix so `:local` names parse correctly.
    return "PREFIX : <http://example.org/>\n" + query


def _extract_prefixes(query: str) -> Dict[str, str]:
    prefixes: Dict[str, str] = {}
    for match in re.finditer(r"(?im)^\\s*prefix\\s+(\\w+):\\s*<([^>]+)>", query):
        prefixes[match.group(1)] = match.group(2)
    return prefixes


def _shorten_iri(iri: str, prefixes: Dict[str, str]) -> str:
    for prefix, uri in prefixes.items():
        if iri.startswith(uri):
            local = iri[len(uri):]
            if prefix == ":":
                return f":{local}"
            return f"{prefix}:{local}"
    return iri


def _extract_prefixes_from_ttl(ttl_path: str) -> Dict[str, str]:
    prefixes: Dict[str, str] = {}
    if not os.path.exists(ttl_path):
        return prefixes
    with open(ttl_path, "r") as f:
        for line in f:
            m = re.match(r"\\s*@prefix\\s+(\\w+):\\s*<([^>]+)>\\s*\\.", line, re.IGNORECASE)
            if m:
                prefixes[m.group(1)] = m.group(2)
                continue
            m = re.match(r"\\s*@base\\s+<([^>]+)>\\s*\\.", line, re.IGNORECASE)
            if m:
                prefixes[":"] = m.group(1)
    if prefixes:
        return prefixes
    # Infer a default prefix from N-Triples-style data when no @prefix/@base exists.
    base_counter: Counter[str] = Counter()
    with open(ttl_path, "r") as f:
        for i, line in enumerate(f):
            if i >= 5000:
                break
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if not line.startswith("<"):
                continue
            parts = line.split(" ", 2)
            if len(parts) < 2:
                continue
            pred = parts[1]
            if not (pred.startswith("<") and pred.endswith(">")):
                continue
            pred_iri = pred[1:-1]
            if "/" not in pred_iri:
                continue
            base = pred_iri.rsplit("/", 1)[0] + "/"
            base_counter[base] += 1
    if base_counter:
        prefixes[":"] = base_counter.most_common(1)[0][0]
    return prefixes


def count_triple_patterns(query: str, prefixes: Optional[Dict[str, str]] = None) -> int:
    query = _ensure_prefixes(query, prefixes)
    parsed = parseQuery(query)
    qobj = translateQuery(parsed)
    return _count_triples_from_algebra(qobj.algebra)


def _edge_context_from_path(path: List[str]) -> List[str]:
    ctx = []
    if "LeftJoin" in path:
        ctx.append("OPTIONAL")
    if "Union" in path:
        ctx.append("UNION")
    if "Minus" in path:
        ctx.append("MINUS")
    return ctx


def _query_type_from_algebra(algebra: Any) -> str:
    if isinstance(algebra, CompValue):
        return algebra.name
    return "Query"


def _extract_aggregation_aliases(query: str) -> Dict[str, List[str]]:
    agg_map: Dict[str, List[str]] = {}
    pattern = re.compile(r"(?i)\b(count|avg|min|max|sum)\s*\([^)]*\)\s+as\s+(\?[A-Za-z_][\w]*)")
    for func, var in pattern.findall(query):
        agg_map.setdefault(var, []).append(func.upper())
    return agg_map


def _extract_aggregations(query: str) -> List[str]:
    funcs = set(m.group(1).upper() for m in re.finditer(r"(?i)\b(count|avg|min|max|sum)\s*\(", query))
    return sorted(funcs)


def _extract_filters(query: str) -> List[Tuple[str, set[str]]]:
    filters: List[Tuple[str, set[str]]] = []
    for m in re.finditer(r"(?is)\bfilter\s*\(([^)]*)\)", query):
        expr = re.sub(r"\s+", " ", m.group(1).strip())
        vars_in_expr = set(re.findall(r"\?[A-Za-z_]\w*", expr))
        filters.append((expr, vars_in_expr))
    return filters


def _extract_bindings(query: str) -> List[Tuple[str, set[str]]]:
    bindings: List[Tuple[str, set[str]]] = []
    for m in re.finditer(r"(?is)\bbind\s*\(([^)]*)\s+as\s+(\?[A-Za-z_]\w*)\)", query):
        expr = re.sub(r"\s+", " ", m.group(1).strip())
        var = m.group(2)
        vars_in_expr = set(re.findall(r"\?[A-Za-z_]\w*", expr))
        vars_in_expr.add(var)
        bindings.append((f"BIND: {expr} AS {var}", vars_in_expr))
    return bindings


def _extract_having(query: str) -> List[Tuple[str, set[str]]]:
    havings: List[Tuple[str, set[str]]] = []
    for m in re.finditer(r"(?is)\bhaving\s*\(([^)]*)\)", query):
        expr = re.sub(r"\s+", " ", m.group(1).strip())
        vars_in_expr = set(re.findall(r"\?[A-Za-z_]\w*", expr))
        havings.append((f"HAVING: {expr}", vars_in_expr))
    return havings


def _extract_group_by(query: str) -> set[str]:
    vars_set: set[str] = set()
    m = re.search(r"(?is)\bgroup\s+by\s+(.+?)(?:\border\s+by\b|\bhaving\b|\blimit\b|\boffset\b|$)", query)
    if not m:
        return vars_set
    clause = m.group(1)
    vars_set.update(re.findall(r"(?is)(\?[A-Za-z_]\w*)", clause))
    return vars_set


def _extract_limit_offset(query: str) -> List[str]:
    badges: List[str] = []
    m = re.search(r"(?is)\blimit\s+(\d+)", query)
    if m:
        badges.append(f"LIMIT {m.group(1)}")
    m = re.search(r"(?is)\boffset\s+(\d+)", query)
    if m:
        badges.append(f"OFFSET {m.group(1)}")
    return badges


def _extract_values_vars(query: str) -> set[str]:
    vars_set: set[str] = set()
    for m in re.finditer(r"(?is)\bvalues\s+([^\{]+)\{", query):
        vars_set.update(re.findall(r"(?is)(\?[A-Za-z_]\w*)", m.group(1)))
    return vars_set


def _extract_bind_targets(query: str) -> set[str]:
    targets: set[str] = set()
    for m in re.finditer(r"(?is)\bbind\s*\([^)]*\s+as\s+(\?[A-Za-z_]\w*)\)", query):
        targets.add(m.group(1))
    return targets


def _extract_order_by(query: str) -> Dict[str, str]:
    order_map: Dict[str, str] = {}
    m = re.search(r"(?is)\border\s+by\s+(.+?)(?:\blimit\b|\boffset\b|\bgroup\s+by\b|\bhaving\b|$)", query)
    if not m:
        return order_map
    clause = m.group(1)
    for dir_kw, var in re.findall(r"(?is)\b(asc|desc)\s*\(\s*(\?[A-Za-z_]\w*)\s*\)", clause):
        order_map[var] = dir_kw.upper()
    for var in re.findall(r"(?is)(\?[A-Za-z_]\w*)", clause):
        order_map.setdefault(var, "ASC")
    return order_map


def _has_distinct(query: str) -> bool:
    return re.search(r"(?is)\bselect\s+distinct\b", query) is not None


def _badge_color(label: str) -> str:
    label_upper = label.upper()
    if label_upper.startswith("SELECT"):
        return "#C6F6D5"
    if label_upper.startswith("ORDER BY"):
        return "#BEE3F8"
    if label_upper.startswith("GROUP BY"):
        return "#FBD38D"
    if label_upper.startswith("VALUES"):
        return "#B2F5EA"
    if label_upper.startswith("LIMIT") or label_upper.startswith("OFFSET"):
        return "#FDE68A"
    if label_upper.startswith("COUNT") or label_upper.startswith("AVG") or label_upper.startswith("MIN") or label_upper.startswith("MAX") or label_upper.startswith("SUM"):
        return "#FED7D7"
    if label_upper.startswith("FILTER"):
        return "#FEEBC8"
    if label_upper.startswith("BIND"):
        return "#E9D8FD"
    if label_upper.startswith("HAVING"):
        return "#FBD38D"
    if label_upper.startswith("EXISTS") or label_upper.startswith("NOT EXISTS"):
        return "#E2E8F0"
    if label_upper.startswith("IN") or label_upper.startswith("NOT IN"):
        return "#E6FFFA"
    if label_upper.startswith("REGEX") or label_upper.startswith("CONTAINS") or label_upper.startswith("BOUND") or label_upper.startswith("LANG"):
        return "#FEEBC8"
    if label_upper in {"OPTIONAL", "UNION", "MINUS"}:
        return "#E2E8F0"
    return "#EDF2F7"


def _format_query_for_legend(query: str, width: int = 80) -> List[str]:
    keywords = [
        "select", "distinct", "where", "optional", "union", "minus", "filter",
        "group by", "order by", "having", "limit", "offset", "bind",
    ]
    q = re.sub(r"\s+", " ", query.strip())
    # Split triple patterns on '.' only inside braces, avoiding literals and IRIs.
    out = []
    brace_depth = 0
    in_single = False
    in_double = False
    in_angle = False
    escape = False
    for ch in q:
        if escape:
            out.append(ch)
            escape = False
            continue
        if ch == "\\":
            out.append(ch)
            escape = True
            continue
        if ch == "<" and not in_single and not in_double:
            in_angle = True
        elif ch == ">" and in_angle:
            in_angle = False
        elif ch == "'" and not in_double and not in_angle:
            in_single = not in_single
        elif ch == '"' and not in_single and not in_angle:
            in_double = not in_double
        if ch == "{" and not in_single and not in_double and not in_angle:
            brace_depth += 1
        elif ch == "}" and not in_single and not in_double and not in_angle:
            brace_depth = max(brace_depth - 1, 0)
        if ch == "." and brace_depth > 0 and not in_single and not in_double and not in_angle:
            out.append(" .\n")
        else:
            out.append(ch)
    q = "".join(out)
    for kw in sorted(keywords, key=len, reverse=True):
        q = re.sub(rf"(?i)\\b{re.escape(kw)}\\b", f"\\n{kw.upper()}", q)
    q = q.replace("{", "\n{\n").replace("}", "\n}\n")
    lines = [line.strip() for line in q.splitlines() if line.strip()]
    formatted: List[str] = []
    indent = 0
    for line in lines:
        if line == "}":
            indent = max(indent - 2, 0)
        prefix = " " * indent
        for wrapped in textwrap.wrap(line, width=width):
            formatted.append(prefix + wrapped)
        if line == "{":
            indent += 2
    return formatted


####### DATA AUGMENTATIONS #######

def add_number_of_triple_patterns(
    data: List[Dict[str, Any]],
    query_key: str = "query",
    count_key: str = "number_of_triple_patterns",
) -> List[Dict[str, Any]]:
    for item in data:
        q = item.get(query_key, "")
        try:
            item[count_key] = count_triple_patterns(q, item.get("prefixes"))
        except Exception:
            # Keep processing even if a query can't be parsed.
            item[count_key] = None
    return data


def add_parsed_algebra(
    data: List[Dict[str, Any]],
    query_key: str = "query",
    algebra_key: str = "parsed_algebra",
) -> List[Dict[str, Any]]:
    for item in data:
        q = item.get(query_key, "")
        try:
            qobj = translateQuery(parseQuery(_ensure_prefixes(q, item.get("prefixes"))))
            item[algebra_key] = _algebra_to_json(qobj.algebra)
        except Exception:
            item[algebra_key] = None
    return data


def add_variable_usage(
    data: List[Dict[str, Any]],
    query_key: str = "query",
    vars_key: str = "variable_usage",
) -> List[Dict[str, Any]]:
    for item in data:
        q = item.get(query_key, "")
        try:
            qobj = translateQuery(parseQuery(_ensure_prefixes(q, item.get("prefixes"))))
            used = sorted(set(_collect_used_vars(qobj.algebra)))
            projected = sorted(set(_collect_projected_vars(qobj.algebra)))
            item[vars_key] = {
                "used": used,
                "projected": projected,
            }
        except Exception:
            item[vars_key] = None
    return data


def add_triple_patterns(
    data: List[Dict[str, Any]],
    query_key: str = "query",
    triples_key: str = "triple_patterns",
) -> List[Dict[str, Any]]:
    for item in data:
        q = item.get(query_key, "")
        try:
            qobj = translateQuery(parseQuery(_ensure_prefixes(q, item.get("prefixes"))))
            item[triples_key] = _collect_triples_with_path(qobj.algebra)
        except Exception:
            item[triples_key] = None
    return data


def add_join_variables(
    data: List[Dict[str, Any]],
    query_key: str = "query",
    join_key: str = "join_variables",
) -> List[Dict[str, Any]]:
    for item in data:
        q = item.get(query_key, "")
        try:
            qobj = translateQuery(parseQuery(_ensure_prefixes(q, item.get("prefixes"))))
            triples = _collect_triples_with_path(qobj.algebra)
            item[join_key] = _extract_join_variables_from_triples(triples)
        except Exception:
            item[join_key] = None
    return data


def add_sharding_susceptibility(
    data: List[Dict[str, Any]],
    query_key: str = "query",
    out_key: str = "sharding_susceptibility",
    owl_dir: Optional[str] = None,
    kg_key: str = "kg_name",
) -> List[Dict[str, Any]]:
    rdf_type = "http://www.w3.org/1999/02/22-rdf-syntax-ns#type"
    owl_cache: Dict[str, Dict[str, Dict[str, set[str]]]] = {}
    for item in data:
        q = item.get(query_key, "")
        kg_name = item.get(kg_key)
        try:
            qobj = translateQuery(parseQuery(_ensure_prefixes(q, item.get("prefixes"))))
            triples = _collect_triples_with_path(qobj.algebra)
        except Exception:
            item[out_key] = None
            continue

        join_info = _extract_join_variables_from_triples(triples)
        join_vars = set(join_info["variables"])

        if kg_name not in owl_cache:
            owl_path = _owl_path_for_kg(owl_dir, kg_name)
            owl_cache[kg_name] = _load_predicate_domains_ranges(owl_path) if owl_path else {}
        predicate_domains_ranges = owl_cache.get(kg_name) or {}

        pred_by_join_var: Dict[str, set[str]] = {}
        predicate_set: set[str] = set()
        entity_join_vars: set[str] = set()
        entity_vars: set[str] = set()
        class_candidates: List[str] = []
        class_subjects: List[Dict[str, str]] = []
        inferred_classes_by_var: Dict[str, set[str]] = {}
        inferred_class_sources: List[Dict[str, Any]] = []

        for t in triples:
            s = t.get("subject")
            p = t.get("predicate")
            o = t.get("object")
            if isinstance(p, str):
                predicate_set.add(p)
            for term in (s, o):
                if isinstance(term, str) and term.startswith("?"):
                    entity_vars.add(term)
                    if term in join_vars:
                        entity_join_vars.add(term)
                        pred_by_join_var.setdefault(term, set())
                        if isinstance(p, str):
                            pred_by_join_var[term].add(p)
            if p == rdf_type and isinstance(o, str):
                class_candidates.append(o)
                if isinstance(s, str):
                    class_subjects.append({"subject": s, "class": o})
                    if s.startswith("?"):
                        inferred_classes_by_var.setdefault(s, set()).add(o)
                        inferred_class_sources.append({
                            "variable": s,
                            "class": o,
                            "source": "rdf:type",
                        })
            if isinstance(p, str) and p in predicate_domains_ranges:
                doms = predicate_domains_ranges[p].get("domain") or set()
                rngs = predicate_domains_ranges[p].get("range") or set()
                if isinstance(s, str) and s.startswith("?"):
                    for d in doms:
                        inferred_classes_by_var.setdefault(s, set()).add(d)
                        inferred_class_sources.append({
                            "variable": s,
                            "class": d,
                            "source": "domain",
                            "predicate": p,
                        })
                if isinstance(o, str) and o.startswith("?"):
                    for r in rngs:
                        inferred_classes_by_var.setdefault(o, set()).add(r)
                        inferred_class_sources.append({
                            "variable": o,
                            "class": r,
                            "source": "range",
                            "predicate": p,
                        })

        predicate_susceptible = any(len(preds) >= 2 for preds in pred_by_join_var.values())
        inferred_class_set = set().union(*inferred_classes_by_var.values()) if inferred_classes_by_var else set()
        class_susceptible = len(inferred_class_set) >= 2
        entity_susceptible = len(inferred_class_set) >= 1

        predicate_params = {
            "predicate_candidates": sorted(predicate_set),
            "join_var_predicates": [
                {"variable": var, "predicates": sorted(preds)}
                for var, preds in sorted(pred_by_join_var.items())
                if len(preds) >= 2
            ],
            "predicate_namespaces": sorted({_iri_namespace(p) for p in predicate_set}),
        }
        class_params = {
            "class_candidates": sorted(set(class_candidates)),
            "class_subjects": class_subjects,
            "inferred_classes": sorted(inferred_class_set),
            "inferred_class_count": len(inferred_class_set),
            "inferred_classes_by_variable": {
                var: sorted(classes) for var, classes in sorted(inferred_classes_by_var.items())
            },
            "inferred_class_sources": inferred_class_sources,
        }
        entity_params = {
            "entity_classes": sorted(inferred_class_set),
            "entity_class_count": len(inferred_class_set),
        }

        item[out_key] = {
            "predicate_sharding": {
                "susceptible": predicate_susceptible,
                "parameters": predicate_params,
            },
            "class_sharding": {
                "susceptible": class_susceptible,
                "parameters": class_params,
            },
            "entity_sharding": {
                "susceptible": entity_susceptible,
                "parameters": entity_params,
            },
        }
    return data


def add_join_graph_edges(
    data: List[Dict[str, Any]],
    query_key: str = "query",
    graph_key: str = "triple_pattern_graph_edges",
) -> List[Dict[str, Any]]:
    for item in data:
        q = item.get(query_key, "")
        try:
            qobj = translateQuery(parseQuery(_ensure_prefixes(q, item.get("prefixes"))))
            triples = _collect_triples_with_path(qobj.algebra)
            edges = []
            for t in triples:
                edges.append({
                    "from": t["subject"],
                    "to": t["object"],
                    "predicate": t["predicate"],
                    "from_type": t["subject_type"],
                    "to_type": t["object_type"],
                    "algebra_path": t["algebra_path"],
                })
            item[graph_key] = edges
        except Exception:
            item[graph_key] = None
    return data


def add_prefixes_from_ttl(
    data: List[Dict[str, Any]],
    ttl_dir: str,
    kg_key: str = "kg_name",
    prefixes_key: str = "prefixes",
) -> List[Dict[str, Any]]:
    cache: Dict[str, Dict[str, str]] = {}
    for item in data:
        kg = item.get(kg_key)
        if not kg:
            item[prefixes_key] = None
            continue
        if kg not in cache:
            ttl_path = os.path.join(ttl_dir, f"{kg}.ttl")
            cache[kg] = _extract_prefixes_from_ttl(ttl_path)
        prefixes = dict(DEFAULT_PREFIXES)
        prefixes.update(cache[kg])
        item[prefixes_key] = prefixes
    return data


def add_applicability(
    data: List[Dict[str, Any]],
    query_key: str = "query",
    out_key: str = "applicability",
    owl_dir: Optional[str] = None,
    kg_key: str = "kg_name",
) -> List[Dict[str, Any]]:
    owl_cache: Dict[str, Dict[str, Dict[str, set[str]]]] = {}
    for item in data:
        q = item.get(query_key, "")
        kg_name = item.get(kg_key)
        try:
            qobj = translateQuery(parseQuery(_ensure_prefixes(q, item.get("prefixes"))))
            triples = _collect_triples_with_path(qobj.algebra)
        except Exception:
            item[out_key] = None
            continue

        if kg_name not in owl_cache:
            owl_path = _owl_path_for_kg(owl_dir, kg_name)
            owl_cache[kg_name] = _load_predicate_domains_ranges(owl_path) if owl_path else {}
        predicate_domains_ranges = owl_cache.get(kg_name) or {}

        predicate_iris: set[str] = set()
        subject_vars: set[str] = set()
        inferred_classes: set[str] = set()

        for t in triples:
            s = t.get("subject")
            p = t.get("predicate")
            o = t.get("object")
            if t.get("predicate_type") == "iri" and isinstance(p, str):
                predicate_iris.add(p)
            if t.get("subject_type") == "variable" and isinstance(s, str):
                subject_vars.add(s)
            if p == "http://www.w3.org/1999/02/22-rdf-syntax-ns#type" and isinstance(o, str):
                inferred_classes.add(o)
            if isinstance(p, str) and p in predicate_domains_ranges:
                doms = predicate_domains_ranges[p].get("domain") or set()
                rngs = predicate_domains_ranges[p].get("range") or set()
                inferred_classes.update(doms)
                inferred_classes.update(rngs)

        item[out_key] = {
            "vertical_predicate": {
                "applicable": len(predicate_iris) >= 2,
                "predicate_count": len(predicate_iris),
                "predicate_iris": sorted(predicate_iris),
            },
            "semantic_class": {
                "applicable": len(inferred_classes) >= 2,
                "class_count": len(inferred_classes),
                "inferred_classes": sorted(inferred_classes),
            },
            "horizontal": {
                "applicable": len(subject_vars) >= 1 and len(inferred_classes) >= 1,
                "subject_variable_count": len(subject_vars),
                "subject_variables": sorted(subject_vars),
                "inferred_classes": sorted(inferred_classes),
            },
        }
    return data


def build_sharding_summary(
    data: List[Dict[str, Any]],
    kg_key: str = "kg_name",
    susceptibility_key: str = "sharding_susceptibility",
) -> Dict[str, Any]:
    summary: Dict[str, Any] = {"datasets": {}}
    seen_queries: Dict[str, set[int]] = {}
    for item in data:
        kg = item.get(kg_key) or "unknown"
        qid = item.get("query_id")
        if kg not in seen_queries:
            seen_queries[kg] = set()
        if isinstance(qid, int):
            if qid in seen_queries[kg]:
                continue
            seen_queries[kg].add(qid)
        ds = summary["datasets"].setdefault(
            kg,
            {
                "total_queries": 0,
                "predicate_susceptible": 0,
                "class_susceptible": 0,
                "entity_susceptible": 0,
                "missing_susceptibility": 0,
                "minimal_shards": {},
            },
        )
        ds["total_queries"] += 1
        susc = item.get(susceptibility_key)
        if not susc:
            ds["missing_susceptibility"] += 1
            continue
        if susc.get("predicate_sharding", {}).get("susceptible"):
            ds["predicate_susceptible"] += 1
        if susc.get("class_sharding", {}).get("susceptible"):
            ds["class_susceptible"] += 1
        if susc.get("entity_sharding", {}).get("susceptible"):
            ds["entity_susceptible"] += 1

    for kg, ds in summary["datasets"].items():
        total = ds["total_queries"] or 1
        ds["predicate_susceptible_pct"] = round(100.0 * ds["predicate_susceptible"] / total, 2)
        ds["class_susceptible_pct"] = round(100.0 * ds["class_susceptible"] / total, 2)
        ds["entity_susceptible_pct"] = round(100.0 * ds["entity_susceptible"] / total, 2)
        ds["missing_susceptibility_pct"] = round(100.0 * ds["missing_susceptibility"] / total, 2)

        predicate_sets, predicate_blocking, predicate_params = _extract_strategy_sets(
            data,
            kg,
            susceptibility_key,
            "predicate_sharding",
            "predicate_candidates",
        )
        class_sets, class_blocking, class_params = _extract_strategy_sets(
            data,
            kg,
            susceptibility_key,
            "class_sharding",
            "inferred_classes",
        )
        entity_sets, entity_blocking, entity_params = _extract_strategy_sets(
            data,
            kg,
            susceptibility_key,
            "entity_sharding",
            "entity_classes",
        )
        blocking_ids: List[int] = []
        seen_query_ids: set[int] = set()
        for item in data:
            if item.get("kg_name") != kg:
                continue
            qid = item.get("query_id")
            if not isinstance(qid, int):
                continue
            if qid in seen_query_ids:
                continue
            seen_query_ids.add(qid)
            susc = item.get(susceptibility_key) or {}
            predicate_params_local = susc.get("predicate_sharding", {}).get("parameters", {}).get("predicate_candidates") or []
            class_params_local = susc.get("class_sharding", {}).get("parameters", {}).get("inferred_classes") or []
            entity_params_local = susc.get("entity_sharding", {}).get("parameters", {}).get("entity_classes") or []
            if len({p for p in predicate_params_local if isinstance(p, str)}) >= 2:
                continue
            if len({p for p in class_params_local if isinstance(p, str)}) >= 2:
                continue
            if len({p for p in entity_params_local if isinstance(p, str)}) >= 2:
                continue
            blocking_ids.append(qid)
        ds["minimal_shards"]["predicate_sharding"] = {
            **_compute_min_shards(predicate_sets, predicate_params),
            "blocking_queries": predicate_blocking,
        }
        ds["minimal_shards"]["class_sharding"] = {
            **_compute_min_shards(class_sets, class_params),
            "blocking_queries": class_blocking,
        }
        ds["minimal_shards"]["entity_sharding"] = {
            **_compute_min_shards(entity_sets, entity_params),
            "blocking_queries": entity_blocking,
        }
        combined_sets, combined_blocking, combined_params, combined_usage, combined_param_info = _select_combined_sets(
            data,
            kg,
            susceptibility_key,
        )
        ds["minimal_shards"]["combined_strategy"] = {
            **_compute_min_shards(combined_sets, combined_params),
            "blocking_queries": combined_blocking,
            "strategy_usage": combined_usage,
            "selection_rule": "max_param_count_then_order: predicate, class, entity",
            "parameter_info": combined_param_info,
        }
        combined_assignment = ds["minimal_shards"]["combined_strategy"].get("shard_assignment") or []
        ds["minimal_shards"]["combined_strategy"]["shard_assignment_by_strategy"] = _split_assignment_by_strategy(
            combined_assignment
        )
        ds["minimal_shards"]["combined_strategy"]["blocking_query_ids"] = sorted(blocking_ids)

        mixed_options, mixed_blocking = _build_query_options(data, kg, susceptibility_key)
        mixed_result = None
        mixed_k = None
        required_min_k = _required_min_k_from_params(data, kg, susceptibility_key, base_k=3)
        max_param_k = _max_param_pool_size(data, kg, susceptibility_key)
        max_search_k = max(required_min_k, max_param_k)
        for k in range(required_min_k, max_search_k + 1):
            mixed_result = _select_mixed_for_k(mixed_options, k)
            if mixed_result is not None:
                mixed_k = k
                break
        if mixed_result is None:
            ds["minimal_shards"]["optimized_mixed_strategy"] = {
                "possible": None,
                "minimal_shards": None,
                "method": "greedy_k_colorable",
                "blocking_queries": mixed_blocking,
                "blocking_query_ids": sorted(blocking_ids),
                "required_min_k": required_min_k,
                "max_search_k": max_search_k,
            }
            ds["minimal_shards_number"] = None
        else:
            labeled_edges = []
            labeled_params: set[str] = set()
            usage = {"predicate_sharding": 0, "class_sharding": 0, "entity_sharding": 0}
            for sel, edge in zip(mixed_result["selection"], mixed_result["edges"]):
                strat = sel["strategy"]
                usage[strat] = usage.get(strat, 0) + 1
                labeled = {f"{strat}|{p}" for p in edge}
                labeled_edges.append(labeled)
                labeled_params.update(labeled)
            mixed_summary = _compute_shards_for_k(labeled_edges, labeled_params, mixed_k)
            mixed_summary.update({
                "blocking_queries": mixed_blocking,
                "blocking_query_ids": sorted(blocking_ids),
                "selection_rule": "greedy_min_param_set_with_k_colorability",
                "strategy_usage": usage,
                "required_min_k": required_min_k,
                "max_search_k": max_search_k,
            })
            mixed_assignment = mixed_summary.get("shard_assignment") or []
            mixed_summary["shard_assignment_by_strategy"] = _split_assignment_by_strategy(mixed_assignment)
            ds["minimal_shards"]["optimized_mixed_strategy"] = mixed_summary
            ds["minimal_shards_number"] = mixed_summary.get("minimal_shards")
    return summary


def build_applicability_summary(
    data: List[Dict[str, Any]],
    kg_key: str = "kg_name",
    applicability_key: str = "applicability",
) -> Dict[str, Any]:
    summary: Dict[str, Any] = {"datasets": {}, "overall": {}}
    seen_queries: Dict[str, set[int]] = {}
    overall = {
        "total_queries": 0,
        "vertical_applicable": 0,
        "semantic_applicable": 0,
        "horizontal_applicable": 0,
        "missing_applicability": 0,
    }
    for item in data:
        kg = item.get(kg_key) or "unknown"
        qid = item.get("query_id")
        if kg not in seen_queries:
            seen_queries[kg] = set()
        if isinstance(qid, int):
            if qid in seen_queries[kg]:
                continue
            seen_queries[kg].add(qid)
        ds = summary["datasets"].setdefault(
            kg,
            {
                "total_queries": 0,
                "vertical_applicable": 0,
                "semantic_applicable": 0,
                "horizontal_applicable": 0,
                "missing_applicability": 0,
            },
        )
        ds["total_queries"] += 1
        overall["total_queries"] += 1
        appl = item.get(applicability_key)
        if not appl:
            ds["missing_applicability"] += 1
            overall["missing_applicability"] += 1
            continue
        if appl.get("vertical_predicate", {}).get("applicable"):
            ds["vertical_applicable"] += 1
            overall["vertical_applicable"] += 1
        if appl.get("semantic_class", {}).get("applicable"):
            ds["semantic_applicable"] += 1
            overall["semantic_applicable"] += 1
        if appl.get("horizontal", {}).get("applicable"):
            ds["horizontal_applicable"] += 1
            overall["horizontal_applicable"] += 1

    def add_percentages(bucket: Dict[str, Any]) -> None:
        total = bucket["total_queries"] or 1
        bucket["vertical_applicable_pct"] = round(100.0 * bucket["vertical_applicable"] / total, 2)
        bucket["semantic_applicable_pct"] = round(100.0 * bucket["semantic_applicable"] / total, 2)
        bucket["horizontal_applicable_pct"] = round(100.0 * bucket["horizontal_applicable"] / total, 2)
        bucket["missing_applicability_pct"] = round(100.0 * bucket["missing_applicability"] / total, 2)

    for ds in summary["datasets"].values():
        add_percentages(ds)
    add_percentages(overall)
    summary["overall"] = overall
    return summary


def export_algebra(
    data: List[Dict[str, Any]],
    output_path: str,
    query_key: str = "query",
) -> None:
    out: List[Dict[str, Any]] = []
    for item in data:
        q = item.get(query_key, "")
        try:
            qobj = translateQuery(parseQuery(_ensure_prefixes(q, item.get("prefixes"))))
            parsed_algebra = _algebra_to_json(qobj.algebra)
            variable_usage = {
                "used": sorted(set(_collect_used_vars(qobj.algebra))),
                "projected": sorted(set(_collect_projected_vars(qobj.algebra))),
            }
            triple_patterns = _collect_triples_with_path(qobj.algebra)
            triple_edges = [
                {
                    "from": t["subject"],
                    "to": t["object"],
                    "predicate": t["predicate"],
                    "from_type": t["subject_type"],
                    "to_type": t["object_type"],
                    "algebra_path": t["algebra_path"],
                }
                for t in triple_patterns
            ]
        except Exception:
            parsed_algebra = None
            variable_usage = None
            triple_patterns = None
            triple_edges = None
        out.append({
            "kg_name": item.get("kg_name"),
            "query_id": item.get("query_id"),
            "question_version": item.get("question_version"),
            "parsed_algebra": parsed_algebra,
            "variable_usage": variable_usage,
            "triple_patterns": triple_patterns,
            "triple_pattern_graph_edges": triple_edges,
        })
    save_json(output_path, out)


def export_sharding_applicability(
    data: List[Dict[str, Any]],
    output_path: str,
    owl_dir: Optional[str] = None,
    kg_key: str = "kg_name",
) -> None:
    needs_recompute = False
    if not data:
        needs_recompute = True
    else:
        for item in data:
            appl = item.get("applicability")
            if not appl:
                needs_recompute = True
                break
            if appl.get("vertical_predicate", {}).get("predicate_iris") is None:
                needs_recompute = True
                break
            if appl.get("semantic_class", {}).get("inferred_classes") is None:
                needs_recompute = True
                break
            if appl.get("horizontal", {}).get("subject_variables") is None:
                needs_recompute = True
                break
    if needs_recompute:
        data = add_applicability(data, owl_dir=owl_dir, kg_key=kg_key)
    out: List[Dict[str, Any]] = []
    for item in data:
        applicability = item.get("applicability") or {}
        predicate_count = applicability.get("vertical_predicate", {}).get("predicate_count")
        class_count = applicability.get("semantic_class", {}).get("class_count")
        subject_var_count = applicability.get("horizontal", {}).get("subject_variable_count")
        predicate_iris = applicability.get("vertical_predicate", {}).get("predicate_iris")
        inferred_classes = applicability.get("semantic_class", {}).get("inferred_classes")
        subject_vars = applicability.get("horizontal", {}).get("subject_variables")
        horizontal_classes = applicability.get("horizontal", {}).get("inferred_classes")
        out.append({
            "kg_name": item.get("kg_name"),
            "query_id": item.get("query_id"),
            "question_version": item.get("question_version"),
            "applicability": {
                "vertical_predicate": {
                    "applicable": applicability.get("vertical_predicate", {}).get("applicable"),
                    "predicate_count": predicate_count,
                    "predicate_iris": predicate_iris,
                },
                "semantic_class": {
                    "applicable": applicability.get("semantic_class", {}).get("applicable"),
                    "class_count": class_count,
                    "inferred_classes": inferred_classes,
                },
                "horizontal": {
                    "applicable": applicability.get("horizontal", {}).get("applicable"),
                    "subject_variable_count": subject_var_count,
                    "subject_variables": subject_vars,
                    "inferred_classes": horizontal_classes,
                },
            },
        })
    save_json(output_path, out)


def _extract_strategy_sets(
    data: List[Dict[str, Any]],
    kg_name: str,
    susceptibility_key: str,
    strategy_key: str,
    params_key: str,
) -> Tuple[List[set[str]], int, set[str]]:
    sets: List[set[str]] = []
    blocking = 0
    all_params: set[str] = set()
    seen_query_ids: set[int] = set()
    for item in data:
        if item.get("kg_name") != kg_name:
            continue
        qid = item.get("query_id")
        if isinstance(qid, int):
            if qid in seen_query_ids:
                continue
            seen_query_ids.add(qid)
        susc = item.get(susceptibility_key) or {}
        params = susc.get(strategy_key, {}).get("parameters", {}) if susc else {}
        param_list = params.get(params_key) or []
        param_set = {p for p in param_list if isinstance(p, str)}
        all_params.update(param_set)
        if len(param_set) < 2:
            blocking += 1
            continue
        sets.append(param_set)
    return sets, blocking, all_params


def _is_valid_coloring(coloring: Dict[str, int], hyperedges: List[set[str]]) -> bool:
    for edge in hyperedges:
        colors = {coloring.get(v) for v in edge if v in coloring}
        if None in colors:
            colors.discard(None)
        if colors and len(colors) == 1:
            # All assigned so far are same; only invalid if fully assigned.
            if all(v in coloring for v in edge):
                return False
    return True


def _find_coloring(
    vertices: List[str],
    hyperedges: List[set[str]],
    k: int,
    step_limit: int = 200000,
) -> Tuple[Optional[Dict[str, int]], str]:
    if not vertices:
        return {}, "trivial"
    if k >= len(vertices):
        return {v: idx for idx, v in enumerate(vertices)}, "trivial_unique"
    v_edges: Dict[str, List[set[str]]] = {v: [] for v in vertices}
    for edge in hyperedges:
        for v in edge:
            if v in v_edges:
                v_edges[v].append(edge)
    order = sorted(vertices, key=lambda v: len(v_edges.get(v, [])), reverse=True)
    coloring: Dict[str, int] = {}
    steps = 0

    def backtrack(idx: int) -> bool:
        nonlocal steps
        if idx >= len(order):
            return True
        steps += 1
        if steps > step_limit:
            return False
        v = order[idx]
        for color in range(k):
            coloring[v] = color
            if _is_valid_coloring(coloring, v_edges.get(v, [])):
                if backtrack(idx + 1):
                    return True
            coloring.pop(v, None)
        return False

    success = backtrack(0)
    if success:
        return coloring, "backtracking"
    if steps > step_limit:
        return None, "step_limit"
    return None, "unsat"


def _compute_min_shards(
    hyperedges: List[set[str]],
    all_params: set[str],
    max_k: int = 6,
) -> Dict[str, Any]:
    if not hyperedges:
        return {
            "possible": False,
            "minimal_shards": None,
            "method": "none",
            "reason": "no_query_with_two_or_more_parameters",
            "parameter_count": len(all_params),
        }
    vertices = sorted(all_params)
    for k in range(2, max_k + 1):
        coloring, method = _find_coloring(vertices, hyperedges, k)
        if coloring is not None:
            shard_map: Dict[int, List[str]] = {i: [] for i in range(k)}
            for param, color in coloring.items():
                shard_map[color].append(param)
            shard_list = [
                {"shard": idx + 1, "parameters": sorted(params)}
                for idx, params in sorted(shard_map.items())
            ]
            return {
                "possible": True,
                "minimal_shards": k,
                "method": method,
                "parameter_count": len(all_params),
                "shard_assignment": shard_list,
            }
        if method == "step_limit":
            return {
                "possible": None,
                "minimal_shards": None,
                "method": "step_limit",
                "parameter_count": len(all_params),
            }
    return {
        "possible": None,
        "minimal_shards": None,
        "method": "exceeded_max_k",
        "parameter_count": len(all_params),
    }


def _compute_shards_for_k(
    hyperedges: List[set[str]],
    all_params: set[str],
    k: int,
) -> Dict[str, Any]:
    if not hyperedges:
        return {
            "possible": False,
            "minimal_shards": None,
            "method": "none",
            "reason": "no_query_with_two_or_more_parameters",
            "parameter_count": len(all_params),
        }
    vertices = sorted(all_params)
    coloring, method = _find_coloring(vertices, hyperedges, k)
    if coloring is None:
        return {
            "possible": False,
            "minimal_shards": None,
            "method": method,
            "parameter_count": len(all_params),
        }
    used_colors = {coloring[v] for v in vertices}
    if len(used_colors) < k:
        # Spread parameters to fill empty shards without violating hyperedge constraints.
        color_to_params: Dict[int, List[str]] = {i: [] for i in range(k)}
        for param, color in coloring.items():
            color_to_params[color].append(param)
        missing = [c for c in range(k) if not color_to_params[c]]
        for new_color in missing:
            # Pick from largest class to keep deterministic.
            donor = max(color_to_params.items(), key=lambda kv: (len(kv[1]), kv[0]))[0]
            # Use sorted order for stability.
            param = sorted(color_to_params[donor])[0]
            coloring[param] = new_color
            color_to_params[donor].remove(param)
            color_to_params[new_color].append(param)
    shard_map: Dict[int, List[str]] = {i: [] for i in range(k)}
    for param, color in coloring.items():
        shard_map[color].append(param)
    shard_list = [
        {"shard": idx + 1, "parameters": sorted(params)}
        for idx, params in sorted(shard_map.items())
    ]
    return {
        "possible": True,
        "minimal_shards": k,
        "method": method,
        "parameter_count": len(all_params),
        "shard_assignment": shard_list,
    }


def _select_combined_sets(
    data: List[Dict[str, Any]],
    kg_name: str,
    susceptibility_key: str,
) -> Tuple[List[set[str]], int, set[str], Dict[str, int], Dict[str, Dict[str, str]]]:
    strategies = [
        ("predicate_sharding", "predicate_candidates"),
        ("class_sharding", "inferred_classes"),
        ("entity_sharding", "entity_classes"),
    ]
    hyperedges: List[set[str]] = []
    blocking = 0
    params_pool: set[str] = set()
    usage = {name: 0 for name, _ in strategies}
    param_info: Dict[str, Dict[str, str]] = {}
    for item in data:
        if item.get("kg_name") != kg_name:
            continue
        susc = item.get(susceptibility_key) or {}
        candidates: List[Tuple[int, int, set[str], str]] = []
        for idx, (strat, key) in enumerate(strategies):
            params = susc.get(strat, {}).get("parameters", {}) if susc else {}
            param_list = params.get(key) or []
            param_set = {p for p in param_list if isinstance(p, str)}
            if len(param_set) >= 2:
                candidates.append((len(param_set), idx, param_set, strat))
        if not candidates:
            blocking += 1
            continue
        candidates.sort(key=lambda x: (-x[0], x[1]))
        _, _, chosen_set, chosen_strat = candidates[0]
        labeled_set: set[str] = set()
        for param in chosen_set:
            label = f"{chosen_strat}|{param}"
            labeled_set.add(label)
            params_pool.add(label)
            param_info[label] = {"strategy": chosen_strat, "parameter": param}
        hyperedges.append(labeled_set)
        usage[chosen_strat] += 1
    return hyperedges, blocking, params_pool, usage, param_info


def _build_query_options(
    data: List[Dict[str, Any]],
    kg_name: str,
    susceptibility_key: str,
) -> Tuple[List[Dict[str, Any]], int]:
    strategies = [
        ("predicate_sharding", "predicate_candidates"),
        ("class_sharding", "inferred_classes"),
        ("entity_sharding", "entity_classes"),
    ]
    query_options: List[Dict[str, Any]] = []
    blocking = 0
    seen_query_ids: set[int] = set()
    for item in data:
        if item.get("kg_name") != kg_name:
            continue
        qid = item.get("query_id")
        if isinstance(qid, int):
            if qid in seen_query_ids:
                continue
            seen_query_ids.add(qid)
        susc = item.get(susceptibility_key) or {}
        options = []
        for order, (strat, key) in enumerate(strategies):
            params = susc.get(strat, {}).get("parameters", {}) if susc else {}
            param_list = params.get(key) or []
            param_set = {p for p in param_list if isinstance(p, str)}
            if len(param_set) >= 2:
                options.append({
                    "strategy": strat,
                    "params": param_set,
                    "order": order,
                })
        if not options:
            blocking += 1
            continue
        query_options.append({"query_id": qid, "options": options})
    return query_options, blocking


def _required_min_k_from_params(
    data: List[Dict[str, Any]],
    kg_name: str,
    susceptibility_key: str,
    base_k: int = 3,
) -> int:
    max_required = base_k
    seen_query_ids: set[int] = set()
    for item in data:
        if item.get("kg_name") != kg_name:
            continue
        qid = item.get("query_id")
        if isinstance(qid, int):
            if qid in seen_query_ids:
                continue
            seen_query_ids.add(qid)
        susc = item.get(susceptibility_key) or {}
        for strat, key in [
            ("predicate_sharding", "predicate_candidates"),
            ("class_sharding", "inferred_classes"),
            ("entity_sharding", "entity_classes"),
        ]:
            params = susc.get(strat, {}).get("parameters", {}) if susc else {}
            param_list = params.get(key) or []
            param_set = {p for p in param_list if isinstance(p, str)}
            if len(param_set) >= 2:
                max_required = max(max_required, len(param_set))
    return max_required


def _max_param_pool_size(
    data: List[Dict[str, Any]],
    kg_name: str,
    susceptibility_key: str,
) -> int:
    params_pool: set[str] = set()
    seen_query_ids: set[int] = set()
    for item in data:
        if item.get("kg_name") != kg_name:
            continue
        qid = item.get("query_id")
        if isinstance(qid, int):
            if qid in seen_query_ids:
                continue
            seen_query_ids.add(qid)
        susc = item.get(susceptibility_key) or {}
        for strat, key in [
            ("predicate_sharding", "predicate_candidates"),
            ("class_sharding", "inferred_classes"),
            ("entity_sharding", "entity_classes"),
        ]:
            params = susc.get(strat, {}).get("parameters", {}) if susc else {}
            param_list = params.get(key) or []
            params_pool.update({p for p in param_list if isinstance(p, str)})
    return len(params_pool)


def _select_mixed_for_k(
    query_options: List[Dict[str, Any]],
    k: int,
    step_limit: int = 60000,
) -> Optional[Dict[str, Any]]:
    ordered = sorted(
        query_options,
        key=lambda q: (len(q["options"]), -max(len(o["params"]) for o in q["options"])),
    )
    selected_edges: List[set[str]] = []
    param_pool: set[str] = set()
    selection: List[Dict[str, Any]] = []

    for q in ordered:
        chosen = None
        options = sorted(
            q["options"],
            key=lambda o: (len(o["params"]), o["order"]),
        )
        for opt in options:
            candidate_edges = selected_edges + [opt["params"]]
            candidate_params = param_pool | opt["params"]
            coloring, _ = _find_coloring(sorted(candidate_params), candidate_edges, k, step_limit=step_limit)
            if coloring is not None:
                chosen = opt
                selected_edges.append(opt["params"])
                param_pool = candidate_params
                selection.append({
                    "query_id": q.get("query_id"),
                    "strategy": opt["strategy"],
                    "parameter_count": len(opt["params"]),
                })
                break
        if chosen is None:
            return None
    return {
        "edges": selected_edges,
        "params": param_pool,
        "selection": selection,
    }


def _split_assignment_by_strategy(shard_assignment: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    grouped: Dict[str, Dict[int, List[str]]] = {}
    for shard in shard_assignment:
        shard_id = shard.get("shard")
        for label in shard.get("parameters", []):
            if "|" not in label:
                continue
            strategy, param = label.split("|", 1)
            grouped.setdefault(strategy, {}).setdefault(shard_id, []).append(param)
    out: Dict[str, List[Dict[str, Any]]] = {}
    for strat, shard_map in grouped.items():
        out[strat] = [
            {"shard": shard_id, "parameters": sorted(params)}
            for shard_id, params in sorted(shard_map.items())
        ]
    return out


####### VISUALIZATION #######

def _build_graph_edges_from_query(
    query: str,
    prefixes: Optional[Dict[str, str]] = None,
) -> List[Tuple[str, str, str]]:
    qobj = translateQuery(parseQuery(_ensure_prefixes(query, prefixes)))
    triples = _collect_triples_with_path(qobj.algebra)
    return [(t["subject"], t["object"], t["predicate"]) for t in triples]


def visualize_query_graph(
    data: List[Dict[str, Any]],
    query_id: int,
    output_dir: str,
    fmt: str = "png",
) -> str:
    try:
        import networkx as nx
        import matplotlib.pyplot as plt
    except Exception as exc:
        raise RuntimeError(
            "Visualization requires networkx and matplotlib. "
            "Install with: pip install networkx matplotlib"
        ) from exc

    match = None
    for item in data:
        if item.get("query_id") == query_id:
            match = item
            break
    if not match:
        raise ValueError(f"query_id {query_id} not found in input data")

    query = match.get("query", "")
    prefixes = match.get("prefixes") or _extract_prefixes(query)
    edges = _build_graph_edges_from_query(query, prefixes)
    if prefixes:
        edges = [
            (
                _shorten_iri(s, prefixes),
                _shorten_iri(o, prefixes),
                _shorten_iri(p, prefixes),
            )
            for s, o, p in edges
        ]
    operators = match.get("operators") or []
    qobj = translateQuery(parseQuery(_ensure_prefixes(query, prefixes)))
    query_type = _query_type_from_algebra(qobj.algebra)
    triples_with_path = _collect_triples_with_path(qobj.algebra)
    projected_vars = set(_collect_projected_vars(qobj.algebra))
    agg_aliases = _extract_aggregation_aliases(query)
    agg_funcs = _extract_aggregations(query)
    order_by = _extract_order_by(query)
    group_by = _extract_group_by(query)
    has_distinct = _has_distinct(query)
    values_vars = _extract_values_vars(query)
    bind_targets = _extract_bind_targets(query)
    limit_offset_badges = _extract_limit_offset(query)
    g = nx.DiGraph()
    filters = _extract_filters(query)
    bindings = _extract_bindings(query)
    havings = _extract_having(query)
    scoped_ops: List[Tuple[str, set[str]]] = []
    for expr, vars_in_expr in filters:
        expr_upper = expr.upper()
        filter_tags = []
        if "NOT EXISTS" in expr_upper:
            filter_tags.append("NOT EXISTS")
        elif "EXISTS" in expr_upper:
            filter_tags.append("EXISTS")
        if "NOT IN" in expr_upper:
            filter_tags.append("NOT IN")
        elif re.search(r"\bIN\b", expr_upper):
            filter_tags.append("IN")
        if "REGEX" in expr_upper:
            filter_tags.append("REGEX")
        if "CONTAINS" in expr_upper:
            filter_tags.append("CONTAINS")
        if "BOUND" in expr_upper:
            filter_tags.append("BOUND")
        if "LANG" in expr_upper:
            filter_tags.append("LANG")
        suffix = f" ({', '.join(filter_tags)})" if filter_tags else ""
        scoped_ops.append((f"FILTER: {expr}{suffix}", vars_in_expr))
    scoped_ops.extend(bindings)
    scoped_ops.extend(havings)
    for (s, o, p), t in zip(edges, triples_with_path):
        ctx = _edge_context_from_path(t.get("algebra_path", []))
        edge_vars = {v for v in (s, o, p) if str(v).startswith("?")}
        op_labels = [label for label, vars_in_expr in scoped_ops if vars_in_expr & edge_vars]
        edge_badges = ctx + op_labels
        g.add_edge(s, o, label=p, badges=edge_badges)

    if not g.nodes:
        raise ValueError(f"query_id {query_id} has no triple patterns")

    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, f"{query_id}_graph_visualisation.{fmt}")

    fig = plt.figure(figsize=(14, 8))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.1, 2.4], wspace=0.05)
    ax_leg = fig.add_subplot(gs[0, 0])
    ax = fig.add_subplot(gs[0, 1])
    ax_leg.axis("off")

    pos = nx.spring_layout(g, seed=42, k=1.5, iterations=600, scale=2.5)
    # Compress layout to shorten edge lengths in the final render.
    layout_scale = 1.0
    pos = {n: (xy[0] * layout_scale, xy[1] * layout_scale) for n, xy in pos.items()}
    nodes = list(g.nodes())
    node_colors = ["#D7C5F5" if str(n).startswith("?") else "#E8EEF5" for n in nodes]
    nx.draw_networkx_nodes(
        g, pos, nodelist=nodes, node_size=1400, node_color=node_colors, edgecolors="#1C2B39", ax=ax
    )
    labels = {}
    node_badges: Dict[Any, List[str]] = {}
    for n in nodes:
        label = str(n)
        badges = []
        if label in projected_vars:
            badges.append("SELECT DISTINCT" if has_distinct else "SELECT")
        if label in projected_vars and label in agg_aliases:
            badges.append(",".join(sorted(set(agg_aliases[label]))))
        if label in order_by:
            badges.append(f"ORDER BY {order_by[label]}")
        if label in group_by:
            badges.append("GROUP BY")
        if label in values_vars:
            badges.append("VALUES")
        if label in bind_targets:
            badges.append("BIND")
        labels[n] = label
        if badges:
            node_badges[n] = badges
    nx.draw_networkx_labels(g, pos, labels=labels, font_size=8, ax=ax)
    nx.draw_networkx_edges(
        g,
        pos,
        arrows=True,
        arrowsize=32,
        arrowstyle="-|>",
        min_source_margin=20,
        min_target_margin=20,
        edge_color="#4A5568",
        ax=ax,
    )
    edge_labels = {(u, v): d["label"] for u, v, d in g.edges(data=True)}
    nx.draw_networkx_edge_labels(
        g,
        pos,
        edge_labels=edge_labels,
        font_size=9,
        rotate=False,
        bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "edgecolor": "#CBD5E0"},
        ax=ax,
    )
    # Badge boxes near nodes.
    for n, badges in node_badges.items():
        x, y = pos[n]
        for i, badge in enumerate(badges):
            ax.text(
                x,
                y - 0.05 * (i + 1),
                badge,
                ha="center",
                va="top",
                fontsize=6.5,
                bbox={
                    "boxstyle": "round,pad=0.2",
                    "facecolor": _badge_color(badge),
                    "edgecolor": "#CBD5E0",
                },
            )
    # Badge boxes near edges.
    for u, v, data in g.edges(data=True):
        badges = data.get("badges") or []
        if not badges:
            continue
        x1, y1 = pos[u]
        x2, y2 = pos[v]
        mx, my = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        for i, badge in enumerate(badges):
            ax.text(
                mx,
                my - 0.04 * (i + 1),
                badge,
                ha="center",
                va="top",
                fontsize=6.5,
                bbox={
                    "boxstyle": "round,pad=0.2",
                    "facecolor": _badge_color(badge),
                    "edgecolor": "#CBD5E0",
                },
            )

    # Fit plot bounds to node positions with padding.
    xs = [pos[n][0] for n in nodes]
    ys = [pos[n][1] for n in nodes]
    if xs and ys:
        pad = 0.2
        ax.set_xlim(min(xs) - pad, max(xs) + pad)
        ax.set_ylim(min(ys) - pad, max(ys) + pad)
    ax.axis("off")

    # Left legend column (fixed width).
    if prefixes:
        prefix_lines = ["Prefixes:"] + [f"{p}: <{u}>" for p, u in sorted(prefixes.items())]
        ax_leg.text(
            0.02,
            0.98,
            "\n".join(prefix_lines),
            transform=ax_leg.transAxes,
            ha="left",
            va="top",
            fontsize=8,
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "#F7FAFC", "edgecolor": "#CBD5E0"},
        )
    info_lines = [f"Query type: {query_type}"]
    if operators:
        info_lines.append("Operators: " + ", ".join(sorted(set(operators))))
    if agg_funcs:
        info_lines.append("Aggregations: " + ", ".join(agg_funcs))
    edge_ctx_present = set()
    for t in triples_with_path:
        edge_ctx_present.update(_edge_context_from_path(t.get("algebra_path", [])))
        for label, vars_in_expr in scoped_ops:
            if vars_in_expr & {t["subject"], t["predicate"], t["object"]}:
                if label.startswith("FILTER:"):
                    edge_ctx_present.add("FILTER")
                elif label.startswith("BIND:"):
                    edge_ctx_present.add("BIND")
                elif label.startswith("HAVING:"):
                    edge_ctx_present.add("HAVING")
    if edge_ctx_present:
        info_lines.append("Edge context: " + ", ".join(sorted(edge_ctx_present)))
    if limit_offset_badges:
        info_lines.append("Paging: " + ", ".join(limit_offset_badges))
    ax_leg.text(
        0.02,
        0.02,
        "\n".join(info_lines),
        transform=ax_leg.transAxes,
        ha="left",
        va="bottom",
        fontsize=8,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#F7FAFC", "edgecolor": "#CBD5E0"},
    )
    query_lines = ["Query:"] + _format_query_for_legend(query, width=80)
    ax_leg.text(
        0.02,
        0.66,
        "\n".join(query_lines),
        transform=ax_leg.transAxes,
        ha="left",
        va="top",
        fontsize=7,
        family="monospace",
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#F7FAFC", "edgecolor": "#CBD5E0"},
    )

    fig.savefig(out_path, format=fmt, dpi=200)
    plt.close(fig)

    return out_path


####### CLI #######

def main() -> None:
    parser = argparse.ArgumentParser(description="SPARQL query analysis utilities.")
    parser.add_argument("--input", required=True, help="Path to input JSON file.")
    parser.add_argument("--output", help="Path to output JSON file (defaults to input).")
    parser.add_argument(
        "--task",
        action="append",
        choices=[
            "assign_ids_versions",
            "add_operators",
            "add_triple_counts",
            "add_parsed_algebra",
            "add_variable_usage",
            "add_triple_patterns",
            "add_triple_graph",
            "add_join_variables",
            "add_sharding_susceptibility",
            "add_applicability",
            "export_algebra",
            "export_sharding_applicability",
            "visualize_query_graph",
            "add_prefixes_from_ttl",
        ],
        required=True,
        help="Task to run (can be provided multiple times).",
    )
    parser.add_argument("--query-id", type=int, help="Query ID for visualization tasks.")
    parser.add_argument("--graph-format", default="png", choices=["png", "svg"], help="Output image format.")
    parser.add_argument(
        "--graph-output-dir",
        default="spider_analyses/query_graph_visualisations",
        help="Directory for graph images (default: spider_analyses/query_graph_visualisations).",
    )
    parser.add_argument(
        "--ttl-dir",
        default="dev_set_clean/materialized_triples",
        help="Directory containing KG TTL files (default: dev_set_clean/materialized_triples).",
    )
    parser.add_argument(
        "--owl-dir",
        default="Spider4SPARQL_clean/knowledge_graph_construction/dev_files",
        help="Directory containing KG OWL files (default: Spider4SPARQL_clean/knowledge_graph_construction/dev_files).",
    )
    parser.add_argument(
        "--sharding-summary-output",
        default="spider_analyses/sharding_susceptibility_summary.json",
        help="Output path for sharding susceptibility summary JSON.",
    )
    parser.add_argument(
        "--applicability-summary-output",
        default="spider_analyses/applicability_summary.json",
        help="Output path for applicability summary JSON.",
    )
    parser.add_argument(
        "--algebra-output",
        default="spider_analyses/dev_queries_algebra.json",
        help="Output path for algebra export JSON.",
    )
    parser.add_argument(
        "--sharding-applicability-output",
        default="spider_analyses/dev_queries_sharding.json",
        help="Output path for sharding applicability JSON.",
    )
    args = parser.parse_args()

    if "visualize_query_graph" in (args.task or []) and args.query_id is None:
        parser.error("--query-id is required for visualize_query_graph")

    data = load_json(args.input)
    for task in args.task:
        if task == "assign_ids_versions":
            data = assign_query_ids_versions(data)
        elif task == "add_operators":
            data = add_operators(data)
        elif task == "add_triple_counts":
            data = add_number_of_triple_patterns(data)
        elif task == "add_parsed_algebra":
            data = add_parsed_algebra(data)
        elif task == "add_variable_usage":
            data = add_variable_usage(data)
        elif task == "add_triple_patterns":
            data = add_triple_patterns(data)
        elif task == "add_triple_graph":
            data = add_join_graph_edges(data)
        elif task == "add_join_variables":
            data = add_join_variables(data)
        elif task == "add_sharding_susceptibility":
            data = add_sharding_susceptibility(data, owl_dir=args.owl_dir)
        elif task == "add_applicability":
            data = add_applicability(data, owl_dir=args.owl_dir)
        elif task == "export_algebra":
            export_algebra(data, args.algebra_output)
        elif task == "export_sharding_applicability":
            export_sharding_applicability(
                data,
                args.sharding_applicability_output,
                owl_dir=args.owl_dir,
            )
        elif task == "visualize_query_graph":
            visualize_query_graph(
                data,
                query_id=args.query_id,
                output_dir=args.graph_output_dir,
                fmt=args.graph_format,
            )
        elif task == "add_prefixes_from_ttl":
            data = add_prefixes_from_ttl(data, ttl_dir=args.ttl_dir)

    if "add_sharding_susceptibility" in (args.task or []):
        summary = build_sharding_summary(data)
        save_json(args.sharding_summary_output, summary)
    if "add_applicability" in (args.task or []):
        summary = build_applicability_summary(data)
        save_json(args.applicability_summary_output, summary)

    if "visualize_query_graph" not in (args.task or []) or args.output or args.input:
        save_json(args.output or args.input, data)


if __name__ == "__main__":
    main()
