import argparse
import json
import os
import subprocess
from collections import defaultdict
from typing import Dict, List, Set, Tuple


def _load_sharding(path: str) -> List[dict]:
    with open(path, "r") as f:
        return json.load(f)


def _normalize_iri(value: str) -> str:
    # Fix escaped hash fragments from algebra output (e.g., "\\#").
    return value.replace("\\#", "#")


def _build_asp_problem(kg: str, items: List[dict], out_dir: str, include_forbidden: bool) -> Tuple[str, str, Set[str]]:
    os.makedirs(out_dir, exist_ok=True)
    lp_path = os.path.join(out_dir, f"{kg}.lp")
    map_path = os.path.join(out_dir, f"{kg}_rule_map.json")

    rules: List[Tuple[str, str]] = []
    rule_ids: Dict[str, str] = {}
    sem_rule_ids: Set[str] = set()
    horiz_rule_ids: Set[str] = set()
    query_ids: Set[int] = set()
    covers: List[Tuple[str, int]] = []
    query_rules: Dict[int, Set[str]] = {}
    seen_qids: Set[int] = set()

    def add_rule(label: str) -> str:
        if label in rule_ids:
            return rule_ids[label]
        rid = f"r{len(rule_ids) + 1}"
        rule_ids[label] = rid
        rules.append((rid, label))
        if label.startswith("sem:"):
            sem_rule_ids.add(rid)
        if label.startswith("horiz:"):
            horiz_rule_ids.add(rid)
        return rid

    def add_cover(label: str, qid: int) -> None:
        rid = add_rule(label)
        covers.append((rid, qid))
        query_rules.setdefault(qid, set()).add(label)

    for item in items:
        if item.get("kg_name") != kg:
            continue
        qid = item.get("query_id")
        if qid is None:
            continue
        if isinstance(qid, int) and qid in seen_qids:
            continue
        if isinstance(qid, int):
            seen_qids.add(qid)
        query_ids.add(qid)
        appl = item.get("applicability") or {}
        vert = appl.get("vertical_predicate") or {}
        sem = appl.get("semantic_class") or {}
        horiz = appl.get("horizontal") or {}

        sem_applicable = sem.get("class_count", 0) >= 2

        if vert.get("predicate_count", 0) >= 2:
            for p in (vert.get("predicate_iris") or []):
                add_cover(f"vert:{_normalize_iri(p)}", qid)
        if sem_applicable:
            for c in (sem.get("inferred_classes") or []):
                add_cover(f"sem:{_normalize_iri(c)}", qid)
        if not sem_applicable and horiz.get("subject_variable_count", 0) >= 1 and (horiz.get("inferred_classes") or []):
            for c in (horiz.get("inferred_classes") or []):
                add_cover(f"horiz:{_normalize_iri(c)}", qid)

    # compute common rules (appear in all queries)
    all_qids = list(query_rules.keys())
    common = set(query_rules[all_qids[0]]) if all_qids else set()
    for q in all_qids[1:]:
        common &= query_rules[q]

    with open(lp_path, "w") as f:
        for qid in sorted(query_ids):
            f.write(f"query(q{qid}).\n")
        for rid, _ in rules:
            f.write(f"rule({rid}).\n")
        for rid in sorted(sem_rule_ids):
            f.write(f"sem_rule({rid}).\n")
        for rid in sorted(horiz_rule_ids):
            f.write(f"horiz_rule({rid}).\n")
        for rid, qid in covers:
            f.write(f"covers({rid}, q{qid}).\n")
        if include_forbidden:
            for label in sorted(common):
                rid = rule_ids.get(label)
                if rid:
                    f.write(f"forbidden({rid}).\n")

    with open(map_path, "w") as f:
        json.dump({rid: label for rid, label in rules}, f, indent=2, ensure_ascii=True)

    return lp_path, map_path, common


def _solve_asp(encoding: str, problem: str) -> Tuple[str, List[dict], bool]:
    cmd = [
        "clingo",
        encoding,
        problem,
        "--opt-mode=optN",
        "--quiet=1,1,2",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    text = res.stdout
    if "UNSATISFIABLE" in text:
        return None, [], True
    if res.returncode not in (30, 0):
        raise RuntimeError(res.stderr or res.stdout)

    solutions = []
    current = None
    for line in text.splitlines():
        if line.startswith("Answer:"):
            if current is not None:
                solutions.append(current)
            current = {"selected_rules": []}
            continue
        if line.startswith("select("):
            if current is not None:
                selects = [tok for tok in line.split() if tok.startswith("select(")]
                current["selected_rules"] = [s[len("select("):-1] for s in selects]
        if line.startswith("Optimization:") and current is not None:
            current["optimization"] = line.split(":", 1)[1].strip()
    if current is not None:
        solutions.append(current)

    if solutions:
        opt_val = solutions[0].get("optimization")
        solutions = [s for s in solutions if s.get("optimization") == opt_val]
        return opt_val, solutions, False
    return None, [], False


def _write_solution_json(path: str, opt_val: str, solutions: List[dict], rule_map: dict, note: str) -> None:
    for s in solutions:
        s["selected_rule_labels"] = [rule_map.get(r) for r in s.get("selected_rules", [])]
    out = {
        "optimization": opt_val,
        "solutions": solutions,
        "note": note,
    }
    with open(path, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch solve ASP sharding and materialize shards.")
    parser.add_argument("--sharding", default="spider_analyses/dev_queries_sharding.json")
    parser.add_argument("--encoding", default="spider_analyses/sharding_asp_encoding.lp")
    parser.add_argument("--ttl-dir", default="dev_set_clean/materialized_triples")
    parser.add_argument("--out-dir", default="spider_analyses/asp_problem_definitions")
    parser.add_argument("--federated-out", default="spider_analyses/federated_datasets")
    args = parser.parse_args()

    items = _load_sharding(args.sharding)
    kgs = sorted({item.get("kg_name") for item in items if item.get("kg_name")})

    for kg in kgs:
        kg_dir = os.path.join(args.out_dir, kg)
        lp_path, map_path, common = _build_asp_problem(kg, items, kg_dir, include_forbidden=True)
        opt_val, solutions, unsat = _solve_asp(args.encoding, lp_path)
        note = "forbidden common rules applied"
        if unsat:
            lp_path, map_path, common = _build_asp_problem(kg, items, kg_dir, include_forbidden=False)
            opt_val, solutions, _ = _solve_asp(args.encoding, lp_path)
            note = "forbidden rules disabled due to UNSAT"
        with open(map_path, "r") as f:
            rule_map = json.load(f)
        sol_path = os.path.join(kg_dir, f"{kg}_solution.json")
        _write_solution_json(sol_path, opt_val, solutions, rule_map, note)

        ttl_path = os.path.join(args.ttl_dir, f"{kg}.ttl")
        if os.path.exists(ttl_path):
            fed_out = os.path.join(args.federated_out, kg)
            os.makedirs(fed_out, exist_ok=True)
            res = subprocess.run([
                "python3",
                "spider_analyses/apply_sharding_rules.py",
                "--kg", kg,
                "--ttl", ttl_path,
                "--solution", sol_path,
                "--output-dir", fed_out,
            ], capture_output=True, text=True)
            if res.returncode != 0:
                err_path = os.path.join(kg_dir, f"{kg}_apply_error.txt")
                with open(err_path, "w") as f:
                    f.write(res.stderr or res.stdout)
                continue


if __name__ == "__main__":
    main()
