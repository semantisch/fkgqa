import argparse
import json
import re
import os
import sys
from pathlib import Path
from rdflib import Dataset, URIRef, Graph

# Configuration defaults
_HERE = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = str(_HERE / "splitted" / "")
DEFAULT_ORIGINAL_DATA_DIR = str(_HERE / "materialized_triples" / "")
DEFAULT_QUERIES_FILE = None  # computed from kg_name
BASE_URL = "http://valuenet/ontop/"

def expand_query(raw_sparql):
    """
    Expand invalid CURIEs that contain a '#' in the local part (e.g., ont:pets#pettype)
    into full URIs, but leave PREFIX lines and normal qnames (ont:pets) untouched.
    """
    # Do a global replacement on the whole query, but protect PREFIX lines
    parts = []
    for line in raw_sparql.split("\n"):
        if line.strip().upper().startswith("PREFIX"):
            parts.append(line)
        else:
            clean = line.replace("\\#", "#")
            clean = re.sub(r'(\w+:)?([\w-]+)#([\w-]+)', rf'<{BASE_URL}\2#\3>', clean)
            parts.append(clean)
    return "\n".join(parts)

def rewrite_to_non_federated(federated_query):
    """
    Strips SERVICE/GRAPH clauses to run against a single merged graph.
    """
    q = federated_query
    out = []
    i = 0
    service_depth = 0
    n = len(q)

    def starts_with(keyword, idx):
        return q.startswith(keyword, idx)

    while i < n:
        if starts_with("SERVICE", i) or starts_with("GRAPH", i):
            # Skip until after first '{'
            brace_pos = q.find("{", i)
            if brace_pos == -1:
                i += 7  # fallback skip the keyword length
                continue
            i = brace_pos + 1
            service_depth += 1
            continue

        ch = q[i]
        if ch == '}' and service_depth > 0:
            service_depth -= 1
            i += 1
            continue

        out.append(ch)
        i += 1

    return "".join(out)

def run_federated_tests(queries_file, data_dir, original_dir):
    print(f"Loading queries from {queries_file}...")
    try:
        with open(queries_file, 'r') as f:
            queries = json.load(f)
            kg_name = queries[0]['kg_name']
    except FileNotFoundError:
        print("Error: Queries file not found.")
        return

    # 1. Setup Federated Dataset
    needed_graphs = set()
    for item in queries:
        matches = re.findall(r'SERVICE\s+<([^>]+)>', item['query'])
        for m in matches:
            needed_graphs.add(m)

    ds_fed = Dataset()
    print("Loading Partitioned Data...")
    for graph_name in needed_graphs:
        candidate_paths = [
            f"{data_dir}{graph_name}.ttl",
            f"{data_dir}{kg_name}/{graph_name}.ttl"
        ]
        loaded = False
        for file_path in candidate_paths:
            if os.path.exists(file_path):
                g = ds_fed.graph(URIRef(graph_name))
                g.parse(file_path, format="ttl")
                loaded = True
                break
        if not loaded:
            print(f"Warning: File for graph {graph_name} not found in {candidate_paths}")

    # 2. Setup Original Dataset (Ground Truth)
    print("Loading Original Data (Ground Truth)...")
    original_file = f"{original_dir}{kg_name}.ttl"
    ds_orig = Graph() # Simple Graph for non-federated
    if os.path.exists(original_file):
        ds_orig.parse(original_file, format="ttl")
    else:
        print(f"Warning: Original file {original_file} not found. Skipping ground truth check.")

    # Execute Queries
    for i, item in enumerate(queries):
        print(f"\n--- Query {i+1} ---")
        print(f"Question: {item['question']}")
        
        # Expand only the invalid CURIEs with '#'
        query_expanded = expand_query(item['query'])
        
        # --- Run Federated ---
        query_fed = query_expanded.replace("SERVICE", "GRAPH")
        
        print("Executing Federated...")
        try:
            res_fed = list(ds_fed.query(query_fed))
            count_fed = len(res_fed)
            print(f"Federated Results ({count_fed}):")
            for row in res_fed:
                print(row)
        except Exception as e:
            print(f"Federated Error: {e}")
            print("Federated Query was:\n", query_fed)
            count_fed = -1

        # --- Run Ground Truth ---
        # To run against the original single file, we strip the SERVICE/GRAPH wrappers
        # but KEEP the BIND/CONCAT logic because the original file also has the Literal/URI mismatch.
        # We assume the original file is loaded into the default graph of ds_orig.
        
        # We need to construct a query that works on a single graph.
        # Simplest way: The query already has logic to join literal to URI.
        # If we remove "GRAPH <...>", the Triple Patterns will just match against the default graph.
        
        # Remove SERVICE/GRAPH wrappers but keep inner content
        query_gt = rewrite_to_non_federated(query_fed)
        
        print("Executing Ground Truth (Original)...")
        # print(query_gt) # Debug
        try:
            res_gt = list(ds_orig.query(query_gt))
            count_gt = len(res_gt)
            print(f"Ground Truth Results ({count_gt}):")
            for row in res_gt:
                print(row)
        except Exception as e:
            print(f"Ground Truth Error: {e}")
            print("Ground Truth Query was:\n", query_gt)
            count_gt = -2
            
        if count_fed == count_gt:
            print("✅ VERIFIED")
        else:
            print(f"❌ MISMATCH (Fed: {count_fed} vs GT: {count_gt})")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test federated queries against partitions and ground truth.")
    parser.add_argument("--kg_name", default="pets_1", help="Knowledge graph name (e.g., pets_1)")
    parser.add_argument("--data_dir", default=DEFAULT_DATA_DIR, help="Directory containing partitioned TTLs")
    parser.add_argument("--original_dir", default=DEFAULT_ORIGINAL_DATA_DIR, help="Directory containing original TTLs")
    parser.add_argument("--queries_file", help="Path to federated queries JSON")
    args = parser.parse_args()

    qf = args.queries_file or f"{args.data_dir}{args.kg_name}/{args.kg_name}_federated_queries.json"
    run_federated_tests(qf, args.data_dir, args.original_dir)
