# Federated Query Generation & Testing Pipeline

**Short summary:** We take a single KG TTL file, prompt an LLM to propose a split, generate the split config, partition the TTL into per-KG subfolders, ask the LLM to write 5 federated SPARQL queries that join those partitions (handling literal→URI joins with PK triples), and then locally verify that each federated query returns the same results as the original dataset. The entire flow is orchestrated by `orchestrate_federation.py` and parameterized by `--kg_name`.

This project builds a benchmark of federated SPARQL queries from single Knowledge Graph TTL files. It automates splitting, query generation, and verification against ground truth.

## Overview of the Flow
1. **Prompt for Split** → sent to LLM to propose a partitioning config.
2. **Config Generation** → LLM outputs a Python dict (config) for the splitter.
3. **Splitting** → TTL is partitioned into per-kg subfolders under `splitted/{kg_name}/`.
4. **Federated Query Generation** → LLM produces 5 queries that join across the partitions (SERVICE clauses).
5. **Testing** → Run federated queries locally (GRAPH simulation) and compare with the original dataset (ground truth).

All steps are orchestrated by `Spider/orchestrate_federation.py` and are parameterized by `--kg_name`.

## Scripts

### 1) `Spider/general_splitter.py`
- A simple regex-based splitter.
- Config format: 
  ```python
  {
    "input_file": ".../kg.ttl",
    "default_output": ".../splitted/kg/kg_remainder.ttl",
    "partitions": [
      {"output_file": ".../splitted/kg/kg_part1.ttl", "patterns": ["http://.../classA"]},
      ...
    ]
  }
  ```
- First-match-wins; unmatched triples go to `default_output`.

### 2) `Spider/generate_split_prompt.py`
- Builds a prompt for the LLM:
  - Includes OWL schema and sample NL questions (from `dev.json`).
  - Asks for a logical “business” split.
  - Requires outputs under `splitted/{kg_name}/{kg_name}_part*.ttl` and remainder.
- CLI: `--kg_name`, optional `--owl_path`, `--dev_json_path`, `--output`.

### 3) `Spider/generate_config_from_llm.py`
- Sends `prompt_for_split.txt` to the LLM and writes the returned config to `generated_config.py`.
- Extracts Python code block from the LLM response.
- Requires `GEMINI_API_KEY` in `.env`.

### 4) `Spider/run_split_with_generated_config.py`
- Loads `generated_config.py`, finds `*_config` dict, and runs `KGSplitter`.
- Writes partitioned TTLs to the paths in the config (per-kg subfolder).

### 5) `Spider/generate_federated_queries.py`
- Prompts LLM to create 5 federated SPARQL queries:
  - Includes observed URI samples from partition files.
  - Enforces Literal→URI join with `BIND(IRI(CONCAT(...)))`.
  - **New rule:** Also include the PK triple when you bind a URI (e.g., `?uri :class#id ?id_literal`) to avoid Cartesian products.
  - SERVICE names must match filenames without dir/extension.
- Outputs to `splitted/{kg}/{kg}_federated_queries.json`.
- CLI: `--kg_name`, optional paths for OWL, dev.json, config, output.

### 6) `Spider/test_generated_federation.py`
- Loads partition graphs (tries `splitted/{graph}.ttl` and `splitted/{kg}/{graph}.ttl`).
- Loads original single TTL for ground truth.
- Replaces SERVICE→GRAPH for federated execution; strips SERVICE for ground truth.
- Expands hash-CURIEs to full URIs; prints rows and counts.
- Verifies federated vs ground truth result sets.
- CLI: `--kg_name`, `--data_dir`, `--original_dir`, `--queries_file`.

### 7) `Spider/orchestrate_federation.py`
- Orchestrates the full pipeline:
  1) `generate_split_prompt.py --kg_name`
  2) `generate_config_from_llm.py`
  3) `run_split_with_generated_config.py`
  4) `generate_federated_queries.py --kg_name`
  5) `test_generated_federation.py --kg_name`
- CLI: `--kg_name` (default `pets_1`).

## Key Conventions
- Partition outputs: `splitted/{kg_name}/{kg_name}_part*.ttl`, `{kg_name}_remainder.ttl`.
- Federated queries JSON: `splitted/{kg_name}/{kg_name}_federated_queries.json`.
- SERVICE names = partition filenames without dir/extension.
- Join rule: If a partition stores FK as literal and another stores PK as URI, use `BIND(IRI(CONCAT(...)))` **and** also assert the PK triple on the bound URI inside the SERVICE.

## Current Limitations
- Splitter is regex-based; schema-aware splitting would be more robust.
- LLM can still guess wrong URI patterns; URI sampling and PK triple rule mitigate this.
- Verification compares federated vs original; relies on accurate stripping of SERVICE/GRAPH in tests.

