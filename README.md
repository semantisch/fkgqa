# FKGQA Benchmark Bundle

This bundle provides the data and code to reconstruct, run, and evaluate the federated KGQA benchmark derived from Spider4SPARQL.

## Contents
- `Spider4SPARQL_clean/` — source NL/SPARQL pairs, KG construction assets, prompts, and upstream documentation.
- `dev_set_clean/` — materialized TTL graphs; `dev_set_clean/materialized_triples/` holds the dev shards used in experiments.
- `prototypical_split/` — LLM-assisted pipeline to propose splits, generate configs, materialize partitioned TTLs, author federated queries, and verify them against ground truth.
- `spider_analyses/` — sharding/VoID/golden-result scripts and generated artifacts (shard TTLs, VoID/linksets, gold SPARQL JSON, query analyses).

## Benchmark construction workflow
Rebuild the benchmark from the clean dataset:

1) **Prepare input KGs**  
   Use the single-KG TTLs from `Spider4SPARQL_clean/knowledge_graph_construction/` or the ready-made graphs in `dev_set_clean/materialized_triples/`.

2) **Generate splits and federated queries**  
   ```bash
   cd prototypical_split
   python orchestrate_federation.py --kg_name <kg_basename>
   ```
   This invokes `generate_split_prompt.py` → `generate_config_from_llm.py` → `run_split_with_generated_config.py` to create partitions in `splitted/<kg_name>/`, then `generate_federated_queries.py` to author five federated queries, and `test_generated_federation.py` to compare federated vs. ground truth execution.

3) **Sharding analyses and gold answers**  
   In `spider_analyses/`, run `apply_sharding_all.py` (or `apply_sharding_rules.py`) to materialize shards; `compute_golden_standard.py` for gold SPARQL JSON; `compute_void_descriptions.py` and `compute_void_linksets.py` for VoID metadata; and `query_potential_fanout.py` / `query_shard_coverage.py` for shard coverage statistics.

4) **Evaluation (external to this bundle)**  
   Evaluation scripts, traces, and results have been moved to `../Evaluation/`. Use that folder to run agents/models; this bundle only contains the benchmark data and generation pipelines.

## Citation
Source dataset:

[Kosten et al., 2023] Catherine Kosten, Philippe Cudré-Mauroux, and Kurt Stockinger. *Spider4SPARQL: A complex benchmark for evaluating knowledge graph question answering systems.* In 2023 IEEE International Conference on Big Data (BigData), pages 5272–5281. IEEE, 2023.
