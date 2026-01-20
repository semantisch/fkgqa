# spider_analyses

This folder contains analysis artefacts, scripts, and outputs for sharding and evaluating Spider4SPARQL datasets.

## Core scripts
- apply_sharding_rules.py: apply a selected rule set to a TTL file and materialise shards.
- apply_sharding_all.py: batch sharding across datasets.
- compute_golden_standard.py: generate gold results for canonical queries on full KGs.
- compute_void_descriptions.py: compute VoID statistics per shard.
- compute_void_linksets.py: extend VoID with linksets between shards.
- query_potential_fanout.py: compute rule-implied shard fan-out per query.
- query_shard_coverage.py: compute realised shard coverage per query over materialised shards.
- sparql_query_analysis.py: parse and analyse query structures.

## Inputs and intermediate data
- dev_queries_algebra.json: parsed query algebra with triple patterns.
- dev_queries_sharding.json: sharding applicability and inferred classes per query.
- dev_queries_with_ids_versions.json: queries with IDs/versions plus parsed metadata (operators, prefixes, join variables, sharding applicability).
- dev_unique_queries_per_kg.json: deduplicated queries by KG.
- sharding_asp_encoding.lp: ASP encoding for rule selection.
- asp_problem_definitions/: per-KG ASP instances, rule maps, and solutions.
- applicability_summary.json, sharding_summary.json: aggregate stats.

## Materialised datasets
- federated_datasets/: shard TTLs and per-KG shard stats.
- void_descriptions/: VoID descriptions per shard.
- void_descriptions_with_linksets/: VoID + linksets per shard.

## Evaluation artefacts
- golden_standard_results/: per-query gold results (SPARQL JSON) and per-KG stats.
- query_potential_fanout.json: rule-implied shard counts and IDs per query.
- query_shard_coverage.json: realised shard counts and shard names per query.
- query_graph_visualisations/: visual outputs for query graphs (visualise operators).

## Misc
- _tmp_sharding.json: temporary sharding output.
- trash/: old or exploratory outputs.
