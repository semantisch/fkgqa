import argparse
import json
import os
import sys

# This script only builds the prompt for the LLM to design a split config.
# It reads the OWL schema and sample NL questions, constructs the prompt,
# and writes it to a file (e.g., prompt_for_split.txt).
# The prompt is then consumed by generate_config_from_llm.py, which calls the LLM
# and writes the resulting config (generated_config.py).

def generate_prompt(kg_name, owl_path, dev_json_path):
    # 1. Read Schema
    try:
        with open(owl_path, 'r') as f:
            schema_content = f.read()
    except FileNotFoundError:
        return f"Error: OWL file not found at {owl_path}"

    # 2. Read Questions
    try:
        with open(dev_json_path, 'r') as f:
            all_data = json.load(f)
            # Filter for the specific KG
            questions = [item['question'] for item in all_data if item['kg_name'] == kg_name]
            # Take a sample (e.g., first 10 or random) to fit in context
            sample_questions = questions[:15] 
    except FileNotFoundError:
        return f"Error: JSON file not found at {dev_json_path}"

    # 3. Construct Prompt
    prompt = f"""
You are an expert in Semantic Web, SPARQL, and Database Federation.
I have a Knowledge Graph (RDF dataset) named '{kg_name}'. 
I want to simulate a federated environment by splitting this single dataset into 2 distinct logical partitions (files).

Here is the OWL Schema for the dataset:
```xml
{schema_content}
```

Here are some example Natural Language questions users ask about this data:
```text
{json.dumps(sample_questions, indent=2)}
```

**Task:**
1. Analyze the schema and questions to determine a logical "Business Split". For example, separating "Student Records" from "Pet Registry", or "manufacturers" from "products".
2. Generate a Python configuration dictionary for a splitter script. 
    - The config uses simple substring matching on the triples to decide where they go.
    - `input_file` should be `Spider/spider4sparql_dev/materialized_triples/{kg_name}.ttl`
    - Define 2 partitions with `output_file` paths like `Spider/spider4sparql_dev/materialized_triples/splitted/{kg_name}/{kg_name}_part1.ttl` and `Spider/spider4sparql_dev/materialized_triples/splitted/{kg_name}/{kg_name}_part2.ttl` (use meaningful suffixes).
    - Provide a list of unique URI substrings (predicates or class paths) for the `patterns` list to catch relevant triples for each partition.
    - Anything not matched goes to `default_output` (e.g. `Spider/spider4sparql_dev/materialized_triples/splitted/{kg_name}/{kg_name}_remainder.ttl`).

**Output Format:**
Return ONLY the valid Python dictionary (JSON-compatible) enclosed in a code block. Do not write the full script, just the configuration dictionary variable named `{kg_name}_config`.

Example format:
```python
{kg_name}_config = {{
    "input_file": "Spider/spider4sparql_dev/materialized_triples/{kg_name}.ttl",
    "default_output": "Spider/spider4sparql_dev/materialized_triples/splitted/{kg_name}/{kg_name}_remainder.ttl",
    "partitions": [
        {{
            "output_file": "Spider/spider4sparql_dev/materialized_triples/splitted/{kg_name}/{kg_name}_part1.ttl",
            "patterns": ["http://valuenet/ontop/some_class", "http://valuenet/ontop/some_property"]
        }},
        {{
            "output_file": "Spider/spider4sparql_dev/materialized_triples/splitted/{kg_name}/{kg_name}_part2.ttl",
            "patterns": ["http://valuenet/ontop/other_class"]
        }}
    ]
}}
```
"""
    return prompt

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate split prompt for a KG")
    parser.add_argument("--kg_name", default="pets_1", help="Knowledge graph name, e.g., pets_1")
    parser.add_argument("--owl_path", help="Path to OWL schema")
    parser.add_argument("--dev_json_path", default="Spider/Spider4SPARQL/nl_sparql_pairs/dev/dev.json", help="Path to dev.json")
    parser.add_argument("--output", default="prompt_for_split.txt", help="Where to write the prompt")
    args = parser.parse_args()

    kg = args.kg_name
    owl_default = f"Spider/Spider4SPARQL/knowledge_graph_construction/dev_files/bootstrapper.spider_{kg}/mpboot_spider_{kg}.owl"
    owl_path = args.owl_path or owl_default

    output_prompt = generate_prompt(kg, owl_path, args.dev_json_path)
    
    # Write to a file for the user to inspect/use
    with open(args.output, "w") as f:
        f.write(output_prompt)
        
    print(f"Prompt generated and saved to '{args.output}'.")
    print("Content preview:\n")
    print(output_prompt[:500] + "...\n(truncated)")

