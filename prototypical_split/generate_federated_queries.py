import argparse
import json
import os
import re
from openai import OpenAI
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

def generate_federated_queries(kg_name, owl_path, dev_json_path, split_config_path="generated_config.py", output_file=None):
    if not output_file:
        output_file = f"Spider/spider4sparql_dev/materialized_triples/splitted/{kg_name}/{kg_name}_federated_queries.json"

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print("Error: GEMINI_API_KEY not found.")
        return

    # 1. Read the Config to know the partitions
    try:
        with open(split_config_path, 'r') as f:
            config_content = f.read()
            # Extract output paths from config content (naive regex)
            partition_paths = re.findall(r'"output_file":\s*"(.*?)"', config_content)
    except FileNotFoundError:
        print(f"Error: Config file {split_config_path} not found.")
        return

    # 1.5 Inspect Data for URI Patterns (collect a few examples per partition)
    uri_patterns = []
    for p_path in partition_paths:
        samples = set()
        try:
            with open(p_path, 'r') as f:
                # Read first 400 lines to find multiple samples
                for i, line in enumerate(f):
                    if i > 400: break
                    match = re.search(r'<(http://valuenet/ontop/[^>]+)>', line)
                    if match:
                        uri = match.group(1)
                        if any(tok in uri for tok in ["=", "id", "pk", "student", "pet", "car", "flight", "maker"]):
                            samples.add(uri)
                        if len(samples) >= 3:
                            break
            if samples:
                uri_patterns.append(f"Samples in {os.path.basename(p_path)}: " + ", ".join(sorted(samples)))
        except Exception as e:
            print(f"Warning: Could not read partition {p_path} for sampling: {e}")
    
    uri_hint = "\n".join(uri_patterns)

    # 2. Read Schema
    try:
        with open(owl_path, 'r') as f:
            schema_content = f.read()
    except FileNotFoundError:
        print(f"Error: OWL file {owl_path} not found.")
        return

    # 3. Read Original Questions
    try:
        with open(dev_json_path, 'r') as f:
            all_data = json.load(f)
            # Get original queries for this KG to use as reference
            original_pairs = [item for item in all_data if item['kg_name'] == kg_name]
            # Take a sample
            sample_pairs = original_pairs[:10]
    except FileNotFoundError:
        print(f"Error: JSON file {dev_json_path} not found.")
        return

    # 4. Construct Prompt
    prompt = f"""
You are an expert in SPARQL 1.1 Federation.
I have split the Knowledge Graph '{kg_name}' into partitions based on the following Python configuration:

```python
{config_content}
```

Here is the OWL Schema of the original dataset:
```xml
{schema_content}
```

**Observed URI Patterns in Data (Use these EXACT patterns for construction):**
{uri_hint}

**Task:**
Create 5 complex Federated SPARQL queries (with their natural language questions) that require joining data across these new partitions.
The queries should use `SERVICE <partition_filename_without_extension>` clauses.

For example, if the config has a partition outputting to `.../splitted/{kg_name}/pets_1_student_data.ttl`, use `SERVICE <pets_1_student_data> {{ ... }}` (i.e., use the filename without directory or extension as the SERVICE name).

**Requirements:**
1. The queries must correspond to realistic questions (e.g., "Find students who own a specific type of pet").
2. They MUST require data from at least 2 different partitions to be answered (i.e., they must be true federated joins).
3. **SYNTAX RULE:** Do NOT use invalid syntax like `prefix<uri>`. Use either full URIs `<http://...>` OR `prefix:localName`. NEVER mix them.
   - BAD: `onto<http://valuenet/ontop/student>`
   - GOOD: `<http://valuenet/ontop/student>`
4. Output valid JSON format.

**CRITICAL DATA MODEL NOTE:**
In these datasets, "Foreign Keys" are often stored as **Literals** (e.g., `?x :table#foreign_key_id "1002"^^xsd:integer`), while the entities in the other table use **URIs** (e.g., `<http://.../Table/primary_key=1002>`).
To successfully join them, your SPARQL queries **MUST** perform a transformation. 

**Example of a correct join strategy (Generic Pattern):**
```sparql
PREFIX : <http://valuenet/ontop/>
SELECT ?name WHERE {{
  SERVICE <partition_A> {{
    ?link a :LinkTable .
    ?link :LinkTable#ref_id ?id_literal .   # This matches "1002"
  }}
  SERVICE <partition_B> {{
    # CONSTRUCT the URI from the literal to join
    # The URI pattern usually follows the class name and primary key attribute
    BIND(IRI(CONCAT("http://valuenet/ontop/TargetClass/pk_attribute=", STR(?id_literal))) AS ?target_uri)
    
    ?target_uri a :TargetClass .
    # IMPORTANT: Also include the PK triple to bind the URI to the literal
    ?target_uri :TargetClass#pk_attribute ?id_literal .
    ?target_uri :TargetClass#name ?name .
  }}
}}
```
**You MUST use this `BIND(IRI(CONCAT(...)))` pattern (or similar logic) whenever joining across these partitions.**
**Also include the matching PK triple (e.g., `?target_uri :student#stuid ?stuid_literal`) inside the same SERVICE block.**

**Analyze the provided Schema to determine the correct URI pattern (e.g., `http://valuenet/ontop/student/stuid=`) for the entities you are joining.**

**Reference - Original Non-Federated Questions (for inspiration):**
{json.dumps(sample_pairs, indent=2)}

**Output:**
Return ONLY a valid JSON array of objects. Each object must have:
- "kg_name": "{kg_name}"
- "question": "The natural language question"
- "query": "The SPARQL query with SERVICE clauses"

Example:
[
  {{
    "kg_name": "{kg_name}",
    "question": "...",
    "query": "SELECT ... WHERE {{ SERVICE <partition_A> {{ ... }} SERVICE <partition_B> {{ ... }} }}"
  }}
]
"""

    client = OpenAI(
        api_key=api_key,
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
    )

    print("Sending prompt to LLM to generate federated queries...")
    try:
        response = client.chat.completions.create(
            model="gemini-2.5-pro",
            messages=[
                {"role": "system", "content": "You are a SPARQL Federation expert. Output only valid JSON."},
                {"role": "user", "content": prompt}
            ]
        )
        
        llm_output = response.choices[0].message.content
        
        # Clean up markdown code blocks if present
        json_str = llm_output.replace("```json", "").replace("```", "").strip()
        
        # Validate JSON
        data = json.loads(json_str)
        
        # Ensure output directory exists
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        
        with open(output_file, 'w') as f:
            json.dump(data, f, indent=4)
            
        print(f"Success! Generated {len(data)} federated queries in {output_file}")
        
    except Exception as e:
        print(f"Error: {e}")
        if 'llm_output' in locals():
            print("Raw Output was:", llm_output)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate federated queries for a KG")
    parser.add_argument("--kg_name", default="pets_1", help="Knowledge graph name (e.g., pets_1, car_1)")
    parser.add_argument("--owl_path", help="Path to OWL schema")
    parser.add_argument("--dev_json_path", default="Spider/Spider4SPARQL/nl_sparql_pairs/dev/dev.json", help="Path to dev.json")
    parser.add_argument("--config_path", default="generated_config.py", help="Path to generated split config")
    parser.add_argument("--output_file", help="Output JSON for federated queries")
    args = parser.parse_args()

    kg = args.kg_name
    owl_default = f"Spider/Spider4SPARQL/knowledge_graph_construction/dev_files/bootstrapper.spider_{kg}/mpboot_spider_{kg}.owl"
    owl_path = args.owl_path or owl_default
    output = args.output_file or f"Spider/spider4sparql_dev/materialized_triples/splitted/{kg}/{kg}_federated_queries.json"

    generate_federated_queries(kg, owl_path, args.dev_json_path, args.config_path, output)

