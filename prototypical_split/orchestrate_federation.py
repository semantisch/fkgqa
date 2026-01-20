import argparse
import subprocess
import sys
import os
import time

def run_step(script_name, description, *args):
    print(f"\n{'='*60}")
    print(f"STEP: {description}")
    print(f"Running: {script_name} {' '.join(args)}")
    print(f"{'='*60}\n")
    
    start_time = time.time()
    
    # Check if script exists
    if not os.path.exists(script_name):
        print(f"Error: Script {script_name} not found!")
        sys.exit(1)
        
    cmd = [sys.executable, script_name] + list(args)
    
    try:
        result = subprocess.run(cmd, check=True, text=True)
        duration = time.time() - start_time
        print(f"\n[SUCCESS] Step completed in {duration:.2f} seconds.")
    except subprocess.CalledProcessError as e:
        print(f"\n[FAILURE] Step failed with exit code {e.returncode}.")
        sys.exit(1)

def main():
    parser = argparse.ArgumentParser(description="Orchestrate the federation benchmark pipeline.")
    parser.add_argument("--kg_name", default="pets_1", help="Knowledge graph name, e.g., pets_1, car_1")
    args = parser.parse_args()

    kg = args.kg_name

    print("Starting Federation Benchmark Generation Pipeline...\n")
    
    # Define paths
    base_dir = "Spider"
    
    # 1. Generate Prompt for Splitting
    run_step(
        f"{base_dir}/generate_split_prompt.py",
        "1. Generate Prompt for Dataset Splitting",
        "--kg_name", kg
    )
    
    # 2. Call LLM to get Config
    run_step(
        f"{base_dir}/generate_config_from_llm.py",
        "2. Call LLM to Generate Python Config"
    )
    
    # 3. Execute Split
    run_step(
        f"{base_dir}/run_split_with_generated_config.py",
        "3. Execute Dataset Partitioning (Splitting)"
    )
    
    # 4. Generate Federated Queries
    run_step(
        f"{base_dir}/generate_federated_queries.py",
        "4. Generate Federated SPARQL Queries",
        "--kg_name", kg
    )
    
    # 5. Run Tests
    run_step(
        f"{base_dir}/test_generated_federation.py",
        "5. Test Generated Queries against Partitions",
        "--kg_name", kg
    )
    
    print(f"\n{'='*60}")
    print("PIPELINE COMPLETED SUCCESSFULLY")
    print(f"{'='*60}")

if __name__ == "__main__":
    main()

