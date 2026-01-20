import json
import importlib.util
import os
import sys

# Import the existing KGSplitter class
# Assuming general_splitter.py is in the same directory or python path
# If not, we might need to adjust this import
try:
    from Spider.general_splitter import KGSplitter
except ImportError:
    # Fallback if running from root
    sys.path.append(os.getcwd())
    from Spider.general_splitter import KGSplitter

def run_split_from_config(config_path="generated_config.py"):
    # 1. Load the generated configuration module dynamically
    spec = importlib.util.spec_from_file_location("generated_conf", config_path)
    if not spec or not spec.loader:
        print(f"Error: Could not load configuration from {config_path}")
        return

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    # 2. Find the config dictionary in the module
    # We look for variables ending in '_config' or just use the first dict found
    config_dict = None
    for attr_name in dir(module):
        if attr_name.endswith("_config") and isinstance(getattr(module, attr_name), dict):
            config_dict = getattr(module, attr_name)
            print(f"Found configuration: {attr_name}")
            break
    
    if not config_dict:
        print("Error: No configuration dictionary found in the file (variable should end with '_config').")
        return

    # 3. Run the Splitter
    try:
        splitter = KGSplitter(config_dict)
        splitter.split()
        splitter.close()
        print("\nSplitting complete!")
        
        # Print output locations for verification
        print(f"Default Output: {config_dict.get('default_output')}")
        for p in config_dict.get('partitions', []):
            print(f"Partition: {p.get('output_file')}")
            
    except Exception as e:
        print(f"An error occurred during splitting: {e}")

if __name__ == "__main__":
    # You can pass the path to the config file as an argument
    conf_path = sys.argv[1] if len(sys.argv) > 1 else "generated_config.py"
    run_split_from_config(conf_path)

