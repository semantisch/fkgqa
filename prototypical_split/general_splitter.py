import re
import sys
import json
import os

class KGSplitter:
    def __init__(self, config):
        """
        Initialize the splitter with a configuration dictionary.
        
        Config structure:
        {
            "input_file": "path/to/input.ttl",
            "default_output": "path/to/default_output.ttl",
            "partitions": [
                {
                    "output_file": "path/to/partition1.ttl",
                    "patterns": ["pattern1", "pattern2"]
                },
                ...
            ]
        }
        """
        self.config = config
        self.input_file = config['input_file']
        
        # Open output files
        self.file_handles = {}
        
        # Ensure directories exist
        for part in config['partitions']:
            out_path = part['output_file']
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            self.file_handles[out_path] = open(out_path, 'w')
            
        default_path = config['default_output']
        os.makedirs(os.path.dirname(default_path), exist_ok=True)
        self.file_handles[default_path] = open(default_path, 'w')

    def split(self):
        print(f"Splitting {self.input_file}...")
        
        try:
            with open(self.input_file, 'r') as f_in:
                for line in f_in:
                    if not line.strip():
                        continue
                    
                    matched = False
                    
                    # Check against partitions in order
                    for part in self.config['partitions']:
                        # If any pattern matches, write to this partition
                        for pattern in part['patterns']:
                            if pattern in line:
                                self.file_handles[part['output_file']].write(line)
                                matched = True
                                break # Break patterns loop
                        
                        if matched:
                            break # Break partitions loop
                    
                    if not matched:
                        self.file_handles[self.config['default_output']].write(line)
        except FileNotFoundError:
            print(f"Error: Input file {self.input_file} not found.")

    def close(self):
        for fh in self.file_handles.values():
            fh.close()
        print("Done.")

