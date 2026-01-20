import os
import re
from openai import OpenAI
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

def get_config_from_llm(prompt_file="prompt_for_split.txt", output_file="generated_config.py"):
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print("Error: GEMINI_API_KEY not found in environment variables.")
        return

    client = OpenAI(
        api_key=api_key,
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
    )

    try:
        with open(prompt_file, "r") as f:
            prompt_content = f.read()
    except FileNotFoundError:
        print(f"Error: Prompt file '{prompt_file}' not found.")
        return

    print("Sending prompt to LLM...")
    try:
        response = client.chat.completions.create(
            model="gemini-2.5-pro", 
            messages=[
                {"role": "system", "content": "You are a Python configuration generator. You only output valid Python code blocks containing configuration dictionaries."},
                {"role": "user", "content": prompt_content}
            ]
        )
        
        llm_output = response.choices[0].message.content
        
        # Extract code block
        code_match = re.search(r"```python\n(.*?)```", llm_output, re.DOTALL)
        if code_match:
            config_code = code_match.group(1)
        else:
            # Fallback: assume the whole output is code if no blocks found
            config_code = llm_output.replace("```python", "").replace("```", "")
            
        print(f"Writing configuration to {output_file}...")
        with open(output_file, "w") as f:
            f.write(config_code)
            
        print("Success.")
        
    except Exception as e:
        print(f"Error calling LLM: {e}")

if __name__ == "__main__":
    get_config_from_llm()

