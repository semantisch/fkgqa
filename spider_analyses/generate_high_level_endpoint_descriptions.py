#!/usr/bin/env python3
import argparse
import os
from pathlib import Path

from openai import OpenAI


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def build_prompt(dataset: str, shard_id: int, void_text: str, ttl_text: str) -> str:
    return f"""You are an expert at summarizing RDF endpoint contents.

Goal: write a high-level thematic description of the endpoint content that does NOT explicitly list or name any concrete classes, predicates, or URIs found in the data.
Avoid enumerating schema elements and avoid describing data structure (no “includes X, Y, Z” lists, no field-level details).
Instead, summarize the subject matter in natural language at a broad level.
Keep it to one concise phrase (single sentence, no semicolons), and stay high-level.
Do not mention identifiers, counts, or specific relationships.

Dataset: {dataset}
Shard: {shard_id}

VoID description:
```ttl
{void_text}
```

Shard triples:
```ttl
{ttl_text}
```
"""


def generate_description(model: str, prompt: str, api_key: str | None) -> str:
    client = OpenAI(api_key=api_key)
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "You produce concise, high-level endpoint summaries."},
            {"role": "user", "content": prompt},
        ],
    )
    return response.choices[0].message.content.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate high-level endpoint descriptions.")
    parser.add_argument("dataset", type=str, help="Dataset name (e.g., battle_death)")
    parser.add_argument("shard", type=int, help="Shard number (e.g., 1)")
    parser.add_argument(
        "--void-root",
        type=Path,
        default=Path("spider_analyses/void_descriptions"),
        help="Root directory for VoID descriptions",
    )
    parser.add_argument(
        "--shard-root",
        type=Path,
        default=Path("spider_analyses/federated_datasets"),
        help="Root directory for shard TTL files",
    )
    parser.add_argument(
        "--out-root",
        type=Path,
        default=Path("spider_analyses/high_level_endpoint_descriptions"),
        help="Output directory for high-level descriptions",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=os.environ.get("OPENAI_MODEL", "gpt-5.2-2025-12-11"),
        help="Model to use for the description",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=os.environ.get("OPENAI_API_KEY"),
        help="OpenAI API key (or set OPENAI_API_KEY)",
    )
    args = parser.parse_args()

    if args.shard == 0:
        void_name = "shard_base_void.ttl"
        shard_name = "shard_base.ttl"
    else:
        void_name = f"shard{args.shard}_void.ttl"
        shard_name = f"shard{args.shard}.ttl"
    void_path = args.void_root / args.dataset / void_name
    shard_path = args.shard_root / args.dataset / shard_name

    if not void_path.exists():
        raise FileNotFoundError(f"VoID file not found: {void_path}")
    if not shard_path.exists():
        raise FileNotFoundError(f"Shard TTL not found: {shard_path}")

    void_text = read_text(void_path)
    shard_text = read_text(shard_path)
    if not shard_text.strip():
        out_dir = args.out_root / args.dataset
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"shard{args.shard}.txt"
        out_path.write_text("This is an empty endpoint.\n", encoding="utf-8")
        print(f"Wrote description to {out_path}")
        return

    prompt = build_prompt(args.dataset, args.shard, void_text, shard_text)
    description = generate_description(args.model, prompt, args.api_key)

    out_dir = args.out_root / args.dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"shard{args.shard}.txt"
    out_path.write_text(description + "\n", encoding="utf-8")

    print(f"Wrote description to {out_path}")


if __name__ == "__main__":
    main()
