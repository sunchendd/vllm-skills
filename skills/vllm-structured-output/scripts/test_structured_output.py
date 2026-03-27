#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
test_structured_output.py — Smoke test for vLLM guided decoding.

Tests JSON schema, regex, choice, and grammar constraints against a running
vLLM server.

Usage:
    python3 test_structured_output.py <model> [--url URL]

Example:
    python3 test_structured_output.py Qwen/Qwen2.5-7B-Instruct
    python3 test_structured_output.py Qwen/Qwen2.5-7B-Instruct --url http://localhost:8000
"""

import argparse
import json
import sys
import re

try:
    from openai import OpenAI
except ImportError:
    print("ERROR: openai package not installed. Run: pip install openai")
    sys.exit(1)


PASS = "✓"
FAIL = "✗"
results: list[tuple[str, bool, str]] = []


def record(name: str, ok: bool, detail: str = "") -> None:
    status = PASS if ok else FAIL
    print(f"  {status} {name}" + (f": {detail}" if detail else ""))
    results.append((name, ok, detail))


def test_json_schema(client: OpenAI, model: str) -> None:
    print("\n[1/4] JSON Schema")
    schema = {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "age": {"type": "integer"},
        },
        "required": ["name", "age"],
    }
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "Generate a person named Alice who is 30 years old."}],
            max_tokens=64,
            extra_body={"guided_json": schema},
        )
        content = resp.choices[0].message.content or ""
        parsed = json.loads(content)
        ok = isinstance(parsed.get("name"), str) and isinstance(parsed.get("age"), int)
        record("valid JSON with required fields", ok, content[:80])
    except Exception as e:
        record("valid JSON with required fields", False, str(e))


def test_regex(client: OpenAI, model: str) -> None:
    print("\n[2/4] Regex")
    pattern = r"[0-9]{4}-[0-9]{2}-[0-9]{2}"
    try:
        resp = client.completions.create(
            model=model,
            prompt="Today's date in YYYY-MM-DD format is: ",
            max_tokens=16,
            extra_body={"guided_regex": pattern},
        )
        content = resp.choices[0].text or ""
        ok = bool(re.fullmatch(pattern, content.strip()))
        record("output matches YYYY-MM-DD regex", ok, repr(content.strip()))
    except Exception as e:
        record("output matches YYYY-MM-DD regex", False, str(e))


def test_choice(client: OpenAI, model: str) -> None:
    print("\n[3/4] Choice (enum)")
    choices = ["positive", "negative", "neutral"]
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "Classify the sentiment: 'I love this product!'"}],
            max_tokens=8,
            extra_body={"guided_choice": choices},
        )
        content = (resp.choices[0].message.content or "").strip()
        ok = content in choices
        record("output is one of the allowed choices", ok, repr(content))
    except Exception as e:
        record("output is one of the allowed choices", False, str(e))


def test_grammar(client: OpenAI, model: str) -> None:
    print("\n[4/4] EBNF Grammar")
    grammar = (
        'root ::= color\n'
        'color ::= "red" | "green" | "blue" | "yellow" | "black" | "white"'
    )
    try:
        resp = client.completions.create(
            model=model,
            prompt="Name a color: ",
            max_tokens=8,
            extra_body={"guided_grammar": grammar},
        )
        content = (resp.choices[0].text or "").strip()
        valid_colors = {"red", "green", "blue", "yellow", "black", "white"}
        ok = content.lower() in valid_colors
        record("output conforms to grammar", ok, repr(content))
    except Exception as e:
        record("output conforms to grammar", False, str(e))


def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke test vLLM structured output")
    parser.add_argument("model", help="Model name as served by vLLM")
    parser.add_argument("--url", default="http://localhost:8000/v1",
                        help="vLLM server URL (default: http://localhost:8000/v1)")
    args = parser.parse_args()

    print("================================================")
    print("vLLM Structured Output Smoke Test")
    print(f"  Model: {args.model}")
    print(f"  URL:   {args.url}")
    print("================================================")

    client = OpenAI(base_url=args.url, api_key="dummy")

    test_json_schema(client, args.model)
    test_regex(client, args.model)
    test_choice(client, args.model)
    test_grammar(client, args.model)

    passed = sum(1 for _, ok, _ in results if ok)
    total = len(results)
    print(f"\n================================================")
    print(f"Results: {passed}/{total} passed")
    print("================================================")
    sys.exit(0 if passed == total else 1)


if __name__ == "__main__":
    main()
