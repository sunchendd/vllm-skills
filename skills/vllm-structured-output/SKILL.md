---
name: vllm-structured-output
description: Generate structured outputs with vLLM using guided decoding. Use when constraining model output to a JSON schema, regex pattern, fixed choices, or EBNF/GBNF grammar.
---

# vLLM Structured Output (Guided Decoding)

Constrain model output to a specific format using vLLM's guided decoding.

## JSON Schema

Force the model to output valid JSON matching a schema:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="dummy")

response = client.chat.completions.create(
    model="<model>",
    messages=[{"role": "user", "content": "Give me info about a person named Alice, age 30"}],
    extra_body={
        "guided_json": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "age": {"type": "integer"},
                "email": {"type": "string", "format": "email"}
            },
            "required": ["name", "age"]
        }
    }
)
print(response.choices[0].message.content)
```

Via curl:

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "<model>",
    "messages": [{"role": "user", "content": "Give info about Alice, 30"}],
    "guided_json": {
      "type": "object",
      "properties": {
        "name": {"type": "string"},
        "age":  {"type": "integer"}
      },
      "required": ["name", "age"]
    }
  }'
```

## Regex Pattern

Constrain output to match a regular expression:

```bash
# Force output to be an IPv4 address
curl http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "<model>",
    "prompt": "The server IP address is: ",
    "guided_regex": "[0-9]{1,3}\\.[0-9]{1,3}\\.[0-9]{1,3}\\.[0-9]{1,3}"
  }'

# Force a date in YYYY-MM-DD format
curl http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "<model>",
    "prompt": "Today'\''s date is: ",
    "guided_regex": "[0-9]{4}-[0-9]{2}-[0-9]{2}"
  }'
```

## Choice (Enum)

Constrain output to one of a fixed set of strings:

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "<model>",
    "messages": [{"role": "user", "content": "Classify: Great product! Very happy."}],
    "guided_choice": ["positive", "negative", "neutral"]
  }'
```

## EBNF Grammar

Constrain output to a formal grammar (useful for code generation, expressions, DSLs):

```bash
curl http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "<model>",
    "prompt": "A simple arithmetic expression: ",
    "guided_grammar": "root ::= expr\nexpr ::= number | expr op expr | \"(\" expr \")\"\nnumber ::= [0-9]+\nop ::= \"+\" | \"-\" | \"*\" | \"/\""
  }'
```

## Scripts

```bash
# Smoke test all 4 constraint types (JSON schema, regex, choice, grammar)
python3 scripts/test_structured_output.py Qwen/Qwen2.5-7B-Instruct
python3 scripts/test_structured_output.py <model> --url http://localhost:8000/v1
```

## Backend Configuration

Select the guided decoding backend at server startup:

```bash
# Default: auto (prefers xgrammar, falls back to outlines)
vllm serve <model>

# Force xgrammar (faster JSON/regex, recommended)
vllm serve <model> --guided-decoding-backend xgrammar

# Force outlines (broader grammar support)
vllm serve <model> --guided-decoding-backend outlines

# Disable guided decoding
vllm serve <model> --guided-decoding-backend disabled
```

Install backends if needed:

```bash
pip install xgrammar    # for xgrammar backend
pip install outlines    # for outlines backend
```

## Notes

- `xgrammar` is faster than `outlines` for JSON schema and regex; use it for production.
- `outlines` supports more complex EBNF grammars.
- Guided decoding adds a small overhead to TTFT (grammar compilation on first use is cached).
- The `guided_json` field accepts a JSON Schema dict, a Pydantic model class, or a schema URL.
- Whitespace in JSON output is controlled by `guided_whitespace_pattern` (default allows any).

## Troubleshooting

| Symptom | Fix |
|---------|-----|
| Schema not respected | Ensure `--guided-decoding-backend` is not `disabled` |
| Grammar compilation error | Verify EBNF syntax; try switching to `outlines` backend |
| Output truncated mid-JSON | Increase `max_tokens` — constrained decoding may need more budget |
| `ImportError: xgrammar` | `pip install xgrammar` |
| Very slow first request | Expected — grammar compiles on first use; subsequent requests are cached |
