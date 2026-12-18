---
name: verify-qwen-agentworld
description: Prove the AgentWorldBench eval CLI works end to end against the stub, Ollama and DeepSeek.
---

# Verify qwen-agentworld (AgentWorldBench provider-agnostic eval)

Run from the repo root (`~/projects/qwen-agentworld`). The venv already has `openai` + `pytest`;
invoke it as `env -u PYTHONPATH .venv/bin/python` (Hermes' PYTHONPATH breaks pydantic otherwise).

## 1. Offline contract suite (fast, no network)

```bash
env -u PYTHONPATH .venv/bin/python -m pytest tests/ -q
```
Pass: `15 passed` — a local stub of `/v1/chat/completions` proves provider presets, per-model
request shaping (`max_tokens` vs `max_completion_tokens`, temperature omission), retries,
`--resume` (judge resume, torn-tail repair, failed-generation redo), `--workers`, `--domain`,
`--limit`, reasoning_content/reasoning fallback and judge scoring.

## 2. Live local model (Ollama, free)

```bash
cd eval && env -u PYTHONPATH ../.venv/bin/python eval.py infer \
  --data-dir ../AgentWorldBench --provider ollama --model qwen3.5:4b \
  --domain terminal --limit 1 --max-tokens 300 --output-dir /tmp/awb-ol --retry-backoff 1
python3 -c "import json;p=[json.loads(l) for l in open('/tmp/awb-ol/predictions.jsonl')];print(len(p), len(p[0]['gen']), p[0].get('infer_error'))"
```
Pass: `1 <n> None` with `n > 0` (qwen3.5 is a reasoning model — the answer arrives in
`message.reasoning`; `extract_text` falls back to it).

## 3. Live hosted model (DeepSeek)

```bash
cd eval
export DEEPSEEK_API_KEY=$(grep -m1 '^DEEPSEEK_API_KEY=' ~/.hermes/.env | cut -d= -f2-)
env -u PYTHONPATH ../.venv/bin/python eval.py infer --data-dir ../AgentWorldBench \
  --provider deepseek --model deepseek-chat --domain terminal --limit 1 --max-tokens 200 \
  --output-dir /tmp/awb-ds --retry-backoff 1
env -u PYTHONPATH ../.venv/bin/python eval.py judge --predictions /tmp/awb-ds/predictions.jsonl \
  --judge-provider deepseek --judge-model deepseek-chat --max-tokens 1500 \
  --output-dir /tmp/awb-ds --retry-backoff 1
```
Pass: infer logs `HTTP/1.1 200 OK` and writes a non-empty `gen`; judge writes
`judged.jsonl` with `failed: 0` and the score table prints (`Overall: <n>`).

## 4. Back-compat (upstream invocation unchanged)

```bash
cd eval && env -u PYTHONPATH ../.venv/bin/python eval.py infer --help | grep -E "model-base-url|model-name"
```
`--model-base-url` / `--model-name` still parse (hidden aliases of `--base-url` / `--model`).

## Gotchas

- `AgentWorldBench/` (257 MB) is gitignored; re-download with
  `hf download Qwen/AgentWorldBench --repo-type dataset --local-dir ./AgentWorldBench`.
- Hosted APIs cap `max_tokens`; pass `--max-tokens` lower than the 32768 default.
- 401/403 = wrong or missing key env var for that provider.
