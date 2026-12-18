---
name: verify-qwen-agentworld
description: Prove the AgentWorldBench eval CLI works end to end against the stub, GLM 5.3, DeepSeek and Claude.
---

# Verify qwen-agentworld (AgentWorldBench provider-agnostic eval)

Run from the repo root (`~/projects/qwen-agentworld`). The venv already has `openai` + `pytest`;
invoke it as `env -u PYTHONPATH .venv/bin/python` (Hermes' PYTHONPATH breaks pydantic otherwise).
`awb` on PATH is a symlink to `bin/awb` (`ln -sf "$PWD/bin/awb" ~/.local/bin/awb`).

## 1. Offline contract suite (fast, no network)

```bash
env -u PYTHONPATH .venv/bin/python -m pytest tests/ -q
```
Pass: `24 passed` — a local stub of `/v1/chat/completions` plus fake `claude`/`codex` binaries
prove provider presets (`ollama-cloud`, `claude`, `codex`, ...), request shaping, retries,
`--resume` (judge resume, torn-tail repair, failed-generation redo), `--workers`, filters,
reasoning fallback, CLI backends (args, stdin flattening, `-o` answer file, failure retry) and
judge scoring.

## 2. Live GLM 5.3 on the Ollama Cloud plan (HTTP preset)

```bash
awb infer --data-dir ./AgentWorldBench --provider ollama-cloud --model glm-5.3 \
  --domain terminal --limit 1 --max-tokens 300 --output-dir /tmp/awb-glm53 --retry-backoff 1
python3 -c "import json;p=[json.loads(l) for l in open('/tmp/awb-glm53/predictions.jsonl')];print(len(p), len(p[0]['gen']), p[0].get('infer_error'))"
```
Pass: `1 <n> None` with `n > 0` (`glm-5.3` answers in `message.reasoning`; `extract_text` falls back).

## 3. Live DeepSeek API (HTTP preset)

```bash
awb infer --data-dir ./AgentWorldBench --provider deepseek --model deepseek-chat \
  --domain terminal --limit 1 --max-tokens 200 --output-dir /tmp/awb-ds --retry-backoff 1
awb judge --predictions /tmp/awb-ds/predictions.jsonl --judge-provider deepseek \
  --judge-model deepseek-chat --max-tokens 1500 --output-dir /tmp/awb-ds --retry-backoff 1
```
Pass: non-empty `gen`; `judged.jsonl` `failed: 0` and the score table prints (`Overall: <n>`).

## 4. Live Claude subscription via the Claude Code CLI

```bash
awb infer --data-dir ./AgentWorldBench --provider claude --model claude-sonnet-4-6 \
  --domain terminal --limit 1 --output-dir /tmp/awb-claude --retry-backoff 2
python3 -c "import json;p=[json.loads(l) for l in open('/tmp/awb-claude/predictions.jsonl')];print(len(p), len(p[0]['gen']), p[0].get('infer_error'))"
```
Pass: `1 <n> None`. Auth: `providers.py` reads `CLAUDE_CODE_OAUTH_TOKEN` from env, then
`~/.hermes/.env`, then `~/.dsh/.credentials.yaml` ref `ANTHROPIC_API_KEY` (the subscription OAuth
token). A transient `claude CLI exit 1: OAuth token revoked` self-heals on retry; if it persists,
re-run `claude setup-token` (needs the human).

## 5. Codex (ChatGPT plan) — quota-gated

```bash
awb infer --data-dir ./AgentWorldBench --provider codex --domain terminal --limit 1 \
  --output-dir /tmp/awb-codex --max-retries 1 --retry-backoff 0
```
With quota left: non-empty `gen` (answer read from codex's `-o` file). When exhausted the job
records `infer_error` ending in `You've hit your usage limit ... try again at <date>` — that is
the CLI speaking, not a harness failure. Models the ChatGPT account serves: `gpt-6-sol`,
`gpt-6-astra`, `gpt-6.1-sol`, `gpt-6.1-terra`, `gpt-5.6-sol`, `gpt-reserve`.

## Gotchas

- `AgentWorldBench/` (257 MB) is gitignored; re-download with
  `hf download Qwen/AgentWorldBench --repo-type dataset --local-dir ./AgentWorldBench`.
- Hosted APIs cap `max_tokens`; pass `--max-tokens` lower than the 32768 default.
- Claude CLI default model wants extra credits — always pass `--model claude-sonnet-4-6` (or
  `claude-opus-4-6`, `claude-haiku-4-5`).
- CLI providers ignore `--max-tokens`/`--temperature`; use `--workers 1` with them.
- Raw API keys here: `OPENAI_API_KEY` has zero credits, `ANTHROPIC_API_KEY` account has zero
  credits — use `--provider codex` / `--provider claude` for the paid subscriptions instead.
- 401/403 = wrong or missing key env var for that provider.
