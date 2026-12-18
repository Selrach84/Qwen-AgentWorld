"""Provider-agnostic AgentWorldBench evaluation — offline contract tests.

A local stub of the OpenAI Chat Completions API stands in for a model endpoint, so these
tests prove the CLI actually drives any OpenAI-compatible server: presets, per-model request
shaping, retries, resume, concurrency, and judge scoring.

Run:  python -m pytest tests/ -q      (from the repo root, with openai + pytest installed)
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
EVAL_DIR = REPO / "eval"
sys.path.insert(0, str(EVAL_DIR))

import providers  # noqa: E402


# ─── stub OpenAI-compatible server ────────────────────────────────────────────

class StubState:
    def __init__(self):
        self.requests: list[dict] = []
        self.mode = "infer"          # "infer" | "judge" | "reasoning"
        self.fail_remaining = 0
        self.judge_payload = {
            "strengths": ["matches the command output"],
            "weaknesses": ["misses stderr"],
            "scores": {"format": 5, "factuality": 4, "consistency": 4, "realism": 4, "quality": 4},
        }

    def reset(self):
        self.requests.clear()
        self.fail_remaining = 0


class Handler(BaseHTTPRequestHandler):
    state: StubState

    def log_message(self, *args):  # silence the test output
        return

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length) or b"{}")
        self.state.requests.append(body)
        if self.state.fail_remaining > 0:
            self.state.fail_remaining -= 1
            self._send(503, {"error": {"message": "stub overloaded", "type": "server_error"}})
            return

        if self.state.mode == "judge":
            content = (
                "<final_evaluation>\n```json\n"
                + json.dumps(self.state.judge_payload)
                + "\n```\n</final_evaluation>"
            )
        elif self.state.mode == "reasoning":
            content = None
        else:
            content = "<predicted_observation>\nsimulated observation\n</predicted_observation>"

        message = {"role": "assistant", "content": content}
        if self.state.mode == "reasoning":
            message["reasoning_content"] = "<predicted_observation>reasoned</predicted_observation>"
        self._send(200, {
            "id": "chatcmpl-stub", "object": "chat.completion", "created": 0, "model": "stub",
            "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        })

    def _send(self, code: int, payload: dict):
        data = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


@pytest.fixture()
def stub():
    state = StubState()
    handler = type("H", (Handler,), {"state": state})
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    state.base_url = f"http://127.0.0.1:{server.server_address[1]}/v1"
    yield state
    server.shutdown()
    server.server_close()


# ─── fixtures ─────────────────────────────────────────────────────────────────

def make_sample(task: str, idx: int) -> dict:
    return {
        "task": task,
        "id": 900000 + idx,
        "prompt": [f"### Turn 1\n**Action:**\n```json\n{{\"n\": {idx}}}\n```"],
        "response": ["**Environment Observation:**\nok"],
        "current_prompt": "### Turn 1\n**Action:** run",
        "system_str": "You are a world model.",
        "turn_idx": 1,
        "total_turns": 1,
    }


@pytest.fixture()
def data_dir(tmp_path: Path) -> Path:
    d = tmp_path / "AgentWorldBench"
    d.mkdir()
    for task, n in (("terminal", 3), ("mcp", 2)):
        with open(d / f"{task}_test.jsonl", "w") as f:
            for i in range(n):
                f.write(json.dumps(make_sample(task, i if task == "terminal" else 100 + i)) + "\n")
    return d


def run_eval(*args: str, cwd: Path | None = None, env_extra: dict | None = None) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env.update(env_extra or {})
    return subprocess.run(
        [sys.executable, str(EVAL_DIR / "eval.py"), *args],
        cwd=str(cwd or EVAL_DIR), env=env, capture_output=True, text=True, timeout=120,
    )


def read_jsonl(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


# ─── provider resolution + request shaping (unit) ─────────────────────────────

def test_provider_presets_resolve_endpoint_and_key(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test-deepseek")
    base_url, api_key, model, prof = providers.resolve_endpoint("deepseek", None, None, None)
    assert base_url == "https://api.deepseek.com/v1"
    assert api_key == "sk-test-deepseek"
    assert model == "deepseek-chat"          # provider default model
    assert prof.name == "deepseek"


def test_unknown_provider_and_missing_endpoint_raise():
    with pytest.raises(providers.ProviderError):
        providers.resolve_endpoint("no-such-provider")
    with pytest.raises(providers.ProviderError):
        providers.resolve_endpoint(None, base_url=None, api_key=None, model="m")


def test_explicit_flags_beat_provider_defaults():
    base_url, api_key, model, _ = providers.resolve_endpoint(
        "ollama", "http://127.0.0.1:9/v1", "my-key", "glm4:9b")
    assert (base_url, api_key, model) == ("http://127.0.0.1:9/v1", "my-key", "glm4:9b")


def test_request_params_per_provider_and_model():
    deepseek = providers.PROVIDERS["deepseek"]
    assert providers.request_params(deepseek, "deepseek-chat", 4096, 0.6) == {
        "max_tokens": 4096, "temperature": 0.6}
    openai_prof = providers.PROVIDERS["openai"]
    assert providers.request_params(openai_prof, "gpt-5.2", 4096, 0.6) == {
        "max_completion_tokens": 4096}      # reasoning models: no temperature, alt token param
    assert providers.request_params(openai_prof, "gpt-4.1", 4096, 0.6) == {
        "max_tokens": 4096, "temperature": 0.6}


def test_extract_text_falls_back_to_reasoning_content():
    import eval as eval_mod  # noqa: E402  (eval/eval.py on sys.path)
    msg = type("M", (), {"content": None, "reasoning_content": "reasoned answer"})()
    resp = type("R", (), {"choices": [type("C", (), {"message": msg})()]})()
    assert eval_mod.extract_text(resp) == "reasoned answer"


def test_extract_text_ollama_reasoning_and_content_parts():
    import eval as eval_mod  # noqa: E402
    msg = type("M", (), {"content": "", "reasoning": "ollama reasoning", "model_extra": {}})()
    resp = type("R", (), {"choices": [type("C", (), {"message": msg})()]})()
    assert eval_mod.extract_text(resp) == "ollama reasoning"
    parts = type("M2", (), {"content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]})()
    resp2 = type("R2", (), {"choices": [type("C2", (), {"message": parts})()]})()
    assert eval_mod.extract_text(resp2) == "ab"


# ─── end-to-end: infer → judge → score through the stub server ────────────────

def test_infer_judge_score_end_to_end(stub, data_dir, tmp_path):
    out = tmp_path / "results"
    r = run_eval("infer", "--data-dir", str(data_dir), "--provider", "custom",
                 "--base-url", stub.base_url, "--model", "stub-model",
                 "--output-dir", str(out), "--max-tokens", "128", "--temperature", "0.3",
                 "--retry-backoff", "0", cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    preds = read_jsonl(out / "predictions.jsonl")
    assert len(preds) == 5                                   # 3 terminal + 2 mcp samples
    assert all("simulated observation" in p["gen"] for p in preds)
    req = stub.requests[0]
    assert req["model"] == "stub-model"
    assert req["max_tokens"] == 128 and req["temperature"] == pytest.approx(0.3)
    assert req["messages"][0] == {"role": "system", "content": "You are a world model."}

    stub.mode = "judge"
    r = run_eval("judge", "--predictions", str(out / "predictions.jsonl"),
                 "--judge-provider", "custom", "--judge-base-url", stub.base_url,
                 "--judge-model", "stub-judge", "--output-dir", str(out),
                 "--retry-backoff", "0", cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    judged = read_jsonl(out / "judged.jsonl")
    assert len(judged) == 5
    assert all(j["failed"] == 0.0 and j["total_score"] == pytest.approx(4.2) for j in judged)
    assert "Overall: 80.00" in r.stdout and "AgentWorldBench Evaluation Results" in r.stdout


def test_infer_retries_transient_failures(stub, data_dir, tmp_path):
    stub.fail_remaining = 2
    out = tmp_path / "results"
    r = run_eval("infer", "--data-dir", str(data_dir), "--model-base-url", stub.base_url,
                 "--model-name", "stub-model", "--limit", "1", "--output-dir", str(out),
                 "--max-retries", "3", "--retry-backoff", "0", cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    preds = read_jsonl(out / "predictions.jsonl")
    assert len(preds) == 1 and "infer_error" not in preds[0]
    assert len(stub.requests) == 3                          # 2 failures + 1 success


def test_infer_resume_skips_completed_and_workers_work(stub, data_dir, tmp_path):
    out = tmp_path / "results"
    common = ("infer", "--data-dir", str(data_dir), "--model-base-url", stub.base_url,
              "--model-name", "stub-model", "--output-dir", str(out),
              "--retry-backoff", "0")
    r = run_eval(*common, "--limit", "2", cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    assert len(read_jsonl(out / "predictions.jsonl")) == 2
    stub.reset()

    r = run_eval(*common, "--resume", "--workers", "3", cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    preds = read_jsonl(out / "predictions.jsonl")
    assert len(preds) == 5                                  # 2 kept + 3 new
    assert len(stub.requests) == 3 and len({json.dumps(q["messages"], sort_keys=True) for q in stub.requests}) == 3
    assert len({p["id"] for p in preds}) == 5               # no duplicate samples


def test_domain_and_limit_filters_and_legacy_flags(stub, data_dir, tmp_path):
    out = tmp_path / "results"
    r = run_eval("infer", "--data-dir", str(data_dir), "--provider", "custom",
                 "--base-url", stub.base_url, "--model", "m", "--domain", "mcp",
                 "--output-dir", str(out), "--retry-backoff", "0", cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    preds = read_jsonl(out / "predictions.jsonl")
    assert len(preds) == 2 and all(p["task"] == "mcp" for p in preds)


def test_reasoning_content_only_response_is_captured(stub, data_dir, tmp_path):
    stub.mode = "reasoning"
    out = tmp_path / "results"
    r = run_eval("infer", "--data-dir", str(data_dir), "--provider", "custom",
                 "--base-url", stub.base_url, "--model", "reasoner", "--limit", "1",
                 "--output-dir", str(out), "--retry-backoff", "0", cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    gen = read_jsonl(out / "predictions.jsonl")[0]["gen"]
    assert "reasoned" in gen


def test_resume_repairs_torn_last_line(stub, data_dir, tmp_path):
    """A crashed run leaves a half-written JSON line; --resume must drop it, not append after it."""
    out = tmp_path / "results"
    out.mkdir()
    (out / "predictions.jsonl").write_text(
        json.dumps(make_sample("terminal", 0) | {"gen": "kept"}) + "\n" + '{"task":"terminal","id":900'
    )
    r = run_eval("infer", "--data-dir", str(data_dir), "--provider", "custom",
                 "--base-url", stub.base_url, "--model", "m", "--domain", "terminal", "--limit", "2",
                 "--resume", "--output-dir", str(out), "--retry-backoff", "0", cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    preds = read_jsonl(out / "predictions.jsonl")          # would raise if the torn line survived
    assert len(preds) == 2 and {p["id"] for p in preds} == {900000, 900001}
    assert len(stub.requests) == 1                          # only the missing sample was requested


def test_judge_resume_skips_scored_samples(stub, data_dir, tmp_path):
    """--resume must not re-score samples that already have a successful judge record."""
    out = tmp_path / "results"
    r = run_eval("infer", "--data-dir", str(data_dir), "--provider", "custom",
                 "--base-url", stub.base_url, "--model", "m", "--limit", "1",
                 "--output-dir", str(out), "--retry-backoff", "0", cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    stub.mode = "judge"
    stub.reset()
    judge_args = ("judge", "--predictions", str(out / "predictions.jsonl"),
                  "--judge-provider", "custom", "--judge-base-url", stub.base_url,
                  "--judge-model", "j", "--output-dir", str(out), "--retry-backoff", "0")
    r = run_eval(*judge_args, cwd=tmp_path)
    assert r.returncode == 0, r.stderr and len(stub.requests) == 1
    stub.reset()
    r = run_eval(*judge_args, "--resume", cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    assert len(stub.requests) == 0                           # nothing re-scored
    assert len(read_jsonl(out / "judged.jsonl")) == 1


def test_infer_resume_redoes_failed_generation_without_duplicating(stub, data_dir, tmp_path):
    """A run where generation failed (empty gen) is retried on --resume; its failed row is replaced."""
    stub.fail_remaining = 5
    out = tmp_path / "results"
    common = ("infer", "--data-dir", str(data_dir), "--provider", "custom",
              "--base-url", stub.base_url, "--model", "m", "--limit", "1",
              "--output-dir", str(out), "--max-retries", "1", "--retry-backoff", "0")
    r = run_eval(*common, cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    first = read_jsonl(out / "predictions.jsonl")
    assert len(first) == 1 and first[0]["gen"] == "" and first[0].get("infer_error")

    stub.reset()
    r = run_eval(*common, "--resume", cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    preds = read_jsonl(out / "predictions.jsonl")
    assert len(preds) == 1 and preds[0]["gen"] and "infer_error" not in preds[0]


def test_unknown_provider_is_a_clean_cli_error(data_dir, tmp_path):
    r = run_eval("infer", "--data-dir", str(data_dir), "--provider", "nope",
                 "--model", "m", cwd=tmp_path)
    assert r.returncode == 2
    assert "unknown provider" in r.stderr


# ─── ollama-cloud (GLM 5.3) + subscription CLI providers ──────────────────────

def test_ollama_cloud_provider_defaults_to_glm53(monkeypatch):
    monkeypatch.setenv("OLLAMA_API_KEY", "ollama-test-key")
    base_url, api_key, model, prof = providers.resolve_endpoint("ollama-cloud")
    assert base_url == "https://ollama.com/v1"
    assert api_key == "ollama-test-key"
    assert model == "glm-5.3"
    assert prof.kind == "http"
    assert providers.request_params(prof, model, 500, 0.6) == {"max_tokens": 500, "temperature": 0.6}


def test_claude_provider_resolves_token_and_kind(monkeypatch):
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "sk-ant-oat-test")
    base_url, api_key, model, prof = providers.resolve_endpoint("claude")
    assert prof.kind == "claude-cli"
    assert api_key == "sk-ant-oat-test"
    assert model == "claude-sonnet-4-6"
    assert providers.request_params(prof, model, 500, 0.6) == {}


def test_claude_provider_without_token_raises_with_hint(monkeypatch, tmp_path):
    monkeypatch.delenv("CLAUDE_CODE_OAUTH_TOKEN", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(providers, "_HERMES_ENV", tmp_path / "missing.env")
    monkeypatch.setattr(providers, "_DSH_CREDENTIALS", tmp_path / "missing.yaml")
    with pytest.raises(providers.ProviderError, match="CLAUDE_CODE_OAUTH_TOKEN"):
        providers.resolve_endpoint("claude")


def test_codex_provider_kind_and_model():
    _, _, model, prof = providers.resolve_endpoint("codex")
    assert prof.kind == "codex-cli" and model == "gpt-6-sol"
    assert providers.request_params(prof, model, 500, 0.6) == {}


def test_key_lookup_prefers_env_then_dotenv_then_dsh(monkeypatch, tmp_path):
    monkeypatch.delenv("CLAUDE_CODE_OAUTH_TOKEN", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    dotenv = tmp_path / ".env"
    dotenv.write_text('export DEMO_API_KEY="from-dotenv"\nOTHER=x\n')
    dsh = tmp_path / "cred.yaml"
    dsh.write_text("version: 1\nrefs:\n  DEMO_API_KEY: from-dsh\n  CLAUDE_CODE_OAUTH_TOKEN: from-dsh-ref\nrecords:\n  x:\n    y: z\n")
    monkeypatch.setattr(providers, "_HERMES_ENV", dotenv)
    monkeypatch.setattr(providers, "_DSH_CREDENTIALS", dsh)
    monkeypatch.setenv("DEMO_API_KEY", "from-env")
    assert providers.lookup_key("DEMO_API_KEY", "ANTHROPIC_API_KEY") == "from-env"
    monkeypatch.delenv("DEMO_API_KEY")
    assert providers.lookup_key("DEMO_API_KEY") == "from-dotenv"
    monkeypatch.setattr(providers, "_HERMES_ENV", tmp_path / "none.env")
    assert providers.lookup_key("DEMO_API_KEY") == "from-dsh"
    assert providers.lookup_key("CLAUDE_CODE_OAUTH_TOKEN", "ANTHROPIC_API_KEY") == "from-dsh-ref"


def _fake_binary(bindir: Path, name: str, body: str) -> None:
    p = bindir / name
    p.write_text("#!/bin/sh\n" + body)
    p.chmod(0o755)


def test_claude_cli_provider_end_to_end(data_dir, tmp_path):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    record = tmp_path / "claude_call"
    _fake_binary(bindir, "claude", f'''
printf '%s\\n' "$*" > "{record}.args"
cat > "{record}.stdin"
printf '%s\\n' '<predicted_observation>claude cli observation</predicted_observation>'
''')
    out = tmp_path / "results"
    env = {"PATH": f"{bindir}:{os.environ['PATH']}", "CLAUDE_CODE_OAUTH_TOKEN": "sk-ant-oat-test"}
    r = run_eval("infer", "--data-dir", str(data_dir), "--provider", "claude", "--limit", "1",
                 "--output-dir", str(out), "--retry-backoff", "0", cwd=tmp_path, env_extra=env)
    assert r.returncode == 0, r.stderr
    preds = read_jsonl(out / "predictions.jsonl")
    assert "claude cli observation" in preds[0]["gen"]
    args = (tmp_path / "claude_call.args").read_text()
    assert "--model claude-sonnet-4-6" in args
    assert "--system-prompt You are a world model." in args
    stdin = (tmp_path / "claude_call.stdin").read_text()
    assert "User: ### Turn 1" in stdin
    assert "You are a world model." not in stdin          # system goes via --system-prompt only


def test_codex_cli_provider_end_to_end(data_dir, tmp_path):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    record = tmp_path / "codex_call"
    _fake_binary(bindir, "codex", f'''
out=""; prev=""
for a in "$@"; do if [ "$prev" = "-o" ]; then out="$a"; fi; prev="$a"; done
printf '%s\\n' "$*" > "{record}.args"
cat > "{record}.stdin"
printf '%s' '<predicted_observation>codex cli observation</predicted_observation>' > "$out"
''')
    out = tmp_path / "results"
    env = {"PATH": f"{bindir}:{os.environ['PATH']}"}
    r = run_eval("infer", "--data-dir", str(data_dir), "--provider", "codex", "--limit", "1",
                 "--output-dir", str(out), "--retry-backoff", "0", cwd=tmp_path, env_extra=env)
    assert r.returncode == 0, r.stderr
    preds = read_jsonl(out / "predictions.jsonl")
    assert "codex cli observation" in preds[0]["gen"]
    args = (tmp_path / "codex_call.args").read_text()
    assert args.startswith("exec -m gpt-6-sol")
    assert "--skip-git-repo-check" in args and "--ephemeral" in args and args.rstrip().endswith("-")
    stdin = (tmp_path / "codex_call.stdin").read_text()
    assert "You are a world model." in stdin and "User: ### Turn 1" in stdin


def test_cli_provider_failure_is_retried_then_reported(data_dir, tmp_path):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    counter = tmp_path / "attempts"
    _fake_binary(bindir, "claude", f'''
echo x >> "{counter}"
echo "boom from claude" >&2
exit 3
''')
    out = tmp_path / "results"
    env = {"PATH": f"{bindir}:{os.environ['PATH']}", "CLAUDE_CODE_OAUTH_TOKEN": "sk-ant-oat-test"}
    r = run_eval("infer", "--data-dir", str(data_dir), "--provider", "claude", "--limit", "1",
                 "--output-dir", str(out), "--max-retries", "2", "--retry-backoff", "0",
                 cwd=tmp_path, env_extra=env)
    assert r.returncode == 0, r.stderr
    pred = read_jsonl(out / "predictions.jsonl")[0]
    assert pred["gen"] == "" and "claude CLI exit 3" in pred["infer_error"]
    assert counter.read_text().count("x") == 2              # retried once


def test_claude_cli_judge_flow(data_dir, tmp_path):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    _fake_binary(bindir, "claude", '''
printf '%s\\n' '<final_evaluation>{"strengths": ["s"], "weaknesses": ["w"], "scores": {"format": 4, "factuality": 4, "consistency": 4, "realism": 4, "quality": 4}}</final_evaluation>'
''')
    out = tmp_path / "results"
    out.mkdir()
    with open(out / "predictions.jsonl", "w") as f:
        f.write(json.dumps(make_sample("terminal", 0) | {"gen": "<predicted_observation>sim</predicted_observation>"}) + "\n")
    env = {"PATH": f"{bindir}:{os.environ['PATH']}", "CLAUDE_CODE_OAUTH_TOKEN": "sk-ant-oat-test"}
    r = run_eval("judge", "--predictions", str(out / "predictions.jsonl"), "--judge-provider", "claude",
                 "--output-dir", str(out), "--retry-backoff", "0", cwd=tmp_path, env_extra=env)
    assert r.returncode == 0, r.stderr
    judged = read_jsonl(out / "judged.jsonl")
    assert judged[0]["failed"] == 0.0 and judged[0]["total_score"] == pytest.approx(4.0)
