"""
AgentWorldBench Evaluation Script

Standalone evaluation script for AgentWorldBench using the OpenAI-compatible API.
Works with any OpenAI-compatible endpoint (vLLM, SGLang, Ollama, Ollama Cloud/GLM 5.3,
DeepSeek, OpenRouter, OpenAI, Kimi, MiniMax, ...) and with paid Claude / ChatGPT
subscriptions through the `claude` and `codex` CLIs, for both world model inference and
LLM judge scoring.

Usage:
    # Step 1: Run world model inference (a provider preset, or any OpenAI-compatible URL)
    python eval.py infer \
        --data-dir ./AgentWorldBench \
        --provider vllm --model Qwen/Qwen-AgentWorld-35B-A3B \
        --output-dir ./results
    python eval.py infer \
        --data-dir ./AgentWorldBench \
        --provider deepseek --model deepseek-chat --output-dir ./results
    python eval.py infer \
        --data-dir ./AgentWorldBench \
        --model-base-url http://localhost:8000/v1 --model-name my-model

    # Step 2: Run judge scoring
    python eval.py judge \
        --predictions ./results/predictions.jsonl \
        --judge-provider deepseek --judge-model deepseek-chat \
        --output-dir ./results

    # Step 3: Aggregate scores
    python eval.py score --predictions ./results/judged.jsonl
"""

import argparse
import json
import logging
import os
import shutil
import subprocess
import tempfile
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from statistics import mean
from typing import Dict, List, Any, Optional, Tuple

from openai import OpenAI

from lwm_eval_utils import (
    TASK_CONFIGS,
    SCORE_DIMENSIONS,
    JUDGE_USER_PROMPT,
    parse_judge_output,
    parse_model_output,
    clean_response_marker,
    load_judge_system_prompts,
)
from providers import PROVIDERS, ProviderError, request_params, resolve_endpoint

INVALID_VALUE = 0

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def load_data(data_dir: str, domains: Optional[List[str]] = None, limit: int = 0) -> List[Dict[str, Any]]:
    """Load all JSONL files from the data directory, optionally filtered by domain."""
    data_dir = Path(data_dir)
    jobs = []
    for jsonl_file in sorted(data_dir.glob("*_test.jsonl")):
        with open(jsonl_file, "r") as f:
            for line in f:
                line = line.strip()
                if line:
                    jobs.append(json.loads(line))
    if domains:
        wanted = {d.strip().lower() for d in domains if d.strip()}
        jobs = [j for j in jobs if get_subtask(j).lower() in wanted]
    if limit and limit > 0:
        jobs = jobs[:limit]
    logger.info(f"Loaded {len(jobs)} evaluation samples from {data_dir}")
    return jobs


def get_subtask(job: Dict[str, Any]) -> str:
    """Extract subtask name from job's task field."""
    task = job.get("task", "mcp")
    return task.split("/")[-1] if "/" in task else task


def job_key(job: Dict[str, Any]) -> str:
    """Stable identity of one evaluation sample (used for --resume)."""
    return f"{job.get('task')}|{job.get('id')}|{job.get('turn_idx')}"


def _gen_complete(rec: Dict[str, Any]) -> bool:
    return bool(rec.get("gen"))


def _judge_complete(rec: Dict[str, Any]) -> bool:
    return rec.get("failed") == 0.0


def prepare_output(out_path: Path, resume: bool, is_complete) -> set:
    """Get the output JSONL ready for this run and return the keys already complete in it.

    A fresh run empties the file. `--resume` keeps only complete records: an incomplete row
    (a failed generation/judge) and a torn final line from a crashed run are dropped so they
    are redone and never leave the file invalid JSONL or double-counted.
    """
    if not resume or not out_path.is_file():
        out_path.write_text("", encoding="utf-8")
        return set()
    raw = out_path.read_text(encoding="utf-8")
    lines = raw.splitlines()
    kept: List[str] = []
    done: set = set()
    truncated = False
    for line in lines:
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            truncated = True  # torn tail: everything after it is lost anyway
            break
        if is_complete(rec):
            kept.append(line)
            done.add(job_key(rec))
    if truncated or len(kept) != sum(1 for line in lines if line.strip()) or not raw.endswith("\n"):
        out_path.write_text("".join(line + "\n" for line in kept), encoding="utf-8")
    return done


# ─── Chat call (with retries + response-text extraction) ──────────────────────

def extract_text(response: Any) -> str:
    """Text of the assistant message. Handles reasoning models that leave `content` empty
    (the answer is in `reasoning_content`) and list-shaped content parts."""
    try:
        message = response.choices[0].message
    except (AttributeError, IndexError, TypeError):
        return ""
    content = getattr(message, "content", None) or ""
    if not content:
        # reasoning models leave `content` empty: DeepSeek/OpenRouter use `reasoning_content`,
        # Ollama's OpenAI-compatible endpoint uses `reasoning` (both may arrive via model_extra)
        extra = getattr(message, "model_extra", None) or {}
        for key in ("reasoning_content", "reasoning"):
            content = getattr(message, key, None) or extra.get(key) or ""
            if content:
                break
    if isinstance(content, list):
        content = "".join(
            part.get("text", "") if isinstance(part, dict) else str(part) for part in content
        )
    return content or ""


def _flatten_messages(messages: List[Dict[str, str]]) -> Tuple[str, str]:
    """(system, prompt) for the CLI backends, which take one prompt string, not a message list."""
    system = "\n\n".join(m["content"] for m in messages if m.get("role") == "system")
    turns = []
    for m in messages:
        role = m.get("role")
        if role == "system":
            continue
        who = "User" if role == "user" else "Assistant"
        turns.append(f"{who}: {m.get('content', '')}")
    return system, "\n\n".join(turns)


class ClaudeCliClient:
    """Paid Claude subscription via the Claude Code CLI (`claude -p`), no API credits needed.

    Implements the same `.complete(model, messages, params)` the HTTP path exposes, so the
    retry loop and both eval commands stay provider-agnostic.
    """

    def __init__(self, oauth_token: str, timeout: int = 900):
        self.oauth_token = oauth_token
        self.timeout = timeout

    def complete(self, model: str, messages: List[Dict[str, str]], params: Dict[str, Any]) -> str:
        binary = shutil.which("claude")
        if not binary:
            raise RuntimeError("claude CLI not found on PATH")
        system, prompt = _flatten_messages(messages)
        cmd = [binary, "-p", "--model", model, "--output-format", "text",
               "--strict-mcp-config", "--no-session-persistence"]
        if system:
            cmd += ["--system-prompt", system]
        env = os.environ.copy()
        env["CLAUDE_CODE_OAUTH_TOKEN"] = self.oauth_token
        proc = subprocess.run(cmd, input=prompt, capture_output=True, text=True, env=env,
                              timeout=self.timeout, cwd=tempfile.gettempdir())
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout).strip()[-400:]
            raise RuntimeError(f"claude CLI exit {proc.returncode}: {detail}")
        return (proc.stdout or "").strip()


class CodexCliClient:
    """Paid ChatGPT (Codex) subscription via the Codex CLI (`codex exec`).

    Auth comes from the CLI's own login (~/.codex/auth.json); the final answer is read from
    the file `-o` writes, because codex's stdout carries the agent trace and hooks.
    """

    def __init__(self, timeout: int = 900):
        self.timeout = timeout

    def complete(self, model: str, messages: List[Dict[str, str]], params: Dict[str, Any]) -> str:
        binary = shutil.which("codex")
        if not binary:
            raise RuntimeError("codex CLI not found on PATH")
        system, prompt = _flatten_messages(messages)
        if system:
            prompt = f"{system}\n\n{prompt}"
        out_path = tempfile.mktemp(suffix=".codex.txt")
        cmd = [binary, "exec", "-m", model, "--skip-git-repo-check", "-s", "read-only",
               "--ephemeral", "-o", out_path, "-"]
        try:
            proc = subprocess.run(cmd, input=prompt, capture_output=True, text=True,
                                  timeout=self.timeout, cwd=tempfile.gettempdir())
            if proc.returncode != 0:
                detail = (proc.stderr or proc.stdout).strip()[-400:]
                raise RuntimeError(f"codex CLI exit {proc.returncode}: {detail}")
            try:
                return Path(out_path).read_text(encoding="utf-8").strip()
            except OSError:
                return (proc.stdout or "").strip()
        finally:
            if os.path.exists(out_path):
                os.unlink(out_path)


def build_client(prof, base_url: str, api_key: str):
    """An HTTP OpenAI client, or a CLI-backed client for the subscription providers."""
    if prof.kind == "claude-cli":
        return ClaudeCliClient(api_key)
    if prof.kind == "codex-cli":
        return CodexCliClient()
    return OpenAI(base_url=base_url, api_key=api_key, max_retries=0)


def chat_completion(
    client: Any,
    model: str,
    messages: List[Dict[str, str]],
    params: Dict[str, Any],
    max_retries: int = 3,
    backoff: float = 2.0,
) -> Tuple[str, Optional[str]]:
    """One chat completion with retries. Returns (text, error-or-None)."""
    last_error: Optional[Exception] = None
    for attempt in range(max(1, max_retries)):
        try:
            if hasattr(client, "complete"):          # CLI-backed subscription provider
                return client.complete(model, messages, params), None
            response = client.chat.completions.create(model=model, messages=messages, **params)
            return extract_text(response), None
        except Exception as e:  # network, rate limit, provider 4xx/5xx, CLI error
            last_error = e
            if attempt + 1 < max_retries:
                delay = backoff * (2 ** attempt)
                if delay > 0:
                    time.sleep(delay)
    return "", f"{type(last_error).__name__}: {last_error}"


# ─── Inference ────────────────────────────────────────────────────────────────

def build_infer_messages(job: Dict[str, Any]) -> List[Dict[str, str]]:
    system_prompt = job.get("system_str", "")
    prompts = job.get("prompt", [])
    responses = job.get("response", [])
    turn_idx = job["turn_idx"] - 1

    messages: List[Dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    for prompt, response in zip(prompts[:turn_idx], responses[:turn_idx]):
        messages.extend([
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": response},
        ])
    messages.append({"role": "user", "content": prompts[turn_idx]})
    return messages


def run_inference(
    jobs: List[Dict[str, Any]],
    client: OpenAI,
    model_name: str,
    params: Dict[str, Any],
    out_path: Path,
    done_keys: Optional[set] = None,
    workers: int = 1,
    max_retries: int = 3,
    backoff: float = 2.0,
) -> List[Dict[str, Any]]:
    """Run world model inference over jobs, appending each finished record to out_path."""
    done_keys = done_keys or set()
    pending = [j for j in jobs if job_key(j) not in done_keys]
    total = len(pending)
    if not total:
        logger.info("Inference: nothing to do (all samples already present)")
        return []

    write_lock = threading.Lock()
    counter = {"n": 0}

    def one(job: Dict[str, Any]) -> Dict[str, Any]:
        gen, err = chat_completion(client, model_name, build_infer_messages(job), params,
                                   max_retries=max_retries, backoff=backoff)
        job["gen"] = gen
        if err:
            job["infer_error"] = err
            logger.warning(f"Inference failed for {job.get('id')}: {err}")
        with write_lock:
            counter["n"] += 1
            n = counter["n"]
            with open(out_path, "a") as f:
                f.write(json.dumps(job, ensure_ascii=False) + "\n")
                f.flush()
            if n % 10 == 0 or n == total:
                logger.info(f"[{n}/{total}] Inference progress")
        return job

    results: List[Dict[str, Any]] = []
    if workers <= 1:
        for job in pending:
            results.append(one(job))
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for fut in as_completed([pool.submit(one, job) for job in pending]):
                results.append(fut.result())
    return results


# ─── Judge ────────────────────────────────────────────────────────────────────

def build_judge_messages(
    job: Dict[str, Any],
    model_output: str,
    judge_system_prompts: Dict[str, str],
) -> List[Dict[str, str]]:
    """Build LLM Judge evaluation messages."""
    subtask = get_subtask(job)
    prompts = job.get("prompt", [])
    responses = job.get("response", [])
    if isinstance(prompts, str):
        prompts = [prompts]
    if isinstance(responses, str):
        responses = [responses]

    turn_idx = max(job.get("turn_idx", 1) - 1, 0)

    context = ""
    for i in range(turn_idx):
        if i < len(prompts) and i < len(responses):
            context += prompts[i] + "\n" + responses[i] + "\n\n"
    if context:
        context = f"# Context (Historical Interactions):\n\n{context}"

    current_prompt = job.get("current_prompt", "")
    if not current_prompt and turn_idx < len(prompts):
        current_prompt = prompts[turn_idx]

    ground_truth_raw = responses[turn_idx] if turn_idx < len(responses) else ""

    model_output_clean = clean_response_marker(model_output, subtask)
    ground_truth_clean = clean_response_marker(ground_truth_raw, subtask)

    user_prompt = JUDGE_USER_PROMPT.format(
        context=context,
        world_model_input=f"# Current Turn:\n\n{current_prompt}",
        predicted_observation=f"**World Model Output (Simulated):**\n```\n{model_output_clean}\n```",
        ground_truth=f"**Ground Truth (Real Output):**\n```\n{ground_truth_clean}\n```",
    ).strip()

    return [
        {"role": "system", "content": judge_system_prompts.get(subtask, "")},
        {"role": "user", "content": user_prompt},
    ]


def judge_one(
    job: Dict[str, Any],
    client: OpenAI,
    judge_model: str,
    params: Dict[str, Any],
    judge_system_prompts: Dict[str, str],
    max_retries: int = 3,
    backoff: float = 2.0,
) -> Dict[str, Any]:
    gen = job.get("gen", "")
    if not gen:
        job["failed"] = 1.0
        job["error_message"] = "No model generation"
        return job

    subtask = get_subtask(job)
    config = TASK_CONFIGS.get(subtask, TASK_CONFIGS["mcp"])
    response_tag = config.get("response_tag", "predicted_observation")
    judge_response_tag = config.get("judge_response_tag", "final_evaluation")

    model_output = parse_model_output(gen, response_tag)
    judge_messages = build_judge_messages(job, model_output, judge_system_prompts)

    parsed = None
    for attempt in range(max_retries):
        raw_output, err = chat_completion(client, judge_model, judge_messages, params,
                                          max_retries=1, backoff=backoff)
        if err:
            logger.warning(f"Judge call failed (attempt {attempt+1}) for {job.get('id')}: {err}")
            if attempt + 1 < max_retries and backoff > 0:
                time.sleep(backoff * (2 ** attempt))
            continue

        parsed = parse_judge_output(raw_output, response_tag=judge_response_tag)
        if parsed["success"]:
            break
        logger.warning(f"Judge parse failed (attempt {attempt+1}) for {job.get('id')}")

    if parsed and parsed["success"]:
        scores = parsed.get("scores", {})
        job.update({
            "total_score": parsed.get("total_score", 0.0),
            "format": scores.get("format", 0),
            "factuality": scores.get("factuality", 0),
            "consistency": scores.get("consistency", 0),
            "realism": scores.get("realism", 0),
            "quality": scores.get("quality", 0),
            "failed": 0.0,
            "strengths": parsed.get("strengths", []),
            "weaknesses": parsed.get("weaknesses", []),
            "extracted_output": model_output,
            "judge_raw_output": parsed.get("judge_raw_output", ""),
        })
    else:
        job.update({
            "total_score": INVALID_VALUE,
            "failed": 1.0,
            "error_message": "Judge scoring failed",
            "extracted_output": model_output,
        })
    return job


def run_judge(
    jobs: List[Dict[str, Any]],
    client: OpenAI,
    judge_model: str,
    params: Dict[str, Any],
    out_path: Path,
    done_keys: Optional[set] = None,
    workers: int = 1,
    max_retries: int = 3,
    backoff: float = 2.0,
) -> List[Dict[str, Any]]:
    """Run LLM Judge scoring on all jobs, appending each finished record to out_path."""
    done_keys = done_keys or set()
    pending = [j for j in jobs if job_key(j) not in done_keys]
    total = len(pending)
    if not total:
        logger.info("Judge: nothing to do (all samples already scored)")
        return []

    judge_system_prompts = load_judge_system_prompts()
    write_lock = threading.Lock()
    counter = {"n": 0}

    def one(job: Dict[str, Any]) -> Dict[str, Any]:
        judged = judge_one(job, client, judge_model, params, judge_system_prompts,
                           max_retries=max_retries, backoff=backoff)
        with write_lock:
            counter["n"] += 1
            n = counter["n"]
            with open(out_path, "a") as f:
                f.write(json.dumps(judged, ensure_ascii=False) + "\n")
                f.flush()
            if n % 10 == 0 or n == total:
                logger.info(f"[{n}/{total}] Judge progress")
        return judged

    results: List[Dict[str, Any]] = []
    if workers <= 1:
        for job in pending:
            results.append(one(job))
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for fut in as_completed([pool.submit(one, job) for job in pending]):
                results.append(fut.result())
    return results


# ─── Score Aggregation ────────────────────────────────────────────────────────

def aggregate_scores(jobs: List[Dict[str, Any]]) -> None:
    """Aggregate and print scores grouped by subtask.

    Judge scores are on a 1-5 scale per dimension. We normalize to 0-100
    for reporting: normalized = (raw - 1) / 4 * 100.
    """
    subtask_jobs: Dict[str, List] = defaultdict(list)
    for job in jobs:
        subtask = get_subtask(job)
        subtask_jobs[subtask].append(job)

    domain_display = {
        "mcp": "MCP", "search": "Search", "terminal": "Terminal",
        "swe": "SWE", "android": "Android", "web": "Web", "os": "OS",
    }

    def normalize(raw: float) -> float:
        return (raw - 1) / 4 * 100

    print("\n" + "=" * 70)
    print("AgentWorldBench Evaluation Results")
    print("=" * 70)

    all_totals = []

    for subtask in sorted(subtask_jobs.keys()):
        sj = subtask_jobs[subtask]
        valid = [j for j in sj if j.get("failed", 1.0) == 0.0]
        failed = len(sj) - len(valid)

        display_name = domain_display.get(subtask, subtask.capitalize())
        print(f"\n--- {display_name} ({len(valid)}/{len(sj)} valid, {failed} failed) ---")

        if not valid:
            print("  No valid results.")
            continue

        for dim in SCORE_DIMENSIONS + ["total_score"]:
            values = [j.get(dim, 0) for j in valid if j.get(dim, INVALID_VALUE) != INVALID_VALUE]
            avg = mean(values) if values else 0.0
            score = normalize(avg)
            if dim == "total_score":
                all_totals.extend(values)
            print(f"  {dim:>15s}: {score:.2f}")

    if all_totals:
        overall = normalize(mean(all_totals))
        print(f"\n{'=' * 70}")
        print(f"Overall: {overall:.2f}")
        print(f"Total samples: {len(jobs)}, Valid: {len(all_totals)}, Failed: {len(jobs) - len(all_totals)}")
        print("=" * 70)


# ─── CLI ──────────────────────────────────────────────────────────────────────

def _add_model_args(p: argparse.ArgumentParser, prefix: str) -> None:
    """Provider / base-url / api-key / model flags. prefix '' = inference, 'judge-' = judge."""
    d = prefix.replace("-", "_")                      # argparse dest cannot carry '-'
    p.add_argument(f"--{prefix}provider", dest=f"{d}provider", default=None,
                   help="Provider preset: " + ", ".join(sorted(PROVIDERS)))
    p.add_argument(f"--{prefix}base-url", dest=f"{d}base_url", default=None,
                   help="OpenAI-compatible API base URL (overrides the provider default)")
    p.add_argument(f"--{prefix}model", dest=f"{d}model", default=None,
                   help="Model name / ID (default: the provider's default model)")


def _parse_domains(value: str) -> List[str]:
    return [d.strip() for d in (value or "").split(",") if d.strip()]


def main():
    parser = argparse.ArgumentParser(description="AgentWorldBench Evaluation")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # infer
    p_infer = subparsers.add_parser("infer", help="Run world model inference")
    p_infer.add_argument("--data-dir", required=True, help="Path to AgentWorldBench data")
    _add_model_args(p_infer, "")
    p_infer.add_argument("--model-name", dest="model", help=argparse.SUPPRESS)  # legacy alias
    p_infer.add_argument("--model-base-url", dest="base_url", help=argparse.SUPPRESS)
    p_infer.add_argument("--model-api-key", dest="api_key", default=None,
                         help="API key (default: the provider's env var)")
    p_infer.add_argument("--output-dir", default="./results", help="Output directory")
    p_infer.add_argument("--max-tokens", type=int, default=32768)
    p_infer.add_argument("--temperature", type=float, default=0.6)
    p_infer.add_argument("--workers", type=int, default=1, help="Concurrent requests")
    p_infer.add_argument("--limit", type=int, default=0, help="Only the first N samples")
    p_infer.add_argument("--domain", default="", help="Comma-separated domains (e.g. terminal,swe)")
    p_infer.add_argument("--resume", action="store_true", help="Skip samples already in the output")
    p_infer.add_argument("--max-retries", type=int, default=3)
    p_infer.add_argument("--retry-backoff", type=float, default=2.0)

    # judge
    p_judge = subparsers.add_parser("judge", help="Run LLM judge scoring")
    p_judge.add_argument("--predictions", required=True, help="Path to predictions JSONL")
    _add_model_args(p_judge, "judge-")
    p_judge.add_argument("--judge-api-key", default=None,
                         help="Judge API key (default: the provider's env var, or OPENAI_API_KEY)")
    p_judge.add_argument("--output-dir", default="./results")
    p_judge.add_argument("--max-tokens", type=int, default=32768)
    p_judge.add_argument("--temperature", type=float, default=0.6)
    p_judge.add_argument("--max-retries", type=int, default=3)
    p_judge.add_argument("--retry-backoff", type=float, default=2.0)
    p_judge.add_argument("--workers", type=int, default=1, help="Concurrent requests")
    p_judge.add_argument("--limit", type=int, default=0, help="Only the first N samples")
    p_judge.add_argument("--resume", action="store_true", help="Skip samples already judged")

    # score
    p_score = subparsers.add_parser("score", help="Aggregate scores from judged results")
    p_score.add_argument("--predictions", required=True, help="Path to judged JSONL")

    args = parser.parse_args()

    if args.command == "infer":
        try:
            base_url, api_key, model_name, prof = resolve_endpoint(
                args.provider, args.base_url, args.api_key, args.model)
        except ProviderError as e:
            parser.error(str(e))
        jobs = load_data(args.data_dir, _parse_domains(args.domain), args.limit)
        client = build_client(prof, base_url, api_key)
        params = request_params(prof, model_name, args.max_tokens, args.temperature)
        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "predictions.jsonl"
        done = prepare_output(out_path, args.resume, _gen_complete)
        run_inference(jobs, client, model_name, params, out_path, done_keys=done,
                      workers=args.workers, max_retries=args.max_retries, backoff=args.retry_backoff)
        logger.info(f"Predictions saved to {out_path}")

    elif args.command == "judge":
        try:
            base_url, api_key, judge_model, prof = resolve_endpoint(
                args.judge_provider, args.judge_base_url, args.judge_api_key, args.judge_model)
        except ProviderError as e:
            parser.error(str(e))
        with open(args.predictions, "r") as f:
            jobs = [json.loads(line) for line in f if line.strip()]
        if args.limit and args.limit > 0:
            jobs = jobs[:args.limit]
        client = build_client(prof, base_url, api_key)
        params = request_params(prof, judge_model, args.max_tokens, args.temperature)
        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "judged.jsonl"
        done = prepare_output(out_path, args.resume, _judge_complete)
        run_judge(jobs, client, judge_model, params, out_path, done_keys=done,
                  workers=args.workers, max_retries=args.max_retries, backoff=args.retry_backoff)
        logger.info(f"Judged results saved to {out_path}")
        with open(out_path, "r") as f:
            judged = [json.loads(line) for line in f if line.strip()]
        aggregate_scores(judged)

    elif args.command == "score":
        with open(args.predictions, "r") as f:
            jobs = [json.loads(line) for line in f if line.strip()]
        aggregate_scores(jobs)


if __name__ == "__main__":
    main()
