from __future__ import annotations

import json
import logging
import re
import subprocess
import time
import urllib.error
import urllib.request
from typing import Any

import psutil

logger = logging.getLogger(__name__)

__all__ = [
    "DESCRIPTIONS",
    "OLLAMA_HOST",
    "OLLAMA_PROCESS_NAMES",
    "api_generate",
    "build_generation_stats",
    "format_bytes",
    "is_safe_model_name",
    "ollama_api_available",
    "ollama_process_running",
    "parse_ollama_list",
    "parse_progress_percent",
    "run_command",
]

OLLAMA_HOST = "http://127.0.0.1:11434"

# Single list of Ollama processes, used by both STOP and SOS.
OLLAMA_PROCESS_NAMES = ("ollama.exe", "ollama app.exe", "llama-server.exe")

DESCRIPTIONS: dict[str, str] = {
    "qwen2.5-coder:0.5b": "An ultra-lightweight model for on-the-fly code completion",
    "qwen2.5-coder:1.5b": "A fast coding assistant for low-end PCs and laptops",
    "qwen2.5-coder:3b": "A balanced mini-model for code generation",
    "qwen2.5-coder:7b": "An excellent AI programmer, smart error correction",
    "qwen2.5-coder:14b": "A powerful model for complex architecture and refactoring",
    "qwen2.5:3b": "A fast, universal chatbot for general tasks",
    "qwen2.5:7b": "A popular base model, excellent in Russian",
    "qwen3.5:4b": "An updated, lightweight model, improved Logic",
    "qwen3:8b": "A mid-sized flagship general-purpose bot for text processing",
    "gemma2:2b": "A lightweight and fast chatbot from Google",
    "gemma2:9b-instruct-q4_K_M": "Advanced instruction following and deep analysis",
    "gemma4:12b": "Google's multimodal model: logic, code, vision",
    "dolphin-mistral:7b": "A versatile and creative chatbot",
    "wizard-vicuna-uncensored:13b": "A classic large model",
    "muse-glimmer:30b": "A heavy model for multi-step tasks",
    "SetneufPT/Qwopus3.5-9B-Coder_Q3_64k_8GB-GPU:latest": "A coding model with context 64K",
}


def format_bytes(value: Any) -> str:
    try:
        number = float(value)
    except Exception:
        return str(value)

    units = ["B", "KB", "MB", "GB", "TB"]

    for unit in units:
        if number < 1024:
            return f"{number:.1f} {unit}"
        number /= 1024

    return f"{number:.1f} PB"


def run_command(args: list[str], timeout: float | None = None) -> tuple[int, str, str]:
    try:
        result = subprocess.run(
            args,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        return (result.returncode, result.stdout.strip(), result.stderr.strip())
    except subprocess.TimeoutExpired:
        return -1, "", "The operation has exceeded the waiting time..."
    except Exception as e:
        return -1, "", str(e)


def ollama_process_running() -> bool:
    """
    Checks for the presence of the Ollama process.
    """

    try:
        for proc in psutil.process_iter(["name"]):
            name = proc.info.get("name")

            if name and "ollama" in name.lower():
                return True

    except Exception:
        logger.debug("Failed to check Ollama process state", exc_info=True)

    return False


def ollama_api_available(host: str = OLLAMA_HOST) -> bool:
    """
    Checks the real Ollama API.
    """

    try:
        request = urllib.request.Request(f"{host}/api/tags", method="GET")

        with urllib.request.urlopen(request, timeout=1.5) as response:
            return response.status == 200

    except Exception:
        logger.debug("Failed to check Ollama API availability", exc_info=True)
        return False


def api_generate(model: str, prompt: str, host: str = OLLAMA_HOST) -> tuple[dict[str, Any], float]:
    """
    Starts generation via Ollama API.

    stream=false allows you to obtain summary statistics:
        eval_count
        eval_duration
        prompt_eval_count
        total_duration
    """

    payload = {"model": model, "prompt": prompt, "stream": False}

    data = json.dumps(payload).encode("utf-8")

    request = urllib.request.Request(
        f"{host}/api/generate",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    start_time = time.perf_counter()

    with urllib.request.urlopen(request, timeout=600) as response:
        result = json.loads(response.read().decode("utf-8"))

    wall_time = time.perf_counter() - start_time

    return result, wall_time


def build_generation_stats(result: dict[str, Any], wall_time: float) -> dict[str, Any]:
    response = result.get("response", "")
    eval_count = result.get("eval_count", 0)
    eval_duration = result.get("eval_duration", 0)
    prompt_eval_count = result.get("prompt_eval_count", 0)
    total_duration = result.get("total_duration", 0)

    eval_seconds = eval_duration / 1_000_000_000 if eval_duration else 0
    tokens_per_second = eval_count / eval_seconds if eval_seconds > 0 and eval_count else 0

    return {
        "response": response,
        "eval_count": eval_count,
        "prompt_eval_count": prompt_eval_count,
        "wall_time": wall_time,
        "eval_seconds": eval_seconds,
        "tokens_per_second": tokens_per_second,
        "total_duration": total_duration,
    }


def is_safe_model_name(name: Any) -> bool:
    # Only chars Ollama model names use; blocks cmd.exe injection via '"', '&', '|' etc.
    return isinstance(name, str) and re.fullmatch(r"[A-Za-z0-9._:/-]+", name) is not None


def parse_progress_percent(line: Any) -> int | None:
    # Ollama pull lines can carry two percents; the last one is the current part.
    if not isinstance(line, str) or not line:
        return None
    matches = re.findall(r"(\d{1,3})%", line)
    if not matches:
        return None
    return max(0, min(100, int(matches[-1])))


def parse_ollama_list(output: str) -> list[dict[str, str]]:
    models: list[dict[str, str]] = []
    lines = output.splitlines()

    if len(lines) <= 1:
        return models

    for line in lines[1:]:
        line = line.strip()
        if not line:
            continue

        match = re.match(r"^(\S+)\s+(\S+)\s+(.+?)\s{2,}(.+)$", line)
        if not match:
            # Single-space output would split "4.7 GB" into wrong columns, so skip it.
            continue
        name = match.group(1)
        model_id = match.group(2)
        size = match.group(3).strip()
        modified = match.group(4).strip()

        models.append(
            {
                "name": name,
                "id": model_id,
                "size": size,
                "modified": modified,
                "description": DESCRIPTIONS.get(name, "Local Ollama model"),
            }
        )

    return models
