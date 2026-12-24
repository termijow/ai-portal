"""Google Colab / CUDA automated GGUF quantization benchmark runner for AI-Portal.

Runs one GGUF quantization at a time:
  1. Streams GGUF (or shard set) from Hugging Face to temporary storage
  2. Benchmarks CUDA prompt processing (pp512) & token generation (tg128) via llama-bench
  3. Measures exact WikiText-2 Perplexity & KL-Divergence against a reference quant
  4. Starts llama-server at 8K and 32K context to record real GPU VRAM & deterministic JSON/code evals
  5. Cleans up model files immediately after each quant and writes schema-validated JSON output
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from typing import Any, Callable

from .tui import StickyBenchmarkHUD
from .presets_export import build_adapted_runtime_config, render_aicli_conf
from .schema import (
    DOMAIN_WEIGHTS,
    HardwareProfile,
    ModelArchitecture,
    ModelBenchmarkRecord,
    QuantBenchmark,
    RuntimeConfig,
    compute_intelligence_index,
    compute_overall_score,
    compute_simulated_api_cost_usd,
    estimate_vram_breakdown,
    infer_quantizer,
    is_task_result_complete,
    match_gpu_catalog,
    slugify,
    summarize_eval_tasks_detail,
)
from .snake_verifier import evaluate_2048_html, evaluate_snake_html, extract_html_code
from .vending_sim import run_vending_simulation, stream_chat_completion


WIKITEXT_ZIP_URL = (
    "https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip"
)
WIKITEXT_RAW_FALLBACK_URL = (
    "https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/test.txt"
)

KNOWN_BPW: dict[str, float] = {
    "BF16": 16.0,
    "F16": 16.0,
    "UD-Q8_K_XL": 8.65,
    "Q8_0": 8.5,
    "UD-Q6_K_XL": 6.60,
    "Q6_K": 6.56,
    "Q5_K_M": 5.68,
    "Q5_K_S": 5.54,
    "UD-Q4_K_XL": 4.95,
    "UD-Q4_K_M": 4.85,
    "Q4_K_M": 4.85,
    "Q4_K_S": 4.58,
    "Q4_0": 4.5,
    "IQ4_NL": 4.5,
    "IQ4_XS": 4.25,
    "Q3_K_M": 3.89,
    "UD-Q3_K_XL": 3.55,
    "Q3_K_S": 3.5,
    "IQ3_M": 3.66,
    "IQ3_XS": 3.3,
    "UD-IQ3_S": 3.15,
    "Q2_K": 3.05,
    "UD-Q2_K_XL": 2.35,
    "UD-IQ2_XXS": 2.15,
    "IQ2_XXS": 2.06,
    "UD-IQ1_M": 1.75,
    "PTQ1_0": 1.75,
    "UD-IQ1_S": 1.56,
}


def infer_quant_name(filename: str) -> str:
    """Extract canonical quantization label from a GGUF filename."""
    clean = Path(filename).name
    clean = re.sub(r"-\d{5}-of-\d{5}", "", clean)
    clean = re.sub(r"\.gguf$", "", clean, flags=re.IGNORECASE)
    for token in sorted(KNOWN_BPW.keys(), key=len, reverse=True):
        if token.lower() in clean.lower():
            return token
    parts = clean.split("-")
    return parts[-1] if parts else clean


def infer_bpw(quant_name: str, file_size_bytes: int, params_b: float) -> float:
    """Estimate bits-per-weight from filename/quant label or actual GGUF size."""
    if quant_name in KNOWN_BPW:
        return KNOWN_BPW[quant_name]
    if params_b > 0 and file_size_bytes > 0:
        return round((file_size_bytes * 8.0) / (params_b * 1e9), 2)
    return 4.5


def detect_nvidia_gpu() -> dict[str, Any]:
    """Query local NVIDIA GPU name and total VRAM MiB via nvidia-smi."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=10,
        ).strip()
        first = out.splitlines()[0]
        name, mem = [part.strip() for part in first.split(",", 1)]
        return {"name": name, "vram_total_mib": float(mem)}
    except Exception:
        return {"name": "Unknown GPU", "vram_total_mib": 0.0}


def query_nvidia_vram_used_mib() -> float:
    """Read current GPU memory used in MiB via nvidia-smi."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=10,
        ).strip()
        return float(out.splitlines()[0].strip())
    except Exception:
        return 0.0


def ensure_wikitext_corpus(cache_dir: Path) -> Path:
    """Download WikiText-2 test split once (from zip or raw mirror) if missing."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / "wikitext-2-raw-test.txt"
    if target.exists() and target.stat().st_size > 100_000:
        return target

    zip_path = cache_dir / "wikitext-2-raw-v1.zip"
    try:
        urllib.request.urlretrieve(WIKITEXT_ZIP_URL, zip_path)
        with zipfile.ZipFile(zip_path, "r") as zf:
            candidates = [n for n in zf.namelist() if n.endswith("wiki.test.raw") or "test" in n.lower()]
            if candidates:
                data = zf.read(candidates[0])
                target.write_bytes(data)
                if zip_path.exists():
                    zip_path.unlink()
                return target
    except Exception:
        if zip_path.exists():
            zip_path.unlink(missing_ok=True)

    urllib.request.urlretrieve(WIKITEXT_RAW_FALLBACK_URL, target)
    return target


def parse_llama_bench_json(raw_json: str) -> dict[str, float]:
    """Extract pp512 and tg128 tokens/s and TTFT ms from llama-bench JSON output."""
    rows = json.loads(raw_json)
    pp_tps = 0.0
    tg_tps = 0.0
    for row in rows:
        n_prompt = int(row.get("n_prompt", 0))
        n_gen = int(row.get("n_gen", 0))
        avg_ts = float(row.get("avg_ts", 0.0))
        if n_prompt >= 256 and n_gen == 0:
            pp_tps = avg_ts
        elif n_gen >= 64 and n_prompt == 0:
            tg_tps = avg_ts
    ttft_ms = round((512.0 / pp_tps) * 1000.0, 1) if pp_tps > 0 else 0.0
    return {"pp512_tps": round(pp_tps, 2), "tg128_tps": round(tg_tps, 2), "ttft_ms": ttft_ms}


def parse_perplexity_output(text: str) -> dict[str, float | None]:
    """Parse perplexity and mean KL-Divergence values from llama-perplexity stdout/stderr."""
    ppl = None
    kl = None
    m_ppl = re.search(r"Final estimate:\s*PPL\s*=\s*([0-9]+(?:\.[0-9]+)?)", text)
    if not m_ppl:
        m_ppl = re.search(r"Mean\s+PPL\(Q\)\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)", text, flags=re.IGNORECASE)
    if m_ppl:
        ppl = float(m_ppl.group(1))

    m_kl = re.search(r"mean\s+KL\(P\s*\|\|\s*Q\)\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)", text, flags=re.IGNORECASE)
    if not m_kl:
        m_kl = re.search(r"Mean\s+KL(?:D|\s+Divergence)?\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)", text, flags=re.IGNORECASE)
    if not m_kl:
        m_kl = re.search(r"KL\s+divergence\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)", text, flags=re.IGNORECASE)
    if m_kl:
        kl = float(m_kl.group(1))

    # Fallback: parse final chunk row in `llama-perplexity --kl-divergence` table
    if ppl is None or kl is None:
        rows = re.findall(
            r"^\s*\d+\s+([0-9]+\.[0-9]+)\s+-?[0-9]+\.[0-9]+(?:\s*(?:±|\+/-)\s*[0-9.]+)?\s+([0-9]+\.[0-9]+)",
            text,
            flags=re.MULTILINE,
        )
        if rows:
            if ppl is None:
                ppl = float(rows[-1][0])
            if kl is None:
                kl = float(rows[-1][1])
    return {"ppl": ppl, "kl_divergence": kl}


def _strip_think_tags(raw: str) -> str:
    """Remove <think>...</think> blocks; unclosed <think> yields empty output rather than leaking reasoning."""
    text = (raw or "").strip()
    if "</think>" in text:
        return text.split("</think>")[-1].strip()
    if "<think>" in text:
        return text.split("<think>", 1)[0].strip()
    return text


def _strip_markdown_fences(raw: str) -> str:
    cleaned = _strip_think_tags(raw)
    fence = re.search(r"```(?:json|python|sql|html|htm)?\s*(.*?)```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        return fence.group(1).strip()
    return cleaned


def _extract_last_number(text: str) -> float | None:
    """Parse final scalar numeric value (supports comma grouping and simple a/b fractions)."""
    # Match fractions like 3/8 or numbers like -1,234.56
    tokens = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?(?:/\d+(?:\.\d+)?)?", text)
    if not tokens:
        return None
    raw_tok = tokens[-1].replace(",", "")
    if "/" in raw_tok:
        num_s, den_s = raw_tok.split("/", 1)
        den = float(den_s)
        if den == 0:
            return None
        return float(num_s) / den
    return float(raw_tok)


def _check_expected_type(val: Any, expected: str) -> bool:
    if expected == "int":
        return isinstance(val, int) and not isinstance(val, bool)
    if expected == "float":
        return isinstance(val, (int, float)) and not isinstance(val, bool)
    if expected == "bool":
        return isinstance(val, bool)
    if expected == "null":
        return val is None
    if expected == "str":
        return isinstance(val, str)
    return True


def _rows_equal(actual: list[tuple[Any, ...]], expected: list[list[Any]]) -> bool:
    if len(actual) != len(expected):
        return False
    for row_a, row_e in zip(actual, expected):
        if len(row_a) != len(row_e):
            return False
        for va, ve in zip(row_a, row_e):
            if isinstance(ve, float):
                try:
                    if abs(float(va) - ve) > 1e-3:
                        return False
                except Exception:
                    return False
            elif va != ve:
                return False
    return True


def _grade_ifeval_constraints(task: dict[str, Any], raw_post_think: str) -> bool:
    text = raw_post_think.strip()
    if not text:
        return False
    if task.get("no_markdown_fences") and "```" in text:
        return False

    words = re.findall(r"\b\w+(?:[-'.]\w+)*\b", text, flags=re.UNICODE)
    min_words = task.get("min_words")
    max_words = task.get("max_words")
    if min_words is not None and len(words) < int(min_words):
        return False
    if max_words is not None and len(words) > int(max_words):
        return False

    if "exact_bullets" in task:
        expected_bullets = int(task["exact_bullets"])
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if expected_bullets == 0:
            bullet_lines = [line for line in lines if re.match(r"^[-*•]\s+", line)]
            if bullet_lines:
                return False
        else:
            bullet_lines = [line for line in lines if line.startswith("- ")]
            if len(bullet_lines) != expected_bullets:
                return False
            if task.get("bullets_only") and len(lines) != expected_bullets:
                return False

    if "exact_paragraphs" in task:
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        if len(paragraphs) != int(task["exact_paragraphs"]):
            return False

    if "exact_sentences" in task:
        # Avoid splitting decimals like 32.77 while still splitting sentences ending with numbers (e.g., H100.)
        sentences = [s.strip() for s in re.split(r"[.!?]+(?!\d)(?:\s+|$)", text) if s.strip()]
        if len(sentences) != int(task["exact_sentences"]):
            return False

    if task.get("ends_with"):
        if not text.endswith(str(task["ends_with"])):
            return False

    text_lower = text.lower()
    for kw in task.get("required_keywords", []):
        if str(kw).lower() not in text_lower:
            return False

    for phrase in task.get("forbidden_phrases", []):
        p_low = str(phrase).lower().strip()
        if re.search(rf"(?<!\w){re.escape(p_low)}(?!\w)", text_lower):
            return False

    return True


def evaluate_task_detailed(task: dict[str, Any], response_text: str) -> dict[str, Any]:
    """Deterministically grade one task response, returning pass flag, 0-100 score, and check diagnostics."""
    check_type = task["check_type"]

    if check_type in ("snake_arena_html", "web_arena_html"):
        html_code = extract_html_code(response_text)
        if not html_code.strip():
            return {
                "passed": False,
                "score": 0.0,
                "passed_checks": [],
                "failed_checks": ["No final HTML emitted (unclosed <think> or empty response)."],
            }
        verifier = evaluate_2048_html if task.get("arena_app") == "2048" else evaluate_snake_html
        score, _details, passed_checks, failed_checks = verifier(html_code, use_browser=True)
        thresh = float(task.get("pass_threshold", 60.0))
        return {
            "passed": score >= thresh,
            "score": float(score),
            "passed_checks": passed_checks,
            "failed_checks": failed_checks,
            "artifact_html": html_code,
        }

    if check_type == "python_suite_exec":
        cleaned = _strip_markdown_fences(response_text)
        class_name = str(task.get("class_name", "")).strip()
        cases = list(task.get("assertion_cases", []))
        if (class_name and f"class {class_name}" not in cleaned) or not cases:
            return {
                "passed": False,
                "score": 0.0,
                "passed_checks": [],
                "failed_checks": [f"Missing class {class_name}"],
            }
        prelude = "from __future__ import annotations\nfrom typing import Any, Optional, List, Dict\n"
        runner_lines = [
            prelude + cleaned,
            "import json as __json",
            "__cases = " + repr(cases),
            "__ok = []",
            "__bad = []",
            "for __idx, __c in enumerate(__cases, 1):",
            "    try:",
            "        exec(__c, dict(globals()))",
            "        __ok.append(f'Case {__idx} PASS')",
            "    except Exception as __exc:",
            "        __bad.append(f'Case {__idx} FAIL: {type(__exc).__name__}: {__exc}')",
            "print(__json.dumps({'ok': __ok, 'bad': __bad}))",
        ]
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", "\n".join(runner_lines)],
                capture_output=True,
                text=True,
                timeout=6,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                res_obj = json.loads(proc.stdout.strip().splitlines()[-1])
                ok_c = list(res_obj.get("ok", []))
                bad_c = list(res_obj.get("bad", []))
                sc = round((len(ok_c) / len(cases)) * 100.0, 1)
                thresh = float(task.get("pass_threshold", 75.0))
                return {"passed": sc >= thresh, "score": sc, "passed_checks": ok_c, "failed_checks": bad_c, "artifact_code": cleaned}
        except Exception as exc:
            return {"passed": False, "score": 0.0, "passed_checks": [], "failed_checks": [str(exc)]}
        return {"passed": False, "score": 0.0, "passed_checks": [], "failed_checks": ["Syntax or runtime error"]}

    ok = _evaluate_binary_task(task, response_text)
    return {"passed": ok, "score": 100.0 if ok else 0.0}


def evaluate_single_task(task: dict[str, Any], response_text: str) -> bool:
    """Deterministically grade one response from eval_tasks.json."""
    return bool(evaluate_task_detailed(task, response_text).get("passed"))


def _evaluate_binary_task(task: dict[str, Any], response_text: str) -> bool:
    """Evaluate classic deterministic pass/fail tasks."""
    post_think = _strip_think_tags(response_text)
    cleaned = _strip_markdown_fences(response_text)
    check_type = task["check_type"]

    if check_type == "json_schema":
        try:
            obj = json.loads(cleaned)
        except Exception:
            return False
        if not isinstance(obj, dict):
            return False
        for key in task.get("required_keys", []):
            if key not in obj:
                return False
        for key, expected_t in task.get("expected_types", {}).items():
            if not _check_expected_type(obj.get(key), str(expected_t)):
                return False
        for key, val in task.get("expected_values", {}).items():
            if obj.get(key) != val:
                return False
        return True

    if check_type == "json_exact":
        try:
            obj = json.loads(cleaned)
            return obj == task["expected_json"]
        except Exception:
            return False

    if check_type == "json_list_schema":
        try:
            arr = json.loads(cleaned)
        except Exception:
            return False
        if not isinstance(arr, list):
            return False
        if "expected_len" in task and len(arr) != int(task["expected_len"]):
            return False
        expected_items = task.get("item_expected_values", [])
        for idx, exp_item in enumerate(expected_items):
            if idx >= len(arr) or not isinstance(arr[idx], dict):
                return False
            for k, v in exp_item.items():
                if arr[idx].get(k) != v:
                    return False
        return True

    if check_type == "integer_match":
        m = re.search(r"-?\d+", cleaned)
        return bool(m and int(m.group(0)) == int(task["expected_int"]))

    if check_type == "numeric_match":
        val = _extract_last_number(cleaned)
        if val is None:
            return False
        tol = float(task.get("tolerance", 1e-3))
        return abs(val - float(task["expected_number"])) <= tol

    if check_type == "choice_match":
        expected = str(task["expected_choice"]).strip().lower()
        valid = [str(v).strip() for v in task.get("valid_choices", [])]
        stripped = re.sub(r"[\s\.\)\:\*`]+$", "", re.sub(r"^[\s\(\*`]+", "", cleaned))
        if stripped.lower() == expected:
            return True
        if valid:
            alt = "|".join(re.escape(v) for v in valid)
            matches = re.findall(rf"\b({alt})\b", cleaned, flags=re.IGNORECASE)
            if matches and matches[-1].lower() == expected:
                return True
        return False

    if check_type == "regex_all":
        return all(
            re.search(pattern, cleaned, flags=re.IGNORECASE | re.DOTALL)
            for pattern in task.get("patterns", [])
        )

    if check_type == "python_exec":
        for bad in task.get("forbidden_substrings", []):
            if str(bad) in cleaned:
                return False
        fn_name = task["function_name"]
        assertions = task.get("assertions", [])
        prelude = (
            "from __future__ import annotations\n"
            "from typing import Any, Optional, List, Dict, Tuple, Set\n"
            "import math, heapq, bisect, collections\n"
        )
        script = f"{prelude}{cleaned}\n" + "\n".join(f"assert {a}" for a in assertions)
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", script],
                capture_output=True,
                text=True,
                timeout=5,
            )
            return proc.returncode == 0 and f"def {fn_name}" in cleaned
        except Exception:
            return False

    if check_type == "sqlite_exec":
        sql = cleaned.strip().rstrip(";").strip()
        if not re.match(r"^(?:SELECT|WITH)\b", sql, flags=re.IGNORECASE) or ";" in sql:
            return False
        try:
            conn = sqlite3.connect(":memory:")
            conn.executescript(task["setup_sql"])
            rows = conn.execute(sql).fetchall()
            conn.close()
            return _rows_equal(rows, task.get("expected_rows", []))
        except Exception:
            return False

    if check_type == "ifeval_constraints":
        return _grade_ifeval_constraints(task, post_think)

    return False


def detect_colab_hardware_profile(gpu_info: dict[str, Any] | None = None, run_duration_s: float = 0.0) -> HardwareProfile:
    """Build rich HardwareProfile including RAM, CPU, Bandwidth GB/s, and Colab tier."""
    gpu = gpu_info or detect_nvidia_gpu()
    gpu_name = str(gpu.get("name") or "Unknown GPU")
    matched = match_gpu_catalog(gpu_name)
    vram_gb = round(float(gpu.get("vram_total_mib", 0.0) or 0.0) / 1024.0, 1) or float(matched["vram_gb"])

    ram_gb = 16.0
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                ram_gb = round(int(line.split()[1]) / (1024 * 1024), 1)
                break
    except Exception:
        pass

    cpu_model = platform.processor() or "x86_64"
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.lower().startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break
    except Exception:
        pass

    return HardwareProfile(
        environment=str(matched["id"]),
        gpu_name=gpu_name,
        gpu_vram_gb=vram_gb,
        system_ram_gb=ram_gb,
        memory_bandwidth_gbps=float(matched["bandwidth_gbps"]),
        backend=str(matched["backend"]),
        cpu_model=cpu_model,
        colab_cu_per_hour=float(matched["colab_cu_per_hour"]),
        run_duration_s=round(run_duration_s, 2),
    )


def fetch_hf_release_date(hf_base_repo: str) -> str:
    """Query Hugging Face Hub API for base model creation/release date (best-effort)."""
    if not hf_base_repo or "/" not in hf_base_repo:
        return ""
    try:
        from huggingface_hub import HfApi

        info = HfApi().model_info(hf_base_repo)
        created = getattr(info, "created_at", None)
        if created is not None:
            return created.strftime("%Y-%m-%d")
    except Exception:
        pass
    return ""


def diff_pending_eval_tasks(
    eval_tasks: list[dict[str, Any]],
    existing_tasks_detail: list[dict[str, Any]] | None,
    *,
    include_vending_sim: bool = True,
    rerun_task_ids: set[str] | list[str] | None = None,
) -> dict[str, Any]:
    """Compare existing tasks_detail against canonical eval_tasks and identify pending work."""
    rerun_set = {str(x).strip() for x in (rerun_task_ids or []) if str(x).strip()}
    completed_by_id: dict[str, dict[str, Any]] = {}
    for item in existing_tasks_detail or []:
        tid = str(item.get("id", ""))
        if tid in rerun_set:
            continue
        if is_task_result_complete(item):
            completed_by_id[tid] = dict(item)

    pending_tasks = [t for t in eval_tasks if str(t.get("id", "")) not in completed_by_id]
    vending_id = "commerce-vending-capital-sim-25"
    need_vending_sim = include_vending_sim and (vending_id not in completed_by_id)
    total_count = len(eval_tasks) + (1 if include_vending_sim else 0)
    done_count = (len(eval_tasks) - len(pending_tasks)) + (
        1 if (include_vending_sim and not need_vending_sim) else 0
    )
    return {
        "completed_by_id": completed_by_id,
        "pending_tasks": pending_tasks,
        "need_vending_sim": need_vending_sim,
        "done_count": done_count,
        "total_count": total_count,
    }


def run_eval_suite(
    server_url: str,
    tasks: list[dict[str, Any]],
    *,
    stream_tokens: bool = True,
    include_vending_sim: bool = True,
    max_tokens: int = -1,
    temperature: float = 0.0,
    top_p: float | None = None,
    top_k: int | None = None,
    min_p: float | None = None,
    presence_penalty: float | None = None,
    repeat_penalty: float | None = None,
    seed: int | None = 42,
    request_timeout: int = 900,
    artifacts_dir: Path | None = None,
    artifact_prefix: str = "",
    existing_tasks_detail: list[dict[str, Any]] | None = None,
    on_task_done: Callable[[dict[str, Any]], None] | None = None,
    hud: StickyBenchmarkHUD | None = None,
    rerun_task_ids: set[str] | list[str] | None = None,
) -> dict[str, Any]:
    """Execute multi-domain Vals eval_tasks (incl. Snake Arena) + Vending Sim with resume & per-task callback."""
    diff = diff_pending_eval_tasks(
        tasks,
        existing_tasks_detail,
        include_vending_sim=include_vending_sim,
        rerun_task_ids=rerun_task_ids,
    )
    done_by_id: dict[str, dict[str, Any]] = diff["completed_by_id"]
    total_tasks_len = diff["total_count"]
    canonical_ids = [str(t.get("id", f"task-{i}")) for i, t in enumerate(tasks, 1)]
    if include_vending_sim:
        canonical_ids.append("commerce-vending-capital-sim-25")
    if hud is not None and done_by_id:
        hud.seed_completed(list(done_by_id.values()))

    suite_domain_counts: dict[str, int] = {}
    for _task in tasks:
        _cat = str(_task.get("category", "other"))
        suite_domain_counts[_cat] = suite_domain_counts.get(_cat, 0) + 1
    if include_vending_sim:
        suite_domain_counts["commerce"] = suite_domain_counts.get("commerce", 0) + 1

    def _ordered_tasks_snapshot() -> list[dict[str, Any]]:
        seen = set(canonical_ids)
        ordered = [done_by_id[k] for k in canonical_ids if k in done_by_id]
        ordered.extend(v for k, v in done_by_id.items() if k not in seen)
        return ordered

    def _current_summary() -> dict[str, Any]:
        return summarize_eval_tasks_detail(_ordered_tasks_snapshot(), expected_domain_counts=suite_domain_counts)

    def _printer_factory() -> Any:
        state = {"reason": None}

        def _on_tok(tok: str, is_r: bool) -> None:
            if not stream_tokens or not tok:
                return
            if is_r and state["reason"] is not True:
                state["reason"] = True
                sys.stdout.write("[💭 <think>] ")
            elif (not is_r) and state["reason"] is not False:
                if state["reason"] is True:
                    sys.stdout.write("\n")
                state["reason"] = False
                sys.stdout.write("[💡] ")
            sys.stdout.write(tok)
            sys.stdout.flush()

        return _on_tok

    tok_callback = (hud.on_token if hud is not None else _printer_factory()) if stream_tokens else None

    for idx, task in enumerate(tasks, 1):
        tid = str(task.get("id", f"task-{idx}"))
        category = str(task.get("category", "other"))
        if tid in done_by_id:
            prev = done_by_id[tid]
            if hud is not None:
                hud.on_task_skipped(idx, tid, prev)
            elif stream_tokens:
                prev_status = "PASS" if prev.get("passed") else (prev.get("error") or "FAIL")
                print(f"[{idx:02d}/{total_tasks_len:02d}] SKIP (guardada en portal) | {tid} -> {prev_status}")
            continue

        if hud is not None:
            hud.on_task_start(idx, tid, category)
        elif stream_tokens:
            print(f"\n[{idx:02d}/{total_tasks_len:02d}] {category.upper()} | {tid}")

        res = stream_chat_completion(
            server_url,
            [{"role": "user", "content": task["prompt"]}],
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
            presence_penalty=presence_penalty,
            repeat_penalty=repeat_penalty,
            seed=seed,
            timeout_s=request_timeout,
            on_token=tok_callback,
        )
        task_error = res.error
        if res.unclosed_thinking and task_error.upper().startswith("TIMEOUT") and res.output_tokens >= 1024:
            task_error = f"UNCLOSED_THINK ({res.output_tokens} tok, {res.error})"
        elif task_error.upper().startswith("TIMEOUT") and res.output_tokens >= 1024:
            task_error = f"MODEL_TIMEOUT ({res.output_tokens} tok, {res.error})"

        if res.unclosed_thinking:
            eval_res: dict[str, Any] = {
                "passed": False,
                "score": 0.0,
                "passed_checks": [],
                "failed_checks": [f"Model exhausted {res.output_tokens} tokens inside <think> without emitting a final answer."],
            }
        elif task_error.startswith("REPEAT_LOOP"):
            eval_res = {
                "passed": False,
                "score": 0.0,
                "passed_checks": [],
                "failed_checks": [f"Aborted degenerate verbatim repetition loop ({res.output_tokens} tok)."],
            }
        elif task_error:
            eval_res = {
                "passed": False,
                "score": 0.0,
                "passed_checks": [],
                "failed_checks": [f"Stream error: {task_error}"],
            }
        else:
            eval_res = evaluate_task_detailed(task, res.raw_combined)

        ok = bool(eval_res["passed"])
        task_score = float(eval_res.get("score", 100.0 if ok else 0.0))

        if artifacts_dir and eval_res.get("artifact_html"):
            artifacts_dir.mkdir(parents=True, exist_ok=True)
            fname = f"{artifact_prefix}_{tid}.html" if artifact_prefix else f"{tid}.html"
            (artifacts_dir / fname).write_text(str(eval_res["artifact_html"]), encoding="utf-8")

        detail_item: dict[str, Any] = {
            "id": tid,
            "category": category,
            "check_type": str(task.get("check_type", "")),
            "passed": ok,
            "score": task_score,
            "input_tokens": res.input_tokens,
            "output_tokens": res.output_tokens,
            "reasoning_tokens": res.reasoning_tokens,
            "cost_usd_1_5": res.cost_usd_1_5,
            "latency_s": res.latency_s,
            "ttft_ms": res.ttft_ms,
            "gen_tps": res.gen_tps,
        }
        if task.get("weight") is not None and float(task["weight"]) != 1.0:
            detail_item["weight"] = float(task["weight"])
        if eval_res.get("passed_checks"):
            detail_item["passed_checks"] = eval_res["passed_checks"]
        if eval_res.get("failed_checks"):
            detail_item["failed_checks"] = eval_res["failed_checks"]
        if eval_res.get("artifact_html"):
            detail_item["artifact_html"] = str(eval_res["artifact_html"])[:262144]
        if eval_res.get("artifact_code"):
            detail_item["artifact_code"] = str(eval_res["artifact_code"])[:65536]
        if task_error:
            detail_item["error"] = task_error

        complete = is_task_result_complete(detail_item)
        if hud is not None:
            hud.on_task_done(detail_item, keep_for_resume=complete)
        elif stream_tokens:
            score_note = (
                f" ({task_score:.0f}/100)"
                if task.get("check_type") in ("snake_arena_html", "web_arena_html", "python_suite_exec")
                else ""
            )
            status_lbl = ("PASS" if ok else (task_error or "FAIL")) + score_note
            print(
                f"\n  -> {status_lbl} | In:{res.input_tokens} Out:{res.output_tokens} "
                f"| ${res.cost_usd_1_5:.5f} ($1/$5) | {res.latency_s:.2f}s | TTFT:{res.ttft_ms:.0f}ms | {res.gen_tps:.1f} tok/s"
            )
            if eval_res.get("passed_checks") or eval_res.get("failed_checks"):
                for pc in (eval_res.get("passed_checks") or [])[:10]:
                    print(f"     [OK]   {pc}")
                for fc in (eval_res.get("failed_checks") or [])[:6]:
                    print(f"     [FAIL] {fc}")

        if complete:
            done_by_id[tid] = detail_item
            if on_task_done is not None:
                on_task_done(_current_summary())
        elif stream_tokens:
            print(f"     [WARN] Fallo transitorio ({task_error}); no se guarda como terminada para permitir reintento.")

    if include_vending_sim:
        vending_id = "commerce-vending-capital-sim-25"
        if vending_id in done_by_id:
            prev_v = done_by_id[vending_id]
            if hud is not None:
                hud.on_task_skipped(total_tasks_len, vending_id, prev_v)
            elif stream_tokens:
                print(
                    f"[{total_tasks_len:02d}/{total_tasks_len:02d}] SKIP (guardada en portal) | "
                    f"{vending_id} -> ${prev_v.get('final_net_worth_usd', 0):.2f} (Score {prev_v.get('score', 0)})"
                )
        else:
            if hud is not None:
                hud.on_task_start(total_tasks_len, vending_id, "commerce")
            elif stream_tokens:
                print(f"\n[{total_tasks_len:02d}/{total_tasks_len:02d}] COMMERCE | Vending Capital Sim ($500 -> Net Worth)")
            v_res = run_vending_simulation(
                server_url,
                request_timeout=request_timeout,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                min_p=min_p,
                presence_penalty=presence_penalty,
                repeat_penalty=repeat_penalty,
                seed=seed,
                on_token=tok_callback,
            )
            v_complete = is_task_result_complete(v_res)
            if hud is not None:
                hud.on_task_done(v_res, keep_for_resume=v_complete)
            elif stream_tokens:
                print(
                    f"\n  -> Capital Final: ${float(v_res['final_net_worth_usd']):.2f} "
                    f"(ROI {float(v_res['roi_pct']):+.1f}%, Score {float(v_res['score']):.1f}) "
                    f"| In:{v_res['input_tokens']} Out:{v_res['output_tokens']} | ${v_res['cost_usd_1_5']:.5f}"
                )
            if v_complete:
                done_by_id[vending_id] = v_res
                if on_task_done is not None:
                    on_task_done(_current_summary())
            elif stream_tokens:
                print(f"     [WARN] Fallo transitorio en VendingSim ({v_res.get('error')}); se reintentará al reanudar.")

    return _current_summary()


def _find_binary(llama_bin_dir: Path | None, name: str) -> str:
    candidates: list[Path] = []
    if llama_bin_dir:
        candidates.extend([llama_bin_dir / name, llama_bin_dir / f"{name}.exe"])
    for cand in candidates:
        if cand.exists():
            return str(cand)
    found = shutil.which(name) or shutil.which(f"{name}.exe")
    if found:
        return found
    raise FileNotFoundError(f"Could not locate llama.cpp binary '{name}'. Set --llama-bin-dir.")


def _start_llama_server(cmd: list[str], port: int = 8989, timeout_s: int = 180) -> tuple[subprocess.Popen[str] | None, str]:
    """Start llama-server subprocess and wait for HTTP /health=200; return (proc, error_tail)."""
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc.poll() is not None:
            err_tail = (proc.stderr.read() if proc.stderr else "")[-450:]
            return None, f"exit={proc.returncode}: {err_tail}"
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as resp:
                if resp.status == 200:
                    return proc, ""
        except Exception:
            time.sleep(1.0)
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
    return None, f"healthcheck timeout after {timeout_s}s"


def download_gguf_for_quant(hf_repo: str, gguf_file: str, shard_files: list[str], dest_dir: Path) -> Path:
    """Download single or multi-shard GGUF file from Hugging Face Hub."""
    from huggingface_hub import hf_hub_download

    dest_dir.mkdir(parents=True, exist_ok=True)
    targets = shard_files if shard_files else [gguf_file]
    primary_path: Path | None = None
    for idx, fname in enumerate(targets):
        downloaded = Path(
            hf_hub_download(
                repo_id=hf_repo,
                filename=fname,
                local_dir=str(dest_dir),
            )
        )
        if idx == 0:
            primary_path = downloaded
    assert primary_path is not None
    return primary_path


def _build_quant_benchmark(
    *,
    arch: ModelArchitecture,
    quant_name: str,
    resolved_quantizer: str,
    gguf_file: str,
    hf_repo: str,
    bpw: float,
    file_size_gb: float,
    is_reference: bool,
    speed: dict[str, float],
    vram_total_8k: float,
    ppl_metrics: dict[str, float | None],
    eval_metrics: dict[str, Any],
    gpu_info: dict[str, Any],
    hw_profile: HardwareProfile,
    shard_files: list[str],
    runtime_cfg: RuntimeConfig,
    actual_spec_mode: str,
) -> QuantBenchmark:
    """Assemble a schema-validated QuantBenchmark snapshot from telemetry and eval aggregates."""
    placeholder = QuantBenchmark(
        quant_name=quant_name,
        gguf_file=gguf_file,
        hf_repo=hf_repo,
        bpw=bpw,
        file_size_gb=file_size_gb,
        is_reference=is_reference,
        pp512_tps=speed["pp512_tps"],
        tg128_tps=speed["tg128_tps"],
        ttft_ms=speed["ttft_ms"],
        vram_weights_mib=round(file_size_gb * 1024.0 * 1.03, 1),
        vram_kv_8k_mib=0.0,
        vram_kv_32k_mib=0.0,
        vram_total_8k_mib=0.0,
        vram_total_32k_mib=0.0,
    )
    est_8k = estimate_vram_breakdown(arch, placeholder, 8192, runtime_cfg.cache_type_k, runtime_cfg.cache_type_v)
    placeholder.vram_weights_mib = est_8k["weights_mib"]
    est_32k = estimate_vram_breakdown(arch, placeholder, 32768, runtime_cfg.cache_type_k, runtime_cfg.cache_type_v)
    measured_8k = vram_total_8k if vram_total_8k > est_8k["weights_mib"] else est_8k["total_mib"]
    measured_32k = round(measured_8k + (est_32k["kv_mib"] - est_8k["kv_mib"]), 1)

    quant_obj = QuantBenchmark(
        quant_name=quant_name,
        quantizer=resolved_quantizer,
        gguf_file=gguf_file,
        hf_repo=hf_repo,
        bpw=bpw,
        file_size_gb=file_size_gb,
        is_reference=is_reference,
        pp512_tps=speed["pp512_tps"],
        tg128_tps=speed["tg128_tps"],
        ttft_ms=speed["ttft_ms"],
        vram_weights_mib=est_8k["weights_mib"],
        vram_kv_8k_mib=est_8k["kv_mib"],
        vram_kv_32k_mib=est_32k["kv_mib"],
        vram_total_8k_mib=measured_8k,
        vram_total_32k_mib=measured_32k,
        ppl_wikitext2=ppl_metrics["ppl"],
        ppl_delta_vs_ref=0.0 if is_reference else None,
        kl_divergence=0.0 if is_reference else ppl_metrics["kl_divergence"],
        eval_pass_rate=eval_metrics.get("eval_pass_rate"),
        eval_json_valid_rate=eval_metrics.get("eval_json_valid_rate"),
        eval_code_pass_rate=eval_metrics.get("eval_code_pass_rate"),
        gpu_measured=str(gpu_info["name"]),
        llama_cpp_build=os.environ.get("LLAMA_CPP_BUILD", "colab-cuda"),
        measured_at=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        shard_files=shard_files,
        runtime_config=runtime_cfg,
        domain_scores=dict(eval_metrics.get("domain_scores", {})),
        intelligence_index=float(eval_metrics.get("intelligence_index", 0.0) or 0.0),
        eval_tasks_detail=list(eval_metrics.get("eval_tasks_detail", [])),
        hardware_profile=hw_profile,
        total_input_tokens=int(eval_metrics.get("total_input_tokens", 0) or 0),
        total_output_tokens=int(eval_metrics.get("total_output_tokens", 0) or 0),
        total_reasoning_tokens=int(eval_metrics.get("total_reasoning_tokens", 0) or 0),
        simulated_cost_usd_1_5=float(eval_metrics.get("simulated_cost_usd_1_5", 0.0) or 0.0),
        total_eval_duration_s=float(eval_metrics.get("total_eval_duration_s", 0.0) or 0.0),
        vending_net_worth_usd=eval_metrics.get("vending_net_worth_usd"),
        vending_roi_pct=eval_metrics.get("vending_roi_pct"),
        avg_eval_tps=eval_metrics.get("avg_eval_tps") or None,
        eval_speculative_mode=actual_spec_mode,
        notes=(
            f"Quantizer: {resolved_quantizer} | {hw_profile.environment} ({hw_profile.memory_bandwidth_gbps} GB/s)"
            + (f" | Spec: {actual_spec_mode}" if actual_spec_mode != "none" else "")
        ),
    )
    completion_ratio = eval_metrics.get("completion_ratio")
    if eval_metrics.get("eval_tasks_detail"):
        quant_obj.intelligence_index = float(eval_metrics.get("intelligence_index", 0.0) or 0.0)
    else:
        quant_obj.domain_scores = {}
        quant_obj.intelligence_index = 0.0
    quant_obj.overall_score = compute_overall_score(
        quant_obj,
        completion_ratio=float(completion_ratio) if completion_ratio is not None else 0.0,
    )
    return quant_obj


def measure_quant_cuda(
    *,
    arch: ModelArchitecture,
    hf_repo: str,
    gguf_file: str,
    shard_files: list[str],
    is_reference: bool,
    llama_bin_dir: Path | None,
    wikitext_path: Path,
    eval_tasks: list[dict[str, Any]],
    logits_file: Path,
    runtime_cfg: RuntimeConfig,
    ppl_chunks: int = 16,
    work_dir: Path | None = None,
    quantizer: str = "",
    stream_tokens: bool = True,
    artifacts_dir: Path | None = None,
    existing_quant_data: dict[str, Any] | None = None,
    on_checkpoint: Callable[[QuantBenchmark], None] | None = None,
    hud: StickyBenchmarkHUD | None = None,
    rerun_task_ids: set[str] | list[str] | None = None,
) -> QuantBenchmark:
    """Run CUDA benchmark suite on a single HF GGUF quantization with resume & per-task checkpoints."""
    quant_t0 = time.time()
    gpu_info = detect_nvidia_gpu()
    quant_name = infer_quant_name(gguf_file)
    resolved_quantizer = quantizer or infer_quantizer(hf_repo, gguf_file)
    bench_bin = _find_binary(llama_bin_dir, "llama-bench")
    ppl_bin = _find_binary(llama_bin_dir, "llama-perplexity")
    server_bin = _find_binary(llama_bin_dir, "llama-server")

    existing_tasks = list((existing_quant_data or {}).get("eval_tasks_detail") or [])
    diff = diff_pending_eval_tasks(
        eval_tasks,
        existing_tasks,
        include_vending_sim=True,
        rerun_task_ids=rerun_task_ids,
    )
    prior_dur_s = float(((existing_quant_data or {}).get("hardware_profile") or {}).get("run_duration_s", 0.0) or 0.0)
    existing_speed_ok = bool(
        existing_quant_data
        and float(existing_quant_data.get("pp512_tps", 0) or 0) > 0
        and float(existing_quant_data.get("tg128_tps", 0) or 0) > 0
    )
    existing_ppl_ok = bool(existing_quant_data and existing_quant_data.get("ppl_wikitext2") is not None)
    existing_vram_8k = float((existing_quant_data or {}).get("vram_total_8k_mib", 0.0) or 0.0)

    tmp_root = work_dir or Path(tempfile.mkdtemp(prefix="ai_portal_quant_"))
    model_path = download_gguf_for_quant(hf_repo, gguf_file, shard_files, tmp_root)

    try:
        total_bytes = sum(
            (tmp_root / f).stat().st_size for f in (shard_files or [gguf_file]) if (tmp_root / f).exists()
        )
        file_size_gb = round(total_bytes / (1024.0**3), 2)
        bpw = infer_bpw(quant_name, total_bytes, arch.params_b)

        # 1. Speed sweep via llama-bench CUDA (reuse on resume if already measured)
        if existing_speed_ok:
            assert existing_quant_data is not None
            speed = {
                "pp512_tps": float(existing_quant_data["pp512_tps"]),
                "tg128_tps": float(existing_quant_data["tg128_tps"]),
                "ttft_ms": float(existing_quant_data.get("ttft_ms", 0.0) or 0.0),
            }
            print(f"    [RESUME] Reutilizando llama-bench guardado (pp512={speed['pp512_tps']:.1f}, tg128={speed['tg128_tps']:.1f} tok/s)")
        else:
            bench_out = subprocess.check_output(
                [
                    bench_bin,
                    "-m",
                    str(model_path),
                    "-ngl",
                    str(runtime_cfg.ngl),
                    "-b",
                    str(runtime_cfg.batch_size),
                    "-ub",
                    str(runtime_cfg.ubatch_size),
                    "-p",
                    "512",
                    "-n",
                    "128",
                    "-r",
                    "3",
                    "-o",
                    "json",
                ],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=600,
            )
            speed = parse_llama_bench_json(bench_out)
        if hud is not None:
            hud.set_runtime_metrics(tg128_tps=speed["tg128_tps"])

        # 2. Perplexity & KL-Divergence (reuse on resume if already measured)
        ppl_metrics: dict[str, float | None] = {"ppl": None, "kl_divergence": None}
        if existing_ppl_ok and ppl_chunks > 0:
            assert existing_quant_data is not None
            ppl_metrics = {
                "ppl": float(existing_quant_data["ppl_wikitext2"]),
                "kl_divergence": existing_quant_data.get("kl_divergence"),
            }
            print(f"    [RESUME] Reutilizando PPL guardada (ppl={ppl_metrics['ppl']})")
        elif ppl_chunks > 0:
            if (not is_reference) and logits_file.exists():
                ppl_cmd = [
                    ppl_bin,
                    "-m",
                    str(model_path),
                    "-ngl",
                    str(runtime_cfg.ngl),
                    "-c",
                    "512",
                    "--kl-divergence",
                    "--kl-divergence-base",
                    str(logits_file),
                ]
            else:
                ppl_cmd = [
                    ppl_bin,
                    "-m",
                    str(model_path),
                    "-f",
                    str(wikitext_path),
                    "-ngl",
                    str(runtime_cfg.ngl),
                    "-c",
                    "512",
                    "--chunks",
                    str(ppl_chunks),
                ]
                if is_reference:
                    ppl_cmd.extend(["--kl-divergence-base", str(logits_file)])

            ppl_proc = subprocess.run(ppl_cmd, capture_output=True, text=True, timeout=1800)
            ppl_out = ppl_proc.stdout + "\n" + ppl_proc.stderr
            ppl_metrics = parse_perplexity_output(ppl_out)
            if (not is_reference) and ppl_metrics["ppl"] is None:
                print(f"[WARN] llama-perplexity KL-Div pass returned no PPL (rc={ppl_proc.returncode}); retrying standard PPL...")
                std_proc = subprocess.run(
                    [
                        ppl_bin,
                        "-m",
                        str(model_path),
                        "-f",
                        str(wikitext_path),
                        "-ngl",
                        str(runtime_cfg.ngl),
                        "-c",
                        "512",
                        "--chunks",
                        str(ppl_chunks),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=1800,
                )
                fallback_m = parse_perplexity_output(std_proc.stdout + "\n" + std_proc.stderr)
                ppl_metrics["ppl"] = fallback_m["ppl"]

        # 3. Real VRAM measurement & deterministic multi-domain Vals eval suite via llama-server
        suite_domain_counts: dict[str, int] = {}
        for _task in eval_tasks:
            _cat = str(_task.get("category", "other"))
            suite_domain_counts[_cat] = suite_domain_counts.get(_cat, 0) + 1
        suite_domain_counts["commerce"] = suite_domain_counts.get("commerce", 0) + 1
        eval_metrics = summarize_eval_tasks_detail(
            list(diff["completed_by_id"].values()),
            expected_domain_counts=suite_domain_counts,
        )
        actual_spec_mode = str((existing_quant_data or {}).get("eval_speculative_mode") or "none")
        vram_total_8k = existing_vram_8k

        def _make_snapshot(cur_eval: dict[str, Any], cur_vram: float, cur_spec: str) -> QuantBenchmark:
            hw = detect_colab_hardware_profile(gpu_info, run_duration_s=prior_dur_s + (time.time() - quant_t0))
            return _build_quant_benchmark(
                arch=arch,
                quant_name=quant_name,
                resolved_quantizer=resolved_quantizer,
                gguf_file=gguf_file,
                hf_repo=hf_repo,
                bpw=bpw,
                file_size_gb=file_size_gb,
                is_reference=is_reference,
                speed=speed,
                vram_total_8k=cur_vram,
                ppl_metrics=ppl_metrics,
                eval_metrics=cur_eval,
                gpu_info=gpu_info,
                hw_profile=hw,
                shard_files=shard_files,
                runtime_cfg=runtime_cfg,
                actual_spec_mode=cur_spec,
            )

        need_server = bool(diff["pending_tasks"] or diff["need_vending_sim"] or existing_vram_8k <= 0)
        if need_server:
            draft_path: Path | None = None
            if runtime_cfg.draft_repo and runtime_cfg.draft_file:
                try:
                    draft_path = download_gguf_for_quant(
                        runtime_cfg.draft_repo,
                        runtime_cfg.draft_file,
                        [],
                        tmp_root / "_draft",
                    )
                except Exception as exc:
                    print(f"[WARN] Could not fetch draft {runtime_cfg.draft_repo}/{runtime_cfg.draft_file}: {exc}")
                    draft_path = None

            baseline_vram = query_nvidia_vram_used_mib()
            base_server_cmd = [
                server_bin,
                "-m",
                str(model_path),
                "--host",
                "127.0.0.1",
                "--port",
                "8989",
                "-n",
                "-1",
                "-ngl",
                str(runtime_cfg.ngl),
                "--parallel",
                "1",
                "-c",
                str(runtime_cfg.ctx_size),
                "-b",
                str(runtime_cfg.batch_size),
                "-ub",
                str(runtime_cfg.ubatch_size),
                "-ctk",
                runtime_cfg.cache_type_k,
                "-ctv",
                runtime_cfg.cache_type_v,
                "--flash-attn",
                runtime_cfg.flash_attn,
                "--jinja",
                "--temp",
                str(runtime_cfg.temperature),
                "--top-p",
                str(runtime_cfg.top_p),
                "--top-k",
                str(runtime_cfg.top_k),
                "--min-p",
                str(runtime_cfg.min_p),
                "--presence-penalty",
                str(runtime_cfg.presence_penalty),
                "--repeat-penalty",
                "1.0",
            ]
            if runtime_cfg.fit == "on":
                base_server_cmd.extend(["--fit", "on"])
            if runtime_cfg.override_tensor:
                base_server_cmd.extend(["-ot", runtime_cfg.override_tensor])

            requested_spec = runtime_cfg.spec_type
            if requested_spec in ("", "none") and runtime_cfg.mtp == "on":
                requested_spec = "draft-mtp"
            spec_flags: list[str] = []
            if requested_spec not in ("", "none"):
                if draft_path is not None:
                    spec_flags.extend(
                        [
                            "--spec-type",
                            requested_spec,
                            "--spec-draft-n-max",
                            str(max(1, runtime_cfg.draft_n_max)),
                            "--spec-draft-n-min",
                            "0",
                            "--model-draft",
                            str(draft_path),
                            "-ngld",
                            "99",
                            "-ctkd",
                            runtime_cfg.cache_type_k,
                            "-ctvd",
                            runtime_cfg.cache_type_v,
                        ]
                    )
                elif requested_spec == "ngram-cache":
                    spec_flags.extend(["--spec-type", "ngram-cache"])
                elif requested_spec == "draft-mtp":
                    spec_flags.extend(
                        [
                            "--spec-type",
                            "draft-mtp",
                            "--spec-draft-n-max",
                            str(max(1, runtime_cfg.draft_n_max)),
                        ]
                    )

            actual_spec_mode = requested_spec if spec_flags else "none"
            server_proc, start_err = _start_llama_server([*base_server_cmd, *spec_flags])
            if server_proc is None and spec_flags:
                if actual_spec_mode != "ngram-cache":
                    print(f"[WARN] Speculative/MTP ({actual_spec_mode}) unavailable ({start_err[:160]}); retrying with ngram-cache...")
                    actual_spec_mode = "ngram-cache"
                    server_proc, start_err = _start_llama_server([*base_server_cmd, "--spec-type", "ngram-cache"])
                if server_proc is None:
                    print(f"[WARN] Speculative/MTP ({actual_spec_mode}) unavailable ({start_err[:160]}); retrying standard llama-server...")
                    actual_spec_mode = "none"
                    server_proc, start_err = _start_llama_server(base_server_cmd)
            if server_proc is None and start_err:
                print(f"[WARN] llama-server failed to start: {start_err}")

            try:
                if server_proc is not None:
                    vram_total_8k = max(existing_vram_8k, max(0.0, round(query_nvidia_vram_used_mib() - baseline_vram, 1)))
                    if hud is not None:
                        hud.set_runtime_metrics(tg128_tps=speed["tg128_tps"], spec_mode=actual_spec_mode)
                    if on_checkpoint is not None and not existing_quant_data:
                        on_checkpoint(_make_snapshot(eval_metrics, vram_total_8k, actual_spec_mode))
                    if diff["pending_tasks"] or diff["need_vending_sim"]:
                        if stream_tokens:
                            print(
                                f"[Sampling] temp={runtime_cfg.temperature} top_p={runtime_cfg.top_p} "
                                f"top_k={runtime_cfg.top_k} min_p={runtime_cfg.min_p} "
                                f"presence_penalty={runtime_cfg.presence_penalty} repeat_penalty=1.0 spec={actual_spec_mode}"
                            )
                        eval_metrics = run_eval_suite(
                            "http://127.0.0.1:8989",
                            eval_tasks,
                            stream_tokens=stream_tokens,
                            max_tokens=int(getattr(runtime_cfg, "max_tokens", -1) or -1),
                            temperature=float(getattr(runtime_cfg, "temperature", 0.6)),
                            top_p=float(getattr(runtime_cfg, "top_p", 0.95)),
                            top_k=int(getattr(runtime_cfg, "top_k", 20)),
                            min_p=float(getattr(runtime_cfg, "min_p", 0.0)),
                            presence_penalty=float(getattr(runtime_cfg, "presence_penalty", 0.0)),
                            repeat_penalty=1.0,
                            seed=42,
                            request_timeout=900,
                            artifacts_dir=artifacts_dir,
                            artifact_prefix=f"{slugify(quant_name)}_{slugify(resolved_quantizer)}",
                            existing_tasks_detail=existing_tasks,
                            rerun_task_ids=rerun_task_ids,
                            on_task_done=(
                                (lambda partial: on_checkpoint(_make_snapshot(partial, vram_total_8k, actual_spec_mode)))
                                if on_checkpoint is not None
                                else None
                            ),
                            hud=hud,
                        )
            finally:
                if server_proc is not None:
                    server_proc.terminate()
                    try:
                        server_proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        server_proc.kill()

        return _make_snapshot(eval_metrics, vram_total_8k, actual_spec_mode)
    finally:
        if not work_dir and tmp_root.exists():
            shutil.rmtree(tmp_root, ignore_errors=True)
        else:
            for fname in shard_files or [gguf_file]:
                target = tmp_root / fname
                if target.exists():
                    target.unlink()


def submit_benchmark_record(
    record_dict: dict[str, Any],
    server_url: str,
    api_key: str = "",
    timeout: int = 30,
    merge_tasks: bool = False,
) -> dict[str, Any]:
    """POST a validated ModelBenchmarkRecord payload to the AI-Portal HTTP server."""
    endpoint = f"{server_url.rstrip('/')}/api/benchmarks/submit"
    if merge_tasks:
        endpoint += "?merge_tasks=1"
    headers = {"Content-Type": "application/json", "User-Agent": "ai-portal-colab-runner/1.0"}
    if api_key.strip():
        headers["Authorization"] = f"Bearer {api_key.strip()}"
        headers["X-API-Key"] = api_key.strip()
    body = json.dumps(record_dict).encode("utf-8")
    req = urllib.request.Request(endpoint, data=body, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AI-Portal Google Colab CUDA Quantization Runner")
    parser.add_argument("--config", required=True, help="Path to benchmark job JSON spec")
    parser.add_argument("--out", required=True, help="Output benchmark record JSON path")
    parser.add_argument("--llama-bin-dir", type=Path, default=None, help="Directory with llama-bench/perplexity/server")
    parser.add_argument("--presets-dir", type=Path, default=None, help="Optional directory to emit .conf presets")
    parser.add_argument("--ppl-chunks", type=int, default=16, help="WikiText-2 chunks for PPL & KL-Div")
    parser.add_argument("--server-url", default="", help="Optional AI-Portal HTTP server URL to push results")
    parser.add_argument("--api-key", default="", help="Optional Bearer/X-API-Key for --server-url")
    parser.add_argument("--no-stream", action="store_true", help="Disable live token streaming during evals")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    job = json.loads(Path(args.config).read_text(encoding="utf-8"))
    arch = ModelArchitecture.from_dict(job["architecture"])
    if not arch.release_date:
        arch.release_date = fetch_hf_release_date(job.get("hf_base_repo", ""))
    tasks_path = Path(__file__).resolve().parent / "eval_tasks.json"
    eval_tasks = json.loads(tasks_path.read_text(encoding="utf-8"))

    cache_dir = Path(tempfile.gettempdir()) / "ai_portal_cache"
    wikitext_path = ensure_wikitext_corpus(cache_dir) if args.ppl_chunks > 0 else (cache_dir / "wikitext-unused.txt")
    logits_file = cache_dir / f"{slugify(job['slug'])}_ref.logits"

    quants_results: list[QuantBenchmark] = []
    ref_ppl: float | None = None

    # Sort so reference quant runs first and saves logits
    quant_specs = sorted(job["quants"], key=lambda q: not bool(q.get("is_reference", False)))
    for q in quant_specs:
        rt = RuntimeConfig.from_dict(q.get("runtime_config", job.get("default_runtime_config", {})))
        res = measure_quant_cuda(
            arch=arch,
            hf_repo=q.get("hf_repo", job["hf_gguf_repo"]),
            gguf_file=q["gguf_file"],
            shard_files=q.get("shard_files", []),
            is_reference=bool(q.get("is_reference", False)),
            llama_bin_dir=args.llama_bin_dir,
            wikitext_path=wikitext_path,
            eval_tasks=eval_tasks,
            logits_file=logits_file,
            runtime_cfg=rt,
            ppl_chunks=args.ppl_chunks,
            quantizer=str(q.get("quantizer", "")),
            stream_tokens=not args.no_stream,
        )
        if res.is_reference and res.ppl_wikitext2 is not None:
            ref_ppl = res.ppl_wikitext2
        elif ref_ppl is not None and res.ppl_wikitext2 is not None:
            res.ppl_delta_vs_ref = round(res.ppl_wikitext2 - ref_ppl, 4)
        res.intelligence_index = compute_intelligence_index(res)
        res.overall_score = compute_overall_score(res)
        quants_results.append(res)

    record = ModelBenchmarkRecord(
        slug=slugify(job["slug"]),
        name=job["name"],
        creator=job.get("creator", "Community"),
        hf_base_repo=job["hf_base_repo"],
        hf_gguf_repo=job["hf_gguf_repo"],
        measurement_source="colab_cuda_verified",
        description=job.get("description", ""),
        architecture=arch,
        quants=quants_results,
        tags=job.get("tags", []),
        updated_at=datetime.now(timezone.utc).strftime("%Y-%m-%d"),
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(record.to_dict(), indent=2), encoding="utf-8")

    if args.presets_dir:
        args.presets_dir.mkdir(parents=True, exist_ok=True)
        for q_res in record.quants:
            adapted = build_adapted_runtime_config(record, q_res)
            conf_text = render_aicli_conf(record, q_res, adapted)
            (args.presets_dir / f"{q_res.file_stem}.conf").write_text(conf_text, encoding="utf-8")

    print(f"Saved {len(record.quants)} quantized benchmarks to {out_path}")
    if args.server_url:
        resp = submit_benchmark_record(record.to_dict(), args.server_url, args.api_key or os.environ.get("AI_PORTAL_INGEST_KEY", ""))
        print(f"Pushed benchmark record to {args.server_url}: {resp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
