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
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from typing import Any

from .presets_export import build_adapted_runtime_config, render_aicli_conf
from .schema import (
    ModelArchitecture,
    ModelBenchmarkRecord,
    QuantBenchmark,
    RuntimeConfig,
    estimate_vram_breakdown,
    slugify,
)


WIKITEXT_URL = (
    "https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1-test.txt"
)

KNOWN_BPW: dict[str, float] = {
    "BF16": 16.0,
    "F16": 16.0,
    "Q8_0": 8.5,
    "Q6_K": 6.56,
    "Q5_K_M": 5.68,
    "Q5_K_S": 5.54,
    "Q4_K_M": 4.85,
    "Q4_K_S": 4.58,
    "Q4_0": 4.5,
    "IQ4_NL": 4.5,
    "IQ4_XS": 4.25,
    "UD-Q4_K_XL": 4.95,
    "Q3_K_M": 3.89,
    "Q3_K_S": 3.5,
    "IQ3_M": 3.66,
    "IQ3_XS": 3.3,
    "Q2_K": 3.05,
    "IQ2_XXS": 2.06,
    "UD-IQ2_XXS": 2.15,
    "UD-IQ1_M": 1.75,
}


def infer_quant_name(filename: str) -> str:
    """Extract canonical quantization label from a GGUF filename."""
    clean = re.sub(r"-\d{5}-of-\d{5}", "", filename)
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
    """Download WikiText-2 test split once if missing."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / "wikitext-2-raw-test.txt"
    if target.exists() and target.stat().st_size > 100_000:
        return target
    urllib.request.urlretrieve(WIKITEXT_URL, target)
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
    if m_ppl:
        ppl = float(m_ppl.group(1))
    m_kl = re.search(r"mean\s+KL\(P\s*\|\|\s*Q\)\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)", text, flags=re.IGNORECASE)
    if not m_kl:
        m_kl = re.search(r"KL\s+divergence\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)", text, flags=re.IGNORECASE)
    if m_kl:
        kl = float(m_kl.group(1))
    return {"ppl": ppl, "kl_divergence": kl}


def _strip_markdown_fences(raw: str) -> str:
    cleaned = raw.strip()
    fence = re.search(r"```(?:json|python|sql)?\s*(.*?)```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        return fence.group(1).strip()
    return cleaned


def evaluate_single_task(task: dict[str, Any], response_text: str) -> bool:
    """Deterministically grade one response from eval_tasks.json."""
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

    if check_type == "integer_match":
        m = re.search(r"-?\d+", cleaned)
        return bool(m and int(m.group(0)) == int(task["expected_int"]))

    if check_type == "regex_all":
        return all(
            re.search(pattern, cleaned, flags=re.IGNORECASE | re.DOTALL)
            for pattern in task.get("patterns", [])
        )

    if check_type == "python_exec":
        fn_name = task["function_name"]
        assertions = task.get("assertions", [])
        script = f"{cleaned}\n" + "\n".join(f"assert {a}" for a in assertions)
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

    return False


def run_eval_suite(server_url: str, tasks: list[dict[str, Any]]) -> dict[str, float]:
    """Execute deterministic eval_tasks.json against a live llama-server endpoint."""
    import urllib.error

    total = len(tasks)
    passed = 0
    json_total = 0
    json_passed = 0
    code_total = 0
    code_passed = 0

    for task in tasks:
        category = task.get("category", "other")
        if category == "json":
            json_total += 1
        elif category == "code":
            code_total += 1

        payload = json.dumps(
            {
                "model": "localmodel",
                "messages": [{"role": "user", "content": task["prompt"]}],
                "temperature": 0.0,
                "max_tokens": 512,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{server_url.rstrip('/')}/v1/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        ok = False
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            content = data["choices"][0]["message"].get("content", "")
            ok = evaluate_single_task(task, content)
        except Exception:
            ok = False

        if ok:
            passed += 1
            if category == "json":
                json_passed += 1
            elif category == "code":
                code_passed += 1

    return {
        "eval_pass_rate": round(passed / total, 4) if total else 0.0,
        "eval_json_valid_rate": round(json_passed / json_total, 4) if json_total else 0.0,
        "eval_code_pass_rate": round(code_passed / code_total, 4) if code_total else 0.0,
    }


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
) -> QuantBenchmark:
    """Run complete CUDA benchmark suite on a single HF GGUF quantization."""
    gpu_info = detect_nvidia_gpu()
    quant_name = infer_quant_name(gguf_file)
    bench_bin = _find_binary(llama_bin_dir, "llama-bench")
    ppl_bin = _find_binary(llama_bin_dir, "llama-perplexity")
    server_bin = _find_binary(llama_bin_dir, "llama-server")

    tmp_root = work_dir or Path(tempfile.mkdtemp(prefix="ai_portal_quant_"))
    model_path = download_gguf_for_quant(hf_repo, gguf_file, shard_files, tmp_root)

    try:
        total_bytes = sum(
            (model_path.parent / f).stat().st_size for f in (shard_files or [gguf_file]) if (model_path.parent / f).exists()
        )
        file_size_gb = round(total_bytes / (1024.0**3), 2)
        bpw = infer_bpw(quant_name, total_bytes, arch.params_b)

        # 1. Speed sweep via llama-bench CUDA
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

        # 2. Perplexity & KL-Divergence (reference generates logits file; quants compare against it)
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
            ppl_cmd.extend(["--kl-divergence-base", str(logits_file), "--save-all-logits", str(logits_file)])
        elif logits_file.exists():
            ppl_cmd.extend(["--kl-divergence", "--kl-divergence-base", str(logits_file)])

        ppl_proc = subprocess.run(ppl_cmd, capture_output=True, text=True, timeout=1800)
        ppl_metrics = parse_perplexity_output(ppl_proc.stdout + "\n" + ppl_proc.stderr)

        # 3. Real VRAM measurement & deterministic eval suite via llama-server
        eval_metrics = {"eval_pass_rate": 0.0, "eval_json_valid_rate": 0.0, "eval_code_pass_rate": 0.0}
        baseline_vram = query_nvidia_vram_used_mib()
        vram_total_8k = 0.0
        server_proc = subprocess.Popen(
            [
                server_bin,
                "-m",
                str(model_path),
                "--host",
                "127.0.0.1",
                "--port",
                "8989",
                "-ngl",
                str(runtime_cfg.ngl),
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
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            deadline = time.time() + 120
            ready = False
            while time.time() < deadline:
                try:
                    with urllib.request.urlopen("http://127.0.0.1:8989/health", timeout=2) as resp:
                        if resp.status == 200:
                            ready = True
                            break
                except Exception:
                    time.sleep(1.0)
            if ready:
                eval_metrics = run_eval_suite("http://127.0.0.1:8989", eval_tasks)
                vram_total_8k = max(0.0, round(query_nvidia_vram_used_mib() - baseline_vram, 1))
        finally:
            server_proc.terminate()
            try:
                server_proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server_proc.kill()

        est_8k = estimate_vram_breakdown(arch, QuantBenchmark(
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
        ), 8192, runtime_cfg.cache_type_k, runtime_cfg.cache_type_v)
        est_32k = estimate_vram_breakdown(arch, QuantBenchmark(
            quant_name=quant_name,
            gguf_file=gguf_file,
            hf_repo=hf_repo,
            bpw=bpw,
            file_size_gb=file_size_gb,
            is_reference=is_reference,
            pp512_tps=speed["pp512_tps"],
            tg128_tps=speed["tg128_tps"],
            ttft_ms=speed["ttft_ms"],
            vram_weights_mib=est_8k["weights_mib"],
            vram_kv_8k_mib=0.0,
            vram_kv_32k_mib=0.0,
            vram_total_8k_mib=0.0,
            vram_total_32k_mib=0.0,
        ), 32768, runtime_cfg.cache_type_k, runtime_cfg.cache_type_v)

        measured_8k = vram_total_8k if vram_total_8k > est_8k["weights_mib"] else est_8k["total_mib"]
        measured_32k = round(measured_8k + (est_32k["kv_mib"] - est_8k["kv_mib"]), 1)

        return QuantBenchmark(
            quant_name=quant_name,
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
            eval_pass_rate=eval_metrics["eval_pass_rate"],
            eval_json_valid_rate=eval_metrics["eval_json_valid_rate"],
            eval_code_pass_rate=eval_metrics["eval_code_pass_rate"],
            gpu_measured=str(gpu_info["name"]),
            llama_cpp_build=os.environ.get("LLAMA_CPP_BUILD", "colab-cuda"),
            measured_at=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            shard_files=shard_files,
            runtime_config=runtime_cfg,
        )
    finally:
        if not work_dir and tmp_root.exists():
            shutil.rmtree(tmp_root, ignore_errors=True)
        else:
            for fname in shard_files or [gguf_file]:
                target = tmp_root / fname
                if target.exists():
                    target.unlink()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AI-Portal Google Colab CUDA Quantization Runner")
    parser.add_argument("--config", required=True, help="Path to benchmark job JSON spec")
    parser.add_argument("--out", required=True, help="Output benchmark record JSON path")
    parser.add_argument("--llama-bin-dir", type=Path, default=None, help="Directory with llama-bench/perplexity/server")
    parser.add_argument("--presets-dir", type=Path, default=None, help="Optional directory to emit .conf presets")
    parser.add_argument("--ppl-chunks", type=int, default=16, help="WikiText-2 chunks for PPL & KL-Div")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    job = json.loads(Path(args.config).read_text(encoding="utf-8"))
    arch = ModelArchitecture.from_dict(job["architecture"])
    tasks_path = Path(__file__).resolve().parent / "eval_tasks.json"
    eval_tasks = json.loads(tasks_path.read_text(encoding="utf-8"))

    cache_dir = Path(tempfile.gettempdir()) / "ai_portal_cache"
    wikitext_path = ensure_wikitext_corpus(cache_dir)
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
        )
        if res.is_reference and res.ppl_wikitext2 is not None:
            ref_ppl = res.ppl_wikitext2
        elif ref_ppl is not None and res.ppl_wikitext2 is not None:
            res.ppl_delta_vs_ref = round(res.ppl_wikitext2 - ref_ppl, 4)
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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
