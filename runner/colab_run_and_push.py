"""Google Colab one-shot benchmark runner & HTTP publisher for AI-Portal.

Supports NVIDIA T4 (16GB, sm_75), L4 (24GB, sm_89), A100 (40/80GB, sm_80),
and H100 (80GB, sm_90). Builds CUDA llama.cpp tuned for the active GPU if needed,
benchmarks GGUF quants + runs the 24-task Vals Multi-Domain Index (executable
Python/SQLite, math, reasoning, Spanish/English writing constraints, technical
knowledge, and strict JSON/agentic extraction), computes "Puntaje General", and
pushes the schema-validated JSON payload to AI-Portal HTTP server.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import select
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from typing import Any

from .colab_quant_bench import (
    KNOWN_BPW,
    detect_colab_hardware_profile,
    detect_nvidia_gpu,
    diff_pending_eval_tasks,
    ensure_wikitext_corpus,
    fetch_hf_release_date,
    infer_quant_name,
    measure_quant_cuda,
    run_eval_suite,
    submit_benchmark_record,
)
from .presets_export import build_adapted_runtime_config, render_aicli_conf
from .tui import StickyBenchmarkHUD
from .schema import (
    DOMAIN_WEIGHTS,
    ModelArchitecture,
    ModelBenchmarkRecord,
    QuantBenchmark,
    RuntimeConfig,
    compute_intelligence_index,
    compute_overall_score,
    estimate_vram_breakdown,
    infer_quantizer,
    slugify,
)

DEFAULT_PORTAL_URL = "https://ai-portal.prismabitetesting.xyz"

GPU_PROFILES: list[tuple[str, dict[str, Any]]] = [
    ("H100", {"cuda_arch": "90", "tier": "H100 80GB", "flash_attn": "on", "default_ctx": 16384}),
    ("A100", {"cuda_arch": "80", "tier": "A100 40/80GB", "flash_attn": "on", "default_ctx": 16384}),
    ("L4", {"cuda_arch": "89", "tier": "L4 24GB", "flash_attn": "on", "default_ctx": 8192}),
    ("T4", {"cuda_arch": "75", "tier": "T4 16GB", "flash_attn": "on", "default_ctx": 8192}),
]


def detect_colab_cuda_profile() -> dict[str, Any]:
    """Detect active Colab/Linux NVIDIA GPU and optimal CUDA arch settings."""
    gpu = detect_nvidia_gpu()
    name_upper = str(gpu.get("name", "")).upper()
    vram_mib = float(gpu.get("vram_total_mib", 0.0))
    for key, profile in GPU_PROFILES:
        if key in name_upper:
            return {**gpu, **profile}
    # Fallback by VRAM heuristic
    arch = "89" if vram_mib >= 22000 else "75"
    return {
        **gpu,
        "cuda_arch": arch,
        "tier": f"{gpu.get('name', 'CUDA GPU')}",
        "flash_attn": "on",
        "default_ctx": 8192,
    }


def _download_prebuilt_cuda_release(
    prebuilt_root: Path,
    *,
    github_repo: str = "ggml-org/llama.cpp",
    asset_suffix: str = "ubuntu-cuda-12.8-x64.tar.gz",
    fallback_suffix: str = "",
) -> tuple[Path, list[str]] | None:
    """Download & verify prebuilt CUDA llama.cpp release binaries from github_repo."""
    import urllib.request

    required = ["llama-bench", "llama-perplexity", "llama-server"]
    existing_bench = next(prebuilt_root.rglob("llama-bench"), None) if prebuilt_root.exists() else None
    if existing_bench is not None:
        cand_dir = existing_bench.parent
        if all((cand_dir / b).exists() for b in required):
            lib_dirs = sorted({str(p.parent) for p in prebuilt_root.rglob("*.so*")} | {str(cand_dir)})
            return cand_dir, lib_dirs

    suffix_candidates = [s for s in (asset_suffix, fallback_suffix) if s]
    try:
        req = urllib.request.Request(
            f"https://api.github.com/repos/{github_repo.strip('/')}/releases?per_page=10",
            headers={"User-Agent": "ai-portal-colab-runner/1.0"},
        )
        with urllib.request.urlopen(req, timeout=15) as r:
            releases = json.loads(r.read().decode("utf-8"))

        tar_urls: list[str] = []
        matched_suffix = asset_suffix
        for suffix in suffix_candidates:
            for rel in releases:
                assets = rel.get("assets", [])
                llama_asset = next(
                    (a["browser_download_url"] for a in assets if a["name"].startswith("llama-") and suffix in a["name"]),
                    None,
                )
                cudart_asset = next(
                    (a["browser_download_url"] for a in assets if a["name"].startswith("cudart-llama-") and suffix in a["name"]),
                    None,
                )
                if llama_asset:
                    if cudart_asset:
                        tar_urls.append(cudart_asset)
                    tar_urls.append(llama_asset)
                    matched_suffix = suffix
                    break
            if tar_urls:
                break
        if not tar_urls:
            return None

        prebuilt_root.mkdir(parents=True, exist_ok=True)
        for url in tar_urls:
            tgz = prebuilt_root / url.rsplit("/", 1)[-1]
            print(f"[AI-Portal Colab] Downloading prebuilt binary ({github_repo}): {tgz.name} ...", flush=True)
            urllib.request.urlretrieve(url, tgz)
            subprocess.run(["tar", "-xzf", str(tgz), "-C", str(prebuilt_root)], check=True)
            tgz.unlink(missing_ok=True)

        bench_hit = next(prebuilt_root.rglob("llama-bench"), None)
        if bench_hit is not None:
            cand_dir = bench_hit.parent
            if all((cand_dir / b).exists() for b in required):
                lib_dirs = sorted({str(p.parent) for p in prebuilt_root.rglob("*.so*")} | {str(cand_dir)})
                env = {**os.environ, "LD_LIBRARY_PATH": ":".join([*lib_dirs, os.environ.get("LD_LIBRARY_PATH", "")])}
                probe = subprocess.run([str(cand_dir / "llama-bench"), "--list-devices"], capture_output=True, text=True, env=env, timeout=15)
                out_txt = (probe.stdout or "") + (probe.stderr or "")
                if probe.returncode == 0 and "CUDA" in out_txt.upper():
                    print(f"[AI-Portal Colab] Prebuilt CUDA ({github_repo} / {matched_suffix}) verified and ready!", flush=True)
                    return cand_dir, lib_dirs
                print(f"[AI-Portal Colab] Prebuilt binary probe failed (rc={probe.returncode}): {out_txt[-260:]}")
    except Exception as exc:
        print(f"[AI-Portal Colab] Prebuilt CUDA probe for {github_repo} skipped ({exc}); falling back to source build...")

    shutil.rmtree(prebuilt_root, ignore_errors=True)
    return None


def _try_download_prebuilt_cuda(llama_dir: Path) -> Path | None:
    """Attempt fast 15-second download of official llama.cpp CUDA 12.8 Ubuntu binaries."""
    prebuilt_root = llama_dir.parent / f"{llama_dir.name}_prebuilt"
    res = _download_prebuilt_cuda_release(
        prebuilt_root,
        github_repo="ggml-org/llama.cpp",
        asset_suffix="ubuntu-cuda-12.8-x64.tar.gz",
    )
    if res is None:
        return None
    cand_dir, lib_dirs = res
    os.environ["LD_LIBRARY_PATH"] = ":".join([*lib_dirs, os.environ.get("LD_LIBRARY_PATH", "")])
    os.environ["LLAMA_CPP_BUILD"] = "prebuilt-cuda-12.8"
    return cand_dir


def ensure_fork_llama_cpp_cuda(
    base_llama_dir: Path,
    cuda_arch: str,
    *,
    fork_repo: str,
    asset_suffix: str = "bin-linux-cuda-12.8-x64.tar.gz",
    fallback_suffix: str = "bin-linux-cuda-12.4-x64.tar.gz",
) -> tuple[Path, list[str]]:
    """Provide CUDA binaries from a custom llama.cpp fork (e.g. PrismML-Eng/llama.cpp for PTQ1_0)."""
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", fork_repo.strip("/"))
    prebuilt_root = base_llama_dir.parent / f"{base_llama_dir.name}_fork_prebuilt_{slug}"
    res = _download_prebuilt_cuda_release(
        prebuilt_root,
        github_repo=fork_repo,
        asset_suffix=asset_suffix,
        fallback_suffix=fallback_suffix,
    )
    if res is not None:
        return res

    fork_dir = base_llama_dir.parent / f"{base_llama_dir.name}_fork_{slug}"
    bin_dir = fork_dir / "build" / "bin"
    required = ["llama-bench", "llama-perplexity", "llama-server"]
    if all((bin_dir / b).exists() for b in required):
        return bin_dir, [str(bin_dir)]

    if not (fork_dir / "CMakeLists.txt").exists():
        if fork_dir.exists():
            shutil.rmtree(fork_dir, ignore_errors=True)
        subprocess.run(
            ["git", "clone", "--depth", "1", f"https://github.com/{fork_repo.strip('/')}", str(fork_dir)],
            check=True,
        )
    return _build_llama_cpp_cuda_from_source(fork_dir, cuda_arch, build_shared=False), [str(bin_dir)]


def _build_llama_cpp_cuda_from_source(
    llama_dir: Path,
    cuda_arch: str,
    *,
    build_shared: bool = True,
) -> Path:
    """Configure and build CUDA llama-bench/perplexity/server from llama_dir."""
    required = ["llama-bench", "llama-perplexity", "llama-server"]
    build_dir = llama_dir / "build"
    cmake_args = [
        "cmake",
        "-S",
        str(llama_dir),
        "-B",
        str(build_dir),
        "-DGGML_CUDA=ON",
        "-DLLAMA_CURL=OFF",
        "-DLLAMA_BUILD_TESTS=OFF",
        f"-DCMAKE_CUDA_ARCHITECTURES={cuda_arch or '80'}",
        "-DCMAKE_BUILD_TYPE=Release",
    ]
    if not build_shared:
        cmake_args.append("-DBUILD_SHARED_LIBS=OFF")
    subprocess.run(cmake_args, check=True)
    nproc = str(os.cpu_count() or 4)
    subprocess.run(
        [
            "cmake",
            "--build",
            str(build_dir),
            "--config",
            "Release",
            "--target",
            *required,
            "-j",
            nproc,
        ],
        check=True,
    )
    return build_dir / "bin"


def ensure_llama_cpp_cuda(llama_dir: Path, cuda_arch: str) -> Path:
    """Provide CUDA llama-bench/perplexity/server (fast prebuilt download with cmake fallback)."""
    bin_dir = llama_dir / "build" / "bin"
    required = ["llama-bench", "llama-perplexity", "llama-server"]
    if all((bin_dir / b).exists() for b in required):
        return bin_dir

    prebuilt_dir = _try_download_prebuilt_cuda(llama_dir)
    if prebuilt_dir is not None:
        return prebuilt_dir

    if not (llama_dir / "CMakeLists.txt").exists():
        if llama_dir.exists():
            shutil.rmtree(llama_dir, ignore_errors=True)
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp", str(llama_dir)],
            check=True,
        )

    return _build_llama_cpp_cuda_from_source(llama_dir, cuda_arch, build_shared=True)


def ensure_patched_llama_cpp_cuda(
    base_llama_dir: Path,
    cuda_arch: str,
    *,
    patch_repo: str,
    patch_file: str,
    commit: str = "",
) -> Path:
    """Clone/patch/build a custom static CUDA llama.cpp (e.g. LoopRes R=2 for Sabi-Noema-1.5)."""
    tag = (commit[:9] if commit else "head").replace("/", "_")
    patched_dir = base_llama_dir.parent / f"{base_llama_dir.name}_patch_{tag}"
    bin_dir = patched_dir / "build" / "bin"
    required = ["llama-bench", "llama-perplexity", "llama-server"]
    if all((bin_dir / b).exists() for b in required):
        return bin_dir

    print(f"[AI-Portal Colab] Building patched llama.cpp ({patch_repo}/{patch_file} @ {commit or 'HEAD'}) ...", flush=True)
    if not (patched_dir / ".git").exists():
        if patched_dir.exists():
            shutil.rmtree(patched_dir, ignore_errors=True)
        fetched_shallow = False
        if commit and len(commit) == 40:
            try:
                patched_dir.mkdir(parents=True, exist_ok=True)
                subprocess.run(["git", "init", str(patched_dir)], check=True)
                subprocess.run(["git", "-C", str(patched_dir), "remote", "add", "origin", "https://github.com/ggml-org/llama.cpp"], check=True)
                subprocess.run(["git", "-C", str(patched_dir), "fetch", "--depth", "1", "origin", commit], check=True)
                subprocess.run(["git", "-C", str(patched_dir), "checkout", "FETCH_HEAD"], check=True)
                fetched_shallow = True
            except Exception:
                shutil.rmtree(patched_dir, ignore_errors=True)
        if not fetched_shallow:
            subprocess.run(
                ["git", "clone", "https://github.com/ggml-org/llama.cpp", str(patched_dir)],
                check=True,
            )
            if commit:
                subprocess.run(["git", "-C", str(patched_dir), "checkout", commit], check=True)
    elif commit:
        subprocess.run(["git", "-C", str(patched_dir), "checkout", commit], check=True)

    patch_url = f"https://huggingface.co/{patch_repo.strip('/')}/raw/main/{patch_file.lstrip('/')}"
    local_patch = patched_dir / Path(patch_file).name
    req = urllib.request.Request(patch_url, headers={"User-Agent": "ai-portal-colab-runner/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        local_patch.write_bytes(resp.read())

    already = subprocess.run(
        ["git", "-C", str(patched_dir), "apply", "--reverse", "--check", str(local_patch)],
        capture_output=True,
    )
    if already.returncode != 0:
        subprocess.run(["git", "-C", str(patched_dir), "apply", "--check", str(local_patch)], check=True)
        subprocess.run(["git", "-C", str(patched_dir), "apply", str(local_patch)], check=True)
    else:
        print(f"[AI-Portal Colab] Patch {local_patch.name} already applied cleanly.", flush=True)

    return _build_llama_cpp_cuda_from_source(patched_dir, cuda_arch, build_shared=False)


def build_job_spec_from_args(args: argparse.Namespace, gpu_profile: dict[str, Any]) -> dict[str, Any]:
    """Construct or load a job specification dict from CLI flags or --config."""
    if args.config:
        return json.loads(Path(args.config).read_text(encoding="utf-8"))

    if not args.hf_repo or not args.quants:
        raise SystemExit("Pass either --config <job.json> OR (--hf-repo <repo> and --quants <file1.gguf ...>)")

    name = args.name or args.hf_repo.split("/")[-1].replace("-GGUF", "").replace("-", " ")
    slug = slugify(args.slug or name)
    quant_specs = [
        {
            "gguf_file": q,
            "is_reference": (
                idx == 0
                and any(tok in q.upper() for tok in ("F16", "BF16", "F32", "Q8_0", "Q8_K"))
            ),
        }
        for idx, q in enumerate(args.quants)
    ]
    return {
        "slug": slug,
        "name": name,
        "creator": args.creator,
        "hf_base_repo": args.hf_base_repo or args.hf_repo.replace("-GGUF", ""),
        "hf_gguf_repo": args.hf_repo,
        "description": args.description or f"Benchmark CUDA automatizado en {gpu_profile['name']}.",
        "tags": args.tags or ["colab", "cuda", f"{args.params_b:g}b"],
        "architecture": {
            "params_b": args.params_b,
            "active_params_b": args.active_params_b or args.params_b,
            "is_moe": bool(args.active_params_b and args.active_params_b < args.params_b),
            "num_layers": args.num_layers,
            "num_kv_heads": args.num_kv_heads,
            "head_dim": args.head_dim,
            "context_limit": args.context_limit,
            "license": args.license,
            "family": args.family,
            "supports_thinking": args.supports_thinking,
        },
        "default_runtime_config": {
            "ngl": 99,
            "ctx_size": gpu_profile.get("default_ctx", 8192),
            "batch_size": 2048,
            "ubatch_size": 512,
            "cache_type_k": "q8_0",
            "cache_type_v": "q8_0",
            "flash_attn": gpu_profile.get("flash_attn", "on"),
            "reasoning": "off",
            "max_tokens": -1,
            "temperature": 0.6,
            "top_p": 0.95,
            "top_k": 20,
            "min_p": 0.0,
            "presence_penalty": 1.5 if (args.supports_thinking and "qwen" in args.family.lower()) else 0.4,
        },
        "quants": quant_specs,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run AI-Portal Vals & Quant Benchmarks on Colab (T4/L4/A100/H100) and push to Homelab HTTP server"
    )
    parser.add_argument("--config", help="Optional JSON benchmark job spec (1 model)")
    parser.add_argument(
        "--queue",
        "--batch",
        dest="queue",
        help="Optional JSON array or {models: [...]} queue file to run multiple models sequentially",
    )
    parser.add_argument(
        "--only-slug",
        nargs="*",
        default=[],
        help="Optional slug filter when using --queue (run only the matching model slugs)",
    )
    parser.add_argument("--hf-repo", help="Hugging Face GGUF repository (e.g. unsloth/Qwen3.5-9B-GGUF)")
    parser.add_argument("--hf-base-repo", help="Optional upstream HF base model repo")
    parser.add_argument("--quants", nargs="+", help="GGUF filenames to benchmark (first acts as reference if is_reference unset)")
    parser.add_argument("--name", help="Display model name")
    parser.add_argument("--slug", help="Model slug")
    parser.add_argument("--creator", default="Community", help="Model creator")
    parser.add_argument("--family", default="Qwen", help="Model family")
    parser.add_argument("--license", default="Apache-2.0", help="Model license")
    parser.add_argument("--description", default="", help="Short description")
    parser.add_argument("--tags", nargs="*", help="Tags list")
    parser.add_argument("--params-b", type=float, default=8.0, help="Total params (B)")
    parser.add_argument("--active-params-b", type=float, default=None, help="Active params for MoE (B)")
    parser.add_argument("--num-layers", type=int, default=32)
    parser.add_argument("--num-kv-heads", type=int, default=8)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--context-limit", type=int, default=32768)
    parser.add_argument("--release-date", default="", help="Base model release date YYYY-MM-DD (auto-fetched from HF if omitted)")
    parser.add_argument("--quantizer", default="", help="Override quantizer org (e.g. unsloth, bartowski, upstream)")
    parser.add_argument("--supports-thinking", action="store_true")
    parser.add_argument("--no-stream", action="store_true", help="Disable live token-by-token streaming output")
    parser.add_argument(
        "--tui-mode",
        choices=["auto", "notebook", "tty", "plain"],
        default="auto",
        help="Sticky HUD mode (auto uses pinned HTML HUD in Colab %run / VT100 in TTY)",
    )
    parser.add_argument("--full-stream", action="store_true", help="Also tee every raw token to stdout in notebook mode")

    parser.add_argument("--llama-dir", type=Path, default=Path("/content/llama.cpp"), help="llama.cpp source/build root")
    parser.add_argument("--llama-bin-dir", type=Path, default=None, help="Existing llama.cpp binary folder")
    parser.add_argument("--setup-llama", action="store_true", help="Clone/build CUDA llama.cpp targeting detected GPU arch")
    parser.add_argument("--ppl-chunks", type=int, default=8, help="WikiText-2 chunks for PPL & KL-Div (0 = skip PPL/KL)")
    parser.add_argument("--out", type=Path, default=Path("output_benchmark.json"), help="Output JSON path")
    parser.add_argument("--presets-dir", type=Path, default=Path("output_presets"), help="Output .conf directory")
    parser.add_argument(
        "--server-url",
        default=os.environ.get("AI_PORTAL_URL", DEFAULT_PORTAL_URL),
        help=f"AI-Portal HTTP endpoint (default: {DEFAULT_PORTAL_URL})",
    )
    parser.add_argument(
        "--api-key",
        default=os.environ.get("AI_PORTAL_INGEST_KEY", ""),
        help="Optional Bearer/X-API-Key token for AI-Portal ingest",
    )
    parser.add_argument("--no-push", action="store_true", help="Skip HTTP POST even when --server-url is set")
    parser.add_argument("--reset-portal", action="store_true", help="Reset all benchmarks on --server-url before starting (or alone)")
    parser.add_argument(
        "--on-exists",
        choices=["ask", "skip", "resume", "overwrite"],
        default="ask",
        help="What to do if model already exists on --server-url (default: wait 15s confirmation, else skip; 'resume' skips 42/42 models immediately and resumes partial ones)",
    )
    parser.add_argument("--force", action="store_true", help="Shortcut for --on-exists overwrite")
    parser.add_argument("--confirm-timeout", type=int, default=15, help="Seconds to wait to confirm re-run (default: 15)")
    parser.add_argument(
        "--rerun-task",
        nargs="*",
        default=[],
        help="Force re-execution of specific task IDs (e.g. code-arena-snake-html-25) while keeping all other saved tasks",
    )
    parser.add_argument(
        "--skip-oversized",
        action="store_true",
        help="Auto-skip models in a queue that exceed active GPU VRAM before downloading GGUF files",
    )
    parser.add_argument(
        "--unassign-colab",
        "--shutdown-colab",
        action="store_true",
        help="Disconnect and terminate the Google Colab runtime automatically after finishing the queue",
    )
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if raw_argv and raw_argv[0] == "--":
        raw_argv = raw_argv[1:]
    return parser.parse_args(raw_argv)


def check_existing_benchmark_on_portal(server_url: str, slug: str, timeout: int = 6) -> dict[str, Any] | None:
    """Query AI-Portal GET /api/benchmarks/<slug>; return record dict if exists, else None."""
    if not server_url or not slug:
        return None
    url = f"{server_url.rstrip('/')}/api/benchmarks/{slug}"
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "ai-portal-colab-runner/1.0",
            "Accept": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status == 200:
                data = json.loads(resp.read().decode("utf-8"))
                return data if isinstance(data, dict) else None
    except urllib.error.HTTPError as exc:
        exc.close()
        return None
    except Exception:
        return None
    return None


def find_matching_variants(existing: dict[str, Any], job: dict[str, Any], quantizer_override: str = "") -> list[str]:
    """Return human-readable labels for target quants that already exist on the server."""
    existing_keys: set[tuple[str, str]] = set()
    for eq in existing.get("quants", []) or []:
        q_name = str(eq.get("quant_name", ""))
        q_qzr = str(eq.get("quantizer") or infer_quantizer(str(eq.get("hf_repo", "")), str(eq.get("gguf_file", ""))))
        existing_keys.add((q_name.lower(), q_qzr.lower()))

    matches: list[str] = []
    default_repo = str(job.get("hf_gguf_repo", ""))
    for q in job.get("quants", []):
        gfile = str(q.get("gguf_file", ""))
        qn = infer_quant_name(gfile)
        qq = quantizer_override or str(q.get("quantizer") or infer_quantizer(str(q.get("hf_repo", default_repo)), gfile))
        if (qn.lower(), qq.lower()) in existing_keys:
            matches.append(f"{qn} ({qq})")
    return matches


def _can_read_timed_tty_stdin() -> bool:
    """Return True only when running on a real interactive POSIX TTY (never Colab/ipykernel ZMQ stdin)."""
    if "ipykernel" in sys.modules or "google.colab" in sys.modules or sys.platform == "win32":
        return False
    stdin_obj = getattr(sys, "stdin", None)
    if stdin_obj is None:
        return False
    stdin_mod = getattr(type(stdin_obj), "__module__", "")
    if stdin_mod.startswith(("ipykernel", "google.colab", "jupyter")):
        return False
    try:
        return bool(stdin_obj.isatty())
    except Exception:
        return False


def prompt_existing_benchmark(
    *,
    slug: str,
    existing: dict[str, Any],
    matches: list[str],
    wait_seconds: int = 15,
    on_exists: str = "ask",
    input_fn: Any = None,
) -> str:
    """Wait up to wait_seconds for confirmation to repeat an already-uploaded benchmark.

    Returns 'run' (repeat), 'skip' (skip to next model), or 'cancel' (abort whole queue).
    """
    if on_exists == "overwrite":
        return "run"
    if on_exists in ("skip", "resume"):
        print(f"[SKIP] '{slug}' ya está completo en AI-Portal; saltando al siguiente modelo.", flush=True)
        return "skip"

    existing_labels = [
        f"{eq.get('quant_name')} ({eq.get('quantizer') or 'upstream'})"
        for eq in (existing.get("quants") or [])
    ]
    print(f"\n⚠️  El benchmark para '{slug}' YA existe en el servidor:", flush=True)
    print(f"    Actualizado: {existing.get('updated_at', 'N/A')} | Fuente: {existing.get('measurement_source', 'N/A')}", flush=True)
    print(f"    Quants cargadas: {', '.join(existing_labels) or 'ninguna'}", flush=True)
    if matches:
        print(f"    Coincidencias exactas: {', '.join(matches)}", flush=True)

    wait_s = max(0, int(wait_seconds))
    raw = ""
    if input_fn is not None:
        print(
            f"⏳ Esperando {wait_s}s para confirmar si deseas repetirlo:\n"
            f"   [s = repetir benchmark | n / Enter = saltar al próximo | c = cancelar proceso]",
            flush=True,
        )
        raw = str(input_fn("Opción [s/n/c]: ")).strip().lower()
    elif _can_read_timed_tty_stdin():
        print(
            f"⏳ Esperando {wait_s}s para confirmar si deseas repetirlo:\n"
            f"   [s = repetir benchmark | n / Enter = saltar al próximo | c = cancelar proceso]",
            flush=True,
        )
        sys.stdout.write(f"Confirmar en {wait_s}s [s/n/c] (auto-salta): ")
        sys.stdout.flush()
        ready, _, _ = select.select([sys.stdin], [], [], wait_s)
        if not ready:
            print(f"\n⏱  Pasaron {wait_s}s sin confirmación — saltando '{slug}' y pasando al siguiente.", flush=True)
            return "skip"
        line = sys.stdin.readline()
        if line == "":
            print(f"\n⏭  Sin entrada — saltando '{slug}' y continuando con el siguiente modelo.", flush=True)
            return "skip"
        raw = line.strip().lower()
    else:
        # In Colab/Jupyter (ipykernel ZMQ input), calling input() blocks forever because SIGALRM cannot abort it.
        # Count down cleanly without calling input() and auto-skip (--force to force re-run).
        print(
            f"⏳ '{slug}' ya está 42/42 completo. Auto-saltando al siguiente en {wait_s}s "
            "(usa --force para repetir; detén la celda para cancelar)...",
            flush=True,
        )
        remaining = wait_s
        while remaining > 0:
            step = min(5, remaining)
            print(f"   Saltando '{slug}' en {remaining}s...", flush=True)
            time.sleep(step)
            remaining -= step
        print(f"⏭  Saltando '{slug}' automáticamente y continuando con el siguiente modelo.", flush=True)
        return "skip"

    if raw in ("s", "si", "sí", "y", "yes", "r", "repeat"):
        print(f"🔄 Confirmado: re-ejecutando benchmark de '{slug}'.")
        return "run"
    if raw in ("c", "cancel", "cancelar", "q", "quit", "exit"):
        print("🛑 Proceso cancelado por el usuario.")
        return "cancel"
    print(f"⏭  Saltando '{slug}' y continuando con el siguiente modelo.")
    return "skip"


def inspect_job_resume_plan(
    existing: dict[str, Any] | None,
    job: dict[str, Any],
    eval_tasks: list[dict[str, Any]],
    *,
    quantizer_override: str = "",
    include_vending_sim: bool = True,
    rerun_task_ids: set[str] | list[str] | None = None,
) -> dict[str, Any]:
    """Compare all queued quants against server record to decide skip vs task-level resume."""
    existing_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for eq in (existing or {}).get("quants") or []:
        qn = str(eq.get("quant_name", "")).lower()
        qq = str(eq.get("quantizer") or infer_quantizer(str(eq.get("hf_repo", "")), str(eq.get("gguf_file", "")))).lower()
        if qn:
            existing_by_key[(qn, qq)] = eq

    per_quant: dict[tuple[str, str], dict[str, Any]] = {}
    default_repo = str(job.get("hf_gguf_repo", ""))
    for q in job.get("quants", []):
        gfile = str(q.get("gguf_file", ""))
        repo = str(q.get("hf_repo", default_repo))
        qn = infer_quant_name(gfile).lower()
        qq = (quantizer_override or str(q.get("quantizer") or infer_quantizer(repo, gfile))).lower()
        eq = existing_by_key.get((qn, qq))
        diff = diff_pending_eval_tasks(
            eval_tasks,
            (eq or {}).get("eval_tasks_detail") or [],
            include_vending_sim=include_vending_sim,
            rerun_task_ids=rerun_task_ids,
        )
        has_baseline = bool(
            eq
            and float(eq.get("pp512_tps", 0) or 0) > 0
            and float(eq.get("tg128_tps", 0) or 0) > 0
            and float(eq.get("vram_total_8k_mib", 0) or 0) > 0
        )
        is_complete = bool(eq is not None and has_baseline and not diff["pending_tasks"] and not diff["need_vending_sim"])
        per_quant[(qn, qq)] = {
            "existing_q": eq,
            "diff": diff,
            "has_baseline": has_baseline,
            "is_complete": is_complete,
        }

    all_complete = bool(existing is not None and per_quant and all(entry["is_complete"] for entry in per_quant.values()))
    return {
        "all_complete": all_complete,
        "any_incomplete": bool(existing is not None and not all_complete),
        "per_quant": per_quant,
    }


_HF_REPO_SIZES_CACHE: dict[str, dict[str, int]] = {}


def _fetch_hf_repo_file_sizes(repo: str, timeout: int = 5) -> dict[str, int]:
    """Fetch filename -> byte size mapping from Hugging Face API once per repo."""
    repo = repo.strip()
    if not repo:
        return {}
    if repo in _HF_REPO_SIZES_CACHE:
        return _HF_REPO_SIZES_CACHE[repo]
    url = f"https://huggingface.co/api/models/{repo}?blobs=true"
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "ai-portal-colab-runner/1.0", "Accept": "application/json"},
    )
    sizes: dict[str, int] = {}
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status == 200:
                data = json.loads(resp.read().decode("utf-8"))
                for sib in data.get("siblings") or []:
                    fn = str(sib.get("rfilename", ""))
                    sz = sib.get("size")
                    if fn and isinstance(sz, (int, float)) and sz > 0:
                        sizes[fn] = int(sz)
    except Exception:
        return {}
    _HF_REPO_SIZES_CACHE[repo] = sizes
    return sizes


def check_quant_fits_gpu_vram(
    arch: ModelArchitecture,
    rt: RuntimeConfig,
    *,
    hf_repo: str,
    gguf_file: str,
    shard_files: list[str] | None = None,
    gpu_vram_mib: float = 0.0,
) -> tuple[bool, dict[str, Any]]:
    """Pre-check whether a quant (+ draft model) fits within the active GPU's VRAM budget."""
    if gpu_vram_mib <= 0.0:
        return True, {"estimated_total_mib": 0.0, "estimated_weights_mib": 0.0, "gpu_vram_mib": gpu_vram_mib}

    target_files = [f for f in (shard_files or [gguf_file]) if f]
    repo_sizes = _fetch_hf_repo_file_sizes(hf_repo)
    total_bytes = sum(repo_sizes.get(f, 0) for f in target_files)
    have_exact_target = bool(target_files) and all(repo_sizes.get(f, 0) > 0 for f in target_files)

    if not have_exact_target:
        qname = infer_quant_name(gguf_file)
        bpw = KNOWN_BPW.get(qname, 4.85)
        est_main_gb = (arch.params_b * bpw / 8.0) * 1.07
    else:
        est_main_gb = total_bytes / (1024.0**3)

    est_draft_gb = 0.0
    if rt.draft_repo and rt.draft_file:
        dsizes = _fetch_hf_repo_file_sizes(rt.draft_repo)
        dbytes = dsizes.get(rt.draft_file, 0)
        est_draft_gb = (dbytes / (1024.0**3)) if dbytes > 0 else 0.5

    est_file_gb = round(est_main_gb + est_draft_gb, 2)
    dummy_q = QuantBenchmark(
        quant_name=infer_quant_name(gguf_file),
        gguf_file=gguf_file,
        hf_repo=hf_repo,
        bpw=KNOWN_BPW.get(infer_quant_name(gguf_file), 4.85),
        file_size_gb=est_file_gb,
        is_reference=False,
        pp512_tps=0.0,
        tg128_tps=0.0,
        ttft_ms=0.0,
        vram_weights_mib=0.0,
        vram_kv_8k_mib=0.0,
        vram_kv_32k_mib=0.0,
        vram_total_8k_mib=0.0,
        vram_total_32k_mib=0.0,
    )
    bd = estimate_vram_breakdown(
        arch,
        dummy_q,
        ctx_size=rt.ctx_size,
        cache_type_k=rt.cache_type_k,
        cache_type_v=rt.cache_type_v,
    )
    # If fit="on", llama.cpp spills KV/a few layers to host RAM safely as long as base weights ~fit GPU;
    # otherwise enforce full weights+KV+compute fit under 98% of GPU VRAM to prevent CUDA OOM.
    fits = (
        bd["weights_mib"] <= gpu_vram_mib * 1.02
        if rt.fit == "on"
        else bd["total_mib"] <= gpu_vram_mib * 0.98
    )
    return fits, {
        "file_size_gb": est_file_gb,
        "estimated_weights_mib": bd["weights_mib"],
        "estimated_total_mib": bd["total_mib"],
        "estimated_total_gb": bd["total_gb"],
        "gpu_vram_mib": gpu_vram_mib,
        "fit_mode": rt.fit,
    }


def _quant_lookup_key(job: dict[str, Any], q: dict[str, Any], quantizer_override: str = "") -> tuple[str, str]:
    gfile = str(q.get("gguf_file", ""))
    repo = str(q.get("hf_repo", job.get("hf_gguf_repo", "")))
    qn = infer_quant_name(gfile).lower()
    qq = (quantizer_override or str(q.get("quantizer") or infer_quantizer(repo, gfile))).lower()
    return (qn, qq)


def _run_single_job(
    job: dict[str, Any],
    *,
    args: argparse.Namespace,
    bin_dir: Path,
    eval_tasks: list[dict[str, Any]],
    wikitext_path: Path,
    cache_dir: Path,
    hud: StickyBenchmarkHUD | None = None,
    queue_pos: tuple[int, int] | None = None,
    gpu_label: str = "",
    gpu_vram_mib: float = 0.0,
    cuda_arch: str = "",
) -> tuple[str, Path | None]:
    slug = slugify(job["slug"])
    on_exists = "overwrite" if getattr(args, "force", False) else getattr(args, "on_exists", "ask")
    qzr_override = getattr(args, "quantizer", "") or ""
    out_path = (args.out.parent / f"{slug}.json") if args.queue else args.out

    existing: dict[str, Any] | None = None
    if not args.no_push and args.server_url:
        existing = check_existing_benchmark_on_portal(args.server_url, slug)

    rerun_ids = {str(x).strip() for x in (getattr(args, "rerun_task", None) or []) if str(x).strip()}
    plan = inspect_job_resume_plan(
        existing,
        job,
        eval_tasks,
        quantizer_override=qzr_override,
        rerun_task_ids=rerun_ids,
    )
    resume_mode = False
    if on_exists != "overwrite" and existing is not None:
        if plan["all_complete"]:
            matches = find_matching_variants(existing, job, quantizer_override=qzr_override)
            decision = prompt_existing_benchmark(
                slug=slug,
                existing=existing,
                matches=matches,
                wait_seconds=getattr(args, "confirm_timeout", 15),
                on_exists=on_exists,
            )
            if decision != "run":
                return decision, None
        elif on_exists == "skip":
            print(f"[SKIP] '{slug}' ya existe en AI-Portal (--on-exists skip); saltando al siguiente modelo.")
            return "skip", None
        else:
            resume_mode = True
            for q in job.get("quants", []):
                info = plan["per_quant"][_quant_lookup_key(job, q, qzr_override)]
                diff = info["diff"]
                pending_n = len(diff["pending_tasks"]) + (1 if diff["need_vending_sim"] else 0)
                print(
                    f"♻️  [RESUME] '{job['name']}' ({q['gguf_file']}): "
                    f"{diff['done_count']}/{diff['total_count']} pruebas ya guardadas en portal; "
                    f"faltan {pending_n} -> continuando automáticamente."
                )

    arch = ModelArchitecture.from_dict(job["architecture"])
    if not arch.release_date:
        arch.release_date = args.release_date or fetch_hf_release_date(job.get("hf_base_repo", ""))

    logits_file = cache_dir / f"{slug}_ref.logits"
    by_vid: dict[str, QuantBenchmark] = {}
    ref_ppl: float | None = None
    quant_specs = sorted(job["quants"], key=lambda q: not bool(q.get("is_reference", False)))
    first_push_for_quant = True

    def _save_and_push(q_snap: QuantBenchmark, *, is_final: bool = False) -> None:
        nonlocal first_push_for_quant, ref_ppl
        if q_snap.is_reference and q_snap.ppl_wikitext2 is not None:
            ref_ppl = q_snap.ppl_wikitext2
        elif ref_ppl is not None and q_snap.ppl_wikitext2 is not None:
            q_snap.ppl_delta_vs_ref = round(q_snap.ppl_wikitext2 - ref_ppl, 4)

        by_vid[q_snap.variant_id] = q_snap
        cur_record = ModelBenchmarkRecord(
            slug=slug,
            name=job["name"],
            creator=job.get("creator", "Community"),
            hf_base_repo=job["hf_base_repo"],
            hf_gguf_repo=job["hf_gguf_repo"],
            measurement_source="colab_cuda_verified",
            description=job.get("description", ""),
            architecture=arch,
            quants=list(by_vid.values()),
            tags=job.get("tags", []),
            updated_at=datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(cur_record.to_dict(), indent=2), encoding="utf-8")

        if args.presets_dir:
            args.presets_dir.mkdir(parents=True, exist_ok=True)
            adapted = build_adapted_runtime_config(cur_record, q_snap)
            conf_text = render_aicli_conf(cur_record, q_snap, adapted)
            (args.presets_dir / f"{q_snap.file_stem}.conf").write_text(conf_text, encoding="utf-8")

        if not args.no_push and args.server_url:
            use_merge = not (first_push_for_quant and not resume_mode)
            first_push_for_quant = False
            try:
                resp = submit_benchmark_record(
                    cur_record.to_dict(),
                    args.server_url,
                    args.api_key,
                    merge_tasks=use_merge,
                )
                done_n = len(q_snap.eval_tasks_detail)
                tot_n = len(eval_tasks) + 1
                lbl = "FINAL" if is_final else f"{done_n}/{tot_n} pruebas"
                if hud is not None:
                    hud.on_sync(f"Sync OK ({lbl})")
                print(
                    f"    [SYNC ↑] {slug} ({q_snap.quant_name}): {lbl} guardadas -> {resp.get('model_url', '')}",
                    flush=True,
                )
            except Exception as exc:
                print(f"    [WARN] Checkpoint HTTP falló ({exc}); se reintentará en la siguiente prueba.", flush=True)

    ran_any = False
    job_bin_dir: Path | None = None
    job_lib_dirs: list[str] = []
    try:
        for q in quant_specs:
            q_info = plan["per_quant"][_quant_lookup_key(job, q, qzr_override)] if resume_mode else None
            if q_info and q_info["is_complete"]:
                eq = QuantBenchmark.from_dict(q_info["existing_q"])
                if eq.is_reference and eq.ppl_wikitext2 is not None:
                    ref_ppl = eq.ppl_wikitext2
                by_vid[eq.variant_id] = eq
                tot_n = len(eval_tasks) + 1
                print(f"\n==> [{job['name']}] {q['gguf_file']}: ✅ {tot_n}/{tot_n} pruebas completas en portal — saltando.")
                continue

            first_push_for_quant = True
            rt = RuntimeConfig.from_dict(q.get("runtime_config", job.get("default_runtime_config", {})))
            if getattr(args, "skip_oversized", False) and gpu_vram_mib > 0.0:
                fits_gpu, vram_diag = check_quant_fits_gpu_vram(
                    arch,
                    rt,
                    hf_repo=q.get("hf_repo", job["hf_gguf_repo"]),
                    gguf_file=q["gguf_file"],
                    shard_files=q.get("shard_files", []),
                    gpu_vram_mib=gpu_vram_mib,
                )
                if not fits_gpu:
                    print(
                        f"⏭  [SKIP-VRAM] '{job['name']}' ({q['gguf_file']}): ~{vram_diag['estimated_total_gb']} GB "
                        f"(pesos {vram_diag['estimated_weights_mib']:.0f} MiB, fit={vram_diag['fit_mode']}) "
                        f"excede la GPU actual ({gpu_vram_mib:.0f} MiB) -> saltando sin descargar.",
                        flush=True,
                    )
                    continue
            ran_any = True
            if job_bin_dir is None:
                fork_cfg = job.get("llama_fork") if isinstance(job.get("llama_fork"), dict) else None
                patch_cfg = job.get("llama_patch") if isinstance(job.get("llama_patch"), dict) else None
                if fork_cfg and fork_cfg.get("repo"):
                    job_bin_dir, job_lib_dirs = ensure_fork_llama_cpp_cuda(
                        args.llama_dir,
                        cuda_arch or "80",
                        fork_repo=str(fork_cfg["repo"]),
                        asset_suffix=str(fork_cfg.get("asset_suffix", "bin-linux-cuda-12.8-x64.tar.gz")),
                        fallback_suffix=str(fork_cfg.get("fallback_asset_suffix", "bin-linux-cuda-12.4-x64.tar.gz")),
                    )
                elif patch_cfg and patch_cfg.get("repo") and patch_cfg.get("file"):
                    job_bin_dir = ensure_patched_llama_cpp_cuda(
                        args.llama_dir,
                        cuda_arch or "80",
                        patch_repo=str(patch_cfg["repo"]),
                        patch_file=str(patch_cfg["file"]),
                        commit=str(patch_cfg.get("commit", "")),
                    )
                else:
                    job_bin_dir = bin_dir
            if "A100" in gpu_label or "H100" in gpu_label:
                rt.batch_size = max(rt.batch_size, 4096)
                rt.ubatch_size = max(rt.ubatch_size, 1024)
            elif "L4" in gpu_label:
                rt.batch_size = max(rt.batch_size, 2048)
                rt.ubatch_size = max(rt.ubatch_size, 512)
            if rt.spec_type in ("", "none"):
                rt.spec_type = "ngram-cache"
                rt.mtp = "on"
            qzr_lbl = qzr_override or str(q.get("quantizer", "") or infer_quantizer(q.get("hf_repo", job["hf_gguf_repo"]), q["gguf_file"]))
            if hud is not None:
                eq_data = q_info["existing_q"] if q_info else None
                hud.start_model(
                    model_name=job["name"],
                    quant_label=f"{infer_quant_name(q['gguf_file'])} · {qzr_lbl}",
                    gpu_label=gpu_label,
                    queue_pos=queue_pos,
                    tg128_tps=float((eq_data or {}).get("tg128_tps", 0.0) or 0.0),
                    spec_mode=str((eq_data or {}).get("eval_speculative_mode") or rt.spec_type or "none"),
                    total_tasks=len(eval_tasks) + 1,
                    existing_tasks=list((eq_data or {}).get("eval_tasks_detail") or []),
                )
            print(f"\n==> [{job['name']}] Benchmarking {q['gguf_file']} ...")
            prev_ld = os.environ.get("LD_LIBRARY_PATH")
            if job_lib_dirs:
                os.environ["LD_LIBRARY_PATH"] = ":".join([*job_lib_dirs, prev_ld or ""])
            try:
                res = measure_quant_cuda(
                    arch=arch,
                    hf_repo=q.get("hf_repo", job["hf_gguf_repo"]),
                    gguf_file=q["gguf_file"],
                    shard_files=q.get("shard_files", []),
                    is_reference=bool(q.get("is_reference", False)),
                    llama_bin_dir=job_bin_dir,
                    wikitext_path=wikitext_path,
                    eval_tasks=eval_tasks,
                    logits_file=logits_file,
                    runtime_cfg=rt,
                    ppl_chunks=args.ppl_chunks,
                    quantizer=qzr_lbl,
                    stream_tokens=not args.no_stream,
                    artifacts_dir=args.presets_dir,
                    existing_quant_data=(q_info["existing_q"] if q_info else None),
                    on_checkpoint=(lambda snap: _save_and_push(snap, is_final=False)),
                    hud=hud,
                    rerun_task_ids=rerun_ids,
                )
            finally:
                if job_lib_dirs:
                    if prev_ld is None:
                        os.environ.pop("LD_LIBRARY_PATH", None)
                    else:
                        os.environ["LD_LIBRARY_PATH"] = prev_ld
            res.intelligence_index = compute_intelligence_index(res)
            res.overall_score = compute_overall_score(res)
            _save_and_push(res, is_final=True)
            print(
                f"    [OK] {res.quant_name} ({res.quantizer}): sin_MTP={res.tg128_tps:.1f} tok/s | "
                f"con_MTP({res.eval_speculative_mode})={res.avg_eval_tps or 0.0:.1f} tok/s | TTFT={res.ttft_ms:.0f}ms | "
                f"KL={res.kl_divergence} | Intel={res.intelligence_index} | General={res.overall_score} | "
                f"Tokens In/Out={res.total_input_tokens}/{res.total_output_tokens} (${res.simulated_cost_usd_1_5:.5f})"
            )
    finally:
        # Clean logits immediately after finishing all quants of this model so Colab disk never overflows
        if logits_file.exists():
            logits_file.unlink(missing_ok=True)

    if not ran_any and not by_vid:
        return "skip", None

    print(f"\nSaved record -> {out_path}")
    return "done", out_path


def ensure_node_available() -> None:
    """Install Node.js on Linux/Colab if missing so strict DOM & JS verification runs for Snake Arena."""
    if shutil.which("node"):
        return
    if sys.platform.startswith("linux") and shutil.which("apt-get"):
        print("[AI-Portal Colab] Node.js not found; installing nodejs for Strict DOM Snake verifier...")
        try:
            subprocess.run(["apt-get", "update", "-qq"], check=False, timeout=90)
            subprocess.run(["apt-get", "install", "-y", "-qq", "nodejs"], check=False, timeout=180)
        except Exception as exc:
            print(f"[WARN] Could not auto-install nodejs: {exc}")


def unassign_colab_runtime(delay_seconds: float = 3.0) -> bool:
    """Disconnect and release the active Google Colab runtime if available."""
    try:
        from google.colab import runtime as colab_runtime  # type: ignore[import-not-found]
    except ImportError:
        print("[AI-Portal Colab] --unassign-colab omitido: no estás en una sesión de Google Colab.", flush=True)
        return False
    wait_s = max(0.0, float(delay_seconds))
    print(
        f"\n[AI-Portal Colab] Proceso finalizado. Cerrando y liberando la sesión de Colab en {wait_s:.0f}s "
        "(para ahorrar créditos)...",
        flush=True,
    )
    if wait_s > 0:
        time.sleep(wait_s)
    try:
        colab_runtime.unassign()
        return True
    except Exception as exc:
        print(f"[WARN] No se pudo cerrar la sesión de Colab automáticamente: {exc}", flush=True)
        return False


def reset_portal_data(server_url: str, api_key: str = "") -> dict[str, Any]:
    """Call POST /api/benchmarks/reset?confirm=1 to clear all benchmarks on the server."""
    endpoint = f"{server_url.rstrip('/')}/api/benchmarks/reset?confirm=1"
    headers = {"Content-Type": "application/json", "User-Agent": "ai-portal-colab-runner/1.0"}
    if api_key.strip():
        headers["Authorization"] = f"Bearer {api_key.strip()}"
        headers["X-API-Key"] = api_key.strip()
    req = urllib.request.Request(endpoint, data=b'{"confirm": true}', headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_colab(
    *,
    queue: str = "",
    config: str = "",
    server_url: str = DEFAULT_PORTAL_URL,
    force: bool = False,
    full_stream: bool = False,
    tui_mode: str = "notebook",
    extra_args: list[str] | None = None,
) -> int:
    """Convenience Python entrypoint for Colab cells using sticky TUI HUD."""
    argv: list[str] = ["--tui-mode", tui_mode]
    if queue:
        argv.extend(["--queue", queue])
    if config:
        argv.extend(["--config", config])
    if server_url:
        argv.extend(["--server-url", server_url])
    if force:
        argv.append("--force")
    if full_stream:
        argv.append("--full-stream")
    if extra_args:
        argv.extend(extra_args)
    return main(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.reset_portal:
        if not args.server_url:
            raise SystemExit("--reset-portal requires --server-url")
        if not (args.force or args.on_exists == "overwrite"):
            ans = input(f"⚠️  ¿Borrar TODOS los datos actuales en {args.server_url}? [escribir 'si' para confirmar]: ").strip().lower()
            if ans not in ("s", "si", "sí", "y", "yes"):
                print("🛑 Reset cancelado.")
                return 0
        resp = reset_portal_data(args.server_url, args.api_key)
        print(f"[AI-Portal] Servidor limpiado: {json.dumps(resp)}")
        if not args.queue and not args.config and not args.hf_repo:
            return 0
    gpu_profile = detect_colab_cuda_profile()
    print(
        f"[AI-Portal Colab] GPU detected: {gpu_profile['name']} "
        f"({gpu_profile['vram_total_mib']:.0f} MiB VRAM, CUDA arch sm_{gpu_profile['cuda_arch']})"
    )
    vram_total_mib = float(gpu_profile.get("vram_total_mib", 0.0))
    if vram_total_mib <= 0.0:
        print(
            "\n❌ No se detectó GPU NVIDIA en esta sesión de Colab (Unknown GPU / 0 MiB VRAM).\n"
            "   Actívala primero en Colab:\n"
            "   Entorno de ejecución -> Cambiar tipo de entorno de ejecución -> GPU (T4 / L4 / A100 / H100)\n"
            "   Guarda, vuelve a ejecutar `!nvidia-smi` para confirmar la GPU y lanza la celda otra vez."
        )
        return 1

    unassign_on_exit = bool(getattr(args, "unassign_colab", False))
    interrupted = False
    hud: StickyBenchmarkHUD | None = None
    try:
        bin_dir = args.llama_bin_dir
        if bin_dir is None:
            if shutil.which("llama-bench") and shutil.which("llama-server"):
                bin_dir = Path(shutil.which("llama-bench")).parent  # type: ignore[arg-type]
            elif args.setup_llama or not (args.llama_dir / "build" / "bin" / "llama-bench").exists():
                bin_dir = ensure_llama_cpp_cuda(args.llama_dir, str(gpu_profile["cuda_arch"]))
            else:
                bin_dir = args.llama_dir / "build" / "bin"

        ensure_node_available()
        hw = detect_colab_hardware_profile()
        print(
            f"[AI-Portal Colab] Instance: {hw.environment} | Bandwidth: {hw.memory_bandwidth_gbps} GB/s | "
            f"RAM: {hw.system_ram_gb} GB"
        )
        tasks_path = Path(__file__).resolve().parent / "eval_tasks.json"
        eval_tasks = json.loads(tasks_path.read_text(encoding="utf-8"))

        cache_dir = Path("/tmp/ai_portal_cache")
        wikitext_path = ensure_wikitext_corpus(cache_dir) if args.ppl_chunks > 0 else (cache_dir / "wikitext-unused.txt")

        gpu_label = f"{gpu_profile['name']} · {hw.memory_bandwidth_gbps:.0f} GB/s"
        hud = StickyBenchmarkHUD(
            total_tasks=len(eval_tasks) + 1,
            stream_tokens=not args.no_stream,
            full_stdout_stream=True if args.full_stream else None,
            mode=args.tui_mode,
        )
        if args.queue:
            raw_q = json.loads(Path(args.queue).read_text(encoding="utf-8"))
            jobs = raw_q if isinstance(raw_q, list) else raw_q.get("models", [])
            only_slugs = {slugify(str(s)) for s in (getattr(args, "only_slug", None) or []) if str(s).strip()}
            if only_slugs:
                jobs = [j for j in jobs if slugify(str(j.get("slug", ""))) in only_slugs]
            if not jobs:
                raise SystemExit(f"Queue file {args.queue} contains no matching jobs")
            print(f"[AI-Portal Colab] Multi-model queue loaded: {len(jobs)} models")
            failures = 0
            for idx, job in enumerate(jobs, 1):
                print(f"\n==================== QUEUE [{idx}/{len(jobs)}]: {job.get('name', job.get('slug'))} ====================")
                try:
                    status, _ = _run_single_job(
                        job,
                        args=args,
                        bin_dir=bin_dir,
                        eval_tasks=eval_tasks,
                        wikitext_path=wikitext_path,
                        cache_dir=cache_dir,
                        hud=hud,
                        queue_pos=(idx, len(jobs)),
                        gpu_label=gpu_label,
                        gpu_vram_mib=vram_total_mib,
                        cuda_arch=str(gpu_profile.get("cuda_arch", "")),
                    )
                    if status == "cancel":
                        print("[AI-Portal Colab] Cola cancelada.")
                        return 0
                except Exception as exc:
                    failures += 1
                    print(f"[ERROR] Queue job {job.get('name')} failed: {exc}")
            return 1 if failures == len(jobs) else 0

        job = build_job_spec_from_args(args, gpu_profile)
        _run_single_job(
            job,
            args=args,
            bin_dir=bin_dir,
            eval_tasks=eval_tasks,
            wikitext_path=wikitext_path,
            cache_dir=cache_dir,
            hud=hud,
            queue_pos=(1, 1),
            gpu_label=gpu_label,
            gpu_vram_mib=vram_total_mib,
            cuda_arch=str(gpu_profile.get("cuda_arch", "")),
        )
        return 0
    except KeyboardInterrupt:
        interrupted = True
        print("\n[AI-Portal Colab] Interrumpido manualmente; no se cerrará la sesión de Colab.", flush=True)
        raise
    finally:
        if hud is not None:
            hud.close()
        if unassign_on_exit and not interrupted:
            unassign_colab_runtime()


if __name__ == "__main__":
    raise SystemExit(main())
