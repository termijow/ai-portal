"""Generate a ready-to-edit Colab job spec JSON for a new Hugging Face GGUF repository."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from runner.schema import slugify


def build_job_template(
    *,
    name: str,
    hf_base_repo: str,
    hf_gguf_repo: str,
    params_b: float,
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    context_limit: int,
    quants: list[str],
) -> dict:
    """Create a schema-aligned benchmark job config ready for colab_quant_bench.py."""
    prefix = hf_gguf_repo.split("/")[-1].removesuffix("-GGUF")
    return {
        "slug": slugify(name),
        "name": name,
        "creator": hf_base_repo.split("/")[0],
        "hf_base_repo": hf_base_repo,
        "hf_gguf_repo": hf_gguf_repo,
        "description": f"Benchmark CUDA de cuantizaciones GGUF para {name}.",
        "tags": [f"{int(round(params_b))}b", "gguf"],
        "architecture": {
            "params_b": params_b,
            "active_params_b": params_b,
            "is_moe": False,
            "num_layers": num_layers,
            "num_kv_heads": num_kv_heads,
            "head_dim": head_dim,
            "context_limit": context_limit,
            "license": "Apache-2.0",
            "family": hf_base_repo.split("/")[0],
            "supports_thinking": True,
        },
        "default_runtime_config": {
            "ngl": 99,
            "ctx_size": 8192,
            "batch_size": 2048,
            "ubatch_size": 512,
            "cache_type_k": "q8_0",
            "cache_type_v": "q8_0",
            "flash_attn": "on",
            "reasoning": "on",
            "thinking_level": "high",
            "max_tokens": 8192,
            "temperature": 0.6,
            "top_p": 0.95,
            "top_k": 20,
            "min_p": 0.0,
        },
        "quants": [
            {"gguf_file": f"{prefix}-{q}.gguf", "is_reference": idx == 0}
            for idx, q in enumerate(quants)
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate a Colab benchmark job spec template")
    parser.add_argument("--name", required=True)
    parser.add_argument("--hf-base-repo", required=True)
    parser.add_argument("--hf-gguf-repo", required=True)
    parser.add_argument("--params-b", type=float, required=True)
    parser.add_argument("--layers", type=int, default=36)
    parser.add_argument("--kv-heads", type=int, default=8)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--ctx", type=int, default=32768)
    parser.add_argument("--quants", nargs="+", default=["Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "IQ4_XS", "IQ3_M"])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    template = build_job_template(
        name=args.name,
        hf_base_repo=args.hf_base_repo,
        hf_gguf_repo=args.hf_gguf_repo,
        params_b=args.params_b,
        num_layers=args.layers,
        num_kv_heads=args.kv_heads,
        head_dim=args.head_dim,
        context_limit=args.ctx,
        quants=args.quants,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(template, indent=2), encoding="utf-8")
    print(f"Wrote Colab job spec template to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
