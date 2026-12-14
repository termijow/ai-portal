"""Canonical schema, validation, and VRAM/Pareto math for AI-Portal benchmarks."""

from __future__ import annotations

from dataclasses import dataclass, asdict, field
import json
import math
from pathlib import Path
import re
from typing import Any


VALID_MEASUREMENT_SOURCES = {"colab_cuda_verified", "local_verified", "seed_demo_calibrated"}
VALID_KV_TYPES = ("f16", "q8_0", "q5_0", "q4_0")
KV_BYTES_PER_ELEM: dict[str, float] = {
    "f16": 2.0,
    "bf16": 2.0,
    "q8_0": 1.0625,
    "q5_0": 0.6875,
    "q4_0": 0.5625,
}
VRAM_TIERS_GB = [4, 6, 8, 12, 16, 24, 48]
DOMAIN_WEIGHTS: dict[str, float] = {
    "code": 0.25,
    "math": 0.20,
    "reasoning": 0.20,
    "writing": 0.15,
    "knowledge": 0.10,
    "agentic": 0.10,
}
DOMAIN_LABELS_ES: dict[str, str] = {
    "code": "Código",
    "math": "Matemáticas",
    "reasoning": "Razonamiento",
    "writing": "Redacción",
    "knowledge": "Conocimiento",
    "agentic": "Agéntico JSON",
}


def slugify(text: str) -> str:
    """Return a URL-safe lowercase slug."""
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "-", text.strip().lower())
    return cleaned.strip("-.")


@dataclass
class ModelArchitecture:
    """Transformer architecture parameters needed for exact KV-cache & VRAM math."""

    params_b: float
    active_params_b: float
    is_moe: bool
    num_layers: int
    num_kv_heads: int
    head_dim: int
    context_limit: int
    license: str
    family: str
    architecture_type: str = "dense"
    supports_thinking: bool = False
    supports_mtp: bool = False
    mmproj_file: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ModelArchitecture":
        return cls(
            params_b=float(data["params_b"]),
            active_params_b=float(data.get("active_params_b", data["params_b"])),
            is_moe=bool(data.get("is_moe", False)),
            num_layers=int(data["num_layers"]),
            num_kv_heads=int(data["num_kv_heads"]),
            head_dim=int(data["head_dim"]),
            context_limit=int(data["context_limit"]),
            license=str(data.get("license", "unknown")),
            family=str(data.get("family", "other")),
            architecture_type=str(data.get("architecture_type", "moe" if data.get("is_moe") else "dense")),
            supports_thinking=bool(data.get("supports_thinking", False)),
            supports_mtp=bool(data.get("supports_mtp", False)),
            mmproj_file=str(data.get("mmproj_file", "")),
        )


@dataclass
class RuntimeConfig:
    """Exact reproducible runtime configuration used during benchmarking."""

    ngl: int = 99
    ctx_size: int = 8192
    batch_size: int = 2048
    ubatch_size: int = 512
    cache_type_k: str = "q8_0"
    cache_type_v: str = "q8_0"
    flash_attn: str = "on"
    fit: str = "off"
    reasoning: str = "off"
    thinking_level: str = "off"
    max_tokens: int = 8192
    temperature: float = 0.6
    top_p: float = 0.95
    top_k: int = 20
    min_p: float = 0.0
    presence_penalty: float = 0.0
    spec_type: str = "none"
    mtp: str = "off"
    override_tensor: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RuntimeConfig":
        return cls(
            ngl=int(data.get("ngl", 99)),
            ctx_size=int(data.get("ctx_size", 8192)),
            batch_size=int(data.get("batch_size", 2048)),
            ubatch_size=int(data.get("ubatch_size", 512)),
            cache_type_k=str(data.get("cache_type_k", "q8_0")),
            cache_type_v=str(data.get("cache_type_v", "q8_0")),
            flash_attn=str(data.get("flash_attn", "on")),
            fit=str(data.get("fit", "off")),
            reasoning=str(data.get("reasoning", "off")),
            thinking_level=str(data.get("thinking_level", "off")),
            max_tokens=int(data.get("max_tokens", 8192)),
            temperature=float(data.get("temperature", 0.6)),
            top_p=float(data.get("top_p", 0.95)),
            top_k=int(data.get("top_k", 20)),
            min_p=float(data.get("min_p", 0.0)),
            presence_penalty=float(data.get("presence_penalty", 0.0)),
            spec_type=str(data.get("spec_type", "none")),
            mtp=str(data.get("mtp", "off")),
            override_tensor=str(data.get("override_tensor", "")),
        )


@dataclass
class QuantBenchmark:
    """Single quantization benchmark result measured by the runner."""

    quant_name: str
    gguf_file: str
    hf_repo: str
    bpw: float
    file_size_gb: float
    is_reference: bool
    pp512_tps: float
    tg128_tps: float
    ttft_ms: float
    vram_weights_mib: float
    vram_kv_8k_mib: float
    vram_kv_32k_mib: float
    vram_total_8k_mib: float
    vram_total_32k_mib: float
    ppl_wikitext2: float | None = None
    ppl_delta_vs_ref: float | None = None
    kl_divergence: float | None = None
    eval_pass_rate: float | None = None
    eval_json_valid_rate: float | None = None
    eval_code_pass_rate: float | None = None
    gpu_measured: str = "NVIDIA L4 24GB"
    llama_cpp_build: str = "cuda-latest"
    measured_at: str = ""
    shard_files: list[str] = field(default_factory=list)
    runtime_config: RuntimeConfig = field(default_factory=RuntimeConfig)
    notes: str = ""
    domain_scores: dict[str, float] = field(default_factory=dict)
    intelligence_index: float | None = None
    overall_score: float | None = None
    eval_tasks_detail: list[dict[str, Any]] = field(default_factory=list)

    @property
    def hf_resolve_url(self) -> str:
        return f"https://huggingface.co/{self.hf_repo}/resolve/main/{self.gguf_file}?download=true"

    @property
    def quant_slug(self) -> str:
        return slugify(self.quant_name)

    @property
    def file_stem(self) -> str:
        stem = self.gguf_file
        if stem.lower().endswith(".gguf"):
            stem = stem[:-5]
        return re.sub(r"-\d{5}-of-\d{5}$", "", stem)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "QuantBenchmark":
        return cls(
            quant_name=str(data["quant_name"]),
            gguf_file=str(data["gguf_file"]),
            hf_repo=str(data["hf_repo"]),
            bpw=float(data["bpw"]),
            file_size_gb=float(data["file_size_gb"]),
            is_reference=bool(data.get("is_reference", False)),
            pp512_tps=float(data["pp512_tps"]),
            tg128_tps=float(data["tg128_tps"]),
            ttft_ms=float(data["ttft_ms"]),
            vram_weights_mib=float(data["vram_weights_mib"]),
            vram_kv_8k_mib=float(data["vram_kv_8k_mib"]),
            vram_kv_32k_mib=float(data["vram_kv_32k_mib"]),
            vram_total_8k_mib=float(data["vram_total_8k_mib"]),
            vram_total_32k_mib=float(data["vram_total_32k_mib"]),
            ppl_wikitext2=_opt_float(data.get("ppl_wikitext2")),
            ppl_delta_vs_ref=_opt_float(data.get("ppl_delta_vs_ref")),
            kl_divergence=_opt_float(data.get("kl_divergence")),
            eval_pass_rate=_opt_float(data.get("eval_pass_rate")),
            eval_json_valid_rate=_opt_float(data.get("eval_json_valid_rate")),
            eval_code_pass_rate=_opt_float(data.get("eval_code_pass_rate")),
            gpu_measured=str(data.get("gpu_measured", "NVIDIA L4 24GB")),
            llama_cpp_build=str(data.get("llama_cpp_build", "cuda-latest")),
            measured_at=str(data.get("measured_at", "")),
            shard_files=[str(s) for s in data.get("shard_files", [])],
            runtime_config=RuntimeConfig.from_dict(data.get("runtime_config", {})),
            notes=str(data.get("notes", "")),
            domain_scores={
                str(k): round(float(v), 1)
                for k, v in (data.get("domain_scores") or {}).items()
                if v is not None
            },
            intelligence_index=_opt_float(data.get("intelligence_index")),
            overall_score=_opt_float(data.get("overall_score")),
            eval_tasks_detail=[
                dict(item)
                for item in (data.get("eval_tasks_detail") or [])
                if isinstance(item, dict)
            ],
        )


@dataclass
class ModelBenchmarkRecord:
    """Full dataset record for one Hugging Face model and all tested quants."""

    slug: str
    name: str
    creator: str
    hf_base_repo: str
    hf_gguf_repo: str
    measurement_source: str
    description: str
    architecture: ModelArchitecture
    quants: list[QuantBenchmark]
    tags: list[str] = field(default_factory=list)
    updated_at: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ModelBenchmarkRecord":
        source = str(data.get("measurement_source", "seed_demo_calibrated"))
        if source not in VALID_MEASUREMENT_SOURCES:
            raise ValueError(f"Invalid measurement_source '{source}'. Must be one of {VALID_MEASUREMENT_SOURCES}")
        quants = [QuantBenchmark.from_dict(q) for q in data.get("quants", [])]
        if not quants:
            raise ValueError(f"Model '{data.get('slug', 'unknown')}' must contain at least one quant entry")
        return cls(
            slug=slugify(str(data["slug"])),
            name=str(data["name"]),
            creator=str(data.get("creator", "Community")),
            hf_base_repo=str(data["hf_base_repo"]),
            hf_gguf_repo=str(data["hf_gguf_repo"]),
            measurement_source=source,
            description=str(data.get("description", "")),
            architecture=ModelArchitecture.from_dict(data["architecture"]),
            quants=quants,
            tags=[str(t) for t in data.get("tags", [])],
            updated_at=str(data.get("updated_at", "")),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _opt_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    return float(val)


def estimate_kv_cache_mib(
    arch: ModelArchitecture,
    ctx_size: int,
    cache_type_k: str = "q8_0",
    cache_type_v: str = "q8_0",
) -> float:
    """Estimate llama.cpp KV cache MiB for a given context and cache quant types."""
    k_bytes = KV_BYTES_PER_ELEM.get(cache_type_k, 1.0625)
    v_bytes = KV_BYTES_PER_ELEM.get(cache_type_v, 1.0625)
    elements_per_token = arch.num_layers * arch.num_kv_heads * arch.head_dim
    total_bytes = ctx_size * elements_per_token * (k_bytes + v_bytes)
    return round(total_bytes / (1024.0 * 1024.0), 1)


def estimate_compute_buffer_mib(arch: ModelArchitecture, ctx_size: int) -> float:
    """Estimate llama.cpp CUDA/Vulkan compute scratch buffer overhead in MiB."""
    base = 180.0 + (arch.params_b * 18.0)
    ctx_scale = (ctx_size / 8192.0) * (120.0 if arch.params_b <= 10 else 240.0)
    return round(min(1800.0, base + ctx_scale), 1)


def estimate_vram_breakdown(
    arch: ModelArchitecture,
    quant: QuantBenchmark,
    ctx_size: int = 8192,
    cache_type_k: str = "q8_0",
    cache_type_v: str = "q8_0",
) -> dict[str, Any]:
    """Compute realistic VRAM breakdown and offload layer recommendations."""
    weights_mib = quant.vram_weights_mib if quant.vram_weights_mib > 0 else round(quant.file_size_gb * 1024.0 * 1.03, 1)
    kv_mib = estimate_kv_cache_mib(arch, ctx_size, cache_type_k, cache_type_v)
    compute_mib = estimate_compute_buffer_mib(arch, ctx_size)
    total_mib = round(weights_mib + kv_mib + compute_mib, 1)
    total_gb = round(total_mib / 1024.0, 2)

    recommended_tiers = [tier for tier in VRAM_TIERS_GB if (tier * 1024.0 * 0.92) >= total_mib]
    return {
        "weights_mib": weights_mib,
        "kv_mib": kv_mib,
        "compute_mib": compute_mib,
        "total_mib": total_mib,
        "total_gb": total_gb,
        "fits_tiers_gb": recommended_tiers,
        "min_tier_gb": recommended_tiers[0] if recommended_tiers else None,
    }


def compute_quality_retention_score(quant: QuantBenchmark) -> float:
    """Compute a 0-100 quality retention score using KL-Div, PPL delta, and deterministic evals.

    Penalizes KL-Divergence strongly because KL reflects token-distribution drift better than raw PPL.
    """
    if quant.is_reference:
        base = 100.0
    else:
        kl = quant.kl_divergence if quant.kl_divergence is not None else 0.05
        # Smooth penalty: KL=0.01 -> ~99.2, KL=0.05 -> ~96.2, KL=0.20 -> ~86.5, KL=0.60 -> ~66.0
        kl_score = 100.0 * math.exp(-0.75 * max(0.0, kl))

        ppl_delta = quant.ppl_delta_vs_ref if quant.ppl_delta_vs_ref is not None else 0.15
        ppl_score = 100.0 * math.exp(-0.08 * max(0.0, ppl_delta))
        base = 0.72 * kl_score + 0.28 * ppl_score

    if quant.eval_pass_rate is not None:
        eval_pct = max(0.0, min(100.0, quant.eval_pass_rate * 100.0))
        return round(0.70 * base + 0.30 * eval_pct, 1)
    return round(base, 1)


def compute_intelligence_index(quant: QuantBenchmark) -> float:
    """Compute Artificial-Analysis-style 0-100 Intelligence Index across Vals domains."""
    if quant.domain_scores:
        total_weight = 0.0
        weighted_sum = 0.0
        for domain, weight in DOMAIN_WEIGHTS.items():
            if domain in quant.domain_scores:
                score = max(0.0, min(100.0, float(quant.domain_scores[domain])))
                weighted_sum += score * weight
                total_weight += weight
        if total_weight > 0:
            return round(weighted_sum / total_weight, 1)
        vals = [max(0.0, min(100.0, float(v))) for v in quant.domain_scores.values()]
        if vals:
            return round(sum(vals) / len(vals), 1)
    if quant.intelligence_index is not None:
        return round(max(0.0, min(100.0, quant.intelligence_index)), 1)
    if quant.eval_pass_rate is not None:
        return round(max(0.0, min(100.0, quant.eval_pass_rate * 100.0)), 1)
    return round(0.75 * compute_quality_retention_score(quant), 1)


def compute_overall_score(quant: QuantBenchmark) -> float:
    """Compute holistic 'Puntaje General' (0-100) balancing capability, fidelity, speed & VRAM."""
    intel = compute_intelligence_index(quant)
    quality = compute_quality_retention_score(quant)
    speed_score = 100.0 * (1.0 - math.exp(-max(0.0, quant.tg128_tps) / 55.0))
    vram_gb_8k = max(0.0, quant.vram_total_8k_mib / 1024.0)
    vram_score = max(15.0, min(100.0, 100.0 * math.exp(-0.08 * max(0.0, vram_gb_8k - 3.0))))
    composite = 0.55 * intel + 0.20 * quality + 0.15 * speed_score + 0.10 * vram_score
    return round(max(0.0, min(100.0, composite)), 1)


def compute_pareto_frontier(quants: list[QuantBenchmark]) -> set[str]:
    """Identify quant_names on the Pareto frontier maximizing Quality Retention and minimizing File Size/VRAM."""
    scored = [
        (q.quant_name, compute_quality_retention_score(q), q.vram_total_8k_mib)
        for q in quants
    ]
    frontier: set[str] = set()
    for name, q_score, vram in scored:
        dominated = any(
            (other_q >= q_score and other_vram <= vram) and (other_q > q_score or other_vram < vram)
            for other_name, other_q, other_vram in scored
            if other_name != name
        )
        if not dominated:
            frontier.add(name)
    return frontier


def load_benchmark_file(path: Path) -> ModelBenchmarkRecord:
    """Load and validate a single model benchmark JSON file."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    return ModelBenchmarkRecord.from_dict(raw)
