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
MAX_LOCAL_MEMORY_GB = 32.0
VRAM_TIERS_GB = [4, 6, 8, 12, 16, 24, 32, 48]
DOMAIN_WEIGHTS: dict[str, float] = {
    "code": 0.22,
    "math": 0.16,
    "reasoning": 0.16,
    "writing": 0.12,
    "knowledge": 0.10,
    "agentic": 0.10,
    "commerce": 0.14,
}
DOMAIN_LABELS_ES: dict[str, str] = {
    "code": "Código",
    "math": "Matemáticas",
    "reasoning": "Razonamiento",
    "writing": "Redacción",
    "knowledge": "Conocimiento",
    "agentic": "Agéntico JSON",
    "commerce": "Sim. Capital ($)",
}

# ($1.00 / 1M input tokens, $5.00 / 1M output tokens)
API_INPUT_USD_PER_M = 1.0
API_OUTPUT_USD_PER_M = 5.0

GPU_BANDWIDTH_CATALOG: list[dict[str, Any]] = [
    {"id": "colab_t4", "label": "Colab T4 16GB (Free/Pro)", "match": ["T4"], "vram_gb": 16.0, "bandwidth_gbps": 320.0, "colab_cu_per_hour": 1.9, "backend": "CUDA"},
    {"id": "colab_l4", "label": "Colab L4 24GB (Pro)", "match": ["L4"], "vram_gb": 24.0, "bandwidth_gbps": 300.0, "colab_cu_per_hour": 4.8, "backend": "CUDA"},
    {"id": "colab_a100_80", "label": "Colab A100 80GB", "match": ["A100-SXM4-80", "A100 80"], "vram_gb": 80.0, "bandwidth_gbps": 1935.0, "colab_cu_per_hour": 13.0, "backend": "CUDA"},
    {"id": "colab_a100_40", "label": "Colab A100 40GB", "match": ["A100"], "vram_gb": 40.0, "bandwidth_gbps": 1555.0, "colab_cu_per_hour": 11.2, "backend": "CUDA"},
    {"id": "colab_h100", "label": "Colab H100 80GB HBM3", "match": ["H100"], "vram_gb": 80.0, "bandwidth_gbps": 3350.0, "colab_cu_per_hour": 18.5, "backend": "CUDA"},
    {"id": "rx_6600", "label": "AMD RX 6600 8GB", "match": ["RX 6600"], "vram_gb": 8.0, "bandwidth_gbps": 224.0, "colab_cu_per_hour": 0.0, "backend": "Vulkan/ROCm"},
    {"id": "rtx_3060_12", "label": "RTX 3060 12GB", "match": ["3060"], "vram_gb": 12.0, "bandwidth_gbps": 360.0, "colab_cu_per_hour": 0.0, "backend": "CUDA"},
    {"id": "rtx_4060_ti_16", "label": "RTX 4060 Ti 16GB", "match": ["4060 TI"], "vram_gb": 16.0, "bandwidth_gbps": 288.0, "colab_cu_per_hour": 0.0, "backend": "CUDA"},
    {"id": "rtx_3090", "label": "RTX 3090 24GB", "match": ["3090"], "vram_gb": 24.0, "bandwidth_gbps": 936.0, "colab_cu_per_hour": 0.0, "backend": "CUDA"},
    {"id": "rtx_4090", "label": "RTX 4090 24GB", "match": ["4090"], "vram_gb": 24.0, "bandwidth_gbps": 1008.0, "colab_cu_per_hour": 0.0, "backend": "CUDA"},
    {"id": "rtx_5090", "label": "RTX 5090 32GB", "match": ["5090"], "vram_gb": 32.0, "bandwidth_gbps": 1792.0, "colab_cu_per_hour": 0.0, "backend": "CUDA"},
    {"id": "intel_igpu_ddr5", "label": "Intel Core Ultra iGPU (DDR5 Shared)", "match": ["INTEL CORE ULTRA", "IGPU", "ARC GRAPHICS"], "vram_gb": 16.0, "bandwidth_gbps": 89.6, "colab_cu_per_hour": 0.0, "backend": "Vulkan/OpenCL"},
]


def infer_quantizer(hf_repo: str, gguf_file: str = "") -> str:
    """Extract the quantizer organization or author (e.g., unsloth, bartowski, Qwen)."""
    repo = (hf_repo or "").strip()
    if "/" in repo:
        org = repo.split("/", 1)[0].strip()
        if org and org.lower() not in ("local", "unknown", "community"):
            return org
    fname = (gguf_file or "").lower()
    for known in ("unsloth", "bartowski", "mradermacher", "ggml-org", "qwen", "nanbeige", "google"):
        if known in fname:
            return known if known not in ("qwen", "nanbeige", "google") else known.capitalize()
    return "upstream"


def match_gpu_catalog(gpu_name: str) -> dict[str, Any]:
    """Match a reported GPU string against known bandwidth / VRAM / Colab profiles."""
    upper = (gpu_name or "").upper()
    for entry in GPU_BANDWIDTH_CATALOG:
        if any(token in upper for token in entry["match"]):
            return dict(entry)
    return {
        "id": "custom_gpu",
        "label": gpu_name or "Custom GPU",
        "vram_gb": 16.0,
        "bandwidth_gbps": 250.0,
        "colab_cu_per_hour": 0.0,
        "backend": "Vulkan" if "VULKAN" in upper or "AMD" in upper or "INTEL" in upper else "CUDA",
    }


def compute_simulated_api_cost_usd(input_tokens: int, output_tokens: int) -> float:
    """Compute simulated API cost assuming $1.00 / 1M input and $5.00 / 1M output tokens."""
    cost = (max(0, input_tokens) * API_INPUT_USD_PER_M + max(0, output_tokens) * API_OUTPUT_USD_PER_M) / 1_000_000.0
    return round(cost, 6)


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
    release_date: str = ""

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
            release_date=str(data.get("release_date", "")),
        )


@dataclass
class HardwareProfile:
    """Host & accelerator telemetry (Colab T4/L4/A100/H100 or local RAM/VRAM)."""

    environment: str = "colab_l4"
    gpu_name: str = "NVIDIA L4 24GB"
    gpu_vram_gb: float = 24.0
    system_ram_gb: float = 53.0
    memory_bandwidth_gbps: float = 300.0
    backend: str = "CUDA"
    cpu_model: str = ""
    colab_cu_per_hour: float = 4.8
    run_duration_s: float = 0.0

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None, fallback_gpu: str = "NVIDIA L4 24GB") -> "HardwareProfile":
        d = data or {}
        gpu_name = str(d.get("gpu_name") or fallback_gpu)
        matched = match_gpu_catalog(gpu_name)
        return cls(
            environment=str(d.get("environment") or matched["id"]),
            gpu_name=gpu_name,
            gpu_vram_gb=float(d.get("gpu_vram_gb", matched["vram_gb"])),
            system_ram_gb=float(d.get("system_ram_gb", 32.0)),
            memory_bandwidth_gbps=float(d.get("memory_bandwidth_gbps", matched["bandwidth_gbps"])),
            backend=str(d.get("backend") or matched["backend"]),
            cpu_model=str(d.get("cpu_model", "")),
            colab_cu_per_hour=float(d.get("colab_cu_per_hour", matched["colab_cu_per_hour"])),
            run_duration_s=float(d.get("run_duration_s", 0.0)),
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
    max_tokens: int = -1
    temperature: float = 0.6
    top_p: float = 0.95
    top_k: int = 20
    min_p: float = 0.0
    presence_penalty: float = 0.0
    spec_type: str = "none"
    mtp: str = "off"
    draft_repo: str = ""
    draft_file: str = ""
    draft_n_max: int = 4
    override_tensor: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RuntimeConfig":
        raw_max_tok = data.get("max_tokens", -1)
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
            max_tokens=int(raw_max_tok if raw_max_tok is not None else -1),
            temperature=float(data.get("temperature", 0.6)),
            top_p=float(data.get("top_p", 0.95)),
            top_k=int(data.get("top_k", 20)),
            min_p=float(data.get("min_p", 0.0)),
            presence_penalty=float(data.get("presence_penalty", 0.0)),
            spec_type=str(data.get("spec_type", "none")),
            mtp=str(data.get("mtp", "off")),
            draft_repo=str(data.get("draft_repo", "")),
            draft_file=str(data.get("draft_file", "")),
            draft_n_max=int(data.get("draft_n_max", 4)),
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
    quantizer: str = ""
    hardware_profile: HardwareProfile = field(default_factory=HardwareProfile)
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_reasoning_tokens: int = 0
    simulated_cost_usd_1_5: float = 0.0
    total_eval_duration_s: float = 0.0
    vending_net_worth_usd: float | None = None
    vending_roi_pct: float | None = None
    avg_eval_tps: float | None = None
    eval_speculative_mode: str = "none"

    @property
    def variant_id(self) -> str:
        """Unique key distinguishing same quant size across quantizers (unsloth vs bartowski)."""
        qzr = self.quantizer or infer_quantizer(self.hf_repo, self.gguf_file)
        return f"{self.quant_name}::{qzr}"

    @property
    def hf_resolve_url(self) -> str:
        return f"https://huggingface.co/{self.hf_repo}/resolve/main/{self.gguf_file}?download=true"

    @property
    def quant_slug(self) -> str:
        return slugify(self.quant_name)

    @property
    def file_stem(self) -> str:
        stem = Path(self.gguf_file).name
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
            quantizer=str(data.get("quantizer") or infer_quantizer(str(data["hf_repo"]), str(data["gguf_file"]))),
            hardware_profile=HardwareProfile.from_dict(
                data.get("hardware_profile"),
                fallback_gpu=str(data.get("gpu_measured", "NVIDIA L4 24GB")),
            ),
            total_input_tokens=int(data.get("total_input_tokens", 0) or 0),
            total_output_tokens=int(data.get("total_output_tokens", 0) or 0),
            total_reasoning_tokens=int(data.get("total_reasoning_tokens", 0) or 0),
            simulated_cost_usd_1_5=float(
                data.get("simulated_cost_usd_1_5")
                or compute_simulated_api_cost_usd(
                    int(data.get("total_input_tokens", 0) or 0),
                    int(data.get("total_output_tokens", 0) or 0),
                )
            ),
            total_eval_duration_s=float(data.get("total_eval_duration_s", 0.0) or 0.0),
            vending_net_worth_usd=_opt_float(data.get("vending_net_worth_usd")),
            vending_roi_pct=_opt_float(data.get("vending_roi_pct")),
            avg_eval_tps=_opt_float(data.get("avg_eval_tps")),
            eval_speculative_mode=str(data.get("eval_speculative_mode", "none") or "none"),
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


def get_canonical_suite_metadata(
    eval_tasks_path: Path | None = None,
) -> tuple[dict[str, int], set[str]]:
    """Return canonical ({domain: task_count}, canonical_task_ids) across eval_tasks.json + vending sim."""
    counts: dict[str, int] = {}
    task_ids: set[str] = set()
    path = eval_tasks_path or (Path(__file__).resolve().parent / "eval_tasks.json")
    if path.exists():
        try:
            raw_tasks = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw_tasks, list):
                for item in raw_tasks:
                    if not isinstance(item, dict):
                        continue
                    cat = str(item.get("category") or "").strip()
                    tid = str(item.get("id") or "").strip()
                    if cat:
                        counts[cat] = counts.get(cat, 0) + 1
                    if tid:
                        task_ids.add(tid)
        except Exception:
            pass
    if not counts:
        counts = {
            "agentic": 7,
            "code": 11,
            "math": 9,
            "reasoning": 9,
            "writing": 6,
            "knowledge": 7,
        }
    counts["commerce"] = counts.get("commerce", 0) + 1
    task_ids.add("commerce-vending-capital-sim-25")
    return counts, task_ids


def get_canonical_task_weights(
    eval_tasks_path: Path | None = None,
) -> tuple[dict[str, float], dict[str, float]]:
    """Return ({task_id: weight}, {domain: sum_of_weights}) across eval_tasks.json + vending sim."""
    weights: dict[str, float] = {}
    domain_totals: dict[str, float] = {}
    path = eval_tasks_path or (Path(__file__).resolve().parent / "eval_tasks.json")
    if path.exists():
        try:
            raw_tasks = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw_tasks, list):
                for item in raw_tasks:
                    if not isinstance(item, dict):
                        continue
                    cat = str(item.get("category") or "").strip()
                    tid = str(item.get("id") or "").strip()
                    w = float(item.get("weight", 1.0) or 1.0)
                    if w <= 0:
                        w = 1.0
                    if tid:
                        weights[tid] = w
                    if cat:
                        domain_totals[cat] = domain_totals.get(cat, 0.0) + w
        except Exception:
            pass
    weights["commerce-vending-capital-sim-25"] = 1.0
    domain_totals["commerce"] = domain_totals.get("commerce", 0.0) + 1.0
    return weights, domain_totals


def compute_intelligence_index(quant: QuantBenchmark) -> float:
    """Compute Artificial-Analysis-style 0-100 Intelligence Index across Vals domains."""
    canonical_counts, canonical_ids = get_canonical_suite_metadata()
    canonical_weight_sum = sum(DOMAIN_WEIGHTS.get(d, 0.0) for d in canonical_counts) or 1.0
    task_ids = [str(t.get("id") or "") for t in (quant.eval_tasks_detail or [])]
    has_canonical = any(tid in canonical_ids for tid in task_ids)

    if quant.domain_scores:
        total_weight = 0.0
        weighted_sum = 0.0
        for domain, weight in DOMAIN_WEIGHTS.items():
            if domain in quant.domain_scores:
                score = max(0.0, min(100.0, float(quant.domain_scores[domain])))
                weighted_sum += score * weight
                total_weight += weight
        if total_weight > 0:
            denom = canonical_weight_sum if (has_canonical or not task_ids) else total_weight
            return round(weighted_sum / denom, 1)
        vals = [max(0.0, min(100.0, float(v))) for v in quant.domain_scores.values()]
        if vals:
            return round(sum(vals) / len(vals), 1)
    if quant.intelligence_index is not None:
        return round(max(0.0, min(100.0, quant.intelligence_index)), 1)
    if quant.eval_pass_rate is not None:
        return round(max(0.0, min(100.0, quant.eval_pass_rate * 100.0)), 1)
    return round(0.75 * compute_quality_retention_score(quant), 1)


def compute_overall_score(
    quant: QuantBenchmark,
    *,
    completion_ratio: float | None = None,
) -> float:
    """Compute holistic 'Puntaje General' (0-100), scaling hardware/fidelity bonuses by eval completion when partial."""
    intel = compute_intelligence_index(quant)
    quality = compute_quality_retention_score(quant)
    speed_score = 100.0 * (1.0 - math.exp(-max(0.0, quant.tg128_tps) / 55.0))
    vram_gb_8k = max(0.0, quant.vram_total_8k_mib / 1024.0)
    vram_score = max(15.0, min(100.0, 100.0 * math.exp(-0.08 * max(0.0, vram_gb_8k - 3.0))))
    if completion_ratio is None:
        canonical_counts, canonical_ids = get_canonical_suite_metadata()
        canonical_total = sum(canonical_counts.values()) or 50
        completed_tasks = [t for t in (quant.eval_tasks_detail or []) if is_task_result_complete(t)]
        if completed_tasks and any(str(t.get("id") or "") in canonical_ids for t in completed_tasks):
            completion_ratio = min(1.0, len(completed_tasks) / canonical_total)
        elif not quant.domain_scores and quant.eval_pass_rate is None and not completed_tasks:
            completion_ratio = 0.0
        else:
            completion_ratio = 1.0
    hw_scale = max(0.0, min(1.0, float(completion_ratio)))
    composite = 0.72 * intel + hw_scale * (0.13 * quality + 0.10 * speed_score + 0.05 * vram_score)
    return round(max(0.0, min(100.0, composite)), 1)


def compute_pareto_frontier(quants: list[QuantBenchmark]) -> set[str]:
    """Identify variant keys ('quant_name::quantizer' and 'quant_name') on the Pareto frontier."""
    scored = [
        (q.variant_id, q.quant_name, compute_quality_retention_score(q), q.vram_total_8k_mib)
        for q in quants
    ]
    frontier: set[str] = set()
    for v_id, name, q_score, vram in scored:
        dominated = any(
            (other_q >= q_score and other_vram <= vram) and (other_q > q_score or other_vram < vram)
            for other_vid, _, other_q, other_vram in scored
            if other_vid != v_id
        )
        if not dominated:
            frontier.add(v_id)
            frontier.add(name)
    return frontier


def compute_32gb_envelope_info(quant: QuantBenchmark) -> dict[str, Any]:
    """Classify quant within the <=32GB RAM+VRAM local ceiling."""
    vram_gb_8k = round(quant.vram_total_8k_mib / 1024.0, 2)
    fits_32 = vram_gb_8k <= MAX_LOCAL_MEMORY_GB
    if vram_gb_8k <= 8.0:
        strategy = "100% VRAM (8GB+ GPU)"
    elif vram_gb_8k <= 16.0:
        strategy = "100% VRAM (16GB GPU / T4)"
    elif vram_gb_8k <= 24.0:
        strategy = "100% VRAM (24GB GPU / L4)"
    elif fits_32:
        strategy = "Híbrido o 32GB (GPU+RAM <=32GB)"
    else:
        strategy = "Excede 32GB RAM+VRAM"
    return {"fits_32gb_envelope": fits_32, "offload_strategy": strategy, "vram_gb_8k": vram_gb_8k}


_TRANSIENT_TASK_ERRORS = (
    "TIMEOUT",
    "URLERROR",
    "OSERROR",
    "CONNECTION",
    "REMOTEDISCONNECTED",
    "BROKENPIPE",
    "HTTPERROR",
)


def is_task_result_complete(item: dict[str, Any] | None) -> bool:
    """Return True if a stored task result is a final outcome (not a transient crash or missing playable HTML)."""
    if not isinstance(item, dict) or not str(item.get("id") or "").strip():
        return False
    err = str(item.get("error") or "").strip().upper()
    if err and err.startswith(_TRANSIENT_TASK_ERRORS):
        return False
    tid = str(item.get("id") or "")
    ctype = str(item.get("check_type") or "")
    is_playable = (
        ctype in ("snake_arena_html", "web_arena_html")
        or tid in ("code-arena-snake-html-25", "code-arena-2048-html-29")
    )
    if is_playable and not item.get("artifact_html") and not item.get("artifact_html_url"):
        score = float(item.get("score", 0.0) or 0.0)
        if score > 0.0 or bool(item.get("passed")):
            return False
        if not err and not item.get("failed_checks") and int(item.get("output_tokens", 0) or 0) <= 0:
            return False
    return True


def summarize_eval_tasks_detail(
    tasks_detail: list[dict[str, Any]],
    *,
    expected_domain_counts: dict[str, int] | None = None,
    task_weights: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Compute canonical weighted domain scores, Intelligence Index, token totals, and speeds from tasks_detail."""
    passed = 0
    json_total = 0
    json_passed = 0
    code_total = 0
    code_passed = 0
    per_domain_scores: dict[str, list[tuple[float, float]]] = {}
    total_in = 0
    total_out = 0
    total_reason = 0
    total_cost = 0.0
    total_dur = 0.0
    ttfts: list[float] = []
    speeds: list[float] = []
    vending_nw: float | None = None
    vending_roi: float | None = None

    canonical_counts, canonical_ids = get_canonical_suite_metadata()
    canonical_weights, canonical_dom_weights = get_canonical_task_weights()
    has_canonical = bool(tasks_detail) and any(str(item.get("id") or "") in canonical_ids for item in tasks_detail)
    counts_map: dict[str, int] | None = None
    if expected_domain_counts is not None:
        counts_map = {str(k): int(v) for k, v in expected_domain_counts.items() if int(v) > 0}
    elif has_canonical:
        counts_map = canonical_counts

    use_canonical_weights = (
        task_weights is None
        and counts_map is not None
        and counts_map == canonical_counts
    )
    active_weights = task_weights if task_weights is not None else (canonical_weights if has_canonical or use_canonical_weights else {})

    for item in tasks_detail:
        tid = str(item.get("id") or "")
        cat = str(item.get("category", "other"))
        ok = bool(item.get("passed"))
        score = float(item.get("score", 100.0 if ok else 0.0))
        if item.get("weight") is not None:
            w = max(0.0, float(item["weight"])) or 1.0
        elif tid in active_weights:
            w = max(0.0, float(active_weights[tid])) or 1.0
        else:
            w = 1.0
        per_domain_scores.setdefault(cat, []).append((score, w))
        if ok:
            passed += 1
        if cat in ("json", "agentic"):
            json_total += 1
            if ok:
                json_passed += 1
        elif cat == "code":
            code_total += 1
            if ok:
                code_passed += 1

        total_in += int(item.get("input_tokens", 0) or 0)
        total_out += int(item.get("output_tokens", 0) or 0)
        total_reason += int(item.get("reasoning_tokens", 0) or 0)
        total_cost += float(item.get("cost_usd_1_5", 0.0) or 0.0)
        total_dur += float(item.get("latency_s", 0.0) or 0.0)

        ttft_val = float(item.get("ttft_ms", 0.0) or 0.0)
        if ttft_val > 0:
            ttfts.append(ttft_val)
        err = str(item.get("error") or "")
        gen_tps = float(item.get("gen_tps", 0.0) or 0.0)
        if gen_tps > 0 and (not err or err.startswith("UNCLOSED_THINK")):
            speeds.append(gen_tps)

        if item.get("check_type") == "vending_sim" or cat == "commerce":
            if item.get("final_net_worth_usd") is not None:
                vending_nw = float(item["final_net_worth_usd"])
            if item.get("roi_pct") is not None:
                vending_roi = float(item["roi_pct"])

    if counts_map:
        domain_scores: dict[str, float] = {}
        for cat, pairs in per_domain_scores.items():
            if not pairs:
                continue
            w_num = sum(sc * w for sc, w in pairs)
            w_seen = sum(w for _, w in pairs)
            if use_canonical_weights:
                denom_w = max(canonical_dom_weights.get(cat, w_seen), w_seen)
            else:
                denom_w = max(float(counts_map.get(cat, len(pairs))), w_seen)
            domain_scores[cat] = round(w_num / denom_w, 1) if denom_w > 0 else 0.0
        full_weight_tot = sum(DOMAIN_WEIGHTS.get(dom, 0.0) for dom in counts_map)
        weighted_sum = sum(
            domain_scores.get(dom, 0.0) * weight
            for dom, weight in DOMAIN_WEIGHTS.items()
            if dom in counts_map
        )
        total_expected = sum(counts_map.values())
        completed_count = len(tasks_detail)
        intel_idx = (
            round(weighted_sum / full_weight_tot, 1)
            if (tasks_detail and full_weight_tot > 0)
            else 0.0
        )
        expected_code = max(counts_map.get("code", code_total), code_total)
        expected_json = max(counts_map.get("agentic", 0) + counts_map.get("json", 0), json_total)
        completion_ratio = round(min(1.0, completed_count / total_expected), 4) if total_expected > 0 else 0.0
        eval_pass_rate = round(passed / total_expected, 4) if (tasks_detail and total_expected > 0) else None
        eval_code_pass_rate = round(code_passed / expected_code, 4) if (code_total and expected_code > 0) else None
        eval_json_valid_rate = round(json_passed / expected_json, 4) if (json_total and expected_json > 0) else None
    else:
        domain_scores = {
            cat: round(sum(sc * w for sc, w in pairs) / sum(w for _, w in pairs), 1)
            for cat, pairs in per_domain_scores.items()
            if pairs and sum(w for _, w in pairs) > 0
        }
        weighted_sum = 0.0
        weight_tot = 0.0
        for dom, weight in DOMAIN_WEIGHTS.items():
            if dom in domain_scores:
                weighted_sum += domain_scores[dom] * weight
                weight_tot += weight
        total_tasks = len(tasks_detail)
        intel_idx = (
            round(weighted_sum / weight_tot, 1)
            if weight_tot > 0
            else round((passed / total_tasks) * 100.0, 1)
            if total_tasks
            else 0.0
        )
        completion_ratio = 1.0 if total_tasks else 0.0
        eval_pass_rate = round(passed / total_tasks, 4) if total_tasks else None
        eval_code_pass_rate = round(code_passed / code_total, 4) if code_total else None
        eval_json_valid_rate = round(json_passed / json_total, 4) if json_total else None

    return {
        "eval_pass_rate": eval_pass_rate,
        "eval_json_valid_rate": eval_json_valid_rate,
        "eval_code_pass_rate": eval_code_pass_rate,
        "domain_scores": domain_scores,
        "intelligence_index": intel_idx,
        "completion_ratio": completion_ratio,
        "eval_tasks_detail": list(tasks_detail),
        "total_input_tokens": total_in,
        "total_output_tokens": total_out,
        "total_reasoning_tokens": total_reason,
        "simulated_cost_usd_1_5": round(total_cost, 6) if total_cost > 0 else compute_simulated_api_cost_usd(total_in, total_out),
        "total_eval_duration_s": round(total_dur, 2),
        "avg_eval_ttft_ms": round(sum(ttfts) / len(ttfts), 1) if ttfts else 0.0,
        "avg_eval_tps": round(sum(speeds) / len(speeds), 2) if speeds else 0.0,
        "vending_net_worth_usd": vending_nw,
        "vending_roi_pct": vending_roi,
    }


def merge_quant_benchmarks(existing: QuantBenchmark, incoming: QuantBenchmark) -> QuantBenchmark:
    """Merge task-level results and non-zero baseline telemetry from incoming into existing QuantBenchmark."""
    merged_tasks: list[dict[str, Any]] = []
    idx_by_id: dict[str, int] = {}
    for task_item in existing.eval_tasks_detail:
        tid = str(task_item.get("id") or "")
        if tid and is_task_result_complete(task_item):
            idx_by_id[tid] = len(merged_tasks)
            merged_tasks.append(dict(task_item))
    for task_item in incoming.eval_tasks_detail:
        tid = str(task_item.get("id") or "")
        if not tid:
            continue
        if tid in idx_by_id:
            merged_tasks[idx_by_id[tid]] = dict(task_item)
        else:
            idx_by_id[tid] = len(merged_tasks)
            merged_tasks.append(dict(task_item))

    use_incoming_speed = incoming.pp512_tps > 0 and incoming.tg128_tps > 0
    base = QuantBenchmark.from_dict(asdict(incoming))
    if not use_incoming_speed and existing.pp512_tps > 0 and existing.tg128_tps > 0:
        base.pp512_tps = existing.pp512_tps
        base.tg128_tps = existing.tg128_tps
        base.ttft_ms = existing.ttft_ms
    if base.vram_total_8k_mib <= 0 and existing.vram_total_8k_mib > 0:
        base.vram_weights_mib = existing.vram_weights_mib
        base.vram_kv_8k_mib = existing.vram_kv_8k_mib
        base.vram_kv_32k_mib = existing.vram_kv_32k_mib
        base.vram_total_8k_mib = existing.vram_total_8k_mib
        base.vram_total_32k_mib = existing.vram_total_32k_mib
    if base.ppl_wikitext2 is None and existing.ppl_wikitext2 is not None:
        base.ppl_wikitext2 = existing.ppl_wikitext2
        base.ppl_delta_vs_ref = existing.ppl_delta_vs_ref
    if base.kl_divergence is None and existing.kl_divergence is not None:
        base.kl_divergence = existing.kl_divergence

    if merged_tasks:
        agg = summarize_eval_tasks_detail(merged_tasks)
        base.eval_tasks_detail = agg["eval_tasks_detail"]
        base.eval_pass_rate = agg["eval_pass_rate"]
        base.eval_json_valid_rate = agg["eval_json_valid_rate"]
        base.eval_code_pass_rate = agg["eval_code_pass_rate"]
        base.domain_scores = agg["domain_scores"]
        base.total_input_tokens = agg["total_input_tokens"]
        base.total_output_tokens = agg["total_output_tokens"]
        base.total_reasoning_tokens = agg["total_reasoning_tokens"]
        base.simulated_cost_usd_1_5 = agg["simulated_cost_usd_1_5"]
        base.total_eval_duration_s = agg["total_eval_duration_s"]
        base.vending_net_worth_usd = agg["vending_net_worth_usd"]
        base.vending_roi_pct = agg["vending_roi_pct"]
        base.avg_eval_tps = agg["avg_eval_tps"] or base.avg_eval_tps
        base.intelligence_index = float(agg["intelligence_index"])
        base.overall_score = compute_overall_score(base, completion_ratio=agg.get("completion_ratio"))
    else:
        if not base.domain_scores and base.eval_pass_rate is None:
            base.domain_scores = {}
            base.intelligence_index = 0.0
            base.overall_score = 0.0
        else:
            base.intelligence_index = compute_intelligence_index(base)
            base.overall_score = compute_overall_score(base)
    return base


def load_benchmark_file(path: Path) -> ModelBenchmarkRecord:
    """Load and validate a single model benchmark JSON file."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    return ModelBenchmarkRecord.from_dict(raw)
