"""Validate data/benchmarks/*.json, compute Pareto & scores, and emit web data + downloadable presets."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from runner.presets_export import (
    build_adapted_runtime_config,
    render_aicli_conf,
    render_aicli_install_commands,
    render_json_bundle,
    render_llama_server_command,
)
from runner.schema import (
    DOMAIN_WEIGHTS,
    GPU_BANDWIDTH_CATALOG,
    VRAM_TIERS_GB,
    ModelBenchmarkRecord,
    QuantBenchmark,
    compute_32gb_envelope_info,
    compute_intelligence_index,
    compute_overall_score,
    compute_pareto_frontier,
    compute_quality_retention_score,
    estimate_vram_breakdown,
    get_canonical_suite_metadata,
    infer_quantizer,
    is_task_result_complete,
    load_benchmark_file,
    slugify,
    summarize_eval_tasks_detail,
)


def get_expected_eval_tasks_total() -> int:
    """Return canonical total number of tasks (eval_tasks.json + 1 Vending Capital Sim)."""
    eval_path = ROOT_DIR / "runner" / "eval_tasks.json"
    if eval_path.exists():
        try:
            tasks = json.loads(eval_path.read_text(encoding="utf-8"))
            if isinstance(tasks, list) and tasks:
                return len(tasks) + 1
        except Exception:
            pass
    return 27


def _resolve_domain_scores(
    q: QuantBenchmark,
    quality_score: float,
    *,
    allow_synthetic: bool = True,
) -> dict[str, float]:
    """Return measured Vals domain scores (0-100); only synthesize fallbacks for seed calibration fixtures."""
    if not allow_synthetic:
        return {
            domain: round(float(q.domain_scores[domain]), 1)
            for domain in DOMAIN_WEIGHTS
            if domain in q.domain_scores
        }
    eval_base = (q.eval_pass_rate * 100.0) if q.eval_pass_rate is not None else (0.78 * quality_score)
    if q.domain_scores:
        return {
            domain: round(float(q.domain_scores.get(domain, max(15.0, min(95.0, eval_base * 0.92 if domain == "commerce" else eval_base)))), 1)
            for domain in DOMAIN_WEIGHTS
        }
    code_s = (q.eval_code_pass_rate * 100.0) if q.eval_code_pass_rate is not None else eval_base
    agentic_s = (q.eval_json_valid_rate * 100.0) if q.eval_json_valid_rate is not None else eval_base
    return {
        "code": round(code_s, 1),
        "math": round(max(0.0, min(100.0, eval_base * 0.96)), 1),
        "reasoning": round(max(0.0, min(100.0, eval_base * 0.98)), 1),
        "writing": round(max(0.0, min(100.0, eval_base * 1.02)), 1),
        "knowledge": round(max(0.0, min(100.0, eval_base * 0.95)), 1),
        "agentic": round(agentic_s, 1),
        "commerce": round(max(15.0, min(95.0, eval_base * 0.90)), 1),
    }


def pick_sweet_spot_quant(quants_enriched: list[dict[str, Any]]) -> dict[str, Any]:
    """Select the non-reference quant maximizing quality retention per GB VRAM."""
    pareto_non_ref = [
        q for q in quants_enriched if q["is_pareto"] and not q["is_reference"] and q["quality_score"] >= 90.0
    ]
    pool = pareto_non_ref or [q for q in quants_enriched if not q["is_reference"]] or quants_enriched
    return max(pool, key=lambda q: (q["quality_score"] * 1.4 - q["file_size_gb"] * 3.0, q["tg128_tps"]))


def enrich_model_record(
    record: ModelBenchmarkRecord,
    site_base_url: str,
    presets_public_dir: Path | None,
) -> dict[str, Any]:
    """Enrich a model record with Pareto flags, quality scores, hardware fits, and preset URLs."""
    expected_tasks_total = get_expected_eval_tasks_total()
    pareto_names = compute_pareto_frontier(record.quants)
    quants_enriched: list[dict[str, Any]] = []

    is_verified = record.measurement_source != "seed_demo_calibrated"
    canonical_counts, canonical_ids = get_canonical_suite_metadata()
    for q in sorted(record.quants, key=lambda item: item.bpw, reverse=True):
        completed_items = [item for item in (q.eval_tasks_detail or []) if is_task_result_complete(item)]
        completed_tasks = len(completed_items)
        is_partial = is_verified and completed_tasks < expected_tasks_total
        q_score = compute_quality_retention_score(q)
        eval_pass_rate = q.eval_pass_rate
        eval_json_valid_rate = q.eval_json_valid_rate
        eval_code_pass_rate = q.eval_code_pass_rate
        if is_verified and completed_items:
            has_canon = any(str(t.get("id") or "") in canonical_ids for t in completed_items)
            agg = summarize_eval_tasks_detail(
                completed_items,
                expected_domain_counts=canonical_counts if (has_canon or is_partial) else None,
            )
            dom_scores = dict(agg["domain_scores"])
            eval_pass_rate = agg["eval_pass_rate"]
            eval_json_valid_rate = agg["eval_json_valid_rate"]
            eval_code_pass_rate = agg["eval_code_pass_rate"]
            intel_idx = float(agg["intelligence_index"])
            completion_ratio = (
                completed_tasks / expected_tasks_total
                if (is_partial and expected_tasks_total > 0)
                else agg.get("completion_ratio")
            )
            q_scored = QuantBenchmark.from_dict(asdict(q))
            q_scored.domain_scores = dom_scores
            q_scored.eval_pass_rate = eval_pass_rate
            q_scored.intelligence_index = intel_idx
            overall_sc = compute_overall_score(q_scored, completion_ratio=completion_ratio)
        elif is_verified and completed_tasks == 0 and not q.domain_scores and q.eval_pass_rate is None:
            dom_scores = {}
            intel_idx = 0.0
            overall_sc = 0.0
        else:
            dom_scores = _resolve_domain_scores(q, q_score, allow_synthetic=not is_verified)
            intel_idx = compute_intelligence_index(q)
            overall_sc = compute_overall_score(q)
        env32 = compute_32gb_envelope_info(q)
        resolved_qzr = q.quantizer or infer_quantizer(q.hf_repo, q.gguf_file)
        adapted_default = build_adapted_runtime_config(record, q)
        vram_8k = estimate_vram_breakdown(
            record.architecture, q, 8192, q.runtime_config.cache_type_k, q.runtime_config.cache_type_v
        )
        vram_32k = estimate_vram_breakdown(
            record.architecture, q, 32768, q.runtime_config.cache_type_k, q.runtime_config.cache_type_v
        )
        conf_text = render_aicli_conf(record, q, adapted_default)
        json_bundle_text = render_json_bundle(record, q, adapted_default)
        aicli_cmds = render_aicli_install_commands(record, q, site_base_url)
        llama_cmd = render_llama_server_command(adapted_default)

        if presets_public_dir is not None:
            model_presets_dir = presets_public_dir / record.slug
            model_presets_dir.mkdir(parents=True, exist_ok=True)
            (model_presets_dir / f"{q.file_stem}.conf").write_text(conf_text, encoding="utf-8")
            (model_presets_dir / f"{q.file_stem}.json").write_text(json_bundle_text, encoding="utf-8")

        enriched_tasks_detail: list[dict[str, Any]] = []
        for t_item in (q.eval_tasks_detail or []):
            t_copy = dict(t_item)
            raw_html = str(t_copy.get("artifact_html") or "").strip()
            if raw_html and presets_public_dir is not None:
                model_presets_dir = presets_public_dir / record.slug
                model_presets_dir.mkdir(parents=True, exist_ok=True)
                tid_slug = slugify(str(t_copy.get("id") or "artifact")) or "artifact"
                html_fname = f"{q.file_stem}__{tid_slug}.html"
                (model_presets_dir / html_fname).write_text(raw_html, encoding="utf-8")
                t_copy["artifact_html_url"] = f"/presets/{record.slug}/{html_fname}"
            enriched_tasks_detail.append(t_copy)

        q_dict = {
            "quant_name": q.quant_name,
            "quantizer": resolved_qzr,
            "variant_id": q.variant_id,
            "quant_slug": q.quant_slug,
            "file_stem": q.file_stem,
            "gguf_file": q.gguf_file,
            "shard_files": q.shard_files,
            "hf_repo": q.hf_repo,
            "hf_resolve_url": q.hf_resolve_url,
            "bpw": q.bpw,
            "file_size_gb": q.file_size_gb,
            "is_reference": q.is_reference,
            "is_pareto": (q.variant_id in pareto_names or q.quant_name in pareto_names),
            "fits_32gb_envelope": env32["fits_32gb_envelope"],
            "offload_strategy": env32["offload_strategy"],
            "quality_score": q_score,
            "pp512_tps": q.pp512_tps,
            "tg128_tps": q.tg128_tps,
            "ttft_ms": q.ttft_ms,
            "vram_weights_mib": q.vram_weights_mib,
            "vram_kv_8k_mib": q.vram_kv_8k_mib,
            "vram_kv_32k_mib": q.vram_kv_32k_mib,
            "vram_total_8k_mib": q.vram_total_8k_mib,
            "vram_total_32k_mib": q.vram_total_32k_mib,
            "fits_tiers_8k_gb": vram_8k["fits_tiers_gb"],
            "fits_tiers_32k_gb": vram_32k["fits_tiers_gb"],
            "min_tier_8k_gb": vram_8k["min_tier_gb"],
            "ppl_wikitext2": q.ppl_wikitext2,
            "ppl_delta_vs_ref": q.ppl_delta_vs_ref,
            "kl_divergence": q.kl_divergence,
            "eval_pass_rate": eval_pass_rate,
            "eval_json_valid_rate": eval_json_valid_rate,
            "eval_code_pass_rate": eval_code_pass_rate,
            "domain_scores": dom_scores,
            "intelligence_index": intel_idx,
            "overall_score": overall_sc,
            "total_input_tokens": q.total_input_tokens,
            "total_output_tokens": q.total_output_tokens,
            "total_reasoning_tokens": q.total_reasoning_tokens,
            "simulated_cost_usd_1_5": q.simulated_cost_usd_1_5,
            "total_eval_duration_s": q.total_eval_duration_s,
            "vending_net_worth_usd": q.vending_net_worth_usd,
            "vending_roi_pct": q.vending_roi_pct,
            "avg_eval_tps": q.avg_eval_tps,
            "eval_speculative_mode": q.eval_speculative_mode,
            "hardware_profile": asdict(q.hardware_profile),
            "eval_tasks_detail": enriched_tasks_detail,
            "eval_tasks_completed": completed_tasks,
            "eval_tasks_total": expected_tasks_total,
            "is_partial": is_partial,
            "gpu_measured": q.gpu_measured,
            "llama_cpp_build": q.llama_cpp_build,
            "measured_at": q.measured_at,
            "runtime_config": adapted_default,
            "aicli_conf_path": f"/presets/{record.slug}/{q.file_stem}.conf",
            "json_bundle_path": f"/presets/{record.slug}/{q.file_stem}.json",
            "aicli_conf_text": conf_text,
            "aicli_commands": aicli_cmds,
            "llama_server_command": llama_cmd,
            "notes": q.notes,
        }
        quants_enriched.append(q_dict)

    sweet_spot = pick_sweet_spot_quant(quants_enriched)
    best_intel_q = max(quants_enriched, key=lambda q: (q["intelligence_index"], q["quality_score"]))
    best_overall_q = max(quants_enriched, key=lambda q: (q["overall_score"], q["intelligence_index"]))
    return {
        "slug": record.slug,
        "name": record.name,
        "creator": record.creator,
        "hf_base_repo": record.hf_base_repo,
        "hf_gguf_repo": record.hf_gguf_repo,
        "measurement_source": record.measurement_source,
        "description": record.description,
        "tags": record.tags,
        "updated_at": record.updated_at,
        "architecture": record.to_dict()["architecture"],
        "sweet_spot_quant": sweet_spot["quant_name"],
        "sweet_spot_quality": sweet_spot["quality_score"],
        "sweet_spot_tg128": sweet_spot["tg128_tps"],
        "sweet_spot_vram_8k_gb": round(sweet_spot["vram_total_8k_mib"] / 1024.0, 2),
        "sweet_spot_intelligence": sweet_spot["intelligence_index"],
        "sweet_spot_overall": sweet_spot["overall_score"],
        "sweet_spot_domain_scores": sweet_spot["domain_scores"],
        "best_intelligence_index": best_intel_q["intelligence_index"],
        "best_intelligence_quant": best_intel_q["quant_name"],
        "best_overall_score": best_overall_q["overall_score"],
        "best_overall_quant": best_overall_q["quant_name"],
        "min_tier_8k_gb": min((q["min_tier_8k_gb"] for q in quants_enriched if q["min_tier_8k_gb"]), default=None),
        "quants": quants_enriched,
    }


def ingest_all(
    benchmarks_dir: Path,
    out_json: Path,
    presets_public_dir: Path | None,
    site_base_url: str = "https://ai-portal.prismabitetesting.xyz",
) -> dict[str, Any]:
    """Ingest all JSON benchmark files and produce the compiled portal dataset."""
    benchmarks_dir.mkdir(parents=True, exist_ok=True)
    if presets_public_dir is not None:
        presets_public_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in benchmarks_dir.glob("*.json") if not p.name.startswith("."))

    models: list[dict[str, Any]] = []
    seen_slugs: set[str] = set()
    for fpath in files:
        record = load_benchmark_file(fpath)
        if record.slug in seen_slugs:
            raise ValueError(f"Duplicate model slug '{record.slug}' in {fpath}")
        seen_slugs.add(record.slug)
        models.append(enrich_model_record(record, site_base_url, presets_public_dir))

    # Build GPU tier recommendations
    gpu_tiers: dict[str, list[dict[str, Any]]] = {}
    for tier in VRAM_TIERS_GB:
        entries: list[dict[str, Any]] = []
        for model in models:
            fitting = [q for q in model["quants"] if tier in q["fits_tiers_8k_gb"]]
            if not fitting:
                continue
            best_fit = max(fitting, key=lambda q: (q["quality_score"], q["tg128_tps"]))
            entries.append(
                {
                    "model_slug": model["slug"],
                    "model_name": model["name"],
                    "creator": model["creator"],
                    "params_b": model["architecture"]["params_b"],
                    "active_params_b": model["architecture"]["active_params_b"],
                    "is_moe": model["architecture"]["is_moe"],
                    "measurement_source": model["measurement_source"],
                    "best_quant": best_fit["quant_name"],
                    "quality_score": best_fit["quality_score"],
                    "tg128_tps": best_fit["tg128_tps"],
                    "pp512_tps": best_fit["pp512_tps"],
                    "vram_8k_gb": round(best_fit["vram_total_8k_mib"] / 1024.0, 2),
                    "kl_divergence": best_fit["kl_divergence"],
                    "intelligence_index": best_fit["intelligence_index"],
                    "overall_score": best_fit["overall_score"],
                    "aicli_conf_path": best_fit["aicli_conf_path"],
                }
            )
        entries.sort(key=lambda item: (item["quality_score"], item["tg128_tps"]), reverse=True)
        gpu_tiers[str(tier)] = entries

    total_quants = sum(len(m["quants"]) for m in models)
    verified_models = sum(1 for m in models if m["measurement_source"] != "seed_demo_calibrated")
    compiled = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "site_base_url": site_base_url,
        "summary": {
            "total_models": len(models),
            "total_quants": total_quants,
            "verified_models": verified_models,
            "vram_tiers_gb": VRAM_TIERS_GB,
            "expected_tasks_total": get_expected_eval_tasks_total(),
        },
        "models": models,
        "gpu_tiers": gpu_tiers,
        "gpu_catalog": GPU_BANDWIDTH_CATALOG,
        "domain_weights": DOMAIN_WEIGHTS,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(compiled, indent=2), encoding="utf-8")
    return compiled


def main() -> int:
    parser = argparse.ArgumentParser(description="Compile AI-Portal datasets and downloadable presets")
    parser.add_argument("--benchmarks-dir", type=Path, default=ROOT_DIR / "data" / "benchmarks")
    parser.add_argument("--out", type=Path, default=ROOT_DIR / "web" / "src" / "data" / "generated.json")
    parser.add_argument("--presets-dir", type=Path, default=ROOT_DIR / "web" / "public" / "presets")
    parser.add_argument("--site-url", default="https://ai-portal.prismabitetesting.xyz")
    args = parser.parse_args()

    compiled = ingest_all(args.benchmarks_dir, args.out, args.presets_dir, args.site_url)
    print(
        f"Ingested {compiled['summary']['total_models']} models "
        f"({compiled['summary']['total_quants']} quantizations) -> {args.out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
