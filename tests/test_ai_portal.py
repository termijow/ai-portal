"""Automated unit and integration tests for AI-Portal schema, presets, Colab parsers, and ingest."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import tempfile
import unittest

from runner.colab_quant_bench import (
    evaluate_single_task,
    infer_bpw,
    infer_quant_name,
    parse_llama_bench_json,
    parse_perplexity_output,
)
from runner.presets_export import (
    build_adapted_runtime_config,
    render_aicli_conf,
    render_aicli_install_commands,
    render_llama_server_command,
)
from runner.schema import (
    compute_pareto_frontier,
    compute_quality_retention_score,
    estimate_kv_cache_mib,
    load_benchmark_file,
)
from tools.ingest import ingest_all
from tools.new_model_template import build_job_template


ROOT_DIR = Path(__file__).resolve().parent.parent


class TestAiPortal(unittest.TestCase):
    def test_seed_datasets_validate_cleanly(self) -> None:
        bench_dir = ROOT_DIR / "data" / "benchmarks"
        files = sorted(bench_dir.glob("*.json"))
        self.assertGreaterEqual(len(files), 3)
        for path in files:
            record = load_benchmark_file(path)
            self.assertEqual(record.measurement_source, "seed_demo_calibrated")
            self.assertGreaterEqual(len(record.quants), 2)

    def test_pareto_frontier_and_quality_monotonicity(self) -> None:
        record = load_benchmark_file(ROOT_DIR / "data" / "benchmarks" / "qwen3.5-9b.json")
        scores = {q.quant_name: compute_quality_retention_score(q) for q in record.quants}
        self.assertGreater(scores["Q8_0"], scores["IQ3_M"])
        self.assertGreater(scores["UD-Q4_K_XL"], scores["IQ2_XXS"])

        frontier = compute_pareto_frontier(record.quants)
        self.assertIn("Q8_0", frontier)
        self.assertIn("UD-Q4_K_XL", frontier)

    def test_kv_cache_and_vram_offload_adaptation(self) -> None:
        record = load_benchmark_file(ROOT_DIR / "data" / "benchmarks" / "qwen3.5-9b.json")
        ud_q4 = next(q for q in record.quants if q.quant_name == "UD-Q4_K_XL")

        kv_f16 = estimate_kv_cache_mib(record.architecture, 32768, "f16", "f16")
        kv_q4 = estimate_kv_cache_mib(record.architecture, 32768, "q4_0", "q4_0")
        self.assertGreater(kv_f16, kv_q4 * 3.0)

        # Fits 8 GB GPU at 8K with q4_0 KV cache
        fit_8gb = build_adapted_runtime_config(record, ud_q4, target_vram_gb=8.0, ctx_size=8192, cache_type_k="q4_0", cache_type_v="q4_0")
        self.assertEqual(fit_8gb["ngl"], 99)
        self.assertEqual(fit_8gb["offload_mode"], "full_gpu")

        # Needs partial offload on 6 GB GPU (9.5 GB Q8_0 model)
        q8 = next(q for q in record.quants if q.quant_name == "Q8_0")
        tight_6gb = build_adapted_runtime_config(record, q8, target_vram_gb=6.0, ctx_size=8192, cache_type_k="q4_0", cache_type_v="q4_0")
        self.assertLess(tight_6gb["ngl"], 36)
        self.assertEqual(tight_6gb["offload_mode"], "hybrid_gpu_ram")
        self.assertEqual(tight_6gb["fit"], "on")

    def test_preset_export_matches_aicli_and_llama_server_contract(self) -> None:
        record = load_benchmark_file(ROOT_DIR / "data" / "benchmarks" / "nanbeige4.3-3b.json")
        q4 = next(q for q in record.quants if q.quant_name == "Q4_K_M")
        cfg = build_adapted_runtime_config(record, q4)
        conf_text = render_aicli_conf(record, q4, cfg)
        for key in (
            "AI_PRESET_NAME=",
            "MODEL_FILE=",
            "MODEL_REPO=",
            "AI_GPU_LAYERS=",
            "AI_CTX_SIZE=",
            "AI_CACHE_TYPE_K=",
            "AI_CACHE_TYPE_V=",
            "AI_TEMPERATURE=",
        ):
            self.assertIn(key, conf_text)

        llama_cmd = render_llama_server_command(cfg)
        self.assertIn("-ctk q4_0 -ctv q4_0", llama_cmd)
        self.assertIn("-ngl 99", llama_cmd)

        cmds = render_aicli_install_commands(record, q4, "https://ai-portal.example")
        self.assertIn("ai install-model", cmds["bash"])
        self.assertIn("ai install-model", cmds["powershell"])
        self.assertTrue(cmds["preset_url"].endswith("/presets/nanbeige4.3-3b/Nanbeige4.3-3B-Q4_K_M.conf"))

    def test_colab_runner_parsers_and_eval_grader(self) -> None:
        raw_bench = json.dumps([
            {"n_prompt": 512, "n_gen": 0, "avg_ts": 1500.5},
            {"n_prompt": 0, "n_gen": 128, "avg_ts": 82.3},
        ])
        speed = parse_llama_bench_json(raw_bench)
        self.assertEqual(speed["pp512_tps"], 1500.5)
        self.assertEqual(speed["tg128_tps"], 82.3)
        self.assertGreater(speed["ttft_ms"], 300.0)

        ppl_res = parse_perplexity_output("Final estimate: PPL = 6.5123 +/- 0.04\nmean KL(P || Q) = 0.0294")
        self.assertAlmostEqual(ppl_res["ppl"], 6.5123)
        self.assertAlmostEqual(ppl_res["kl_divergence"], 0.0294)

        self.assertEqual(infer_quant_name("Qwen3.5-9B-UD-Q4_K_XL-00001-of-00002.gguf"), "UD-Q4_K_XL")
        self.assertEqual(infer_bpw("Q4_K_M", 0, 9.0), 4.85)

        tasks = json.loads((ROOT_DIR / "runner" / "eval_tasks.json").read_text(encoding="utf-8"))
        self.assertTrue(evaluate_single_task(tasks[0], '{"model": "Qwen3.5", "quant": "Q4_K_M", "layers": 36}'))
        self.assertFalse(evaluate_single_task(tasks[0], '{"model": "Qwen3.5", "layers": 12}'))
        self.assertTrue(evaluate_single_task(tasks[2], "```python\ndef fib_fast(n: int) -> int:\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n```"))

    def test_ingest_and_template_generation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            out_json = tmp_dir / "generated.json"
            presets_dir = tmp_dir / "presets"
            compiled = ingest_all(ROOT_DIR / "data" / "benchmarks", out_json, presets_dir, "https://test.local")
            self.assertEqual(compiled["summary"]["total_models"], 4)
            self.assertIn("8", compiled["gpu_tiers"])
            self.assertTrue((presets_dir / "qwen3.5-9b" / "Qwen3.5-9B-UD-Q4_K_XL.conf").exists())

            tmpl = build_job_template(
                name="Llama 4 Test 8B",
                hf_base_repo="meta-llama/Llama-4-Test",
                hf_gguf_repo="unsloth/Llama-4-Test-GGUF",
                params_b=8.0,
                num_layers=32,
                num_kv_heads=8,
                head_dim=128,
                context_limit=131072,
                quants=["Q8_0", "Q4_K_M"],
            )
            self.assertEqual(tmpl["slug"], "llama-4-test-8b")
            self.assertTrue(tmpl["quants"][0]["is_reference"])
            self.assertFalse(tmpl["quants"][1]["is_reference"])


if __name__ == "__main__":
    unittest.main()
