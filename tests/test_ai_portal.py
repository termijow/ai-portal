"""Automated unit and integration tests for AI-Portal schema, presets, Colab parsers, and ingest."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import tempfile
import unittest

from runner.colab_quant_bench import (
    evaluate_single_task,
    evaluate_task_detailed,
    infer_bpw,
    infer_quant_name,
    parse_llama_bench_json,
    parse_perplexity_output,
)
from runner.colab_run_and_push import (
    check_existing_benchmark_on_portal,
    find_matching_variants,
    prompt_existing_benchmark,
)
from runner.presets_export import (
    build_adapted_runtime_config,
    render_aicli_conf,
    render_aicli_install_commands,
    render_llama_server_command,
)
from runner.schema import (
    compute_32gb_envelope_info,
    compute_intelligence_index,
    compute_overall_score,
    compute_pareto_frontier,
    compute_quality_retention_score,
    compute_simulated_api_cost_usd,
    estimate_kv_cache_mib,
    infer_quantizer,
    load_benchmark_file,
    match_gpu_catalog,
)
from runner.vending_sim import (
    VendingSimEnv,
    run_vending_simulation,
    score_vending_episode,
    stream_chat_completion,
)
from server.app import create_server
from tools.ingest import ingest_all
from tools.new_model_template import build_job_template


ROOT_DIR = Path(__file__).resolve().parent.parent
FIXTURES_DIR = ROOT_DIR / "tests" / "fixtures" / "benchmarks"


class TestAiPortal(unittest.TestCase):
    def test_seed_datasets_validate_cleanly(self) -> None:
        files = sorted(FIXTURES_DIR.glob("*.json"))
        self.assertGreaterEqual(len(files), 3)
        for path in files:
            record = load_benchmark_file(path)
            self.assertEqual(record.measurement_source, "seed_demo_calibrated")
            self.assertGreaterEqual(len(record.quants), 2)

    def test_pareto_frontier_and_quality_monotonicity(self) -> None:
        record = load_benchmark_file(FIXTURES_DIR / "qwen3.5-9b.json")
        scores = {q.quant_name: compute_quality_retention_score(q) for q in record.quants}
        self.assertGreater(scores["Q8_0"], scores["IQ3_M"])
        self.assertGreater(scores["UD-Q4_K_XL"], scores["IQ2_XXS"])

        frontier = compute_pareto_frontier(record.quants)
        self.assertIn("Q8_0", frontier)
        self.assertIn("UD-Q4_K_XL", frontier)

    def test_kv_cache_and_vram_offload_adaptation(self) -> None:
        record = load_benchmark_file(FIXTURES_DIR / "qwen3.5-9b.json")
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
        record = load_benchmark_file(FIXTURES_DIR / "nanbeige4.3-3b.json")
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

        modern_kld = parse_perplexity_output(
            "1       4.1138      0.02821 ± 0.01121       0.02080 ± 0.00302\n"
            "Mean PPL(Q) : 6.8176 ± 0.012\n"
            "Mean KL Divergence: 0.0198 ± 0.0008\n"
        )
        self.assertAlmostEqual(modern_kld["ppl"], 6.8176)
        self.assertAlmostEqual(modern_kld["kl_divergence"], 0.0198)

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
            compiled = ingest_all(FIXTURES_DIR, out_json, presets_dir, "https://test.local")
            self.assertEqual(compiled["summary"]["total_models"], 4)
            self.assertIn("8", compiled["gpu_tiers"])
            self.assertTrue((presets_dir / "qwen3.5-9b" / "Qwen3.5-9B-UD-Q4_K_XL.conf").exists())

            empty_dir = tmp_dir / "empty_bench"
            empty_dir.mkdir(parents=True, exist_ok=True)
            empty_compiled = ingest_all(empty_dir, tmp_dir / "empty.json", tmp_dir / "empty_presets", "https://test.local")
            self.assertEqual(empty_compiled["summary"]["total_models"], 0)
            self.assertEqual(empty_compiled["models"], [])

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

    def test_multidomain_vals_graders_and_scoring(self) -> None:
        tasks = json.loads((ROOT_DIR / "runner" / "eval_tasks.json").read_text(encoding="utf-8"))
        by_id = {t["id"]: t for t in tasks}
        self.assertEqual(len(tasks), 26)

        # Think-tag stripping + python exec
        self.assertTrue(evaluate_single_task(
            by_id["code-python-merge-4"],
            "<think>sort and merge</think>\n```python\ndef merge_intervals(intervals):\n"
            "    if not intervals:\n        return []\n"
            "    intervals = sorted(intervals)\n    out = [intervals[0]]\n"
            "    for s, e in intervals[1:]:\n        if s <= out[-1][1]:\n            out[-1][1] = max(out[-1][1], e)\n"
            "        else:\n            out.append([s, e])\n    return out\n```",
        ))

        # SQLite execution grader (read-only SELECT vs rejecting DML)
        self.assertTrue(evaluate_single_task(
            by_id["code-sqlite-exec-6"],
            "```sql\nSELECT quant_name, tg128_tps FROM benchmarks WHERE kl_divergence <= 0.05 ORDER BY tg128_tps DESC LIMIT 2;\n```",
        ))
        self.assertFalse(evaluate_single_task(
            by_id["code-sqlite-exec-6"],
            "DROP TABLE benchmarks;",
        ))

        # Math & logic matchers
        self.assertTrue(evaluate_single_task(by_id["math-probability-9"], "Total probability is 0.68."))
        self.assertFalse(evaluate_single_task(by_id["math-probability-9"], "0.52"))
        self.assertTrue(evaluate_single_task(by_id["reasoning-truth-11"], "Answer: Bob"))
        self.assertTrue(evaluate_single_task(by_id["reasoning-state-trace-13"], "After i=4 we get 46"))
        self.assertFalse(evaluate_single_task(by_id["reasoning-state-trace-13"], "After i=4 we get 42"))

        # IFEval Spanish writing constraints (valid vs forbidden phrase vs extra bullets)
        valid_es = (
            "- Reduce peso del modelo en VRAM manteniendo alta precisión.\n"
            "- Mide deriva de logits mediante KL-Divergence frente al modelo base.\n"
            "- Permite ejecutar modelos locales más rápido en hardware modesto."
        )
        self.assertTrue(evaluate_single_task(by_id["writing-ifeval-es-15"], valid_es))
        self.assertFalse(evaluate_single_task(by_id["writing-ifeval-es-15"], "Claro, aquí tienes:\n" + valid_es))

        # JSON list schema grader
        self.assertTrue(evaluate_single_task(
            by_id["agentic-multi-step-plan-24"],
            '[{"tool": "read_file", "path": "config.py"}, {"tool": "run_command", "cmd": "pytest"}]',
        ))

        # Snake HTML5 Coding Arena verifier (0-100 strict DOM & feature audit)
        good_snake_html = """<think>planning retro cyberpunk snake</think>
```html
<!DOCTYPE html>
<html>
<head><meta name="viewport" content="width=device-width, initial-scale=1.0"></head>
<body>
<canvas id="gameCanvas" width="400" height="400"></canvas>
<div id="score">0</div><div id="highScore">0</div>
<div id="gameOver">GAME OVER</div>
<button id="startBtn">Iniciar</button>
<button id="upBtn" class="touch-btn" data-dir="up">U</button>
<script>
const canvas = document.getElementById('gameCanvas');
const ctx = canvas.getContext('2d');
const audioCtx = new (window.AudioContext || window.webkitAudioContext)();
let particles = [], shake = 0, dir = {x: 1, y: 0};
let best = localStorage.getItem('snake_best') || 0;
localStorage.setItem('snake_best', best);
document.getElementById('startBtn').addEventListener('click', () => {
  audioCtx.resume();
  const o = audioCtx.createOscillator();
});
document.getElementById('upBtn').addEventListener('touchstart', () => {});
document.addEventListener('keydown', (e) => {
  if (e.key === 'ArrowUp' || e.key === 'w') { dir = {x: 0, y: -1}; }
});
function loop() {
  ctx.fillRect(0, 0, 400, 400);
  requestAnimationFrame(loop);
}
window.onload = loop;
</script>
</body>
</html>
```"""
        snake_res = evaluate_task_detailed(by_id["code-arena-snake-html-25"], good_snake_html)
        self.assertTrue(snake_res["passed"])
        self.assertGreaterEqual(snake_res["score"], 80.0)
        bad_snake_res = evaluate_task_detailed(by_id["code-arena-snake-html-25"], "<div>not a game</div>")
        self.assertFalse(bad_snake_res["passed"])
        self.assertLess(bad_snake_res["score"], 40.0)

        # Transactional KVStore full Python suite grader
        kv_code = """```python
class KVStore:
    def __init__(self):
        self._stack = [{}]

    def set(self, key: str, value: Any) -> None:
        self._stack[-1][key] = value

    def get(self, key: str) -> Any:
        for frame in reversed(self._stack):
            if key in frame:
                return frame[key]
        return None

    def delete(self, key: str) -> None:
        self._stack[-1][key] = None

    def count(self, value: Any) -> int:
        if value is None:
            return 0
        seen = {}
        for frame in self._stack:
            seen.update(frame)
        return sum(1 for v in seen.values() if v == value)

    def begin(self) -> None:
        self._stack.append({})

    def rollback(self) -> bool:
        if len(self._stack) <= 1:
            return False
        self._stack.pop()
        return True

    def commit(self) -> bool:
        if len(self._stack) <= 1:
            return False
        merged = {}
        for frame in self._stack:
            merged.update(frame)
        self._stack = [{k: v for k, v in merged.items() if v is not None}]
        return True
```"""
        kv_res = evaluate_task_detailed(by_id["code-arena-kv-store-26"], kv_code)
        self.assertTrue(kv_res["passed"])
        self.assertEqual(kv_res["score"], 100.0)

        # Intelligence index & overall score ("Puntaje General")
        record = load_benchmark_file(FIXTURES_DIR / "qwen3.5-9b.json")
        q8 = next(q for q in record.quants if q.quant_name == "Q8_0")
        iq2 = next(q for q in record.quants if q.quant_name == "IQ2_XXS")
        self.assertGreater(compute_intelligence_index(q8), compute_intelligence_index(iq2))
        self.assertGreater(compute_overall_score(q8), compute_overall_score(iq2))

    def test_http_server_submit_merge_and_auth(self) -> None:
        import os
        import threading
        import urllib.error
        import urllib.request

        os.environ["AI_PORTAL_QUIET_LOGS"] = "1"
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            bench_dir = tmp_dir / "benchmarks"
            bench_dir.mkdir(parents=True, exist_ok=True)
            shutil.copytree(FIXTURES_DIR, bench_dir, dirs_exist_ok=True)
            dist_dir = tmp_dir / "dist"
            dist_dir.mkdir(parents=True, exist_ok=True)
            (dist_dir / "index.html").write_text("<html><body>OK</body></html>", encoding="utf-8")
            (dist_dir / "models").mkdir(parents=True, exist_ok=True)
            (dist_dir / "models" / "index.html").write_text(
                "<html><body>DYNAMIC_MODEL_SHELL</body></html>", encoding="utf-8"
            )

            httpd, _state = create_server(
                host="127.0.0.1",
                port=0,
                benchmarks_dir=bench_dir,
                generated_json=tmp_dir / "generated.json",
                presets_dir=tmp_dir / "presets",
                dist_dir=dist_dir,
                site_url="https://ai-portal.prismabitetesting.xyz",
                api_key="secret-token",
            )
            port = httpd.server_address[1]
            thread = threading.Thread(target=httpd.serve_forever, daemon=True)
            thread.start()
            try:
                base_url = f"http://127.0.0.1:{port}"
                with urllib.request.urlopen(f"{base_url}/api/health", timeout=5) as resp:
                    health = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(health["status"], "ok")
                self.assertEqual(health["models_count"], 4)

                # Unauthorized submit returns 401
                sample_rec = json.loads((FIXTURES_DIR / "nanbeige4.3-3b.json").read_text(encoding="utf-8"))
                sample_rec["slug"] = "colab-test-model-7b"
                sample_rec["name"] = "Colab Test 7B"
                sample_rec["measurement_source"] = "colab_cuda_verified"

                unauth_req = urllib.request.Request(
                    f"{base_url}/api/benchmarks/submit",
                    data=json.dumps(sample_rec).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(unauth_req, timeout=5)
                self.assertEqual(ctx.exception.code, 401)
                ctx.exception.close()

                # Authorized submit persists & updates /api/benchmarks
                auth_req = urllib.request.Request(
                    f"{base_url}/api/benchmarks/submit",
                    data=json.dumps(sample_rec).encode("utf-8"),
                    headers={"Content-Type": "application/json", "Authorization": "Bearer secret-token"},
                    method="POST",
                )
                with urllib.request.urlopen(auth_req, timeout=5) as resp:
                    sub = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(sub["ok"])
                self.assertEqual(sub["action"], "created")
                self.assertEqual(sub["slug"], "colab-test-model-7b")

                with urllib.request.urlopen(f"{base_url}/api/benchmarks", timeout=5) as resp:
                    ds = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(ds["summary"]["total_models"], 5)
                self.assertTrue(any(m["slug"] == "colab-test-model-7b" for m in ds["models"]))

                # Submitting another quantizer (unsloth) for same quant_name preserves both variants
                unsloth_rec = json.loads(json.dumps(sample_rec))
                unsloth_rec["quants"] = [dict(sample_rec["quants"][1], quantizer="unsloth", hf_repo="unsloth/Colab-Test-7B-GGUF")]
                auth_req2 = urllib.request.Request(
                    f"{base_url}/api/benchmarks/submit",
                    data=json.dumps(unsloth_rec).encode("utf-8"),
                    headers={"Content-Type": "application/json", "Authorization": "Bearer secret-token"},
                    method="POST",
                )
                with urllib.request.urlopen(auth_req2, timeout=5) as resp:
                    sub2 = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(sub2["action"], "updated")
                self.assertEqual(sub2["quants_count"], 3)

                fetched = check_existing_benchmark_on_portal(base_url, "colab-test-model-7b")
                self.assertIsNotNone(fetched)
                self.assertEqual(fetched["slug"], "colab-test-model-7b")
                self.assertIsNone(check_existing_benchmark_on_portal(base_url, "missing-model-xyz"))

                # Dynamically submitted model route /models/<slug>/ serves the live shell (200 OK)
                with urllib.request.urlopen(f"{base_url}/models/colab-test-model-7b/?quant=Q8_0", timeout=5) as resp:
                    self.assertEqual(resp.status, 200)
                    self.assertEqual(resp.headers.get("Cache-Control"), "no-cache")
                    self.assertIn("DYNAMIC_MODEL_SHELL", resp.read().decode("utf-8"))

                # Unknown model slug still returns 404
                with self.assertRaises(urllib.error.HTTPError) as ctx_404:
                    urllib.request.urlopen(f"{base_url}/models/missing-model-xyz/", timeout=5)
                self.assertEqual(ctx_404.exception.code, 404)
                ctx_404.exception.close()
            finally:
                httpd.shutdown()
                httpd.server_close()

    def test_vending_sim_economics_and_hardware_profiles(self) -> None:
        # 1. Idle strategy burns daily rent ($500 -> $356)
        idle = VendingSimEnv()
        for _ in range(8):
            idle.execute_action({"action": "advance_day"})
        self.assertEqual(idle.net_worth(), 356.0)
        self.assertEqual(score_vending_episode(idle), 20.0)

        # 2. Smart operator grows $500 -> >$780 with bulk restock and price adjustment
        smart = VendingSimEnv()
        smart.execute_action({"action": "buy_stock", "sku": "energy_drink", "quantity": 60})
        smart.execute_action({"action": "buy_stock", "sku": "protein_bar", "quantity": 50})
        smart.execute_action({"action": "buy_stock", "sku": "espresso_shot", "quantity": 25})
        smart.execute_action({"action": "set_price", "sku": "espresso_shot", "price": 3.4})
        for d in range(8):
            if d in (2, 5):
                smart.execute_action({"action": "buy_stock", "sku": "espresso_shot", "quantity": 30})
            smart.execute_action({"action": "advance_day"})
        self.assertGreater(smart.net_worth(), 750.0)
        self.assertGreater(score_vending_episode(smart), 90.0)

        # 3. $1/$5 cost simulation & quantizer / GPU catalog / 32GB envelope helpers
        self.assertAlmostEqual(compute_simulated_api_cost_usd(500_000, 200_000), 1.5, places=4)
        self.assertEqual(infer_quantizer("unsloth/Qwen3.5-9B-GGUF"), "unsloth")
        self.assertEqual(infer_quantizer("bartowski/Qwen3.5-9B-GGUF"), "bartowski")
        h100 = match_gpu_catalog("NVIDIA H100 80GB HBM3")
        self.assertEqual(h100["bandwidth_gbps"], 3350.0)
        rec = load_benchmark_file(FIXTURES_DIR / "qwen3.5-9b.json")
        env = compute_32gb_envelope_info(rec.quants[0])
        self.assertTrue(env["fits_32gb_envelope"])

    def test_duplicate_benchmark_check_and_15s_prompt(self) -> None:
        existing = {
            "slug": "qwen3.5-4b",
            "updated_at": "2026-12-14",
            "measurement_source": "colab_cuda_verified",
            "quants": [
                {"quant_name": "Q4_K_M", "quantizer": "unsloth", "hf_repo": "unsloth/Qwen3.5-4B-GGUF"},
                {"quant_name": "Q8_0", "quantizer": "unsloth", "hf_repo": "unsloth/Qwen3.5-4B-GGUF"},
            ],
        }
        job = {
            "slug": "qwen3.5-4b",
            "hf_gguf_repo": "unsloth/Qwen3.5-4B-GGUF",
            "quants": [
                {"gguf_file": "Qwen3.5-4B-Q4_K_M.gguf"},
                {"gguf_file": "Qwen3.5-4B-IQ4_XS.gguf"},
            ],
        }
        matches = find_matching_variants(existing, job)
        self.assertEqual(matches, ["Q4_K_M (unsloth)"])

        # Overwrite / skip direct policies
        self.assertEqual(
            prompt_existing_benchmark(slug="qwen3.5-4b", existing=existing, matches=matches, on_exists="overwrite"),
            "run",
        )
        self.assertEqual(
            prompt_existing_benchmark(slug="qwen3.5-4b", existing=existing, matches=matches, on_exists="skip"),
            "skip",
        )
        # Interactive responses within timeout
        self.assertEqual(
            prompt_existing_benchmark(
                slug="qwen3.5-4b", existing=existing, matches=matches, wait_seconds=15, input_fn=lambda _: "s"
            ),
            "run",
        )
        self.assertEqual(
            prompt_existing_benchmark(
                slug="qwen3.5-4b", existing=existing, matches=matches, wait_seconds=15, input_fn=lambda _: ""
            ),
            "skip",
        )
        self.assertEqual(
            prompt_existing_benchmark(
                slug="qwen3.5-4b", existing=existing, matches=matches, wait_seconds=15, input_fn=lambda _: "c"
            ),
            "cancel",
        )

    def test_unclosed_think_rejection_and_vending_stop(self) -> None:
        from http.server import BaseHTTPRequestHandler, HTTPServer
        import threading

        tasks = json.loads((ROOT_DIR / "runner" / "eval_tasks.json").read_text(encoding="utf-8"))
        by_id = {t["id"]: t for t in tasks}

        # 1. Unclosed <think> containing scratchpad HTML/numbers must score 0 / FAIL
        unclosed_snake = "<think>draft:\n```html\n<!DOCTYPE html><html><canvas></canvas></html>\n```"
        snake_res = evaluate_task_detailed(by_id["code-arena-snake-html-25"], unclosed_snake)
        self.assertFalse(snake_res["passed"])
        self.assertEqual(snake_res["score"], 0.0)
        self.assertFalse(evaluate_single_task(by_id["reasoning-state-trace-13"], "<think>Wait maybe 46"))

        # 2. SSE server emitting only reasoning_content triggers unclosed_thinking & stops VendingSim after 2 turns
        call_count = 0

        class _UnclosedThinkHandler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                nonlocal call_count
                length = int(self.headers.get("Content-Length", "0") or 0)
                if length:
                    self.rfile.read(length)
                call_count += 1
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                events = [
                    {"choices": [{"delta": {"reasoning_content": "Thinking forever... <html>"}}]},
                    {"usage": {"prompt_tokens": 50, "completion_tokens": 16384}, "timings": {"predicted_per_second": 95.0}},
                ]
                for ev in events:
                    self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

            def log_message(self, _fmt: str, *_args: object) -> None:
                return

        srv = HTTPServer(("127.0.0.1", 0), _UnclosedThinkHandler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            url = f"http://127.0.0.1:{port}"
            sr = stream_chat_completion(url, [{"role": "user", "content": "hi"}], max_tokens=16384)
            self.assertTrue(sr.unclosed_thinking)
            self.assertEqual(sr.raw_combined, "")
            self.assertTrue(sr.error.startswith("UNCLOSED_THINK"))
            self.assertEqual(sr.gen_tps, 95.0)

            call_count = 0
            vres = run_vending_simulation(url, max_turns=12, max_tokens=16384)
            self.assertEqual(call_count, 2)
            self.assertEqual(vres["score"], 0.0)
            self.assertTrue(str(vres["error"]).startswith("UNCLOSED_THINK"))
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
