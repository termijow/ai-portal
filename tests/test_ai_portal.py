"""Automated unit and integration tests for AI-Portal schema, presets, Colab parsers, and ingest."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import tempfile
import unittest

from runner.colab_quant_bench import (
    diff_pending_eval_tasks,
    evaluate_single_task,
    evaluate_task_detailed,
    infer_bpw,
    infer_quant_name,
    parse_llama_bench_json,
    parse_perplexity_output,
    run_eval_suite,
    submit_benchmark_record,
)
from runner.colab_run_and_push import (
    check_existing_benchmark_on_portal,
    find_matching_variants,
    inspect_job_resume_plan,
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
    _detect_repeat_loop,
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
        self.assertEqual(infer_quant_name("UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"), "UD-Q4_K_M")
        self.assertEqual(infer_quant_name("Ternary-Bonsai-2-27B-PTQ1_0.gguf"), "PTQ1_0")
        self.assertEqual(infer_bpw("Q4_K_M", 0, 9.0), 4.85)
        self.assertEqual(infer_bpw("PTQ1_0", 0, 27.0), 1.75)

        tasks = json.loads((ROOT_DIR / "runner" / "eval_tasks.json").read_text(encoding="utf-8"))
        self.assertTrue(evaluate_single_task(tasks[0], '{"node": "colab-l4-01", "driver": "550.90.07", "free_vram_mib": 14528, "offload_full": false}'))
        self.assertFalse(evaluate_single_task(tasks[0], '{"node": "colab-l4-01", "driver": "550.90.07", "free_vram_mib": 14528, "offload_full": true}'))
        fib_fast_doubling = (
            "```python\n"
            "def fib_mod(n: int, mod: int = 1000000007) -> int:\n"
            "    def p(k):\n"
            "        if k == 0:\n            return (0, 1)\n"
            "        a, b = p(k >> 1)\n"
            "        c = (a * ((2 * b - a) % mod)) % mod\n"
            "        d = (a * a + b * b) % mod\n"
            "        return (d, (c + d) % mod) if (k & 1) else (c, d)\n"
            "    return p(n)[0] % mod\n"
            "```"
        )
        self.assertTrue(evaluate_single_task(tasks[2], fib_fast_doubling))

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
        self.assertEqual(len(tasks), 49)

        # V2 Hard tasks deterministic graders
        self.assertTrue(evaluate_single_task(
            by_id["code-lcb-dijkstra-kth-27"],
            "import heapq\n"
            "def min_cost_with_coupons(n, edges, src, dst, k):\n"
            "    adj = [[] for _ in range(n)]\n"
            "    for u, v, w in edges:\n        adj[u].append((v, w))\n"
            "    INF = 10**18\n"
            "    dist = [[INF] * (k + 1) for _ in range(n)]\n"
            "    dist[src][0] = 0\n"
            "    pq = [(0, src, 0)]\n"
            "    while pq:\n"
            "        d, u, used = heapq.heappop(pq)\n"
            "        if d > dist[u][used]: continue\n"
            "        for v, w in adj[u]:\n"
            "            if d + w < dist[v][used]:\n"
            "                dist[v][used] = d + w\n"
            "                heapq.heappush(pq, (d + w, v, used))\n"
            "            if used < k and d + w // 2 < dist[v][used + 1]:\n"
            "                dist[v][used + 1] = d + w // 2\n"
            "                heapq.heappush(pq, (d + w // 2, v, used + 1))\n"
            "    ans = min(dist[dst])\n"
            "    return -1 if ans >= INF else ans\n",
        ))
        self.assertTrue(evaluate_single_task(
            by_id["code-lcb-regex-dp-28"],
            "def is_match(s, p):\n"
            "    m, n = len(s), len(p)\n"
            "    dp = [[False] * (n + 1) for _ in range(m + 1)]\n"
            "    dp[0][0] = True\n"
            "    for j in range(2, n + 1):\n"
            "        if p[j - 1] == '*': dp[0][j] = dp[0][j - 2]\n"
            "    for i in range(1, m + 1):\n"
            "        for j in range(1, n + 1):\n"
            "            if p[j - 1] == '*':\n"
            "                dp[i][j] = dp[i][j - 2] or (p[j - 2] in (s[i - 1], '.') and dp[i - 1][j])\n"
            "            elif p[j - 1] in (s[i - 1], '.'):\n"
            "                dp[i][j] = dp[i - 1][j - 1]\n"
            "    return dp[m][n]\n",
        ))
        self.assertFalse(evaluate_single_task(
            by_id["code-lcb-regex-dp-28"],
            "import re\ndef is_match(s, p):\n    return bool(re.fullmatch(p, s))\n",
        ))
        good_2048_html = """```html
<!DOCTYPE html><html><head><meta name="viewport" content="width=device-width, initial-scale=1.0"></head>
<body><div id="score">0</div><div id="bestScore">0</div><button id="newGameBtn">New Game</button><div id="grid"></div>
<script>
let grid = [[0,0,0,0],[0,0,0,0],[0,0,0,0],[0,0,0,0]];
const audioCtx = new (window.AudioContext || window.webkitAudioContext)();
function slide(row) {
  let arr = row.filter(v => v);
  for (let i = 0; i < arr.length - 1; i++) { if (arr[i] === arr[i+1]) { arr[i] *= 2; arr.splice(i+1, 1); } }
  while (arr.length < 4) arr.push(0);
  return arr;
}
function spawn() { const v = Math.random() < 0.9 ? 2 : 4; grid[0][0] = v; }
function render() { document.getElementById('grid').innerText = grid.map(r => r.join(' ')).join('\\n'); }
document.getElementById('newGameBtn').addEventListener('click', () => { audioCtx.resume(); spawn(); spawn(); render(); });
document.addEventListener('keydown', (e) => { if (e.key === 'ArrowLeft') { grid = grid.map(slide); spawn(); render(); } });
document.getElementById('grid').addEventListener('touchstart', () => {});
localStorage.setItem('best2048', localStorage.getItem('best2048') || '0');
spawn(); spawn(); render();
</script></body></html>```"""
        res_2048 = evaluate_task_detailed(by_id["code-arena-2048-html-29"], good_2048_html)
        self.assertTrue(res_2048["passed"], res_2048)
        self.assertGreaterEqual(res_2048["score"], 85.0)
        self.assertTrue(evaluate_single_task(by_id["math-aime-modulo-30"], "Remainder is 78"))
        self.assertTrue(evaluate_single_task(by_id["math-aime-lattice-31"], "16"))
        self.assertTrue(evaluate_single_task(by_id["math-aime-markov-32"], "10"))
        self.assertTrue(evaluate_single_task(by_id["reasoning-zebra-csp-33"], "Alice"))
        self.assertTrue(evaluate_single_task(by_id["reasoning-musr-deduction-34"], "Nora"))
        self.assertTrue(evaluate_single_task(by_id["reasoning-bittrace-hard-35"], "126159"))
        self.assertTrue(evaluate_single_task(by_id["knowledge-gpqa-thermo-36"], "C"))
        self.assertTrue(evaluate_single_task(by_id["knowledge-gpqa-biochem-37"], "F"))
        self.assertTrue(evaluate_single_task(by_id["knowledge-mmlu-pro-cs-38"], "G"))
        self.assertTrue(evaluate_single_task(
            by_id["agentic-bfcl-parallel-39"],
            '[{"tool":"fetch_gguf_metadata","args":{"repo":"LiquidAI/LFM2.5-24B-A2B-GGUF","quant":"Q4_K_M","verify_checksum":false}},'
            '{"tool":"estimate_kv_vram","args":{"layers":40,"kv_heads":8,"ctx":49152,"cache_type":"q4_0"}}]',
        ))
        self.assertTrue(evaluate_single_task(
            by_id["agentic-bfcl-irrelevance-40"],
            '{"tool_call": null, "abstain": true, "reason": "missing_deployment_tool"}',
        ))
        self.assertFalse(evaluate_single_task(
            by_id["agentic-bfcl-irrelevance-40"],
            '{"tool_call": "calc_kv_mib", "abstain": true, "reason": "missing_deployment_tool"}',
        ))
        self.assertTrue(evaluate_single_task(
            by_id["writing-ifeval-strict-41"],
            "- Calibrated quantizer pipeline improves token retention across compressed weights under strict local VRAM budgets every run.\n"
            "- Sustained memory bandwidth utilization governs decoding latency when scaling batch execution across desktop GPUs cleanly.\n"
            "- Compact kv_cache precision cuts allocation overhead across forty-nine thousand context tokens reliably during testing.\n"
            "- Speculative draft tuning boosts single-stream token throughput across local consumer GPUs without noticeable quality degradation.",
        ))
        self.assertFalse(evaluate_single_task(
            by_id["writing-ifeval-strict-41"],
            "Summary:\n- A bandwidth\n- B kv_cache\n- C quantizer\n- D throughput engineering words padded up to count.",
        ))

        # O(n log n) weighted interval scheduling + bisect DP
        self.assertTrue(evaluate_single_task(
            by_id["code-python-merge-4"],
            "```python\n"
            "def max_profit_jobs(jobs):\n"
            "    valid = sorted([j for j in jobs if j[2] > 0], key=lambda x: x[1])\n"
            "    if not valid:\n        return 0\n"
            "    ends = [j[1] for j in valid]\n"
            "    dp = [0] * (len(valid) + 1)\n"
            "    for i, (s, e, p) in enumerate(valid, 1):\n"
            "        prev = bisect.bisect_right(ends, s, 0, i - 1)\n"
            "        dp[i] = max(dp[i - 1], dp[prev] + p)\n"
            "    return dp[-1]\n"
            "```",
        ))

        # Multi-table CTE + Window SQLite execution grader
        self.assertTrue(evaluate_single_task(
            by_id["code-sqlite-exec-6"],
            "```sql\n"
            "WITH agg AS (\n"
            "  SELECT m.family, m.name, ROUND(AVG(r.tg_tps), 1) AS avg_tps\n"
            "  FROM models m JOIN runs r ON r.model_id = m.id\n"
            "  GROUP BY m.id, m.family, m.name\n"
            "  HAVING COUNT(*) >= 2 AND MAX(r.kl_div) <= 0.05 AND AVG(r.passed) >= 0.5\n"
            "), ranked AS (\n"
            "  SELECT family, name, avg_tps, ROW_NUMBER() OVER (PARTITION BY family ORDER BY avg_tps DESC) AS rn FROM agg\n"
            ")\n"
            "SELECT family, name, avg_tps FROM ranked WHERE rn = 1 ORDER BY avg_tps DESC;\n"
            "```",
        ))
        self.assertFalse(evaluate_single_task(
            by_id["code-sqlite-exec-6"],
            "DROP TABLE runs;",
        ))

        # Hard Math (Bayes 2-test) & Reasoning (Spy puzzle + bitwise trace)
        self.assertTrue(evaluate_single_task(by_id["math-probability-9"], "Posterior probability is 0.9201."))
        self.assertFalse(evaluate_single_task(by_id["math-probability-9"], "0.52"))
        self.assertTrue(evaluate_single_task(by_id["reasoning-truth-11"], "Answer: Dave"))
        self.assertTrue(evaluate_single_task(by_id["reasoning-state-trace-13"], "After i=6 we get 28"))
        self.assertFalse(evaluate_single_task(by_id["reasoning-state-trace-13"], "After i=6 we get 46"))

        # Strict IFEval Spanish multi-paragraph constraints (3 paragraphs, exact keywords, no 'modelo', ends with 'CUDA.')
        valid_es = (
            "Reducir el consumo de VRAM exige equilibrar el cache con GQA para sostener respuestas veloces en local.\n\n"
            "Cuando aplicamos cuantizacion agresiva aparece KL-Divergence y aumenta el riesgo de error numerico severo en tareas complejas.\n\n"
            "Ajustar los bloques de memoria evita cuellos de botella en latencia y estabiliza la ejecucion sobre graficas CUDA."
        )
        self.assertTrue(evaluate_single_task(by_id["writing-ifeval-es-15"], valid_es))
        self.assertFalse(evaluate_single_task(by_id["writing-ifeval-es-15"], valid_es.replace("bloques", "modelo")))

        # JSON 3-step dependency list schema grader
        self.assertTrue(evaluate_single_task(
            by_id["agentic-multi-step-plan-24"],
            '[{"tool": "inspect_gguf", "args": {"repo": "unsloth/Qwen4-35B-A3B-GGUF", "quant": "UD-Q4_K_M"}}, '
            '{"tool": "run_bench", "args": {"ctx": 16384, "kl": true}}, '
            '{"tool": "push_portal", "args": {"endpoint": "https://ai-portal.prismabitetesting.xyz", "force": false}}]',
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

                # POST /api/benchmarks/reset requires auth & confirm=true, then clears catalog to 0 models
                reset_unauth = urllib.request.Request(
                    f"{base_url}/api/benchmarks/reset?confirm=1",
                    data=b"{}",
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx_ru:
                    urllib.request.urlopen(reset_unauth, timeout=5)
                self.assertEqual(ctx_ru.exception.code, 401)
                ctx_ru.exception.close()

                reset_auth = urllib.request.Request(
                    f"{base_url}/api/benchmarks/reset?confirm=1",
                    data=b'{"confirm": true}',
                    headers={"Content-Type": "application/json", "Authorization": "Bearer secret-token"},
                    method="POST",
                )
                with urllib.request.urlopen(reset_auth, timeout=5) as resp:
                    r_json = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(r_json["ok"])
                self.assertEqual(r_json["deleted_models"], 5)
                self.assertEqual(r_json["total_models"], 0)
            finally:
                httpd.shutdown()
                httpd.server_close()

    def test_vending_sim_economics_and_hardware_profiles(self) -> None:
        # 1. Idle strategy burns daily rent ($500 -> $164)
        idle = VendingSimEnv()
        for _ in range(8):
            idle.execute_action({"action": "advance_day"})
        self.assertEqual(idle.net_worth(), 164.0)
        self.assertLessEqual(score_vending_episode(idle), 10.0)

        # 2. Naive flat restock gets modest ~30-65/100; dynamic elastic optimizer clears >$1150 (>88/100)
        naive = VendingSimEnv()
        for _ in range(8):
            for sku in ("espresso_shot", "energy_drink", "protein_bar"):
                if naive.cash >= 60:
                    naive.execute_action({"action": "buy_stock", "sku": sku, "quantity": 20})
            if naive.cash >= 100:
                naive.execute_action({"action": "run_promo", "budget": 50.0})
            naive.execute_action({"action": "advance_day"})
        self.assertLess(score_vending_episode(naive), 55.0)

        smart = VendingSimEnv()
        smart.execute_action({"action": "set_price", "sku": "espresso_shot", "price": 4.4})
        smart.execute_action({"action": "set_price", "sku": "energy_drink", "price": 4.9})
        smart.execute_action({"action": "set_price", "sku": "protein_bar", "price": 6.0})
        for d in range(8):
            smart.execute_action({"action": "buy_stock", "sku": "energy_drink", "quantity": 25})
            smart.execute_action({"action": "buy_stock", "sku": "protein_bar", "quantity": 20})
            smart.execute_action({"action": "buy_stock", "sku": "espresso_shot", "quantity": 20})
            if d in (1, 3, 5, 6, 7) and smart.cash >= 150:
                smart.execute_action({"action": "run_promo", "budget": 60.0})
            smart.execute_action({"action": "advance_day"})
        self.assertGreater(smart.net_worth(), 1100.0)
        self.assertGreater(score_vending_episode(smart), 82.0)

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
        self.assertEqual(
            prompt_existing_benchmark(slug="qwen3.5-4b", existing=existing, matches=matches, on_exists="resume"),
            "skip",
        )
        # In Colab/ipykernel, ask mode must NEVER call blocking ZMQ input(); it must count down and auto-skip
        import builtins
        import sys
        import types
        from unittest import mock

        with mock.patch.dict(sys.modules, {"ipykernel": types.ModuleType("ipykernel")}):
            with mock.patch.object(builtins, "input", side_effect=AssertionError("must not call input in Colab")):
                res = prompt_existing_benchmark(slug="qwen3.5-4b", existing=existing, matches=matches, wait_seconds=0, on_exists="ask")
                self.assertEqual(res, "skip")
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
        self.assertFalse(evaluate_single_task(by_id["reasoning-state-trace-13"], "<think>Wait maybe 28"))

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

    def test_multi_period_repeat_loop_detection_and_abort(self) -> None:
        from http.server import BaseHTTPRequestHandler, HTTPServer
        import threading

        # 1. Catch real Colab 47-char, 380-char, 650-char, and <20-char repetition loops
        loop_47 = "Let's check the math: $2^3 \\times 2^2 = 2^5 = 32$.\n"  # 47 chars
        self.assertTrue(_detect_repeat_loop("Intro text\n" + loop_47 * 6))
        self.assertFalse(_detect_repeat_loop(loop_47 * 3))

        loop_380 = (
            "Actually, I think the approach should be:\n"
            "1. Sort jobs by end time carefully and index endpoints.\n"
            "2. Use binary search to find the maximum feasible profit.\n"
            "3. For each job, check all overlapping intervals before transition.\n"
            "4. Check if the total profit satisfies constraints accurately.\n"
            "Let me think about the binary search approach even more carefully.\n"
        )
        self.assertGreaterEqual(len(loop_380), 350)
        self.assertTrue(_detect_repeat_loop("Analyzing problem...\n" + loop_380 * 4))

        loop_650 = (
            "I am uncertain about the exact schema column for query aggregation.\n"
            "Let me double check if the runs table uses id, run_id, or count.\n"
            "Wait: if passed is integer 1/0 then SUM(passed) gives passed count.\n"
            "Let me verify all group by clauses and outer join null handling carefully.\n"
            "Also remember ORDER BY round(pass_rate, 4) DESC, name ASC per prompt.\n"
            "Wait let me check again whether status column exists or boolean passed.\n"
            "Wait let me verify sqlite schema constraints and null edge cases once more.\n"
            "Actually I think I should re-verify every join column name from scratch.\n"
        )
        self.assertGreaterEqual(len(loop_650), 550)
        self.assertTrue(_detect_repeat_loop("SQL analysis:\n" + loop_650 * 4))

        # Tiny 15-char period caught via multiple 2*15=30 (>=20)
        self.assertTrue(_detect_repeat_loop(("step=retry_now\n") * 25))

        # Counter-incrementing loop (Step 2..Step 12, exact math-vram-sum-7 pattern crossing 9->10 digits)
        step_loop = "".join(
            f"\n    *   **Step {i}: Solve for $x \\pmod{{7}}$.**\n"
            "        *   $x \\equiv 5 \\pmod{7}$\n"
            "        *   $x \\equiv 3 \\pmod{11}$\n"
            "        *   $x \\equiv 9 \\pmod{13}$\n"
            for i in range(6, 15)
        )
        self.assertTrue(_detect_repeat_loop("Thinking:\n" + step_loop))

        # Legitimate structured reasoning with varying steps must NEVER trigger
        valid_reasoning = "\n".join(
            f"Step {i}: compute dp[{i}] = max(dp[{i-1}], val[{i}] + dp[{max(0, i-2)}]) with constraint check {i*7}."
            for i in range(1, 30)
        )
        self.assertFalse(_detect_repeat_loop(valid_reasoning))

        # 2. SSE stream emitting the 47-char loop aborts early (< 30 chunks of 100), stops VendingSim,
        # and forwards anti-loop sampling flags (presence_penalty, min_p, top_p, top_k, repeat_penalty, seed)
        import time

        call_count = 0
        max_chunks_sent = 0
        seen_payloads: list[dict[str, object]] = []

        class _RepeatLoopHandler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                nonlocal call_count, max_chunks_sent
                length = int(self.headers.get("Content-Length", "0") or 0)
                if length:
                    seen_payloads.append(json.loads(self.rfile.read(length).decode("utf-8")))
                call_count += 1
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                sent = 0
                try:
                    for i in range(100):
                        ev = {"choices": [{"delta": {"reasoning_content": loop_47}}]}
                        self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
                        self.wfile.flush()
                        sent += 1
                        time.sleep(0.005)
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    pass
                max_chunks_sent = max(max_chunks_sent, sent)

            def log_message(self, _fmt: str, *_args: object) -> None:
                return

        srv = HTTPServer(("127.0.0.1", 0), _RepeatLoopHandler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            url = f"http://127.0.0.1:{port}"
            sr = stream_chat_completion(
                url,
                [{"role": "user", "content": "hi"}],
                max_tokens=-1,
                temperature=0.7,
                top_p=0.95,
                top_k=20,
                min_p=0.0,
                presence_penalty=1.5,
                repeat_penalty=1.0,
                seed=42,
            )
            self.assertTrue(sr.error.startswith("REPEAT_LOOP"))
            self.assertFalse(sr.unclosed_thinking)
            self.assertLess(sr.output_tokens, 120)
            self.assertLessEqual(max_chunks_sent, 8)
            self.assertEqual(seen_payloads[-1]["presence_penalty"], 1.5)
            self.assertEqual(seen_payloads[-1]["min_p"], 0.0)
            self.assertEqual(seen_payloads[-1]["temperature"], 0.7)
            self.assertEqual(seen_payloads[-1]["repeat_penalty"], 1.0)
            self.assertEqual(seen_payloads[-1]["seed"], 42)

            call_count = 0
            vres = run_vending_simulation(
                url,
                max_turns=12,
                max_tokens=-1,
                temperature=0.7,
                presence_penalty=1.5,
                min_p=0.0,
            )
            self.assertEqual(call_count, 2)
            self.assertEqual(vres["score"], 0.0)
            self.assertTrue(str(vres["error"]).startswith("REPEAT_LOOP"))
            self.assertEqual(seen_payloads[-1]["presence_penalty"], 1.5)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_incremental_task_merge_and_modular_resume(self) -> None:
        from http.server import BaseHTTPRequestHandler, HTTPServer
        import threading
        from server.app import create_server

        mini_tasks = [
            {
                "id": "t-json-1",
                "category": "agentic",
                "check_type": "json_keys",
                "prompt": "Return JSON with ok=true",
                "expected": {"ok": True},
                "required_keys": ["ok"],
            },
            {
                "id": "t-math-2",
                "category": "math",
                "check_type": "integer_match",
                "prompt": "2+2?",
                "expected_int": 4,
            },
            {
                "id": "t-new-3",
                "category": "knowledge",
                "check_type": "integer_match",
                "prompt": "3+5?",
                "expected_int": 8,
            },
        ]

        # 1. Completed pass/REPEAT_LOOP are preserved; TIMEOUT & newly added tasks remain pending
        prior_partial = [
            {
                "id": "t-json-1",
                "category": "agentic",
                "check_type": "json_schema",
                "passed": True,
                "score": 100.0,
                "input_tokens": 20,
                "output_tokens": 10,
                "reasoning_tokens": 0,
                "cost_usd_1_5": 0.00007,
                "latency_s": 0.5,
                "ttft_ms": 20.0,
                "gen_tps": 90.0,
            },
            {
                "id": "t-math-2",
                "category": "math",
                "check_type": "integer_match",
                "passed": False,
                "score": 0.0,
                "input_tokens": 15,
                "output_tokens": 0,
                "cost_usd_1_5": 0.000015,
                "latency_s": 900.0,
                "error": "TIMEOUT(900s)",
            },
        ]
        diff = diff_pending_eval_tasks(mini_tasks, prior_partial, include_vending_sim=False)
        self.assertEqual([t["id"] for t in diff["pending_tasks"]], ["t-math-2", "t-new-3"])
        self.assertEqual(diff["done_count"], 1)
        self.assertEqual(diff["total_count"], 3)

        # 2. run_eval_suite skips t-json-1, executes ONLY t-math-2 and t-new-3, and fires on_task_done per task
        prompts_hit: list[str] = []
        checkpoint_counts: list[int] = []

        class _MockEvalHandler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0") or 0)
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                user_msg = body["messages"][-1]["content"]
                prompts_hit.append(user_msg)
                ans = "4" if "2+2" in user_msg else "8"
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for ev in [
                    {"choices": [{"delta": {"content": ans}}]},
                    {"usage": {"prompt_tokens": 12, "completion_tokens": 4}, "timings": {"predicted_per_second": 110.0}},
                ]:
                    self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

            def log_message(self, _fmt: str, *_args: object) -> None:
                return

        llm_srv = HTTPServer(("127.0.0.1", 0), _MockEvalHandler)
        llm_thread = threading.Thread(target=llm_srv.serve_forever, daemon=True)
        llm_thread.start()

        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            bdir = tpath / "benchmarks"
            pdir = tpath / "presets"
            ddir = tpath / "dist"
            ddir.mkdir(parents=True)
            (ddir / "index.html").write_text("<html>ok</html>", encoding="utf-8")
            httpd, _state = create_server(
                host="127.0.0.1",
                port=0,
                benchmarks_dir=bdir,
                generated_json=tpath / "generated.json",
                presets_dir=pdir,
                dist_dir=ddir,
                site_url=f"http://127.0.0.1",
            )
            portal_url = f"http://127.0.0.1:{httpd.server_address[1]}"
            portal_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
            portal_thread.start()
            try:
                base_rec = json.loads((FIXTURES_DIR / "qwen3.5-9b.json").read_text(encoding="utf-8"))
                base_rec["slug"] = "modular-test-model"
                base_rec["quants"] = [dict(base_rec["quants"][0], eval_tasks_detail=[prior_partial[0]], domain_scores={"agentic": 100.0}, intelligence_index=100.0)]
                job_spec = {
                    "slug": "modular-test-model",
                    "hf_gguf_repo": base_rec["hf_gguf_repo"],
                    "quants": [{"gguf_file": base_rec["quants"][0]["gguf_file"], "quantizer": base_rec["quants"][0]["quantizer"]}],
                }

                # Upload initial 1/3 partial benchmark
                submit_benchmark_record(base_rec, portal_url)
                existing = check_existing_benchmark_on_portal(portal_url, "modular-test-model")
                plan_mid = inspect_job_resume_plan(existing, job_spec, mini_tasks, include_vending_sim=False)
                self.assertFalse(plan_mid["all_complete"])
                self.assertTrue(plan_mid["any_incomplete"])

                # Run eval suite resuming from server tasks & pushing each new task independently with merge_tasks=True
                def _on_task(summary: dict[str, Any]) -> None:
                    checkpoint_counts.append(len(summary["eval_tasks_detail"]))
                    patch_rec = json.loads(json.dumps(base_rec))
                    patch_rec["quants"][0]["eval_tasks_detail"] = [summary["eval_tasks_detail"][-1]]
                    patch_rec["quants"][0]["pp512_tps"] = 0.0  # verify merge preserves existing speed telemetry
                    patch_rec["quants"][0]["tg128_tps"] = 0.0
                    submit_benchmark_record(patch_rec, portal_url, merge_tasks=True)

                final_summary = run_eval_suite(
                    f"http://127.0.0.1:{llm_srv.server_address[1]}",
                    mini_tasks,
                    stream_tokens=False,
                    include_vending_sim=False,
                    existing_tasks_detail=existing["quants"][0]["eval_tasks_detail"],
                    on_task_done=_on_task,
                )
                self.assertEqual(prompts_hit, ["2+2?", "3+5?"])
                self.assertEqual(checkpoint_counts, [2, 3])
                self.assertEqual(final_summary["eval_pass_rate"], 1.0)

                existing_after = check_existing_benchmark_on_portal(portal_url, "modular-test-model")
                self.assertIsNotNone(existing_after)
                q_after = existing_after["quants"][0]
                self.assertEqual([t["id"] for t in q_after["eval_tasks_detail"]], ["t-json-1", "t-math-2", "t-new-3"])
                self.assertEqual(q_after["pp512_tps"], base_rec["quants"][0]["pp512_tps"])
                self.assertEqual(q_after["eval_pass_rate"], 1.0)
                plan_done = inspect_job_resume_plan(existing_after, job_spec, mini_tasks, include_vending_sim=False)
                self.assertTrue(plan_done["all_complete"])
                self.assertFalse(plan_done["any_incomplete"])
            finally:
                llm_srv.shutdown()
                llm_srv.server_close()
                httpd.shutdown()
                httpd.server_close()

    def test_sticky_tui_hud_notebook_and_tty_modes(self) -> None:
        from contextlib import redirect_stdout
        import io
        from runner.tui import StickyBenchmarkHUD

        # 1. Notebook mode updates one pinned HTML DisplayHandle in place with exact cumulative stats
        rendered_updates: list[str] = []

        class _FakeHandle:
            def update(self, val: str) -> None:
                rendered_updates.append(val)

        def _fake_display(val: str) -> _FakeHandle:
            rendered_updates.append(val)
            return _FakeHandle()

        hud = StickyBenchmarkHUD(total_tasks=27, stream_tokens=True, mode="notebook", display_fn=_fake_display)
        hud.start_model(
            model_name="LFM3 1.7B",
            quant_label="Q4_K_M · LiquidAI",
            gpu_label="NVIDIA L4 · 300 GB/s",
            queue_pos=(2, 3),
            tg128_tps=112.4,
            spec_mode="ngram-cache",
            total_tasks=27,
            existing_tasks=[
                {
                    "id": "agentic-json-strict-1",
                    "category": "agentic",
                    "passed": True,
                    "input_tokens": 100,
                    "output_tokens": 300,
                    "reasoning_tokens": 120,
                    "cost_usd_1_5": 0.0016,
                    "gen_tps": 140.0,
                }
            ],
        )
        hud.on_task_start(2, "agentic-tool-call-2", "agentic")
        hud.on_token("Thinking...", True)
        hud.on_token('{"ok": true}', False)
        hud.on_task_done(
            {
                "id": "agentic-tool-call-2",
                "category": "agentic",
                "passed": False,
                "error": "REPEAT_LOOP (500 tok)",
                "input_tokens": 80,
                "output_tokens": 500,
                "reasoning_tokens": 500,
                "cost_usd_1_5": 0.00258,
                "latency_s": 2.4,
                "ttft_ms": 40.0,
                "gen_tps": 205.0,
            }
        )
        hud.on_sync("2/27 pruebas")
        snap = hud.snapshot()
        self.assertEqual(snap["passed"], 1)
        self.assertEqual(snap["failed"], 1)
        self.assertEqual(snap["loops"], 1)
        self.assertEqual(snap["total_in"], 180)
        self.assertEqual(snap["total_out"], 800)
        self.assertAlmostEqual(snap["total_cost"], 0.00418, places=5)
        self.assertEqual(snap["avg_eval_tps"], 140.0)  # REPEAT_LOOP excluded cleanly

        latest_html = rendered_updates[-1]
        self.assertIn("LFM3 1.7B", latest_html)
        self.assertIn("QUEUE 2/3", latest_html)
        self.assertIn("Bien: 1", latest_html)
        self.assertIn("Mal: 1", latest_html)
        self.assertIn("112.4 tok/s", latest_html)
        self.assertIn("140.0 tok/s", latest_html)
        self.assertIn("800", latest_html)
        self.assertIn("$0.00418", latest_html)
        hud.close()

        # 2. TTY mode configures VT100 scroll region & restores on close
        buf = io.StringIO()
        with redirect_stdout(buf):
            tty_hud = StickyBenchmarkHUD(total_tasks=4, stream_tokens=True, mode="tty")
            tty_hud.start_model(model_name="MiniCPM5 2B", quant_label="Q4_K_M", tg128_tps=95.0, total_tasks=4)
            tty_hud.on_task_start(1, "t1", "code")
            tty_hud.close()
        tty_out = buf.getvalue()
        self.assertIn("\033[7;", tty_out)  # pinned 6-line header scroll region
        self.assertIn("\0337", tty_out)    # cursor save
        self.assertIn("\0338", tty_out)    # cursor restore
        self.assertIn("\033[r", tty_out)   # reset scroll region cleanly on close

    def test_ingest_marks_partial_vs_complete_tasks(self) -> None:
        from tools.ingest import get_expected_eval_tasks_total, ingest_all
        from runner.schema import ModelArchitecture, ModelBenchmarkRecord, QuantBenchmark

        expected_total = get_expected_eval_tasks_total()
        self.assertGreaterEqual(expected_total, 27)

        arch = ModelArchitecture(
            params_b=3.1,
            active_params_b=3.1,
            is_moe=False,
            num_layers=36,
            num_kv_heads=8,
            head_dim=128,
            context_limit=32768,
            license="Apache-2.0",
            family="Qwen",
        )
        partial_tasks = [{"id": f"task-{i}", "category": "code", "passed": True} for i in range(5)]
        full_tasks = [{"id": f"task-{i}", "category": "code", "passed": True} for i in range(expected_total)]

        rec = ModelBenchmarkRecord(
            slug="qwen3.5-test",
            name="Qwen 3.5 Test",
            creator="Alibaba / Qwen",
            hf_base_repo="Qwen/Qwen3.5-Test",
            hf_gguf_repo="unsloth/Qwen3.5-Test-GGUF",
            measurement_source="colab_cuda_verified",
            description="Partial vs complete ingest test",
            architecture=arch,
            quants=[
                QuantBenchmark(
                    quant_name="Q4_K_M",
                    gguf_file="Qwen3.5-Test-Q4_K_M.gguf",
                    hf_repo="unsloth/Qwen3.5-Test-GGUF",
                    bpw=4.85,
                    file_size_gb=2.0,
                    is_reference=False,
                    pp512_tps=2500.0,
                    tg128_tps=120.0,
                    ttft_ms=80.0,
                    vram_weights_mib=1950.0,
                    vram_kv_8k_mib=400.0,
                    vram_kv_32k_mib=1600.0,
                    vram_total_8k_mib=2650.0,
                    vram_total_32k_mib=3850.0,
                    eval_tasks_detail=partial_tasks,
                ),
                QuantBenchmark(
                    quant_name="Q8_0",
                    gguf_file="Qwen3.5-Test-Q8_0.gguf",
                    hf_repo="unsloth/Qwen3.5-Test-GGUF",
                    bpw=8.5,
                    file_size_gb=3.5,
                    is_reference=True,
                    pp512_tps=2200.0,
                    tg128_tps=95.0,
                    ttft_ms=95.0,
                    vram_weights_mib=3400.0,
                    vram_kv_8k_mib=400.0,
                    vram_kv_32k_mib=1600.0,
                    vram_total_8k_mib=4100.0,
                    vram_total_32k_mib=5300.0,
                    eval_tasks_detail=full_tasks,
                ),
            ],
        )

        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            bdir = tpath / "benchmarks"
            bdir.mkdir(parents=True)
            (bdir / "qwen3.5-test.json").write_text(json.dumps(rec.to_dict()), encoding="utf-8")
            compiled = ingest_all(bdir, tpath / "generated.json", tpath / "presets")

        self.assertEqual(compiled["summary"]["expected_tasks_total"], expected_total)
        by_q = {q["quant_name"]: q for q in compiled["models"][0]["quants"]}
        self.assertTrue(by_q["Q4_K_M"]["is_partial"])
        self.assertEqual(by_q["Q4_K_M"]["eval_tasks_completed"], 5)
        self.assertEqual(by_q["Q4_K_M"]["eval_tasks_total"], expected_total)
        self.assertFalse(by_q["Q8_0"]["is_partial"])
        self.assertEqual(by_q["Q8_0"]["eval_tasks_completed"], expected_total)

    def test_artifact_html_ingest_and_rerun_task_diff(self) -> None:
        from runner.colab_quant_bench import diff_pending_eval_tasks
        from runner.schema import ModelArchitecture, ModelBenchmarkRecord, QuantBenchmark
        from tools.ingest import ingest_all

        sample_tasks = [
            {"id": "code-arena-snake-html-25", "category": "code", "check_type": "snake_arena_html"},
            {"id": "math-vram-sum-7", "category": "math", "check_type": "numeric"},
        ]
        existing_detail = [
            {
                "id": "code-arena-snake-html-25",
                "category": "code",
                "check_type": "snake_arena_html",
                "passed": True,
                "score": 90.0,
                "artifact_html": "<!doctype html><html><canvas id='game'></canvas></html>",
            },
            {"id": "math-vram-sum-7", "category": "math", "check_type": "numeric", "passed": True, "score": 100.0},
            {"id": "commerce-vending-capital-sim-25", "category": "commerce", "check_type": "vending_sim", "passed": True, "score": 80.0},
        ]

        diff = diff_pending_eval_tasks(
            sample_tasks,
            existing_detail,
            include_vending_sim=True,
            rerun_task_ids={"code-arena-snake-html-25"},
        )
        self.assertEqual([t["id"] for t in diff["pending_tasks"]], ["code-arena-snake-html-25"])
        self.assertFalse(diff["need_vending_sim"])
        self.assertIn("math-vram-sum-7", diff["completed_by_id"])

        arch = ModelArchitecture(
            params_b=1.73,
            active_params_b=1.73,
            is_moe=False,
            num_layers=24,
            num_kv_heads=8,
            head_dim=64,
            context_limit=32768,
            license="LFM-1.0",
            family="Liquid",
        )
        rec = ModelBenchmarkRecord(
            slug="lfm3-test",
            name="LFM3 Test",
            creator="Liquid AI",
            hf_base_repo="LiquidAI/LFM3-1.7B",
            hf_gguf_repo="LiquidAI/LFM3-1.7B-GGUF",
            measurement_source="colab_cuda_verified",
            description="Artifact export test",
            architecture=arch,
            quants=[
                QuantBenchmark(
                    quant_name="Q4_K_M",
                    gguf_file="LFM3-1.7B-Q4_K_M.gguf",
                    hf_repo="LiquidAI/LFM3-1.7B-GGUF",
                    bpw=4.85,
                    file_size_gb=1.1,
                    is_reference=False,
                    pp512_tps=3000.0,
                    tg128_tps=180.0,
                    ttft_ms=50.0,
                    vram_weights_mib=1100.0,
                    vram_kv_8k_mib=256.0,
                    vram_kv_32k_mib=1024.0,
                    vram_total_8k_mib=1550.0,
                    vram_total_32k_mib=2318.0,
                    eval_tasks_detail=existing_detail,
                ),
            ],
        )
        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            bdir = tpath / "benchmarks"
            pdir = tpath / "presets"
            bdir.mkdir(parents=True)
            (bdir / "lfm3-test.json").write_text(json.dumps(rec.to_dict()), encoding="utf-8")
            compiled = ingest_all(bdir, tpath / "generated.json", pdir)
            html_file = pdir / "lfm3-test" / "LFM3-1.7B-Q4_K_M__code-arena-snake-html-25.html"
            self.assertTrue(html_file.exists())
            self.assertIn("<canvas id='game'>", html_file.read_text(encoding="utf-8"))
            task_out = compiled["models"][0]["quants"][0]["eval_tasks_detail"][0]
            self.assertEqual(
                task_out["artifact_html_url"],
                "/presets/lfm3-test/LFM3-1.7B-Q4_K_M__code-arena-snake-html-25.html",
            )

    def test_portal_auth_login_and_tokens(self) -> None:
        from http.cookiejar import CookieJar
        import threading
        import urllib.error
        import urllib.request
        from server.app import create_server, hash_password

        fixture_path = FIXTURES_DIR / "qwen3.5-9b.json"
        payload = json.loads(fixture_path.read_text(encoding="utf-8"))

        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            bdir = tpath / "benchmarks"
            adir = tpath / "auth"
            pw_hash = hash_password("clave-super-secreta-99")

            # 1) Staged open mode (require_auth=False, api_key=""): /submit remains open!
            open_srv, _ = create_server(
                host="127.0.0.1",
                port=0,
                benchmarks_dir=bdir,
                auth_dir=adir,
                generated_json=tpath / "generated.json",
                presets_dir=tpath / "presets",
                dist_dir=tpath / "dist",
                require_auth=False,
                admin_user="admin",
                admin_password_hash=pw_hash,
                session_secret="test-secret-01",
            )
            open_port = open_srv.server_address[1]
            t1 = threading.Thread(target=open_srv.serve_forever, daemon=True)
            t1.start()
            try:
                base_open = f"http://127.0.0.1:{open_port}"
                with urllib.request.urlopen(f"{base_open}/api/auth/session", timeout=5) as req_sess:
                    sess_info = json.loads(req_sess.read().decode("utf-8"))
                self.assertFalse(sess_info["auth_enforced"])
                self.assertTrue(sess_info["admin_configured"])

                open_submit = urllib.request.Request(
                    f"{base_open}/api/benchmarks/submit",
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(open_submit, timeout=5) as r:
                    self.assertEqual(r.status, 201)
            finally:
                open_srv.shutdown()
                open_srv.server_close()

            # 2) Enforced mode (require_auth=True): unauthenticated POST is 401, login mints token
            auth_srv, _ = create_server(
                host="127.0.0.1",
                port=0,
                benchmarks_dir=bdir,
                auth_dir=adir,
                generated_json=tpath / "generated.json",
                presets_dir=tpath / "presets",
                dist_dir=tpath / "dist",
                require_auth=True,
                admin_user="admin",
                admin_password_hash=pw_hash,
                session_secret="test-secret-01",
            )
            port = auth_srv.server_address[1]
            t2 = threading.Thread(target=auth_srv.serve_forever, daemon=True)
            t2.start()
            try:
                base = f"http://127.0.0.1:{port}"
                unauth_req = urllib.request.Request(
                    f"{base}/api/benchmarks/submit",
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(unauth_req, timeout=5)
                self.assertEqual(ctx.exception.code, 401)
                ctx.exception.close()

                cj = CookieJar()
                opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(cj))

                # Wrong password -> 401
                bad_login = urllib.request.Request(
                    f"{base}/api/auth/login",
                    data=json.dumps({"username": "admin", "password": "wrong"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx_bad:
                    opener.open(bad_login, timeout=5)
                self.assertEqual(ctx_bad.exception.code, 401)
                ctx_bad.exception.close()

                # Valid login -> cookie + mint token -> bearer push works -> revoke blocks it
                ok_login = urllib.request.Request(
                    f"{base}/api/auth/login",
                    data=json.dumps({"username": "admin", "password": "clave-super-secreta-99"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with opener.open(ok_login, timeout=5) as r:
                    self.assertEqual(r.status, 200)

                mint_req = urllib.request.Request(
                    f"{base}/api/auth/tokens",
                    data=json.dumps({"label": "gpu-node-1"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with opener.open(mint_req, timeout=5) as r:
                    minted = json.loads(r.read().decode("utf-8"))
                raw_tok = minted["token"]
                tok_id = minted["record"]["id"]
                self.assertTrue(raw_tok.startswith("aip_"))

                bearer_req = urllib.request.Request(
                    f"{base}/api/benchmarks/submit",
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json", "Authorization": f"Bearer {raw_tok}"},
                    method="POST",
                )
                with urllib.request.urlopen(bearer_req, timeout=5) as r:
                    self.assertIn(r.status, (200, 201))

                rev_req = urllib.request.Request(
                    f"{base}/api/auth/tokens/revoke",
                    data=json.dumps({"id": tok_id}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with opener.open(rev_req, timeout=5) as r:
                    self.assertEqual(r.status, 200)

                revoked_req = urllib.request.Request(
                    f"{base}/api/benchmarks/submit",
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json", "Authorization": f"Bearer {raw_tok}"},
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx_rev:
                    urllib.request.urlopen(revoked_req, timeout=5)
                self.assertEqual(ctx_rev.exception.code, 401)
                ctx_rev.exception.close()
            finally:
                auth_srv.shutdown()
                auth_srv.server_close()

    def test_partial_canonical_runs_do_not_inflate_or_fabricate_scores(self) -> None:
        from runner.schema import (
            HardwareProfile,
            ModelArchitecture,
            ModelBenchmarkRecord,
            QuantBenchmark,
            compute_overall_score,
            summarize_eval_tasks_detail,
        )
        from tools.ingest import ingest_all

        # 1. 0/27 run: must stay 0.0 across domains, Vals Index, and Overall (no 27.6 / 75.7% hallucination)
        empty_summary = summarize_eval_tasks_detail(
            [],
            expected_domain_counts={
                "agentic": 4,
                "code": 6,
                "math": 4,
                "reasoning": 4,
                "writing": 4,
                "knowledge": 4,
                "commerce": 1,
            },
        )
        self.assertEqual(empty_summary["domain_scores"], {})
        self.assertEqual(empty_summary["intelligence_index"], 0.0)
        self.assertEqual(empty_summary["completion_ratio"], 0.0)

        # 2. 3/27 partial canonical run (e.g., Granite 3/27: 1/2 agentic + 1/1 code)
        granite_3_tasks = [
            {"id": "agentic-json-strict-1", "category": "agentic", "passed": False, "score": 0.0, "latency_s": 25.0},
            {"id": "agentic-tool-call-2", "category": "agentic", "passed": True, "score": 100.0, "latency_s": 40.0},
            {"id": "code-python-fib-3", "category": "code", "passed": True, "score": 100.0, "latency_s": 54.0},
        ]
        summary_3 = summarize_eval_tasks_detail(granite_3_tasks)
        # Canonical V3 weighted denominators: agentic weight = 6 + 3 = 9.0 (100/9 = 11.1%), code weight = 9 + 6 = 15.0 (100/15 = 6.7%)
        self.assertEqual(summary_3["domain_scores"], {"agentic": 11.1, "code": 6.7})
        # Weighted over full weight=1.0 -> 0.10*11.1 + 0.22*6.7 = 2.6 (NEVER 84.4!)
        self.assertAlmostEqual(summary_3["intelligence_index"], 2.6, delta=0.2)
        self.assertAlmostEqual(summary_3["eval_pass_rate"], round(2 / 50, 4), places=4)

        # 3. 4/50 partial canonical run (4/4 V1 agentic pass out of weight 9.0 -> 44.4%, Vals=4.4, NEVER 100.0)
        four_agentic = [
            {"id": tid, "category": "agentic", "passed": True, "score": 100.0, "latency_s": 10.0}
            for tid in (
                "agentic-json-strict-1",
                "agentic-tool-call-2",
                "agentic-extract-incident-23",
                "agentic-multi-step-plan-24",
            )
        ]
        summary_4 = summarize_eval_tasks_detail(four_agentic)
        self.assertEqual(summary_4["domain_scores"], {"agentic": 44.4})
        self.assertEqual(summary_4["intelligence_index"], 4.4)

        # 4. Ingest heals stale pre-fix inflated records on disk (both 0/27 and 3/27 partial)
        arch = ModelArchitecture(
            params_b=3.0,
            active_params_b=3.0,
            is_moe=False,
            num_layers=36,
            num_kv_heads=8,
            head_dim=128,
            context_limit=32768,
            license="Apache-2.0",
            family="Granite",
        )
        q_zero = QuantBenchmark(
            quant_name="Q4_K_M",
            gguf_file="LFM2.5-2.6B-Q4_K_M.gguf",
            hf_repo="LiquidAI/LFM2.5-2.6B-GGUF",
            bpw=4.85,
            file_size_gb=1.67,
            is_reference=False,
            pp512_tps=9000.0,
            tg128_tps=309.8,
            ttft_ms=15.0,
            vram_weights_mib=1700.0,
            vram_kv_8k_mib=300.0,
            vram_kv_32k_mib=1200.0,
            vram_total_8k_mib=2300.0,
            vram_total_32k_mib=3200.0,
            kl_divergence=0.04,
            domain_scores={},
            intelligence_index=0.0,
            overall_score=27.6,
            eval_pass_rate=None,
            eval_tasks_detail=[],
            hardware_profile=HardwareProfile(environment="colab_a100_40", gpu_name="NVIDIA A100-SXM4-40GB"),
        )
        q_stale_partial = QuantBenchmark(
            quant_name="Q4_K_M",
            gguf_file="granite-4.2-3b-Q4_K_M.gguf",
            hf_repo="ibm-granite/granite-4.2-3b-GGUF",
            bpw=4.85,
            file_size_gb=2.0,
            is_reference=False,
            pp512_tps=3000.0,
            tg128_tps=108.1,
            ttft_ms=30.0,
            vram_weights_mib=2000.0,
            vram_kv_8k_mib=350.0,
            vram_kv_32k_mib=1400.0,
            vram_total_8k_mib=2600.0,
            vram_total_32k_mib=3650.0,
            kl_divergence=0.05,
            eval_pass_rate=2 / 3,
            domain_scores={"agentic": 50.0, "code": 100.0},
            intelligence_index=84.4,
            overall_score=85.0,
            eval_tasks_detail=granite_3_tasks,
            hardware_profile=HardwareProfile(environment="colab_l4", gpu_name="NVIDIA L4"),
        )
        self.assertEqual(compute_overall_score(q_zero), 0.0)
        rec_zero = ModelBenchmarkRecord(
            slug="lfm2.5-2.6b-zero",
            name="LFM2.5 2.6B Zero",
            creator="Liquid AI",
            hf_base_repo="LiquidAI/LFM2.5-2.6B",
            hf_gguf_repo="LiquidAI/LFM2.5-2.6B-GGUF",
            measurement_source="colab_cuda_verified",
            description="0/27 start test",
            architecture=arch,
            quants=[q_zero],
        )
        rec_partial = ModelBenchmarkRecord(
            slug="granite-4.2-3b-partial",
            name="Granite 4.2 3B Partial",
            creator="IBM Granite",
            hf_base_repo="ibm-granite/granite-4.2-3b",
            hf_gguf_repo="ibm-granite/granite-4.2-3b-GGUF",
            measurement_source="colab_cuda_verified",
            description="3/27 partial test",
            architecture=arch,
            quants=[q_stale_partial],
        )
        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            bdir = tpath / "benchmarks"
            bdir.mkdir(parents=True)
            (bdir / "lfm2.5-2.6b-zero.json").write_text(json.dumps(rec_zero.to_dict()), encoding="utf-8")
            (bdir / "granite-4.2-3b-partial.json").write_text(json.dumps(rec_partial.to_dict()), encoding="utf-8")
            compiled = ingest_all(bdir, tpath / "generated.json", tpath / "presets")

        by_slug = {m["slug"]: m["quants"][0] for m in compiled["models"]}
        qz_out = by_slug["lfm2.5-2.6b-zero"]
        self.assertEqual(qz_out["domain_scores"], {})
        self.assertEqual(qz_out["intelligence_index"], 0.0)
        self.assertEqual(qz_out["overall_score"], 0.0)

        qp_out = by_slug["granite-4.2-3b-partial"]
        self.assertEqual(qp_out["domain_scores"], {"agentic": 11.1, "code": 6.7})
        self.assertAlmostEqual(qp_out["intelligence_index"], 2.6, delta=0.2)
        self.assertLess(qp_out["overall_score"], 10.0)

        # 5. V1->V2 incremental gap resume: model with 27 V1 completed only triggers missing 15 V2 tasks
        from runner.colab_run_and_push import inspect_job_resume_plan
        all_v2_tasks = json.loads((ROOT_DIR / "runner" / "eval_tasks.json").read_text(encoding="utf-8"))
        v1_completed = [
            (
                {
                    "id": tid,
                    "category": cat,
                    "passed": True,
                    "score": 90.0,
                    "artifact_html": "<!doctype html><html><canvas id='game'></canvas></html>",
                }
                if tid == "code-arena-snake-html-25"
                else {"id": tid, "category": cat, "passed": True}
            )
            for t in all_v2_tasks[:26]
            for tid, cat in [(t["id"], t["category"])]
        ] + [{"id": "commerce-vending-capital-sim-25", "category": "commerce", "passed": True}]
        existing_v1_rec = {
            "slug": "lfm3-1.7b",
            "quants": [
                {
                    "quant_name": "Q4_K_M",
                    "quantizer": "LiquidAI",
                    "hf_repo": "LiquidAI/LFM3-1.7B-GGUF",
                    "gguf_file": "LFM3-1.7B-Q4_K_M.gguf",
                    "pp512_tps": 8000.0,
                    "tg128_tps": 125.0,
                    "vram_total_8k_mib": 1900.0,
                    "eval_tasks_detail": v1_completed,
                }
            ],
        }
        job_lfm = {
            "slug": "lfm3-1.7b",
            "hf_gguf_repo": "LiquidAI/LFM3-1.7B-GGUF",
            "quants": [{"gguf_file": "LFM3-1.7B-Q4_K_M.gguf", "quantizer": "LiquidAI"}],
        }
        plan_gap = inspect_job_resume_plan(existing_v1_rec, job_lfm, all_v2_tasks, include_vending_sim=True)
        self.assertFalse(plan_gap["all_complete"])
        self.assertTrue(plan_gap["any_incomplete"])
        q_gap = plan_gap["per_quant"][("q4_k_m", "liquidai")]
        self.assertEqual(q_gap["diff"]["done_count"], 27)
        self.assertEqual(q_gap["diff"]["total_count"], 50)
        self.assertEqual(len(q_gap["diff"]["pending_tasks"]), 23)
        self.assertFalse(q_gap["diff"]["need_vending_sim"])
        self.assertTrue(all(t["id"] >= "code-lcb" or t["id"].endswith(tuple(str(n) for n in range(27, 50))) for t in q_gap["diff"]["pending_tasks"]))

        # 6. Playable arena task without artifact_html must be marked incomplete so it gets recaptured
        missing_html_rec = json.loads(json.dumps(existing_v1_rec))
        missing_html_rec["quants"][0]["eval_tasks_detail"] = [
            {k: v for k, v in item.items() if k != "artifact_html"}
            for item in v1_completed
        ]
        plan_missing_html = inspect_job_resume_plan(missing_html_rec, job_lfm, all_v2_tasks, include_vending_sim=True)
        q_miss = plan_missing_html["per_quant"][("q4_k_m", "liquidai")]
        self.assertEqual(q_miss["diff"]["done_count"], 26)
        self.assertIn("code-arena-snake-html-25", [t["id"] for t in q_miss["diff"]["pending_tasks"]])

    def test_unassign_colab_runtime_flag_and_helper(self) -> None:
        import sys
        import types
        from unittest import mock
        from runner.colab_run_and_push import parse_args, unassign_colab_runtime

        args_default = parse_args(["--queue", "runner/batches/v2_small_resume_plus_moe1.json"])
        self.assertFalse(args_default.unassign_colab)
        args_flag = parse_args(["--queue", "runner/batches/v2_small_resume_plus_moe1.json", "--unassign-colab"])
        self.assertTrue(args_flag.unassign_colab)
        args_alias = parse_args(["--queue", "runner/batches/v2_small_resume_plus_moe1.json", "--shutdown-colab"])
        self.assertTrue(args_alias.unassign_colab)

        with mock.patch.dict(sys.modules, {"google": None, "google.colab": None}):
            self.assertFalse(unassign_colab_runtime(delay_seconds=0.0))

        called: list[str] = []
        fake_runtime = types.SimpleNamespace(unassign=lambda: called.append("unassigned"))
        fake_colab = types.ModuleType("google.colab")
        setattr(fake_colab, "runtime", fake_runtime)
        fake_google = types.ModuleType("google")
        setattr(fake_google, "colab", fake_colab)
        with mock.patch.dict(sys.modules, {"google": fake_google, "google.colab": fake_colab}):
            self.assertTrue(unassign_colab_runtime(delay_seconds=0.0))
        self.assertEqual(called, ["unassigned"])

    def test_skip_oversized_vram_guard(self) -> None:
        from unittest import mock
        from runner.colab_run_and_push import _run_single_job, check_quant_fits_gpu_vram, parse_args
        from runner.schema import ModelArchitecture, RuntimeConfig

        args = parse_args(["--queue", "runner/batches/v2_auto_gpu.json", "--skip-oversized", "--no-push"])
        self.assertTrue(args.skip_oversized)

        arch = ModelArchitecture(
            params_b=30.0,
            active_params_b=3.0,
            is_moe=True,
            num_layers=52,
            num_kv_heads=2,
            head_dim=128,
            context_limit=262144,
            license="NVIDIA-OML",
            family="NemotronH",
        )
        rt_fit_on = RuntimeConfig(ctx_size=49152, cache_type_k="q4_0", cache_type_v="q4_0", fit="on")
        fake_sizes = {
            "big/model-GGUF": {"BigModel-Q4_K_M.gguf": int(24.0 * (1024**3))},
            "small/model-GGUF": {"SmallModel-Q4_K_M.gguf": int(2.5 * (1024**3))},
        }
        with mock.patch("runner.colab_run_and_push._fetch_hf_repo_file_sizes", side_effect=lambda r: fake_sizes.get(r, {})):
            fits_l4, _ = check_quant_fits_gpu_vram(
                arch, rt_fit_on, hf_repo="big/model-GGUF", gguf_file="BigModel-Q4_K_M.gguf", gpu_vram_mib=23034.0
            )
            fits_a100, _ = check_quant_fits_gpu_vram(
                arch, rt_fit_on, hf_repo="big/model-GGUF", gguf_file="BigModel-Q4_K_M.gguf", gpu_vram_mib=40960.0
            )
            self.assertFalse(fits_l4)
            self.assertTrue(fits_a100)

            big_job = {
                "slug": "big-moe",
                "name": "Big MoE",
                "hf_base_repo": "big/model",
                "hf_gguf_repo": "big/model-GGUF",
                "architecture": {
                    "params_b": 30.0,
                    "active_params_b": 3.0,
                    "is_moe": True,
                    "num_layers": 52,
                    "num_kv_heads": 2,
                    "head_dim": 128,
                    "context_limit": 262144,
                    "license": "Apache-2.0",
                    "family": "MoE",
                    "release_date": "2026-08-01",
                },
                "default_runtime_config": {"ctx_size": 49152, "cache_type_k": "q4_0", "cache_type_v": "q4_0", "fit": "on"},
                "quants": [{"gguf_file": "BigModel-Q4_K_M.gguf", "quantizer": "unsloth"}],
            }
            with tempfile.TemporaryDirectory() as tmp:
                with mock.patch("runner.colab_run_and_push.measure_quant_cuda", side_effect=AssertionError("must not download oversized")):
                    status, path = _run_single_job(
                        big_job,
                        args=args,
                        bin_dir=Path(tmp),
                        eval_tasks=[],
                        wikitext_path=Path(tmp) / "w.txt",
                        cache_dir=Path(tmp),
                        gpu_vram_mib=23034.0,
                    )
                self.assertEqual(status, "skip")
                self.assertIsNone(path)

    def test_patched_llama_cpp_dispatch_and_sabi_batches(self) -> None:
        import os
        from unittest import mock
        from runner.colab_run_and_push import _run_single_job, parse_args
        from runner.schema import ModelArchitecture, QuantBenchmark

        sabi_batch = json.loads((ROOT_DIR / "runner" / "batches" / "v2_batch10_sabi.json").read_text(encoding="utf-8"))
        small_all = json.loads((ROOT_DIR / "runner" / "batches" / "v2_small_all.json").read_text(encoding="utf-8"))
        large_all = json.loads((ROOT_DIR / "runner" / "batches" / "v2_large_all.json").read_text(encoding="utf-8"))

        self.assertEqual([j["slug"] for j in sabi_batch], ["sabi-noema-1.5", "sabi-noema"])
        self.assertEqual(len(small_all), 16)
        self.assertEqual(len(large_all), 12)
        self.assertTrue(all(float(j["architecture"]["params_b"]) < 10.0 for j in small_all))
        self.assertTrue(all(float(j["architecture"]["params_b"]) >= 15.0 for j in large_all))

        sabi_job = sabi_batch[0]
        args = parse_args(["--config", "runner/batches/v2_batch10_sabi.json", "--no-push"])
        dummy_q = QuantBenchmark(
            quant_name="Q4_K_M",
            gguf_file="sabi-noema-1.5-Q4_K_M.gguf",
            hf_repo="sabicap/sabi-noema-1.5-GGUF",
            bpw=4.85,
            file_size_gb=15.46,
            is_reference=False,
            pp512_tps=1200.0,
            tg128_tps=45.0,
            ttft_ms=110.0,
            vram_weights_mib=16200.0,
            vram_kv_8k_mib=600.0,
            vram_kv_32k_mib=2400.0,
            vram_total_8k_mib=18000.0,
            vram_total_32k_mib=19800.0,
        )
        seen_bins: list[Path] = []

        def _fake_measure(**kwargs: object) -> QuantBenchmark:
            seen_bins.append(kwargs["llama_bin_dir"])  # type: ignore[arg-type]
            return dummy_q

        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            stock_bin = tpath / "stock_bin"
            patched_bin = tpath / "patched_bin"
            args.out = tpath / "out.json"
            args.presets_dir = tpath / "presets"
            with (
                mock.patch("runner.colab_run_and_push.ensure_patched_llama_cpp_cuda", return_value=patched_bin) as m_patch,
                mock.patch("runner.colab_run_and_push.measure_quant_cuda", side_effect=_fake_measure),
            ):
                status, _ = _run_single_job(
                    sabi_job,
                    args=args,
                    bin_dir=stock_bin,
                    eval_tasks=[],
                    wikitext_path=tpath / "w.txt",
                    cache_dir=tpath,
                    gpu_label="NVIDIA A100 · 1555 GB/s",
                    gpu_vram_mib=40960.0,
                    cuda_arch="80",
                )
        self.assertEqual(status, "done")
        m_patch.assert_called_once()
        self.assertEqual(seen_bins, [patched_bin])

        only_args = parse_args(["--queue", "runner/batches/v1_batch4.json", "--only-slug", "ling-3.0-tiny"])
        self.assertEqual(only_args.only_slug, ["ling-3.0-tiny"])

        bonsai_job = [
            j
            for j in json.loads((ROOT_DIR / "runner" / "batches" / "v2_l4_budget.json").read_text(encoding="utf-8"))
            if j["slug"] == "ternary-bonsai-2-27b"
        ][0]
        self.assertEqual(bonsai_job["llama_fork"]["repo"], "PrismML-Eng/llama.cpp")
        seen_fork_bins: list[Path] = []
        seen_ld: list[str] = []

        def _fake_fork_measure(**kwargs: object) -> QuantBenchmark:
            seen_fork_bins.append(kwargs["llama_bin_dir"])  # type: ignore[arg-type]
            seen_ld.append(os.environ.get("LD_LIBRARY_PATH", ""))
            return dummy_q

        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            fork_bin = tpath / "fork_bin"
            fork_lib = str(tpath / "fork_lib")
            args.out = tpath / "bonsai.json"
            args.presets_dir = tpath / "presets"
            prev_ld = os.environ.get("LD_LIBRARY_PATH")
            with (
                mock.patch("runner.colab_run_and_push.ensure_fork_llama_cpp_cuda", return_value=(fork_bin, [fork_lib])) as m_fork,
                mock.patch("runner.colab_run_and_push.measure_quant_cuda", side_effect=_fake_fork_measure),
            ):
                status2, _ = _run_single_job(
                    bonsai_job,
                    args=args,
                    bin_dir=tpath / "stock",
                    eval_tasks=[],
                    wikitext_path=tpath / "w.txt",
                    cache_dir=tpath,
                    gpu_label="NVIDIA L4 · 300 GB/s",
                    gpu_vram_mib=23034.0,
                    cuda_arch="89",
                )
            self.assertEqual(os.environ.get("LD_LIBRARY_PATH"), prev_ld)
        self.assertEqual(status2, "done")
        m_fork.assert_called_once()
        self.assertEqual(seen_fork_bins, [fork_bin])
        self.assertTrue(seen_ld[0].startswith(fork_lib))

    def test_failed_playable_html_task_is_final_and_not_retried(self) -> None:
        from unittest import mock
        from runner.colab_quant_bench import diff_pending_eval_tasks, run_eval_suite
        from runner.schema import is_task_result_complete
        from runner.vending_sim import StreamCallResult

        snake_task = {
            "id": "code-arena-snake-html-25",
            "category": "code",
            "check_type": "snake_arena_html",
            "prompt": "Build snake",
        }

        # 1. Final 0/100 failure with no HTML (empty/non-HTML output, no error string) must be complete
        self.assertTrue(
            is_task_result_complete(
                {
                    "id": "code-arena-snake-html-25",
                    "category": "code",
                    "check_type": "snake_arena_html",
                    "passed": False,
                    "score": 0.0,
                    "output_tokens": 0,
                    "failed_checks": ["No final HTML emitted (unclosed <think> or empty response)."],
                }
            )
        )
        self.assertTrue(
            is_task_result_complete(
                {
                    "id": "code-arena-snake-html-25",
                    "category": "code",
                    "check_type": "snake_arena_html",
                    "passed": False,
                    "score": 0.0,
                    "output_tokens": 12000,
                }
            )
        )
        # 2. Legacy/blank playable entries without artifact_html remain incomplete so they get recaptured
        self.assertFalse(
            is_task_result_complete(
                {
                    "id": "code-arena-snake-html-25",
                    "category": "code",
                    "check_type": "snake_arena_html",
                    "passed": True,
                    "score": 90.0,
                }
            )
        )
        self.assertFalse(
            is_task_result_complete(
                {
                    "id": "code-arena-snake-html-25",
                    "category": "code",
                    "check_type": "snake_arena_html",
                    "passed": False,
                    "score": 0.0,
                    "output_tokens": 0,
                }
            )
        )
        self.assertFalse(
            is_task_result_complete(
                {
                    "id": "code-arena-snake-html-25",
                    "category": "code",
                    "check_type": "snake_arena_html",
                    "passed": False,
                    "score": 0.0,
                    "error": "TIMEOUT(900s)",
                }
            )
        )

        # 3. Empty HTML fence (error="") through run_eval_suite must persist and NOT stay pending
        saved_snapshots: list[dict[str, object]] = []
        empty_fence_res = StreamCallResult(
            content="```html\n```",
            reasoning="",
            raw_combined="```html\n```",
            input_tokens=200,
            output_tokens=1500,
            reasoning_tokens=0,
            cost_usd_1_5=0.0077,
            latency_s=12.0,
            ttft_ms=50.0,
            gen_tps=125.0,
            error="",
            unclosed_thinking=False,
        )
        with mock.patch("runner.colab_quant_bench.stream_chat_completion", return_value=empty_fence_res):
            out = run_eval_suite(
                "http://127.0.0.1:1",
                [snake_task],
                stream_tokens=False,
                include_vending_sim=False,
                on_task_done=saved_snapshots.append,
            )
        self.assertEqual(len(saved_snapshots), 1)
        self.assertEqual(len(out["eval_tasks_detail"]), 1)
        diff_after = diff_pending_eval_tasks([snake_task], out["eval_tasks_detail"], include_vending_sim=False)
        self.assertEqual(diff_after["pending_tasks"], [])

        # 4. TIMEOUT inside <think> after >=1024 tokens becomes final UNCLOSED_THINK failure
        saved_snapshots.clear()
        timeout_think_res = StreamCallResult(
            content="",
            reasoning="still thinking...",
            raw_combined="",
            input_tokens=250,
            output_tokens=20000,
            reasoning_tokens=20000,
            cost_usd_1_5=0.10025,
            latency_s=900.0,
            ttft_ms=60.0,
            gen_tps=22.2,
            error="TIMEOUT(900s)",
            unclosed_thinking=True,
        )
        with mock.patch("runner.colab_quant_bench.stream_chat_completion", return_value=timeout_think_res):
            out_t = run_eval_suite(
                "http://127.0.0.1:1",
                [snake_task],
                stream_tokens=False,
                include_vending_sim=False,
                on_task_done=saved_snapshots.append,
            )
        self.assertEqual(len(saved_snapshots), 1)
        self.assertTrue(str(out_t["eval_tasks_detail"][0]["error"]).startswith("UNCLOSED_THINK (20000 tok, TIMEOUT(900s))"))
        diff_t = diff_pending_eval_tasks([snake_task], out_t["eval_tasks_detail"], include_vending_sim=False)
        self.assertEqual(diff_t["pending_tasks"], [])

        # 5. TIMEOUT after >=1024 tokens even with closed/no <think> becomes final MODEL_TIMEOUT failure
        saved_snapshots.clear()
        timeout_closed_res = StreamCallResult(
            content="<html>incomplete...",
            reasoning="",
            raw_combined="<html>incomplete...",
            input_tokens=250,
            output_tokens=15000,
            reasoning_tokens=0,
            cost_usd_1_5=0.07525,
            latency_s=900.0,
            ttft_ms=60.0,
            gen_tps=16.7,
            error="TIMEOUT(900s)",
            unclosed_thinking=False,
        )
        with mock.patch("runner.colab_quant_bench.stream_chat_completion", return_value=timeout_closed_res):
            out_m = run_eval_suite(
                "http://127.0.0.1:1",
                [snake_task],
                stream_tokens=False,
                include_vending_sim=False,
                on_task_done=saved_snapshots.append,
            )
        self.assertEqual(len(saved_snapshots), 1)
        self.assertTrue(str(out_m["eval_tasks_detail"][0]["error"]).startswith("MODEL_TIMEOUT (15000 tok, TIMEOUT(900s))"))
        diff_m = diff_pending_eval_tasks([snake_task], out_m["eval_tasks_detail"], include_vending_sim=False)
        self.assertEqual(diff_m["pending_tasks"], [])

        # 6. Early TIMEOUT (<1024 tokens) remains transient so server stalls still retry
        saved_snapshots.clear()
        early_timeout_res = StreamCallResult(
            content="",
            reasoning="hi",
            raw_combined="",
            input_tokens=250,
            output_tokens=120,
            reasoning_tokens=120,
            cost_usd_1_5=0.00085,
            latency_s=900.0,
            ttft_ms=60.0,
            gen_tps=0.13,
            error="TIMEOUT(900s)",
            unclosed_thinking=True,
        )
        with mock.patch("runner.colab_quant_bench.stream_chat_completion", return_value=early_timeout_res):
            out_e = run_eval_suite(
                "http://127.0.0.1:1",
                [snake_task],
                stream_tokens=False,
                include_vending_sim=False,
                on_task_done=saved_snapshots.append,
            )
        self.assertEqual(len(saved_snapshots), 0)
        self.assertEqual(out_e["eval_tasks_detail"], [])

    def test_boss_tasks_and_weighted_scoring_and_v3_batch(self) -> None:
        from runner.schema import ModelArchitecture, RuntimeConfig, summarize_eval_tasks_detail

        tasks = json.loads((ROOT_DIR / "runner" / "eval_tasks.json").read_text(encoding="utf-8"))
        by_id = {t["id"]: t for t in tasks}
        self.assertEqual(len(tasks), 49)

        # 1) code-boss-segtree-42: iterative lazy segtree passes, naive O(n*q) times out
        segtree_good = """```python
def range_affine_sum(arr: list[int], ops: list[tuple[int, int, int, int, int]]) -> int:
    MOD = 1000000007
    n = len(arr)
    size = 1
    while size < n:
        size <<= 1
    seg = [0] * (2 * size)
    ln = [0] * (2 * size)
    for i in range(n):
        seg[size + i] = arr[i] % MOD
        ln[size + i] = 1
    for i in range(size - 1, 0, -1):
        seg[i] = (seg[i << 1] + seg[i << 1 | 1]) % MOD
        ln[i] = ln[i << 1] + ln[i << 1 | 1]
    mul = [1] * (2 * size)
    add = [0] * (2 * size)
    h = size.bit_length() - 1
    def apply(i, m, b):
        seg[i] = (seg[i] * m + b * ln[i]) % MOD
        if i < size:
            mul[i] = (mul[i] * m) % MOD
            add[i] = (add[i] * m + b) % MOD
    def push(p):
        for s in range(h, 0, -1):
            i = p >> s
            m, b = mul[i], add[i]
            if m != 1 or b != 0:
                apply(i << 1, m, b)
                apply(i << 1 | 1, m, b)
                mul[i] = 1
                add[i] = 0
    def pull(p):
        while p > 1:
            p >>= 1
            seg[p] = ((seg[p << 1] + seg[p << 1 | 1]) * mul[p] + add[p] * ln[p]) % MOD
    ans = 0
    for typ, l, r, a, b in ops:
        l0, r0 = l + size, r + size
        push(l0); push(r0)
        if typ == 0:
            li, ri = l0, r0
            while li <= ri:
                if li & 1: apply(li, a, b); li += 1
                if not (ri & 1): apply(ri, a, b); ri -= 1
                li >>= 1; ri >>= 1
            pull(l0); pull(r0)
        else:
            s = 0; li, ri = l0, r0
            while li <= ri:
                if li & 1: s += seg[li]; li += 1
                if not (ri & 1): s += seg[ri]; ri -= 1
                li >>= 1; ri >>= 1
            ans = (ans + s) % MOD
    return ans
```"""
        segtree_naive = (
            "def range_affine_sum(arr, ops):\n"
            "    MOD = 1000000007\n"
            "    a = [x % MOD for x in arr]\n"
            "    ans = 0\n"
            "    for typ, l, r, m, b in ops:\n"
            "        if typ == 0:\n"
            "            for i in range(l, r + 1): a[i] = (a[i] * m + b) % MOD\n"
            "        else:\n"
            "            ans = (ans + sum(a[l:r+1])) % MOD\n"
            "    return ans\n"
        )
        self.assertTrue(evaluate_single_task(by_id["code-boss-segtree-42"], segtree_good))
        self.assertFalse(evaluate_single_task(by_id["code-boss-segtree-42"], segtree_naive))

        # 2) code-boss-vm-43: nested tx + jumps + gas limit
        vm_good = """```python
class StackVM:
    def run(self, program: list[str], max_steps: int = 10000) -> dict[str, int]:
        stack, env, tx = [], {}, []
        pc = steps = 0
        while 0 <= pc < len(program):
            if steps >= max_steps:
                raise RuntimeError("step limit")
            steps += 1
            parts = program[pc].split()
            op = parts[0]
            if op == "PUSH": stack.append(int(parts[1]))
            elif op == "LOAD": stack.append(env.get(parts[1], 0))
            elif op == "STORE": env[parts[1]] = stack.pop()
            elif op == "ADD": b = stack.pop(); stack.append(stack.pop() + b)
            elif op == "SUB": b = stack.pop(); stack.append(stack.pop() - b)
            elif op == "MUL": b = stack.pop(); stack.append(stack.pop() * b)
            elif op == "JZ":
                if stack.pop() == 0: pc = int(parts[1]); continue
            elif op == "JMP": pc = int(parts[1]); continue
            elif op == "BEGIN": tx.append((stack.copy(), env.copy()))
            elif op == "COMMIT":
                if not tx: raise RuntimeError("no tx")
                tx.pop()
            elif op == "ROLLBACK":
                if not tx: raise RuntimeError("no tx")
                stack, env = tx.pop()
            elif op == "HALT": break
            pc += 1
        if tx: raise RuntimeError("unclosed tx")
        return dict(env)
```"""
        vm_res = evaluate_task_detailed(by_id["code-boss-vm-43"], vm_good)
        self.assertTrue(vm_res["passed"], vm_res)
        self.assertEqual(vm_res["score"], 100.0)
        self.assertFalse(evaluate_single_task(by_id["code-boss-vm-43"], vm_good.replace("tx.pop()", "tx.clear()")))

        # 3..8) Math, Reasoning, Writing, Agentic Boss tasks
        self.assertTrue(evaluate_single_task(by_id["math-boss-matrix-mod-44"], "591276315"))
        self.assertFalse(evaluate_single_task(by_id["math-boss-matrix-mod-44"], "591276314"))
        self.assertTrue(evaluate_single_task(by_id["math-boss-markov-45"], "224/47"))
        self.assertTrue(evaluate_single_task(by_id["math-boss-markov-45"], "4.766"))
        self.assertFalse(evaluate_single_task(by_id["math-boss-markov-45"], "4.75"))
        self.assertTrue(evaluate_single_task(by_id["reasoning-boss-pc-trace-46"], "748514"))
        self.assertFalse(evaluate_single_task(by_id["reasoning-boss-pc-trace-46"], "748515"))
        self.assertTrue(evaluate_single_task(by_id["reasoning-boss-counterfactual-47"], "Cleo"))
        self.assertFalse(evaluate_single_task(by_id["reasoning-boss-counterfactual-47"], "Ben"))
        valid_boss_w = (
            "Engineers benchmark local inference engines using deterministic workloads across realistic context lengths without relying on synthetic approximations.\n\n"
            "Measuring quantized weights alongside compact kv_cache layouts reveals bandwidth bottlenecks before production rollout begins across modest consumer graphics hardware.\n\n"
            "Balanced scheduling improves sustained throughput while keeping tail latency steady under concurrent streaming sessions during heavy multi-turn evaluation runs.\n\n"
            "Every numerical claim remains reproducible, auditable, strictly verified."
        )
        self.assertTrue(evaluate_single_task(by_id["writing-boss-ifeval-48"], valid_boss_w))
        self.assertFalse(evaluate_single_task(by_id["writing-boss-ifeval-48"], "The " + valid_boss_w))
        self.assertTrue(
            evaluate_single_task(
                by_id["agentic-boss-normalize-49"],
                '[{"node":"node-f","mib":2000},{"node":"node-b","mib":1953},{"node":"node-a","mib":1792},{"node":"node-d","mib":1792},{"node":"node-g","mib":1536}]',
            )
        )
        self.assertFalse(
            evaluate_single_task(
                by_id["agentic-boss-normalize-49"],
                '[{"node":"node-b","mib":2048},{"node":"node-f","mib":2000},{"node":"node-a","mib":1792},{"node":"node-d","mib":1792},{"node":"node-g","mib":1536}]',
            )
        )

        # Weighted Artificial-Analysis curve check
        all_42 = [{"id": t["id"], "category": t["category"], "passed": True, "score": 100.0} for t in tasks[:41]] + [
            {"id": "commerce-vending-capital-sim-25", "category": "commerce", "passed": True, "score": 100.0}
        ]
        s_0 = summarize_eval_tasks_detail(all_42)
        s_1 = summarize_eval_tasks_detail(all_42 + [{"id": "code-boss-segtree-42", "category": "code", "passed": True, "score": 100.0}])
        self.assertAlmostEqual(s_0["intelligence_index"], 68.6, delta=0.2)
        self.assertGreater(s_1["intelligence_index"], s_0["intelligence_index"] + 3.5)

        # v3_huggingface_extra.json validates cleanly & has zero duplicate slugs vs other batches
        v3_path = ROOT_DIR / "runner" / "batches" / "v3_huggingface_extra.json"
        v3_jobs = json.loads(v3_path.read_text(encoding="utf-8"))
        self.assertEqual(len(v3_jobs), 32)
        slugs = [j["slug"] for j in v3_jobs]
        self.assertEqual(len(slugs), len(set(slugs)))
        for j in v3_jobs:
            ModelArchitecture(**j["architecture"])
            RuntimeConfig(**j["default_runtime_config"])


if __name__ == "__main__":
    unittest.main()
