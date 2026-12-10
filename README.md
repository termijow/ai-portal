# AI-Portal — GGUF Quantization Benchmarks & Plug-and-Play Inference Presets

Portal estático de alto rendimiento (estilo Artificial Analysis enfocado en **cuantizaciones GGUF de Hugging Face**) + suite automatizada para **Google Colab Pro CUDA** + generador **Plug & Play** para `ai-cli`, `llama.cpp` y Ollama.

## Estructura del Repositorio

- `runner/` — Harness CUDA para Google Colab Pro (`colab_quant_bench.py`, `quant_benchmark.ipynb`, `schema.py`, `presets_export.py`, `eval_tasks.json`). Mide `llama-bench` (`pp512`/`tg128`), `llama-perplexity` (**KL-Divergence** y PPL vs referencia), consumo real de VRAM y evaluación determinista JSON/código.
- `data/benchmarks/` — Datasets JSON validados por modelo.
- `tools/` — `ingest.py` (compila `web/src/data/generated.json` y genera archivos `.conf`/`.json` en `web/public/presets/`) y `new_model_template.py`.
- `web/` — Sitio **100% estático (Astro 5 + React Islands + Tailwind CSS)** optimizado para VPS de **1 vCPU / 8 GB RAM** detrás de **Cloudflare Tunnel**.
- `deploy/` — `Dockerfile`, `nginx.conf` (1 worker, ~15MB RAM), `docker-compose.yml` con perfil `cloudflared`, y guía `SETUP_VPS.md`.
- `tests/` — Pruebas unitarias y de integración (`test_ai_portal.py`).

## Flujo Local Rápido

```bash
# 1. Validar datasets JSON y generar presets .conf + datos de la web
python tools/ingest.py

# 2. Correr pruebas automatizadas
python -m unittest discover -s tests -v

# 3. Construir el sitio estático
cd web
npm install
npm run build
```

## Cómo añadir un modelo real desde Google Colab Pro

1. Abre `runner/quant_benchmark.ipynb` en **Google Colab Pro** (GPU L4 o A100 recomendada).
2. Configura `JOB_SPEC` (o créalo con `python tools/new_model_template.py`).
3. Descarga `output_benchmark.json` y colócalo en `data/benchmarks/<slug>.json`.
4. Ejecuta `python tools/ingest.py` y recompila la web.
