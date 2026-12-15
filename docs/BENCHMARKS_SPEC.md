# Especificación Técnica de Benchmarks: AI-Portal & AI-CLI Vals Local Index

Este documento explica exactamente en qué consiste cada prueba de la suite multi-dominio, cómo se ejecuta y califica de forma determinista, cómo simulamos economía real ($500 USD → Capital Neto y tarifas API `$1/$5`), cómo clasificamos modelos dentro del techo local de **32 GB RAM+VRAM**, y en qué se compara con **Artificial Analysis Intelligence Index v4** y **Vending-Bench**.

---

## 1. Filosofía: ¿Por qué medir Modelos Locales (<= 32 GB) distinto a APIs Cloud?

En APIs comerciales pagas por token sin preocuparte por memoria o cuantizador. En hardware local o Colab GPU:
1. **El límite físico es <= 32 GB totales (VRAM + RAM)** (`4 / 6 / 8 / 12 / 16 / 24 / 32 GB`).
2. **El cuello de botella de velocidad es el Ancho de Banda de Memoria (GB/s)**: generar tokens (`tg`) lee los pesos activos en cada token (`tok/s ≈ Bandwidth / Bytes_Activos`).
3. **El Cuantizador importa tanto como la arquitectura**: una cuantización `UD-Q4_K_XL` de **`unsloth`** usa matrices de importancia (`imatrix`) diferentes a `Q4_K_M` de **`bartowski`** o del repositorio oficial (`Qwen` / `google`). Medir **KL-Divergence + 7 dominios funcionales** expone qué cuantizador retiene mejor el razonamiento real.

---

## 2. Desglose de los 7 Dominios Funcionales (25 Tareas Reproducibles)

Todas las pruebas se ejecutan con `temperature = 0.0`, `stream = true` (capturando **TTFT real** al primer token, tokens de razonamiento `<think>`, **tokens de entrada**, **tokens de salida**, **latencia exacta por tarea** y costo simulado **`$1.00 / 1M input`** + **`$5.00 / 1M output`**).

### 2.1 `commerce` — Simulación Económica / Vending Capital Sim (Peso: **14%**)
Inspirada en **Vending-Bench (Andon Labs)** adaptada a ejecución determinista multi-turno local:
- **Mecánica:** El modelo recibe **$500.00 USD** de capital inicial para operar un quiosco autónomo durante **8 días simulados** (renta fija `$18/día`).
- **Herramientas (OpenAI Tools + JSON Fallback):**
  - `get_status()` → consulta caja actual, inventario, costos mayoristas (con descuento por volumen >= 20 uds) y pronóstico de tráfico/clima.
  - `buy_stock(sku, quantity)` → compra inventario (`energy_drink`, `protein_bar`, `espresso_shot`) controlando flujo de caja y caducidad de perecederos (`2 días`).
  - `set_price(sku, price)` → ajusta precios minoristas ante elasticidad de demanda.
  - `run_promo(budget)` → invierte presupuesto de marketing para multiplicar tráfico del día.
  - `advance_day()` → simula ventas diarias reales, pérdidas por agotamiento (*stockouts*), desperdicio y cobro de renta.
- **Calificación (0–100):** Evalúa **Patrimonio Neto Final** (`Efectivo + 70% valor de liquidación de inventario`), **ROI %**, tasa de acierto de tool calls JSON válidos y penalización a `0` por bancarrota o bucle inválido.

### 2.2 `code` — Código Ejecutable Aislado Python & SQLite (Peso: **22%**)
- **4 tareas:**
  1. `code-python-fib-3`: implementación iterativa verificada con 5 `assert` reales.
  2. `code-python-merge-4`: fusión de intervalos solapados con casos borde.
  3. `code-python-rpn-5`: evaluador de notación polaca inversa incluyendo truncamiento entero negativo hacia cero.
  4. `code-sqlite-exec-6`: generación de consulta SQL ejecutada contra una base **SQLite en memoria** (`sqlite3`) verificando filas y orden exacto (y rechazando sentencias no `SELECT/WITH` como `DROP`/`INSERT`).
- **Seguridad:** Todo el código Python corre en subproceso aislado (`python -I`, timeout `5s`).

### 2.3 `math` — Matemáticas Cuantitativas Aplicadas (Peso: **16%**)
- **4 tareas (`numeric_match`):** aritmética VRAM/KV, ecuaciones lineales de latencia por lotes, probabilidad condicional de enrutadores y combinatoria (`nCr`). Extrae fracciones (`a/b`), separadores de miles y compara dentro de tolerancia numérica estricta.

### 2.4 `reasoning` — Razonamiento Lógico y Traza de Estado (Peso: **16%**)
- **4 tareas:** paradojas tipo *Knights & Knaves*, ordenamiento deductivo multi-restricción, simulación de variables en bucles (`x, y` tras 4 iteraciones) y silogismos lógicos.

### 2.5 `writing` — Redacción y Síntesis Fiel bajo Restricciones IFEval (Peso: **12%**)
- **4 tareas (`ifeval_constraints` en español e inglés):** resumen técnico GGUF, anuncio de release cloud, extracción ejecutiva fiel de 4 hechos (Nanbeige + DFlash2) y postmortem formal sin jerga.
- **Verificación programática:** valida número exacto de viñetas (`- `) o párrafos, rango de palabras (`min_words`–`max_words`), ausencia de bloques Markdown (```), palabras clave obligatorias y detección por límites de palabra de frases prohibidas (`"claro"`, `"certainly"`, `"crasheo"`, etc.).

### 2.6 `knowledge` — Conocimiento Técnico y Sistemas (Peso: **10%**)
- **4 tareas:** factor de reducción KV Cache en GQA (*Grouped-Query Attention*), paginación del kernel Linux `mmap()` vs `malloc()`, termodinámica de gases ideales y puertos de backend en Docker/Traefik.

### 2.7 `agentic` — Extracción Estricta JSON y Planes Multi-Paso (Peso: **10%**)
- **4 tareas:** esquemas con verificación estricto de tipos (`int` vs `bool` en Python), formato exacto de *tool calls* (`json_exact`), extracción estructurada de logs de incidentes y arreglos ordenados de pasos (`json_list_schema`).

---

## 3. Fórmulas Unificadas y Economía de Tokens

| Métrica | Fórmula exacta |
|---|---|
| **Costo Simulado API (`$1 / $5`)** | `((input_tokens × $1.00) + (output_tokens × $5.00)) / 1,000,000` |
| **Vals Intelligence Index (0–100)** | `0.22·Código + 0.16·Matemáticas + 0.16·Razonamiento + 0.14·Sim.Capital($) + 0.12·Redacción + 0.10·Conocimiento + 0.10·Agéntico` |
| **Calidad de Retención Quant (0–100%)** | `0.70 · (0.72·e^(-0.75·KL) + 0.28·e^(-0.08·ΔPPL))×100 + 0.30 · EvalPass%` |
| **Puntaje General (0–100)** | `0.55·ValsIndex + 0.20·RetenciónQuant + 0.15·ScoreVelocidad(tg128) + 0.10·EficienciaVRAM(8K)` |
| **Estimador GPU (`tok/s` en UI)** | Roofline de ancho de banda: si cabe en VRAM → `0.72 × BW_GBps / PesoActivo_GB`; en modo híbrido <=32GB combina BW de VRAM + PCIe/DDR5 RAM según % de capas en GPU. |

---

## 4. Comparativa vs Artificial Analysis (AA v4) y Vending-Bench

| Dimensión | Artificial Analysis + Vending-Bench | AI-Portal & AI-CLI Vals Local Index |
|---|---|---|
| **Objetivo principal** | Ranking general de modelos frontier en la nube vía APIs pagas. | Comparar **modelos ejecutables localmente (<= 32 GB RAM/VRAM)**, sus **cuantizaciones GGUF** y **cuantizadores** (`unsloth` vs `bartowski` vs origen). |
| **Pruebas de Capacidad** | 10 benchmarks frontier largos (`GDPval`, `AIME`, `GPQA`, `LiveCodeBench`, `IFBench`, `Tau²-Bench`, `Terminal-Bench`, `Vending-Bench`). | 25 pruebas deterministas reproducibles en < 5 min GPU (Python aislado, SQLite real, Matemáticas, Lógica, IFEval ES/EN, Sistemas, JSON y **Simulador Económico $500 / 8 días**). |
| **Simulación Financiera** | *Vending-Bench* mide horizonte ultra-largo (días/meses con APIs costosas). | *Vending Capital Sim* ($500 iniciales, 8 días, inventario/elasticidad/renta/herramientas JSON), optimizado para ejecutarse en GPUs Colab (T4/L4/A100/H100) o GPUs locales. |
| **Degradación por Cuantización** | No aplica (APIs FP8/BF16 opacas). | **Medida directamente:** `KL-Divergence`, `WikiText-2 ΔPPL`, pérdida de precisión por dominio (`Q8_0` vs `UD-Q4_K_XL` vs `Q4_K_M` vs `IQ3_M`). |
| **Economía y Hardware** | Precio oficial API (`$/1M` in/out) y velocidad del proveedor cloud. | **Simulación `$1/$5`** por tarea y suite + perfil exacto del hardware usado (**Colab T4 320 GB/s, L4 300 GB/s, A100 1935 GB/s, H100 3350 GB/s** o iGPU/RX/RTX local) + **calculadora interactiva de tok/s por Bandwidth y VRAM**. |
| **Reproducibilidad Plug & Play** | Solo endpoints propietarios. | Descarga directa de preset [`.conf`](file:///home/termihoe/Documents/ai-portal/web/public/presets/) para `ai-cli` y comando exacto `llama-server`. |
