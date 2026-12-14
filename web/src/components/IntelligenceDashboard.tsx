import { useCallback, useEffect, useMemo, useState } from 'react';
import { CHAMFER_CARD, CHAMFER_PILL } from '../lib/obsidianTheme';
import type { GeneratedDataset, ModelRecord, QuantEntry } from '../lib/types';

interface IntelligenceDashboardProps {
  initialDataset: GeneratedDataset;
  siteUrl?: string;
}

type DomainKey = 'code' | 'math' | 'reasoning' | 'writing' | 'knowledge' | 'agentic';

interface DomainMeta {
  key: DomainKey;
  label: string;
  short: string;
  weightPct: number;
  desc: string;
}

const DOMAINS: DomainMeta[] = [
  { key: 'code', label: 'Código Ejecutable', short: 'Cód.', weightPct: 25, desc: 'Python aislado & SQLite SQL real' },
  { key: 'math', label: 'Matemáticas', short: 'Mat.', weightPct: 20, desc: 'Álgebra, probabilidad y conteo' },
  { key: 'reasoning', label: 'Razonamiento', short: 'Razón.', weightPct: 20, desc: 'Lógica formal y traza de estado' },
  { key: 'writing', label: 'Redacción (IFEval)', short: 'Redac.', weightPct: 15, desc: 'Síntesis fiel ES/EN bajo reglas' },
  { key: 'knowledge', label: 'Conocimiento Técnico', short: 'Conoc.', weightPct: 10, desc: 'Sistemas, redes, física y LLMs' },
  { key: 'agentic', label: 'Agéntico & JSON', short: 'JSON', weightPct: 10, desc: 'Esquemas estrictos y tool calls' },
];

type SortMetric = 'overall' | 'intelligence' | 'speed' | 'vram' | DomainKey;
type ViewMode = 'best_overall' | 'sweet_spot' | 'all_quants';
type ScatterXAxis = 'tg128_tps' | 'vram_gb' | 'kl_divergence';

interface BenchmarkRow {
  rowId: string;
  model: ModelRecord;
  quant: QuantEntry;
  overall: number;
  intelligence: number;
  vramGb: number;
  domains: Record<DomainKey, number>;
  isVerified: boolean;
}

const COMPARE_COLORS = ['#EF4444', '#F97316', '#34D399'];

function resolveDomainValue(quant: QuantEntry, key: DomainKey): number {
  const raw = quant.domain_scores?.[key];
  if (typeof raw === 'number' && !Number.isNaN(raw)) {
    return raw;
  }
  const base = quant.eval_pass_rate !== null ? quant.eval_pass_rate * 100 : quant.quality_score * 0.78;
  if (key === 'code' && quant.eval_code_pass_rate !== null) return Number((quant.eval_code_pass_rate * 100).toFixed(1));
  if (key === 'agentic' && quant.eval_json_valid_rate !== null) return Number((quant.eval_json_valid_rate * 100).toFixed(1));
  return Number(Math.max(0, Math.min(100, base)).toFixed(1));
}

function buildRows(dataset: GeneratedDataset, viewMode: ViewMode): BenchmarkRow[] {
  const rows: BenchmarkRow[] = [];
  for (const model of dataset.models) {
    let selectedQuants: QuantEntry[] = [];
    if (viewMode === 'all_quants') {
      selectedQuants = model.quants;
    } else if (viewMode === 'sweet_spot') {
      const sweet = model.quants.find((q) => q.quant_name === model.sweet_spot_quant) || model.quants[0];
      if (sweet) selectedQuants = [sweet];
    } else {
      const best = [...model.quants].sort(
        (a, b) => (b.overall_score ?? b.quality_score) - (a.overall_score ?? a.quality_score),
      )[0];
      if (best) selectedQuants = [best];
    }

    for (const quant of selectedQuants) {
      const domains: Record<DomainKey, number> = {
        code: resolveDomainValue(quant, 'code'),
        math: resolveDomainValue(quant, 'math'),
        reasoning: resolveDomainValue(quant, 'reasoning'),
        writing: resolveDomainValue(quant, 'writing'),
        knowledge: resolveDomainValue(quant, 'knowledge'),
        agentic: resolveDomainValue(quant, 'agentic'),
      };
      const intelligence =
        typeof quant.intelligence_index === 'number'
          ? quant.intelligence_index
          : Number(
              (
                domains.code * 0.25 +
                domains.math * 0.2 +
                domains.reasoning * 0.2 +
                domains.writing * 0.15 +
                domains.knowledge * 0.1 +
                domains.agentic * 0.1
              ).toFixed(1),
            );
      const overall = typeof quant.overall_score === 'number' ? quant.overall_score : quant.quality_score;

      rows.push({
        rowId: `${model.slug}::${quant.quant_name}`,
        model,
        quant,
        overall,
        intelligence,
        vramGb: Number((quant.vram_total_8k_mib / 1024).toFixed(2)),
        domains,
        isVerified: model.measurement_source !== 'seed_demo_calibrated',
      });
    }
  }
  return rows;
}

export function IntelligenceDashboard({
  initialDataset,
  siteUrl = 'https://ai-portal.prismabitetesting.xyz',
}: IntelligenceDashboardProps) {
  const [dataset, setDataset] = useState<GeneratedDataset>(initialDataset);
  const [liveStatus, setLiveStatus] = useState<'static' | 'syncing' | 'live'>('static');
  const [search, setSearch] = useState('');
  const [vramFilter, setVramFilter] = useState<string>('all');
  const [sourceFilter, setSourceFilter] = useState<'all' | 'verified'>('all');
  const [viewMode, setViewMode] = useState<ViewMode>('best_overall');
  const [sortBy, setSortBy] = useState<SortMetric>('overall');
  const [scatterX, setScatterX] = useState<ScatterXAxis>('tg128_tps');
  const [pinnedIds, setPinnedIds] = useState<string[]>([]);
  const [copiedCmd, setCopiedCmd] = useState<'colab' | 'aicli' | null>(null);

  const syncFromApi = useCallback(async () => {
    setLiveStatus('syncing');
    try {
      const res = await fetch('/api/benchmarks', { cache: 'no-store' });
      if (!res.ok) {
        setLiveStatus('static');
        return;
      }
      const fresh = (await res.json()) as GeneratedDataset;
      if (Array.isArray(fresh?.models)) {
        setDataset(fresh);
        setLiveStatus('live');
      } else {
        setLiveStatus('static');
      }
    } catch {
      setLiveStatus('static');
    }
  }, []);

  useEffect(() => {
    void syncFromApi();
  }, [syncFromApi]);

  const allRows = useMemo(() => buildRows(dataset, viewMode), [dataset, viewMode]);

  const filteredRows = useMemo(() => {
    const q = search.trim().toLowerCase();
    const tier = vramFilter === 'all' ? null : Number(vramFilter);

    const list = allRows.filter((row) => {
      if (sourceFilter === 'verified' && !row.isVerified) return false;
      if (tier !== null && !row.quant.fits_tiers_8k_gb.includes(tier)) return false;
      if (!q) return true;
      return (
        row.model.name.toLowerCase().includes(q) ||
        row.model.creator.toLowerCase().includes(q) ||
        row.quant.quant_name.toLowerCase().includes(q) ||
        row.quant.gpu_measured.toLowerCase().includes(q) ||
        row.model.tags.some((t) => t.toLowerCase().includes(q))
      );
    });

    list.sort((a, b) => {
      if (sortBy === 'overall') return b.overall - a.overall || b.intelligence - a.intelligence;
      if (sortBy === 'intelligence') return b.intelligence - a.intelligence || b.overall - a.overall;
      if (sortBy === 'speed') return b.quant.tg128_tps - a.quant.tg128_tps;
      if (sortBy === 'vram') return a.vramGb - b.vramGb;
      return b.domains[sortBy] - a.domains[sortBy] || b.overall - a.overall;
    });
    return list;
  }, [allRows, search, vramFilter, sourceFilter, sortBy]);

  const activePinnedRows = useMemo(() => {
    const valid = pinnedIds
      .map((id) => filteredRows.find((r) => r.rowId === id) || allRows.find((r) => r.rowId === id))
      .filter((r): r is BenchmarkRow => Boolean(r));
    if (valid.length > 0) return valid.slice(0, 3);
    return filteredRows.slice(0, Math.min(3, filteredRows.length));
  }, [pinnedIds, filteredRows, allRows]);

  const togglePin = (rowId: string) => {
    setPinnedIds((prev) => {
      if (prev.includes(rowId)) {
        return prev.filter((id) => id !== rowId);
      }
      if (prev.length >= 3) {
        return [...prev.slice(1), rowId];
      }
      return [...prev, rowId];
    });
  };

  // Top KPI winners across the whole dataset (always based on best_overall view so numbers stay consistent)
  const kpiBestRows = useMemo(() => buildRows(dataset, 'best_overall'), [dataset]);
  const topOverall = useMemo(
    () => [...kpiBestRows].sort((a, b) => b.overall - a.overall)[0],
    [kpiBestRows],
  );
  const topIntel = useMemo(
    () => [...kpiBestRows].sort((a, b) => b.intelligence - a.intelligence)[0],
    [kpiBestRows],
  );
  const topSpeed = useMemo(
    () => [...allRows].sort((a, b) => b.quant.tg128_tps - a.quant.tg128_tps)[0],
    [allRows],
  );

  // Scatter chart geometry (SVG 560 x 300)
  const chartW = 560;
  const chartH = 300;
  const padL = 52;
  const padR = 24;
  const padT = 22;
  const padB = 42;
  const plotW = chartW - padL - padR;
  const plotH = chartH - padT - padB;

  const getXVal = (r: BenchmarkRow) => {
    if (scatterX === 'vram_gb') return r.vramGb;
    if (scatterX === 'kl_divergence') return r.quant.kl_divergence ?? 0;
    return r.quant.tg128_tps;
  };

  const xValues = filteredRows.map(getXVal);
  const xMin = xValues.length ? Math.min(...xValues) : 0;
  const xMax = xValues.length ? Math.max(...xValues) : 100;
  const xPad = Math.max(0.05, (xMax - xMin) * 0.14 || 10);
  const xLow = scatterX === 'kl_divergence' ? 0 : Math.max(0, xMin - xPad);
  const xHigh = xMax + xPad;

  const yValues = filteredRows.map((r) => r.overall);
  const yLow = yValues.length ? Math.max(0, Math.floor((Math.min(...yValues) - 6) / 5) * 5) : 40;
  const yHigh = 100;

  const toSvgX = (val: number) => padL + ((val - xLow) / Math.max(0.001, xHigh - xLow)) * plotW;
  const toSvgY = (val: number) => padT + ((yHigh - val) / Math.max(1, yHigh - yLow)) * plotH;

  // Radar SVG geometry (cx=155, cy=135, radius=92)
  const radarCx = 155;
  const radarCy = 135;
  const radarR = 92;

  const radarPoint = (index: number, pct: number) => {
    const angle = (-Math.PI / 2) + (index * (2 * Math.PI)) / DOMAINS.length;
    const dist = (Math.max(0, Math.min(100, pct)) / 100) * radarR;
    return {
      x: radarCx + Math.cos(angle) * dist,
      y: radarCy + Math.sin(angle) * dist,
    };
  };

  const colabCmd = `git clone https://github.com/termijow/ai-portal /content/ai-portal && \\
PYTHONPATH=/content/ai-portal python3 -m runner.colab_run_and_push \\
  --hf-repo unsloth/Qwen3.5-9B-GGUF \\
  --quants Qwen3.5-9B-Q8_0.gguf Qwen3.5-9B-UD-Q4_K_XL.gguf \\
  --setup-llama \\
  --server-url ${siteUrl}`;

  const aicliCmd = `ai arena --suite vals --push-portal ${siteUrl}`;

  const copyText = (which: 'colab' | 'aicli', text: string) => {
    void navigator.clipboard?.writeText(text);
    setCopiedCmd(which);
    window.setTimeout(() => setCopiedCmd(null), 1800);
  };

  return (
    <div className="space-y-8">
      {/* Status strip + KPI summary cards */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-white/10 bg-black/50 px-4 py-2.5 font-mono-tech text-[11px]">
        <div className="flex flex-wrap items-center gap-3">
          <span
            className={`inline-flex items-center gap-1.5 rounded border px-2 py-0.5 font-bold uppercase ${
              liveStatus === 'live'
                ? 'border-emerald-500/40 bg-emerald-500/15 text-emerald-300'
                : 'border-amber-500/40 bg-amber-500/15 text-amber-300'
            }`}
          >
            <span className={`h-1.5 w-1.5 rounded-full ${liveStatus === 'live' ? 'bg-emerald-400 animate-pulse' : 'bg-amber-400'}`} />
            {liveStatus === 'live' ? 'LIVE HTTP API (/api/benchmarks)' : 'SNAPSHOT ESTÁTICO'}
          </span>
          <span className="text-zinc-400">
            Endpoint Colab/CLI: <code className="text-red-300">{siteUrl}/api/benchmarks/submit</code>
          </span>
        </div>

        <button
          type="button"
          onClick={() => void syncFromApi()}
          style={{ clipPath: CHAMFER_PILL }}
          className="border border-white/15 bg-white/5 px-3 py-1 text-zinc-200 transition hover:border-red-400/50 hover:text-white"
        >
          {liveStatus === 'syncing' ? 'Sincronizando...' : '↻ Actualizar en vivo'}
        </button>
      </div>

      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <div style={{ clipPath: CHAMFER_CARD }} className="border border-red-500/40 bg-gradient-to-br from-red-950/45 via-zinc-950 to-black p-5">
          <div className="font-mono-tech text-[10px] uppercase tracking-[0.2em] text-red-400">
            #1 PUNTAJE GENERAL
          </div>
          {topOverall && (
            <>
              <div className="mt-2 flex items-baseline gap-2">
                <span className="font-mono-tech text-4xl font-black text-white">{topOverall.overall.toFixed(1)}</span>
                <span className="font-mono-tech text-xs text-zinc-400">/100</span>
              </div>
              <div className="mt-2 font-syne text-base font-bold text-white">{topOverall.model.name}</div>
              <div className="mt-0.5 font-mono-tech text-[11px] text-zinc-400">
                {topOverall.quant.quant_name} · {topOverall.quant.tg128_tps} tok/s · {topOverall.vramGb} GB
              </div>
            </>
          )}
        </div>

        <div style={{ clipPath: CHAMFER_CARD }} className="border border-white/15 bg-zinc-950 p-5">
          <div className="font-mono-tech text-[10px] uppercase tracking-[0.2em] text-orange-400">
            #1 VALS INTELLIGENCE INDEX
          </div>
          {topIntel && (
            <>
              <div className="mt-2 flex items-baseline gap-2">
                <span className="font-mono-tech text-4xl font-black text-orange-300">{topIntel.intelligence.toFixed(1)}</span>
                <span className="font-mono-tech text-xs text-zinc-400">/100</span>
              </div>
              <div className="mt-2 font-syne text-base font-bold text-white">{topIntel.model.name}</div>
              <div className="mt-0.5 font-mono-tech text-[11px] text-zinc-400">
                Cód {topIntel.domains.code}% · Mat {topIntel.domains.math}% · Razón {topIntel.domains.reasoning}%
              </div>
            </>
          )}
        </div>

        <div style={{ clipPath: CHAMFER_CARD }} className="border border-white/15 bg-zinc-950 p-5">
          <div className="font-mono-tech text-[10px] uppercase tracking-[0.2em] text-emerald-400">
            MÁXIMO THROUGHPUT
          </div>
          {topSpeed && (
            <>
              <div className="mt-2 flex items-baseline gap-2">
                <span className="font-mono-tech text-4xl font-black text-emerald-300">{topSpeed.quant.tg128_tps}</span>
                <span className="font-mono-tech text-xs text-zinc-400">tok/s</span>
              </div>
              <div className="mt-2 font-syne text-base font-bold text-white">{topSpeed.model.name}</div>
              <div className="mt-0.5 font-mono-tech text-[11px] text-zinc-400">
                {topSpeed.quant.quant_name} · {topSpeed.quant.gpu_measured}
              </div>
            </>
          )}
        </div>

        <div style={{ clipPath: CHAMFER_CARD }} className="border border-white/15 bg-zinc-950 p-5">
          <div className="font-mono-tech text-[10px] uppercase tracking-[0.2em] text-zinc-400">
            SUITE MULTI-DOMINIO
          </div>
          <div className="mt-2 flex items-baseline gap-2">
            <span className="font-mono-tech text-4xl font-black text-white">{dataset.summary.total_models}</span>
            <span className="font-mono-tech text-xs text-zinc-400">modelos · {dataset.summary.total_quants} quants</span>
          </div>
          <div className="mt-2 text-xs text-zinc-300">
            6 áreas evaluadas (24 pruebas deterministas c/ ejecución Python &amp; SQLite).
          </div>
          <div className="mt-1 font-mono-tech text-[11px] text-red-300">
            Verificados Colab/Local: {dataset.summary.verified_models}
          </div>
        </div>
      </div>

      {/* Controls Bar */}
      <div style={{ clipPath: CHAMFER_CARD }} className="border border-white/15 bg-zinc-950 p-5">
        <div className="flex flex-col gap-4 lg:flex-row lg:items-center lg:justify-between">
          <div className="flex flex-wrap items-center gap-3">
            <input
              type="search"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Buscar modelo, GPU (T4, L4, H100), quant..."
              className="w-64 rounded-lg border border-white/15 bg-black/80 px-3.5 py-2 font-mono-tech text-xs text-white placeholder:text-zinc-500 focus:border-red-500 focus:outline-none"
            />

            <select
              value={vramFilter}
              onChange={(e) => setVramFilter(e.target.value)}
              aria-label="Filtrar por VRAM disponible"
              className="rounded-lg border border-white/15 bg-black/80 px-3.5 py-2 font-mono-tech text-xs text-zinc-200 focus:border-red-500 focus:outline-none"
            >
              <option value="all">Todas las GPUs</option>
              <option value="4">Cabe en 4 GB VRAM</option>
              <option value="6">Cabe en 6 GB VRAM</option>
              <option value="8">Cabe en 8 GB VRAM</option>
              <option value="12">Cabe en 12 GB VRAM</option>
              <option value="16">Cabe en 16 GB VRAM (T4)</option>
              <option value="24">Cabe en 24 GB VRAM (L4)</option>
              <option value="48">Cabe en 48+ GB (A100/H100)</option>
            </select>

            <select
              value={viewMode}
              onChange={(e) => setViewMode(e.target.value as ViewMode)}
              aria-label="Modo de cuantización"
              className="rounded-lg border border-white/15 bg-black/80 px-3.5 py-2 font-mono-tech text-xs text-zinc-200 focus:border-red-500 focus:outline-none"
            >
              <option value="best_overall">Mejor Puntaje por Modelo</option>
              <option value="sweet_spot">Sweet Spot Calidad/VRAM</option>
              <option value="all_quants">Todas las Cuantizaciones</option>
            </select>

            <button
              type="button"
              onClick={() => setSourceFilter((s) => (s === 'all' ? 'verified' : 'all'))}
              style={{ clipPath: CHAMFER_PILL }}
              className={`border px-3 py-2 font-mono-tech text-[11px] uppercase tracking-wider transition ${
                sourceFilter === 'verified'
                  ? 'border-emerald-500 bg-emerald-500/20 font-bold text-emerald-300'
                  : 'border-white/15 bg-white/[0.03] text-zinc-400 hover:text-white'
              }`}
            >
              {sourceFilter === 'verified' ? '✓ Solo Verificados' : 'Incluir Seed Demo'}
            </button>
          </div>

          <div className="flex flex-wrap items-center gap-1.5 font-mono-tech text-[10px] uppercase tracking-wider">
            <span className="mr-1 text-zinc-500">Ordenar:</span>
            {(
              [
                ['overall', 'General'],
                ['intelligence', 'Vals Index'],
                ['code', 'Código'],
                ['math', 'Mate'],
                ['reasoning', 'Razón.'],
                ['writing', 'Redac.'],
                ['knowledge', 'Conoc.'],
                ['agentic', 'JSON'],
                ['speed', 'tok/s'],
                ['vram', 'VRAM'],
              ] as [SortMetric, string][]
            ).map(([metric, label]) => (
              <button
                key={metric}
                type="button"
                onClick={() => setSortBy(metric)}
                style={{ clipPath: CHAMFER_PILL }}
                className={`border px-2.5 py-1.5 transition ${
                  sortBy === metric
                    ? 'border-red-500 bg-[#DC2626] font-bold text-white shadow-[0_0_16px_-4px_rgba(220,38,38,0.65)]'
                    : 'border-white/10 bg-white/[0.02] text-zinc-400 hover:border-white/25 hover:text-white'
                }`}
              >
                {label}
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* 2-Column Artificial Analysis Analytics Grid */}
      <div className="grid gap-6 lg:grid-cols-12">
        {/* Left: Interactive Scatter Plot */}
        <div style={{ clipPath: CHAMFER_CARD }} className="border border-white/15 bg-[#0B0B0E] p-5 sm:p-6 lg:col-span-7">
          <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
            <div>
              <div className="font-mono-tech text-[10px] uppercase tracking-[0.2em] text-red-400">
                ANÁLISIS INTELIGENCIA VS RENDIMIENTO
              </div>
              <h3 className="mt-1 font-syne text-xl font-bold text-white">
                Puntaje General vs {scatterX === 'tg128_tps' ? 'Velocidad (tok/s)' : scatterX === 'vram_gb' ? 'VRAM 8K (GB)' : 'KL-Divergence'}
              </h3>
            </div>

            <div className="flex gap-1.5 font-mono-tech text-[10px] uppercase">
              {(
                [
                  ['tg128_tps', 'tok/s'],
                  ['vram_gb', 'VRAM GB'],
                  ['kl_divergence', 'KL-Div'],
                ] as [ScatterXAxis, string][]
              ).map(([axis, lbl]) => (
                <button
                  key={axis}
                  type="button"
                  onClick={() => setScatterX(axis)}
                  style={{ clipPath: CHAMFER_PILL }}
                  className={`border px-2.5 py-1 transition ${
                    scatterX === axis
                      ? 'border-red-500 bg-red-500/20 font-bold text-red-300'
                      : 'border-white/15 bg-black/50 text-zinc-400 hover:text-white'
                  }`}
                >
                  {lbl}
                </button>
              ))}
            </div>
          </div>

          <svg viewBox={`0 0 ${chartW} ${chartH}`} className="w-full overflow-visible rounded-xl border border-white/10 bg-[#070709]">
            {[0, 0.25, 0.5, 0.75, 1].map((ratio) => {
              const y = padT + ratio * plotH;
              const yLabel = Math.round(yHigh - ratio * (yHigh - yLow));
              return (
                <g key={`y-${ratio}`}>
                  <line x1={padL} y1={y} x2={chartW - padR} y2={y} stroke="rgba(255,255,255,0.07)" strokeDasharray="3 3" />
                  <text x={padL - 8} y={y + 4} textAnchor="end" className="fill-zinc-500 font-mono-tech text-[10px]">
                    {yLabel}
                  </text>
                </g>
              );
            })}

            {[0, 0.25, 0.5, 0.75, 1].map((ratio) => {
              const x = padL + ratio * plotW;
              const val = xLow + ratio * (xHigh - xLow);
              return (
                <g key={`x-${ratio}`}>
                  <line x1={x} y1={padT} x2={x} y2={chartH - padB} stroke="rgba(255,255,255,0.06)" strokeDasharray="3 3" />
                  <text x={x} y={chartH - 18} textAnchor="middle" className="fill-zinc-500 font-mono-tech text-[10px]">
                    {scatterX === 'kl_divergence' ? val.toFixed(2) : Math.round(val)}
                  </text>
                </g>
              );
            })}

            <text
              x={chartW / 2}
              y={chartH - 4}
              textAnchor="middle"
              className="fill-zinc-400 font-mono-tech text-[9px] uppercase tracking-widest"
            >
              {scatterX === 'tg128_tps'
                ? 'Generación tg128 (tokens / seg) →'
                : scatterX === 'vram_gb'
                  ? 'VRAM Total 8K Context (GB)'
                  : 'KL-Divergence vs Referencia (menor = más fiel)'}
            </text>

            {filteredRows.map((row) => {
              const cx = toSvgX(getXVal(row));
              const cy = toSvgY(row.overall);
              const pinIdx = activePinnedRows.findIndex((p) => p.rowId === row.rowId);
              const color = pinIdx >= 0 ? COMPARE_COLORS[pinIdx] : row.quant.is_pareto ? '#EF4444' : '#71717A';
              const radius = Math.max(5.5, Math.min(13, 4.5 + Math.sqrt(row.model.architecture.params_b) * 1.3));
              return (
                <g
                  key={row.rowId}
                  onClick={() => togglePin(row.rowId)}
                  className="cursor-pointer"
                >
                  <title>{`${row.model.name} (${row.quant.quant_name}): Puntaje ${row.overall} | Vals ${row.intelligence} | ${row.quant.tg128_tps} tok/s | ${row.vramGb} GB`}</title>
                  {pinIdx >= 0 && (
                    <circle cx={cx} cy={cy} r={radius + 5} fill="none" stroke={color} strokeOpacity={0.45} strokeWidth={2} />
                  )}
                  <circle
                    cx={cx}
                    cy={cy}
                    r={radius}
                    fill={color}
                    fillOpacity={pinIdx >= 0 ? 0.92 : 0.7}
                    stroke="#FFFFFF"
                    strokeOpacity={pinIdx >= 0 ? 0.9 : 0.3}
                    strokeWidth={pinIdx >= 0 ? 1.5 : 1}
                  />
                  <text
                    x={cx}
                    y={cy - radius - 5}
                    textAnchor="middle"
                    className={`font-mono-tech text-[9px] ${pinIdx >= 0 ? 'fill-white font-bold' : 'fill-zinc-400'}`}
                  >
                    {row.model.name.split(' ').slice(0, 2).join(' ')} ({row.quant.quant_name})
                  </text>
                </g>
              );
            })}
          </svg>
          <p className="mt-3 font-mono-tech text-[11px] text-zinc-400">
            Haz clic en cualquier punto o fila para fijar hasta 3 modelos en el comparador multi-dominio. Tamaño del círculo = parámetros del modelo.
          </p>
        </div>

        {/* Right: 6-Domain Radar Comparison + Bars */}
        <div style={{ clipPath: CHAMFER_CARD }} className="border border-white/15 bg-[#0B0B0E] p-5 sm:p-6 lg:col-span-5">
          <div className="font-mono-tech text-[10px] uppercase tracking-[0.2em] text-red-400">
            PERFIL VALS MULTI-DOMINIO (0–100)
          </div>
          <h3 className="mt-1 font-syne text-xl font-bold text-white">
            Comparativa por Área
          </h3>

          {/* Pinned Legend */}
          <div className="mt-3 flex flex-wrap gap-2">
            {activePinnedRows.map((row, idx) => (
              <button
                key={row.rowId}
                type="button"
                onClick={() => togglePin(row.rowId)}
                className="inline-flex items-center gap-1.5 rounded border border-white/15 bg-black/70 px-2.5 py-1 font-mono-tech text-[11px] text-zinc-200 transition hover:border-red-400"
              >
                <span className="h-2.5 w-2.5 rounded-full" style={{ backgroundColor: COMPARE_COLORS[idx] }} />
                <span>{row.model.name}</span>
                <span className="text-zinc-500">({row.quant.quant_name})</span>
              </button>
            ))}
          </div>

          {/* Hexagonal Radar SVG */}
          <div className="mt-2 flex justify-center">
            <svg viewBox="0 0 310 270" className="h-60 w-full max-w-[320px]">
              {[25, 50, 75, 100].map((ring) => {
                const pts = DOMAINS.map((_, i) => {
                  const p = radarPoint(i, ring);
                  return `${p.x.toFixed(1)},${p.y.toFixed(1)}`;
                }).join(' ');
                return (
                  <polygon
                    key={ring}
                    points={pts}
                    fill="none"
                    stroke="rgba(255,255,255,0.1)"
                    strokeWidth={ring === 100 ? 1.2 : 0.8}
                  />
                );
              })}

              {DOMAINS.map((dom, i) => {
                const edge = radarPoint(i, 100);
                const lblPt = radarPoint(i, 118);
                return (
                  <g key={dom.key}>
                    <line
                      x1={radarCx}
                      y1={radarCy}
                      x2={edge.x}
                      y2={edge.y}
                      stroke="rgba(255,255,255,0.12)"
                      strokeWidth={1}
                    />
                    <text
                      x={lblPt.x}
                      y={lblPt.y + 3}
                      textAnchor="middle"
                      className="fill-zinc-300 font-mono-tech text-[9px] font-bold uppercase"
                    >
                      {dom.short}
                    </text>
                  </g>
                );
              })}

              {activePinnedRows.map((row, idx) => {
                const color = COMPARE_COLORS[idx];
                const polyPts = DOMAINS.map((dom, i) => {
                  const p = radarPoint(i, row.domains[dom.key]);
                  return `${p.x.toFixed(1)},${p.y.toFixed(1)}`;
                }).join(' ');
                return (
                  <g key={row.rowId}>
                    <polygon
                      points={polyPts}
                      fill={color}
                      fillOpacity={0.14}
                      stroke={color}
                      strokeWidth={2}
                    />
                    {DOMAINS.map((dom, i) => {
                      const p = radarPoint(i, row.domains[dom.key]);
                      return <circle key={`${row.rowId}-${dom.key}`} cx={p.x} cy={p.y} r={3} fill={color} />;
                    })}
                  </g>
                );
              })}
            </svg>
          </div>

          {/* Domain Bars for top pinned model */}
          {activePinnedRows[0] && (
            <div className="mt-2 space-y-2 border-t border-white/10 pt-3">
              {DOMAINS.map((dom) => {
                const score = activePinnedRows[0].domains[dom.key];
                return (
                  <div key={dom.key}>
                    <div className="flex justify-between font-mono-tech text-[11px]">
                      <span className="text-zinc-300">
                        {dom.label} <span className="text-zinc-500">({dom.weightPct}%)</span>
                      </span>
                      <span className="font-bold text-white">{score.toFixed(1)}%</span>
                    </div>
                    <div className="mt-1 h-1.5 w-full overflow-hidden rounded-full bg-white/10">
                      <div
                        className="h-full rounded-full bg-gradient-to-r from-[#DC2626] to-[#F97316]"
                        style={{ width: `${Math.min(100, Math.max(2, score))}%` }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      </div>

      {/* Full Multi-Domain Artificial Analysis Table */}
      <div style={{ clipPath: CHAMFER_CARD }} className="border border-white/15 bg-zinc-950 p-5 sm:p-7">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
          <div>
            <span className="font-mono-tech text-[10px] uppercase tracking-[0.2em] text-red-400">
              RANKING UNIFICADO // {filteredRows.length} ENTRADAS
            </span>
            <h3 className="mt-1 font-syne text-2xl font-bold text-white">
              Tabla Comparativa Vals Index &amp; Puntaje General
            </h3>
          </div>
          <span className="font-mono-tech text-[11px] text-zinc-500">
            Clic en una fila para comparar en el radar ↑
          </span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full min-w-[1060px] border-collapse text-left text-xs">
            <thead>
              <tr className="border-b border-white/10 font-mono-tech text-[10px] uppercase tracking-wider text-zinc-400">
                <th className="py-3 pr-2">#</th>
                <th className="py-3 pr-4">Modelo &amp; Quant</th>
                <th className="px-2 py-3 text-red-400">Puntaje General</th>
                <th className="px-2 py-3 text-orange-300">Vals Index</th>
                {DOMAINS.map((d) => (
                  <th key={d.key} className="px-2 py-3 text-center" title={d.desc}>
                    {d.short}
                  </th>
                ))}
                <th className="px-2 py-3 text-right">tok/s</th>
                <th className="px-2 py-3 text-right">VRAM 8K</th>
                <th className="px-2 py-3 text-right">KL-Div</th>
                <th className="pl-3 py-3 text-right">Detalle</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-white/10">
              {filteredRows.map((row, idx) => {
                const pinIdx = activePinnedRows.findIndex((p) => p.rowId === row.rowId);
                return (
                  <tr
                    key={row.rowId}
                    onClick={() => togglePin(row.rowId)}
                    className={`cursor-pointer transition hover:bg-red-950/20 ${
                      pinIdx >= 0 ? 'bg-red-950/15' : ''
                    }`}
                  >
                    <td className="py-3.5 pr-2 font-mono-tech text-zinc-500">
                      {idx + 1}
                    </td>
                    <td className="py-3.5 pr-4">
                      <div className="flex flex-wrap items-center gap-2">
                        {pinIdx >= 0 && (
                          <span
                            className="inline-block h-2 w-2 rounded-full"
                            style={{ backgroundColor: COMPARE_COLORS[pinIdx] }}
                          />
                        )}
                        <span className="font-syne text-sm font-bold text-white">{row.model.name}</span>
                        <span className="border border-red-500/35 bg-red-500/10 px-1.5 py-0.5 font-mono-tech text-[10px] font-bold text-red-300">
                          {row.quant.quant_name}
                        </span>
                        <span
                          className={`rounded border px-1.5 py-0.5 font-mono-tech text-[9px] font-bold uppercase ${
                            row.isVerified
                              ? 'border-emerald-500/40 bg-emerald-500/15 text-emerald-300'
                              : 'border-amber-500/40 bg-amber-500/15 text-amber-300'
                          }`}
                        >
                          {row.model.measurement_source === 'local_verified'
                            ? 'Local'
                            : row.isVerified
                              ? 'CUDA'
                              : 'Seed'}
                        </span>
                      </div>
                      <div className="mt-0.5 font-mono-tech text-[10px] text-zinc-500">
                        {row.model.architecture.params_b}B
                        {row.model.architecture.is_moe ? ` (${row.model.architecture.active_params_b}B activos)` : ''} ·{' '}
                        {row.quant.gpu_measured}
                      </div>
                    </td>
                    <td className="px-2 py-3.5">
                      <span
                        style={{ clipPath: CHAMFER_PILL }}
                        className="inline-flex items-baseline gap-1 bg-gradient-to-r from-[#DC2626] to-[#B91C1C] px-3 py-1 font-mono-tech text-sm font-black text-white shadow-[0_0_16px_-4px_rgba(220,38,38,0.6)]"
                      >
                        {row.overall.toFixed(1)}
                      </span>
                    </td>
                    <td className="px-2 py-3.5 font-mono-tech text-sm font-bold text-orange-300">
                      {row.intelligence.toFixed(1)}
                    </td>
                    {DOMAINS.map((d) => {
                      const val = row.domains[d.key];
                      const tone =
                        val >= 85 ? 'text-emerald-300' : val >= 70 ? 'text-zinc-100' : 'text-amber-300';
                      return (
                        <td key={d.key} className={`px-2 py-3.5 text-center font-mono-tech font-semibold ${tone}`}>
                          {val.toFixed(0)}%
                        </td>
                      );
                    })}
                    <td className="px-2 py-3.5 text-right font-mono-tech font-bold text-white">
                      {row.quant.tg128_tps}
                    </td>
                    <td className="px-2 py-3.5 text-right font-mono-tech font-semibold text-amber-300">
                      {row.vramGb.toFixed(2)} GB
                    </td>
                    <td className="px-2 py-3.5 text-right font-mono-tech text-zinc-300">
                      {row.quant.kl_divergence !== null ? row.quant.kl_divergence.toFixed(3) : '0.000'}
                    </td>
                    <td className="pl-3 py-3.5 text-right" onClick={(e) => e.stopPropagation()}>
                      <a
                        href={`/models/${row.model.slug}/`}
                        style={{ clipPath: CHAMFER_PILL }}
                        className="inline-block border border-white/15 bg-white/5 px-3 py-1.5 font-mono-tech text-[10px] font-bold uppercase text-zinc-200 transition hover:border-red-500 hover:bg-red-500/20 hover:text-white"
                      >
                        Pareto ↗
                      </a>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
          {filteredRows.length === 0 && (
            <div className="py-10 text-center font-mono-tech text-sm text-zinc-400">
              No hay resultados para los filtros seleccionados.
            </div>
          )}
        </div>
      </div>

      {/* Methodology & Automated Submission Box */}
      <div className="grid gap-6 lg:grid-cols-2">
        <div style={{ clipPath: CHAMFER_CARD }} className="border border-white/15 bg-[#0B0B0E] p-6">
          <div className="font-mono-tech text-[10px] uppercase tracking-[0.2em] text-red-400">
            FÓRMULA DE EVALUACIÓN // VALS LOCAL INDEX
          </div>
          <h3 className="mt-1 font-syne text-xl font-bold text-white">Cómo se calcula el Puntaje General</h3>
          <p className="mt-2 text-xs leading-relaxed text-zinc-300">
            Cada cuantización se evalúa en vivo sobre <code className="text-red-300">llama-server</code> con 24 tareas deterministas
            (código Python ejecutado con assertions reales, queries SQLite en memoria, matemáticas, lógica, redacción española/inglesa IFEval y extracción JSON estricta):
          </p>
          <div className="mt-4 space-y-2 rounded-lg border border-white/10 bg-black/70 p-4 font-mono-tech text-[11px] text-zinc-300">
            <div>
              <strong className="text-orange-300">Vals Intelligence Index (0–100)</strong> = 0.25·Código + 0.20·Mate + 0.20·Razonamiento + 0.15·Redacción + 0.10·Conocimiento + 0.10·Agéntico
            </div>
            <div>
              <strong className="text-red-400">Puntaje General (0–100)</strong> = 0.55·Vals Index + 0.20·Retención KL/PPL + 0.15·Score Velocidad (<code className="text-zinc-400">tg128</code>) + 0.10·Eficiencia VRAM
            </div>
          </div>
        </div>

        <div style={{ clipPath: CHAMFER_CARD }} className="border border-white/15 bg-[#0B0B0E] p-6">
          <div className="font-mono-tech text-[10px] uppercase tracking-[0.2em] text-red-400">
            GOOGLE COLAB (T4 / L4 / A100 / H100) &amp; AI-CLI
          </div>
          <h3 className="mt-1 font-syne text-xl font-bold text-white">Ejecutar y publicar resultados al Homelab</h3>

          <div className="mt-3 space-y-3">
            <div>
              <div className="mb-1 flex items-center justify-between font-mono-tech text-[10px] uppercase text-zinc-400">
                <span>1. En Google Colab GPU</span>
                <button
                  type="button"
                  onClick={() => copyText('colab', colabCmd)}
                  className="text-red-300 hover:text-white"
                >
                  {copiedCmd === 'colab' ? '✓ Copiado' : 'Copiar'}
                </button>
              </div>
              <pre className="overflow-x-auto rounded-lg border border-white/10 bg-black p-3 font-mono-tech text-[11px] text-emerald-300">
                {colabCmd}
              </pre>
            </div>

            <div>
              <div className="mb-1 flex items-center justify-between font-mono-tech text-[10px] uppercase text-zinc-400">
                <span>2. En local con ai-cli (Arena Vals)</span>
                <button
                  type="button"
                  onClick={() => copyText('aicli', aicliCmd)}
                  className="text-red-300 hover:text-white"
                >
                  {copiedCmd === 'aicli' ? '✓ Copiado' : 'Copiar'}
                </button>
              </div>
              <pre className="overflow-x-auto rounded-lg border border-white/10 bg-black p-3 font-mono-tech text-[11px] text-zinc-200">
                {aicliCmd}
              </pre>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
