import { useCallback, useEffect, useMemo, useState } from 'react';
import { resolveLabProfile, resolveQuantProgress } from '../lib/labColors';
import type { GeneratedDataset, ModelRecord, QuantEntry } from '../lib/types';
import { GpuBandwidthEstimator } from './GpuBandwidthEstimator';

interface IntelligenceDashboardProps {
  initialDataset: GeneratedDataset;
  siteUrl?: string;
}

type DomainKey = 'code' | 'math' | 'reasoning' | 'commerce' | 'writing' | 'knowledge' | 'agentic';

interface DomainMeta {
  key: DomainKey;
  label: string;
  short: string;
  weightPct: number;
  desc: string;
}

const DOMAINS: DomainMeta[] = [
  { key: 'code', label: 'Código & App Arena', short: 'Cód.', weightPct: 22, desc: 'Python, SQLite, Motor KV y Juego Snake HTML5' },
  { key: 'math', label: 'Matemáticas', short: 'Mat.', weightPct: 16, desc: 'Álgebra, probabilidad y conteo' },
  { key: 'reasoning', label: 'Razonamiento', short: 'Razón.', weightPct: 16, desc: 'Lógica formal y traza de estado' },
  { key: 'commerce', label: 'Sim. Capital ($500→$)', short: 'Cap.$', weightPct: 14, desc: 'Simulador económico autónomo de 8 días ($500 USD)' },
  { key: 'writing', label: 'Redacción (IFEval)', short: 'Redac.', weightPct: 12, desc: 'Síntesis fiel ES/EN bajo reglas' },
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
  quantizer: string;
  overall: number;
  intelligence: number;
  vramGb: number;
  fits32Gb: boolean;
  domains: Record<DomainKey, number | null>;
  isVerified: boolean;
}

const COMPARE_COLORS = ['#EF4444', '#F97316', '#34D399'];

function resolveDomainValue(quant: QuantEntry, key: DomainKey): number | null {
  const raw = quant.domain_scores?.[key];
  if (typeof raw === 'number' && !Number.isNaN(raw)) {
    return raw;
  }
  return null;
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
      const domains: Record<DomainKey, number | null> = {
        code: resolveDomainValue(quant, 'code'),
        math: resolveDomainValue(quant, 'math'),
        reasoning: resolveDomainValue(quant, 'reasoning'),
        commerce: resolveDomainValue(quant, 'commerce'),
        writing: resolveDomainValue(quant, 'writing'),
        knowledge: resolveDomainValue(quant, 'knowledge'),
        agentic: resolveDomainValue(quant, 'agentic'),
      };
      const intelligence =
        typeof quant.intelligence_index === 'number'
          ? quant.intelligence_index
          : Number(
              (
                (domains.code ?? 0) * 0.22 +
                (domains.math ?? 0) * 0.16 +
                (domains.reasoning ?? 0) * 0.16 +
                (domains.commerce ?? 0) * 0.14 +
                (domains.writing ?? 0) * 0.12 +
                (domains.knowledge ?? 0) * 0.1 +
                (domains.agentic ?? 0) * 0.1
              ).toFixed(1),
            );
      const overall = typeof quant.overall_score === 'number' ? quant.overall_score : quant.quality_score;
      const quantizer = quant.quantizer || quant.hf_repo?.split('/')[0] || 'upstream';
      const vramGb = Number((quant.vram_total_8k_mib / 1024).toFixed(2));
      const fits32 = typeof quant.fits_32gb_envelope === 'boolean' ? quant.fits_32gb_envelope : vramGb <= 32.0;

      rows.push({
        rowId: `${model.slug}::${quant.variant_id || quant.quant_name}::${quantizer}`,
        model,
        quant,
        quantizer,
        overall,
        intelligence,
        vramGb,
        fits32Gb: fits32,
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
  const [max32GbOnly, setMax32GbOnly] = useState<boolean>(true);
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
      if (max32GbOnly && !row.fits32Gb) return false;
      if (sourceFilter === 'verified' && !row.isVerified) return false;
      if (tier !== null && !row.quant.fits_tiers_8k_gb.includes(tier)) return false;
      if (!q) return true;
      return (
        row.model.name.toLowerCase().includes(q) ||
        row.model.creator.toLowerCase().includes(q) ||
        row.quant.quant_name.toLowerCase().includes(q) ||
        row.quantizer.toLowerCase().includes(q) ||
        row.quant.gpu_measured.toLowerCase().includes(q) ||
        row.model.tags.some((t) => t.toLowerCase().includes(q))
      );
    });

    list.sort((a, b) => {
      if (sortBy === 'overall') return b.overall - a.overall || b.intelligence - a.intelligence;
      if (sortBy === 'intelligence') return b.intelligence - a.intelligence || b.overall - a.overall;
      if (sortBy === 'speed') return b.quant.tg128_tps - a.quant.tg128_tps;
      if (sortBy === 'vram') return a.vramGb - b.vramGb;
      return (b.domains[sortBy] ?? -1) - (a.domains[sortBy] ?? -1) || b.overall - a.overall;
    });
    return list;
  }, [allRows, search, vramFilter, max32GbOnly, sourceFilter, sortBy]);

  const activePinnedRows = useMemo(() => {
    const valid = pinnedIds
      .map((id) => filteredRows.find((r) => r.rowId === id) || allRows.find((r) => r.rowId === id))
      .filter((r): r is BenchmarkRow => Boolean(r));
    if (valid.length > 0) return valid.slice(0, 3);
    return filteredRows.slice(0, Math.min(3, filteredRows.length));
  }, [pinnedIds, filteredRows, allRows]);

  const togglePin = (rowId: string) => {
    setPinnedIds((prev) => {
      if (prev.includes(rowId)) return prev.filter((id) => id !== rowId);
      if (prev.length >= 3) return [...prev.slice(1), rowId];
      return [...prev, rowId];
    });
  };

  const kpiBestRows = useMemo(() => buildRows(dataset, 'best_overall'), [dataset]);
  const topOverall = useMemo(() => [...kpiBestRows].sort((a, b) => b.overall - a.overall)[0], [kpiBestRows]);
  const topIntel = useMemo(() => [...kpiBestRows].sort((a, b) => b.intelligence - a.intelligence)[0], [kpiBestRows]);
  const topVending = useMemo(
    () => [...kpiBestRows].sort((a, b) => (b.quant.vending_net_worth_usd ?? 0) - (a.quant.vending_net_worth_usd ?? 0))[0],
    [kpiBestRows],
  );
  const topSpeed = useMemo(() => [...allRows].sort((a, b) => b.quant.tg128_tps - a.quant.tg128_tps)[0], [allRows]);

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

  const radarCx = 155;
  const radarCy = 135;
  const radarR = 92;

  const radarPoint = (index: number, pct: number) => {
    const angle = (-Math.PI / 2) + (index * (2 * Math.PI)) / DOMAINS.length;
    const dist = (Math.max(0, Math.min(100, pct)) / 100) * radarR;
    return { x: radarCx + Math.cos(angle) * dist, y: radarCy + Math.sin(angle) * dist };
  };

  const colabCmd = `git clone https://github.com/termijow/ai-portal /content/ai-portal && \\
PYTHONPATH=/content/ai-portal python3 -m runner.colab_run_and_push \\
  --hf-repo unsloth/Qwen3.5-9B-GGUF \\
  --quants Qwen3.5-9B-Q8_0.gguf Qwen3.5-9B-UD-Q4_K_XL.gguf \\
  --setup-llama \\
  --server-url ${siteUrl}`;

  const aicliCmd = `ai arena --suite vals --model Nanbeige --push-portal`;

  const copyText = (which: 'colab' | 'aicli', text: string) => {
    void navigator.clipboard?.writeText(text);
    setCopiedCmd(which);
    window.setTimeout(() => setCopiedCmd(null), 1800);
  };

  const focusRow = activePinnedRows[0];

  return (
    <div className="space-y-8">
      {/* Live status bar */}
      <div className="chamfer-panel-frame">
        <div className="chamfer-panel-inner flex flex-wrap items-center justify-between gap-3 !bg-white px-4 py-2.5 font-mono-tech text-[11px] dark:!bg-[#111114]">
        <div className="flex flex-wrap items-center gap-3">
          <span
            className={`chamfer-badge inline-flex items-center gap-1.5 px-2.5 py-0.5 font-bold uppercase ${
              liveStatus === 'live'
                ? 'bg-emerald-50 text-emerald-700 dark:bg-emerald-500/15 dark:text-emerald-300'
                : 'bg-amber-50 text-amber-800 dark:bg-amber-500/15 dark:text-amber-300'
            }`}
          >
            <span className={`h-1.5 w-1.5 rounded-full ${liveStatus === 'live' ? 'bg-emerald-400 animate-pulse' : 'bg-amber-400'}`} />
            {liveStatus === 'live' ? 'LIVE HTTP API (/api/benchmarks)' : 'SNAPSHOT ESTÁTICO'}
          </span>
          <span className="text-slate-500 dark:text-zinc-400">
            Endpoint: <code className="text-red-600 dark:text-red-300">{siteUrl}/api/benchmarks/submit</code>
          </span>
          <a href="/methodology/" className="text-slate-700 underline hover:text-slate-950 dark:text-zinc-300 dark:hover:text-white">
            Ver Especificación de Benchmarks →
          </a>
        </div>

        <button
          type="button"
          onClick={() => void syncFromApi()}
          className="chamfer-pill bg-slate-100 px-3.5 py-1.5 font-medium text-slate-800 transition hover:bg-red-50 hover:text-red-700 dark:bg-zinc-800 dark:text-zinc-200 dark:hover:bg-red-500/20 dark:hover:text-white"
        >
          {liveStatus === 'syncing' ? 'Sincronizando...' : '↻ Actualizar en vivo'}
        </button>
        </div>
      </div>

      {/* Top Executive KPI Cards */}
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <div className="chamfer-card-frame !bg-red-300 dark:!bg-red-500/45">
          <div className="chamfer-card-inner h-full !bg-red-50/80 p-5 dark:!bg-[#1b0b0c]">
          <div className="font-mono-tech text-[10px] font-semibold uppercase tracking-wider text-red-600 dark:text-red-400">
            #1 PUNTAJE GENERAL
          </div>
          {topOverall ? (
            <>
              <div className="mt-2 flex items-baseline gap-2">
                <span className="font-mono-tech text-4xl font-bold text-slate-950 dark:text-white">
                  {topOverall.overall.toFixed(1)}
                </span>
                <span className="font-mono-tech text-xs text-slate-500 dark:text-zinc-400">/100</span>
              </div>
              <div className="mt-2 font-syne text-base font-bold text-slate-950 dark:text-white">
                {topOverall.model.name}
              </div>
              <div className="mt-0.5 font-mono-tech text-[11px] text-slate-600 dark:text-zinc-400">
                {topOverall.quant.quant_name} ({topOverall.quantizer}) · {topOverall.quant.tg128_tps} tok/s
              </div>
            </>
          ) : (
            <div className="mt-3 font-mono-tech text-xs text-slate-500 dark:text-zinc-400">
              Esperando primer benchmark real...
            </div>
          )}
          </div>
        </div>

        <div className="chamfer-card-frame">
          <div className="chamfer-card-inner h-full p-5">
          <div className="font-mono-tech text-[10px] font-semibold uppercase tracking-wider text-orange-600 dark:text-orange-400">
            #1 VALS INDEX (7 ÁREAS)
          </div>
          {topIntel ? (
            <>
              <div className="mt-2 flex items-baseline gap-2">
                <span className="font-mono-tech text-4xl font-bold text-orange-600 dark:text-orange-300">
                  {topIntel.intelligence.toFixed(1)}
                </span>
                <span className="font-mono-tech text-xs text-slate-500 dark:text-zinc-400">/100</span>
              </div>
              <div className="mt-2 font-syne text-base font-bold text-slate-950 dark:text-white">
                {topIntel.model.name}
              </div>
              <div className="mt-0.5 font-mono-tech text-[11px] text-slate-600 dark:text-zinc-400">
                Cód {topIntel.domains.code}% · Cap.$ {topIntel.domains.commerce}% · Razón {topIntel.domains.reasoning}%
              </div>
            </>
          ) : (
            <div className="mt-3 font-mono-tech text-xs text-slate-500 dark:text-zinc-400">
              26 tareas (Python, SQLite, IFEval, Capital Sim)
            </div>
          )}
          </div>
        </div>

        <div className="chamfer-card-frame">
          <div className="chamfer-card-inner h-full p-5">
          <div className="font-mono-tech text-[10px] font-semibold uppercase tracking-wider text-amber-700 dark:text-amber-400">
            #1 SIM. CAPITAL ($500 → $)
          </div>
          {topVending ? (
            <>
              <div className="mt-2 flex items-baseline gap-2">
                <span className="font-mono-tech text-3xl font-bold text-amber-700 dark:text-amber-300">
                  ${(topVending.quant.vending_net_worth_usd ?? 500).toFixed(0)}
                </span>
                <span className="font-mono-tech text-xs font-semibold text-emerald-700 dark:text-emerald-300">
                  ({(topVending.quant.vending_roi_pct ?? 0) >= 0 ? '+' : ''}
                  {(topVending.quant.vending_roi_pct ?? 0).toFixed(1)}% ROI)
                </span>
              </div>
              <div className="mt-2 font-syne text-base font-bold text-slate-950 dark:text-white">
                {topVending.model.name}
              </div>
              <div className="mt-0.5 font-mono-tech text-[11px] text-slate-600 dark:text-zinc-400">
                {topVending.quant.quant_name} ({topVending.quantizer}) · 8 días simulados
              </div>
            </>
          ) : (
            <div className="mt-3 font-mono-tech text-xs text-slate-500 dark:text-zinc-400">
              Capital inicial $500 USD / 8 días
            </div>
          )}
          </div>
        </div>

        <div className="chamfer-card-frame">
          <div className="chamfer-card-inner h-full p-5">
          <div className="font-mono-tech text-[10px] font-semibold uppercase tracking-wider text-emerald-700 dark:text-emerald-400">
            MÁXIMA VELOCIDAD MEDIDA
          </div>
          {topSpeed ? (
            <>
              <div className="mt-2 flex items-baseline gap-2">
                <span className="font-mono-tech text-4xl font-bold text-emerald-700 dark:text-emerald-300">
                  {topSpeed.quant.tg128_tps}
                </span>
                <span className="font-mono-tech text-xs text-slate-500 dark:text-zinc-400">tok/s</span>
              </div>
              <div className="mt-2 font-syne text-base font-bold text-slate-950 dark:text-white">
                {topSpeed.model.name}
              </div>
              <div className="mt-0.5 font-mono-tech text-[11px] text-slate-600 dark:text-zinc-400">
                {topSpeed.quant.gpu_measured} ({topSpeed.quant.hardware_profile?.memory_bandwidth_gbps ?? 300} GB/s)
              </div>
            </>
          ) : (
            <div className="mt-3 font-mono-tech text-xs text-slate-500 dark:text-zinc-400">
              Techo local ≤ 32 GB RAM+VRAM
            </div>
          )}
          </div>
        </div>
      </div>

      {/* Filters & Controls Bar */}
      <div className="chamfer-card-frame">
        <div className="chamfer-card-inner p-5">
        <div className="flex flex-col gap-4 lg:flex-row lg:items-center lg:justify-between">
          <div className="flex flex-wrap items-center gap-2.5">
            <input
              type="search"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Buscar modelo, cuantizador (unsloth), T4, H100..."
              className="w-64 rounded-lg border border-slate-300 bg-white px-3.5 py-2 font-mono-tech text-xs text-slate-900 placeholder:text-slate-400 focus:border-red-500 focus:outline-none dark:border-zinc-700 dark:bg-zinc-950 dark:text-white dark:placeholder:text-zinc-500"
            />

            <select
              value={vramFilter}
              onChange={(e) => setVramFilter(e.target.value)}
              aria-label="Filtrar por VRAM disponible"
              className="rounded-lg border border-slate-300 bg-white px-3 py-2 font-mono-tech text-xs text-slate-900 focus:border-red-500 focus:outline-none dark:border-zinc-700 dark:bg-zinc-950 dark:text-zinc-200"
            >
              <option value="all">Todas las GPUs</option>
              <option value="4">Cabe en 4 GB</option>
              <option value="6">Cabe en 6 GB</option>
              <option value="8">Cabe en 8 GB (RX 6600)</option>
              <option value="12">Cabe en 12 GB</option>
              <option value="16">Cabe en 16 GB (T4)</option>
              <option value="24">Cabe en 24 GB (L4)</option>
              <option value="32">Cabe en 32 GB (Máx Local)</option>
              <option value="48">48+ GB (A100/H100)</option>
            </select>

            <select
              value={viewMode}
              onChange={(e) => setViewMode(e.target.value as ViewMode)}
              aria-label="Modo de cuantización"
              className="rounded-lg border border-slate-300 bg-white px-3 py-2 font-mono-tech text-xs text-slate-900 focus:border-red-500 focus:outline-none dark:border-zinc-700 dark:bg-zinc-950 dark:text-zinc-200"
            >
              <option value="best_overall">Mejor Puntaje por Modelo</option>
              <option value="sweet_spot">Sweet Spot Calidad/VRAM</option>
              <option value="all_quants">Todas las Quants &amp; Cuantizadores</option>
            </select>

            <button
              type="button"
              onClick={() => setMax32GbOnly((v) => !v)}
              className={`chamfer-pill px-3.5 py-2 font-mono-tech text-[11px] font-bold uppercase tracking-wider transition ${
                max32GbOnly
                  ? 'bg-[#DC2626] text-white'
                  : 'bg-slate-100 text-slate-700 hover:bg-slate-200 hover:text-slate-950 dark:bg-zinc-900 dark:text-zinc-300 dark:hover:bg-zinc-800 dark:hover:text-white'
              }`}
            >
              {max32GbOnly ? '✓ Techo ≤ 32 GB RAM+VRAM' : 'Todos los tamaños'}
            </button>

            <button
              type="button"
              onClick={() => setSourceFilter((s) => (s === 'all' ? 'verified' : 'all'))}
              className={`chamfer-pill px-3.5 py-2 font-mono-tech text-[11px] uppercase tracking-wider transition ${
                sourceFilter === 'verified'
                  ? 'bg-emerald-600 font-bold text-white dark:bg-emerald-500 dark:text-slate-950'
                  : 'bg-slate-100 text-slate-700 hover:bg-slate-200 hover:text-slate-950 dark:bg-zinc-900 dark:text-zinc-300 dark:hover:bg-zinc-800 dark:hover:text-white'
              }`}
            >
              {sourceFilter === 'verified' ? '✓ Solo Verificados' : 'Incluir Seed Demo'}
            </button>
          </div>

          <div className="flex flex-wrap items-center gap-1 font-mono-tech text-[10px] uppercase tracking-wider">
            <span className="mr-1 text-slate-500 dark:text-zinc-500">Ordenar:</span>
            {(
              [
                ['overall', 'General'],
                ['intelligence', 'Vals Index'],
                ['code', 'Código'],
                ['commerce', 'Cap.$'],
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
                className={`chamfer-pill px-3 py-1.5 transition ${
                  sortBy === metric
                    ? 'bg-[#DC2626] font-bold text-white'
                    : 'bg-slate-100 text-slate-700 hover:bg-slate-200 hover:text-slate-950 dark:bg-zinc-900 dark:text-zinc-300 dark:hover:bg-zinc-800 dark:hover:text-white'
                }`}
              >
                {label}
              </button>
            ))}
          </div>
        </div>
        </div>
      </div>

      {/* 2-Column Visual Analytics: Scatter Plot + 7-Domain Radar */}
      <div className="grid gap-6 lg:grid-cols-12">
        <div className="chamfer-card-frame lg:col-span-7">
          <div className="chamfer-card-inner h-full p-5 sm:p-6">
          <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
            <div>
              <div className="font-mono-tech text-[10px] font-semibold uppercase tracking-wider text-red-600 dark:text-red-400">
                Análisis Inteligencia vs Rendimiento
              </div>
              <h3 className="mt-1 font-syne text-xl font-bold text-slate-950 dark:text-white">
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
                  className={`chamfer-pill px-3 py-1 transition ${
                    scatterX === axis
                      ? 'bg-[#DC2626] font-bold text-white'
                      : 'bg-slate-100 text-slate-700 hover:bg-slate-200 hover:text-slate-950 dark:bg-zinc-900 dark:text-zinc-300 dark:hover:bg-zinc-800 dark:hover:text-white'
                  }`}
                >
                  {lbl}
                </button>
              ))}
            </div>
          </div>

          <svg viewBox={`0 0 ${chartW} ${chartH}`} className="w-full overflow-visible rounded-xl border border-slate-200 bg-slate-50 dark:border-zinc-800 dark:bg-[#070709]">
            {[0, 0.25, 0.5, 0.75, 1].map((ratio) => {
              const y = padT + ratio * plotH;
              const yLabel = Math.round(yHigh - ratio * (yHigh - yLow));
              return (
                <g key={`y-${ratio}`}>
                  <line x1={padL} y1={y} x2={chartW - padR} y2={y} className="stroke-slate-200 dark:stroke-white/10" strokeDasharray="3 3" />
                  <text x={padL - 8} y={y + 4} textAnchor="end" className="fill-slate-500 font-mono-tech text-[10px] dark:fill-zinc-500">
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
                  <line x1={x} y1={padT} x2={x} y2={chartH - padB} className="stroke-slate-200 dark:stroke-white/10" strokeDasharray="3 3" />
                  <text x={x} y={chartH - 18} textAnchor="middle" className="fill-slate-500 font-mono-tech text-[10px] dark:fill-zinc-500">
                    {scatterX === 'kl_divergence' ? val.toFixed(2) : Math.round(val)}
                  </text>
                </g>
              );
            })}

            <text
              x={chartW / 2}
              y={chartH - 4}
              textAnchor="middle"
              className="fill-slate-500 font-mono-tech text-[9px] uppercase tracking-widest dark:fill-zinc-400"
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
              const lab = resolveLabProfile(row.model.creator, row.model.name, row.model.hf_base_repo);
              const prog = resolveQuantProgress(
                row.model.measurement_source,
                row.quant,
                dataset.summary?.expected_tasks_total ?? 42,
              );
              const color = pinIdx >= 0 ? COMPARE_COLORS[pinIdx] : prog.isPartial ? lab.lightHex : lab.hex;
              const radius = Math.max(5.5, Math.min(13, 4.5 + Math.sqrt(row.model.architecture.params_b) * 1.3));
              return (
                <g key={row.rowId} onClick={() => togglePin(row.rowId)} className="cursor-pointer">
                  <title>{`${row.model.name} [${lab.label}] (${row.quant.quant_name} · ${row.quantizer})${prog.isPartial ? ` [PARCIAL ${prog.completed}/${prog.total}]` : ''}: General ${row.overall} | Vals ${row.intelligence} | Cap.$ ${row.quant.vending_net_worth_usd ?? '-'} | ${row.quant.tg128_tps} tok/s`}</title>
                  {pinIdx >= 0 && (
                    <circle cx={cx} cy={cy} r={radius + 5} fill="none" stroke={color} strokeOpacity={0.45} strokeWidth={2} />
                  )}
                  <circle
                    cx={cx}
                    cy={cy}
                    r={radius}
                    fill={color}
                    fillOpacity={pinIdx >= 0 ? 0.92 : prog.isPartial ? 0.55 : 0.85}
                    className="stroke-white dark:stroke-zinc-950"
                    strokeDasharray={prog.isPartial && pinIdx < 0 ? '2 2' : undefined}
                    strokeOpacity={pinIdx >= 0 ? 0.9 : 0.6}
                    strokeWidth={pinIdx >= 0 ? 1.5 : 1}
                  />
                  <text
                    x={cx}
                    y={cy - radius - 5}
                    textAnchor="middle"
                    className={`font-mono-tech text-[9px] ${pinIdx >= 0 ? 'fill-slate-950 font-bold dark:fill-white' : 'fill-slate-600 dark:fill-zinc-400'}`}
                  >
                    {row.model.name.split(' ').slice(0, 2).join(' ')} ({row.quant.quant_name})
                  </text>
                </g>
              );
            })}
          </svg>
          <p className="mt-3 font-mono-tech text-[11px] text-slate-500 dark:text-zinc-400">
            Haz clic en cualquier punto o fila para fijar hasta 3 variantes en el comparador multi-dominio e inspeccionar sus tokens/costos abajo.
          </p>
          </div>
        </div>

        {/* 7-Domain Radar */}
        <div className="chamfer-card-frame lg:col-span-5">
          <div className="chamfer-card-inner h-full p-5 sm:p-6">
          <div className="font-mono-tech text-[10px] font-semibold uppercase tracking-wider text-red-600 dark:text-red-400">
            PERFIL VALS 7 DOMINIOS (0–100)
          </div>
          <h3 className="mt-1 font-syne text-xl font-bold text-slate-950 dark:text-white">Comparativa por Área</h3>

          <div className="mt-3 flex flex-wrap gap-2">
            {activePinnedRows.map((row, idx) => (
              <button
                key={row.rowId}
                type="button"
                onClick={() => togglePin(row.rowId)}
                className="chamfer-pill inline-flex items-center gap-1.5 bg-slate-100 px-3 py-1 font-mono-tech text-[11px] text-slate-800 transition hover:bg-red-50 hover:text-red-700 dark:bg-zinc-900 dark:text-zinc-200 dark:hover:bg-red-500/20"
              >
                <span className="h-2.5 w-2.5 rounded-full" style={{ backgroundColor: COMPARE_COLORS[idx] }} />
                <span>{row.model.name}</span>
                <span className="text-zinc-500">({row.quant.quant_name} · {row.quantizer})</span>
              </button>
            ))}
          </div>

          <div className="mt-2 flex justify-center">
            <svg viewBox="0 0 310 270" className="h-56 w-full max-w-[310px]">
              {[25, 50, 75, 100].map((ring) => {
                const pts = DOMAINS.map((_, i) => {
                  const p = radarPoint(i, ring);
                  return `${p.x.toFixed(1)},${p.y.toFixed(1)}`;
                }).join(' ');
                return (
                  <polygon key={ring} points={pts} fill="none" className="stroke-slate-300 dark:stroke-white/10" strokeWidth={ring === 100 ? 1.2 : 0.8} />
                );
              })}

              {DOMAINS.map((dom, i) => {
                const edge = radarPoint(i, 100);
                const lblPt = radarPoint(i, 118);
                return (
                  <g key={dom.key}>
                    <line x1={radarCx} y1={radarCy} x2={edge.x} y2={edge.y} className="stroke-slate-300 dark:stroke-white/15" strokeWidth={1} />
                    <text x={lblPt.x} y={lblPt.y + 3} textAnchor="middle" className="fill-slate-700 font-mono-tech text-[9px] font-bold uppercase dark:fill-zinc-300">
                      {dom.short}
                    </text>
                  </g>
                );
              })}

              {activePinnedRows.map((row, idx) => {
                const color = COMPARE_COLORS[idx];
                const polyPts = DOMAINS.map((dom, i) => {
                  const p = radarPoint(i, row.domains[dom.key] ?? 0);
                  return `${p.x.toFixed(1)},${p.y.toFixed(1)}`;
                }).join(' ');
                return (
                  <g key={row.rowId}>
                    <polygon points={polyPts} fill={color} fillOpacity={0.14} stroke={color} strokeWidth={2} />
                    {DOMAINS.map((dom, i) => {
                      const p = radarPoint(i, row.domains[dom.key] ?? 0);
                      return <circle key={`${row.rowId}-${dom.key}`} cx={p.x} cy={p.y} r={3} fill={color} />;
                    })}
                  </g>
                );
              })}
            </svg>
          </div>

          {focusRow && (
            <div className="mt-2 space-y-2 border-t border-slate-200 pt-3 dark:border-zinc-800">
              {DOMAINS.map((dom) => {
                const score = focusRow.domains[dom.key];
                const hasScore = score !== null && score !== undefined;
                return (
                  <div key={dom.key}>
                    <div className="flex justify-between font-mono-tech text-[11px]">
                      <span className="text-slate-700 dark:text-zinc-300">
                        {dom.label} <span className="text-slate-500 dark:text-zinc-500">({dom.weightPct}%)</span>
                      </span>
                      <span className="font-bold text-slate-950 dark:text-white">
                        {hasScore ? `${score.toFixed(1)}%` : '—'}
                      </span>
                    </div>
                    <div className="mt-1 h-1.5 w-full overflow-hidden rounded-full bg-slate-200 dark:bg-white/10">
                      <div
                        className="h-full rounded-full bg-[#DC2626]"
                        style={{ width: `${hasScore ? Math.min(100, Math.max(2, score)) : 0}%` }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          )}
          </div>
        </div>
      </div>

      {/* Main Comparison Table */}
      <div className="chamfer-card-frame">
        <div className="chamfer-card-inner p-5 sm:p-7">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
          <div>
            <span className="font-mono-tech text-[10px] font-semibold uppercase tracking-wider text-red-600 dark:text-red-400">
              RANKING UNIFICADO · {filteredRows.length} VARIANTES (≤ 32 GB FILTRO: {max32GbOnly ? 'ON' : 'OFF'})
            </span>
            <h3 className="mt-1 font-syne text-2xl font-bold text-slate-950 dark:text-white">
              Leaderboard Multi-Dominio, Cuantizadores &amp; Economía ($1/$5)
            </h3>
          </div>
          <span className="font-mono-tech text-[11px] text-slate-500 dark:text-zinc-500">
            Clic en una fila para ver telemetría por tarea ↓
          </span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full min-w-[1280px] border-collapse text-left text-xs">
            <thead>
              <tr className="border-b border-slate-200 font-mono-tech text-[10px] uppercase tracking-wider text-slate-500 dark:border-zinc-800 dark:text-zinc-400">
                <th className="py-3 pr-2">#</th>
                <th className="py-3 pr-4">Modelo · Cuantizador · Lanzamiento</th>
                <th className="px-2 py-3 text-red-600 dark:text-red-400">General</th>
                <th className="px-2 py-3 text-orange-600 dark:text-orange-300">Vals</th>
                {DOMAINS.map((d) => (
                  <th key={d.key} className="px-1.5 py-3 text-center" title={d.desc}>
                    {d.short}
                  </th>
                ))}
                <th className="px-2 py-3 text-right text-amber-700 dark:text-amber-300">Cap.($500→$)</th>
                <th className="px-2 py-3 text-right">Tokens In/Out</th>
                <th className="px-2 py-3 text-right">Sim $1/$5</th>
                <th className="px-2 py-3 text-right">TTFT</th>
                <th className="px-2 py-3 text-right">tok/s</th>
                <th className="px-2 py-3 text-right">VRAM 8K</th>
                <th className="px-2 py-3 text-left">Hardware (BW)</th>
                <th className="pl-2 py-3 text-right">Detalle</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200 dark:divide-zinc-800">
              {filteredRows.map((row, idx) => {
                const pinIdx = activePinnedRows.findIndex((p) => p.rowId === row.rowId);
                const inTok = row.quant.total_input_tokens ?? 0;
                const outTok = row.quant.total_output_tokens ?? 0;
                const cost = row.quant.simulated_cost_usd_1_5 ?? 0;
                const bw = row.quant.hardware_profile?.memory_bandwidth_gbps ?? 300;
                const nw = row.quant.vending_net_worth_usd;
                const lab = resolveLabProfile(row.model.creator, row.model.name, row.model.hf_base_repo);
                const prog = resolveQuantProgress(
                  row.model.measurement_source,
                  row.quant,
                  dataset.summary?.expected_tasks_total ?? 42,
                );
                return (
                  <tr
                    key={row.rowId}
                    onClick={() => togglePin(row.rowId)}
                    className={`cursor-pointer transition hover:bg-slate-50 dark:hover:bg-zinc-900/60 ${pinIdx >= 0 ? 'bg-red-50/70 dark:bg-red-950/15' : ''}`}
                  >
                    <td className="py-3.5 pr-2 font-mono-tech text-slate-500 dark:text-zinc-500">{idx + 1}</td>
                    <td className="py-3.5 pr-4">
                      <div className="flex flex-wrap items-center gap-1.5">
                        <span
                          className="inline-block h-2.5 w-2.5 shrink-0 rounded-sm"
                          style={{
                            backgroundColor:
                              pinIdx >= 0 ? COMPARE_COLORS[pinIdx] : prog.isPartial ? lab.lightHex : lab.hex,
                          }}
                          title={lab.label}
                        />
                        <span className="font-syne text-sm font-bold text-slate-950 dark:text-white">{row.model.name}</span>
                        <span className="rounded border border-red-200 bg-red-50 px-1.5 py-0.5 font-mono-tech text-[10px] font-bold text-red-700 dark:border-red-500/35 dark:bg-red-500/10 dark:text-red-300">
                          {row.quant.quant_name}
                        </span>
                        <span className="rounded border border-slate-200 bg-slate-100 px-1.5 py-0.5 font-mono-tech text-[10px] text-slate-700 dark:border-zinc-700 dark:bg-zinc-800 dark:text-zinc-300">
                          {row.quantizer}
                        </span>
                        <span
                          className={`rounded border px-1.5 py-0.5 font-mono-tech text-[9px] font-bold uppercase ${
                            row.isVerified
                              ? 'border-emerald-200 bg-emerald-50 text-emerald-700 dark:border-emerald-500/40 dark:bg-emerald-500/15 dark:text-emerald-300'
                              : 'border-amber-200 bg-amber-50 text-amber-800 dark:border-amber-500/40 dark:bg-amber-500/15 dark:text-amber-300'
                          }`}
                        >
                          {row.model.measurement_source === 'local_verified' ? 'Local' : row.isVerified ? 'CUDA' : 'Seed'}
                        </span>
                        {prog.isPartial && (
                          <span
                            title="Benchmark parcial: aún no ha terminado todas las pruebas"
                            className="rounded border border-amber-300 bg-amber-50 px-1.5 py-0.5 font-mono-tech text-[9px] font-bold uppercase text-amber-800 dark:border-amber-500/40 dark:bg-amber-500/15 dark:text-amber-300"
                          >
                            Parcial {prog.completed}/{prog.total}
                          </span>
                        )}
                      </div>
                      <div className="mt-0.5 font-mono-tech text-[10px] text-slate-500 dark:text-zinc-500">
                        {row.model.architecture.params_b}B
                        {row.model.architecture.is_moe ? ` (${row.model.architecture.active_params_b}B act.)` : ''}
                        {row.model.architecture.release_date ? ` · Lanz. ${row.model.architecture.release_date}` : ''}
                      </div>
                    </td>
                    <td className="px-2 py-3.5">
                      <span
                        className="inline-flex rounded bg-[#DC2626] px-2.5 py-1 font-mono-tech text-xs font-bold text-white"
                      >
                        {row.overall.toFixed(1)}
                      </span>
                    </td>
                    <td className="px-2 py-3.5 font-mono-tech text-xs font-bold text-orange-600 dark:text-orange-300">{row.intelligence.toFixed(1)}</td>
                    {DOMAINS.map((d) => {
                      const val = row.domains[d.key];
                      const hasVal = val !== null && val !== undefined;
                      const tone = !hasVal
                        ? 'text-slate-400 dark:text-zinc-500'
                        : val >= 85
                          ? 'text-emerald-700 dark:text-emerald-300'
                          : val >= 70
                            ? 'text-slate-900 dark:text-zinc-100'
                            : 'text-amber-700 dark:text-amber-300';
                      return (
                        <td key={d.key} className={`px-1.5 py-3.5 text-center font-mono-tech font-semibold ${tone}`}>
                          {hasVal ? `${val.toFixed(0)}%` : '—'}
                        </td>
                      );
                    })}
                    <td className="px-2 py-3.5 text-right font-mono-tech font-bold text-amber-700 dark:text-amber-300">
                      {nw !== null && nw !== undefined ? `$${nw.toFixed(0)}` : '—'}
                    </td>
                    <td className="px-2 py-3.5 text-right font-mono-tech text-[11px] text-slate-600 dark:text-zinc-300">
                      {inTok || outTok ? `${(inTok / 1000).toFixed(1)}k/${(outTok / 1000).toFixed(1)}k` : '—'}
                    </td>
                    <td className="px-2 py-3.5 text-right font-mono-tech text-[11px] text-emerald-700 dark:text-emerald-300">
                      {cost > 0 ? `$${cost.toFixed(4)}` : '—'}
                    </td>
                    <td className="px-2 py-3.5 text-right font-mono-tech text-[11px] text-slate-500 dark:text-zinc-400">
                      {row.quant.ttft_ms.toFixed(0)}ms
                    </td>
                    <td className="px-2 py-3.5 text-right font-mono-tech font-bold text-slate-950 dark:text-white">{row.quant.tg128_tps}</td>
                    <td className="px-2 py-3.5 text-right font-mono-tech font-semibold text-amber-700 dark:text-amber-300">{row.vramGb.toFixed(1)}G</td>
                    <td className="px-2 py-3.5 font-mono-tech text-[10px] text-slate-600 dark:text-zinc-400">
                      <div>{row.quant.gpu_measured.split('(')[0].trim()}</div>
                      <div className="text-slate-500 dark:text-zinc-500">{bw} GB/s</div>
                    </td>
                    <td className="pl-2 py-3.5 text-right" onClick={(e) => e.stopPropagation()}>
                      <a
                        href={`/models/?slug=${encodeURIComponent(row.model.slug)}&quant=${encodeURIComponent(row.quant.variant_id || row.quant.quant_name)}`}
                        className="chamfer-pill inline-block bg-slate-900 px-3 py-1.5 font-mono-tech text-[10px] font-bold uppercase text-white transition hover:bg-[#DC2626] dark:bg-white dark:text-slate-950 dark:hover:bg-[#DC2626] dark:hover:text-white"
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
            <div className="py-10 text-center font-mono-tech text-xs text-slate-500 dark:text-zinc-400">
              {dataset.models.length === 0
                ? 'Catálogo limpio (0 modelos placeholder). Ejecuta tu primer benchmark abajo con el runner CUDA o con ai-cli y pulsa ↻ Actualizar en vivo.'
                : 'No hay resultados que coincidan con los filtros activos.'}
            </div>
          )}
        </div>
        </div>
      </div>

      {/* Selected Variant Detailed Spec + Per-Task Telemetry Inspector */}
      {focusRow && (
        <div className="chamfer-card-frame">
          <div className="chamfer-card-inner p-6">
          <div className="flex flex-wrap items-start justify-between gap-4 border-b border-slate-200 pb-4 dark:border-zinc-800">
            <div>
              <span className="font-mono-tech text-[10px] font-semibold uppercase tracking-wider text-red-600 dark:text-red-400">
                INSPECTOR DE TELEMETRÍA // PRUEBAS INDIVIDUALES Y COSTO SIMULADO ($1/$5)
              </span>
              <h3 className="mt-1 font-syne text-xl font-bold text-slate-950 dark:text-white">
                {focusRow.model.name} — {focusRow.quant.quant_name} ({focusRow.quantizer})
              </h3>
              <p className="mt-1 font-mono-tech text-xs text-slate-500 dark:text-zinc-400">
                Repo: <code className="text-slate-800 dark:text-zinc-200">{focusRow.quant.hf_repo}</code> ·
                Lanzamiento: <code className="text-slate-800 dark:text-zinc-200">{focusRow.model.architecture.release_date || 'N/A'}</code> ·
                Hardware: <code className="text-emerald-700 dark:text-emerald-300">{focusRow.quant.hardware_profile?.environment || focusRow.quant.gpu_measured}</code> ({focusRow.quant.hardware_profile?.memory_bandwidth_gbps ?? 300} GB/s · RAM {focusRow.quant.hardware_profile?.system_ram_gb ?? 32} GB)
              </p>
            </div>
            <div className="flex flex-wrap gap-3 font-mono-tech text-xs">
              <div className="chamfer-panel-frame">
                <div className="chamfer-panel-inner px-3 py-2">
                  <div className="text-[10px] text-slate-500 dark:text-zinc-500">TOKENS (IN / OUT / THINK)</div>
                  <div className="font-bold text-slate-950 dark:text-white">
                    {(focusRow.quant.total_input_tokens ?? 0).toLocaleString()} / {(focusRow.quant.total_output_tokens ?? 0).toLocaleString()}
                    {(focusRow.quant.total_reasoning_tokens ?? 0) > 0 ? ` (💭 ${(focusRow.quant.total_reasoning_tokens ?? 0).toLocaleString()})` : ''}
                  </div>
                </div>
              </div>
              <div className="chamfer-panel-frame">
                <div className="chamfer-panel-inner px-3 py-2">
                  <div className="text-[10px] text-slate-500 dark:text-zinc-500">COSTO SIMULADO ($1/$5 1M)</div>
                  <div className="font-bold text-emerald-700 dark:text-emerald-300">${(focusRow.quant.simulated_cost_usd_1_5 ?? 0).toFixed(5)} USD</div>
                </div>
              </div>
              <div className="chamfer-panel-frame">
                <div className="chamfer-panel-inner px-3 py-2">
                  <div className="text-[10px] text-slate-500 dark:text-zinc-500">DURACIÓN EVAL &amp; TTFT</div>
                  <div className="font-bold text-amber-700 dark:text-amber-300">
                    {(focusRow.quant.total_eval_duration_s ?? 0).toFixed(1)}s · {focusRow.quant.ttft_ms.toFixed(0)}ms
                  </div>
                </div>
              </div>
            </div>
          </div>

          {focusRow.quant.eval_tasks_detail && focusRow.quant.eval_tasks_detail.length > 0 ? (
            <div className="mt-4 max-h-72 overflow-auto">
              <table className="w-full min-w-[760px] border-collapse text-left font-mono-tech text-[11px]">
                <thead>
                  <tr className="border-b border-slate-200 text-[10px] uppercase text-slate-500 dark:border-zinc-800 dark:text-zinc-500">
                    <th className="py-2 pr-3">Tarea ID</th>
                    <th className="px-2 py-2">Área</th>
                    <th className="px-2 py-2">Estado</th>
                    <th className="px-2 py-2 text-right">In Tok</th>
                    <th className="px-2 py-2 text-right">Out Tok</th>
                    <th className="px-2 py-2 text-right">$1/$5 Sim</th>
                    <th className="px-2 py-2 text-right">Demora</th>
                    <th className="px-2 py-2 text-right">TTFT</th>
                    <th className="px-2 py-2 text-right">tok/s</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 dark:divide-zinc-800/70">
                  {focusRow.quant.eval_tasks_detail.map((t) => (
                    <tr key={t.id} className="hover:bg-slate-50 dark:hover:bg-white/[0.02]">
                      <td className="py-1.5 pr-3 text-slate-800 dark:text-zinc-200">{t.id}</td>
                      <td className="px-2 py-1.5 uppercase text-slate-500 dark:text-zinc-400">{t.category}</td>
                      <td className="px-2 py-1.5">
                        {t.passed ? (
                          <span className="font-bold text-emerald-700 dark:text-emerald-300" title={(t.passed_checks || []).join(' • ')}>
                            PASS
                            {typeof t.final_net_worth_usd === 'number'
                              ? ` ($${t.final_net_worth_usd.toFixed(0)})`
                              : (t.check_type === 'snake_arena_html' || t.check_type === 'python_suite_exec') && typeof t.score === 'number'
                                ? ` (${t.score.toFixed(0)}/100)`
                                : ''}
                          </span>
                        ) : (
                          <span className="font-bold text-red-600 dark:text-red-400" title={(t.failed_checks || []).join(' • ')}>
                            {t.error || 'FAIL'}
                            {(t.check_type === 'snake_arena_html' || t.check_type === 'python_suite_exec') && typeof t.score === 'number'
                              ? ` (${t.score.toFixed(0)}/100)`
                              : ''}
                          </span>
                        )}
                      </td>
                      <td className="px-2 py-1.5 text-right text-slate-500 dark:text-zinc-400">{t.input_tokens ?? '—'}</td>
                      <td className="px-2 py-1.5 text-right text-slate-700 dark:text-zinc-300">{t.output_tokens ?? '—'}</td>
                      <td className="px-2 py-1.5 text-right text-emerald-700 dark:text-emerald-300">
                        {typeof t.cost_usd_1_5 === 'number' ? `$${t.cost_usd_1_5.toFixed(5)}` : '—'}
                      </td>
                      <td className="px-2 py-1.5 text-right text-slate-700 dark:text-zinc-300">{typeof t.latency_s === 'number' ? `${t.latency_s.toFixed(2)}s` : '—'}</td>
                      <td className="px-2 py-1.5 text-right text-slate-500 dark:text-zinc-400">{typeof t.ttft_ms === 'number' ? `${t.ttft_ms.toFixed(0)}ms` : '—'}</td>
                      <td className="px-2 py-1.5 text-right font-semibold text-slate-950 dark:text-white">{typeof t.gen_tps === 'number' ? t.gen_tps.toFixed(1) : '—'}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <p className="mt-4 font-mono-tech text-xs text-slate-500 dark:text-zinc-500">
              Este registro corresponde a un preset calibrado o previo al trazado granular. Ejecuta con el runner CUDA o con <code className="text-slate-700 dark:text-zinc-300">ai arena --suite vals</code> para ver métricas tarea por tarea aquí.
            </p>
          )}
          </div>
        </div>
      )}

      {/* GPU Bandwidth & VRAM Speed Estimator */}
      <GpuBandwidthEstimator models={dataset.models} gpuCatalog={dataset.gpu_catalog} />

      {/* Runner & CLI Instructions Box */}
      <div className="grid gap-6 lg:grid-cols-2">
        <div className="chamfer-card-frame">
          <div className="chamfer-card-inner h-full p-6">
          <div className="font-mono-tech text-[10px] font-semibold uppercase tracking-wider text-red-600 dark:text-red-400">
            FÓRMULA DE EVALUACIÓN (7 DOMINIOS)
          </div>
          <h3 className="mt-1 font-syne text-xl font-bold text-slate-950 dark:text-white">Puntaje General &amp; Costo Simulado</h3>
          <p className="mt-2 text-xs leading-relaxed text-slate-600 dark:text-zinc-300">
            Cada quant se evalúa en streaming (<code className="text-red-600 dark:text-red-300">stream=true</code>) sin límite truncado de razonamiento en 26 pruebas deterministas (incluyendo <strong>Snake HTML5 DOM/Canvas</strong> y <strong>KVStore Transaccional</strong>) + Simulación Económica de Capital (<code className="text-amber-700 dark:text-amber-300">$500 → Patrimonio Neto en 8 días</code>). Consulta <a href="/methodology/" className="text-red-600 underline hover:text-red-700 dark:text-red-400 dark:hover:text-white">/methodology/</a>.
          </p>
          <div className="chamfer-panel-frame mt-4">
            <div className="chamfer-panel-inner space-y-2 p-4 font-mono-tech text-[11px] text-slate-700 dark:text-zinc-300">
            <div>
              <strong className="text-orange-600 dark:text-orange-300">Vals Index (0–100)</strong> = 0.22·Cód + 0.16·Mate + 0.16·Razón + 0.14·Cap($) + 0.12·Redac + 0.10·Conoc + 0.10·JSON
            </div>
            <div>
              <strong className="text-red-600 dark:text-red-400">Puntaje General (0–100)</strong> = 0.72·Vals Index + 0.13·Retención KL/PPL + 0.10·Velocidad + 0.05·VRAM 8K
            </div>
            </div>
          </div>
          </div>
        </div>

        <div className="chamfer-card-frame">
          <div className="chamfer-card-inner h-full p-6">
          <div className="font-mono-tech text-[10px] font-semibold uppercase tracking-wider text-red-600 dark:text-red-400">
            RUNNER GPU CUDA (T4 / L4 / A100 / H100 / RTX) &amp; AI-CLI TUI
          </div>
          <h3 className="mt-1 font-syne text-xl font-bold text-slate-950 dark:text-white">Ejecutar con Streaming &amp; Subir al Servidor</h3>

          <div className="mt-3 space-y-3">
            <div>
              <div className="mb-1 flex items-center justify-between font-mono-tech text-[10px] uppercase text-slate-500 dark:text-zinc-400">
                <span>1. En instancia GPU CUDA</span>
                <button
                  type="button"
                  onClick={() => copyText('colab', colabCmd)}
                  className="chamfer-pill bg-slate-100 px-2.5 py-0.5 text-red-600 transition hover:bg-red-50 dark:bg-zinc-800 dark:text-red-300 dark:hover:bg-zinc-700"
                >
                  {copiedCmd === 'colab' ? '✓ Copiado' : 'Copiar'}
                </button>
              </div>
              <pre className="chamfer-panel-inner overflow-x-auto !bg-slate-900 p-3 font-mono-tech text-[11px] text-emerald-300 dark:!bg-black">
                {colabCmd}
              </pre>
            </div>

            <div>
              <div className="mb-1 flex items-center justify-between font-mono-tech text-[10px] uppercase text-slate-500 dark:text-zinc-400">
                <span>2. En local TUI streaming con ai-cli</span>
                <button
                  type="button"
                  onClick={() => copyText('aicli', aicliCmd)}
                  className="chamfer-pill bg-slate-100 px-2.5 py-0.5 text-red-600 transition hover:bg-red-50 dark:bg-zinc-800 dark:text-red-300 dark:hover:bg-zinc-700"
                >
                  {copiedCmd === 'aicli' ? '✓ Copiado' : 'Copiar'}
                </button>
              </div>
              <pre className="chamfer-panel-inner overflow-x-auto !bg-slate-900 p-3 font-mono-tech text-[11px] text-zinc-100 dark:!bg-black dark:text-zinc-200">
                {aicliCmd}
              </pre>
            </div>
          </div>
          </div>
        </div>
      </div>
    </div>
  );
}
