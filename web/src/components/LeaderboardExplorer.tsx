import { useMemo, useState } from 'react';
import { resolveLabProfile, resolveQuantProgress } from '../lib/labColors';
import { useLiveModels } from '../lib/useLiveBenchmarks';
import type { ModelRecord, QuantEntry } from '../lib/types';

interface LeaderboardExplorerProps {
  models: ModelRecord[];
  initialGeneratedAt?: string;
}

type SortField = 'overall' | 'quality' | 'speed' | 'vram' | 'params';
type ViewMode = 'all_quants' | 'sweet_spot';
type SizeFilter = 'all' | 'edge_3b' | 'mid_10b' | 'large_35b' | 'moe' | 'dense';

interface LeaderboardRow {
  model: ModelRecord;
  quant: QuantEntry;
  isSweetSpot: boolean;
}

export function LeaderboardExplorer({ models: initialModels, initialGeneratedAt }: LeaderboardExplorerProps) {
  const { models, isLive, generatedAt, summary } = useLiveModels(initialModels);
  const [search, setSearch] = useState('');
  const [labFilter, setLabFilter] = useState<string>('all');
  const [sizeFilter, setSizeFilter] = useState<SizeFilter>('all');
  const [vramFilter, setVramFilter] = useState<string>('all');
  const [sortBy, setSortBy] = useState<SortField>('overall');
  const [viewMode, setViewMode] = useState<ViewMode>('all_quants');

  const availableLabs = useMemo(() => {
    const map = new Map<string, string>();
    for (const m of models) {
      const lab = resolveLabProfile(m.creator, m.name, m.hf_base_repo);
      if (!map.has(lab.id)) map.set(lab.id, lab.label);
    }
    return Array.from(map.entries())
      .map(([id, label]) => ({ id, label }))
      .sort((a, b) => a.label.localeCompare(b.label));
  }, [models]);

  const totalModels = summary?.total_models ?? models.length;
  const totalQuants = summary?.total_quants ?? models.reduce((acc, m) => acc + m.quants.length, 0);
  const verifiedModels =
    summary?.verified_models ?? models.filter((m) => m.measurement_source !== 'seed_demo_calibrated').length;
  const activeTimestamp = generatedAt || initialGeneratedAt || '';

  const rows: LeaderboardRow[] = useMemo(() => {
    const query = search.trim().toLowerCase();
    const tier = vramFilter === 'all' ? null : Number(vramFilter);

    const list: LeaderboardRow[] = [];

    for (const model of models) {
      const lab = resolveLabProfile(model.creator, model.name, model.hf_base_repo);
      if (labFilter !== 'all' && lab.id !== labFilter) continue;

      const p = model.architecture.params_b;
      if (sizeFilter === 'edge_3b' && p > 3.1) continue;
      if (sizeFilter === 'mid_10b' && (p <= 3.1 || p > 10.5)) continue;
      if (sizeFilter === 'large_35b' && p <= 10.5) continue;
      if (sizeFilter === 'moe' && !model.architecture.is_moe) continue;
      if (sizeFilter === 'dense' && model.architecture.is_moe) continue;

      const modelMatches =
        !query ||
        model.name.toLowerCase().includes(query) ||
        model.creator.toLowerCase().includes(query) ||
        lab.label.toLowerCase().includes(query) ||
        model.tags.some((t) => t.toLowerCase().includes(query));

      const fittingQuants =
        tier === null
          ? model.quants
          : model.quants.filter((q) => q.fits_tiers_8k_gb.includes(tier) || q.vram_total_8k_mib / 1024 <= tier);

      if (fittingQuants.length === 0) continue;

      if (viewMode === 'all_quants') {
        for (const q of fittingQuants) {
          const quantMatches =
            modelMatches ||
            q.quant_name.toLowerCase().includes(query) ||
            (q.quantizer || '').toLowerCase().includes(query);
          if (!quantMatches) continue;
          list.push({
            model,
            quant: q,
            isSweetSpot: q.quant_name === model.sweet_spot_quant,
          });
        }
      } else {
        if (!modelMatches) continue;
        const recommendedQuant =
          tier === null
            ? fittingQuants.find((q) => q.quant_name === model.sweet_spot_quant) || fittingQuants[0]
            : [...fittingQuants].sort(
                (a, b) =>
                  (b.overall_score ?? b.quality_score) - (a.overall_score ?? a.quality_score) ||
                  b.quality_score - a.quality_score ||
                  b.tg128_tps - a.tg128_tps
              )[0];
        if (recommendedQuant) {
          list.push({
            model,
            quant: recommendedQuant,
            isSweetSpot: recommendedQuant.quant_name === model.sweet_spot_quant,
          });
        }
      }
    }

    list.sort((a, b) => {
      if (sortBy === 'overall') {
        return (
          (b.quant.overall_score ?? b.quant.quality_score) - (a.quant.overall_score ?? a.quant.quality_score) ||
          b.quant.quality_score - a.quant.quality_score
        );
      }
      if (sortBy === 'speed') return b.quant.tg128_tps - a.quant.tg128_tps;
      if (sortBy === 'vram') return a.quant.vram_total_8k_mib - b.quant.vram_total_8k_mib;
      if (sortBy === 'params') {
        return (
          b.model.architecture.params_b - a.model.architecture.params_b ||
          (b.quant.overall_score ?? b.quant.quality_score) - (a.quant.overall_score ?? a.quant.quality_score)
        );
      }
      return b.quant.quality_score - a.quant.quality_score;
    });

    return list;
  }, [models, search, labFilter, sizeFilter, vramFilter, sortBy, viewMode]);

  return (
    <div>
      {totalModels === 0 ? (
        <div className="chamfer-panel-frame mb-6 !bg-red-300 dark:!bg-red-500/40">
          <div className="chamfer-panel-inner !bg-red-50 px-4 py-3 font-mono-tech text-xs text-red-800 dark:!bg-red-950/30 dark:text-red-200">
          <strong>[CATÁLOGO LIMPIO — LISTO PARA PRIMER BENCHMARK]</strong>{' '}
          {isLive
            ? 'Aún no se han recibido mediciones en /api/benchmarks.'
            : 'Sincronizando con el servidor... o catálogo vacío.'}{' '}
          Ejecuta el <a href="/intelligence/" className="font-semibold underline text-slate-950 dark:text-white">runner CUDA</a> o{' '}
          <code className="text-emerald-700 dark:text-emerald-300">ai arena --suite vals --push-portal</code> para publicar tu primera medición real.
          </div>
        </div>
      ) : verifiedModels === 0 ? (
        <div className="chamfer-panel-frame mb-6 !bg-amber-300 dark:!bg-amber-500/40">
          <div className="chamfer-panel-inner !bg-amber-50 px-4 py-3 font-mono-tech text-xs text-amber-800 dark:!bg-amber-950/25 dark:text-amber-300">
          <strong>[TELEMETRÍA DEMO CALIBRADA]</strong> El catálogo actual usa registros{' '}
          <code className="font-semibold text-slate-950 dark:text-white">seed_demo_calibrated</code>. Ejecuta el runner CUDA para añadir mediciones reales verificadas.
          </div>
        </div>
      ) : null}

      <div className="mb-6 flex flex-wrap items-end justify-between gap-4">
        <div>
          <span className="font-mono-tech text-[11px] font-semibold uppercase tracking-wider text-red-600 dark:text-red-400">
            BENCHMARK INDEX // {totalModels} {totalModels === 1 ? 'MODELO' : 'MODELOS'} · {totalQuants} QUANTS
            {isLive ? ' · LIVE' : ''}
          </span>
          <h2 className="mt-2 font-syne text-3xl font-bold tracking-tight text-slate-950 sm:text-4xl dark:text-white">
            Leaderboard GGUF
          </h2>
        </div>
        {activeTimestamp && (
          <span className="font-mono-tech text-xs text-zinc-500">
            {isLive ? 'LIVE_TS' : 'BUILD_TS'}: {activeTimestamp}
          </span>
        )}
      </div>

      <div className="chamfer-card-frame">
        <div className="chamfer-card-inner p-5 sm:p-7">
        <div className="mb-6 flex flex-col gap-4 border-b border-slate-200 pb-5 xl:flex-row xl:items-center xl:justify-between dark:border-zinc-800">
          <div className="flex flex-wrap items-center gap-3">
            <input
              type="search"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Buscar modelo, empresa, quant..."
              className="w-56 rounded-lg border border-slate-300 bg-white px-3.5 py-2 font-mono-tech text-xs text-slate-900 placeholder:text-slate-400 focus:border-red-500 focus:outline-none dark:border-zinc-700 dark:bg-zinc-950 dark:text-white dark:placeholder:text-zinc-500"
            />

            <select
              value={labFilter}
              onChange={(e) => setLabFilter(e.target.value)}
              aria-label="Filtrar por empresa o laboratorio"
              className="rounded-lg border border-slate-300 bg-white px-3 py-2 font-mono-tech text-xs text-slate-900 focus:border-red-500 focus:outline-none dark:border-zinc-700 dark:bg-zinc-950 dark:text-zinc-200"
            >
              <option value="all">Todas las empresas</option>
              {availableLabs.map((l) => (
                <option key={l.id} value={l.id}>
                  {l.label}
                </option>
              ))}
            </select>

            <select
              value={sizeFilter}
              onChange={(e) => setSizeFilter(e.target.value as SizeFilter)}
              aria-label="Filtrar por tamaño de parámetros o arquitectura"
              className="rounded-lg border border-slate-300 bg-white px-3 py-2 font-mono-tech text-xs text-slate-900 focus:border-red-500 focus:outline-none dark:border-zinc-700 dark:bg-zinc-950 dark:text-zinc-200"
            >
              <option value="all">Cualquier tamaño</option>
              <option value="edge_3b">≤ 3B (Edge)</option>
              <option value="mid_10b">3B – 10B</option>
              <option value="large_35b">10B – 35B</option>
              <option value="moe">Solo MoE</option>
              <option value="dense">Solo Densos</option>
            </select>

            <select
              value={vramFilter}
              onChange={(e) => setVramFilter(e.target.value)}
              aria-label="Filtrar por VRAM disponible"
              className="rounded-lg border border-slate-300 bg-white px-3 py-2 font-mono-tech text-xs text-slate-900 focus:border-red-500 focus:outline-none dark:border-zinc-700 dark:bg-zinc-950 dark:text-zinc-200"
            >
              <option value="all">Todas las GPUs</option>
              <option value="4">≤ 4 GB VRAM</option>
              <option value="6">≤ 6 GB VRAM</option>
              <option value="8">≤ 8 GB VRAM</option>
              <option value="12">≤ 12 GB VRAM</option>
              <option value="16">≤ 16 GB VRAM</option>
              <option value="24">≤ 24 GB VRAM</option>
              <option value="32">≤ 32 GB VRAM</option>
              <option value="48">≤ 48 GB VRAM</option>
            </select>

            <div className="inline-flex flex-wrap gap-1.5 font-mono-tech text-[11px]">
              <button
                type="button"
                onClick={() => setViewMode('all_quants')}
                className={`chamfer-pill px-3.5 py-2 transition ${
                  viewMode === 'all_quants'
                    ? 'bg-[#DC2626] font-bold text-white'
                    : 'bg-slate-100 text-slate-700 hover:bg-slate-200 hover:text-slate-950 dark:bg-zinc-900 dark:text-zinc-300 dark:hover:bg-zinc-800 dark:hover:text-white'
                }`}
              >
                Todas las Quants ({totalQuants})
              </button>
              <button
                type="button"
                onClick={() => setViewMode('sweet_spot')}
                className={`chamfer-pill px-3.5 py-2 transition ${
                  viewMode === 'sweet_spot'
                    ? 'bg-slate-900 font-bold text-white dark:bg-white dark:text-slate-950'
                    : 'bg-slate-100 text-slate-700 hover:bg-slate-200 hover:text-slate-950 dark:bg-zinc-900 dark:text-zinc-300 dark:hover:bg-zinc-800 dark:hover:text-white'
                }`}
              >
                Sweet Spot (1×Modelo)
              </button>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-1.5 font-mono-tech text-[11px] uppercase tracking-wider">
            <span className="mr-1 text-slate-500 dark:text-zinc-500">Ordenar:</span>
            {(
              [
                ['overall', 'Puntaje General'],
                ['quality', 'Calidad'],
                ['speed', 'tok/s'],
                ['vram', 'Menor VRAM'],
                ['params', 'Parámetros'],
              ] as [SortField, string][]
            ).map(([field, label]) => (
              <button
                key={field}
                type="button"
                onClick={() => setSortBy(field)}
                className={`chamfer-pill px-3.5 py-1.5 transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-red-500 ${
                  sortBy === field
                    ? 'bg-[#DC2626] font-bold text-white'
                    : 'bg-slate-100 text-slate-700 hover:bg-slate-200 hover:text-slate-950 dark:bg-zinc-900 dark:text-zinc-300 dark:hover:bg-zinc-800 dark:hover:text-white'
                }`}
              >
                {label}
              </button>
            ))}
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full min-w-[780px] border-collapse text-left text-sm">
            <thead>
              <tr className="border-b border-slate-200 font-mono-tech text-[10px] uppercase tracking-wider text-slate-500 dark:border-zinc-800 dark:text-zinc-400">
                <th className="py-3 pr-4">Modelo Hugging Face</th>
                <th className="px-3 py-3">{viewMode === 'all_quants' ? 'Cuantización (GGUF)' : 'Quant Óptima'}</th>
                <th className="px-3 py-3 text-red-600 dark:text-red-400">Puntaje General</th>
                <th className="px-3 py-3">Retención Calidad</th>
                <th className="px-3 py-3">KL-Div</th>
                <th className="px-3 py-3">Generación (tg128)</th>
                <th className="px-3 py-3">VRAM 8K</th>
                <th className="pl-3 py-3 text-right">Acciones</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200 dark:divide-zinc-800">
              {rows.map(({ model, quant, isSweetSpot }) => {
                const isVerified = model.measurement_source !== 'seed_demo_calibrated';
                const lab = resolveLabProfile(model.creator, model.name, model.hf_base_repo);
                const progress = resolveQuantProgress(
                  model.measurement_source,
                  quant,
                  summary?.expected_tasks_total ?? 42,
                );
                const modelQuantUrl = `/models/?slug=${encodeURIComponent(model.slug)}&quant=${encodeURIComponent(
                  quant.variant_id || quant.quant_name,
                )}`;
                return (
                  <tr
                    key={`${model.slug}::${quant.quant_name}::${quant.quantizer || 'std'}`}
                    className="transition hover:bg-slate-50 dark:hover:bg-zinc-900/60"
                  >
                    <td className="py-4 pr-4">
                      <div className="flex flex-wrap items-center gap-2">
                        <span
                          className="h-2.5 w-2.5 shrink-0 rounded-sm"
                          style={{ backgroundColor: progress.isPartial ? lab.lightHex : lab.hex }}
                          title={lab.label}
                        />
                        <a
                          href={modelQuantUrl}
                          className="font-syne text-base font-bold text-slate-950 transition hover:text-red-600 dark:text-white dark:hover:text-red-300"
                        >
                          {model.name}
                        </a>
                        <span
                          className={`chamfer-badge px-2 py-0.5 font-mono-tech text-[10px] font-bold uppercase ${
                            isVerified
                              ? 'bg-emerald-50 text-emerald-700 dark:bg-emerald-500/15 dark:text-emerald-300'
                              : 'bg-amber-50 text-amber-800 dark:bg-amber-500/15 dark:text-amber-300'
                          }`}
                        >
                          {isVerified ? 'GPU CUDA' : 'Seed Demo'}
                        </span>
                        {progress.isPartial && (
                          <span
                            title="Benchmark parcial: aún no ha terminado todas las pruebas"
                            className="rounded border border-amber-300 bg-amber-50 px-1.5 py-0.5 font-mono-tech text-[9px] font-bold uppercase text-amber-800 dark:border-amber-500/40 dark:bg-amber-500/15 dark:text-amber-300"
                          >
                            Parcial {progress.completed}/{progress.total}
                          </span>
                        )}
                      </div>
                      <div className="mt-1 font-mono-tech text-[11px] text-slate-500 dark:text-zinc-400">
                        {model.creator} · {model.architecture.params_b}B
                        {model.architecture.is_moe ? ` (${model.architecture.active_params_b}B activos)` : ''} ·{' '}
                        {model.quants.length} quants
                      </div>
                    </td>
                    <td className="px-3 py-4">
                      <div className="flex flex-wrap items-center gap-1.5">
                        <span className="inline-block rounded border border-red-200 bg-red-50 px-2.5 py-1 font-mono-tech text-xs font-bold text-red-700 dark:border-red-500/35 dark:bg-red-500/10 dark:text-red-300">
                          {quant.quant_name}
                        </span>
                        {quant.quantizer && (
                          <span className="rounded border border-slate-200 bg-slate-100 px-1.5 py-0.5 font-mono-tech text-[10px] text-slate-700 dark:border-zinc-700 dark:bg-zinc-800 dark:text-zinc-300">
                            {quant.quantizer}
                          </span>
                        )}
                        {isSweetSpot && (
                          <span
                            className="rounded border border-amber-200 bg-amber-50 px-1.5 py-0.5 font-mono-tech text-[10px] font-bold text-amber-800 dark:border-amber-500/40 dark:bg-amber-500/10 dark:text-amber-300"
                            title="Mejor equilibrio calidad/VRAM para este modelo"
                          >
                            ★ SWEET SPOT
                          </span>
                        )}
                      </div>
                      <div className="mt-1 font-mono-tech text-[11px] text-zinc-500">
                        {quant.bpw.toFixed(2)} bpw · {quant.file_size_gb} GB
                      </div>
                    </td>
                    <td className="px-3 py-4">
                      <a
                        href="/intelligence/"
                        className="inline-flex items-baseline gap-1 font-mono-tech text-sm font-black text-red-600 transition hover:text-red-700 dark:text-red-400 dark:hover:text-white"
                        title="Ver desglose multi-dominio Vals Index"
                      >
                        <span>{(quant.overall_score ?? quant.quality_score).toFixed(1)}</span>
                        <span className="text-[10px] font-normal text-zinc-500">/100</span>
                      </a>
                    </td>
                    <td className="px-3 py-4 font-mono-tech text-sm font-bold text-emerald-700 dark:text-emerald-300">
                      {quant.quality_score}%
                    </td>
                    <td className="px-3 py-4 font-mono-tech text-xs text-slate-700 dark:text-zinc-300">
                      {quant.kl_divergence !== null ? quant.kl_divergence.toFixed(3) : 'N/A'}
                    </td>
                    <td className="px-3 py-4 font-mono-tech text-sm font-bold text-slate-950 dark:text-white">
                      <div>
                        {quant.tg128_tps} <span className="text-xs font-normal text-slate-500 dark:text-zinc-400">tok/s</span>
                      </div>
                      {quant.avg_eval_tps && quant.avg_eval_tps > 0 && quant.eval_speculative_mode && quant.eval_speculative_mode !== 'none' && (
                        <div className="mt-0.5 text-[10px] font-normal text-emerald-700 dark:text-emerald-300">
                          c/MTP ({quant.eval_speculative_mode}): {quant.avg_eval_tps.toFixed(1)} t/s
                        </div>
                      )}
                    </td>
                    <td className="px-3 py-4 font-mono-tech text-xs font-semibold text-amber-700 dark:text-amber-300">
                      {(quant.vram_total_8k_mib / 1024).toFixed(2)} GB
                    </td>
                    <td className="pl-3 py-4 text-right">
                      <div className="inline-flex gap-2">
                        <a
                          href={`${modelQuantUrl}#plug-and-play`}
                          className="chamfer-pill bg-slate-900 px-3.5 py-1.5 font-mono-tech text-[11px] font-bold uppercase tracking-wider text-white transition hover:bg-slate-800 dark:bg-white dark:text-black dark:hover:bg-zinc-200"
                        >
                          Preset ↗
                        </a>
                        <a
                          href={modelQuantUrl}
                          className="chamfer-pill bg-slate-100 px-3.5 py-1.5 font-mono-tech text-[11px] font-medium text-slate-700 transition hover:bg-red-50 hover:text-red-700 dark:bg-zinc-800 dark:text-zinc-200 dark:hover:bg-red-500/20 dark:hover:text-white"
                        >
                          Pareto
                        </a>
                      </div>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
          {rows.length === 0 && (
            <p className="py-8 text-center text-sm text-slate-600 dark:text-zinc-400">
              {models.length === 0 ? (
                <>
                  Catálogo limpio esperando tu primer benchmark real. Ejecuta{' '}
                  <code className="text-emerald-700 dark:text-emerald-300">ai arena --suite vals --push-portal</code> o lanza{' '}
                  <a href="/intelligence/" className="font-semibold text-red-600 underline hover:text-red-700 dark:text-red-400 dark:hover:text-white">
                    Panel Vals Index
                  </a>
                  .
                </>
              ) : (
                <>
                  Ningún modelo cabe completo en {vramFilter} GB VRAM. Prueba el{' '}
                  <a href="/configurator/" className="font-semibold text-red-600 underline hover:text-red-700 dark:text-red-400 dark:hover:text-white">
                    Configurador Híbrido GPU+RAM
                  </a>{' '}
                  o un tier superior.
                </>
              )}
            </p>
          )}
        </div>
        </div>
      </div>
    </div>
  );
}
