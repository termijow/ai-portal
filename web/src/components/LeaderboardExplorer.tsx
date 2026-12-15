import { useMemo, useState } from 'react';
import { CHAMFER_CARD, CHAMFER_PILL } from '../lib/obsidianTheme';
import { useLiveModels } from '../lib/useLiveBenchmarks';
import type { ModelRecord, QuantEntry } from '../lib/types';

interface LeaderboardExplorerProps {
  models: ModelRecord[];
  initialGeneratedAt?: string;
}

type SortField = 'overall' | 'quality' | 'speed' | 'vram' | 'params';
type ViewMode = 'all_quants' | 'sweet_spot';

interface LeaderboardRow {
  model: ModelRecord;
  quant: QuantEntry;
  isSweetSpot: boolean;
}

export function LeaderboardExplorer({ models: initialModels, initialGeneratedAt }: LeaderboardExplorerProps) {
  const { models, isLive, generatedAt, summary } = useLiveModels(initialModels);
  const [search, setSearch] = useState('');
  const [vramFilter, setVramFilter] = useState<string>('all');
  const [sortBy, setSortBy] = useState<SortField>('overall');
  const [viewMode, setViewMode] = useState<ViewMode>('all_quants');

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
      const modelMatches =
        !query ||
        model.name.toLowerCase().includes(query) ||
        model.creator.toLowerCase().includes(query) ||
        model.tags.some((t) => t.toLowerCase().includes(query));

      const fittingQuants =
        tier === null ? model.quants : model.quants.filter((q) => q.fits_tiers_8k_gb.includes(tier));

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
  }, [models, search, vramFilter, sortBy, viewMode]);

  return (
    <div>
      {totalModels === 0 ? (
        <div className="mb-6 rounded-xl border border-red-500/40 bg-red-950/20 px-4 py-3 font-mono-tech text-xs text-red-200">
          <strong>[CATÁLOGO LIMPIO — LISTO PARA PRIMER BENCHMARK]</strong>{' '}
          {isLive
            ? 'Aún no se han recibido mediciones en /api/benchmarks.'
            : 'Sincronizando con el servidor... o catálogo vacío.'}{' '}
          Ejecuta <code className="text-white">runner/quant_benchmark.ipynb</code> en Google Colab o{' '}
          <code className="text-emerald-300">ai arena --suite vals --push-portal</code> para publicar tu primera medición real.
        </div>
      ) : verifiedModels === 0 ? (
        <div className="mb-6 rounded-xl border border-amber-500/40 bg-amber-500/15 px-4 py-3 font-mono-tech text-xs text-amber-300">
          <strong>[TELEMETRÍA DEMO CALIBRADA]</strong> El catálogo actual usa registros{' '}
          <code className="text-white">seed_demo_calibrated</code>. Ejecuta{' '}
          <code className="text-white">runner/quant_benchmark.ipynb</code> en Google Colab Pro para añadir mediciones CUDA reales (<code className="text-emerald-300">colab_cuda_verified</code>).
        </div>
      ) : null}

      <div className="mb-6 flex flex-wrap items-end justify-between gap-4">
        <div>
          <span className="font-mono-tech text-[11px] uppercase tracking-[0.2em] text-red-400">
            BENCHMARK INDEX // {totalModels} {totalModels === 1 ? 'MODELO' : 'MODELOS'} · {totalQuants} QUANTS
            {isLive ? ' · LIVE' : ''}
          </span>
          <h2 className="mt-2 font-syne text-3xl font-extrabold tracking-tight text-white sm:text-5xl">
            Leaderboard GGUF
          </h2>
        </div>
        {activeTimestamp && (
          <span className="font-mono-tech text-xs text-zinc-500">
            {isLive ? 'LIVE_TS' : 'BUILD_TS'}: {activeTimestamp}
          </span>
        )}
      </div>

      <div style={{ clipPath: CHAMFER_CARD }} className="border border-white/15 bg-zinc-950 p-5 sm:p-7">
        <div className="mb-6 flex flex-col gap-4 border-b border-white/10 pb-5 xl:flex-row xl:items-center xl:justify-between">
          <div className="flex flex-wrap items-center gap-3">
            <input
              type="search"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Buscar Qwen, Gemma, Q8_0, unsloth..."
              className="w-64 rounded-lg border border-white/15 bg-black/70 px-3.5 py-2 font-mono-tech text-xs text-white placeholder:text-zinc-500 focus:border-red-500 focus:outline-none"
            />

            <select
              value={vramFilter}
              onChange={(e) => setVramFilter(e.target.value)}
              aria-label="Filtrar por VRAM disponible"
              className="rounded-lg border border-white/15 bg-black/70 px-3.5 py-2 font-mono-tech text-xs text-zinc-200 focus:border-red-500 focus:outline-none"
            >
              <option value="all">Todas las GPUs ({viewMode === 'all_quants' ? 'Todas las quants' : 'Sweet Spot'})</option>
              <option value="4">Cabe en 4 GB VRAM</option>
              <option value="6">Cabe en 6 GB VRAM</option>
              <option value="8">Cabe en 8 GB VRAM</option>
              <option value="12">Cabe en 12 GB VRAM</option>
              <option value="16">Cabe en 16 GB VRAM</option>
              <option value="24">Cabe en 24 GB VRAM</option>
              <option value="48">Cabe en 48 GB VRAM</option>
            </select>

            <div className="inline-flex rounded-lg border border-white/15 bg-black/70 p-0.5 font-mono-tech text-[11px]">
              <button
                type="button"
                onClick={() => setViewMode('all_quants')}
                className={`rounded-md px-3 py-1.5 transition ${
                  viewMode === 'all_quants' ? 'bg-[#DC2626] font-bold text-white' : 'text-zinc-400 hover:text-white'
                }`}
              >
                Todas las Quants ({totalQuants})
              </button>
              <button
                type="button"
                onClick={() => setViewMode('sweet_spot')}
                className={`rounded-md px-3 py-1.5 transition ${
                  viewMode === 'sweet_spot' ? 'bg-white/15 font-bold text-white' : 'text-zinc-400 hover:text-white'
                }`}
              >
                Sweet Spot (1×Modelo)
              </button>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-1.5 font-mono-tech text-[11px] uppercase tracking-wider">
            <span className="mr-1 text-zinc-500">Ordenar:</span>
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
                style={{ clipPath: CHAMFER_PILL }}
                className={`border px-3 py-1.5 transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-red-500 ${
                  sortBy === field
                    ? 'border-red-500 bg-[#DC2626] font-bold text-white shadow-[0_0_20px_-6px_rgba(220,38,38,0.65)]'
                    : 'border-white/10 bg-white/[0.02] text-zinc-400 hover:border-white/25 hover:text-white'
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
              <tr className="border-b border-white/10 font-mono-tech text-[10px] uppercase tracking-[0.18em] text-zinc-400">
                <th className="py-3 pr-4">Modelo Hugging Face</th>
                <th className="px-3 py-3">{viewMode === 'all_quants' ? 'Cuantización (GGUF)' : 'Quant Óptima'}</th>
                <th className="px-3 py-3 text-red-400">Puntaje General</th>
                <th className="px-3 py-3">Retención Calidad</th>
                <th className="px-3 py-3">KL-Div</th>
                <th className="px-3 py-3">Generación (tg128)</th>
                <th className="px-3 py-3">VRAM 8K</th>
                <th className="pl-3 py-3 text-right">Acciones</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-white/10">
              {rows.map(({ model, quant, isSweetSpot }) => {
                const isVerified = model.measurement_source !== 'seed_demo_calibrated';
                const modelQuantUrl = `/models/${model.slug}/?quant=${encodeURIComponent(quant.quant_name)}`;
                return (
                  <tr
                    key={`${model.slug}::${quant.quant_name}::${quant.quantizer || 'std'}`}
                    className="transition hover:bg-red-950/20"
                  >
                    <td className="py-4 pr-4">
                      <div className="flex flex-wrap items-center gap-2">
                        <a
                          href={modelQuantUrl}
                          className="font-syne text-base font-bold text-white transition hover:text-red-300"
                        >
                          {model.name}
                        </a>
                        <span
                          className={`rounded border px-2 py-0.5 font-mono-tech text-[10px] font-bold uppercase ${
                            isVerified
                              ? 'border-emerald-500/40 bg-emerald-500/15 text-emerald-300'
                              : 'border-amber-500/40 bg-amber-500/15 text-amber-300'
                          }`}
                        >
                          {isVerified ? 'Colab CUDA' : 'Seed Demo'}
                        </span>
                      </div>
                      <div className="mt-1 font-mono-tech text-[11px] text-zinc-400">
                        {model.creator} · {model.architecture.params_b}B
                        {model.architecture.is_moe ? ` (${model.architecture.active_params_b}B activos)` : ''} ·{' '}
                        {model.quants.length} quants
                      </div>
                    </td>
                    <td className="px-3 py-4">
                      <div className="flex flex-wrap items-center gap-1.5">
                        <span className="inline-block border border-red-500/35 bg-red-500/10 px-2.5 py-1 font-mono-tech text-xs font-bold text-red-300">
                          {quant.quant_name}
                        </span>
                        {quant.quantizer && (
                          <span className="border border-white/15 bg-white/5 px-1.5 py-0.5 font-mono-tech text-[10px] text-zinc-300">
                            {quant.quantizer}
                          </span>
                        )}
                        {isSweetSpot && (
                          <span
                            className="border border-amber-500/40 bg-amber-500/10 px-1.5 py-0.5 font-mono-tech text-[10px] font-bold text-amber-300"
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
                        className="inline-flex items-baseline gap-1 font-mono-tech text-sm font-black text-red-400 transition hover:text-white"
                        title="Ver desglose multi-dominio Vals Index"
                      >
                        <span>{(quant.overall_score ?? quant.quality_score).toFixed(1)}</span>
                        <span className="text-[10px] font-normal text-zinc-500">/100</span>
                      </a>
                    </td>
                    <td className="px-3 py-4 font-mono-tech text-sm font-bold text-emerald-300">
                      {quant.quality_score}%
                    </td>
                    <td className="px-3 py-4 font-mono-tech text-xs text-zinc-300">
                      {quant.kl_divergence !== null ? quant.kl_divergence.toFixed(3) : 'N/A'}
                    </td>
                    <td className="px-3 py-4 font-mono-tech text-sm font-bold text-white">
                      <div>
                        {quant.tg128_tps} <span className="text-xs font-normal text-zinc-400">tok/s</span>
                      </div>
                      {quant.avg_eval_tps && quant.avg_eval_tps > 0 && quant.eval_speculative_mode && quant.eval_speculative_mode !== 'none' && (
                        <div className="mt-0.5 text-[10px] font-normal text-emerald-300">
                          c/MTP ({quant.eval_speculative_mode}): {quant.avg_eval_tps.toFixed(1)} t/s
                        </div>
                      )}
                    </td>
                    <td className="px-3 py-4 font-mono-tech text-xs font-semibold text-amber-300">
                      {(quant.vram_total_8k_mib / 1024).toFixed(2)} GB
                    </td>
                    <td className="pl-3 py-4 text-right">
                      <div className="inline-flex gap-2">
                        <a
                          href={`${modelQuantUrl}#plug-and-play`}
                          style={{ clipPath: CHAMFER_PILL }}
                          className="bg-white px-3 py-1.5 font-mono-tech text-[11px] font-extrabold uppercase tracking-wider text-black transition hover:bg-zinc-200"
                        >
                          Preset ↗
                        </a>
                        <a
                          href={modelQuantUrl}
                          style={{ clipPath: CHAMFER_PILL }}
                          className="border border-white/15 bg-white/5 px-3 py-1.5 font-mono-tech text-[11px] text-zinc-200 transition hover:border-red-400/50 hover:bg-white/10"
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
            <p className="py-8 text-center text-sm text-zinc-400">
              {models.length === 0 ? (
                <>
                  Catálogo limpio esperando tu primer benchmark real. Ejecuta{' '}
                  <code className="text-emerald-300">ai arena --suite vals --push-portal</code> o lanza{' '}
                  <a href="/intelligence/" className="font-semibold text-red-400 underline hover:text-white">
                    Colab Runner
                  </a>
                  .
                </>
              ) : (
                <>
                  Ningún modelo cabe completo en {vramFilter} GB VRAM. Prueba el{' '}
                  <a href="/configurator/" className="font-semibold text-red-400 underline hover:text-white">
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
  );
}
