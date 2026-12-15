import { useMemo, useState } from 'react';
import { CHAMFER_CARD, CHAMFER_PILL } from '../lib/obsidianTheme';
import { useLiveModels } from '../lib/useLiveBenchmarks';
import type { ModelRecord } from '../lib/types';

interface LeaderboardExplorerProps {
  models: ModelRecord[];
}

type SortField = 'overall' | 'quality' | 'speed' | 'vram' | 'params';

export function LeaderboardExplorer({ models: initialModels }: LeaderboardExplorerProps) {
  const { models } = useLiveModels(initialModels);
  const [search, setSearch] = useState('');
  const [vramFilter, setVramFilter] = useState<string>('all');
  const [sortBy, setSortBy] = useState<SortField>('overall');

  const rows = useMemo(() => {
    const query = search.trim().toLowerCase();
    const tier = vramFilter === 'all' ? null : Number(vramFilter);

    const mapped = models
      .map((model) => {
        const fittingQuants =
          tier === null
            ? model.quants
            : model.quants.filter((q) => q.fits_tiers_8k_gb.includes(tier));

        const recommendedQuant =
          tier === null
            ? model.quants.find((q) => q.quant_name === model.sweet_spot_quant) || model.quants[0]
            : [...fittingQuants].sort((a, b) => b.quality_score - a.quality_score || b.tg128_tps - a.tg128_tps)[0];

        return { model, recommendedQuant, fits: Boolean(recommendedQuant) };
      })
      .filter(({ model, fits }) => {
        if (!fits) return false;
        if (!query) return true;
        return (
          model.name.toLowerCase().includes(query) ||
          model.creator.toLowerCase().includes(query) ||
          model.tags.some((t) => t.toLowerCase().includes(query))
        );
      });

    mapped.sort((a, b) => {
      if (sortBy === 'overall') return (b.recommendedQuant.overall_score ?? b.recommendedQuant.quality_score) - (a.recommendedQuant.overall_score ?? a.recommendedQuant.quality_score);
      if (sortBy === 'speed') return b.recommendedQuant.tg128_tps - a.recommendedQuant.tg128_tps;
      if (sortBy === 'vram') return a.recommendedQuant.vram_total_8k_mib - b.recommendedQuant.vram_total_8k_mib;
      if (sortBy === 'params') return b.model.architecture.params_b - a.model.architecture.params_b;
      return b.recommendedQuant.quality_score - a.recommendedQuant.quality_score;
    });

    return mapped;
  }, [models, search, vramFilter, sortBy]);

  return (
    <div
      style={{ clipPath: CHAMFER_CARD }}
      className="border border-white/15 bg-zinc-950 p-5 sm:p-7"
    >
      <div className="mb-6 flex flex-col gap-4 border-b border-white/10 pb-5 lg:flex-row lg:items-center lg:justify-between">
        <div className="flex flex-wrap items-center gap-3">
          <input
            type="search"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Buscar Qwen, Gemma, MoE..."
            className="w-64 rounded-lg border border-white/15 bg-black/70 px-3.5 py-2 font-mono-tech text-xs text-white placeholder:text-zinc-500 focus:border-red-500 focus:outline-none"
          />

          <select
            value={vramFilter}
            onChange={(e) => setVramFilter(e.target.value)}
            aria-label="Filtrar por VRAM disponible"
            className="rounded-lg border border-white/15 bg-black/70 px-3.5 py-2 font-mono-tech text-xs text-zinc-200 focus:border-red-500 focus:outline-none"
          >
            <option value="all">Todas las GPUs (Sweet Spot)</option>
            <option value="4">Cabe en 4 GB VRAM</option>
            <option value="6">Cabe en 6 GB VRAM</option>
            <option value="8">Cabe en 8 GB VRAM</option>
            <option value="12">Cabe en 12 GB VRAM</option>
            <option value="16">Cabe en 16 GB VRAM</option>
            <option value="24">Cabe en 24 GB VRAM</option>
            <option value="48">Cabe en 48 GB VRAM</option>
          </select>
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
        <table className="w-full min-w-[760px] border-collapse text-left text-sm">
          <thead>
            <tr className="border-b border-white/10 font-mono-tech text-[10px] uppercase tracking-[0.18em] text-zinc-400">
              <th className="py-3 pr-4">Modelo Hugging Face</th>
              <th className="px-3 py-3">Quant Óptima</th>
              <th className="px-3 py-3 text-red-400">Puntaje General</th>
              <th className="px-3 py-3">Retención Calidad</th>
              <th className="px-3 py-3">KL-Div</th>
              <th className="px-3 py-3">Generación (tg128)</th>
              <th className="px-3 py-3">VRAM 8K</th>
              <th className="pl-3 py-3 text-right">Acciones</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-white/10">
            {rows.map(({ model, recommendedQuant }) => {
              const isVerified = model.measurement_source !== 'seed_demo_calibrated';
              return (
                <tr key={model.slug} className="transition hover:bg-red-950/20">
                  <td className="py-4 pr-4">
                    <div className="flex flex-wrap items-center gap-2">
                      <a
                        href={`/models/${model.slug}/`}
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
                    <span className="inline-block border border-red-500/35 bg-red-500/10 px-2.5 py-1 font-mono-tech text-xs font-bold text-red-300">
                      {recommendedQuant.quant_name}
                    </span>
                  </td>
                  <td className="px-3 py-4">
                    <a
                      href="/intelligence/"
                      className="inline-flex items-baseline gap-1 font-mono-tech text-sm font-black text-red-400 transition hover:text-white"
                      title="Ver desglose multi-dominio Vals Index"
                    >
                      <span>{(recommendedQuant.overall_score ?? recommendedQuant.quality_score).toFixed(1)}</span>
                      <span className="text-[10px] font-normal text-zinc-500">/100</span>
                    </a>
                  </td>
                  <td className="px-3 py-4 font-mono-tech text-sm font-bold text-emerald-300">
                    {recommendedQuant.quality_score}%
                  </td>
                  <td className="px-3 py-4 font-mono-tech text-xs text-zinc-300">
                    {recommendedQuant.kl_divergence !== null ? recommendedQuant.kl_divergence.toFixed(3) : '0.000'}
                  </td>
                  <td className="px-3 py-4 font-mono-tech text-sm font-bold text-white">
                    {recommendedQuant.tg128_tps} <span className="text-xs font-normal text-zinc-400">tok/s</span>
                  </td>
                  <td className="px-3 py-4 font-mono-tech text-xs font-semibold text-amber-300">
                    {(recommendedQuant.vram_total_8k_mib / 1024).toFixed(2)} GB
                  </td>
                  <td className="pl-3 py-4 text-right">
                    <div className="inline-flex gap-2">
                      <a
                        href={`/models/${model.slug}/#plug-and-play`}
                        style={{ clipPath: CHAMFER_PILL }}
                        className="bg-white px-3 py-1.5 font-mono-tech text-[11px] font-extrabold uppercase tracking-wider text-black transition hover:bg-zinc-200"
                      >
                        Preset ↗
                      </a>
                      <a
                        href={`/models/${model.slug}/`}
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
  );
}
