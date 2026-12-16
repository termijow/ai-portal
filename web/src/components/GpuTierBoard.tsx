import { useMemo } from 'react';
import { SITE_CONFIG } from '../config/site.config';
import { useLiveModels } from '../lib/useLiveBenchmarks';
import type { GpuTierEntry, ModelRecord, QuantEntry } from '../lib/types';

interface GpuTierBoardProps {
  vramGb: number;
  initialEntries: GpuTierEntry[];
  initialModels: ModelRecord[];
}

interface LiveTierRow {
  model_slug: string;
  model_name: string;
  creator: string;
  params_b: number;
  quant_name: string;
  quantizer?: string | null;
  is_sweet_spot: boolean;
  quality_score: number;
  overall_score?: number;
  tg128_tps: number;
  vram_8k_gb: number;
}

function quantFitsTier(q: QuantEntry, vramGb: number): boolean {
  if (Array.isArray(q.fits_tiers_8k_gb) && q.fits_tiers_8k_gb.length > 0) {
    return q.fits_tiers_8k_gb.includes(vramGb);
  }
  return q.vram_total_8k_mib / 1024 <= vramGb * 0.92;
}

export function GpuTierBoard({ vramGb, initialEntries, initialModels }: GpuTierBoardProps) {
  const { models, isLive } = useLiveModels(initialModels);

  const rows: LiveTierRow[] = useMemo(() => {
    if (models.length === 0 && initialEntries.length > 0) {
      return initialEntries.map((e) => ({
        model_slug: e.model_slug,
        model_name: e.model_name,
        creator: e.creator,
        params_b: e.params_b,
        quant_name: e.best_quant,
        is_sweet_spot: true,
        quality_score: e.quality_score,
        overall_score: e.overall_score,
        tg128_tps: e.tg128_tps,
        vram_8k_gb: e.vram_8k_gb,
      }));
    }

    const list: LiveTierRow[] = [];
    for (const model of models) {
      for (const q of model.quants) {
        if (!quantFitsTier(q, vramGb)) continue;
        list.push({
          model_slug: model.slug,
          model_name: model.name,
          creator: model.creator,
          params_b: model.architecture.params_b,
          quant_name: q.quant_name,
          quantizer: q.quantizer,
          is_sweet_spot: q.quant_name === model.sweet_spot_quant,
          quality_score: q.quality_score,
          overall_score: q.overall_score,
          tg128_tps: q.tg128_tps,
          vram_8k_gb: Number((q.vram_total_8k_mib / 1024).toFixed(2)),
        });
      }
    }

    return list.sort(
      (a, b) =>
        (b.overall_score ?? b.quality_score) - (a.overall_score ?? a.quality_score) ||
        b.quality_score - a.quality_score ||
        b.tg128_tps - a.tg128_tps
    );
  }, [models, initialEntries, vramGb]);

  if (rows.length === 0) {
    return (
      <div className="chamfer-card-frame">
        <div className="chamfer-card-inner p-8 text-center">
        <p className="text-sm text-slate-600 dark:text-zinc-300">
          {isLive
            ? `Aún no hay modelos medidos en el catálogo actual que entren al 100% en ${vramGb} GB VRAM.`
            : `Sincronizando catálogo o sin modelos que entren al 100% en ${vramGb} GB VRAM.`}
        </p>
        <a
          href={SITE_CONFIG.affiliates.runpod.urlTemplate}
          target="_blank"
          rel="noopener noreferrer sponsored"
          className="chamfer-btn mt-5 inline-block bg-[#DC2626] px-5 py-2.5 font-mono-tech text-xs font-semibold uppercase tracking-wider text-white transition hover:bg-[#b91c1c]"
        >
          Probar modelos más grandes en RunPod GPU →
        </a>
        </div>
      </div>
    );
  }

  return (
    <div className="chamfer-card-frame">
      <div className="chamfer-card-inner overflow-x-auto p-5 sm:p-7">
      <table className="w-full min-w-[700px] border-collapse text-left text-sm">
        <thead>
          <tr className="border-b border-slate-200 font-mono-tech text-[10px] uppercase tracking-wider text-slate-500 dark:border-zinc-800 dark:text-zinc-400">
            <th className="py-3 pr-4">Modelo</th>
            <th className="px-3 py-3">Quant</th>
            <th className="px-3 py-3">General / Calidad</th>
            <th className="px-3 py-3">Velocidad (tg128)</th>
            <th className="px-3 py-3">VRAM 8K</th>
            <th className="pl-3 py-3 text-right">Config / Preset</th>
          </tr>
        </thead>
        <tbody className="divide-y divide-slate-200 dark:divide-zinc-800">
          {rows.map((entry) => (
            <tr
              key={`${entry.model_slug}::${entry.quant_name}::${entry.quantizer || 'u'}`}
              className="transition hover:bg-slate-50 dark:hover:bg-zinc-900/60"
            >
              <td className="py-4 pr-4">
                <a
                  href={`/models/?slug=${encodeURIComponent(entry.model_slug)}&quant=${encodeURIComponent(entry.quant_name)}`}
                  className="font-syne text-base font-bold text-slate-950 hover:text-red-600 dark:text-white dark:hover:text-red-300"
                >
                  {entry.model_name}
                </a>
                <div className="mt-0.5 font-mono-tech text-[11px] text-slate-500 dark:text-zinc-400">
                  {entry.creator} · {entry.params_b}B
                </div>
              </td>
              <td className="px-3 py-4">
                <div className="flex flex-wrap items-center gap-1.5">
                  <span className="rounded-md border border-red-200 bg-red-50 px-2.5 py-1 font-mono-tech text-xs font-bold text-red-700 dark:border-red-500/35 dark:bg-red-500/10 dark:text-red-300">
                    {entry.quant_name}
                  </span>
                  {entry.quantizer && (
                    <span className="rounded-md border border-slate-200 bg-slate-100 px-1.5 py-0.5 font-mono-tech text-[10px] text-slate-700 dark:border-zinc-700 dark:bg-zinc-800 dark:text-zinc-300">
                      {entry.quantizer}
                    </span>
                  )}
                  {entry.is_sweet_spot && (
                    <span className="rounded-md border border-amber-200 bg-amber-50 px-1.5 py-0.5 font-mono-tech text-[10px] font-medium text-amber-800 dark:border-amber-500/40 dark:bg-amber-500/10 dark:text-amber-300">
                      ★ Sweet Spot
                    </span>
                  )}
                </div>
              </td>
              <td className="px-3 py-4 font-mono-tech font-bold text-emerald-700 dark:text-emerald-300">
                {typeof entry.overall_score === 'number' ? `${entry.overall_score.toFixed(1)} · ` : ''}
                {entry.quality_score}%
              </td>
              <td className="px-3 py-4 font-mono-tech font-semibold text-slate-950 dark:text-white">{entry.tg128_tps} tok/s</td>
              <td className="px-3 py-4 font-mono-tech text-amber-700 dark:text-amber-300">{entry.vram_8k_gb} GB</td>
              <td className="pl-3 py-4 text-right">
                <a
                  href={`/models/?slug=${encodeURIComponent(entry.model_slug)}&quant=${encodeURIComponent(entry.quant_name)}#plug-and-play`}
                  className="chamfer-pill inline-block bg-slate-900 px-3.5 py-1.5 font-mono-tech text-[11px] font-bold uppercase tracking-wider text-white transition hover:bg-[#DC2626] dark:bg-white dark:text-slate-950 dark:hover:bg-[#DC2626] dark:hover:text-white"
                >
                  Abrir Preset →
                </a>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      </div>
    </div>
  );
}
