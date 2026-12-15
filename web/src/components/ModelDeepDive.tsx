import { useEffect, useState } from 'react';
import { SITE_CONFIG } from '../config/site.config';
import { CHAMFER_CARD, CHAMFER_PILL } from '../lib/obsidianTheme';
import type { ModelRecord } from '../lib/types';
import { useLiveModels } from '../lib/useLiveBenchmarks';
import { ParetoChart } from './ParetoChart';
import { PlugAndPlayConfigurator } from './PlugAndPlayConfigurator';

interface ModelDeepDiveProps {
  model: ModelRecord;
  initialQuant?: string;
}

export function ModelDeepDive({ model: initialModel, initialQuant }: ModelDeepDiveProps) {
  const { models } = useLiveModels([initialModel]);
  const model = models.find((m) => m.slug === initialModel.slug) || initialModel;

  const [selectedQuant, setSelectedQuant] = useState<string>(() => {
    if (initialQuant && initialModel.quants.some((q) => q.quant_name === initialQuant)) {
      return initialQuant;
    }
    return initialModel.sweet_spot_quant || initialModel.quants[0]?.quant_name || '';
  });

  useEffect(() => {
    if (typeof window === 'undefined') return;
    const qParam = new URLSearchParams(window.location.search).get('quant');
    if (qParam && model.quants.some((q) => q.quant_name === qParam)) {
      setSelectedQuant(qParam);
    }
  }, [model]);

  const hasHighVramOnly = model.quants.every((q) => q.vram_total_8k_mib / 1024 > 8.5);
  const topSpotlightQuants = model.quants.slice(0, 4);

  return (
    <div className="space-y-8">
      <ParetoChart
        quants={model.quants}
        selectedQuant={selectedQuant}
        onSelectQuant={(qName) => setSelectedQuant(qName)}
      />

      {/* Quick Select Spotlight Cards (Section 5.D Pricing-style Chamfer Selector) */}
      <div>
        <div className="mb-3 flex flex-wrap items-baseline justify-between gap-2">
          <h2 className="font-syne text-xl font-extrabold text-white">Selector Rápido de Cuantización</h2>
          <span className="font-mono-tech text-[11px] uppercase tracking-wider text-red-400">
            SELECCIONADA: {selectedQuant}
          </span>
        </div>

        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          {topSpotlightQuants.map((q) => {
            const isSelected = q.quant_name === selectedQuant;
            return (
              <button
                key={`${q.quant_name}-${q.quantizer || 'std'}`}
                type="button"
                onClick={() => setSelectedQuant(q.quant_name)}
                style={{ clipPath: CHAMFER_CARD }}
                className={`flex flex-col justify-between border p-5 text-left transition-all focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-red-500 ${
                  isSelected
                    ? 'border-red-500 bg-gradient-to-b from-red-950/35 to-zinc-950 shadow-[0_0_32px_-12px_rgba(220,38,38,0.65)]'
                    : 'border-white/10 bg-zinc-950 hover:border-white/25'
                }`}
              >
                <div>
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-syne text-lg font-extrabold text-white">{q.quant_name}</span>
                    <div className="flex items-center gap-1.5">
                      {q.quantizer && (
                        <span className="border border-white/15 bg-white/5 px-1.5 py-0.5 font-mono-tech text-[10px] text-zinc-300">
                          {q.quantizer}
                        </span>
                      )}
                      {q.is_pareto && (
                        <span className="border border-emerald-500/40 bg-emerald-500/15 px-2 py-0.5 font-mono-tech text-[10px] font-bold text-emerald-300">
                          PARETO
                        </span>
                      )}
                    </div>
                  </div>
                  <div className="mt-2 flex items-baseline justify-between gap-2">
                    <div className="font-mono-tech text-2xl font-extrabold text-white">
                      {q.quality_score}% <span className="text-xs font-normal text-zinc-400">retención</span>
                    </div>
                    {typeof q.overall_score === 'number' && (
                      <span className="font-mono-tech text-xs font-bold text-red-400">
                        Gen {q.overall_score.toFixed(1)}
                      </span>
                    )}
                  </div>
                  <div className="mt-3 space-y-1 font-mono-tech text-xs text-zinc-400">
                    <div>✓ {(q.vram_total_8k_mib / 1024).toFixed(2)} GB VRAM 8K</div>
                    <div>✓ {q.tg128_tps} tok/s gen</div>
                    <div>✓ KL-Div {q.kl_divergence !== null ? q.kl_divergence.toFixed(3) : 'N/A'}</div>
                    {typeof q.intelligence_index === 'number' && (
                      <div>✓ Vals Index {q.intelligence_index.toFixed(1)}/100</div>
                    )}
                  </div>
                </div>
                <div className="mt-4 border-t border-white/10 pt-3 font-mono-tech text-[11px] uppercase tracking-wider text-red-300">
                  {isSelected ? '● Activo en Configurador' : 'Cargar Preset →'}
                </div>
              </button>
            );
          })}
        </div>
      </div>

      {/* Full Comparison Matrix */}
      <div
        style={{ clipPath: CHAMFER_CARD }}
        className="border border-white/15 bg-zinc-950 p-5 sm:p-7"
      >
        <div className="mb-4 flex flex-wrap items-center justify-between gap-3 border-b border-white/10 pb-4">
          <div>
            <h2 className="font-syne text-lg font-extrabold text-white">Matriz Completa GGUF ({model.quants.length} variantes)</h2>
            <p className="mt-0.5 text-xs text-zinc-400">
              Haz clic en cualquier fila para sincronizarla con el Configurador Plug &amp; Play.
            </p>
          </div>
          {hasHighVramOnly && (
            <a
              href={SITE_CONFIG.affiliates.runpod.urlTemplate}
              target="_blank"
              rel="noopener noreferrer sponsored"
              style={{ clipPath: CHAMFER_PILL }}
              className="bg-[#DC2626] px-4 py-2 font-mono-tech text-[11px] font-bold uppercase tracking-wider text-white transition hover:bg-[#b91c1c]"
            >
              Correr en RunPod Cloud ↗
            </a>
          )}
        </div>

        <div className="overflow-x-auto">
          <table className="w-full min-w-[780px] border-collapse text-left text-xs sm:text-sm">
            <thead>
              <tr className="border-b border-white/10 font-mono-tech text-[10px] uppercase tracking-[0.18em] text-zinc-400">
                <th className="py-2.5 pr-3">Quant</th>
                <th className="px-2.5 py-2.5">BPW / Peso</th>
                <th className="px-2.5 py-2.5">Calidad</th>
                <th className="px-2.5 py-2.5">KL-Div</th>
                <th className="px-2.5 py-2.5">PPL (Δ)</th>
                <th className="px-2.5 py-2.5">Prefill / Gen</th>
                <th className="px-2.5 py-2.5">VRAM 8K / 32K</th>
                <th className="pl-2.5 py-2.5 text-right">Preset .conf</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-white/10">
              {model.quants.map((q) => {
                const isSelected = q.quant_name === selectedQuant;
                return (
                  <tr
                    key={`${q.quant_name}-${q.quantizer || 'std'}`}
                    onClick={() => setSelectedQuant(q.quant_name)}
                    className={`cursor-pointer transition ${
                      isSelected ? 'bg-red-950/35' : 'hover:bg-white/[0.03]'
                    }`}
                  >
                    <td className="py-3.5 pr-3 font-mono-tech font-bold text-white">
                      <div className="flex flex-wrap items-center gap-1.5">
                        <span className={isSelected ? 'text-red-300' : 'text-white'}>{q.quant_name}</span>
                        {q.quantizer && (
                          <span className="border border-white/15 bg-white/5 px-1.5 py-0.5 text-[10px] font-normal text-zinc-300">
                            {q.quantizer}
                          </span>
                        )}
                        {q.is_reference && (
                          <span className="border border-white/20 bg-white/10 px-1.5 py-0.5 text-[10px] text-white">
                            REF
                          </span>
                        )}
                        {q.is_pareto && !q.is_reference && (
                          <span className="border border-emerald-500/40 bg-emerald-500/15 px-1.5 py-0.5 text-[10px] text-emerald-300">
                            PARETO
                          </span>
                        )}
                      </div>
                    </td>
                    <td className="px-2.5 py-3.5 font-mono-tech text-zinc-300">
                      {q.bpw.toFixed(2)} · {q.file_size_gb} GB
                    </td>
                    <td className="px-2.5 py-3.5 font-mono-tech font-bold text-emerald-300">
                      {q.quality_score}%
                    </td>
                    <td className="px-2.5 py-3.5 font-mono-tech text-zinc-200">
                      {q.kl_divergence !== null ? q.kl_divergence.toFixed(3) : 'N/A'}
                    </td>
                    <td className="px-2.5 py-3.5 font-mono-tech text-zinc-300">
                      {q.ppl_wikitext2 !== null ? q.ppl_wikitext2.toFixed(2) : '—'}{' '}
                      <span className="text-[11px] text-zinc-500">
                        ({q.ppl_delta_vs_ref !== null ? `${q.ppl_delta_vs_ref >= 0 ? '+' : ''}${q.ppl_delta_vs_ref.toFixed(2)}` : 'N/A'})
                      </span>
                    </td>
                    <td className="px-2.5 py-3.5 font-mono-tech text-white">
                      <div>
                        {q.pp512_tps.toFixed(0)} / <strong>{q.tg128_tps.toFixed(1)}</strong> t/s
                      </div>
                      {q.avg_eval_tps && q.avg_eval_tps > 0 && q.eval_speculative_mode && q.eval_speculative_mode !== 'none' && (
                        <div className="mt-0.5 text-[10px] text-emerald-300">
                          c/MTP ({q.eval_speculative_mode}): {q.avg_eval_tps.toFixed(1)} t/s
                        </div>
                      )}
                    </td>
                    <td className="px-2.5 py-3.5 font-mono-tech text-amber-300">
                      {(q.vram_total_8k_mib / 1024).toFixed(1)} / {(q.vram_total_32k_mib / 1024).toFixed(1)} GB
                    </td>
                    <td className="pl-2.5 py-3.5 text-right" onClick={(e) => e.stopPropagation()}>
                      <a
                        href={q.aicli_conf_path}
                        download={`${q.file_stem}.conf`}
                        style={{ clipPath: CHAMFER_PILL }}
                        className="inline-block border border-emerald-500/40 bg-emerald-500/10 px-3 py-1 font-mono-tech text-[11px] font-bold text-emerald-300 hover:bg-emerald-500/20"
                      >
                        ⬇ .conf
                      </a>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      <PlugAndPlayConfigurator
        key={`${model.slug}-${selectedQuant}`}
        models={[model]}
        initialModelSlug={model.slug}
        initialQuantName={selectedQuant}
        allowModelSwitch={false}
      />
    </div>
  );
}
