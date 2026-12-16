import { useEffect, useState } from 'react';
import { SITE_CONFIG } from '../config/site.config';
import type { ModelRecord, QuantEntry } from '../lib/types';
import { useLiveModels } from '../lib/useLiveBenchmarks';
import { CodeArenaPlayer } from './CodeArenaPlayer';
import { ParetoChart } from './ParetoChart';
import { PlugAndPlayConfigurator } from './PlugAndPlayConfigurator';

interface ModelDeepDiveProps {
  model: ModelRecord;
  initialQuant?: string;
}

function findQuantMatch(quants: QuantEntry[], raw?: string): QuantEntry | undefined {
  if (!raw) return undefined;
  return quants.find((q) => (q.variant_id && q.variant_id === raw) || q.quant_name === raw);
}

export function ModelDeepDive({ model: initialModel, initialQuant }: ModelDeepDiveProps) {
  const { models } = useLiveModels([initialModel]);
  const model = models.find((m) => m.slug === initialModel.slug) || initialModel;

  const [selectedQuant, setSelectedQuant] = useState<string>(() => {
    const matched = findQuantMatch(initialModel.quants, initialQuant);
    if (matched) return matched.quant_name;
    return initialModel.sweet_spot_quant || initialModel.quants[0]?.quant_name || '';
  });

  useEffect(() => {
    if (typeof window === 'undefined') return;
    const qParam = new URLSearchParams(window.location.search).get('quant');
    const matched = findQuantMatch(model.quants, qParam || undefined);
    if (matched) {
      setSelectedQuant(matched.variant_id || matched.quant_name);
    }
  }, [model]);

  const activeQuantObj =
    findQuantMatch(model.quants, selectedQuant) ||
    findQuantMatch(model.quants, model.sweet_spot_quant) ||
    model.quants[0];

  const hasHighVramOnly = model.quants.every((q) => q.vram_total_8k_mib / 1024 > 8.5);
  const topSpotlightQuants = model.quants.slice(0, 4);

  return (
    <div className="space-y-8">
      <ParetoChart
        quants={model.quants}
        selectedQuant={activeQuantObj?.quant_name || selectedQuant}
        onSelectQuant={(qName) => setSelectedQuant(qName)}
      />

      {/* Quick Select Spotlight Cards (Section 5.D Pricing-style Chamfer Selector) */}
      <div>
        <div className="mb-3 flex flex-wrap items-baseline justify-between gap-2">
          <h2 className="font-syne text-xl font-bold text-slate-950 dark:text-white">Selector Rápido de Cuantización</h2>
          <span className="font-mono-tech text-[11px] font-semibold uppercase tracking-wider text-red-600 dark:text-red-400">
            SELECCIONADA: {activeQuantObj?.quant_name || selectedQuant}
          </span>
        </div>

        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          {topSpotlightQuants.map((q) => {
            const qKey = q.variant_id || q.quant_name;
            const isSelected = activeQuantObj ? (activeQuantObj.variant_id || activeQuantObj.quant_name) === qKey : q.quant_name === selectedQuant;
            return (
              <button
                key={qKey}
                type="button"
                onClick={() => setSelectedQuant(qKey)}
                className={`flex flex-col justify-between rounded-xl border p-5 text-left transition-all focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-red-500 ${
                  isSelected
                    ? 'border-[#DC2626] bg-red-50/70 dark:border-red-500 dark:bg-red-950/30'
                    : 'border-slate-200 bg-white hover:border-slate-300 dark:border-zinc-800 dark:bg-[#111114] dark:hover:border-zinc-600'
                }`}
              >
                <div>
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-syne text-lg font-bold text-slate-950 dark:text-white">{q.quant_name}</span>
                    <div className="flex items-center gap-1.5">
                      {q.quantizer && (
                        <span className="rounded border border-slate-200 bg-slate-100 px-1.5 py-0.5 font-mono-tech text-[10px] text-slate-700 dark:border-zinc-700 dark:bg-zinc-800 dark:text-zinc-300">
                          {q.quantizer}
                        </span>
                      )}
                      {q.is_pareto && (
                        <span className="rounded border border-emerald-200 bg-emerald-50 px-2 py-0.5 font-mono-tech text-[10px] font-bold text-emerald-700 dark:border-emerald-500/40 dark:bg-emerald-500/15 dark:text-emerald-300">
                          PARETO
                        </span>
                      )}
                    </div>
                  </div>
                  <div className="mt-2 flex items-baseline justify-between gap-2">
                    <div className="font-mono-tech text-2xl font-bold text-slate-950 dark:text-white">
                      {q.quality_score}% <span className="text-xs font-normal text-slate-500 dark:text-zinc-400">retención</span>
                    </div>
                    {typeof q.overall_score === 'number' && (
                      <span className="font-mono-tech text-xs font-bold text-red-600 dark:text-red-400">
                        Gen {q.overall_score.toFixed(1)}
                      </span>
                    )}
                  </div>
                  <div className="mt-3 space-y-1 font-mono-tech text-xs text-slate-600 dark:text-zinc-400">
                    <div>✓ {(q.vram_total_8k_mib / 1024).toFixed(2)} GB VRAM 8K</div>
                    <div>✓ {q.tg128_tps} tok/s gen</div>
                    <div>✓ KL-Div {q.kl_divergence !== null ? q.kl_divergence.toFixed(3) : 'N/A'}</div>
                    {typeof q.intelligence_index === 'number' && (
                      <div>✓ Vals Index {q.intelligence_index.toFixed(1)}/100</div>
                    )}
                  </div>
                </div>
                <div className="mt-4 border-t border-slate-200 pt-3 font-mono-tech text-[11px] font-semibold uppercase tracking-wider text-red-600 dark:border-zinc-800 dark:text-red-300">
                  {isSelected ? '● Activo en Configurador' : 'Cargar Preset →'}
                </div>
              </button>
            );
          })}
        </div>
      </div>

      {/* Full Comparison Matrix */}
      <div className="rounded-xl border border-slate-200 bg-white p-5 sm:p-7 dark:border-zinc-800 dark:bg-[#111114]">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 pb-4 dark:border-zinc-800">
          <div>
            <h2 className="font-syne text-lg font-bold text-slate-950 dark:text-white">
              Matriz Completa GGUF ({model.quants.length} variantes)
            </h2>
            <p className="mt-0.5 text-xs text-slate-500 dark:text-zinc-400">
              Haz clic en cualquier fila para sincronizarla con el Configurador Plug &amp; Play.
            </p>
          </div>
          {hasHighVramOnly && (
            <a
              href={SITE_CONFIG.affiliates.runpod.urlTemplate}
              target="_blank"
              rel="noopener noreferrer sponsored"
              className="rounded-lg bg-[#DC2626] px-4 py-2 font-mono-tech text-[11px] font-bold uppercase tracking-wider text-white transition hover:bg-[#b91c1c]"
            >
              Correr en RunPod Cloud ↗
            </a>
          )}
        </div>

        <div className="overflow-x-auto">
          <table className="w-full min-w-[780px] border-collapse text-left text-xs sm:text-sm">
            <thead>
              <tr className="border-b border-slate-200 font-mono-tech text-[10px] uppercase tracking-wider text-slate-500 dark:border-zinc-800 dark:text-zinc-400">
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
            <tbody className="divide-y divide-slate-200 dark:divide-zinc-800">
              {model.quants.map((q) => {
                const qKey = q.variant_id || q.quant_name;
                const isSelected = activeQuantObj ? (activeQuantObj.variant_id || activeQuantObj.quant_name) === qKey : q.quant_name === selectedQuant;
                return (
                  <tr
                    key={qKey}
                    onClick={() => setSelectedQuant(qKey)}
                    className={`cursor-pointer transition ${
                      isSelected ? 'bg-red-50/70 dark:bg-red-950/35' : 'hover:bg-slate-50 dark:hover:bg-zinc-900/50'
                    }`}
                  >
                    <td className="py-3.5 pr-3 font-mono-tech font-bold text-slate-950 dark:text-white">
                      <div className="flex flex-wrap items-center gap-1.5">
                        <span className={isSelected ? 'text-red-600 dark:text-red-300' : 'text-slate-950 dark:text-white'}>
                          {q.quant_name}
                        </span>
                        {q.quantizer && (
                          <span className="rounded border border-slate-200 bg-slate-100 px-1.5 py-0.5 text-[10px] font-normal text-slate-700 dark:border-zinc-700 dark:bg-zinc-800 dark:text-zinc-300">
                            {q.quantizer}
                          </span>
                        )}
                        {q.is_reference && (
                          <span className="rounded border border-slate-300 bg-slate-200 px-1.5 py-0.5 text-[10px] text-slate-900 dark:border-zinc-600 dark:bg-zinc-800 dark:text-white">
                            REF
                          </span>
                        )}
                        {q.is_pareto && !q.is_reference && (
                          <span className="rounded border border-emerald-200 bg-emerald-50 px-1.5 py-0.5 text-[10px] text-emerald-700 dark:border-emerald-500/40 dark:bg-emerald-500/15 dark:text-emerald-300">
                            PARETO
                          </span>
                        )}
                      </div>
                    </td>
                    <td className="px-2.5 py-3.5 font-mono-tech text-slate-600 dark:text-zinc-300">
                      {q.bpw.toFixed(2)} · {q.file_size_gb} GB
                    </td>
                    <td className="px-2.5 py-3.5 font-mono-tech font-bold text-emerald-700 dark:text-emerald-300">
                      {q.quality_score}%
                    </td>
                    <td className="px-2.5 py-3.5 font-mono-tech text-slate-700 dark:text-zinc-200">
                      {q.kl_divergence !== null ? q.kl_divergence.toFixed(3) : 'N/A'}
                    </td>
                    <td className="px-2.5 py-3.5 font-mono-tech text-slate-600 dark:text-zinc-300">
                      {q.ppl_wikitext2 !== null ? q.ppl_wikitext2.toFixed(2) : '—'}{' '}
                      <span className="text-[11px] text-slate-500 dark:text-zinc-500">
                        ({q.ppl_delta_vs_ref !== null ? `${q.ppl_delta_vs_ref >= 0 ? '+' : ''}${q.ppl_delta_vs_ref.toFixed(2)}` : 'N/A'})
                      </span>
                    </td>
                    <td className="px-2.5 py-3.5 font-mono-tech text-slate-950 dark:text-white">
                      <div>
                        {q.pp512_tps.toFixed(0)} / <strong>{q.tg128_tps.toFixed(1)}</strong> t/s
                      </div>
                      {q.avg_eval_tps && q.avg_eval_tps > 0 && q.eval_speculative_mode && q.eval_speculative_mode !== 'none' && (
                        <div className="mt-0.5 text-[10px] text-emerald-700 dark:text-emerald-300">
                          c/MTP ({q.eval_speculative_mode}): {q.avg_eval_tps.toFixed(1)} t/s
                        </div>
                      )}
                    </td>
                    <td className="px-2.5 py-3.5 font-mono-tech text-amber-700 dark:text-amber-300">
                      {(q.vram_total_8k_mib / 1024).toFixed(1)} / {(q.vram_total_32k_mib / 1024).toFixed(1)} GB
                    </td>
                    <td className="pl-2.5 py-3.5 text-right" onClick={(e) => e.stopPropagation()}>
                      <a
                        href={q.aicli_conf_path}
                        download={`${q.file_stem}.conf`}
                        className="inline-block rounded-lg border border-emerald-200 bg-emerald-50 px-3 py-1 font-mono-tech text-[11px] font-bold text-emerald-700 hover:bg-emerald-100 dark:border-emerald-500/40 dark:bg-emerald-500/10 dark:text-emerald-300 dark:hover:bg-emerald-500/20"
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

      {activeQuantObj && <CodeArenaPlayer model={model} quant={activeQuantObj} />}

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
