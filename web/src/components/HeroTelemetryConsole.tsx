import { useMemo } from 'react';
import { resolveLabProfile, resolveQuantProgress, type LabColorProfile, type QuantProgressInfo } from '../lib/labColors';
import type { ModelRecord, QuantEntry } from '../lib/types';
import { useLiveModels } from '../lib/useLiveBenchmarks';

interface Props {
  models?: ModelRecord[];
  initialModels?: ModelRecord[];
}

interface ChangelogItem {
  model: ModelRecord;
  quant: QuantEntry;
  lab: LabColorProfile;
  progress: QuantProgressInfo;
  timestampMs: number;
  dateLabel: string;
}

function formatShortDate(iso: string): string {
  const parsed = Date.parse(iso);
  if (Number.isNaN(parsed)) return iso.slice(0, 10) || 'Reciente';
  try {
    return new Intl.DateTimeFormat('es-ES', {
      day: '2-digit',
      month: 'short',
      hour: '2-digit',
      minute: '2-digit',
    }).format(new Date(parsed));
  } catch {
    return iso.slice(0, 10);
  }
}

export function HeroTelemetryConsole({ models: propModels, initialModels }: Props) {
  const { models, isLive, summary } = useLiveModels(initialModels ?? propModels ?? []);
  const expectedTotal = summary?.expected_tasks_total ?? 27;

  const items = useMemo<ChangelogItem[]>(() => {
    const flattened: ChangelogItem[] = [];
    for (const model of models) {
      const lab = resolveLabProfile(model.creator, model.name, model.hf_base_repo);
      for (const quant of model.quants) {
        const rawDate = quant.measured_at || model.updated_at || '';
        const timestampMs = Date.parse(rawDate) || 0;
        const progress = resolveQuantProgress(model.measurement_source, quant, expectedTotal);
        flattened.push({
          model,
          quant,
          lab,
          progress,
          timestampMs,
          dateLabel: formatShortDate(rawDate),
        });
      }
    }
    return flattened.sort((a, b) => b.timestampMs - a.timestampMs).slice(0, 6);
  }, [models, expectedTotal]);

  const totalQuants = useMemo(
    () => models.reduce((acc, m) => acc + m.quants.length, 0),
    [models],
  );

  return (
    <div className="rounded-xl border border-slate-200 bg-white p-5 dark:border-zinc-800 dark:bg-[#111114]">
      <div className="flex items-center justify-between gap-3 border-b border-slate-200 pb-3.5 dark:border-zinc-800">
        <div>
          <h2 className="font-syne text-base font-bold text-slate-900 dark:text-white">
            Changelog de Benchmarks
          </h2>
          <p className="text-xs text-slate-500 dark:text-zinc-400">
            Últimas evaluaciones verificadas en hardware local y Colab
          </p>
        </div>

        <div className="flex items-center gap-2">
          <span
            className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 font-mono-tech text-[11px] font-medium ${
              isLive
                ? 'border-emerald-200 bg-emerald-50 text-emerald-700 dark:border-emerald-500/30 dark:bg-emerald-500/10 dark:text-emerald-300'
                : 'border-slate-200 bg-slate-50 text-slate-600 dark:border-zinc-700 dark:bg-zinc-900 dark:text-zinc-400'
            }`}
          >
            <span className={`h-1.5 w-1.5 rounded-full ${isLive ? 'bg-emerald-500' : 'bg-slate-400'}`} />
            {isLive ? 'En vivo' : 'Cache'}
          </span>
        </div>
      </div>

      {items.length > 0 ? (
        <div className="mt-3 divide-y divide-slate-100 dark:divide-zinc-800/80">
          {items.map((item) => {
            const intel = item.quant.intelligence_index ?? item.quant.quality_score;
            const overall = item.quant.overall_score ?? item.quant.quality_score;
            const tps =
              item.quant.avg_eval_tps && item.quant.avg_eval_tps > 0
                ? item.quant.avg_eval_tps
                : item.quant.tg128_tps;
            const quantizer = item.quant.quantizer || 'upstream';
            const gpuShort = item.quant.hardware_profile?.gpu_name || item.quant.gpu_measured || 'Local';
            const href = `/models/?slug=${encodeURIComponent(item.model.slug)}&quant=${encodeURIComponent(
              item.quant.variant_id || item.quant.quant_name,
            )}`;

            return (
              <a
                key={`${item.model.slug}::${item.quant.variant_id || item.quant.quant_name}`}
                href={href}
                className="group flex flex-col gap-1.5 py-2.5 transition hover:bg-slate-50/80 sm:px-2 dark:hover:bg-zinc-900/60"
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex flex-wrap items-center gap-2">
                    <span
                      className="h-2.5 w-2.5 shrink-0 rounded-sm"
                      style={{ backgroundColor: item.progress.isPartial ? item.lab.lightHex : item.lab.hex }}
                      title={item.lab.label}
                    />
                    <span className="font-mono-tech text-[11px] text-slate-400 dark:text-zinc-500">
                      {item.dateLabel}
                    </span>
                    <span className="text-sm font-semibold text-slate-900 group-hover:text-red-600 dark:text-white dark:group-hover:text-red-400">
                      {item.model.name}
                    </span>
                    <span className="rounded-md border border-slate-200 bg-slate-100 px-1.5 py-0.5 font-mono-tech text-[10px] font-semibold text-slate-700 dark:border-zinc-700 dark:bg-zinc-800 dark:text-zinc-200">
                      {item.quant.quant_name}
                    </span>
                    <span className="font-mono-tech text-[10px] text-slate-500 dark:text-zinc-400">
                      {quantizer}
                    </span>
                    {item.progress.isPartial && (
                      <span
                        title="Benchmark parcial: aún no ha terminado todas las pruebas"
                        className="rounded border border-amber-300 bg-amber-50 px-1.5 py-0.2 font-mono-tech text-[9px] font-semibold uppercase text-amber-800 dark:border-amber-500/40 dark:bg-amber-500/15 dark:text-amber-300"
                      >
                        Parcial {item.progress.completed}/{item.progress.total}
                      </span>
                    )}
                  </div>
                  <span className="font-mono-tech text-[11px] text-slate-400 group-hover:text-red-600 dark:text-zinc-500 dark:group-hover:text-red-400">
                    Análisis →
                  </span>
                </div>

                <div className="flex flex-wrap items-center gap-x-4 gap-y-1 font-mono-tech text-[11px] text-slate-600 dark:text-zinc-400">
                  <span>
                    Vals Index:{' '}
                    <strong className="text-slate-900 dark:text-white">{intel.toFixed(1)}</strong>
                  </span>
                  <span>
                    General:{' '}
                    <strong className="text-red-600 dark:text-red-400">{overall.toFixed(1)}/100</strong>
                  </span>
                  <span>
                    Vel:{' '}
                    <strong className="text-emerald-700 dark:text-emerald-400">{tps.toFixed(1)} tok/s</strong>
                  </span>
                  <span className="truncate text-slate-500 dark:text-zinc-500">{gpuShort}</span>
                </div>
              </a>
            );
          })}
        </div>
      ) : (
        <div className="mt-4 rounded-lg border border-dashed border-slate-200 bg-slate-50 p-5 text-xs text-slate-600 dark:border-zinc-800 dark:bg-zinc-900/50 dark:text-zinc-400">
          <div className="font-semibold text-slate-900 dark:text-white">
            Historial listo para tu primera ejecución
          </div>
          <p className="mt-1 leading-relaxed">
            Ejecuta el runner en Google Colab o desde <code className="text-red-600 dark:text-red-400">ai-cli</code> para registrar resultados aquí automáticamente en tiempo real.
          </p>
        </div>
      )}

      <div className="mt-3.5 flex flex-wrap items-center justify-between gap-2 border-t border-slate-200 pt-3 font-mono-tech text-[11px] text-slate-500 dark:border-zinc-800 dark:text-zinc-400">
        <span>
          {models.length} modelos · {totalQuants} evaluaciones · Techo ≤ 32 GB
        </span>
        <a
          href="/intelligence/"
          className="font-semibold text-red-600 hover:text-red-700 dark:text-red-400 dark:hover:text-white"
        >
          Ver gráficas completas →
        </a>
      </div>
    </div>
  );
}
