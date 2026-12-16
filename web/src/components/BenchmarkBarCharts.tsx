import { useMemo, useState } from 'react';
import {
  resolveLabProfile,
  resolveQuantProgress,
  type LabColorProfile,
  type QuantProgressInfo,
} from '../lib/labColors';
import type { ModelRecord, QuantEntry } from '../lib/types';
import { useLiveModels } from '../lib/useLiveBenchmarks';

interface Props {
  initialModels: ModelRecord[];
  compact?: boolean;
}

interface ChartRow {
  key: string;
  model: ModelRecord;
  quant: QuantEntry;
  lab: LabColorProfile;
  progress: QuantProgressInfo;
  displayLabel: string;
  subLabel: string;
  href: string;
  intelligence: number;
  overall: number;
  quality: number;
  tg128: number;
  evalTps: number;
  vram8kGb: number;
  totalDurationS: number;
  avgTaskDurationS: number;
  taskCount: number;
  costTotalUsd: number;
  costInputUsd: number;
  costThinkingUsd: number;
  costAnswerUsd: number;
  tokensInput: number;
  tokensThinking: number;
  tokensAnswer: number;
  tokensTotal: number;
  domainScores: Record<string, number>;
  vendingNetWorth: number | null;
  vendingRoi: number | null;
}

const DOMAIN_META: Array<{ key: string; label: string; shortLabel: string; weight: string }> = [
  { key: 'code', label: 'Código & App Arena', shortLabel: 'Código', weight: '22%' },
  { key: 'math', label: 'Matemáticas Aplicadas', shortLabel: 'Matemáticas', weight: '16%' },
  { key: 'reasoning', label: 'Razonamiento Lógico', shortLabel: 'Razonamiento', weight: '16%' },
  { key: 'commerce', label: 'Sim. Capital ($500→$)', shortLabel: 'Capital Sim', weight: '14%' },
  { key: 'writing', label: 'Redacción IFEval', shortLabel: 'Redacción', weight: '12%' },
  { key: 'knowledge', label: 'Conocimiento & Sistemas', shortLabel: 'Conocimiento', weight: '10%' },
  { key: 'agentic', label: 'Agéntico & JSON', shortLabel: 'Agéntico', weight: '10%' },
];

function formatCompactTokens(n: number): string {
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(2)}M`;
  if (n >= 1_000) return `${(n / 1_000).toFixed(1)}k`;
  return String(Math.round(n));
}

function formatDurationShort(sec: number): string {
  if (!sec || sec <= 0) return '0s';
  if (sec >= 60) {
    const mins = Math.floor(sec / 60);
    const rem = Math.round(sec % 60);
    return `${mins}m ${rem}s`;
  }
  return `${sec.toFixed(1)}s`;
}

function formatUsd(val: number): string {
  if (!val || val <= 0) return '$0.000';
  if (val < 0.01) return `$${val.toFixed(4)}`;
  return `$${val.toFixed(3)}`;
}

function PartialBadge({ progress }: { progress: QuantProgressInfo }) {
  if (!progress.isPartial) return null;
  return (
    <span
      title={`Benchmark parcial: ${progress.completed} de ${progress.total} pruebas completadas. Aún no ha terminado todas las evaluaciones.`}
      className="ml-1.5 inline-flex items-center rounded border border-amber-300 bg-amber-50 px-1.5 py-0.2 font-mono-tech text-[9px] font-semibold uppercase tracking-wide text-amber-800 dark:border-amber-500/40 dark:bg-amber-500/15 dark:text-amber-300"
    >
      Parcial {progress.completed}/{progress.total}
    </span>
  );
}

export function BenchmarkBarCharts({ initialModels, compact = false }: Props) {
  const { models, summary } = useLiveModels(initialModels);
  const [scope, setScope] = useState<'all_quants' | 'best_per_model'>('all_quants');
  const [overviewMetric, setOverviewMetric] = useState<'intelligence' | 'overall'>('intelligence');
  const [domainView, setDomainView] = useState<'grid' | string>('grid');

  const expectedTotal = summary?.expected_tasks_total ?? 27;

  const rows = useMemo<ChartRow[]>(() => {
    const out: ChartRow[] = [];

    for (const model of models) {
      const lab = resolveLabProfile(model.creator, model.name, model.hf_base_repo);
      const targetQuants =
        scope === 'best_per_model'
          ? [
              model.quants.reduce((best, q) => {
                const bScore = best.intelligence_index ?? best.overall_score ?? best.quality_score;
                const qScore = q.intelligence_index ?? q.overall_score ?? q.quality_score;
                return qScore > bScore ? q : best;
              }, model.quants[0]),
            ].filter(Boolean)
          : model.quants;

      for (const quant of targetQuants) {
        const vid = quant.variant_id || quant.quant_name;
        const qzr = quant.quantizer && quant.quantizer !== 'upstream' ? ` · ${quant.quantizer}` : '';
        const progress = resolveQuantProgress(model.measurement_source, quant, expectedTotal);
        const intelligence = quant.intelligence_index ?? quant.quality_score;
        const overall = quant.overall_score ?? quant.quality_score;
        const taskCount = Math.max(1, progress.completed || quant.eval_tasks_detail?.length || expectedTotal);
        const totalDur = Math.max(0, quant.total_eval_duration_s || 0);
        const avgTaskDur = totalDur > 0 ? totalDur / taskCount : 0;

        const tIn = Math.max(0, quant.total_input_tokens || 0);
        const tOut = Math.max(0, quant.total_output_tokens || 0);
        const tThink = Math.min(tOut, Math.max(0, quant.total_reasoning_tokens || 0));
        const tAns = Math.max(0, tOut - tThink);

        const cIn = (tIn * 1.0) / 1_000_000;
        const cThink = (tThink * 5.0) / 1_000_000;
        const cAns = (tAns * 5.0) / 1_000_000;
        const cSum = cIn + cThink + cAns;
        const cTotal = quant.simulated_cost_usd_1_5 && quant.simulated_cost_usd_1_5 > 0 ? quant.simulated_cost_usd_1_5 : cSum;

        out.push({
          key: `${model.slug}::${vid}`,
          model,
          quant,
          lab,
          progress,
          displayLabel: `${model.name}`,
          subLabel: `${quant.quant_name}${qzr}`,
          href: `/models/?slug=${encodeURIComponent(model.slug)}&quant=${encodeURIComponent(vid)}`,
          intelligence,
          overall,
          quality: quant.quality_score,
          tg128: quant.tg128_tps || 0,
          evalTps: quant.avg_eval_tps && quant.avg_eval_tps > 0 ? quant.avg_eval_tps : quant.tg128_tps || 0,
          vram8kGb: Number((quant.vram_total_8k_mib / 1024).toFixed(2)),
          totalDurationS: totalDur,
          avgTaskDurationS: avgTaskDur,
          taskCount,
          costTotalUsd: cTotal,
          costInputUsd: cIn,
          costThinkingUsd: cThink,
          costAnswerUsd: cAns,
          tokensInput: tIn,
          tokensThinking: tThink,
          tokensAnswer: tAns,
          tokensTotal: tIn + tOut,
          domainScores: quant.domain_scores || {},
          vendingNetWorth: quant.vending_net_worth_usd ?? null,
          vendingRoi: quant.vending_roi_pct ?? null,
        });
      }
    }

    return out;
  }, [models, scope, expectedTotal]);

  const activeLabs = useMemo(() => {
    const byId = new Map<string, LabColorProfile>();
    for (const r of rows) {
      if (!byId.has(r.lab.id)) byId.set(r.lab.id, r.lab);
    }
    return Array.from(byId.values());
  }, [rows]);

  const partialRows = useMemo(() => rows.filter((r) => r.progress.isPartial), [rows]);

  const sortedByScore = useMemo(() => {
    return [...rows].sort((a, b) => {
      const av = overviewMetric === 'intelligence' ? a.intelligence : a.overall;
      const bv = overviewMetric === 'intelligence' ? b.intelligence : b.overall;
      return bv - av;
    });
  }, [rows, overviewMetric]);

  const sortedByTime = useMemo(() => {
    return [...rows].sort((a, b) => {
      const av = a.avgTaskDurationS > 0 ? a.avgTaskDurationS : 999999;
      const bv = b.avgTaskDurationS > 0 ? b.avgTaskDurationS : 999999;
      return av - bv;
    });
  }, [rows]);

  const sortedByCost = useMemo(() => {
    return [...rows].sort((a, b) => {
      const av = a.costTotalUsd > 0 ? a.costTotalUsd : 999999;
      const bv = b.costTotalUsd > 0 ? b.costTotalUsd : 999999;
      return av - bv;
    });
  }, [rows]);

  const sortedBySpeed = useMemo(
    () => [...rows].sort((a, b) => Math.max(b.evalTps, b.tg128) - Math.max(a.evalTps, a.tg128)),
    [rows],
  );

  const sortedByVram = useMemo(
    () => [...rows].sort((a, b) => a.vram8kGb - b.vram8kGb),
    [rows],
  );

  const sortedByTokens = useMemo(
    () => [...rows].sort((a, b) => b.tokensTotal - a.tokensTotal),
    [rows],
  );

  const maxTaskDur = Math.max(1, ...rows.map((r) => r.avgTaskDurationS));
  const maxCost = Math.max(0.0001, ...rows.map((r) => r.costTotalUsd));
  const maxSpeed = Math.max(1, ...rows.map((r) => Math.max(r.evalTps, r.tg128)));
  const maxVram = Math.max(8, ...rows.map((r) => r.vram8kGb));
  const maxTokens = Math.max(1, ...rows.map((r) => r.tokensTotal));

  const visibleDomains = domainView === 'grid' ? DOMAIN_META : DOMAIN_META.filter((d) => d.key === domainView);

  if (rows.length === 0) {
    return (
      <section className="chamfer-card-frame">
        <div className="chamfer-card-inner p-6">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="font-syne text-xl font-bold text-slate-950 dark:text-white">
              Comparativas Visuales de Benchmarks
            </h2>
            <p className="mt-1 text-xs text-slate-600 dark:text-zinc-400">
              Aquí aparecerán las barras horizontales por laboratorio de Inteligencia, Tiempo por Prueba, Costo Simulado ($1/$5), las 7 áreas Vals y velocidad/tokens cuando publiques tu primer modelo.
            </p>
          </div>
          <a
            href="/methodology/"
            className="chamfer-btn bg-slate-200/85 px-4 py-2 text-xs font-medium text-slate-800 transition hover:bg-slate-300 dark:bg-zinc-800 dark:text-zinc-200 dark:hover:bg-zinc-700"
          >
            Ver Metodología →
          </a>
        </div>
        </div>
      </section>
    );
  }

  return (
    <section className="space-y-6" aria-label="Gráficas comparativas de benchmarks">
      {/* Header + Scope Switcher */}
      <div className="flex flex-col gap-4 border-b border-slate-200 pb-4 sm:flex-row sm:items-end sm:justify-between dark:border-zinc-800">
        <div>
          <h2 className="font-syne text-2xl font-bold tracking-tight text-slate-950 sm:text-3xl dark:text-white">
            Análisis Comparativo por Laboratorio
          </h2>
          <p className="mt-1 text-sm text-slate-600 dark:text-zinc-400">
            Cada color identifica al laboratorio creador del modelo. Comparativa de inteligencia (Vals Index), latencia, costo API ($1/$5), velocidad CUDA y VRAM.
          </p>
        </div>

        <div className="inline-flex flex-wrap gap-1.5">
          <button
            type="button"
            onClick={() => setScope('all_quants')}
            className={`chamfer-pill px-3.5 py-1.5 text-xs font-medium transition ${
              scope === 'all_quants'
                ? 'bg-[#DC2626] text-white'
                : 'bg-slate-100 text-slate-700 hover:bg-slate-200 hover:text-slate-950 dark:bg-zinc-800 dark:text-zinc-300 dark:hover:bg-zinc-700 dark:hover:text-white'
            }`}
          >
            Todos los benchmarks ({rows.length})
          </button>
          <button
            type="button"
            onClick={() => setScope('best_per_model')}
            className={`chamfer-pill px-3.5 py-1.5 text-xs font-medium transition ${
              scope === 'best_per_model'
                ? 'bg-[#DC2626] text-white'
                : 'bg-slate-100 text-slate-700 hover:bg-slate-200 hover:text-slate-950 dark:bg-zinc-800 dark:text-zinc-300 dark:hover:bg-zinc-700 dark:hover:text-white'
            }`}
          >
            Mejor por modelo ({models.length})
          </button>
        </div>
      </div>

      {/* Lab Color Legend + Partial Benchmark Hint */}
      <div className="space-y-3">
        <div className="chamfer-panel-frame">
          <div className="chamfer-panel-inner flex flex-wrap items-center justify-between gap-3 !bg-white px-4 py-3 dark:!bg-[#111114]">
          <div className="flex flex-wrap items-center gap-x-4 gap-y-2 text-xs">
            <span className="font-mono-tech text-[10px] font-semibold uppercase tracking-wider text-slate-500 dark:text-zinc-400">
              Laboratorios:
            </span>
            {activeLabs.map((lab) => (
              <span key={lab.id} className="inline-flex items-center gap-1.5 font-medium text-slate-700 dark:text-zinc-200">
                <span className="h-2.5 w-2.5 rounded-sm" style={{ backgroundColor: lab.hex }} />
                {lab.label}
              </span>
            ))}
          </div>

          <div className="inline-flex items-center gap-2 font-mono-tech text-[11px] text-slate-600 dark:text-zinc-400">
            <span className="inline-block h-2.5 w-6 rounded-sm border border-dashed border-slate-500 bg-slate-300/60 dark:border-zinc-400 dark:bg-zinc-600/40" />
            <span>Tono claro = Benchmark parcial (aún en progreso)</span>
          </div>
          </div>
        </div>

        {partialRows.length > 0 && (
          <div className="chamfer-panel-frame !bg-amber-300 dark:!bg-amber-500/45">
            <div
              role="note"
              className="chamfer-panel-inner flex flex-wrap items-center gap-2 !bg-amber-50/90 px-4 py-2.5 text-xs text-amber-900 dark:!bg-amber-950/30 dark:text-amber-200"
            >
              <span className="inline-block h-2.5 w-2.5 rounded-full bg-amber-500" />
              <span>
                <strong>Benchmarks parciales ({partialRows.length}):</strong> Los modelos mostrados con{' '}
                <strong>barras en color más claro y borde discontinuo</strong> aún no han terminado todas las pruebas ({expectedTotal} tareas). Sus métricas pueden cambiar al completar la evaluación.
              </span>
            </div>
          </div>
        )}
      </div>

      {/* GROUP A: Overview 3-Up Cards (Intelligence / Time per Task / Cost per Run) */}
      <div className="grid gap-5 lg:grid-cols-3">
        {/* Card 1: Intelligence / Puntaje General */}
        <div className="chamfer-card-frame">
          <div className="chamfer-card-inner h-full p-5">
          <div className="flex items-start justify-between gap-2 border-b border-slate-100 pb-3 dark:border-zinc-800">
            <div>
              <h3 className="font-syne text-base font-bold text-slate-950 dark:text-white">
                {overviewMetric === 'intelligence' ? 'Vals Local Index' : 'Puntaje General'}
              </h3>
              <p className="text-[11px] text-slate-500 dark:text-zinc-400">
                Índice ponderado en 7 dominios · Mayor es mejor
              </p>
            </div>
            <div className="inline-flex gap-1 text-[11px]">
              <button
                type="button"
                onClick={() => setOverviewMetric('intelligence')}
                className={`chamfer-pill px-2.5 py-0.5 font-medium transition ${
                  overviewMetric === 'intelligence'
                    ? 'bg-slate-900 text-white dark:bg-white dark:text-slate-950'
                    : 'bg-slate-100 text-slate-600 hover:bg-slate-200 dark:bg-zinc-800 dark:text-zinc-400 dark:hover:bg-zinc-700'
                }`}
              >
                Vals
              </button>
              <button
                type="button"
                onClick={() => setOverviewMetric('overall')}
                className={`chamfer-pill px-2.5 py-0.5 font-medium transition ${
                  overviewMetric === 'overall'
                    ? 'bg-slate-900 text-white dark:bg-white dark:text-slate-950'
                    : 'bg-slate-100 text-slate-600 hover:bg-slate-200 dark:bg-zinc-800 dark:text-zinc-400 dark:hover:bg-zinc-700'
                }`}
              >
                General
              </button>
            </div>
          </div>

          <div className="mt-4 space-y-3">
            {sortedByScore.map((r, i) => {
              const val = overviewMetric === 'intelligence' ? r.intelligence : r.overall;
              const widthPct = Math.max(3, Math.min(100, val));
              const isP = r.progress.isPartial;
              return (
                <a
                  key={r.key}
                  href={r.href}
                  title={
                    isP
                      ? `Benchmark parcial (${r.progress.completed}/${r.progress.total} pruebas): aún no ha finalizado`
                      : `${r.lab.label} · Completado (${r.progress.completed}/${r.progress.total})`
                  }
                  className="group block"
                >
                  <div className="flex items-baseline justify-between gap-2 text-xs">
                    <span className="flex min-w-0 items-center truncate font-medium text-slate-800 group-hover:text-red-600 dark:text-zinc-200 dark:group-hover:text-red-400">
                      <span
                        className="mr-1.5 inline-block h-2 w-2 shrink-0 rounded-full"
                        style={{ backgroundColor: isP ? r.lab.lightHex : r.lab.hex }}
                      />
                      <span className="mr-1 font-mono-tech text-[10px] text-slate-400 dark:text-zinc-500">
                        {i + 1}.
                      </span>
                      <span className="truncate">{r.displayLabel}</span>
                      <span className="ml-1 shrink-0 font-mono-tech text-[10px] text-slate-500 dark:text-zinc-400">
                        ({r.subLabel})
                      </span>
                      <PartialBadge progress={r.progress} />
                    </span>
                    <span
                      className={`shrink-0 font-mono-tech text-xs font-bold ${
                        isP ? 'text-slate-500 dark:text-zinc-400' : 'text-slate-950 dark:text-white'
                      }`}
                    >
                      {val.toFixed(1)}
                    </span>
                  </div>
                  <div className="mt-1 h-2.5 w-full overflow-hidden rounded-full bg-slate-100 dark:bg-zinc-800">
                    <div
                      className="h-full rounded-full"
                      style={{
                        width: `${widthPct}%`,
                        backgroundColor: isP ? r.lab.lightHex : r.lab.hex,
                        border: isP ? `1px dashed ${r.lab.hex}` : undefined,
                      }}
                    />
                  </div>
                </a>
              );
            })}
          </div>
          </div>
        </div>

        {/* Card 2: Time per Task (Lower is better) */}
        <div className="chamfer-card-frame">
          <div className="chamfer-card-inner h-full p-5">
          <div className="border-b border-slate-100 pb-3 dark:border-zinc-800">
            <h3 className="font-syne text-base font-bold text-slate-950 dark:text-white">
              Tiempo por Prueba
            </h3>
            <p className="text-[11px] text-slate-500 dark:text-zinc-400">
              Latencia media por tarea ({expectedTotal} pruebas) · Menor es mejor
            </p>
          </div>

          <div className="mt-4 space-y-3">
            {sortedByTime.map((r, i) => {
              const hasTime = r.avgTaskDurationS > 0;
              const widthPct = hasTime ? Math.max(4, (r.avgTaskDurationS / maxTaskDur) * 100) : 0;
              const isP = r.progress.isPartial;
              return (
                <a
                  key={r.key}
                  href={r.href}
                  title={isP ? `Parcial (${r.progress.completed}/${r.progress.total} pruebas)` : r.lab.label}
                  className="group block"
                >
                  <div className="flex items-baseline justify-between gap-2 text-xs">
                    <span className="flex min-w-0 items-center truncate font-medium text-slate-800 group-hover:text-red-600 dark:text-zinc-200 dark:group-hover:text-red-400">
                      <span
                        className="mr-1.5 inline-block h-2 w-2 shrink-0 rounded-full"
                        style={{ backgroundColor: isP ? r.lab.lightHex : r.lab.hex }}
                      />
                      <span className="mr-1 font-mono-tech text-[10px] text-slate-400 dark:text-zinc-500">
                        {i + 1}.
                      </span>
                      <span className="truncate">{r.displayLabel}</span>
                      <span className="ml-1 shrink-0 font-mono-tech text-[10px] text-slate-500 dark:text-zinc-400">
                        ({r.subLabel})
                      </span>
                      <PartialBadge progress={r.progress} />
                    </span>
                    <span
                      className={`shrink-0 font-mono-tech text-xs font-bold ${
                        isP ? 'text-slate-500 dark:text-zinc-400' : 'text-slate-950 dark:text-white'
                      }`}
                    >
                      {hasTime ? `${r.avgTaskDurationS.toFixed(1)}s` : 'N/A'}
                      {r.totalDurationS > 0 && (
                        <span className="ml-1 text-[10px] font-normal text-slate-400 dark:text-zinc-500">
                          ({formatDurationShort(r.totalDurationS)})
                        </span>
                      )}
                    </span>
                  </div>
                  <div className="mt-1 h-2.5 w-full overflow-hidden rounded-full bg-slate-100 dark:bg-zinc-800">
                    <div
                      className="h-full rounded-full"
                      style={{
                        width: `${widthPct}%`,
                        backgroundColor: isP ? r.lab.lightHex : r.lab.hex,
                        border: isP ? `1px dashed ${r.lab.hex}` : undefined,
                      }}
                    />
                  </div>
                </a>
              );
            })}
          </div>
          </div>
        </div>

        {/* Card 3: Cost per Evaluation (Segmented In/Think/Out, Lower is better) */}
        <div className="chamfer-card-frame">
          <div className="chamfer-card-inner h-full p-5">
          <div className="border-b border-slate-100 pb-3 dark:border-zinc-800">
            <h3 className="font-syne text-base font-bold text-slate-950 dark:text-white">
              Costo Simulado ($1/$5)
            </h3>
            <p className="text-[11px] text-slate-500 dark:text-zinc-400">
              USD equivalente acumulado · Menor es mejor
            </p>
            <div className="mt-2 flex flex-wrap gap-3 text-[10px] font-medium text-slate-600 dark:text-zinc-400">
              <span className="inline-flex items-center gap-1">
                <span className="h-2 w-2 rounded-sm bg-slate-400" /> Input
              </span>
              <span className="inline-flex items-center gap-1">
                <span className="h-2 w-2 rounded-sm bg-indigo-600" /> Thinking
              </span>
              <span className="inline-flex items-center gap-1">
                <span className="h-2 w-2 rounded-sm bg-[#DC2626]" /> Output
              </span>
            </div>
          </div>

          <div className="mt-3.5 space-y-3">
            {sortedByCost.map((r, i) => {
              const total = r.costTotalUsd;
              const sumComp = r.costInputUsd + r.costThinkingUsd + r.costAnswerUsd;
              const scaleDenom = maxCost > 0 ? maxCost : 1;
              const totalWidthPct = total > 0 ? Math.max(4, (total / scaleDenom) * 100) : 0;
              const inShare = sumComp > 0 ? (r.costInputUsd / sumComp) * 100 : 20;
              const thinkShare = sumComp > 0 ? (r.costThinkingUsd / sumComp) * 100 : 0;
              const ansShare = Math.max(0, 100 - inShare - thinkShare);
              const isP = r.progress.isPartial;

              return (
                <a
                  key={r.key}
                  href={r.href}
                  title={isP ? `Parcial (${r.progress.completed}/${r.progress.total} pruebas)` : r.lab.label}
                  className="group block"
                >
                  <div className="flex items-baseline justify-between gap-2 text-xs">
                    <span className="flex min-w-0 items-center truncate font-medium text-slate-800 group-hover:text-red-600 dark:text-zinc-200 dark:group-hover:text-red-400">
                      <span
                        className="mr-1.5 inline-block h-2 w-2 shrink-0 rounded-full"
                        style={{ backgroundColor: isP ? r.lab.lightHex : r.lab.hex }}
                      />
                      <span className="mr-1 font-mono-tech text-[10px] text-slate-400 dark:text-zinc-500">
                        {i + 1}.
                      </span>
                      <span className="truncate">{r.displayLabel}</span>
                      <span className="ml-1 shrink-0 font-mono-tech text-[10px] text-slate-500 dark:text-zinc-400">
                        ({r.subLabel})
                      </span>
                      <PartialBadge progress={r.progress} />
                    </span>
                    <span
                      className={`shrink-0 font-mono-tech text-xs font-bold ${
                        isP ? 'text-slate-500 dark:text-zinc-400' : 'text-slate-950 dark:text-white'
                      }`}
                    >
                      {formatUsd(total)}
                    </span>
                  </div>
                  <div className="mt-1 h-2.5 w-full overflow-hidden rounded-full bg-slate-100 dark:bg-zinc-800">
                    <div
                      className={`flex h-full overflow-hidden rounded-full ${isP ? 'opacity-45' : ''}`}
                      style={{
                        width: `${totalWidthPct}%`,
                        border: isP ? '1px dashed #64748b' : undefined,
                      }}
                    >
                      <div className="h-full bg-slate-400" style={{ width: `${inShare}%` }} />
                      <div className="h-full bg-indigo-600" style={{ width: `${thinkShare}%` }} />
                      <div className="h-full bg-[#DC2626]" style={{ width: `${ansShare}%` }} />
                    </div>
                  </div>
                </a>
              );
            })}
          </div>
          </div>
        </div>
      </div>

      {/* GROUP B: Per-Category Domain Bar Charts (7 Vals Domains) */}
      <div className="chamfer-card-frame">
        <div className="chamfer-card-inner p-5 sm:p-6">
        <div className="flex flex-col gap-3 border-b border-slate-200 pb-4 sm:flex-row sm:items-center sm:justify-between dark:border-zinc-800">
          <div>
            <h3 className="font-syne text-lg font-bold text-slate-950 dark:text-white">
              Desglose por Área · Vals Local Index (0–100%)
            </h3>
            <p className="text-xs text-slate-500 dark:text-zinc-400">
              Barras coloreadas por laboratorio. Las áreas aún no completadas muestran tono claro hasta terminar las {expectedTotal} pruebas.
            </p>
          </div>

          <div className="flex flex-wrap gap-1.5">
            <button
              type="button"
              onClick={() => setDomainView('grid')}
              className={`chamfer-pill px-3 py-1 text-xs font-medium transition ${
                domainView === 'grid'
                  ? 'bg-[#DC2626] text-white'
                  : 'bg-slate-100 text-slate-700 hover:bg-slate-200 dark:bg-zinc-800 dark:text-zinc-300 dark:hover:bg-zinc-700'
              }`}
            >
              Las 7 áreas
            </button>
            {DOMAIN_META.map((dom) => (
              <button
                key={dom.key}
                type="button"
                onClick={() => setDomainView(dom.key)}
                className={`chamfer-pill px-3 py-1 text-xs font-medium transition ${
                  domainView === dom.key
                    ? 'bg-[#DC2626] text-white'
                    : 'bg-slate-100 text-slate-700 hover:bg-slate-200 dark:bg-zinc-800 dark:text-zinc-300 dark:hover:bg-zinc-700'
                }`}
              >
                {dom.shortLabel}
              </button>
            ))}
          </div>
        </div>

        <div
          className={`mt-5 grid gap-5 ${
            domainView === 'grid'
              ? compact
                ? 'md:grid-cols-2 lg:grid-cols-3'
                : 'md:grid-cols-2 xl:grid-cols-3'
              : 'grid-cols-1'
          }`}
        >
          {visibleDomains.map((dom) => {
            const ranked = [...rows].sort(
              (a, b) => (b.domainScores[dom.key] ?? -1) - (a.domainScores[dom.key] ?? -1),
            );
            return (
              <div key={dom.key} className="chamfer-panel-frame">
                <div className="chamfer-panel-inner h-full p-4">
                <div className="flex items-center justify-between gap-2 border-b border-slate-200 pb-2.5 dark:border-zinc-800">
                  <span className="font-syne text-sm font-bold text-slate-900 dark:text-white">
                    {dom.label}
                  </span>
                  <span className="rounded border border-slate-200 bg-white px-2 py-0.5 font-mono-tech text-[10px] font-semibold text-slate-600 dark:border-zinc-700 dark:bg-zinc-900 dark:text-zinc-400">
                    Peso {dom.weight}
                  </span>
                </div>

                <div className="mt-3 space-y-2.5">
                  {ranked.map((r) => {
                    const val = r.domainScores[dom.key];
                    const hasVal = val !== undefined && val !== null;
                    const num = hasVal ? Math.max(0, Math.min(100, val)) : 0;
                    const isP = r.progress.isPartial;
                    return (
                      <a
                        key={`${dom.key}-${r.key}`}
                        href={r.href}
                        title={isP ? `Parcial (${r.progress.completed}/${r.progress.total})` : r.lab.label}
                        className="group block"
                      >
                        <div className="flex items-baseline justify-between gap-2 text-xs">
                          <span className="flex min-w-0 items-center truncate text-slate-700 group-hover:text-red-600 dark:text-zinc-300 dark:group-hover:text-red-400">
                            <span
                              className="mr-1.5 inline-block h-2 w-2 shrink-0 rounded-full"
                              style={{ backgroundColor: isP ? r.lab.lightHex : r.lab.hex }}
                            />
                            <span className="truncate">{r.displayLabel}</span>
                            <span className="ml-1 shrink-0 font-mono-tech text-[10px] text-slate-500 dark:text-zinc-500">
                              {r.subLabel}
                            </span>
                            <PartialBadge progress={r.progress} />
                          </span>
                          <span
                            className={`shrink-0 font-mono-tech text-xs font-bold ${
                              isP ? 'text-slate-500 dark:text-zinc-400' : 'text-slate-900 dark:text-white'
                            }`}
                          >
                            {hasVal ? `${num.toFixed(1)}%` : '—'}
                            {dom.key === 'commerce' && r.vendingNetWorth !== null && (
                              <span className="ml-1 text-[10px] font-normal text-emerald-700 dark:text-emerald-400">
                                (${r.vendingNetWorth.toFixed(0)})
                              </span>
                            )}
                          </span>
                        </div>
                        <div className="mt-1 h-2 w-full overflow-hidden rounded-full bg-slate-200 dark:bg-zinc-800">
                          <div
                            className="h-full rounded-full"
                            style={{
                              width: `${hasVal ? Math.max(2, num) : 0}%`,
                              backgroundColor: isP ? r.lab.lightHex : r.lab.hex,
                              border: isP && hasVal ? `1px dashed ${r.lab.hex}` : undefined,
                            }}
                          />
                        </div>
                      </a>
                    );
                  })}
                </div>
                </div>
              </div>
            );
          })}
        </div>
        </div>
      </div>

      {/* GROUP C: Hardware & Token Telemetry Bar Charts (Speed sin/con MTP, VRAM 8K, Stacked Tokens) */}
      <div className="grid gap-5 lg:grid-cols-3">
        {/* C1: Generation Speed sin MTP vs con MTP */}
        <div className="chamfer-card-frame">
          <div className="chamfer-card-inner h-full p-5">
          <div className="border-b border-slate-100 pb-3 dark:border-zinc-800">
            <h3 className="font-syne text-base font-bold text-slate-950 dark:text-white">
              Velocidad Local (tok/s)
            </h3>
            <p className="text-[11px] text-slate-500 dark:text-zinc-400">
              Barra superior: sin MTP (<code className="font-mono-tech">tg128</code>) · Barra inferior: con MTP / Eval
            </p>
          </div>

          <div className="mt-3.5 space-y-3">
            {sortedBySpeed.map((r) => {
              const tgW = Math.max(3, (r.tg128 / maxSpeed) * 100);
              const evW = Math.max(3, (r.evalTps / maxSpeed) * 100);
              const isP = r.progress.isPartial;
              return (
                <a key={`spd-${r.key}`} href={r.href} className="group block">
                  <div className="flex items-baseline justify-between gap-2 text-xs">
                    <span className="flex min-w-0 items-center truncate font-medium text-slate-800 group-hover:text-red-600 dark:text-zinc-200 dark:group-hover:text-red-400">
                      <span
                        className="mr-1.5 inline-block h-2 w-2 shrink-0 rounded-full"
                        style={{ backgroundColor: isP ? r.lab.lightHex : r.lab.hex }}
                      />
                      <span className="truncate">{r.displayLabel}</span>
                      <span className="ml-1 shrink-0 font-mono-tech text-[10px] text-slate-500 dark:text-zinc-400">
                        ({r.subLabel})
                      </span>
                      <PartialBadge progress={r.progress} />
                    </span>
                    <span className="shrink-0 font-mono-tech text-[11px] font-bold text-slate-900 dark:text-white">
                      {r.tg128.toFixed(0)} / <span className="text-emerald-700 dark:text-emerald-400">{r.evalTps.toFixed(0)} t/s</span>
                    </span>
                  </div>
                  <div className="mt-1 space-y-1">
                    <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-100 dark:bg-zinc-800">
                      <div className="h-full rounded-full bg-slate-400 dark:bg-zinc-500" style={{ width: `${tgW}%` }} />
                    </div>
                    <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-100 dark:bg-zinc-800">
                      <div
                        className="h-full rounded-full"
                        style={{
                          width: `${evW}%`,
                          backgroundColor: isP ? r.lab.lightHex : r.lab.hex,
                          border: isP ? `1px dashed ${r.lab.hex}` : undefined,
                        }}
                      />
                    </div>
                  </div>
                </a>
              );
            })}
          </div>
          </div>
        </div>

        {/* C2: Real 8K VRAM Consumption */}
        <div className="chamfer-card-frame">
          <div className="chamfer-card-inner h-full p-5">
          <div className="border-b border-slate-100 pb-3 dark:border-zinc-800">
            <h3 className="font-syne text-base font-bold text-slate-950 dark:text-white">
              VRAM Real en 8K (GB)
            </h3>
            <p className="text-[11px] text-slate-500 dark:text-zinc-400">
              Pesos GGUF + caché KV q8_0 + buffers de cómputo (techo 32 GB)
            </p>
          </div>

          <div className="mt-3.5 space-y-3">
            {sortedByVram.map((r) => {
              const w = Math.max(4, (r.vram8kGb / maxVram) * 100);
              const isP = r.progress.isPartial;
              return (
                <a key={`vram-${r.key}`} href={r.href} className="group block">
                  <div className="flex items-baseline justify-between gap-2 text-xs">
                    <span className="flex min-w-0 items-center truncate font-medium text-slate-800 group-hover:text-red-600 dark:text-zinc-200 dark:group-hover:text-red-400">
                      <span
                        className="mr-1.5 inline-block h-2 w-2 shrink-0 rounded-full"
                        style={{ backgroundColor: isP ? r.lab.lightHex : r.lab.hex }}
                      />
                      <span className="truncate">{r.displayLabel}</span>
                      <span className="ml-1 shrink-0 font-mono-tech text-[10px] text-slate-500 dark:text-zinc-400">
                        ({r.subLabel})
                      </span>
                      <PartialBadge progress={r.progress} />
                    </span>
                    <span className="shrink-0 font-mono-tech text-xs font-bold text-slate-900 dark:text-white">
                      {r.vram8kGb.toFixed(2)} GB
                    </span>
                  </div>
                  <div className="mt-1 h-2.5 w-full overflow-hidden rounded-full bg-slate-100 dark:bg-zinc-800">
                    <div
                      className="h-full rounded-full"
                      style={{
                        width: `${w}%`,
                        backgroundColor: isP ? r.lab.lightHex : r.lab.hex,
                        border: isP ? `1px dashed ${r.lab.hex}` : undefined,
                      }}
                    />
                  </div>
                </a>
              );
            })}
          </div>
          </div>
        </div>

        {/* C3: Total Token Consumption Breakdown */}
        <div className="chamfer-card-frame">
          <div className="chamfer-card-inner h-full p-5">
          <div className="border-b border-slate-100 pb-3 dark:border-zinc-800">
            <h3 className="font-syne text-base font-bold text-slate-950 dark:text-white">
              Consumo de Tokens por Tipo
            </h3>
            <p className="text-[11px] text-slate-500 dark:text-zinc-400">
              Entrada vs Razonamiento (&lt;think&gt;) vs Respuesta final generada
            </p>
            <div className="mt-2 flex flex-wrap gap-3 text-[10px] font-medium text-slate-600 dark:text-zinc-400">
              <span className="inline-flex items-center gap-1">
                <span className="h-2 w-2 rounded-sm bg-slate-400" /> Input
              </span>
              <span className="inline-flex items-center gap-1">
                <span className="h-2 w-2 rounded-sm bg-indigo-600" /> Thinking
              </span>
              <span className="inline-flex items-center gap-1">
                <span className="h-2 w-2 rounded-sm bg-[#DC2626]" /> Output Final
              </span>
            </div>
          </div>

          <div className="mt-3.5 space-y-3">
            {sortedByTokens.map((r) => {
              const tot = r.tokensTotal;
              const widthPct = tot > 0 ? Math.max(4, (tot / maxTokens) * 100) : 0;
              const inPct = tot > 0 ? (r.tokensInput / tot) * 100 : 0;
              const thinkPct = tot > 0 ? (r.tokensThinking / tot) * 100 : 0;
              const ansPct = Math.max(0, 100 - inPct - thinkPct);
              const isP = r.progress.isPartial;
              return (
                <a key={`tok-${r.key}`} href={r.href} className="group block">
                  <div className="flex items-baseline justify-between gap-2 text-xs">
                    <span className="flex min-w-0 items-center truncate font-medium text-slate-800 group-hover:text-red-600 dark:text-zinc-200 dark:group-hover:text-red-400">
                      <span
                        className="mr-1.5 inline-block h-2 w-2 shrink-0 rounded-full"
                        style={{ backgroundColor: isP ? r.lab.lightHex : r.lab.hex }}
                      />
                      <span className="truncate">{r.displayLabel}</span>
                      <span className="ml-1 shrink-0 font-mono-tech text-[10px] text-slate-500 dark:text-zinc-400">
                        ({r.subLabel})
                      </span>
                      <PartialBadge progress={r.progress} />
                    </span>
                    <span className="shrink-0 font-mono-tech text-[11px] font-bold text-slate-900 dark:text-white">
                      {formatCompactTokens(tot)} tok
                    </span>
                  </div>
                  <div className="mt-1 h-2.5 w-full overflow-hidden rounded-full bg-slate-100 dark:bg-zinc-800">
                    <div
                      className={`flex h-full overflow-hidden rounded-full ${isP ? 'opacity-45' : ''}`}
                      style={{
                        width: `${widthPct}%`,
                        border: isP ? '1px dashed #64748b' : undefined,
                      }}
                    >
                      <div className="h-full bg-slate-400" style={{ width: `${inPct}%` }} />
                      <div className="h-full bg-indigo-600" style={{ width: `${thinkPct}%` }} />
                      <div className="h-full bg-[#DC2626]" style={{ width: `${ansPct}%` }} />
                    </div>
                  </div>
                  <div className="mt-0.5 flex gap-3 font-mono-tech text-[10px] text-slate-500 dark:text-zinc-500">
                    <span>In: {formatCompactTokens(r.tokensInput)}</span>
                    <span>Think: {formatCompactTokens(r.tokensThinking)}</span>
                    <span>Ans: {formatCompactTokens(r.tokensAnswer)}</span>
                  </div>
                </a>
              );
            })}
          </div>
          </div>
        </div>
      </div>
    </section>
  );
}
