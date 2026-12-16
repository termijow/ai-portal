import { useMemo, useState } from 'react';
import type { ReactNode } from 'react';
import { resolveLabProfile, resolveQuantProgress } from '../lib/labColors';
import type { LabColorProfile, QuantProgressInfo } from '../lib/labColors';
import { useLiveModels } from '../lib/useLiveBenchmarks';
import type { ModelRecord, QuantEntry } from '../lib/types';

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
  tokensOutput: number;
  tokensTotal: number;
  domainScores: Record<string, number>;
  vendingNetWorth: number | null;
  vendingRoi: number | null;
}

interface VerticalDatum {
  key: string;
  href: string;
  title: string;
  value: number;
  hasValue?: boolean;
  valueLabel: string;
  subValueLabel?: string;
  displayLabel: string;
  subLabel: string;
  lab: LabColorProfile;
  progress: QuantProgressInfo;
  segments?: Array<{ sharePct: number; colorClass: string; label?: string }>;
  secondaryValue?: number;
}

type ResourceMetric = 'cost' | 'tokens_total' | 'tokens_in' | 'tokens_think' | 'tokens_out' | 'tokens_ans';
type SizeFilter = 'all' | 'edge_3b' | 'mid_10b' | 'large_35b' | 'moe' | 'dense';
type StatusFilter = 'all' | 'complete' | 'partial';

const DOMAIN_META: Array<{ key: string; label: string; shortLabel: string; weight: string }> = [
  { key: 'code', label: 'Código & App Arena', shortLabel: 'Código', weight: '22%' },
  { key: 'math', label: 'Matemáticas Aplicadas', shortLabel: 'Matemáticas', weight: '16%' },
  { key: 'reasoning', label: 'Razonamiento Lógico', shortLabel: 'Razonamiento', weight: '16%' },
  { key: 'commerce', label: 'Sim. Capital ($500→$)', shortLabel: 'Capital Sim', weight: '14%' },
  { key: 'writing', label: 'Redacción IFEval', shortLabel: 'Redacción', weight: '12%' },
  { key: 'knowledge', label: 'Conocimiento & Sistemas', shortLabel: 'Conocimiento', weight: '10%' },
  { key: 'agentic', label: 'Agéntico & JSON', shortLabel: 'Agéntico', weight: '10%' },
];

const RESOURCE_TABS: Array<{ key: ResourceMetric; label: string; hint: string }> = [
  { key: 'cost', label: 'Costo ($1/$5)', hint: 'USD equivalente acumulado ($1/M in · $5/M out)' },
  { key: 'tokens_total', label: 'Tokens Totales', hint: 'Suma total de Entrada + Thinking + Respuesta' },
  { key: 'tokens_in', label: 'Input', hint: 'Tokens de entrada consumidos en las pruebas' },
  { key: 'tokens_think', label: 'Thinking', hint: 'Tokens internos emitidos dentro de <think>' },
  { key: 'tokens_out', label: 'Output', hint: 'Tokens totales generados (Thinking + Respuesta)' },
  { key: 'tokens_ans', label: 'Respuesta', hint: 'Tokens útiles fuera del bloque de pensamiento' },
];

function formatCompactTokens(n: number): string {
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(2)}M`;
  if (n >= 1_000) return `${(n / 1_000).toFixed(1)}k`;
  return String(Math.round(n));
}

function formatUsd(val: number): string {
  if (!val || val <= 0) return '$0';
  if (val < 0.01) return `$${val.toFixed(4)}`;
  if (val < 1) return `$${val.toFixed(3)}`;
  return `$${val.toFixed(2)}`;
}

function PartialBadge({ progress }: { progress: QuantProgressInfo }) {
  if (!progress.isPartial) return null;
  return (
    <span
      title={`Benchmark parcial: ${progress.completed} de ${progress.total} pruebas completadas. Aún no ha terminado todas las evaluaciones.`}
      className="mt-1 inline-flex items-center rounded border border-amber-300 bg-amber-50 px-1.5 py-0.2 font-mono-tech text-[9px] font-semibold uppercase tracking-wide text-amber-800 dark:border-amber-500/40 dark:bg-amber-500/15 dark:text-amber-300"
    >
      {progress.completed}/{progress.total}
    </span>
  );
}

/** Vertical Column Chart canvas with Y-axis ticks, gridlines, left-to-right ordered bars, and bottom X-axis labels. */
function VerticalColumnChart({
  data,
  maxValue,
  formatTick,
  dualBarLabel,
  plotHeightPx = 192,
}: {
  data: VerticalDatum[];
  maxValue: number;
  formatTick: (val: number) => string;
  dualBarLabel?: boolean;
  plotHeightPx?: number;
}) {
  const safeMax = maxValue > 0 ? maxValue : 1;
  const ticks = [safeMax, safeMax * 0.75, safeMax * 0.5, safeMax * 0.25, 0];

  if (data.length === 0) {
    return (
      <div className="flex h-48 items-center justify-center font-mono-tech text-xs text-slate-400 dark:text-zinc-500">
        Sin modelos que coincidan con los filtros seleccionados.
      </div>
    );
  }

  return (
    <div className="mt-4 overflow-x-auto pb-2">
      <div className="flex w-full min-w-max items-stretch gap-2 pr-2" style={{ minWidth: `${Math.max(320, data.length * 108)}px` }}>
        {/* Y-Axis Labels */}
        <div
          className="flex w-12 shrink-0 flex-col justify-between pb-1 text-right font-mono-tech text-[10px] text-slate-400 dark:text-zinc-500"
          style={{ height: `${plotHeightPx}px` }}
        >
          {ticks.map((t, idx) => (
            <span key={idx} className="leading-none">
              {formatTick(t)}
            </span>
          ))}
        </div>

        {/* Plot Area + Baseline + X Labels */}
        <div className="flex-1">
          <div
            className="relative flex items-end gap-3 border-b border-l border-slate-200 px-4 dark:border-zinc-800"
            style={{ height: `${plotHeightPx}px` }}
          >
            {/* Horizontal gridlines */}
            <div className="pointer-events-none absolute inset-0 flex flex-col justify-between">
              {ticks.map((_, idx) => (
                <div
                  key={idx}
                  className={
                    idx === ticks.length - 1
                      ? 'h-0'
                      : 'w-full border-t border-dashed border-slate-200/80 dark:border-zinc-800/80'
                  }
                />
              ))}
            </div>

            {data.map((d) => {
              const hasVal = d.hasValue !== false;
              const isP = d.progress.isPartial;
              const rawPct = hasVal && d.value > 0 ? Math.max(3, Math.min(100, (d.value / safeMax) * 100)) : 0;
              const secPct =
                dualBarLabel && typeof d.secondaryValue === 'number' && d.secondaryValue > 0
                  ? Math.max(3, Math.min(100, (d.secondaryValue / safeMax) * 100))
                  : 0;

              return (
                <a
                  key={d.key}
                  href={d.href}
                  title={d.title}
                  className="group relative z-10 flex h-full min-w-[92px] flex-1 flex-col items-center justify-end"
                >
                  {/* Numeric Value Label Right Above Column */}
                  <div className="mb-1 text-center font-mono-tech leading-tight">
                    <span
                      className={`block text-xs font-bold transition group-hover:text-red-600 dark:group-hover:text-red-400 ${
                        !hasVal
                          ? 'text-slate-400 dark:text-zinc-500'
                          : isP
                            ? 'text-slate-600 dark:text-zinc-300'
                            : 'text-slate-950 dark:text-white'
                      }`}
                    >
                      {d.valueLabel}
                    </span>
                    {d.subValueLabel && (
                      <span className="block text-[9px] text-slate-400 dark:text-zinc-500">{d.subValueLabel}</span>
                    )}
                  </div>

                  {/* Column Body */}
                  {dualBarLabel ? (
                    <div className="flex w-full items-end justify-center gap-1.5" style={{ height: '80%' }}>
                      <div
                        className="w-5 rounded-t bg-slate-400 transition-all group-hover:brightness-110 sm:w-7 dark:bg-zinc-500"
                        style={{ height: `${secPct}%` }}
                        title="sin MTP (tg128)"
                      />
                      <div
                        className="w-5 rounded-t transition-all group-hover:brightness-110 sm:w-7"
                        style={{
                          height: `${rawPct}%`,
                          backgroundColor: isP ? d.lab.lightHex : d.lab.hex,
                          border: isP ? `1.5px dashed ${d.lab.hex}` : undefined,
                          borderBottomWidth: 0,
                        }}
                        title="con MTP / Eval"
                      />
                    </div>
                  ) : d.segments && d.segments.length > 0 ? (
                    <div className="flex w-full items-end justify-center" style={{ height: '80%' }}>
                      <div
                        className={`flex w-11 flex-col-reverse overflow-hidden rounded-t transition-all group-hover:brightness-105 sm:w-14 ${
                          isP ? 'opacity-55' : ''
                        }`}
                        style={{
                          height: `${rawPct}%`,
                          border: isP ? '1.5px dashed #64748b' : undefined,
                          borderBottomWidth: 0,
                        }}
                      >
                        {d.segments.map((seg, idx) => (
                          <div key={idx} className={`w-full ${seg.colorClass}`} style={{ height: `${seg.sharePct}%` }} />
                        ))}
                      </div>
                    </div>
                  ) : (
                    <div className="flex w-full items-end justify-center" style={{ height: '80%' }}>
                      <div
                        className="w-11 rounded-t transition-all group-hover:brightness-110 sm:w-14"
                        style={{
                          height: `${rawPct}%`,
                          backgroundColor: isP ? d.lab.lightHex : d.lab.hex,
                          border: isP ? `1.5px dashed ${d.lab.hex}` : undefined,
                          borderBottomWidth: 0,
                        }}
                      />
                    </div>
                  )}
                </a>
              );
            })}
          </div>

          {/* X-Axis Model Names Under Baseline */}
          <div className="mt-2.5 flex gap-3 px-4">
            {data.map((d, idx) => {
              const isP = d.progress.isPartial;
              return (
                <a
                  key={`x-${d.key}`}
                  href={d.href}
                  title={d.title}
                  className="group flex min-w-[92px] flex-1 flex-col items-center text-center"
                >
                  <div className="flex items-center justify-center gap-1 font-mono-tech text-[10px]">
                    <span className="text-slate-400 dark:text-zinc-500">#{idx + 1}</span>
                    <span
                      className="inline-block h-2 w-2 shrink-0 rounded-full"
                      style={{ backgroundColor: isP ? d.lab.lightHex : d.lab.hex }}
                    />
                  </div>
                  <span className="mt-0.5 line-clamp-2 max-w-[140px] text-[11px] font-semibold leading-tight text-slate-900 group-hover:text-red-600 dark:text-zinc-100 dark:group-hover:text-red-400">
                    {d.displayLabel}
                  </span>
                  <span className="mt-0.5 line-clamp-1 max-w-[140px] font-mono-tech text-[9px] text-slate-500 dark:text-zinc-400">
                    {d.subLabel}
                  </span>
                  <PartialBadge progress={d.progress} />
                </a>
              );
            })}
          </div>
        </div>
      </div>
    </div>
  );
}

function ChartCardShell({
  title,
  subtitle,
  headerRight,
  footerNote,
  children,
}: {
  title: string;
  subtitle: string;
  headerRight?: ReactNode;
  footerNote?: ReactNode;
  children: ReactNode;
}) {
  return (
    <div className="chamfer-card-frame">
      <div className="chamfer-card-inner flex h-full flex-col p-5">
        <div className="flex flex-wrap items-start justify-between gap-2 border-b border-slate-100 pb-3 dark:border-zinc-800">
          <div>
            <h3 className="font-syne text-base font-bold text-slate-950 dark:text-white">{title}</h3>
            <p className="mt-0.5 text-[11px] text-slate-500 dark:text-zinc-400">{subtitle}</p>
          </div>
          {headerRight}
        </div>
        {footerNote}
        <div className="flex-1">{children}</div>
      </div>
    </div>
  );
}

export function BenchmarkBarCharts({ initialModels, compact = false }: Props) {
  const { models, summary } = useLiveModels(initialModels);
  const [scope, setScope] = useState<'all_quants' | 'best_per_model'>('all_quants');
  const [search, setSearch] = useState('');
  const [labFilter, setLabFilter] = useState<string>('all');
  const [sizeFilter, setSizeFilter] = useState<SizeFilter>('all');
  const [vramFilter, setVramFilter] = useState<string>('all');
  const [statusFilter, setStatusFilter] = useState<StatusFilter>('all');

  const [overviewMetric, setOverviewMetric] = useState<'intelligence' | 'overall'>('intelligence');
  const [resourceMetric, setResourceMetric] = useState<ResourceMetric>('cost');
  const [timeDesc, setTimeDesc] = useState<boolean>(true);
  const [costDesc, setCostDesc] = useState<boolean>(true);
  const [vramDesc, setVramDesc] = useState<boolean>(true);
  const [domainView, setDomainView] = useState<'grid' | string>('grid');

  const expectedTotal = summary?.expected_tasks_total ?? 42;

  const baseRows = useMemo<ChartRow[]>(() => {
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
          displayLabel: model.name,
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
          tokensOutput: tOut,
          tokensTotal: tIn + tOut,
          domainScores: quant.domain_scores || {},
          vendingNetWorth: quant.vending_net_worth_usd ?? null,
          vendingRoi: quant.vending_roi_pct ?? null,
        });
      }
    }

    return out;
  }, [models, scope, expectedTotal]);

  const allLabs = useMemo(() => {
    const byId = new Map<string, LabColorProfile>();
    for (const r of baseRows) {
      if (!byId.has(r.lab.id)) byId.set(r.lab.id, r.lab);
    }
    return Array.from(byId.values()).sort((a, b) => a.label.localeCompare(b.label));
  }, [baseRows]);

  const rows = useMemo(() => {
    const q = search.trim().toLowerCase();
    const maxVramGb = vramFilter === 'all' ? null : Number(vramFilter);
    return baseRows.filter((r) => {
      if (q) {
        const hay = `${r.model.name} ${r.model.creator} ${r.lab.label} ${r.quant.quant_name} ${r.quant.quantizer || ''} ${r.model.tags.join(' ')}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      if (labFilter !== 'all' && r.lab.id !== labFilter) return false;
      const p = r.model.architecture.params_b;
      if (sizeFilter === 'edge_3b' && p > 3.1) return false;
      if (sizeFilter === 'mid_10b' && (p <= 3.1 || p > 10.5)) return false;
      if (sizeFilter === 'large_35b' && p <= 10.5) return false;
      if (sizeFilter === 'moe' && !r.model.architecture.is_moe) return false;
      if (sizeFilter === 'dense' && r.model.architecture.is_moe) return false;
      if (maxVramGb !== null && r.vram8kGb > maxVramGb) return false;
      if (statusFilter === 'complete' && r.progress.isPartial) return false;
      if (statusFilter === 'partial' && !r.progress.isPartial) return false;
      return true;
    });
  }, [baseRows, search, labFilter, sizeFilter, vramFilter, statusFilter]);

  const hasActiveFilters =
    Boolean(search.trim()) || labFilter !== 'all' || sizeFilter !== 'all' || vramFilter !== 'all' || statusFilter !== 'all';

  const clearFilters = () => {
    setSearch('');
    setLabFilter('all');
    setSizeFilter('all');
    setVramFilter('all');
    setStatusFilter('all');
  };

  const activeLabs = useMemo(() => {
    const byId = new Map<string, LabColorProfile>();
    for (const r of rows) {
      if (!byId.has(r.lab.id)) byId.set(r.lab.id, r.lab);
    }
    return Array.from(byId.values());
  }, [rows]);

  const partialRows = useMemo(() => rows.filter((r) => r.progress.isPartial), [rows]);

  // 1. Score chart (always descending: highest left -> lowest right)
  const scoreChartData = useMemo<VerticalDatum[]>(() => {
    return [...rows]
      .sort((a, b) => {
        const av = overviewMetric === 'intelligence' ? a.intelligence : a.overall;
        const bv = overviewMetric === 'intelligence' ? b.intelligence : b.overall;
        return bv - av;
      })
      .map((r) => {
        const val = overviewMetric === 'intelligence' ? r.intelligence : r.overall;
        return {
          key: `sc-${r.key}`,
          href: r.href,
          title: `${r.displayLabel} (${r.subLabel}) · ${val.toFixed(1)}`,
          value: val,
          valueLabel: val.toFixed(1),
          displayLabel: r.displayLabel,
          subLabel: r.subLabel,
          lab: r.lab,
          progress: r.progress,
        };
      });
  }, [rows, overviewMetric]);

  // 2. Time per task chart (Mayor -> Menor left to right by default, toggleable)
  const sortedByTime = useMemo(() => {
    return [...rows].sort((a, b) => {
      if (a.avgTaskDurationS <= 0 && b.avgTaskDurationS <= 0) return 0;
      if (a.avgTaskDurationS <= 0) return 1;
      if (b.avgTaskDurationS <= 0) return -1;
      return timeDesc ? b.avgTaskDurationS - a.avgTaskDurationS : a.avgTaskDurationS - b.avgTaskDurationS;
    });
  }, [rows, timeDesc]);

  const maxTaskDur = Math.max(1, ...rows.map((r) => r.avgTaskDurationS));
  const timeChartData: VerticalDatum[] = sortedByTime.map((r) => ({
    key: `tm-${r.key}`,
    href: r.href,
    title: `${r.displayLabel} · ${r.avgTaskDurationS > 0 ? `${r.avgTaskDurationS.toFixed(1)}s/prueba` : 'N/A'}`,
    value: r.avgTaskDurationS,
    hasValue: r.avgTaskDurationS > 0,
    valueLabel: r.avgTaskDurationS > 0 ? `${r.avgTaskDurationS.toFixed(1)}s` : 'N/A',
    displayLabel: r.displayLabel,
    subLabel: r.subLabel,
    lab: r.lab,
    progress: r.progress,
  }));

  // 3. Cost / Token Breakdown unified chart with interactive selector
  const getResourceMetricValue = (r: ChartRow): number => {
    if (resourceMetric === 'cost') return r.costTotalUsd;
    if (resourceMetric === 'tokens_total') return r.tokensTotal;
    if (resourceMetric === 'tokens_in') return r.tokensInput;
    if (resourceMetric === 'tokens_think') return r.tokensThinking;
    if (resourceMetric === 'tokens_out') return r.tokensOutput;
    return r.tokensAnswer;
  };

  const sortedByResource = useMemo(() => {
    return [...rows].sort((a, b) => {
      const av = getResourceMetricValue(a);
      const bv = getResourceMetricValue(b);
      return costDesc ? bv - av : av - bv;
    });
  }, [rows, resourceMetric, costDesc]);

  const maxResource = Math.max(
    resourceMetric === 'cost' ? 0.01 : 1,
    ...rows.map((r) => getResourceMetricValue(r)),
  );

  const resourceChartData: VerticalDatum[] = sortedByResource.map((r) => {
    const val = getResourceMetricValue(r);
    let segments: VerticalDatum['segments'];

    if (resourceMetric === 'cost') {
      const sumComp = r.costInputUsd + r.costThinkingUsd + r.costAnswerUsd;
      const inShare = sumComp > 0 ? (r.costInputUsd / sumComp) * 100 : 20;
      const thinkShare = sumComp > 0 ? (r.costThinkingUsd / sumComp) * 100 : 0;
      const ansShare = Math.max(0, 100 - inShare - thinkShare);
      segments = [
        { sharePct: inShare, colorClass: 'bg-slate-400' },
        { sharePct: thinkShare, colorClass: 'bg-indigo-600' },
        { sharePct: ansShare, colorClass: 'bg-[#DC2626]' },
      ];
    } else if (resourceMetric === 'tokens_total') {
      const tot = r.tokensTotal;
      const inPct = tot > 0 ? (r.tokensInput / tot) * 100 : 0;
      const thinkPct = tot > 0 ? (r.tokensThinking / tot) * 100 : 0;
      const ansPct = Math.max(0, 100 - inPct - thinkPct);
      segments = [
        { sharePct: inPct, colorClass: 'bg-slate-400' },
        { sharePct: thinkPct, colorClass: 'bg-indigo-600' },
        { sharePct: ansPct, colorClass: 'bg-[#DC2626]' },
      ];
    }

    return {
      key: `res-${r.key}`,
      href: r.href,
      title: `${r.displayLabel} · Costo: ${formatUsd(r.costTotalUsd)} | In: ${formatCompactTokens(r.tokensInput)} · Think: ${formatCompactTokens(r.tokensThinking)} · Resp: ${formatCompactTokens(r.tokensAnswer)}`,
      value: val,
      hasValue: val > 0,
      valueLabel: resourceMetric === 'cost' ? formatUsd(val) : formatCompactTokens(val),
      displayLabel: r.displayLabel,
      subLabel: r.subLabel,
      lab: r.lab,
      progress: r.progress,
      segments,
    };
  });

  // 4. Speed & VRAM charts (Mayor -> Menor left to right)
  const sortedBySpeed = useMemo(
    () => [...rows].sort((a, b) => Math.max(b.evalTps, b.tg128) - Math.max(a.evalTps, a.tg128)),
    [rows],
  );
  const maxSpeed = Math.max(1, ...rows.map((r) => Math.max(r.evalTps, r.tg128)));
  const speedChartData: VerticalDatum[] = sortedBySpeed.map((r) => ({
    key: `spd-${r.key}`,
    href: r.href,
    title: `${r.displayLabel} · sin MTP: ${r.tg128.toFixed(1)} t/s | Eval/MTP: ${r.evalTps.toFixed(1)} t/s`,
    value: r.evalTps,
    secondaryValue: r.tg128,
    valueLabel: `${r.evalTps.toFixed(0)}`,
    subValueLabel: `${r.tg128.toFixed(0)} base`,
    displayLabel: r.displayLabel,
    subLabel: r.subLabel,
    lab: r.lab,
    progress: r.progress,
  }));

  const sortedByVram = useMemo(
    () => [...rows].sort((a, b) => (vramDesc ? b.vram8kGb - a.vram8kGb : a.vram8kGb - b.vram8kGb)),
    [rows, vramDesc],
  );
  const maxVram = Math.max(4, ...rows.map((r) => r.vram8kGb));
  const vramChartData: VerticalDatum[] = sortedByVram.map((r) => ({
    key: `vram-${r.key}`,
    href: r.href,
    title: `${r.displayLabel} · VRAM 8K: ${r.vram8kGb.toFixed(2)} GB`,
    value: r.vram8kGb,
    valueLabel: `${r.vram8kGb.toFixed(1)}G`,
    displayLabel: r.displayLabel,
    subLabel: r.subLabel,
    lab: r.lab,
    progress: r.progress,
  }));

  const visibleDomains = domainView === 'grid' ? DOMAIN_META : DOMAIN_META.filter((d) => d.key === domainView);
  const activeResourceMeta = RESOURCE_TABS.find((t) => t.key === resourceMetric) ?? RESOURCE_TABS[0];

  if (baseRows.length === 0) {
    return (
      <section className="chamfer-card-frame">
        <div className="chamfer-card-inner p-6">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h2 className="font-syne text-xl font-bold text-slate-950 dark:text-white">
                Comparativas Visuales de Benchmarks
              </h2>
              <p className="mt-1 text-xs text-slate-600 dark:text-zinc-400">
                Aquí aparecerán las gráficas de columnas verticales por laboratorio cuando publiques tu primera medición real.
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
          <p className="mt-1 text-xs text-slate-600 sm:text-sm dark:text-zinc-400">
            Gráficas de columnas verticales ordenadas de izquierda a derecha (mayor a menor). Filtra por empresa, parámetros o presupuesto VRAM.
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
            Todos ({rows.length})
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

      {/* Multi-Facet Search & Filter Toolbar */}
      <div className="chamfer-panel-frame">
        <div className="chamfer-panel-inner !bg-white p-4 dark:!bg-[#111114]">
          <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-6">
            <div className="lg:col-span-2">
              <label className="block text-[10px] font-semibold uppercase tracking-wider text-slate-500 dark:text-zinc-400">
                Buscar modelo / quant
                <input
                  type="search"
                  value={search}
                  onChange={(e) => setSearch(e.target.value)}
                  placeholder="LFM, Qwen, Nemotron, unsloth..."
                  className="mt-1 w-full rounded border border-slate-300 bg-slate-50 px-3 py-2 text-xs text-slate-900 placeholder:text-slate-400 focus:border-red-500 focus:bg-white focus:outline-none dark:border-zinc-700 dark:bg-zinc-950 dark:text-white dark:placeholder:text-zinc-500"
                />
              </label>
            </div>

            <div>
              <label className="block text-[10px] font-semibold uppercase tracking-wider text-slate-500 dark:text-zinc-400">
                Empresa / Lab
                <select
                  value={labFilter}
                  onChange={(e) => setLabFilter(e.target.value)}
                  className="mt-1 w-full rounded border border-slate-300 bg-slate-50 px-2.5 py-2 text-xs text-slate-900 focus:border-red-500 focus:bg-white focus:outline-none dark:border-zinc-700 dark:bg-zinc-950 dark:text-zinc-200"
                >
                  <option value="all">Todas ({allLabs.length})</option>
                  {allLabs.map((l) => (
                    <option key={l.id} value={l.id}>
                      {l.label}
                    </option>
                  ))}
                </select>
              </label>
            </div>

            <div>
              <label className="block text-[10px] font-semibold uppercase tracking-wider text-slate-500 dark:text-zinc-400">
                Tamaño / Arq
                <select
                  value={sizeFilter}
                  onChange={(e) => setSizeFilter(e.target.value as SizeFilter)}
                  className="mt-1 w-full rounded border border-slate-300 bg-slate-50 px-2.5 py-2 text-xs text-slate-900 focus:border-red-500 focus:bg-white focus:outline-none dark:border-zinc-700 dark:bg-zinc-950 dark:text-zinc-200"
                >
                  <option value="all">Cualquier tamaño</option>
                  <option value="edge_3b">≤ 3B (Edge / T4)</option>
                  <option value="mid_10b">3B – 10B (Laptop)</option>
                  <option value="large_35b">10B – 35B (Workstation)</option>
                  <option value="moe">Solo MoE híbridos</option>
                  <option value="dense">Solo Modelos Densos</option>
                </select>
              </label>
            </div>

            <div>
              <label className="block text-[10px] font-semibold uppercase tracking-wider text-slate-500 dark:text-zinc-400">
                Uso máximo VRAM 8K
                <select
                  value={vramFilter}
                  onChange={(e) => setVramFilter(e.target.value)}
                  className="mt-1 w-full rounded border border-slate-300 bg-slate-50 px-2.5 py-2 text-xs text-slate-900 focus:border-red-500 focus:bg-white focus:outline-none dark:border-zinc-700 dark:bg-zinc-950 dark:text-zinc-200"
                >
                  <option value="all">Todo ≤ 32 GB</option>
                  <option value="4">≤ 4 GB VRAM</option>
                  <option value="6">≤ 6 GB VRAM</option>
                  <option value="8">≤ 8 GB VRAM</option>
                  <option value="12">≤ 12 GB VRAM</option>
                  <option value="16">≤ 16 GB VRAM</option>
                  <option value="24">≤ 24 GB VRAM</option>
                  <option value="32">≤ 32 GB VRAM</option>
                </select>
              </label>
            </div>

            <div>
              <label className="block text-[10px] font-semibold uppercase tracking-wider text-slate-500 dark:text-zinc-400">
                Progreso Suite ({expectedTotal})
                <select
                  value={statusFilter}
                  onChange={(e) => setStatusFilter(e.target.value as StatusFilter)}
                  className="mt-1 w-full rounded border border-slate-300 bg-slate-50 px-2.5 py-2 text-xs text-slate-900 focus:border-red-500 focus:bg-white focus:outline-none dark:border-zinc-700 dark:bg-zinc-950 dark:text-zinc-200"
                >
                  <option value="all">Todos ({baseRows.length})</option>
                  <option value="complete">Solo completos ({expectedTotal}/{expectedTotal})</option>
                  <option value="partial">Parciales / En progreso</option>
                </select>
              </label>
            </div>
          </div>

          <div className="mt-3 flex flex-wrap items-center justify-between gap-2 border-t border-slate-100 pt-3 text-[11px] dark:border-zinc-800">
            <div className="flex flex-wrap items-center gap-x-4 gap-y-1.5">
              <span className="text-[10px] font-semibold uppercase tracking-wider text-slate-500 dark:text-zinc-400">
                Mostrando {rows.length}/{baseRows.length} · Labs:
              </span>
              {activeLabs.map((lab) => (
                <button
                  key={lab.id}
                  type="button"
                  onClick={() => setLabFilter(labFilter === lab.id ? 'all' : lab.id)}
                  className={`inline-flex items-center gap-1.5 rounded px-1.5 py-0.5 font-medium transition ${
                    labFilter === lab.id
                      ? 'bg-slate-900 text-white dark:bg-white dark:text-slate-950'
                      : 'text-slate-700 hover:bg-slate-100 dark:text-zinc-200 dark:hover:bg-zinc-800'
                  }`}
                >
                  <span className="h-2.5 w-2.5 rounded-sm" style={{ backgroundColor: lab.hex }} />
                  {lab.label}
                </button>
              ))}
            </div>

            <div className="flex flex-wrap items-center gap-3">
              <span className="inline-flex items-center gap-1.5 text-[10px] text-slate-500 dark:text-zinc-400">
                <span className="inline-block h-2.5 w-5 rounded-sm border border-dashed border-slate-500 bg-slate-300/60 dark:border-zinc-400 dark:bg-zinc-600/40" />
                Tono claro = parcial
              </span>
              {hasActiveFilters && (
                <button
                  type="button"
                  onClick={clearFilters}
                  className="chamfer-pill bg-red-50 px-3 py-1 text-[11px] font-semibold text-red-700 transition hover:bg-red-100 dark:bg-red-500/15 dark:text-red-300"
                >
                  Limpiar filtros ×
                </button>
              )}
            </div>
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
              <strong>Benchmarks parciales ({partialRows.length}):</strong> Los modelos con{' '}
              <strong>barras en tono más claro y borde discontinuo</strong> no han completado las {expectedTotal} pruebas; su puntaje actual refleja únicamente las tareas completadas hasta el momento.
            </span>
          </div>
        </div>
      )}

      {/* GROUP A: Primary Overview Vertical Charts (100% Full Width Stacked) */}
      <div className="space-y-6">
        {/* Card 1: Vals Index vs General */}
        <ChartCardShell
          title={overviewMetric === 'intelligence' ? 'Vals Local Index' : 'Puntaje General'}
          subtitle="Eje Y = puntos (0–100) · Eje X = mayor a menor"
          headerRight={
            <div className="inline-flex gap-1 text-[11px]">
              <button
                type="button"
                onClick={() => setOverviewMetric('intelligence')}
                className={`chamfer-pill px-2.5 py-0.5 font-medium transition ${
                  overviewMetric === 'intelligence'
                    ? 'bg-slate-900 text-white dark:bg-white dark:text-slate-950'
                    : 'bg-slate-100 text-slate-600 hover:bg-slate-200 dark:bg-zinc-800 dark:text-zinc-400'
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
                    : 'bg-slate-100 text-slate-600 hover:bg-slate-200 dark:bg-zinc-800 dark:text-zinc-400'
                }`}
              >
                General
              </button>
            </div>
          }
        >
          <VerticalColumnChart
            data={scoreChartData}
            maxValue={100}
            formatTick={(v) => String(Math.round(v))}
            plotHeightPx={220}
          />
        </ChartCardShell>

        {/* Card 2: Time per Task Vertical Chart */}
        <ChartCardShell
          title="Tiempo por Prueba (s)"
          subtitle={`Latencia media/tarea · ${timeDesc ? 'Mayor → Menor' : 'Menor → Mayor'}`}
          headerRight={
            <button
              type="button"
              onClick={() => setTimeDesc((v) => !v)}
              className="chamfer-pill bg-slate-100 px-2.5 py-0.5 text-[10px] font-semibold text-slate-700 transition hover:bg-slate-200 dark:bg-zinc-800 dark:text-zinc-300"
            >
              {timeDesc ? '↓ Mayor primero' : '↑ Rápido primero'}
            </button>
          }
        >
          <VerticalColumnChart
            data={timeChartData}
            maxValue={maxTaskDur}
            formatTick={(v) => `${Math.round(v)}s`}
            plotHeightPx={220}
          />
        </ChartCardShell>

        {/* Card 3: Simulated Cost ($1/$5) OR Token Breakdown Selector */}
        <ChartCardShell
          title={resourceMetric === 'cost' ? 'Costo Simulado ($1/$5)' : `Tokens · ${activeResourceMeta.label}`}
          subtitle={`${activeResourceMeta.hint} · ${costDesc ? 'Mayor → Menor' : 'Menor → Mayor'}`}
          headerRight={
            <button
              type="button"
              onClick={() => setCostDesc((v) => !v)}
              className="chamfer-pill bg-slate-100 px-2.5 py-0.5 text-[10px] font-semibold text-slate-700 transition hover:bg-slate-200 dark:bg-zinc-800 dark:text-zinc-300"
            >
              {costDesc ? '↓ Mayor' : '↑ Menor'}
            </button>
          }
          footerNote={
            <div className="mt-2.5 space-y-2">
              <div className="flex flex-wrap gap-1 text-[10px]">
                {RESOURCE_TABS.map((tab) => (
                  <button
                    key={tab.key}
                    type="button"
                    onClick={() => setResourceMetric(tab.key)}
                    className={`chamfer-pill px-2 py-0.5 font-semibold transition ${
                      resourceMetric === tab.key
                        ? 'bg-[#DC2626] text-white'
                        : 'bg-slate-100 text-slate-600 hover:bg-slate-200 dark:bg-zinc-800 dark:text-zinc-300 dark:hover:bg-zinc-700'
                    }`}
                  >
                    {tab.label}
                  </button>
                ))}
              </div>
              {(resourceMetric === 'cost' || resourceMetric === 'tokens_total') && (
                <div className="flex flex-wrap gap-3 text-[10px] font-medium text-slate-600 dark:text-zinc-400">
                  <span className="inline-flex items-center gap-1">
                    <span className="h-2 w-2 rounded-sm bg-slate-400" /> Input
                  </span>
                  <span className="inline-flex items-center gap-1">
                    <span className="h-2 w-2 rounded-sm bg-indigo-600" /> Thinking
                  </span>
                  <span className="inline-flex items-center gap-1">
                    <span className="h-2 w-2 rounded-sm bg-[#DC2626]" /> Respuesta
                  </span>
                </div>
              )}
            </div>
          }
        >
          <VerticalColumnChart
            data={resourceChartData}
            maxValue={maxResource}
            formatTick={(v) => (resourceMetric === 'cost' ? formatUsd(v) : formatCompactTokens(v))}
            plotHeightPx={220}
          />
        </ChartCardShell>
      </div>

      {/* GROUP B: Per-Category Domain Vertical Charts (7 Vals Domains) */}
      <div className="chamfer-card-frame">
        <div className="chamfer-card-inner p-5 sm:p-6">
          <div className="flex flex-col gap-3 border-b border-slate-200 pb-4 sm:flex-row sm:items-center sm:justify-between dark:border-zinc-800">
            <div>
              <h3 className="font-syne text-lg font-bold text-slate-950 dark:text-white">
                Desglose por Área · Vals Local Index (0–100%)
              </h3>
              <p className="text-xs text-slate-500 dark:text-zinc-400">
                Columnas verticales ordenadas de mayor a menor (% logrado sobre {expectedTotal} pruebas). Áreas sin evaluar muestran —.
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

          <div className="mt-5 grid grid-cols-1 gap-5">
            {visibleDomains.map((dom) => {
              const ranked = [...rows].sort((a, b) => (b.domainScores[dom.key] ?? -1) - (a.domainScores[dom.key] ?? -1));
              const domData: VerticalDatum[] = ranked.map((r) => {
                const raw = r.domainScores[dom.key];
                const hasVal = raw !== undefined && raw !== null;
                const num = hasVal ? Math.max(0, Math.min(100, raw)) : 0;
                return {
                  key: `${dom.key}-${r.key}`,
                  href: r.href,
                  title: `${r.displayLabel} · ${dom.label}: ${hasVal ? `${num.toFixed(1)}%` : 'Sin evaluar'}`,
                  value: num,
                  hasValue: hasVal,
                  valueLabel: hasVal ? `${num.toFixed(0)}%` : '—',
                  subValueLabel:
                    dom.key === 'commerce' && r.vendingNetWorth !== null ? `$${r.vendingNetWorth.toFixed(0)}` : undefined,
                  displayLabel: r.displayLabel,
                  subLabel: r.subLabel,
                  lab: r.lab,
                  progress: r.progress,
                };
              });

              return (
                <div key={dom.key} className="chamfer-panel-frame">
                  <div className="chamfer-panel-inner h-full !bg-white p-4 dark:!bg-[#0D0D11]">
                    <div className="flex items-center justify-between gap-2 border-b border-slate-200 pb-2.5 dark:border-zinc-800">
                      <span className="font-syne text-sm font-bold text-slate-900 dark:text-white">{dom.label}</span>
                      <span className="chamfer-badge bg-slate-100 px-2.5 py-0.5 font-mono-tech text-[10px] font-semibold text-slate-700 dark:bg-zinc-900 dark:text-zinc-300">
                        Peso {dom.weight}
                      </span>
                    </div>

                    <VerticalColumnChart
                      data={domData}
                      maxValue={100}
                      formatTick={(v) => `${Math.round(v)}%`}
                      plotHeightPx={196}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      </div>

      {/* GROUP C: Physical Speed (tg128 vs MTP) & Real 8K VRAM Vertical Charts (100% Full Width Stacked) */}
      <div className="space-y-6">
        <ChartCardShell
          title="Velocidad Local (tok/s)"
          subtitle="Gris: sin MTP (tg128) · Color lab: con MTP / Eval · Mayor a menor"
          footerNote={
            <div className="mt-2 flex gap-4 text-[10px] font-medium text-slate-500 dark:text-zinc-400">
              <span className="inline-flex items-center gap-1">
                <span className="h-2 w-2 rounded-sm bg-slate-400" /> Base tg128 sin MTP
              </span>
              <span className="inline-flex items-center gap-1">
                <span className="h-2 w-2 rounded-sm bg-[#DC2626]" /> Velocidad real Eval / MTP
              </span>
            </div>
          }
        >
          <VerticalColumnChart
            data={speedChartData}
            maxValue={maxSpeed}
            formatTick={(v) => `${Math.round(v)}`}
            dualBarLabel={true}
            plotHeightPx={220}
          />
        </ChartCardShell>

        <ChartCardShell
          title="VRAM Real en 8K (GB)"
          subtitle={`Pesos GGUF + caché KV q8_0 + compute (≤ 32 GB) · ${vramDesc ? 'Mayor → Menor' : 'Menor → Mayor'}`}
          headerRight={
            <button
              type="button"
              onClick={() => setVramDesc((v) => !v)}
              className="chamfer-pill bg-slate-100 px-2.5 py-0.5 text-[10px] font-semibold text-slate-700 transition hover:bg-slate-200 dark:bg-zinc-800 dark:text-zinc-300"
            >
              {vramDesc ? '↓ Mayor VRAM' : '↑ Menor VRAM'}
            </button>
          }
        >
          <VerticalColumnChart
            data={vramChartData}
            maxValue={maxVram}
            formatTick={(v) => `${v.toFixed(0)}G`}
            plotHeightPx={220}
          />
        </ChartCardShell>
      </div>
    </section>
  );
}
