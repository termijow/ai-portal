import { useState } from 'react';
import type { QuantEntry } from '../lib/types';

interface ParetoChartProps {
  quants: QuantEntry[];
  selectedQuant?: string;
  onSelectQuant?: (quantName: string) => void;
}

export function ParetoChart({ quants, selectedQuant, onSelectQuant }: ParetoChartProps) {
  const [xAxisMode, setXAxisMode] = useState<'vram' | 'size'>('vram');
  const [hovered, setHovered] = useState<string | null>(null);

  const width = 680;
  const height = 310;
  const pad = { top: 24, right: 28, bottom: 44, left: 54 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const xValues = quants.map((q) => (xAxisMode === 'vram' ? q.vram_total_8k_mib / 1024 : q.file_size_gb));
  const minX = Math.max(0, Math.floor(Math.min(...xValues) * 0.85));
  const maxX = Math.max(minX + 1, Math.ceil(Math.max(...xValues) * 1.08));

  const yValues = quants.map((q) => q.quality_score);
  const minY = Math.max(0, Math.floor(Math.min(...yValues, 85) - 5));
  const maxY = 101;

  const toX = (val: number) => pad.left + ((val - minX) / (maxX - minX)) * plotW;
  const toY = (val: number) => pad.top + plotH - ((val - minY) / (maxY - minY)) * plotH;

  const paretoPoints = quants
    .filter((q) => q.is_pareto)
    .sort((a, b) => {
      const av = xAxisMode === 'vram' ? a.vram_total_8k_mib : a.file_size_gb;
      const bv = xAxisMode === 'vram' ? b.vram_total_8k_mib : b.file_size_gb;
      return av - bv;
    });

  const paretoPath = paretoPoints
    .map((q, idx) => {
      const x = toX(xAxisMode === 'vram' ? q.vram_total_8k_mib / 1024 : q.file_size_gb);
      const y = toY(q.quality_score);
      return `${idx === 0 ? 'M' : 'L'} ${x.toFixed(1)} ${y.toFixed(1)}`;
    })
    .join(' ');

  const activeName = hovered || selectedQuant;
  const activeQuant = quants.find((q) => q.quant_name === activeName) || quants[0];

  const xTicks = [0, 0.25, 0.5, 0.75, 1].map((t) => minX + (maxX - minX) * t);
  const yTicks = [0, 0.25, 0.5, 0.75, 1].map((t) => Math.round(minY + (maxY - minY) * t));

  return (
    <div className="rounded-xl border border-slate-200 bg-white p-5 sm:p-7 dark:border-zinc-800 dark:bg-[#111114]">
      <div className="mb-5 flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 pb-4 dark:border-zinc-800">
        <div>
          <span className="font-mono-tech text-[10px] font-semibold uppercase tracking-wider text-red-600 dark:text-red-400">
            Pareto · Calidad vs Memoria
          </span>
          <h3 className="mt-1 font-syne text-lg font-bold text-slate-950 dark:text-white">
            Curva Pareto: Retención KL-Divergence vs VRAM
          </h3>
          <p className="mt-0.5 text-xs text-slate-500 dark:text-zinc-400">
            La frontera <span className="font-medium text-emerald-700 dark:text-emerald-300">esmeralda</span> muestra las cuantizaciones no dominadas. Haz clic en un nodo para cargar su configuración.
          </p>
        </div>

        <div className="flex gap-1.5 font-mono-tech text-[11px] uppercase tracking-wider">
          <button
            type="button"
            onClick={() => setXAxisMode('vram')}
            className={`rounded-lg border px-3 py-1.5 transition ${
              xAxisMode === 'vram'
                ? 'border-[#DC2626] bg-[#DC2626] font-bold text-white'
                : 'border-slate-200 bg-slate-50 text-slate-600 hover:border-slate-300 hover:text-slate-950 dark:border-zinc-700 dark:bg-zinc-900 dark:text-zinc-400 dark:hover:text-white'
            }`}
          >
            VRAM 8K (GB)
          </button>
          <button
            type="button"
            onClick={() => setXAxisMode('size')}
            className={`rounded-lg border px-3 py-1.5 transition ${
              xAxisMode === 'size'
                ? 'border-[#DC2626] bg-[#DC2626] font-bold text-white'
                : 'border-slate-200 bg-slate-50 text-slate-600 hover:border-slate-300 hover:text-slate-950 dark:border-zinc-700 dark:bg-zinc-900 dark:text-zinc-400 dark:hover:text-white'
            }`}
          >
            Disco (GB)
          </button>
        </div>
      </div>

      <div className="overflow-x-auto rounded-xl border border-slate-200 bg-slate-50 p-3 dark:border-zinc-800 dark:bg-[#07070A]">
        <svg viewBox={`0 0 ${width} ${height}`} className="w-full min-w-[520px] select-none">
          {yTicks.map((yt) => {
            const y = toY(yt);
            return (
              <g key={`y-${yt}`}>
                <line x1={pad.left} y1={y} x2={width - pad.right} y2={y} className="stroke-slate-200 dark:stroke-white/10" strokeDasharray="3 3" />
                <text x={pad.left - 8} y={y + 4} textAnchor="end" fill="#71717a" fontSize="11" fontFamily="JetBrains Mono, monospace">
                  {yt}%
                </text>
              </g>
            );
          })}
          {xTicks.map((xt, idx) => {
            const x = toX(xt);
            return (
              <g key={`x-${idx}`}>
                <line x1={x} y1={pad.top} x2={x} y2={height - pad.bottom} className="stroke-slate-200 dark:stroke-white/10" />
                <text x={x} y={height - pad.bottom + 18} textAnchor="middle" fill="#71717a" fontSize="11" fontFamily="JetBrains Mono, monospace">
                  {xt.toFixed(1)} GB
                </text>
              </g>
            );
          })}

          {paretoPath && (
            <path d={paretoPath} fill="none" stroke="#34D399" strokeWidth="2.2" strokeDasharray="5 4" opacity="0.88" />
          )}

          <text x={pad.left + plotW / 2} y={height - 6} textAnchor="middle" fill="#a1a1aa" fontSize="11" fontFamily="JetBrains Mono, monospace">
            {xAxisMode === 'vram' ? 'VRAM ESTIMADA CONTEXTO 8K (GB)' : 'TAMAÑO ARCHIVO GGUF (GB)'}
          </text>

          {quants.map((q) => {
            const xVal = xAxisMode === 'vram' ? q.vram_total_8k_mib / 1024 : q.file_size_gb;
            const cx = toX(xVal);
            const cy = toY(q.quality_score);
            const isSelected = selectedQuant === q.quant_name;
            const isHovered = hovered === q.quant_name;
            const fill = q.is_reference ? '#FFFFFF' : q.is_pareto ? '#34D399' : '#EF4444';

            return (
              <g
                key={q.quant_name}
                className="cursor-pointer"
                onMouseEnter={() => setHovered(q.quant_name)}
                onMouseLeave={() => setHovered(null)}
                onClick={() => onSelectQuant?.(q.quant_name)}
              >
                {(isSelected || isHovered) && (
                  <circle cx={cx} cy={cy} r={14} fill="#DC2626" opacity={0.3} />
                )}
                <circle
                  cx={cx}
                  cy={cy}
                  r={isSelected ? 7.5 : 6}
                  fill={fill}
                  className={isSelected ? 'stroke-red-500' : 'stroke-white dark:stroke-zinc-950'}
                  strokeWidth={isSelected ? '2.5' : '2'}
                />
                <text
                  x={cx}
                  y={cy - 12}
                  textAnchor="middle"
                  className={isSelected ? 'fill-red-600 font-bold dark:fill-red-300' : 'fill-slate-700 dark:fill-zinc-200'}
                  fontSize="10.5"
                  fontFamily="JetBrains Mono, monospace"
                  fontWeight={q.is_pareto || isSelected ? '700' : '500'}
                >
                  {q.quant_name}
                </text>
              </g>
            );
          })}
        </svg>
      </div>

      {activeQuant && (
        <div className="mt-4 grid grid-cols-2 gap-3 rounded-xl border border-slate-200 bg-slate-50 p-4 font-mono-tech text-xs sm:grid-cols-5 dark:border-zinc-800 dark:bg-zinc-900/70">
          <div className="rounded-lg border border-slate-200 bg-white px-3 py-2 dark:border-zinc-800 dark:bg-zinc-950">
            <span className="text-[10px] uppercase text-slate-500 dark:text-zinc-400">Quant</span>
            <p className="mt-0.5 font-bold text-red-600 dark:text-red-300">{activeQuant.quant_name}</p>
          </div>
          <div className="rounded-lg border border-slate-200 bg-white px-3 py-2 dark:border-zinc-800 dark:bg-zinc-950">
            <span className="text-[10px] uppercase text-slate-500 dark:text-zinc-400">Calidad</span>
            <p className="mt-0.5 font-bold text-emerald-700 dark:text-emerald-300">{activeQuant.quality_score}%</p>
          </div>
          <div className="rounded-lg border border-slate-200 bg-white px-3 py-2 dark:border-zinc-800 dark:bg-zinc-950">
            <span className="text-[10px] uppercase text-slate-500 dark:text-zinc-400">KL-Divergence</span>
            <p className="mt-0.5 font-bold text-slate-950 dark:text-white">
              {activeQuant.kl_divergence !== null ? activeQuant.kl_divergence.toFixed(3) : 'N/A'}
            </p>
          </div>
          <div className="rounded-lg border border-slate-200 bg-white px-3 py-2 dark:border-zinc-800 dark:bg-zinc-950">
            <span className="text-[10px] uppercase text-slate-500 dark:text-zinc-400">Velocidad</span>
            <p className="mt-0.5 font-bold text-slate-950 dark:text-white">{activeQuant.tg128_tps} tok/s</p>
          </div>
          <div className="rounded-lg border border-slate-200 bg-white px-3 py-2 dark:border-zinc-800 dark:bg-zinc-950">
            <span className="text-[10px] uppercase text-slate-500 dark:text-zinc-400">VRAM 8K</span>
            <p className="mt-0.5 font-bold text-amber-700 dark:text-amber-300">
              {(activeQuant.vram_total_8k_mib / 1024).toFixed(2)} GB
            </p>
          </div>
        </div>
      )}
    </div>
  );
}
