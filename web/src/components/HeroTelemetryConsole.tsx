import { useMemo, useState } from 'react';
import { CHAMFER_CARD, CHAMFER_PILL } from '../lib/obsidianTheme';
import { useLiveModels } from '../lib/useLiveBenchmarks';
import type { ModelRecord } from '../lib/types';

interface HeroTelemetryConsoleProps {
  models: ModelRecord[];
}

export function HeroTelemetryConsole({ models: initialModels }: HeroTelemetryConsoleProps) {
  const { models, isLive } = useLiveModels(initialModels);
  const [activeIndex, setActiveIndex] = useState(0);
  const current = models[activeIndex] || models[0];
  const sweetQuant = useMemo(
    () =>
      current
        ? current.quants.find((q) => q.quant_name === current.sweet_spot_quant) || current.quants[0]
        : undefined,
    [current]
  );

  if (!current || !sweetQuant) {
    return (
      <div
        style={{ clipPath: CHAMFER_CARD }}
        className="border border-red-500/35 bg-zinc-950/85 p-6 shadow-[0_24px_70px_-20px_rgba(220,38,38,0.4)] backdrop-blur-2xl"
      >
        <div className="flex items-center justify-between gap-3 border-b border-white/10 pb-4">
          <div>
            <span className="font-mono-tech text-[10px] uppercase tracking-widest text-red-400">
              TELEMETRY NODE // STANDBY
            </span>
            <h2 className="mt-0.5 font-syne text-base font-bold text-white">
              Listo para tu primer benchmark
            </h2>
          </div>
          <span className="rounded-lg border border-emerald-500/40 bg-emerald-500/10 px-3 py-1 font-mono-tech text-[11px] font-bold text-emerald-300">
            {isLive ? '● API ACTIVA' : '● STANDBY'}
          </span>
        </div>

        <p className="mt-4 text-xs leading-relaxed text-zinc-300">
          El catálogo está completamente limpio (0 modelos placeholder). Ejecuta tu primera evaluación en <strong className="text-white">Google Colab</strong> o con <strong className="text-white">ai-cli</strong> y aparecerá aquí automáticamente.
        </p>

        <pre className="mt-4 overflow-x-auto rounded-xl border border-white/10 bg-black/70 p-3.5 font-mono-tech text-[11px] text-emerald-300">
          ai arena --suite vals --model Nanbeige --push-portal
        </pre>

        <div className="mt-4 flex items-center justify-between gap-3 border-t border-white/10 pt-3 font-mono-tech text-[11px]">
          <span className="text-zinc-400">POST /api/benchmarks/submit</span>
          <a
            href="/intelligence/"
            style={{ clipPath: CHAMFER_PILL }}
            className="bg-[#DC2626] px-3.5 py-1.5 font-bold uppercase text-white transition hover:bg-[#b91c1c]"
          >
            Abrir Vals Index →
          </a>
        </div>
      </div>
    );
  }

  const isVerified = current.measurement_source !== 'seed_demo_calibrated';

  return (
    <div
      style={{ clipPath: CHAMFER_CARD }}
      className="border border-white/15 bg-zinc-950/85 p-6 shadow-[0_24px_70px_-20px_rgba(220,38,38,0.4)] backdrop-blur-2xl"
    >
      {/* Console Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-white/10 pb-4">
        <div>
          <span className="font-mono-tech text-[10px] uppercase tracking-widest text-red-400">
            TELEMETRY NODE // {current.slug.toUpperCase()}
          </span>
          <h2 className="mt-0.5 font-syne text-sm font-bold text-white sm:text-base">
            {current.name} ({current.architecture.params_b}B)
          </h2>
        </div>

        <span
          className={`rounded-lg border px-3 py-1.5 font-mono-tech text-[11px] font-bold ${
            isVerified
              ? 'border-emerald-500/50 bg-emerald-500/10 text-emerald-300'
              : 'border-amber-500/60 bg-amber-500/15 text-amber-300'
          }`}
        >
          {isVerified ? '● COLAB CUDA LIVE' : '◐ SEED CALIBRATED'}
        </span>
      </div>

      {/* Interactive Node Tabs */}
      <div className="mt-4 flex flex-wrap gap-1.5">
        {models.map((m, idx) => {
          const active = idx === activeIndex;
          return (
            <button
              key={m.slug}
              type="button"
              onClick={() => setActiveIndex(idx)}
              style={{ clipPath: CHAMFER_PILL }}
              className={`border px-2.5 py-1 font-mono-tech text-[10px] uppercase tracking-wider transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-red-500 ${
                active
                  ? 'border-red-500 bg-[#DC2626] font-bold text-white shadow-[0_0_20px_-6px_rgba(239,68,68,0.7)]'
                  : 'border-white/10 bg-white/[0.02] text-zinc-400 hover:border-white/25 hover:text-white'
              }`}
            >
              {m.name}
            </button>
          );
        })}
      </div>

      {/* KPI Grid (2 columns) */}
      <div className="mt-5 grid grid-cols-2 gap-3">
        <div className="min-w-0 rounded-xl border border-white/10 bg-white/[0.03] p-4">
          <div className="font-mono-tech text-[10px] uppercase tracking-wider text-zinc-400">
            Sweet Spot GGUF
          </div>
          <div className="mt-1 truncate font-mono-tech text-lg font-extrabold text-white xl:text-xl">
            {sweetQuant.quant_name}
          </div>
          <div className="mt-0.5 text-[11px] text-red-300">
            {sweetQuant.bpw.toFixed(2)} bpw · {sweetQuant.file_size_gb} GB{sweetQuant.quantizer ? ` · ${sweetQuant.quantizer}` : ''}
          </div>
        </div>

        <div className="min-w-0 rounded-xl border border-white/10 bg-white/[0.03] p-4">
          <div className="font-mono-tech text-[10px] uppercase tracking-wider text-zinc-400">
            Retención Calidad
          </div>
          <div className="mt-1 font-mono-tech text-lg font-extrabold text-emerald-300 xl:text-xl">
            {sweetQuant.quality_score}%
          </div>
          <div className="mt-0.5 text-[11px] text-zinc-400">
            KL-Div {sweetQuant.kl_divergence !== null ? sweetQuant.kl_divergence.toFixed(3) : 'N/A'}
          </div>
        </div>

        <div className="min-w-0 rounded-xl border border-white/10 bg-white/[0.03] p-4">
          <div className="font-mono-tech text-[10px] uppercase tracking-wider text-zinc-400">
            Generación (tg128)
          </div>
          <div className="mt-1 font-mono-tech text-lg font-extrabold text-white xl:text-xl">
            {sweetQuant.tg128_tps} <span className="text-xs font-normal text-zinc-400">tok/s</span>
          </div>
          <div className="mt-0.5 text-[11px] text-zinc-400">Prefill {sweetQuant.pp512_tps} t/s</div>
        </div>

        <div className="min-w-0 rounded-xl border border-white/10 bg-white/[0.03] p-4">
          <div className="font-mono-tech text-[10px] uppercase tracking-wider text-zinc-400">
            VRAM 8K Real Est.
          </div>
          <div className="mt-1 font-mono-tech text-lg font-extrabold text-amber-300 xl:text-xl">
            {(sweetQuant.vram_total_8k_mib / 1024).toFixed(2)} GB
          </div>
          <div className="mt-0.5 text-[11px] text-zinc-400">
            KV {sweetQuant.runtime_config.cache_type_k}/{sweetQuant.runtime_config.cache_type_v} · ngl {sweetQuant.runtime_config.ngl}
          </div>
        </div>
      </div>

      {/* Bottom Telemetry Log */}
      <div className="mt-4 space-y-2 rounded-xl border border-white/10 bg-black/50 p-4 font-mono-tech text-xs">
        <div className="flex justify-between gap-2">
          <span className="text-zinc-500">HF_REPO</span>
          <span className="truncate text-zinc-200">{current.hf_gguf_repo}</span>
        </div>
        <div className="flex justify-between gap-2">
          <span className="text-zinc-500">ARCH_SPEC</span>
          <span className="text-zinc-200">
            {current.architecture.num_layers}L · {current.architecture.num_kv_heads}KVH · {(current.architecture.context_limit / 1024).toFixed(0)}K MAX
          </span>
        </div>
        <div className="flex items-center justify-between gap-3 border-t border-white/10 pt-2.5">
          <span className="text-[11px] text-red-400">PRESET PLUG &amp; PLAY LISTO</span>
          <a
            href={`/models/${current.slug}/`}
            style={{ clipPath: CHAMFER_PILL }}
            className="bg-white px-3.5 py-1.5 text-[11px] font-extrabold uppercase tracking-wider text-black transition hover:bg-zinc-200"
          >
            Abrir Análisis →
          </a>
        </div>
      </div>
    </div>
  );
}
