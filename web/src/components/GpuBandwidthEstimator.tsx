import { useMemo, useState } from 'react';
import { useLiveModels } from '../lib/useLiveBenchmarks';
import type { GpuCatalogEntry, ModelRecord, QuantEntry } from '../lib/types';

interface GpuBandwidthEstimatorProps {
  models: ModelRecord[];
  gpuCatalog?: GpuCatalogEntry[];
}

interface PresetGpu {
  id: string;
  label: string;
  vramGb: number;
  ramGb: number;
  bandwidthGbps: number;
  ramBandwidthGbps: number;
  note: string;
}

const DEFAULT_GPUS: PresetGpu[] = [
  { id: 'rx_6600', label: 'AMD RX 6600 (8 GB · 224 GB/s)', vramGb: 8, ramGb: 24, bandwidthGbps: 224, ramBandwidthGbps: 55, note: 'Tu GPU dedicada local' },
  { id: 'intel_igpu', label: 'Intel Core Ultra iGPU DDR5 (16 GB · 90 GB/s)', vramGb: 16, ramGb: 16, bandwidthGbps: 90, ramBandwidthGbps: 89.6, note: 'Memoria unificada DDR5' },
  { id: 'rtx_3060_12', label: 'RTX 3060 (12 GB · 360 GB/s)', vramGb: 12, ramGb: 20, bandwidthGbps: 360, ramBandwidthGbps: 65, note: 'Sweet-spot local 9B–14B' },
  { id: 'rtx_4060_ti_16', label: 'RTX 4060 Ti (16 GB · 288 GB/s)', vramGb: 16, ramGb: 16, bandwidthGbps: 288, ramBandwidthGbps: 65, note: 'Entra Q4_K_M hasta ~24B' },
  { id: 'rtx_3090', label: 'RTX 3090 (24 GB · 936 GB/s)', vramGb: 24, ramGb: 8, bandwidthGbps: 936, ramBandwidthGbps: 70, note: 'Alto ancho de banda' },
  { id: 'rtx_4090', label: 'RTX 4090 (24 GB · 1,008 GB/s)', vramGb: 24, ramGb: 8, bandwidthGbps: 1008, ramBandwidthGbps: 75, note: 'Tope 24 GB doméstico' },
  { id: 'rtx_5090', label: 'RTX 5090 (32 GB · 1,792 GB/s)', vramGb: 32, ramGb: 32, bandwidthGbps: 1792, ramBandwidthGbps: 90, note: 'Tope 32 GB VRAM nativa' },
  { id: 'apple_m4_pro', label: 'Apple M4 Pro Unified (24 GB · 273 GB/s)', vramGb: 24, ramGb: 8, bandwidthGbps: 273, ramBandwidthGbps: 273, note: 'UMA compartida rápida' },
  { id: 'colab_t4', label: 'Colab T4 (16 GB · 320 GB/s)', vramGb: 16, ramGb: 12.7, bandwidthGbps: 320, ramBandwidthGbps: 35, note: '~1.9 CU/h (Gratis/Pro)' },
  { id: 'colab_l4', label: 'Colab L4 (24 GB · 300 GB/s)', vramGb: 24, ramGb: 53, bandwidthGbps: 300, ramBandwidthGbps: 50, note: '~4.8 CU/h (Colab Pro)' },
  { id: 'colab_a100', label: 'Colab A100 (80 GB · 1,935 GB/s)', vramGb: 80, ramGb: 83, bandwidthGbps: 1935, ramBandwidthGbps: 75, note: '~13.0 CU/h' },
  { id: 'colab_h100', label: 'Colab H100 (80 GB · 3,350 GB/s)', vramGb: 80, ramGb: 120, bandwidthGbps: 3350, ramBandwidthGbps: 95, note: '~18.5 CU/h' },
  { id: 'custom', label: 'Personalizada (ajustar sliders abajo)', vramGb: 12, ramGb: 20, bandwidthGbps: 400, ramBandwidthGbps: 70, note: 'Configuración manual' },
];

interface EstimateRow {
  model: ModelRecord;
  quant: QuantEntry;
  estTps: number;
  gpuFractionPct: number;
  requiredTotalGb: number;
  modeLabel: string;
  modeTone: 'green' | 'amber' | 'red';
  fitsTargetEnvelope: boolean;
  secPer1kTokens: number;
}

export function GpuBandwidthEstimator({ models: initialModels, gpuCatalog }: GpuBandwidthEstimatorProps) {
  const { models } = useLiveModels(initialModels);
  const [selectedGpuId, setSelectedGpuId] = useState<string>('rx_6600');
  const [bandwidthGbps, setBandwidthGbps] = useState<number>(224);
  const [vramGb, setVramGb] = useState<number>(8);
  const [systemRamGb, setSystemRamGb] = useState<number>(24);
  const [ramBandwidthGbps, setRamBandwidthGbps] = useState<number>(55);
  const [ctxSize, setCtxSize] = useState<number>(8192);
  const [enforce32Gb, setEnforce32Gb] = useState<boolean>(true);
  const [modelSlugFilter, setModelSlugFilter] = useState<string>('all');

  const mergedPresets = useMemo(() => {
    if (!gpuCatalog?.length) return DEFAULT_GPUS;
    return DEFAULT_GPUS;
  }, [gpuCatalog]);

  const handleSelectGpu = (id: string) => {
    setSelectedGpuId(id);
    const found = mergedPresets.find((g) => g.id === id);
    if (found && id !== 'custom') {
      setBandwidthGbps(found.bandwidthGbps);
      setVramGb(found.vramGb);
      setSystemRamGb(found.ramGb);
      setRamBandwidthGbps(found.ramBandwidthGbps);
    }
  };

  const rows = useMemo(() => {
    const out: EstimateRow[] = [];
    const safeCapRatio = 0.93;
    const usableVramGb = vramGb * safeCapRatio;
    const effectiveCeilingGb = enforce32Gb ? Math.min(32, vramGb + systemRamGb) : vramGb + systemRamGb;

    for (const model of models) {
      if (modelSlugFilter !== 'all' && model.slug !== modelSlugFilter) continue;
      const arch = model.architecture;
      const activeRatio = arch.params_b > 0 ? Math.min(1, Math.max(0.08, arch.active_params_b / arch.params_b)) : 1;

      for (const quant of model.quants) {
        const kv8kGb = quant.vram_kv_8k_mib / 1024;
        const kvScale = ctxSize / 8192;
        const kvGb = kv8kGb * kvScale;
        const computeGb = 0.35 + 0.06 * kvScale;
        const weightsGb = quant.file_size_gb;
        const totalNeededGb = Number((weightsGb + kvGb + computeGb).toFixed(2));
        const activeReadGb = Math.max(0.25, weightsGb * activeRatio + kvGb * 0.35);

        let gpuFrac = 0;
        let modeLabel = 'Excede RAM+VRAM';
        let modeTone: 'green' | 'amber' | 'red' = 'red';
        let estTps = 0;
        const fitsBudget = totalNeededGb <= effectiveCeilingGb;

        if (totalNeededGb <= usableVramGb) {
          gpuFrac = 100;
          modeLabel = '100% VRAM';
          modeTone = 'green';
          // Empirical Roofline efficiency (~0.72) calibrated with measured ratio when hardware matches closely
          const rooflineTps = (bandwidthGbps / activeReadGb) * 0.72;
          const measuredBw = quant.hardware_profile?.memory_bandwidth_gbps;
          if (measuredBw && measuredBw > 0 && quant.tg128_tps > 0) {
            const scaledMeasured = quant.tg128_tps * (bandwidthGbps / measuredBw);
            estTps = 0.55 * rooflineTps + 0.45 * scaledMeasured;
          } else {
            estTps = rooflineTps;
          }
        } else if (fitsBudget && usableVramGb > kvGb + computeGb) {
          const availForWeights = Math.max(0, usableVramGb - kvGb - computeGb);
          const frac = Math.min(0.99, Math.max(0.05, availForWeights / Math.max(0.1, weightsGb)));
          gpuFrac = Math.round(frac * 100);
          modeLabel = `Híbrido (${gpuFrac}% GPU)`;
          modeTone = 'amber';
          // Weighted latency per token: GPU portion at VRAM BW, RAM portion throttled by DDR+PCIe
          const gpuReadGb = activeReadGb * frac;
          const ramReadGb = activeReadGb * (1 - frac);
          const effRamBw = Math.max(20, ramBandwidthGbps * 0.68);
          const timePerTok = gpuReadGb / (bandwidthGbps * 0.72) + ramReadGb / effRamBw;
          estTps = timePerTok > 0 ? 1 / timePerTok : 1.0;
        } else if (fitsBudget) {
          gpuFrac = 0;
          modeLabel = 'CPU / RAM pura';
          modeTone = 'amber';
          estTps = (Math.max(20, ramBandwidthGbps * 0.65) / activeReadGb);
        }

        estTps = Number(Math.max(0, estTps).toFixed(1));
        out.push({
          model,
          quant,
          estTps,
          gpuFractionPct: gpuFrac,
          requiredTotalGb: totalNeededGb,
          modeLabel,
          modeTone,
          fitsTargetEnvelope: fitsBudget,
          secPer1kTokens: estTps > 0 ? Number((1000 / estTps).toFixed(1)) : 0,
        });
      }
    }

    out.sort((a, b) => {
      if (a.fitsTargetEnvelope !== b.fitsTargetEnvelope) return a.fitsTargetEnvelope ? -1 : 1;
      if (a.modeTone !== b.modeTone) {
        const rank = { green: 0, amber: 1, red: 2 };
        return rank[a.modeTone] - rank[b.modeTone];
      }
      return (b.quant.overall_score ?? b.quant.quality_score) - (a.quant.overall_score ?? a.quant.quality_score);
    });
    return out;
  }, [models, bandwidthGbps, vramGb, systemRamGb, ramBandwidthGbps, ctxSize, enforce32Gb, modelSlugFilter]);

  return (
    <div className="rounded-xl border border-slate-200 bg-white p-5 sm:p-7 dark:border-zinc-800 dark:bg-[#111114]">
      <div className="mb-6 flex flex-col gap-3 border-b border-slate-200 pb-5 lg:flex-row lg:items-end lg:justify-between dark:border-zinc-800">
        <div>
          <span className="font-mono-tech text-[10px] font-semibold uppercase tracking-wider text-red-600 dark:text-red-400">
            Roofline Bandwidth Calculator · Estima tok/s reales por GPU &amp; RAM (≤ 32 GB)
          </span>
          <h3 className="mt-1 font-syne text-2xl font-bold text-slate-950 dark:text-white">
            Simulador de Rendimiento por Ancho de Banda y VRAM/RAM
          </h3>
          <p className="mt-1 max-w-3xl text-xs text-slate-600 dark:text-zinc-400">
            El decode de un LLM depende directamente de cuántos bytes de pesos activos + KV cache leen tus GPUs por segundo (<code className="font-mono-tech text-red-600 dark:text-red-300">tok/s ≈ BW_GBps / PesoActivo_GB</code>). Selecciona tu GPU o instancia Colab y ajusta VRAM/RAM.
          </p>
        </div>

        <button
          type="button"
          onClick={() => setEnforce32Gb((v) => !v)}
          className={`rounded-lg border px-3.5 py-2 font-mono-tech text-[11px] font-bold uppercase tracking-wider transition ${
            enforce32Gb
              ? 'border-[#DC2626] bg-[#DC2626] text-white'
              : 'border-slate-200 bg-slate-50 text-slate-700 hover:border-slate-300 dark:border-zinc-700 dark:bg-zinc-900 dark:text-zinc-300'
          }`}
        >
          {enforce32Gb ? '✓ Techo Local ≤ 32 GB Activo' : 'Sin límite 32 GB'}
        </button>
      </div>

      {/* Controls */}
      <div className="mb-6 grid gap-4 rounded-xl border border-slate-200 bg-slate-50 p-4 sm:grid-cols-2 lg:grid-cols-5 dark:border-zinc-800 dark:bg-zinc-900/60">
        <label className="block">
          <span className="font-mono-tech text-[10px] uppercase tracking-wider text-slate-500 dark:text-zinc-400">
            GPU / Colab Preset
          </span>
          <select
            value={selectedGpuId}
            onChange={(e) => handleSelectGpu(e.target.value)}
            className="mt-1.5 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 font-mono-tech text-xs text-slate-900 focus:border-red-500 focus:outline-none dark:border-zinc-700 dark:bg-zinc-950 dark:text-white"
          >
            {mergedPresets.map((g) => (
              <option key={g.id} value={g.id}>
                {g.label}
              </option>
            ))}
          </select>
        </label>

        <label className="block">
          <span className="flex justify-between font-mono-tech text-[10px] uppercase tracking-wider text-slate-500 dark:text-zinc-400">
            <span>Bandwidth GPU</span>
            <strong className="text-red-600 dark:text-red-300">{bandwidthGbps} GB/s</strong>
          </span>
          <input
            type="range"
            min={45}
            max={3400}
            step={10}
            value={bandwidthGbps}
            onChange={(e) => {
              setSelectedGpuId('custom');
              setBandwidthGbps(Number(e.target.value));
            }}
            className="mt-2.5 w-full accent-[#DC2626]"
          />
        </label>

        <label className="block">
          <span className="flex justify-between font-mono-tech text-[10px] uppercase tracking-wider text-slate-500 dark:text-zinc-400">
            <span>VRAM GPU</span>
            <strong className="text-emerald-700 dark:text-emerald-300">{vramGb} GB</strong>
          </span>
          <input
            type="range"
            min={4}
            max={80}
            step={2}
            value={vramGb}
            onChange={(e) => {
              setSelectedGpuId('custom');
              setVramGb(Number(e.target.value));
            }}
            className="mt-2.5 w-full accent-[#DC2626]"
          />
        </label>

        <label className="block">
          <span className="flex justify-between font-mono-tech text-[10px] uppercase tracking-wider text-slate-500 dark:text-zinc-400">
            <span>RAM Sistema (Offload)</span>
            <strong className="text-amber-700 dark:text-amber-300">{systemRamGb} GB</strong>
          </span>
          <input
            type="range"
            min={4}
            max={64}
            step={4}
            value={systemRamGb}
            onChange={(e) => {
              setSelectedGpuId('custom');
              setSystemRamGb(Number(e.target.value));
            }}
            className="mt-2.5 w-full accent-[#DC2626]"
          />
        </label>

        <div className="grid grid-cols-2 gap-2">
          <label className="block">
            <span className="font-mono-tech text-[10px] uppercase tracking-wider text-slate-500 dark:text-zinc-400">
              Contexto
            </span>
            <select
              value={ctxSize}
              onChange={(e) => setCtxSize(Number(e.target.value))}
              className="mt-1.5 w-full rounded-lg border border-slate-300 bg-white px-2.5 py-2 font-mono-tech text-xs text-slate-900 focus:border-red-500 focus:outline-none dark:border-zinc-700 dark:bg-zinc-950 dark:text-white"
            >
              <option value={4096}>4K</option>
              <option value={8192}>8K</option>
              <option value={16384}>16K</option>
              <option value={32768}>32K</option>
            </select>
          </label>
          <label className="block">
            <span className="font-mono-tech text-[10px] uppercase tracking-wider text-slate-500 dark:text-zinc-400">
              Modelo
            </span>
            <select
              value={modelSlugFilter}
              onChange={(e) => setModelSlugFilter(e.target.value)}
              className="mt-1.5 w-full rounded-lg border border-slate-300 bg-white px-2.5 py-2 font-mono-tech text-xs text-slate-900 focus:border-red-500 focus:outline-none dark:border-zinc-700 dark:bg-zinc-950 dark:text-white"
            >
              <option value="all">Todos</option>
              {models.map((m) => (
                <option key={m.slug} value={m.slug}>
                  {m.name}
                </option>
              ))}
            </select>
          </label>
        </div>
      </div>

      {/* Results table */}
      <div className="overflow-x-auto">
        <table className="w-full min-w-[820px] border-collapse text-left text-xs">
          <thead>
            <tr className="border-b border-slate-200 font-mono-tech text-[10px] uppercase tracking-wider text-slate-500 dark:border-zinc-800 dark:text-zinc-400">
              <th className="py-2.5 pr-4">Modelo &amp; Quant (Cuantizador)</th>
              <th className="px-3 py-2.5">Memoria Req. ({ctxSize / 1024}K)</th>
              <th className="px-3 py-2.5">Estrategia GPU/RAM</th>
              <th className="px-3 py-2.5 text-red-600 dark:text-red-400">Estimado tok/s</th>
              <th className="px-3 py-2.5">Tiempo 1K tok</th>
              <th className="px-3 py-2.5">Base Medida</th>
              <th className="px-3 py-2.5 text-right">Puntaje General</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-200 dark:divide-zinc-800">
            {rows.slice(0, 14).map((r) => {
              const badgeCls =
                r.modeTone === 'green'
                  ? 'border-emerald-200 bg-emerald-50 text-emerald-700 dark:border-emerald-500/40 dark:bg-emerald-500/15 dark:text-emerald-300'
                  : r.modeTone === 'amber'
                    ? 'border-amber-200 bg-amber-50 text-amber-700 dark:border-amber-500/40 dark:bg-amber-500/15 dark:text-amber-300'
                    : 'border-red-200 bg-red-50 text-red-700 dark:border-red-500/40 dark:bg-red-500/15 dark:text-red-300';
              return (
                <tr key={`${r.model.slug}::${r.quant.variant_id || r.quant.quant_name}`} className="transition hover:bg-slate-50 dark:hover:bg-zinc-900/60">
                  <td className="py-3 pr-4">
                    <div className="font-syne text-sm font-bold text-slate-950 dark:text-white">
                      {r.model.name}{' '}
                      <span className="font-mono-tech text-xs text-red-600 dark:text-red-300">{r.quant.quant_name}</span>
                    </div>
                    <div className="font-mono-tech text-[10px] text-slate-500 dark:text-zinc-500">
                      {r.quant.quantizer || 'upstream'} · {r.model.architecture.params_b}B
                      {r.model.architecture.is_moe ? ` (${r.model.architecture.active_params_b}B activos)` : ''} · {r.quant.file_size_gb} GB disco
                    </div>
                  </td>
                  <td className="px-3 py-3 font-mono-tech text-slate-700 dark:text-zinc-200">{r.requiredTotalGb.toFixed(2)} GB</td>
                  <td className="px-3 py-3">
                    <span className={`inline-block rounded border px-2 py-0.5 font-mono-tech text-[10px] font-bold ${badgeCls}`}>
                      {r.modeLabel}
                    </span>
                  </td>
                  <td className="px-3 py-3 font-mono-tech text-sm font-bold text-slate-950 dark:text-white">
                    {r.fitsTargetEnvelope ? `${r.estTps.toFixed(1)} tok/s` : '—'}
                  </td>
                  <td className="px-3 py-3 font-mono-tech text-slate-500 dark:text-zinc-400">
                    {r.secPer1kTokens > 0 ? `${r.secPer1kTokens.toFixed(1)}s` : '—'}
                  </td>
                  <td className="px-3 py-3 font-mono-tech text-[11px] text-slate-500 dark:text-zinc-400">
                    {r.quant.tg128_tps} tok/s ({r.quant.hardware_profile?.memory_bandwidth_gbps ?? 300} GB/s)
                  </td>
                  <td className="px-3 py-3 text-right font-mono-tech font-bold text-red-600 dark:text-red-400">
                    {(r.quant.overall_score ?? r.quant.quality_score).toFixed(1)}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
        {rows.length === 0 && (
          <div className="py-6 text-center font-mono-tech text-xs text-slate-500 dark:text-zinc-500">
            Cuando registres modelos en el portal, aquí verás los tok/s estimados para {bandwidthGbps} GB/s · {vramGb} GB VRAM + {systemRamGb} GB RAM.
          </div>
        )}
      </div>
    </div>
  );
}
