import { useEffect, useMemo, useState } from 'react';
import { SITE_CONFIG } from '../config/site.config';
import { buildLiveConfigs, type HardwareBackend, type KvCacheType } from '../lib/configurator';
import { useLiveModels } from '../lib/useLiveBenchmarks';
import type { ModelRecord } from '../lib/types';

interface PlugAndPlayConfiguratorProps {
  models: ModelRecord[];
  initialModelSlug?: string;
  initialQuantName?: string;
  allowModelSwitch?: boolean;
}

const VRAM_OPTIONS = [4, 6, 8, 12, 16, 24, 48];
const CTX_OPTIONS = [4096, 8192, 16384, 32768, 65536];
const KV_OPTIONS: KvCacheType[] = ['f16', 'q8_0', 'q4_0'];
const BACKENDS: { id: HardwareBackend; label: string }[] = [
  { id: 'CUDA', label: 'NVIDIA CUDA' },
  { id: 'VULKAN', label: 'Vulkan (AMD / APU)' },
  { id: 'ROCM', label: 'AMD ROCm (Linux)' },
  { id: 'CPU', label: 'CPU + RAM' },
];

type ExportTab = 'aicli_ps' | 'aicli_bash' | 'llama_server' | 'conf' | 'json' | 'ollama';

export function PlugAndPlayConfigurator({
  models: initialModels,
  initialModelSlug,
  initialQuantName,
  allowModelSwitch = true,
}: PlugAndPlayConfiguratorProps) {
  const { models } = useLiveModels(initialModels);
  const defaultModel = models.find((m) => m.slug === initialModelSlug) || models[0];
  const [selectedSlug, setSelectedSlug] = useState<string>(defaultModel?.slug ?? '');

  useEffect(() => {
    if (!selectedSlug && defaultModel?.slug) {
      setSelectedSlug(defaultModel.slug);
    }
  }, [selectedSlug, defaultModel?.slug]);

  const currentModel = useMemo(
    () => models.find((m) => m.slug === selectedSlug) || models[0],
    [models, selectedSlug]
  );

  const defaultQuantName =
    initialQuantName ||
    currentModel?.sweet_spot_quant ||
    currentModel?.quants[0]?.quant_name ||
    '';

  const [selectedQuantName, setSelectedQuantName] = useState<string>(defaultQuantName);

  useEffect(() => {
    if (!selectedQuantName && defaultQuantName) {
      setSelectedQuantName(defaultQuantName);
    }
  }, [selectedQuantName, defaultQuantName]);

  const currentQuant = useMemo(
    () =>
      currentModel
        ? currentModel.quants.find(
            (q) => (q.variant_id && q.variant_id === selectedQuantName) || q.quant_name === selectedQuantName
          ) ||
          currentModel.quants.find((q) => q.quant_name === currentModel.sweet_spot_quant) ||
          currentModel.quants[0]
        : undefined,
    [currentModel, selectedQuantName]
  );

  const [vramGb, setVramGb] = useState<number>(8);
  const [ctxSize, setCtxSize] = useState<number>(currentQuant?.runtime_config.ctx_size || 8192);
  const [cacheType, setCacheType] = useState<KvCacheType>(
    (currentQuant?.runtime_config.cache_type_k as KvCacheType) || 'q8_0'
  );
  const [backend, setBackend] = useState<HardwareBackend>('CUDA');
  const [activeTab, setActiveTab] = useState<ExportTab>('aicli_ps');
  const [copied, setCopied] = useState(false);

  const origin = typeof window !== 'undefined' ? window.location.origin : SITE_CONFIG.siteUrl;

  const built = useMemo(
    () =>
      currentModel && currentQuant
        ? buildLiveConfigs(currentModel, currentQuant, vramGb, ctxSize, cacheType, cacheType, backend, origin)
        : null,
    [currentModel, currentQuant, vramGb, ctxSize, cacheType, backend, origin]
  );

  const codeToDisplay = useMemo(() => {
    if (!built) return '';
    switch (activeTab) {
      case 'aicli_ps':
        return built.aicliPowerShell;
      case 'aicli_bash':
        return built.aicliBash;
      case 'llama_server':
        return built.llamaArgs;
      case 'conf':
        return built.confText;
      case 'json':
        return built.jsonConfig;
      case 'ollama':
        return built.ollamaModelfile;
    }
  }, [activeTab, built]);

  if (!currentModel || !currentQuant || !built) {
    return (
      <section
        id="plug-and-play"
        className="rounded-xl border border-slate-200 bg-white p-6 text-center sm:p-10 dark:border-zinc-800 dark:bg-[#111114]"
      >
        <span className="font-mono-tech text-[11px] font-semibold uppercase tracking-wider text-red-600 dark:text-red-400">
          PLUG &amp; PLAY CONFIGURATOR // WAITING FOR BENCHMARKS
        </span>
        <h2 className="mt-2 font-syne text-2xl font-bold text-slate-950 dark:text-white">
          Exportador de Presets .conf listo
        </h2>
        <p className="mx-auto mt-2 max-w-xl text-xs text-slate-600 dark:text-zinc-300">
          En cuanto envíes el resultado de tu primer benchmark al portal, aquí se habilitará la calculadora exacta de capas GPU (<code className="font-mono-tech text-emerald-700 dark:text-emerald-300">-ngl</code>), KV cache y descarga directa de <code className="font-mono-tech text-red-600 dark:text-red-300">.conf</code>.
        </p>
      </section>
    );
  }

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(codeToDisplay);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      // Clipboard fallback silently ignored
    }
  };

  const handleDownloadConf = () => {
    const blob = new Blob([built.confText], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = built.confFilename;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleDownloadJson = () => {
    const blob = new Blob([built.jsonConfig], { type: 'application/json;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${currentQuant.file_stem}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const est = built.estimate;
  const statusBadge =
    est.offloadStatus === 'full_gpu'
      ? {
          text: `VERIFICADO // 100% GPU OFFLOAD (-ngl ${est.recommendedNgl})`,
          cls: 'rounded-md border border-emerald-200 bg-emerald-50 text-emerald-700 dark:border-emerald-500/40 dark:bg-emerald-500/20 dark:text-emerald-300',
        }
      : est.offloadStatus === 'hybrid_gpu_ram'
      ? {
          text: `HÍBRIDO GPU+RAM (${est.recommendedNgl}/${currentModel.architecture.num_layers} CAPAS GPU)`,
          cls: 'rounded-md border border-amber-200 bg-amber-50 text-amber-800 dark:border-amber-500/40 dark:bg-amber-500/15 dark:text-amber-300',
        }
      : {
          text: 'VRAM INSUFICIENTE // OFFLOAD CPU O CLOUD',
          cls: 'rounded-md border border-red-200 bg-red-50 text-red-700 dark:border-red-500/50 dark:bg-red-950/40 dark:text-red-300',
        };

  return (
    <section
      id="plug-and-play"
      className="rounded-xl border border-slate-200 bg-white p-6 sm:p-10 dark:border-zinc-800 dark:bg-[#111114]"
    >
      <div className="flex flex-wrap items-start justify-between gap-4 border-b border-slate-200 pb-6 dark:border-zinc-800">
        <div>
          <span className="inline-block rounded-md border border-red-200 bg-red-50 px-3 py-1 font-mono-tech text-[11px] font-semibold uppercase tracking-wider text-red-700 dark:border-red-500/35 dark:bg-red-500/10 dark:text-red-300">
            PLUG &amp; PLAY VERIFICATOR // DEPLOY EXACTO
          </span>
          <h2 className="mt-3 font-syne text-2xl font-bold text-slate-950 sm:text-4xl dark:text-white">
            {currentModel.name} · <span className="text-red-600 dark:text-red-400">{currentQuant.quant_name}</span>
          </h2>
          <p className="mt-2 max-w-2xl text-sm leading-relaxed text-slate-600 dark:text-zinc-300">
            Ajusta tu hardware local para calcular capas exactas (<code className="font-mono-tech text-red-600 dark:text-red-300">-ngl</code>), caché KV (<code className="font-mono-tech font-semibold text-slate-900 dark:text-white">f16 / q8_0 / q4_0</code>) y exportar el comando listo para{' '}
            <code className="font-mono-tech text-emerald-700 dark:text-emerald-300">ai-cli</code> o <code className="font-mono-tech font-semibold text-slate-900 dark:text-white">llama-server</code>.
          </p>
        </div>

        <div className="text-right">
          <div className="font-mono-tech text-[10px] uppercase tracking-widest text-slate-500 dark:text-zinc-400">VRAM ESTIMADA TOTAL</div>
          <div className="mt-1 font-syne text-3xl font-bold text-slate-950 tabular-nums dark:text-white">{est.totalGb} GB</div>
        </div>
      </div>

      {/* Hardware Controls Grid */}
      <div className="mt-6 grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        {allowModelSwitch && (
          <label className="block">
            <span className="mb-1.5 block font-mono-tech text-[11px] uppercase tracking-wider text-slate-500 dark:text-zinc-400">
              Modelo HF
            </span>
            <select
              value={selectedSlug}
              onChange={(e) => {
                const next = models.find((m) => m.slug === e.target.value) || models[0];
                setSelectedSlug(next.slug);
                setSelectedQuantName(next.sweet_spot_quant || next.quants[0].quant_name);
              }}
              className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2.5 font-mono-tech text-xs text-slate-900 focus:border-red-500 focus:outline-none dark:border-zinc-700 dark:bg-zinc-950 dark:text-white"
            >
              {models.map((m) => (
                <option key={m.slug} value={m.slug}>
                  {m.name} ({m.architecture.params_b}B)
                </option>
              ))}
            </select>
          </label>
        )}

        <label className="block">
          <span className="mb-1.5 block font-mono-tech text-[11px] uppercase tracking-wider text-slate-500 dark:text-zinc-400">
            Cuantización GGUF
          </span>
          <select
            value={currentQuant.quant_name}
            onChange={(e) => setSelectedQuantName(e.target.value)}
            className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2.5 font-mono-tech text-xs text-slate-900 focus:border-red-500 focus:outline-none dark:border-zinc-700 dark:bg-zinc-950 dark:text-white"
          >
            {currentModel.quants.map((q) => (
              <option key={q.quant_name} value={q.quant_name}>
                {q.quant_name} ({q.file_size_gb} GB · {q.quality_score}% cal.)
              </option>
            ))}
          </select>
        </label>

        <label className="block">
          <span className="mb-1.5 block font-mono-tech text-[11px] uppercase tracking-wider text-slate-500 dark:text-zinc-400">
            VRAM de tu GPU
          </span>
          <select
            value={vramGb}
            onChange={(e) => setVramGb(Number(e.target.value))}
            className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2.5 font-mono-tech text-xs text-slate-900 focus:border-red-500 focus:outline-none dark:border-zinc-700 dark:bg-zinc-950 dark:text-white"
          >
            {VRAM_OPTIONS.map((gb) => (
              <option key={gb} value={gb}>
                {gb} GB VRAM
              </option>
            ))}
          </select>
        </label>

        <label className="block">
          <span className="mb-1.5 block font-mono-tech text-[11px] uppercase tracking-wider text-slate-500 dark:text-zinc-400">
            Contexto (--ctx-size)
          </span>
          <select
            value={ctxSize}
            onChange={(e) => setCtxSize(Number(e.target.value))}
            className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2.5 font-mono-tech text-xs text-slate-900 focus:border-red-500 focus:outline-none dark:border-zinc-700 dark:bg-zinc-950 dark:text-white"
          >
            {CTX_OPTIONS.filter((c) => c <= currentModel.architecture.context_limit).map((ctx) => (
              <option key={ctx} value={ctx}>
                {ctx.toLocaleString()} tokens ({ctx / 1024}K)
              </option>
            ))}
          </select>
        </label>

        <label className="block">
          <span className="mb-1.5 block font-mono-tech text-[11px] uppercase tracking-wider text-slate-500 dark:text-zinc-400">
            KV Cache (-ctk / -ctv)
          </span>
          <select
            value={cacheType}
            onChange={(e) => setCacheType(e.target.value as KvCacheType)}
            className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2.5 font-mono-tech text-xs text-slate-900 focus:border-red-500 focus:outline-none dark:border-zinc-700 dark:bg-zinc-950 dark:text-white"
          >
            {KV_OPTIONS.map((kv) => (
              <option key={kv} value={kv}>
                {kv} {kv === 'f16' ? '(Máx calidad)' : kv === 'q8_0' ? '(Equilibrado)' : '(Ahorro VRAM)'}
              </option>
            ))}
          </select>
        </label>
      </div>

      {/* Backend Selector Pills */}
      <div className="mt-5 flex flex-wrap items-center gap-2">
        <span className="mr-1 font-mono-tech text-[11px] uppercase tracking-wider text-slate-500 dark:text-zinc-400">Motor:</span>
        {BACKENDS.map((b) => (
          <button
            key={b.id}
            type="button"
            onClick={() => setBackend(b.id)}
            className={`px-3.5 py-1.5 font-mono-tech text-[11px] uppercase tracking-wider transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-red-500 ${
              backend === b.id
                ? 'rounded-lg bg-[#DC2626] font-bold text-white'
                : 'rounded-lg border border-slate-200 bg-slate-50 text-slate-700 hover:bg-slate-100 dark:border-zinc-700 dark:bg-zinc-900 dark:text-zinc-300 dark:hover:bg-zinc-800 dark:hover:text-white'
            }`}
          >
            {b.label}
          </button>
        ))}
      </div>

      {/* Inner Verification & Command Sub-Panel (Section 5.C) */}
      <div
        className="mt-6 space-y-5 rounded-xl border border-slate-200 bg-slate-50 p-5 sm:p-7 dark:border-zinc-800 dark:bg-zinc-900/60"
      >
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 pb-4 dark:border-zinc-800">
          <div className="font-mono-tech text-xs text-slate-500 dark:text-zinc-400">
            PESOS <span className="font-semibold text-slate-900 dark:text-white">{(est.weightsMib / 1024).toFixed(2)} GB</span> · KV{' '}
            <span className="font-semibold text-slate-900 dark:text-white">{est.kvMib.toFixed(0)} MiB</span> · COMPUTE{' '}
            <span className="font-semibold text-slate-900 dark:text-white">{est.computeMib.toFixed(0)} MiB</span>
          </div>

          <span
            className={`px-3 py-1 font-mono-tech text-[11px] font-bold uppercase tracking-wider ${statusBadge.cls}`}
          >
            {statusBadge.text}
          </span>
        </div>

        {/* VRAM Bar */}
        <div className="h-2.5 w-full overflow-hidden rounded-full bg-slate-200 dark:bg-zinc-800">
          <div
            className={`h-full transition-all duration-300 ${
              est.offloadStatus === 'full_gpu'
                ? 'bg-emerald-600 dark:bg-emerald-500'
                : est.offloadStatus === 'hybrid_gpu_ram'
                ? 'bg-amber-400'
                : 'bg-[#DC2626]'
            }`}
            style={{ width: `${Math.min(100, est.usagePct)}%` }}
          />
        </div>

        {est.needsCloudUpgrade && (
          <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-red-200 bg-red-50/70 p-4 dark:border-red-500/35 dark:bg-red-950/25">
            <div className="text-xs text-slate-700 dark:text-zinc-200">
              <strong className="font-syne text-sm text-slate-950 dark:text-white">¿Excede tu GPU de {vramGb} GB?</strong>{' '}
              Lanza <code className="font-mono-tech text-red-600 dark:text-red-300">{currentQuant.gguf_file}</code> con 100% GPU VRAM en nube dedicada:
            </div>
            <div className="flex flex-wrap gap-2">
              <a
                href={SITE_CONFIG.affiliates.runpod.urlTemplate}
                target="_blank"
                rel="noopener noreferrer sponsored"
                className="rounded-lg bg-[#DC2626] px-4 py-2 font-mono-tech text-[11px] font-bold uppercase tracking-wider text-white transition hover:bg-[#b91c1c]"
              >
                {SITE_CONFIG.affiliates.runpod.label} →
              </a>
              <a
                href={SITE_CONFIG.affiliates.vastai.urlTemplate}
                target="_blank"
                rel="noopener noreferrer sponsored"
                className="rounded-lg border border-slate-300 bg-white px-4 py-2 font-mono-tech text-[11px] uppercase tracking-wider text-slate-700 transition hover:border-red-500 dark:border-zinc-700 dark:bg-zinc-900 dark:text-zinc-200"
              >
                {SITE_CONFIG.affiliates.vastai.label}
              </a>
            </div>
          </div>
        )}

        {/* Export Tabs & Chamfer Action Buttons */}
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap gap-1.5 font-mono-tech text-[11px]">
            {(
              [
                ['aicli_ps', 'AI-CLI (PowerShell)'],
                ['aicli_bash', 'AI-CLI (Bash)'],
                ['llama_server', 'llama-server'],
                ['conf', 'Preset .conf'],
                ['json', 'JSON'],
                ['ollama', 'Ollama'],
              ] as [ExportTab, string][]
            ).map(([id, label]) => (
              <button
                key={id}
                type="button"
                onClick={() => setActiveTab(id)}
                className={`border px-3 py-1.5 transition ${
                  activeTab === id
                    ? 'rounded-lg border-[#DC2626] bg-[#DC2626] font-bold text-white'
                    : 'rounded-lg border-slate-200 bg-white text-slate-600 hover:border-slate-300 hover:text-slate-950 dark:border-zinc-700 dark:bg-zinc-900 dark:text-zinc-400 dark:hover:text-white'
                }`}
              >
                {label}
              </button>
            ))}
          </div>

          <div className="flex flex-wrap gap-2">
            <button
              type="button"
              onClick={handleDownloadConf}
              className="rounded-lg border border-emerald-200 bg-emerald-50 px-4 py-2 font-mono-tech text-[11px] font-bold uppercase tracking-wider text-emerald-700 transition hover:bg-emerald-100 dark:border-emerald-500/40 dark:bg-emerald-500/10 dark:text-emerald-300 dark:hover:bg-emerald-500/20"
            >
              ⬇ Descargar .conf
            </button>
            <button
              type="button"
              onClick={handleDownloadJson}
              className="rounded-lg border border-slate-300 bg-white px-3.5 py-2 font-mono-tech text-[11px] uppercase tracking-wider text-slate-700 transition hover:border-red-500 dark:border-zinc-700 dark:bg-zinc-900 dark:text-zinc-200"
            >
              ⬇ JSON
            </button>
            <button
              type="button"
              onClick={handleCopy}
              className="rounded-lg bg-slate-900 px-4 py-2 font-mono-tech text-[11px] font-bold uppercase tracking-wider text-white transition hover:bg-slate-800 dark:bg-white dark:text-black dark:hover:bg-zinc-200"
            >
              {copied ? '✓ Copiado' : 'Copiar Comando'}
            </button>
          </div>
        </div>

        <pre className="max-h-80 overflow-x-auto rounded-xl border border-slate-200 bg-slate-900 p-4 font-mono-tech text-xs leading-relaxed text-zinc-100 dark:border-zinc-800 dark:bg-[#07070A]">
          <code>{codeToDisplay}</code>
        </pre>

        <div className="flex flex-wrap items-center justify-between gap-2 font-mono-tech text-[11px] text-zinc-500">
          <span>
            HF_FILE: <code className="text-slate-700 dark:text-zinc-300">{currentQuant.hf_repo}/{currentQuant.gguf_file}</code>
          </span>
          <a
            href={currentQuant.hf_resolve_url}
            target="_blank"
            rel="noopener noreferrer"
            className="text-red-600 underline hover:text-red-700 dark:text-red-300 dark:hover:text-white"
          >
            Descarga directa GGUF en Hugging Face ↗
          </a>
        </div>
      </div>
    </section>
  );
}
