import { useEffect, useState } from 'react';
import { CHAMFER_PILL } from '../lib/obsidianTheme';
import { useLiveModels } from '../lib/useLiveBenchmarks';
import type { ModelRecord } from '../lib/types';
import { ModelDeepDive } from './ModelDeepDive';

interface DynamicModelPageProps {
  initialModels: ModelRecord[];
}

function readRouteParams(): { slug: string; quant: string } {
  if (typeof window === 'undefined') {
    return { slug: '', quant: '' };
  }
  const parts = window.location.pathname.split('/').filter(Boolean);
  const search = new URLSearchParams(window.location.search);
  const pathSlug = parts[0] === 'models' && parts[1] ? decodeURIComponent(parts[1]) : '';
  const slug = pathSlug || search.get('slug') || '';
  const quant = search.get('quant') || '';
  return { slug, quant };
}

export function DynamicModelPage({ initialModels }: DynamicModelPageProps) {
  const { models, isLive } = useLiveModels(initialModels);
  const [{ slug, quant }, setRoute] = useState<{ slug: string; quant: string }>({
    slug: '',
    quant: '',
  });

  useEffect(() => {
    setRoute(readRouteParams());
  }, []);

  const model = models.find((m) => m.slug === slug) || (!slug && models.length === 1 ? models[0] : undefined);

  useEffect(() => {
    if (!model || typeof document === 'undefined') return;
    document.title = `${model.name} (${model.architecture.params_b}B) — Cuantización GGUF y Presets | AI-Portal`;
    if (window.location.hash) {
      const targetId = window.location.hash.slice(1);
      const timer = window.setTimeout(() => {
        const el = document.getElementById(targetId);
        if (el) el.scrollIntoView({ behavior: 'smooth', block: 'start' });
      }, 80);
      return () => window.clearTimeout(timer);
    }
  }, [model]);

  if (!model) {
    const stillLoading = !isLive && slug !== '';
    return (
      <section className="obsidian-hero-glow border-b border-white/10 bg-[#09090B]">
        <div className="mx-auto max-w-[1380px] px-4 py-16 sm:px-8">
          <a href="/" className="font-mono-tech text-xs text-zinc-400 transition hover:text-red-300">
            ← Volver al Leaderboard
          </a>
          <div className="mt-6 rounded-xl border border-white/10 bg-zinc-950/90 p-8">
            <span className="font-mono-tech text-[11px] uppercase tracking-[0.2em] text-red-400">
              {stillLoading ? 'TELEMETRY NODE // SYNCING' : 'TELEMETRY NODE // NOT FOUND'}
            </span>
            <h1 className="mt-2 font-syne text-2xl font-extrabold text-white sm:text-3xl">
              {stillLoading
                ? `Cargando análisis de ${slug}...`
                : slug
                  ? `No encontramos mediciones para "${slug}"`
                  : 'Selecciona un modelo del Leaderboard'}
            </h1>
            <p className="mt-3 max-w-2xl text-sm text-zinc-400">
              {stillLoading
                ? 'Sincronizando telemetría CUDA, puntuaciones de Vals Index y presets desde /api/benchmarks.'
                : 'Asegúrate de haber ejecutado el benchmark y enviado los resultados con --push-portal.'}
            </p>
            {!stillLoading && (
              <a
                href="/"
                style={{ clipPath: CHAMFER_PILL }}
                className="mt-5 inline-block bg-[#DC2626] px-5 py-2.5 font-mono-tech text-xs font-bold uppercase tracking-wider text-white transition hover:bg-[#b91c1c]"
              >
                Ir al Leaderboard →
              </a>
            )}
          </div>
        </div>
      </section>
    );
  }

  const isVerified = model.measurement_source !== 'seed_demo_calibrated';

  return (
    <>
      <section className="obsidian-hero-glow border-b border-white/10 bg-[#09090B]">
        <div className="mx-auto max-w-[1380px] px-4 py-10 sm:px-8">
          <div className="flex flex-wrap items-center gap-2 font-mono-tech text-xs text-zinc-400">
            <a href="/" className="transition hover:text-red-300">
              ← Leaderboard
            </a>
            <span>/</span>
            <span className="text-zinc-300">{model.creator}</span>
            <span>/</span>
            <span className="text-white">{model.name}</span>
          </div>

          <div className="mt-5 flex flex-col gap-6 lg:flex-row lg:items-end lg:justify-between">
            <div className="max-w-3xl">
              <div className="flex flex-wrap items-center gap-2">
                <span
                  className={`border px-2.5 py-1 font-mono-tech text-[10px] font-bold uppercase tracking-wider ${
                    isVerified
                      ? 'border-emerald-500/45 bg-emerald-500/10 text-emerald-300'
                      : 'border-amber-500/50 bg-amber-500/15 text-amber-300'
                  }`}
                >
                  {isVerified ? '● COLAB CUDA VERIFIED' : '◐ SEED CALIBRATED'}
                </span>
                <span className="border border-white/15 bg-white/5 px-2.5 py-1 font-mono-tech text-[10px] uppercase tracking-wider text-zinc-300">
                  {model.architecture.params_b}B PARAMS · {model.quants.length} QUANTS
                </span>
                {typeof model.best_overall_score === 'number' && (
                  <span className="border border-red-500/40 bg-red-500/10 px-2.5 py-1 font-mono-tech text-[10px] font-bold uppercase tracking-wider text-red-300">
                    PUNTAJE GENERAL {model.best_overall_score.toFixed(1)}/100
                  </span>
                )}
              </div>

              <h1 className="mt-4 font-syne text-3xl font-extrabold tracking-tight text-white sm:text-5xl">
                {model.name}
              </h1>
              <p className="mt-3 text-sm leading-relaxed text-zinc-300 sm:text-base">{model.description}</p>

              <div className="mt-5 flex flex-wrap gap-3 font-mono-tech text-xs">
                {model.hf_base_repo && (
                  <a
                    href={`https://huggingface.co/${model.hf_base_repo}`}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="border border-white/15 bg-white/5 px-3.5 py-2 text-zinc-200 transition hover:border-red-400/50 hover:text-white"
                  >
                    Base: {model.hf_base_repo} ↗
                  </a>
                )}
                {model.hf_gguf_repo && (
                  <a
                    href={`https://huggingface.co/${model.hf_gguf_repo}`}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="border border-red-500/35 bg-red-500/10 px-3.5 py-2 text-red-200 transition hover:bg-red-500/20"
                  >
                    GGUF: {model.hf_gguf_repo} ↗
                  </a>
                )}
              </div>
            </div>

            <div className="grid grid-cols-2 gap-3 font-mono-tech sm:grid-cols-3">
              <div className="rounded-xl border border-white/10 bg-white/[0.03] px-4 py-3">
                <div className="text-[10px] uppercase text-zinc-400">Sweet Spot</div>
                <div className="mt-1 text-base font-extrabold text-red-300">{model.sweet_spot_quant}</div>
              </div>
              <div className="rounded-xl border border-white/10 bg-white/[0.03] px-4 py-3">
                <div className="text-[10px] uppercase text-zinc-400">Geometría KV</div>
                <div className="mt-1 text-base font-extrabold text-white">
                  {model.architecture.num_layers}L · {model.architecture.num_kv_heads}H
                </div>
              </div>
              <div className="rounded-xl border border-white/10 bg-white/[0.03] px-4 py-3">
                <div className="text-[10px] uppercase text-zinc-400">Ctx Máx</div>
                <div className="mt-1 text-base font-extrabold text-emerald-300">
                  {(model.architecture.context_limit / 1024).toFixed(0)}K
                </div>
              </div>
            </div>
          </div>
        </div>
      </section>

      <section className="border-b border-white/10 bg-[#0B0B0E]">
        <div className="mx-auto max-w-[1380px] px-4 py-10 sm:px-8">
          <ModelDeepDive
            key={`${model.slug}-${quant || model.sweet_spot_quant}`}
            model={model}
            initialQuant={quant || undefined}
          />
        </div>
      </section>
    </>
  );
}
