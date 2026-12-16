import { useEffect, useState } from 'react';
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
      <section className="border-b border-slate-200 bg-white dark:border-zinc-800 dark:bg-[#09090B]">
        <div className="mx-auto max-w-[1380px] px-4 py-16 sm:px-8">
          <a href="/" className="font-mono-tech text-xs text-slate-500 transition hover:text-red-600 dark:text-zinc-400 dark:hover:text-red-300">
            ← Volver al Leaderboard
          </a>
          <div className="mt-6 rounded-xl border border-slate-200 bg-slate-50 p-8 dark:border-zinc-800 dark:bg-[#111114]">
            <span className="font-mono-tech text-[11px] font-semibold uppercase tracking-wider text-red-600 dark:text-red-400">
              {stillLoading ? 'Sincronizando modelo...' : 'Modelo no encontrado'}
            </span>
            <h1 className="mt-2 font-syne text-2xl font-bold text-slate-950 sm:text-3xl dark:text-white">
              {stillLoading
                ? `Cargando análisis de ${slug}...`
                : slug
                  ? `No encontramos mediciones para "${slug}"`
                  : 'Selecciona un modelo del Leaderboard'}
            </h1>
            <p className="mt-3 max-w-2xl text-sm text-slate-600 dark:text-zinc-400">
              {stillLoading
                ? 'Sincronizando telemetría CUDA, puntuaciones de Vals Index y presets desde /api/benchmarks.'
                : 'Asegúrate de haber ejecutado el benchmark y enviado los resultados con --push-portal.'}
            </p>
            {!stillLoading && (
              <a
                href="/"
                className="mt-5 inline-block rounded-lg bg-[#DC2626] px-5 py-2.5 font-mono-tech text-xs font-semibold uppercase tracking-wider text-white transition hover:bg-[#b91c1c]"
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
      <section className="border-b border-slate-200 bg-white dark:border-zinc-800 dark:bg-[#09090B]">
        <div className="mx-auto max-w-[1380px] px-4 py-10 sm:px-8">
          <div className="flex flex-wrap items-center gap-2 font-mono-tech text-xs text-slate-500 dark:text-zinc-400">
            <a href="/" className="transition hover:text-red-600 dark:hover:text-red-300">
              ← Leaderboard
            </a>
            <span>/</span>
            <span className="text-slate-700 dark:text-zinc-300">{model.creator}</span>
            <span>/</span>
            <span className="font-semibold text-slate-950 dark:text-white">{model.name}</span>
          </div>

          <div className="mt-5 flex flex-col gap-6 lg:flex-row lg:items-end lg:justify-between">
            <div className="max-w-3xl">
              <div className="flex flex-wrap items-center gap-2">
                <span
                  className={`rounded-md border px-2.5 py-1 font-mono-tech text-[10px] font-semibold uppercase tracking-wider ${
                    isVerified
                      ? 'border-emerald-200 bg-emerald-50 text-emerald-700 dark:border-emerald-500/45 dark:bg-emerald-500/10 dark:text-emerald-300'
                      : 'border-amber-200 bg-amber-50 text-amber-700 dark:border-amber-500/50 dark:bg-amber-500/15 dark:text-amber-300'
                  }`}
                >
                  {isVerified ? '● Colab CUDA Verificado' : '◐ Seed Calibrado'}
                </span>
                <span className="rounded-md border border-slate-200 bg-slate-50 px-2.5 py-1 font-mono-tech text-[10px] uppercase tracking-wider text-slate-700 dark:border-zinc-700 dark:bg-zinc-900 dark:text-zinc-300">
                  {model.architecture.params_b}B PARAMS · {model.quants.length} QUANTS
                </span>
                {typeof model.best_overall_score === 'number' && (
                  <span className="rounded-md border border-red-200 bg-red-50 px-2.5 py-1 font-mono-tech text-[10px] font-bold uppercase tracking-wider text-red-700 dark:border-red-500/40 dark:bg-red-500/10 dark:text-red-300">
                    PUNTAJE GENERAL {model.best_overall_score.toFixed(1)}/100
                  </span>
                )}
              </div>

              <h1 className="mt-4 font-syne text-3xl font-bold tracking-tight text-slate-950 sm:text-5xl dark:text-white">
                {model.name}
              </h1>
              <p className="mt-3 text-sm leading-relaxed text-slate-600 sm:text-base dark:text-zinc-300">
                {model.description}
              </p>

              <div className="mt-5 flex flex-wrap gap-3 font-mono-tech text-xs">
                {model.hf_base_repo && (
                  <a
                    href={`https://huggingface.co/${model.hf_base_repo}`}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="rounded-lg border border-slate-200 bg-slate-50 px-3.5 py-2 text-slate-700 transition hover:border-red-500 hover:text-slate-950 dark:border-zinc-700 dark:bg-zinc-900 dark:text-zinc-200 dark:hover:text-white"
                  >
                    Base: {model.hf_base_repo} ↗
                  </a>
                )}
                {model.hf_gguf_repo && (
                  <a
                    href={`https://huggingface.co/${model.hf_gguf_repo}`}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="rounded-lg border border-red-200 bg-red-50 px-3.5 py-2 text-red-700 transition hover:bg-red-100 dark:border-red-500/35 dark:bg-red-500/10 dark:text-red-200 dark:hover:bg-red-500/20"
                  >
                    GGUF: {model.hf_gguf_repo} ↗
                  </a>
                )}
              </div>
            </div>

            <div className="grid grid-cols-2 gap-3 font-mono-tech sm:grid-cols-3">
              <div className="rounded-xl border border-slate-200 bg-white px-4 py-3 dark:border-zinc-800 dark:bg-zinc-900/70">
                <div className="text-[10px] uppercase text-slate-500 dark:text-zinc-400">Sweet Spot</div>
                <div className="mt-1 text-base font-bold text-red-600 dark:text-red-300">{model.sweet_spot_quant}</div>
              </div>
              <div className="rounded-xl border border-slate-200 bg-white px-4 py-3 dark:border-zinc-800 dark:bg-zinc-900/70">
                <div className="text-[10px] uppercase text-slate-500 dark:text-zinc-400">Geometría KV</div>
                <div className="mt-1 text-base font-bold text-slate-950 dark:text-white">
                  {model.architecture.num_layers}L · {model.architecture.num_kv_heads}H
                </div>
              </div>
              <div className="rounded-xl border border-slate-200 bg-white px-4 py-3 dark:border-zinc-800 dark:bg-zinc-900/70">
                <div className="text-[10px] uppercase text-slate-500 dark:text-zinc-400">Ctx Máx</div>
                <div className="mt-1 text-base font-bold text-emerald-700 dark:text-emerald-300">
                  {(model.architecture.context_limit / 1024).toFixed(0)}K
                </div>
              </div>
            </div>
          </div>
        </div>
      </section>

      <section className="border-b border-slate-200 bg-[#F8FAFC] dark:border-zinc-800 dark:bg-[#0B0B0E]">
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
