import { useMemo, useState } from 'react';
import type { EvalTaskDetailItem, ModelRecord, QuantEntry } from '../lib/types';

interface CodeArenaPlayerProps {
  model: ModelRecord;
  quant: QuantEntry;
}

const SAFE_STORAGE_SHIM = `<script>
(function () {
  try {
    var t = '__probe__';
    window.localStorage.setItem(t, '1');
    window.localStorage.removeItem(t);
  } catch (e) {
    var mem = {};
    var fakeStorage = {
      getItem: function (k) { return Object.prototype.hasOwnProperty.call(mem, k) ? mem[k] : null; },
      setItem: function (k, v) { mem[String(k)] = String(v); },
      removeItem: function (k) { delete mem[String(k)]; },
      clear: function () { mem = {}; },
      key: function (i) { return Object.keys(mem)[i] || null; },
      get length() { return Object.keys(mem).length; }
    };
    try {
      Object.defineProperty(window, 'localStorage', { value: fakeStorage, configurable: true });
      Object.defineProperty(window, 'sessionStorage', { value: fakeStorage, configurable: true });
    } catch (_) {}
  }
})();
</script>`;

function injectSafeStorageShim(rawHtml: string): string {
  if (!rawHtml) return '';
  if (/<head[^>]*>/i.test(rawHtml)) {
    return rawHtml.replace(/<head[^>]*>/i, (m) => `${m}\n${SAFE_STORAGE_SHIM}`);
  }
  if (/<html[^>]*>/i.test(rawHtml)) {
    return rawHtml.replace(/<html[^>]*>/i, (m) => `${m}\n<head>${SAFE_STORAGE_SHIM}</head>`);
  }
  return `${SAFE_STORAGE_SHIM}\n${rawHtml}`;
}

interface MissingArenaNotice {
  tone: 'error' | 'amber';
  title: string;
  detail: string;
  rerunLabel: string;
}

function describeMissingArenaOutput(task: EvalTaskDetailItem, modelName: string, isPlayableHtml: boolean): MissingArenaNotice {
  const err = (task.error || '').trim();
  const outTok = (task.output_tokens ?? 0).toLocaleString();
  if (err.startsWith('UNCLOSED_THINK')) {
    return {
      tone: 'error',
      title: 'Paila — fue culpa del modelo: sobrepensó tanto que nunca dio un resultado (UNCLOSED_THINK)',
      detail: `${modelName} consumió ${outTok} tokens pensando dentro de <think> hasta agotar toda la ventana de contexto sin cerrar </think> ni emitir ${isPlayableHtml ? 'HTML jugable' : 'código final'}.`,
      rerunLabel: 'Si quieres darle otra oportunidad puntual sin repetir todo el benchmark:',
    };
  }
  if (err.startsWith('REPEAT_LOOP')) {
    return {
      tone: 'error',
      title: 'Paila — fue culpa del modelo: entró en bucle infinito y nunca respondió (REPEAT_LOOP)',
      detail: `${modelName} repitió los mismos tokens en bucle tras ${outTok} tokens y fue abortado antes de entregar ${isPlayableHtml ? 'un juego jugable' : 'una respuesta válida'}.`,
      rerunLabel: 'Si quieres darle otra oportunidad puntual sin repetir todo el benchmark:',
    };
  }
  if (err || (!task.passed && (task.score ?? 0) === 0)) {
    return {
      tone: 'error',
      title: `El modelo falló la prueba antes de generar un resultado (${err || '0/100'})`,
      detail: `No fue fallo de captura del portal: ${modelName} no produjo una salida ejecutable válida en esta prueba.`,
      rerunLabel: 'Para reintentar únicamente esta prueba sin repetir el resto:',
    };
  }
  return {
    tone: 'amber',
    title: 'Este benchmark se corrió antes de habilitar el guardado del HTML jugable.',
    detail: `Puedes ver su evaluación automática abajo, o capturar únicamente esta prueba jugable en ~20 segundos sin repetir las pruebas completas usando --rerun-task ${task.id}:`,
    rerunLabel: '',
  };
}

function InteractiveHtmlTaskCard({
  task,
  model,
  quant,
}: {
  task: EvalTaskDetailItem;
  model: ModelRecord;
  quant: QuantEntry;
}) {
  const [runNonce, setRunNonce] = useState(0);
  const [showSource, setShowSource] = useState(false);
  const [copiedHtml, setCopiedHtml] = useState(false);
  const [copiedCmd, setCopiedCmd] = useState(false);

  const hasHtml = Boolean(task.artifact_html && task.artifact_html.trim().length > 0);
  const hasAnyArtifact = hasHtml || Boolean(task.artifact_html_url);
  const safeDoc = useMemo(() => (hasHtml ? injectSafeStorageShim(task.artifact_html || '') : ''), [hasHtml, task.artifact_html]);

  const rerunCmd = `python3 -m runner.colab_run_and_push --hf-repo ${quant.hf_repo} --quants ${quant.gguf_file} --name "${model.name}" --slug ${model.slug} --rerun-task ${task.id} --setup-llama`;

  const openInNewTab = () => {
    if (hasHtml && task.artifact_html) {
      const blob = new Blob([task.artifact_html], { type: 'text/html;charset=utf-8' });
      const url = URL.createObjectURL(blob);
      window.open(url, '_blank', 'noopener,noreferrer');
      window.setTimeout(() => URL.revokeObjectURL(url), 10000);
      return;
    }
    if (task.artifact_html_url) {
      window.open(task.artifact_html_url, '_blank', 'noopener,noreferrer');
    }
  };

  const copySource = () => {
    if (!task.artifact_html) return;
    void navigator.clipboard?.writeText(task.artifact_html);
    setCopiedHtml(true);
    window.setTimeout(() => setCopiedHtml(false), 1800);
  };

  const copyRerunCmd = () => {
    void navigator.clipboard?.writeText(rerunCmd);
    setCopiedCmd(true);
    window.setTimeout(() => setCopiedCmd(false), 1800);
  };

  return (
    <div className="chamfer-panel-frame">
      <div className="chamfer-panel-inner p-4 sm:p-5">
      <div className="flex flex-wrap items-start justify-between gap-3 border-b border-slate-200 pb-3.5 dark:border-zinc-800">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <span className="rounded border border-red-200 bg-red-50 px-2 py-0.5 font-mono-tech text-[10px] font-bold uppercase text-red-700 dark:border-red-500/35 dark:bg-red-500/10 dark:text-red-300">
              HTML5 INTERACTIVO
            </span>
            <h3 className="font-syne text-base font-bold text-slate-950 dark:text-white">{task.id}</h3>
            <span
              className={`rounded border px-2 py-0.5 font-mono-tech text-[10px] font-bold uppercase ${
                task.passed
                  ? 'border-emerald-200 bg-emerald-50 text-emerald-700 dark:border-emerald-500/40 dark:bg-emerald-500/15 dark:text-emerald-300'
                  : 'border-amber-200 bg-amber-50 text-amber-800 dark:border-amber-500/40 dark:bg-amber-500/15 dark:text-amber-300'
              }`}
            >
              {task.passed ? 'PASS' : task.error || 'FAIL'} · {typeof task.score === 'number' ? `${task.score.toFixed(0)}/100` : '—'}
            </span>
          </div>
          <p className="mt-1 font-mono-tech text-[11px] text-slate-500 dark:text-zinc-400">
            In: {task.input_tokens ?? 0} tok · Out: {task.output_tokens ?? 0} tok ·{' '}
            {typeof task.latency_s === 'number' ? `${task.latency_s.toFixed(1)}s` : '—'} ·{' '}
            {typeof task.cost_usd_1_5 === 'number' ? `$${task.cost_usd_1_5.toFixed(5)}` : '—'}
          </p>
        </div>

        {hasAnyArtifact && (
          <div className="flex flex-wrap gap-2 font-mono-tech text-[11px]">
            <button
              type="button"
              onClick={() => setRunNonce((n) => n + 1)}
              className="chamfer-btn bg-[#DC2626] px-3.5 py-1.5 font-semibold text-white transition hover:bg-[#b91c1c]"
            >
              ↻ Reiniciar Juego
            </button>
            {hasHtml && (
              <button
                type="button"
                onClick={() => setShowSource((v) => !v)}
                className="chamfer-btn bg-slate-200 px-3.5 py-1.5 font-medium text-slate-800 transition hover:bg-slate-300 dark:bg-zinc-800 dark:text-zinc-200 dark:hover:bg-zinc-700"
              >
                {showSource ? 'Ocultar Código' : '</> Ver Código'}
              </button>
            )}
            <button
              type="button"
              onClick={openInNewTab}
              className="chamfer-btn bg-slate-200 px-3.5 py-1.5 font-medium text-slate-800 transition hover:bg-slate-300 dark:bg-zinc-800 dark:text-zinc-200 dark:hover:bg-zinc-700"
            >
              ↗ Abrir aparte
            </button>
          </div>
        )}
      </div>

      {/* Playable Sandbox Iframe */}
      {hasAnyArtifact ? (
        <div className="mt-4 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-600 dark:text-zinc-400">
            <span>
              Haz clic dentro del recuadro para activar teclado (<code className="font-mono-tech">Flechas / WASD</code>) o usa los controles táctiles generados por el modelo.
            </span>
            <span className="font-mono-tech text-[10px] uppercase text-emerald-700 dark:text-emerald-400">
              Sandbox aislado (allow-scripts)
            </span>
          </div>

          <div className="chamfer-panel-frame overflow-hidden">
            <iframe
              key={`${task.id}-${runNonce}`}
              title={`Demo interactiva ${task.id} (${model.name} ${quant.quant_name})`}
              sandbox="allow-scripts"
              srcDoc={hasHtml ? safeDoc : undefined}
              src={!hasHtml ? task.artifact_html_url : undefined}
              className="h-[520px] w-full border-0 bg-black"
            />
          </div>

          {showSource && hasHtml && (
            <div className="chamfer-panel-frame">
              <div className="chamfer-panel-inner !bg-slate-900 p-4 dark:!bg-[#07070A]">
              <div className="mb-2 flex items-center justify-between font-mono-tech text-[11px] text-zinc-400">
                <span>HTML generado por {model.name} ({quant.quant_name})</span>
                <button
                  type="button"
                  onClick={copySource}
                  className="chamfer-pill bg-white px-2.5 py-1 text-[10px] font-bold text-slate-900 hover:bg-zinc-200"
                >
                  {copiedHtml ? '✓ Copiado' : 'Copiar HTML'}
                </button>
              </div>
              <pre className="max-h-72 overflow-auto font-mono-tech text-[11px] leading-relaxed text-zinc-200">
                {task.artifact_html}
              </pre>
              </div>
            </div>
          )}
        </div>
      ) : (
        (() => {
          const notice = describeMissingArenaOutput(task, model.name, true);
          const isErrorTone = notice.tone === 'error';
          return (
            <div
              className={`chamfer-panel-frame mt-4 ${
                isErrorTone ? '!bg-red-300 dark:!bg-red-500/45' : '!bg-amber-300 dark:!bg-amber-500/40'
              }`}
            >
              <div
                className={`chamfer-panel-inner p-4 text-xs ${
                  isErrorTone
                    ? '!bg-red-50/90 text-red-950 dark:!bg-red-950/35 dark:text-red-200'
                    : '!bg-amber-50/90 text-amber-900 dark:!bg-amber-950/30 dark:text-amber-200'
                }`}
              >
                <div className="font-semibold">{notice.title}</div>
                <p className="mt-1 leading-relaxed">{notice.detail}</p>
                {notice.rerunLabel && (
                  <p className="mt-2 text-[11px] opacity-85">{notice.rerunLabel}</p>
                )}
                <div className="mt-2 flex flex-wrap items-center gap-2">
                  <code
                    className={`flex-1 overflow-x-auto rounded border bg-white px-3 py-2 font-mono-tech text-[11px] text-slate-800 dark:border-zinc-700 dark:bg-zinc-950 dark:text-zinc-200 ${
                      isErrorTone ? 'border-red-200' : 'border-amber-200'
                    }`}
                  >
                    {rerunCmd}
                  </code>
                  <button
                    type="button"
                    onClick={copyRerunCmd}
                    className={`chamfer-btn px-3.5 py-2 font-mono-tech text-[11px] font-semibold text-white ${
                      isErrorTone
                        ? 'bg-red-700 hover:bg-red-800 dark:bg-red-500 dark:text-slate-950'
                        : 'bg-amber-700 hover:bg-amber-800 dark:bg-amber-500 dark:text-slate-950'
                    }`}
                  >
                    {copiedCmd ? '✓ Copiado' : 'Copiar'}
                  </button>
                </div>
              </div>
            </div>
          );
        })()
      )}

      {/* Automated Verifier Diagnostics */}
      {((task.passed_checks && task.passed_checks.length > 0) ||
        (task.failed_checks && task.failed_checks.length > 0)) && (
        <div className="mt-4 grid gap-3 sm:grid-cols-2">
          {task.passed_checks && task.passed_checks.length > 0 && (
            <div className="rounded-lg border border-emerald-200 bg-white p-3 dark:border-emerald-500/25 dark:bg-zinc-950">
              <div className="font-mono-tech text-[10px] font-bold uppercase text-emerald-700 dark:text-emerald-400">
                Checks aprobados ({task.passed_checks.length})
              </div>
              <ul className="mt-1.5 space-y-1 font-mono-tech text-[11px] text-slate-700 dark:text-zinc-300">
                {task.passed_checks.map((c, idx) => (
                  <li key={idx}>✓ {c}</li>
                ))}
              </ul>
            </div>
          )}

          {task.failed_checks && task.failed_checks.length > 0 && (
            <div className="rounded-lg border border-red-200 bg-white p-3 dark:border-red-500/25 dark:bg-zinc-950">
              <div className="font-mono-tech text-[10px] font-bold uppercase text-red-700 dark:text-red-400">
                Checks fallidos ({task.failed_checks.length})
              </div>
              <ul className="mt-1.5 space-y-1 font-mono-tech text-[11px] text-slate-700 dark:text-zinc-300">
                {task.failed_checks.map((c, idx) => (
                  <li key={idx}>✗ {c}</li>
                ))}
              </ul>
            </div>
          )}
        </div>
      )}
      </div>
    </div>
  );
}

function PythonSuiteTaskCard({ task, modelName }: { task: EvalTaskDetailItem; modelName: string }) {
  const [showCode, setShowCode] = useState(false);
  const [copied, setCopied] = useState(false);
  const err = (task.error || '').trim();
  const modelBlameNotice =
    !task.artifact_code && (err.startsWith('UNCLOSED_THINK') || err.startsWith('REPEAT_LOOP'))
      ? describeMissingArenaOutput(task, modelName, false)
      : null;

  const copyCode = () => {
    if (!task.artifact_code) return;
    void navigator.clipboard?.writeText(task.artifact_code);
    setCopied(true);
    window.setTimeout(() => setCopied(false), 1800);
  };

  return (
    <div className="chamfer-panel-frame">
      <div className="chamfer-panel-inner p-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2">
          <span className="rounded border border-blue-200 bg-blue-50 px-2 py-0.5 font-mono-tech text-[10px] font-bold uppercase text-blue-700 dark:border-blue-500/35 dark:bg-blue-500/10 dark:text-blue-300">
            PYTHON / SQL
          </span>
          <span className="font-syne text-sm font-bold text-slate-950 dark:text-white">{task.id}</span>
          <span
            className={`rounded border px-2 py-0.5 font-mono-tech text-[10px] font-bold uppercase ${
              task.passed
                ? 'border-emerald-200 bg-emerald-50 text-emerald-700 dark:border-emerald-500/40 dark:bg-emerald-500/15 dark:text-emerald-300'
                : 'border-red-200 bg-red-50 text-red-700 dark:border-red-500/40 dark:bg-red-500/15 dark:text-red-300'
            }`}
          >
            {task.passed ? 'PASS' : task.error || 'FAIL'}
            {typeof task.score === 'number' ? ` · ${task.score.toFixed(0)}/100` : ''}
          </span>
        </div>

        <div className="flex items-center gap-2 font-mono-tech text-[11px] text-slate-500 dark:text-zinc-400">
          <span>{typeof task.latency_s === 'number' ? `${task.latency_s.toFixed(1)}s` : ''}</span>
          {task.artifact_code && (
            <button
              type="button"
              onClick={() => setShowCode((v) => !v)}
              className="chamfer-pill bg-slate-200 px-3 py-1 text-[11px] font-medium text-slate-800 transition hover:bg-slate-300 dark:bg-zinc-800 dark:text-zinc-200 dark:hover:bg-zinc-700"
            >
              {showCode ? 'Ocultar código' : '</> Ver Python'}
            </button>
          )}
        </div>
      </div>

      {(task.passed_checks?.length || task.failed_checks?.length) ? (
        <div className="mt-2.5 flex flex-wrap gap-1.5 font-mono-tech text-[10px]">
          {(task.passed_checks || []).map((c, idx) => (
            <span
              key={`ok-${idx}`}
              className="rounded border border-emerald-200 bg-emerald-50 px-2 py-0.5 text-emerald-800 dark:border-emerald-500/30 dark:bg-emerald-500/10 dark:text-emerald-300"
            >
              ✓ {c}
            </span>
          ))}
          {(task.failed_checks || []).map((c, idx) => (
            <span
              key={`bad-${idx}`}
              className="rounded border border-red-200 bg-red-50 px-2 py-0.5 text-red-800 dark:border-red-500/30 dark:bg-red-500/10 dark:text-red-300"
            >
              ✗ {c}
            </span>
          ))}
        </div>
      ) : null}

      {modelBlameNotice && (
        <div className="mt-2.5 rounded border border-red-200 bg-red-50/90 px-3 py-2 text-[11px] text-red-900 dark:border-red-500/35 dark:bg-red-950/35 dark:text-red-200">
          <div className="font-semibold">{modelBlameNotice.title}</div>
          <div className="mt-0.5 opacity-90">{modelBlameNotice.detail}</div>
        </div>
      )}

      {showCode && task.artifact_code && (
        <div className="mt-3 rounded-lg border border-slate-200 bg-slate-900 p-3 dark:border-zinc-700 dark:bg-[#07070A]">
          <div className="mb-1.5 flex items-center justify-between font-mono-tech text-[10px] text-zinc-400">
            <span>Código generado</span>
            <button
              type="button"
              onClick={copyCode}
              className="rounded bg-white px-2 py-0.5 font-bold text-slate-900 hover:bg-zinc-200"
            >
              {copied ? '✓ Copiado' : 'Copiar'}
            </button>
          </div>
          <pre className="max-h-64 overflow-auto font-mono-tech text-[11px] text-zinc-200">
            {task.artifact_code}
          </pre>
        </div>
      )}
      </div>
    </div>
  );
}

export function CodeArenaPlayer({ model, quant }: CodeArenaPlayerProps) {
  const tasks = quant.eval_tasks_detail || [];
  const interactiveTasks = tasks.filter(
    (t) =>
      Boolean(t.artifact_html) ||
      Boolean(t.artifact_html_url) ||
      t.check_type === 'snake_arena_html' ||
      t.check_type === 'web_arena_html',
  );
  const codeTasks = tasks.filter(
    (t) =>
      !interactiveTasks.includes(t) &&
      (Boolean(t.artifact_code) ||
        t.check_type === 'python_suite_exec' ||
        t.check_type === 'python_exec' ||
        t.check_type === 'sqlite_exec'),
  );

  if (interactiveTasks.length === 0 && codeTasks.length === 0) {
    return null;
  }

  return (
    <section id="code-arena" className="chamfer-card-frame">
      <div className="chamfer-card-inner p-5 sm:p-7">
      <div className="mb-5 border-b border-slate-200 pb-4 dark:border-zinc-800">
        <span className="font-mono-tech text-[10px] font-semibold uppercase tracking-wider text-red-600 dark:text-red-400">
          Arena de Código Ejecutable &amp; Juegos HTML5 · {quant.quant_name} ({quant.quantizer || 'upstream'})
        </span>
        <h2 className="mt-1 font-syne text-xl font-bold text-slate-950 dark:text-white">
          Demos Jugables &amp; Salidas de Código en Vivo
        </h2>
        <p className="mt-1 text-xs text-slate-600 dark:text-zinc-400">
          Prueba directamente en tu navegador el código interactivo generado por {model.name} e inspecciona los checks automáticos de ejecución.
        </p>
      </div>

      <div className="space-y-5">
        {interactiveTasks.map((t) => (
          <InteractiveHtmlTaskCard key={t.id} task={t} model={model} quant={quant} />
        ))}

        {codeTasks.length > 0 && (
          <div className="grid gap-3 md:grid-cols-2">
            {codeTasks.map((t) => (
              <PythonSuiteTaskCard key={t.id} task={t} modelName={model.name} />
            ))}
          </div>
        )}
      </div>
      </div>
    </section>
  );
}
