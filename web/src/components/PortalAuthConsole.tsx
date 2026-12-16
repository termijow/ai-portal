import { useCallback, useEffect, useState } from 'react';
import type { FormEvent } from 'react';

interface AuthSessionState {
  auth_enforced: boolean;
  admin_configured: boolean;
  authenticated: boolean;
  username: string | null;
}

interface IssuedTokenRecord {
  id: string;
  label: string;
  prefix: string;
  created_at: string;
  last_used_at: string | null;
  revoked: boolean;
}

interface PortalAuthConsoleProps {
  siteUrl: string;
}

export function PortalAuthConsole({ siteUrl }: PortalAuthConsoleProps) {
  const [session, setSession] = useState<AuthSessionState | null>(null);
  const [tokens, setTokens] = useState<IssuedTokenRecord[]>([]);
  const [loading, setLoading] = useState(true);
  const [username, setUsername] = useState('');
  const [password, setPassword] = useState('');
  const [authError, setAuthError] = useState('');
  const [submitting, setSubmitting] = useState(false);

  const [newLabel, setNewLabel] = useState('runner-gpu-batch');
  const [newlyCreatedToken, setNewlyCreatedToken] = useState<string>('');
  const [copiedToken, setCopiedToken] = useState(false);
  const [copiedCmd, setCopiedCmd] = useState(false);
  const [tokenMsg, setTokenMsg] = useState('');

  const fetchTokens = useCallback(async () => {
    try {
      const res = await fetch('/api/auth/tokens', { credentials: 'include' });
      if (!res.ok) return;
      const data = await res.json();
      setTokens(Array.isArray(data.tokens) ? data.tokens : []);
    } catch {
      // Static build preview or offline
    }
  }, []);

  const refreshSession = useCallback(async () => {
    setLoading(true);
    try {
      const res = await fetch('/api/auth/session', { credentials: 'include' });
      if (res.ok) {
        const data: AuthSessionState = await res.json();
        setSession(data);
        if (data.authenticated) {
          await fetchTokens();
        } else {
          setTokens([]);
        }
      }
    } catch {
      setSession(null);
    } finally {
      setLoading(false);
    }
  }, [fetchTokens]);

  useEffect(() => {
    void refreshSession();
  }, [refreshSession]);

  const handleLogin = async (e: FormEvent) => {
    e.preventDefault();
    setAuthError('');
    setSubmitting(true);
    try {
      const res = await fetch('/api/auth/login', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        credentials: 'include',
        body: JSON.stringify({ username, password }),
      });
      const data = await res.json();
      if (!res.ok) {
        setAuthError(data.error || 'No se pudo iniciar sesión');
        return;
      }
      setPassword('');
      await refreshSession();
    } catch {
      setAuthError('Error de red al conectar con /api/auth/login');
    } finally {
      setSubmitting(false);
    }
  };

  const handleLogout = async () => {
    await fetch('/api/auth/logout', { method: 'POST', credentials: 'include' });
    setNewlyCreatedToken('');
    await refreshSession();
  };

  const handleCreateToken = async (e: FormEvent) => {
    e.preventDefault();
    setTokenMsg('');
    try {
      const res = await fetch('/api/auth/tokens', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        credentials: 'include',
        body: JSON.stringify({ label: newLabel || 'runner' }),
      });
      const data = await res.json();
      if (!res.ok) {
        setTokenMsg(data.error || 'No se pudo emitir la API key');
        return;
      }
      setNewlyCreatedToken(String(data.token || ''));
      setTokenMsg('Token emitido. Cópialo ahora: no se volverá a mostrar completo.');
      await fetchTokens();
    } catch {
      setTokenMsg('Error de conexión al generar el token.');
    }
  };

  const handleRevoke = async (id: string) => {
    const res = await fetch('/api/auth/tokens/revoke', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      credentials: 'include',
      body: JSON.stringify({ id }),
    });
    if (res.ok) {
      await fetchTokens();
    }
  };

  const copyString = (txt: string, which: 'token' | 'cmd') => {
    void navigator.clipboard?.writeText(txt);
    if (which === 'token') {
      setCopiedToken(true);
      window.setTimeout(() => setCopiedToken(false), 1800);
    } else {
      setCopiedCmd(true);
      window.setTimeout(() => setCopiedCmd(false), 1800);
    }
  };

  const runnerCmd = newlyCreatedToken
    ? `python3 -m runner.colab_run_and_push --queue runner/batches/v1_batch1.json --setup-llama --server-url ${siteUrl} --api-key ${newlyCreatedToken}`
    : `export AI_PORTAL_API_KEY="TU_TOKEN_AIP" && ai arena --suite vals --push-portal`;

  return (
    <div className="space-y-6">
      {/* Auth Status Banner */}
      <div className="chamfer-panel-frame">
        <div
          className={`chamfer-panel-inner flex flex-wrap items-center justify-between gap-3 px-4 py-3 font-mono-tech text-xs ${
            session?.auth_enforced
              ? '!bg-emerald-50 text-emerald-900 dark:!bg-emerald-950/25 dark:text-emerald-200'
              : '!bg-amber-50 text-amber-900 dark:!bg-amber-950/25 dark:text-amber-200'
          }`}
        >
          <div className="flex items-center gap-2.5">
            <span
              className={`h-2.5 w-2.5 rounded-full ${
                session?.auth_enforced ? 'bg-emerald-500' : 'bg-amber-500'
              }`}
            />
            <span>
              {loading
                ? 'Verificando estado de autenticación en el servidor...'
                : session?.auth_enforced
                  ? 'PROTECCIÓN ACTIVA: POST /api/benchmarks/submit exige Bearer Token o sesión iniciada.'
                  : 'MODO ABIERTO TEMPORAL (AI_PORTAL_REQUIRE_AUTH=0): El endpoint sigue aceptando envíos de benchmarks activos en curso hasta que habilites el bloqueo en deploy/.env.'}
            </span>
          </div>
          <span className="chamfer-badge bg-white px-2.5 py-1 text-[10px] font-bold uppercase text-slate-800 dark:bg-zinc-900 dark:text-zinc-200">
            {session?.admin_configured ? 'Credenciales OK' : 'Pendiente .env Admin'}
          </span>
        </div>
      </div>

      {/* Main Auth / Admin Card */}
      <div className="chamfer-card-frame">
        <div className="chamfer-card-inner p-6 sm:p-10">
          {!session?.authenticated ? (
            <div className="grid gap-8 lg:grid-cols-12">
              <div className="lg:col-span-6">
                <span className="chamfer-pill inline-block bg-red-50 px-3 py-1 font-mono-tech text-[11px] font-semibold uppercase tracking-wider text-red-700 dark:bg-red-500/15 dark:text-red-300">
                  Portal Auth · Acceso Administrativo
                </span>
                <h1 className="mt-4 font-syne text-3xl font-bold text-slate-950 dark:text-white">
                  Iniciar Sesión para Emitir API Keys
                </h1>
                <p className="mt-3 text-sm leading-relaxed text-slate-600 dark:text-zinc-300">
                  Cuando actives <code className="font-mono-tech text-red-600 dark:text-red-400">AI_PORTAL_REQUIRE_AUTH=1</code>, ningún usuario externo podrá enviar o sobrescribir resultados sin un token válido <code className="font-mono-tech">aip_...</code> emitido desde esta consola o tu clave maestra del servidor.
                </p>

                {!session?.admin_configured && (
                  <div className="mt-5 chamfer-panel-frame">
                    <div className="chamfer-panel-inner space-y-2 p-4 text-xs text-slate-700 dark:text-zinc-300">
                      <div className="font-mono-tech text-[11px] font-bold uppercase text-red-600 dark:text-red-400">
                        Cómo activar la autenticación cuando termine tu benchmark actual:
                      </div>
                      <p>1. Genera tu hash seguro PBKDF2 en el servidor:</p>
                      <pre className="overflow-x-auto bg-slate-900 p-2.5 font-mono-tech text-[11px] text-emerald-300 dark:bg-black">
                        python3 -m server.app --hash-password &quot;TuClaveSegura&quot;
                      </pre>
                      <p>
                        2. Añade en <code className="font-mono-tech">deploy/.env</code>:{' '}
                        <code className="font-mono-tech">AI_PORTAL_REQUIRE_AUTH=1</code>,{' '}
                        <code className="font-mono-tech">AI_PORTAL_ADMIN_USER=admin</code>,{' '}
                        <code className="font-mono-tech">AI_PORTAL_ADMIN_PASSWORD_HASH=...</code> y{' '}
                        <code className="font-mono-tech">AI_PORTAL_SESSION_SECRET=...</code> y recrea el contenedor.
                      </p>
                    </div>
                  </div>
                )}
              </div>

              <form onSubmit={handleLogin} className="lg:col-span-6">
                <div className="chamfer-panel-frame">
                  <div className="chamfer-panel-inner space-y-4 p-6">
                    <div>
                      <label className="block font-mono-tech text-[11px] uppercase tracking-wider text-slate-600 dark:text-zinc-400">
                        Usuario Admin
                        <input
                          type="text"
                          value={username}
                          onChange={(e) => setUsername(e.target.value)}
                          placeholder="usuario o correo"
                          required
                          autoComplete="username"
                          className="mt-1.5 w-full border border-slate-300 bg-white px-3.5 py-2.5 font-mono-tech text-sm text-slate-950 focus:border-red-500 focus:outline-none dark:border-zinc-700 dark:bg-zinc-950 dark:text-white"
                        />
                      </label>
                    </div>

                    <div>
                      <label className="block font-mono-tech text-[11px] uppercase tracking-wider text-slate-600 dark:text-zinc-400">
                        Contraseña
                        <input
                          type="password"
                          value={password}
                          onChange={(e) => setPassword(e.target.value)}
                          required
                          autoComplete="current-password"
                          className="mt-1.5 w-full border border-slate-300 bg-white px-3.5 py-2.5 font-mono-tech text-sm text-slate-950 focus:border-red-500 focus:outline-none dark:border-zinc-700 dark:bg-zinc-950 dark:text-white"
                        />
                      </label>
                    </div>

                    {authError && (
                      <div className="border border-red-300 bg-red-50 px-3 py-2 font-mono-tech text-xs text-red-700 dark:border-red-500/40 dark:bg-red-950/30 dark:text-red-300">
                        {authError}
                      </div>
                    )}

                    <button
                      type="submit"
                      disabled={submitting}
                      className="chamfer-btn w-full bg-[#DC2626] px-5 py-3 font-mono-tech text-xs font-bold uppercase tracking-wider text-white transition hover:bg-[#b91c1c] disabled:opacity-60"
                    >
                      {submitting ? 'Verificando...' : 'Entrar al Portal Admin →'}
                    </button>
                  </div>
                </div>
              </form>
            </div>
          ) : (
            <div className="space-y-6">
              <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-200 pb-4 dark:border-zinc-800">
                <div>
                  <span className="chamfer-pill inline-block bg-emerald-50 px-3 py-1 font-mono-tech text-[11px] font-bold uppercase text-emerald-700 dark:bg-emerald-500/15 dark:text-emerald-300">
                    Sesión Activa · {session.username}
                  </span>
                  <h1 className="mt-2 font-syne text-2xl font-bold text-slate-950 dark:text-white">
                    Gestión de Tokens para Envío de Benchmarks
                  </h1>
                </div>
                <button
                  type="button"
                  onClick={handleLogout}
                  className="chamfer-btn bg-slate-200 px-4 py-2 font-mono-tech text-xs font-semibold text-slate-800 transition hover:bg-slate-300 dark:bg-zinc-800 dark:text-zinc-200 dark:hover:bg-zinc-700"
                >
                  Cerrar Sesión
                </button>
              </div>

              <form onSubmit={handleCreateToken} className="flex flex-wrap items-end gap-3">
                <label className="flex-1 min-w-[220px] font-mono-tech text-[11px] uppercase tracking-wider text-slate-600 dark:text-zinc-400">
                  Etiqueta del Nuevo Token (p. ej. l4-worker, rtx-local)
                  <input
                    type="text"
                    value={newLabel}
                    onChange={(e) => setNewLabel(e.target.value)}
                    placeholder="runner-gpu-batch"
                    className="mt-1.5 w-full border border-slate-300 bg-white px-3.5 py-2.5 font-mono-tech text-xs text-slate-950 focus:border-red-500 focus:outline-none dark:border-zinc-700 dark:bg-zinc-950 dark:text-white"
                  />
                </label>
                <button
                  type="submit"
                  className="chamfer-btn bg-[#DC2626] px-5 py-2.5 font-mono-tech text-xs font-bold uppercase tracking-wider text-white transition hover:bg-[#b91c1c]"
                >
                  + Generar Token API
                </button>
              </form>

              {tokenMsg && (
                <p className="font-mono-tech text-xs text-emerald-700 dark:text-emerald-300">{tokenMsg}</p>
              )}

              {newlyCreatedToken && (
                <div className="chamfer-panel-frame !bg-emerald-500">
                  <div className="chamfer-panel-inner space-y-3 p-4">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <span className="font-mono-tech text-xs font-bold text-emerald-700 dark:text-emerald-300">
                        NUEVO BEARER TOKEN (CÓPIALO AHORA)
                      </span>
                      <button
                        type="button"
                        onClick={() => copyString(newlyCreatedToken, 'token')}
                        className="chamfer-pill bg-emerald-600 px-3 py-1 font-mono-tech text-[11px] font-bold text-white"
                      >
                        {copiedToken ? '✓ Token Copiado' : 'Copiar Token'}
                      </button>
                    </div>
                    <code className="block overflow-x-auto bg-slate-900 p-2.5 font-mono-tech text-xs text-emerald-300">
                      {newlyCreatedToken}
                    </code>
                    <div className="flex items-center justify-between gap-2 pt-1 font-mono-tech text-[11px] text-slate-600 dark:text-zinc-400">
                      <span>Comando listo para ejecutar el runner autenticado:</span>
                      <button
                        type="button"
                        onClick={() => copyString(runnerCmd, 'cmd')}
                        className="chamfer-pill bg-slate-900 px-2.5 py-1 text-[10px] font-bold text-white dark:bg-white dark:text-slate-950"
                      >
                        {copiedCmd ? '✓ Copiado' : 'Copiar Comando'}
                      </button>
                    </div>
                    <pre className="overflow-x-auto bg-slate-900 p-2.5 font-mono-tech text-[11px] text-zinc-200">
                      {runnerCmd}
                    </pre>
                  </div>
                </div>
              )}

              <div className="overflow-x-auto">
                <table className="w-full min-w-[600px] border-collapse text-left font-mono-tech text-xs">
                  <thead>
                    <tr className="border-b border-slate-200 text-[10px] uppercase text-slate-500 dark:border-zinc-800 dark:text-zinc-400">
                      <th className="py-2.5 pr-3">Etiqueta</th>
                      <th className="px-3 py-2.5">Prefijo</th>
                      <th className="px-3 py-2.5">Creado</th>
                      <th className="px-3 py-2.5">Último uso</th>
                      <th className="px-3 py-2.5">Estado</th>
                      <th className="pl-3 py-2.5 text-right">Acción</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-200 dark:divide-zinc-800">
                    {tokens.map((t) => (
                      <tr key={t.id}>
                        <td className="py-3 pr-3 font-semibold text-slate-900 dark:text-white">{t.label}</td>
                        <td className="px-3 py-3 text-slate-600 dark:text-zinc-300">{t.prefix}</td>
                        <td className="px-3 py-3 text-slate-500 dark:text-zinc-400">{t.created_at}</td>
                        <td className="px-3 py-3 text-slate-500 dark:text-zinc-400">{t.last_used_at || 'Nunca'}</td>
                        <td className="px-3 py-3">
                          <span
                            className={`chamfer-badge px-2 py-0.5 text-[10px] font-bold uppercase ${
                              t.revoked
                                ? 'bg-red-100 text-red-700 dark:bg-red-500/20 dark:text-red-300'
                                : 'bg-emerald-100 text-emerald-700 dark:bg-emerald-500/20 dark:text-emerald-300'
                            }`}
                          >
                            {t.revoked ? 'Revocado' : 'Activo'}
                          </span>
                        </td>
                        <td className="pl-3 py-3 text-right">
                          {!t.revoked && (
                            <button
                              type="button"
                              onClick={() => void handleRevoke(t.id)}
                              className="chamfer-pill bg-red-50 px-3 py-1 text-[10px] font-bold uppercase text-red-700 transition hover:bg-[#DC2626] hover:text-white dark:bg-red-500/15 dark:text-red-300"
                            >
                              Revocar
                            </button>
                          )}
                        </td>
                      </tr>
                    ))}
                    {tokens.length === 0 && (
                      <tr>
                        <td colSpan={6} className="py-6 text-center text-slate-500 dark:text-zinc-400">
                          Aún no has generado tokens en el portal. Crea uno arriba o usa <code className="text-red-600">AI_PORTAL_INGEST_KEY</code>.
                        </td>
                      </tr>
                    )}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
