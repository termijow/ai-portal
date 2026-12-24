# Checklist de Revisión — AI-Portal & Benchmarks

> Lista manual para revisar todo lo pendiente, riesgoso o fácil de pasar por alto. Los ítems quedan sin marcar para que los vayas validando tú mismo.

---

## 1. Seguridad y Credenciales
- [ ] **Rotar la API key `aip_...` del portal** desde el panel admin (quedó escrita en texto plano en la conversación y en celdas de Colab).
- [ ] Confirmar en el homelab (`deploy/.env`) que `AI_PORTAL_REQUIRE_AUTH=1` y que la contraseña admin / `AI_PORTAL_SESSION_SECRET` no estén usando valores por defecto.
  - Nota de revisión (2026-12-23): **ya está bien configurado** en `~/ai-portal/deploy/.env` (`chmod 600`) y dentro del contenedor `ai-portal-homelab` (`auth_enforced: true` en `/api/health`): `AI_PORTAL_REQUIRE_AUTH=1`, `AI_PORTAL_ADMIN_USER=termijow@gmail.com`, `AI_PORTAL_ADMIN_PASSWORD_HASH` PBKDF2-SHA256 (`118` chars), `AI_PORTAL_ADMIN_PASSWORD` vacío, `AI_PORTAL_SESSION_SECRET` (`64` chars) y `AI_PORTAL_INGEST_KEY` vacío. No hace falta corregirlo salvo que quieras cambiar la contraseña o rotar el secret.
- [ ] Guardar el nuevo token en **Colab Secrets** (`google.colab.userdata.get('AI_PORTAL_API_KEY')`) en lugar de pegarlo en celdas compartidas.
  - Nota del usuario (2026-12-23): no requerido por ahora (uso personal; se revoca desde el portal si hace falta).
- [ ] Verificar que no existan `.env`, tokens ni backups locales subidos a Git en `ai-portal` ni en `ai-cli`.
  - Nota de revisión (2026-12-23):
    - `ai-portal`: **limpio** (`.env`, `deploy/.env` y `data/auth/` ignorados y sin historial en Git; [deploy/.env.example](deploy/.env.example) actualizado con el schema completo de auth + AdSense).
    - `ai-cli`: **atención — `.env` está trackeado en Git** y `.gitignore` solo ignora `.env.local`. Hoy no contiene secretos reales (solo parámetros de `llama.cpp`), pero conviene ejecutar `git rm --cached .env` y agregar `.env` a `.gitignore` cuando termine el trabajo actual de STT.
---

## 2. Estado de Datos y Parciales en el Homelab
- [ ] Hacer backup de `~/ai-portal/data/benchmarks/` en el homelab (`100.91.151.85`) antes de lanzar la cola completa de 104 modelos.
- [ ] Decidir qué hacer con **`nanbeige4.3-3b`** (`41/50`, le falta `code-arena-snake-html-25` + las 8 Boss):
  - Nota de revisión: con los commits `18f9cd0` y `934b744`, si vuelve a fallar `0/100` sin HTML, `UNCLOSED_THINK`, `REPEAT_LOOP` o `TIMEOUT` tras `>= 1024` tokens (`MODEL_TIMEOUT`), se guarda como fallo definitivo sin regalar reintentos. Si prefieres que **no** vuelva a intentar Snake ni una vez más, márcalo manualmente como `0/100` en el JSON del homelab.
- [ ] Revisar los otros parciales actuales en el servidor: `k2-horizon-4b` (`28/50`), `ternary-bonsai-2-27b` (`34/50`), `zaya1.5-8b-diffusion` (`14/50`) y los 18 que quedaron `42/50` tras agregar las 8 tareas Boss ponderadas (`weight: 3.0`).
- [ ] Validar en el ranking en vivo que la re-ingestión con pesos Boss (`weight: 3.0`) no haya alterado métricas esperadas (los `42/42` anteriores pasan a `~68.6` hasta completar las 8 Boss).

---

## 3. Modelos Nuevos, Comunitarios y Parches Especiales (`llama.cpp`)
- [ ] **Probar `matilda-quokka-1-40b` de forma aislada primero en A100 40GB** (`v5_community_distills.json`):
  - Nota de revisión: requiere `llama_patch` (`Maincode/Matilda-Quokka-1-40B-GGUF` → `llama.cpp/0001-quokka-architecture.patch` sobre `b13085` / `aa16847d7c49c1094d076dc8e1cdd2413b485a98`). En Colab tarda varios minutos compilar CUDA con el parche y puede requerir ajustar flags (`-ngl` o `IQ4_XS` `21.5 GB` decimal si se corre en GPU de 24 GB).
- [ ] Confirmar que `sabi-noema-1.5` (parche LoopRes R=2) y `ternary-bonsai-2-27b` (fork PrismML-Eng) compilen/corran sin timeouts en `llama-bench` (antes `Ternary-Bonsai-2-27B` dio timeout de 600s en `llama-bench`).
- [ ] Revisar resultados de **`qwen4-35b-a3b-reap-20b`** (`11.10 GiB`, TableFree sin tabla PLE de 41 GB) vs **`qwen4-35b-a3b`** completo para ver cuánta calidad retiene.
- [ ] Revisar los experimentales comunitarios de Qwen4 con advertencias honestas en su model card:
  - `qwen4-4b-nano-tablefree` (`v0.1`, el autor reporta `0/10` en código y `2/10` en math en sus propios evals).
  - `qwen4-9b-a3b-v3` (archivado/experimental, loops en `17%` de CoT largos según su autor).
  - `qwen4-9b-preview` (cirugía de pesos sin entrenamiento, `0` gradient steps).
- [ ] Revisar modelos que tienen **drafter DFlash/MTP** en `v4`/`v5` (`muse-glimmer-1.5-30b`, `muse-glimmer-30b`, `tiel-coder-35b-a3b-mtp`, `qwen3.5-2b-mtp`) para confirmar en el log que el drafter realmente se activa y no cae siempre a fallback.
- [ ] Revisar **`maincoder-1b`**: su contexto nativo es **`2048`**, así que los prompts largos o `vending_sim` pueden truncar/fallar por contexto corto (decidir si mantenerlo como comparación 1B o marcarlo como no apto para suite 50).
- [ ] Revisar **`lfm3-vl-2b`**: la suite solo evalúa texto (no envía imágenes / `mmproj`).

### Descartados intencionalmente (por si luego cambias de opinión)
- [ ] `minusgato/Minus-Qwen4-0.8B-GGUF`: el autor advierte explícitamente *"Não use este modelo / Do not use"* (inventa hechos, loops y falla código).
- [ ] `rico03/Qwen4-35B-A3B-Claude-Opus-Reasoning-Distilled-GGUF`: `Q4_K_M` pesa `33.6 GiB` (excede el tope de `32 GB`; solo entraría en `IQ3`/`Q3` o A100).
- [ ] `Tu11989/Qwen4-2B-VN-Tools-v3-GGUF`: sin `Q4_K_M` y en realidad es un fine-tune vietnamita de `Qwen3.5-2B`.
- [ ] `unsloth/Inkling-Small-GGUF` (`152 GB`), `unsloth/GLM-5.3-Flash-GGUF`, `unsloth/DeepSeek-V4.1-Flash-1214-GGUF`, `antirez/mistral-5-nano-gguf` (`33.76–54.49 GB`), `antirez/mistral-5-flash-gguf` (`133–226 GB`): exceden el techo de `32 GB`.

---

## 4. Ejecución en Google Colab y Costo de Créditos
- [ ] Antes de lanzar cualquier cola, correr `!nvidia-smi` en una celda aparte para confirmar que Colab sí asignó GPU (si sale `Failed to unassign endpoint`, recargar pestaña, cerrar sesiones en *Administrar sesiones* y preferir **L4** cuando no haya **A100**).
- [ ] Usar siempre la llamada Python `run_colab_main([...])` en líneas cortas (evita `SyntaxError` por salto de línea y mantiene logs + HUD TUI en vivo, a diferencia de `subprocess.run`).
- [ ] Revisar si te conviene **priorizar primero `v5_community_distills.json`** (y los parciales `nanbeige`/`k2-horizon-4b`/`ternary-bonsai`) antes de gastar créditos en los 32 modelos antiguos de `v3_huggingface_extra.json`.
- [ ] Vigilar en el HUD que los modelos nuevos no se queden pegados en descargas lentas (sin `HF_TOKEN` Hugging Face limita velocidad) ni en compilaciones de parches.
- [ ] Verificar tras las primeras corridas que `UNCLOSED_THINK`, `REPEAT_LOOP` y `MODEL_TIMEOUT` aparezcan correctamente guardados como `0/100` en el portal y no se re-ejecuten.

---

## 5. Sincronización con `ai-cli` y Pendientes Técnicos
- [ ] Revisar el estado de `git status` en `/home/termihoe/Documents/ai-cli` (la otra sesión sincronizó `vals_suite.json` y `lib/vals_evaluator.py`, dejándolos en `34` tareas — verificar si ya están en commit/push).
- [ ] Portar `evaluate_2048_html` a `snake_verifier.py` en `ai-cli` si quieres correr las tareas V2 (`27–41`) localmente además de en Colab.
- [ ] Decidir si quieres limpiar/apagar **Magnitude** en tu laptop (confirmamos en pruebas reales que `llama.cpp` Vulkan es ~`2×` más rápido generando y ~`16×` en prefill con `Gemma 4 E2B`, y sí corre `LFM3-1.7B` a `21.4 tok/s`).
- [ ] Revisar archivos viejos en `/home/termihoe/models` y `~/Downloads/magnitude-desktop-*.pkg` si necesitas liberar espacio en disco.

---

## 6. UI / Frontend / Portal Web
- [ ] Verificar visualmente en **escritorio (`1440x900`)** y **móvil (`390x844`)** que no haya overflow horizontal (`scrollWidth <= clientWidth`), buen contraste (modo claro y oscuro) y alineación en:
  - `/` (landing, changelog y gráficas verticales con 100+ modelos — revisar legibilidad del eje X al crecer la cantidad de modelos).
  - `/intelligence/` (comparativa con el nuevo puntaje ponderado Boss `3.0x`).
  - `/models/?slug=...` (etiquetas de `MODEL_TIMEOUT`, `UNCLOSED_THINK`, `REPEAT_LOOP` y filtro por lab/tamaño/VRAM).
- [ ] Revisar colores y etiquetas de laboratorio en el frontend para los nuevos creadores (`Maincode`, `Cohere Labs`, `IFM`, `Turintech`, `Jackrong`, `banyohavlusu23`, `peculiar-ragdoll`, `verycoololiver`, `AGofficial`, `macncrash`, `Theunixroot`, `XxACCOxX`, `AJ-Gonzalez`, `AtomicChat`).
- [ ] Confirmar si ya configuraste AdSense (`PUBLIC_ADSENSE_CLIENT` / `ca-pub-...`) en producción y que no degrade CLS ni aparezcan banners placeholder.
  - Nota de revisión (2026-12-23): `PUBLIC_ADSENSE_*` y `AI_PORTAL_ADSENSE_PUB_ID` están vacíos en el homelab; `showPlaceholderPreview` está en `false` (no muestra placeholders) y `/ads.txt` actualmente devuelve el archivo plantilla comentado. Para activarlo, agrega tu `ca-pub-...` y los 3 slot IDs reales en `~/ai-portal/deploy/.env` y ejecuta `docker compose -f docker-compose.infra.yml up -d --build`.
- [ ] Revisar que los fine-tunes/destilados (`v5_community_distills.json`) se distingan claramente de los modelos oficiales/base en la tabla y el filtro (por ejemplo, tag `community` / `distill` / `experimental`).
