# Reglas de desarrollo y verificación (Antigravity)

- Responde siempre en español, de forma concisa y directa.
- Antes de dar por terminado cualquier cambio de frontend/UI:
  - Verifica visualmente en escritorio (`1440x900`) y móvil (`390x844`) que no haya overflow horizontal ni contenedores/botones recortados (`scrollWidth <= clientWidth`), buen contraste sobre el fondo y alineación consistente con tarjetas y tablas vecinas.
  - Reutiliza el sistema de diseño existente (espaciados, tipografía, tokens y variantes de botones) en lugar de inventar estilos sueltos.
- Antes de responder, ejecuta las pruebas o validaciones relevantes al cambio (tests unitarios, build, lint o E2E). Si hay cambios visuales, toma capturas e inspecciónalas; reporta con honestidad cualquier defecto o límite real que detectes.
- No marques checkboxes `- [x]` en checklists manuales del usuario salvo que lo pida explícitamente; agrega notas de revisión.
- No hagas commit de archivos ajenos o no relacionados con la tarea actual (incluidos `.env` o datos locales).
