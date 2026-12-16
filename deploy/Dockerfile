FROM python:3.12-alpine AS data-ingest
WORKDIR /app
ARG SITE_URL=https://ai-portal.prismabitetesting.xyz
COPY runner/ ./runner/
COPY tools/ ./tools/
COPY server/ ./server/
COPY data/benchmarks/ ./data/benchmarks/
COPY tests/ ./tests/
RUN python -m unittest discover -s tests -v \
 && python tools/ingest.py --site-url "$SITE_URL"

FROM node:22-alpine AS web-builder
WORKDIR /app/web
COPY web/package.json web/package-lock.json* ./
RUN npm ci --no-audit --no-fund || npm install --no-audit --no-fund
COPY web/ ./
COPY --from=data-ingest /app/web/src/data/generated.json ./src/data/generated.json
COPY --from=data-ingest /app/web/public/presets ./public/presets
ARG SITE_URL=https://ai-portal.prismabitetesting.xyz
ARG PUBLIC_ADSENSE_CLIENT=""
ARG PUBLIC_ADSENSE_SLOT_TOP=""
ARG PUBLIC_ADSENSE_SLOT_MID=""
ARG PUBLIC_ADSENSE_SLOT_SIDEBAR=""
ENV SITE_URL=$SITE_URL
ENV PUBLIC_ADSENSE_CLIENT=$PUBLIC_ADSENSE_CLIENT
ENV PUBLIC_ADSENSE_SLOT_TOP=$PUBLIC_ADSENSE_SLOT_TOP
ENV PUBLIC_ADSENSE_SLOT_MID=$PUBLIC_ADSENSE_SLOT_MID
ENV PUBLIC_ADSENSE_SLOT_SIDEBAR=$PUBLIC_ADSENSE_SLOT_SIDEBAR
RUN npx astro sync && npx tsc --noEmit && npm run build

FROM python:3.12-alpine AS runtime
WORKDIR /app
ARG SITE_URL=https://ai-portal.prismabitetesting.xyz
ENV SITE_URL=$SITE_URL
ENV AI_PORTAL_HOST=0.0.0.0
ENV AI_PORTAL_PORT=8088
ENV PYTHONUNBUFFERED=1
COPY --from=data-ingest /app/runner ./runner
COPY --from=data-ingest /app/tools ./tools
COPY --from=data-ingest /app/server ./server
COPY --from=data-ingest /app/data/benchmarks ./data/benchmarks
COPY --from=data-ingest /app/web/src/data/generated.json ./web/src/data/generated.json
COPY --from=data-ingest /app/web/public/presets ./web/public/presets
COPY --from=web-builder /app/web/dist ./web/dist
HEALTHCHECK --interval=30s --timeout=3s --start-period=5s --retries=3 \
  CMD wget -q -O /dev/null http://127.0.0.1:8088/api/health || exit 1
EXPOSE 8088
CMD ["python", "-m", "server.app", "--host", "0.0.0.0", "--port", "8088"]
