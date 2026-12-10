FROM python:3.12-alpine AS data-ingest
WORKDIR /app
ARG SITE_URL=https://ai-portal.example
COPY runner/ ./runner/
COPY tools/ ./tools/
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
ARG SITE_URL=https://ai-portal.example
ENV SITE_URL=$SITE_URL
RUN npx astro sync && npx tsc --noEmit && npm run build

FROM nginx:1.27-alpine AS runtime
COPY deploy/nginx.conf /etc/nginx/nginx.conf
COPY --from=web-builder /app/web/dist /usr/share/nginx/html
HEALTHCHECK --interval=30s --timeout=3s --start-period=5s --retries=3 \
  CMD wget -q -O /dev/null http://127.0.0.1/ || exit 1
EXPOSE 80
CMD ["nginx", "-g", "daemon off;"]
