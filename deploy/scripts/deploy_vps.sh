#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

echo "[1/4] Validating benchmark datasets & generating presets..."
python3 tools/ingest.py --site-url "${SITE_URL:-https://ai-portal.example}"

echo "[2/4] Updating web/public robots sitemap URL if SITE_URL is set..."
if [[ -n "${SITE_URL:-}" ]]; then
  cat > web/public/robots.txt <<EOF
User-agent: *
Allow: /

Sitemap: ${SITE_URL%/}/sitemap-index.xml
EOF
fi

echo "[3/4] Building static Docker image for 1 vCPU VPS..."
docker compose -f deploy/docker-compose.yml build web

echo "[4/4] Restarting static web service..."
docker compose -f deploy/docker-compose.yml up -d web
echo "Deploy completed cleanly on 127.0.0.1:${PORT:-8088}."
