# Guía de Despliegue en VPS (1 vCPU, 8 GB RAM) + Cloudflare Tunnel + AdSense

Esta arquitectura está optimizada para **mínimo consumo de CPU (~0% por visita)** y **~20 MB de RAM**: Astro genera 100% HTML estático + islas React puntuales, servido por Nginx en un solo `worker_processes 1;` detrás de Cloudflare Tunnel y caché en el edge.

## 1. Requisitos previos en el VPS (Ubuntu / Debian)
```bash
sudo apt-get update && sudo apt-get install -y git python3 docker.io docker-compose-plugin
sudo systemctl enable --now docker
```

## 2. Clonar el repo e ingestar datasets
```bash
git clone <TU_REPO_AI_PORTAL> /opt/ai-portal
cd /opt/ai-portal
cp deploy/.env.example deploy/.env
# Edita deploy/.env con tu dominio real y CLOUDFLARE_TUNNEL_TOKEN (si usas tunnel Dockerizado)
```

## 3. Levantar web estática (+ Cloudflare Tunnel opcional)
- Si ya tienes `cloudflared` instalado en el host Linux:
  ```bash
  cd /opt/ai-portal
  SITE_URL=https://tu-dominio.com bash deploy/scripts/deploy_vps.sh
  ```
  Y en tu Zero Trust Dashboard apunta tu dominio a `http://127.0.0.1:8088`.
- Si quieres correr también `cloudflared` en Docker:
  ```bash
  docker compose -f deploy/docker-compose.yml --profile tunnel up -d --build
  ```

## 4. Activar Google AdSense y enlaces de afiliado
1. Edita `web/src/config/site.config.ts`:
   - Cambia `siteUrl`, `brandName` y `contactEmail` a tu dominio real.
   - Añade tu `adsensePublisherId` (`ca-pub-...`) y los IDs de `slots`, y cambia `ads.enabled: true`.
   - Actualiza tus enlaces de afiliado reales (`runpod`, `vastai`).
2. Recompila y vuelve a subir cambios con `deploy/scripts/deploy_vps.sh`.

## 5. Flujo semanal de nuevos modelos en Google Colab Pro
1. En local o Colab genera plantilla:
   ```bash
   python3 tools/new_model_template.py --name "Qwen 3.6 9B" --hf-base-repo Qwen/... --hf-gguf-repo unsloth/... --params-b 9 --out job.json
   ```
2. Corre `runner/quant_benchmark.ipynb` en Google Colab (L4/A100).
3. Guarda el JSON resultante en `data/benchmarks/<slug>.json`.
4. Ejecuta `python3 tools/ingest.py` + `git commit` + `deploy/scripts/deploy_vps.sh` en el VPS.
