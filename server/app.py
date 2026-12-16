"""AI-Portal HTTP server: serves the Obsidian Crimson Astro UI + live benchmark ingest API.

Endpoints:
  GET  /api/health                  -> server health & summary counters
  GET  /api/benchmarks              -> full compiled dataset (models, gpu_tiers, domain_weights)
  GET  /api/benchmarks/<slug>       -> single enriched model record
  GET  /api/eval-tasks              -> canonical 24-task Vals Multi-Domain evaluation suite
  POST /api/benchmarks/submit       -> validate, merge/persist ModelBenchmarkRecord, re-run ingest
  GET  /presets/<slug>/<file>       -> live .conf and .json presets
  GET  /*                           -> compiled Astro static site (dist/)
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
from pathlib import Path
import sys
import threading
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from runner.schema import (
    DOMAIN_WEIGHTS,
    ModelBenchmarkRecord,
    QuantBenchmark,
    compute_intelligence_index,
    compute_overall_score,
    load_benchmark_file,
    merge_quant_benchmarks,
)
from tools.ingest import ingest_all


MAX_SUBMIT_BYTES = 10 * 1024 * 1024  # 10 MiB


class PortalState:
    """Thread-safe container holding benchmark storage paths, ingest lock, and cached dataset."""

    def __init__(
        self,
        *,
        benchmarks_dir: Path,
        generated_json: Path,
        presets_dir: Path,
        dist_dir: Path,
        site_url: str,
        api_key: str = "",
    ) -> None:
        self.benchmarks_dir = benchmarks_dir
        self.generated_json = generated_json
        self.presets_dir = presets_dir
        self.dist_dir = dist_dir
        self.site_url = site_url.rstrip("/")
        self.api_key = api_key.strip()
        self.lock = threading.Lock()
        self.dataset: dict[str, Any] = {}
        self.refresh_dataset()

    def refresh_dataset(self) -> dict[str, Any]:
        with self.lock:
            self.benchmarks_dir.mkdir(parents=True, exist_ok=True)
            self.presets_dir.mkdir(parents=True, exist_ok=True)
            files = sorted(self.benchmarks_dir.glob("*.json"))
            if files:
                compiled = ingest_all(
                    self.benchmarks_dir,
                    self.generated_json,
                    self.presets_dir,
                    self.site_url,
                )
            elif self.generated_json.exists():
                compiled = json.loads(self.generated_json.read_text(encoding="utf-8"))
            else:
                compiled = {
                    "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "site_base_url": self.site_url,
                    "summary": {"total_models": 0, "total_quants": 0, "verified_models": 0, "vram_tiers_gb": []},
                    "models": [],
                    "gpu_tiers": {},
                }
            compiled["domain_weights"] = DOMAIN_WEIGHTS
            self.dataset = compiled
            return compiled

    def submit_benchmark(
        self,
        payload: dict[str, Any],
        *,
        replace: bool = False,
        merge_tasks: bool = False,
    ) -> tuple[int, dict[str, Any]]:
        """Validate incoming ModelBenchmarkRecord, merge with existing slug if present, and re-ingest."""
        incoming = ModelBenchmarkRecord.from_dict(payload)
        for q in incoming.quants:
            if q.intelligence_index is None:
                q.intelligence_index = compute_intelligence_index(q)
            if q.overall_score is None:
                q.overall_score = compute_overall_score(q)

        if not incoming.updated_at:
            incoming.updated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d")

        target_path = self.benchmarks_dir / f"{incoming.slug}.json"
        action = "created"

        with self.lock:
            self.benchmarks_dir.mkdir(parents=True, exist_ok=True)
            merged_record = incoming
            if target_path.exists() and not replace:
                action = "updated"
                existing = load_benchmark_file(target_path)
                by_key: dict[str, QuantBenchmark] = {q.variant_id: q for q in existing.quants}
                for q in incoming.quants:
                    if merge_tasks and q.variant_id in by_key:
                        by_key[q.variant_id] = merge_quant_benchmarks(by_key[q.variant_id], q)
                    else:
                        by_key[q.variant_id] = q

                source = (
                    incoming.measurement_source
                    if incoming.measurement_source != "seed_demo_calibrated"
                    else existing.measurement_source
                )
                merged_tags = list(dict.fromkeys([*existing.tags, *incoming.tags]))
                merged_record = ModelBenchmarkRecord(
                    slug=existing.slug,
                    name=incoming.name or existing.name,
                    creator=incoming.creator if incoming.creator != "Community" else existing.creator,
                    hf_base_repo=incoming.hf_base_repo or existing.hf_base_repo,
                    hf_gguf_repo=incoming.hf_gguf_repo or existing.hf_gguf_repo,
                    measurement_source=source,
                    description=incoming.description or existing.description,
                    architecture=incoming.architecture,
                    quants=list(by_key.values()),
                    tags=merged_tags,
                    updated_at=incoming.updated_at or datetime.now(timezone.utc).strftime("%Y-%m-%d"),
                )

            tmp_path = self.benchmarks_dir / f".{merged_record.slug}.tmp.json"
            tmp_path.write_text(json.dumps(merged_record.to_dict(), indent=2) + "\n", encoding="utf-8")
            tmp_path.replace(target_path)

            compiled = ingest_all(
                self.benchmarks_dir,
                self.generated_json,
                self.presets_dir,
                self.site_url,
            )
            compiled["domain_weights"] = DOMAIN_WEIGHTS
            self.dataset = compiled

        model_entry = next((m for m in compiled["models"] if m["slug"] == merged_record.slug), None)
        status_code = HTTPStatus.CREATED if action == "created" else HTTPStatus.OK
        return int(status_code), {
            "ok": True,
            "action": action,
            "slug": merged_record.slug,
            "name": merged_record.name,
            "measurement_source": merged_record.measurement_source,
            "quants_count": len(merged_record.quants),
            "sweet_spot_quant": model_entry["sweet_spot_quant"] if model_entry else None,
            "intelligence_index": model_entry["best_intelligence_index"] if model_entry else None,
            "overall_score": model_entry["best_overall_score"] if model_entry else None,
            "model_url": f"{self.site_url}/models/{merged_record.slug}/",
            "intelligence_url": f"{self.site_url}/intelligence/",
        }

    def reset_all(self) -> dict[str, Any]:
        """Remove all stored benchmark JSON files and presets, compiling a clean empty dataset."""
        import shutil

        deleted = 0
        with self.lock:
            self.benchmarks_dir.mkdir(parents=True, exist_ok=True)
            for path in self.benchmarks_dir.glob("*.json"):
                path.unlink(missing_ok=True)
                deleted += 1
            if self.presets_dir.exists():
                for child in self.presets_dir.iterdir():
                    if child.is_dir():
                        shutil.rmtree(child, ignore_errors=True)
                    elif child.suffix in (".conf", ".json"):
                        child.unlink(missing_ok=True)
            compiled = ingest_all(
                self.benchmarks_dir,
                self.generated_json,
                self.presets_dir,
                self.site_url,
            )
            compiled["domain_weights"] = DOMAIN_WEIGHTS
            self.dataset = compiled
        return {
            "ok": True,
            "action": "reset",
            "deleted_models": deleted,
            "total_models": 0,
        }


def make_handler(state: PortalState) -> type[BaseHTTPRequestHandler]:
    """Bind PortalState to a thread-safe BaseHTTPRequestHandler subclass."""

    class PortalRequestHandler(BaseHTTPRequestHandler):
        server_version = "AI-Portal/2.0"

        def log_message(self, format: str, *args: Any) -> None:
            if os.environ.get("AI_PORTAL_QUIET_LOGS") == "1":
                return
            super().log_message(format, *args)

        def _send_cors_headers(self) -> None:
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization, X-API-Key")

        def _send_json(self, code: int, payload: Any) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self._send_cors_headers()
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _send_file(self, path: Path, cache_control: str = "public, max-age=300") -> None:
            ctype, _ = mimetypes.guess_type(str(path))
            if path.suffix == ".conf":
                ctype = "text/plain; charset=utf-8"
            elif path.suffix == ".json":
                ctype = "application/json; charset=utf-8"
            elif path.suffix in (".html", ".htm"):
                ctype = "text/html; charset=utf-8"
            elif not ctype:
                ctype = "application/octet-stream"

            data = path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self._send_cors_headers()
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", cache_control)
            self.end_headers()
            self.wfile.write(data)

        def _check_auth(self) -> bool:
            if not state.api_key:
                return True
            auth = self.headers.get("Authorization", "")
            x_key = self.headers.get("X-API-Key", "")
            bearer = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
            return bearer == state.api_key or x_key.strip() == state.api_key

        def do_OPTIONS(self) -> None:
            self.send_response(HTTPStatus.NO_CONTENT)
            self._send_cors_headers()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = unquote(parsed.path)
            query = parse_qs(parsed.query)

            if path in ("/api/health", "/health"):
                ds = state.dataset
                summary = ds.get("summary", {})
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "status": "ok",
                        "site_url": state.site_url,
                        "generated_at": ds.get("generated_at"),
                        "models_count": summary.get("total_models", 0),
                        "quants_count": summary.get("total_quants", 0),
                    },
                )
                return

            if path == "/api/benchmarks":
                slug_filter = (query.get("slug") or [""])[0].strip().lower()
                if slug_filter:
                    match = next((m for m in state.dataset.get("models", []) if m["slug"] == slug_filter), None)
                    if not match:
                        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown model slug '{slug_filter}'"})
                        return
                    self._send_json(HTTPStatus.OK, match)
                    return
                self._send_json(HTTPStatus.OK, state.dataset)
                return

            if path.startswith("/api/benchmarks/"):
                slug = path[len("/api/benchmarks/") :].strip("/").lower()
                match = next((m for m in state.dataset.get("models", []) if m["slug"] == slug), None)
                if not match:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown model slug '{slug}'"})
                    return
                self._send_json(HTTPStatus.OK, match)
                return

            if path == "/api/eval-tasks":
                eval_file = ROOT_DIR / "runner" / "eval_tasks.json"
                if not eval_file.exists():
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "eval_tasks.json missing"})
                    return
                tasks = json.loads(eval_file.read_text(encoding="utf-8"))
                self._send_json(HTTPStatus.OK, {"tasks": tasks, "count": len(tasks), "domain_weights": DOMAIN_WEIGHTS})
                return

            # Serve live generated presets first (newly submitted models get instant presets)
            if path.startswith("/presets/"):
                rel = path[len("/presets/") :].lstrip("/")
                preset_root = state.presets_dir.resolve()
                cand = (preset_root / rel).resolve()
                if cand.is_relative_to(preset_root) and cand.is_file():
                    self._send_file(cand, cache_control="no-cache")
                    return

            # Serve built Astro static site
            dist_root = state.dist_dir.resolve()
            if not dist_root.exists():
                self._send_json(
                    HTTPStatus.SERVICE_UNAVAILABLE,
                    {"error": "Frontend dist directory not built yet. Run web build first."},
                )
                return

            clean_rel = path.lstrip("/")
            candidates: list[Path] = []
            if not clean_rel:
                candidates.append(dist_root / "index.html")
            else:
                candidates.extend(
                    [
                        dist_root / clean_rel,
                        dist_root / clean_rel / "index.html",
                        dist_root / f"{clean_rel}.html",
                    ]
                )

            for cand in candidates:
                resolved = cand.resolve()
                if resolved.is_relative_to(dist_root) and resolved.is_file():
                    cache = "public, max-age=31536000, immutable" if "_astro/" in path else "public, max-age=60"
                    self._send_file(resolved, cache_control=cache)
                    return

            if path.startswith("/models/"):
                rel_model = path[len("/models/"):].strip("/")
                slug = rel_model.split("/")[0] if rel_model else ""
                if slug and "." not in slug:
                    ds = state.dataset
                    known_slug = any(m.get("slug") == slug for m in ds.get("models", []))
                    models_shell = (dist_root / "models" / "index.html").resolve()
                    if known_slug and models_shell.is_relative_to(dist_root) and models_shell.is_file():
                        self._send_file(models_shell, cache_control="no-cache")
                        return

            not_found = dist_root / "404.html"
            if not_found.is_file():
                data = not_found.read_bytes()
                self.send_response(HTTPStatus.NOT_FOUND)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Not found: {path}"})

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            path = unquote(parsed.path).rstrip("/")
            query = parse_qs(parsed.query)

            if path == "/api/benchmarks/reset":
                if not self._check_auth():
                    self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "Invalid or missing API key"})
                    return
                confirmed = (query.get("confirm") or ["0"])[0] in ("1", "true", "yes")
                try:
                    c_len = int(self.headers.get("Content-Length", "0") or 0)
                except ValueError:
                    c_len = 0
                if not confirmed and 0 < c_len <= 4096:
                    try:
                        body = json.loads(self.rfile.read(c_len).decode("utf-8"))
                        confirmed = bool(isinstance(body, dict) and body.get("confirm") is True)
                    except Exception:
                        confirmed = False
                if not confirmed:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Pass confirm=1 or {\"confirm\": true} to reset portal data"})
                    return
                res = state.reset_all()
                self._send_json(HTTPStatus.OK, res)
                return

            if path != "/api/benchmarks/submit":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown POST endpoint: {path}"})
                return

            if not self._check_auth():
                self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "Invalid or missing API key"})
                return

            try:
                content_len = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid Content-Length header"})
                return

            if content_len <= 0 or content_len > MAX_SUBMIT_BYTES:
                self._send_json(
                    HTTPStatus.REQUEST_ENTITY_TOO_LARGE if content_len > MAX_SUBMIT_BYTES else HTTPStatus.BAD_REQUEST,
                    {"error": f"Body size must be between 1 and {MAX_SUBMIT_BYTES} bytes"},
                )
                return

            try:
                raw_body = self.rfile.read(content_len)
                payload = json.loads(raw_body.decode("utf-8"))
                if not isinstance(payload, dict):
                    raise ValueError("Payload root must be a JSON object")
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Malformed JSON payload: {exc}"})
                return

            replace = (query.get("replace") or ["0"])[0] in ("1", "true", "yes")
            merge_tasks = (
                (query.get("merge_tasks") or ["0"])[0] in ("1", "true", "yes")
                or bool(payload.get("merge_tasks"))
            )
            try:
                status_code, resp_payload = state.submit_benchmark(
                    payload,
                    replace=replace,
                    merge_tasks=merge_tasks,
                )
            except (KeyError, ValueError, TypeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Schema validation error: {exc}"})
                return
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"Server ingest failure: {exc}"})
                return

            self._send_json(status_code, resp_payload)

    return PortalRequestHandler


def create_server(
    *,
    host: str = "0.0.0.0",
    port: int = 8088,
    benchmarks_dir: Path | None = None,
    generated_json: Path | None = None,
    presets_dir: Path | None = None,
    dist_dir: Path | None = None,
    site_url: str = "https://ai-portal.prismabitetesting.xyz",
    api_key: str = "",
) -> tuple[ThreadingHTTPServer, PortalState]:
    """Instantiate configured ThreadingHTTPServer and PortalState (reusable in unit tests)."""
    state = PortalState(
        benchmarks_dir=benchmarks_dir or (ROOT_DIR / "data" / "benchmarks"),
        generated_json=generated_json or (ROOT_DIR / "web" / "src" / "data" / "generated.json"),
        presets_dir=presets_dir or (ROOT_DIR / "web" / "public" / "presets"),
        dist_dir=dist_dir or (ROOT_DIR / "web" / "dist"),
        site_url=site_url,
        api_key=api_key,
    )
    httpd = ThreadingHTTPServer((host, port), make_handler(state))
    return httpd, state


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AI-Portal HTTP API & Static Server")
    parser.add_argument("--host", default=os.environ.get("AI_PORTAL_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("AI_PORTAL_PORT", "8088")))
    parser.add_argument(
        "--benchmarks-dir",
        type=Path,
        default=Path(os.environ.get("AI_PORTAL_BENCHMARKS_DIR", ROOT_DIR / "data" / "benchmarks")),
    )
    parser.add_argument(
        "--generated-json",
        type=Path,
        default=Path(os.environ.get("AI_PORTAL_GENERATED_JSON", ROOT_DIR / "web" / "src" / "data" / "generated.json")),
    )
    parser.add_argument(
        "--presets-dir",
        type=Path,
        default=Path(os.environ.get("AI_PORTAL_PRESETS_DIR", ROOT_DIR / "web" / "public" / "presets")),
    )
    parser.add_argument(
        "--dist-dir",
        type=Path,
        default=Path(os.environ.get("AI_PORTAL_DIST_DIR", ROOT_DIR / "web" / "dist")),
    )
    parser.add_argument(
        "--site-url",
        default=os.environ.get("SITE_URL", "https://ai-portal.prismabitetesting.xyz"),
    )
    parser.add_argument("--api-key", default=os.environ.get("AI_PORTAL_INGEST_KEY", ""))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    httpd, state = create_server(
        host=args.host,
        port=args.port,
        benchmarks_dir=args.benchmarks_dir,
        generated_json=args.generated_json,
        presets_dir=args.presets_dir,
        dist_dir=args.dist_dir,
        site_url=args.site_url,
        api_key=args.api_key,
    )
    print(
        f"[AI-Portal] Listening on http://{args.host}:{args.port} "
        f"(models={state.dataset.get('summary', {}).get('total_models', 0)}, site={args.site_url})"
    )
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[AI-Portal] Shutting down...")
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
