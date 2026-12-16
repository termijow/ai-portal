"""AI-Portal HTTP server: serves the Obsidian Crimson Astro UI, Auth Console, and benchmark ingest API.

Endpoints:
  GET  /api/health                  -> server health & summary counters
  GET  /api/benchmarks              -> full compiled dataset (models, gpu_tiers, domain_weights)
  GET  /api/benchmarks/<slug>       -> single enriched model record
  GET  /api/eval-tasks              -> canonical Multi-Domain Vals evaluation suite
  POST /api/benchmarks/submit       -> validate, merge/persist ModelBenchmarkRecord, re-run ingest
  POST /api/benchmarks/reset        -> clear benchmarks/presets (requires confirm=1 and auth if active)
  GET  /api/auth/session            -> auth status (auth_enforced, admin_configured, authenticated)
  POST /api/auth/login              -> verify admin credentials and issue HttpOnly session cookie
  POST /api/auth/logout             -> clear admin session cookie
  GET  /api/auth/tokens             -> list issued API keys (masked prefixes; admin session required)
  POST /api/auth/tokens             -> mint named API key `aip_...` (admin session required)
  POST /api/auth/tokens/revoke      -> revoke an issued API key (admin session required)
  GET  /presets/<slug>/<file>       -> live .conf and .json presets
  GET  /*                           -> compiled Astro static site (dist/)
"""

from __future__ import annotations

import argparse
import base64
from datetime import datetime, timezone
import hashlib
import hmac
from http import HTTPStatus
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
from pathlib import Path
import secrets
import shutil
import sys
import threading
import time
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
    get_canonical_suite_metadata,
    is_task_result_complete,
    load_benchmark_file,
    merge_quant_benchmarks,
    summarize_eval_tasks_detail,
)
from tools.ingest import ingest_all


MAX_SUBMIT_BYTES = 10 * 1024 * 1024  # 10 MiB
SESSION_COOKIE_NAME = "ai_portal_session"
SESSION_TTL_SECONDS = 7 * 24 * 3600
PBKDF2_ITERATIONS = 200_000


def _env_truthy(val: str | None) -> bool:
    return (val or "").strip().lower() in ("1", "true", "yes", "on")


def hash_password(password: str, *, salt_hex: str | None = None, iterations: int = PBKDF2_ITERATIONS) -> str:
    """Hash a password with PBKDF2-HMAC-SHA256 using stdlib only."""
    if not password:
        raise ValueError("Password cannot be empty")
    salt = bytes.fromhex(salt_hex) if salt_hex else secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return f"pbkdf2_sha256${iterations}${salt.hex()}${digest.hex()}"


def verify_password(password: str, *, password_hash: str = "", plain_password: str = "") -> bool:
    """Verify user password against PBKDF2-SHA256 hash or configured plain env secret."""
    if not password:
        return False
    if password_hash.startswith("pbkdf2_sha256$"):
        parts = password_hash.split("$")
        if len(parts) != 4:
            return False
        _, iter_str, salt_hex, expected_hex = parts
        try:
            iterations = int(iter_str)
            candidate = hash_password(password, salt_hex=salt_hex, iterations=iterations)
        except Exception:
            return False
        return hmac.compare_digest(candidate, password_hash)
    if plain_password:
        return hmac.compare_digest(password.encode("utf-8"), plain_password.encode("utf-8"))
    return False


def _token_sha256(raw_token: str) -> str:
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


class PortalState:
    """Thread-safe container holding benchmark storage, auth token store, and cached dataset."""

    def __init__(
        self,
        *,
        benchmarks_dir: Path,
        generated_json: Path,
        presets_dir: Path,
        dist_dir: Path,
        site_url: str,
        api_key: str = "",
        auth_dir: Path | None = None,
        require_auth: bool = False,
        admin_user: str = "admin",
        admin_password: str = "",
        admin_password_hash: str = "",
        session_secret: str = "",
    ) -> None:
        self.benchmarks_dir = benchmarks_dir
        self.generated_json = generated_json
        self.presets_dir = presets_dir
        self.dist_dir = dist_dir
        self.site_url = site_url.rstrip("/")
        self.api_key = api_key.strip()
        self.auth_dir = auth_dir or (self.benchmarks_dir.parent / "auth")
        self.tokens_file = self.auth_dir / "tokens.json"
        self.require_auth = bool(require_auth)
        self.admin_user = admin_user.strip() or "admin"
        self.admin_password = admin_password
        self.admin_password_hash = admin_password_hash.strip()
        self._session_secret_bytes = (
            session_secret.encode("utf-8") if session_secret.strip() else secrets.token_bytes(32)
        )
        self.lock = threading.Lock()
        self.auth_lock = threading.Lock()
        self.dataset: dict[str, Any] = {}
        self.refresh_dataset()

    @property
    def auth_enforced(self) -> bool:
        """True only when portal auth is explicitly enabled or a static ingest key is set."""
        return bool(self.require_auth or self.api_key)

    @property
    def admin_configured(self) -> bool:
        """True when an administrator password or PBKDF2 hash is configured in server env."""
        return bool(self.admin_password_hash or self.admin_password)

    def _load_tokens_unlocked(self) -> list[dict[str, Any]]:
        if not self.tokens_file.exists():
            return []
        try:
            raw = json.loads(self.tokens_file.read_text(encoding="utf-8"))
            tokens = raw.get("tokens") if isinstance(raw, dict) else raw
            return [t for t in tokens if isinstance(t, dict)] if isinstance(tokens, list) else []
        except Exception:
            return []

    def _save_tokens_unlocked(self, tokens: list[dict[str, Any]]) -> None:
        self.auth_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.tokens_file.with_suffix(".tmp.json")
        tmp.write_text(json.dumps({"tokens": tokens}, indent=2) + "\n", encoding="utf-8")
        tmp.replace(self.tokens_file)

    def list_tokens(self) -> list[dict[str, Any]]:
        """Return safe token metadata (without hashes or raw secrets)."""
        with self.auth_lock:
            out = []
            for entry in self._load_tokens_unlocked():
                out.append(
                    {
                        "id": entry.get("id", ""),
                        "label": entry.get("label", "runner"),
                        "prefix": entry.get("prefix", "aip_***"),
                        "created_at": entry.get("created_at", ""),
                        "last_used_at": entry.get("last_used_at"),
                        "revoked": bool(entry.get("revoked", False)),
                    }
                )
            return out

    def issue_token(self, label: str = "runner") -> tuple[str, dict[str, Any]]:
        """Mint a new ingest API key (`aip_...`), storing only its SHA-256 digest on disk."""
        clean_label = (label or "runner").strip()[:64] or "runner"
        raw_token = f"aip_{secrets.token_urlsafe(32)}"
        now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        record = {
            "id": secrets.token_hex(8),
            "label": clean_label,
            "prefix": f"{raw_token[:10]}...{raw_token[-4:]}",
            "token_hash_sha256": _token_sha256(raw_token),
            "created_at": now_iso,
            "last_used_at": None,
            "revoked": False,
        }
        with self.auth_lock:
            tokens = self._load_tokens_unlocked()
            tokens.append(record)
            self._save_tokens_unlocked(tokens)
        return raw_token, {
            "id": record["id"],
            "label": record["label"],
            "prefix": record["prefix"],
            "created_at": record["created_at"],
            "last_used_at": None,
            "revoked": False,
        }

    def revoke_token(self, token_id: str) -> bool:
        """Mark an issued API key as revoked by ID."""
        clean_id = (token_id or "").strip()
        if not clean_id:
            return False
        with self.auth_lock:
            tokens = self._load_tokens_unlocked()
            found = False
            for entry in tokens:
                if entry.get("id") == clean_id:
                    entry["revoked"] = True
                    entry["revoked_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                    found = True
                    break
            if found:
                self._save_tokens_unlocked(tokens)
            return found

    def verify_api_token(self, raw_token: str) -> bool:
        """Verify an API token against AI_PORTAL_INGEST_KEY or persisted issued tokens."""
        candidate = (raw_token or "").strip()
        if not candidate:
            return False
        if self.api_key and hmac.compare_digest(candidate.encode("utf-8"), self.api_key.encode("utf-8")):
            return True
        cand_hash = _token_sha256(candidate)
        with self.auth_lock:
            tokens = self._load_tokens_unlocked()
            for entry in tokens:
                if entry.get("revoked"):
                    continue
                stored_hash = str(entry.get("token_hash_sha256", ""))
                if stored_hash and hmac.compare_digest(cand_hash, stored_hash):
                    entry["last_used_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                    self._save_tokens_unlocked(tokens)
                    return True
        return False

    def create_session_cookie_value(self, username: str, ttl_seconds: int = SESSION_TTL_SECONDS) -> str:
        """Create an HMAC-SHA256 signed session payload."""
        payload = {
            "u": username,
            "exp": int(time.time()) + max(60, ttl_seconds),
            "nonce": secrets.token_hex(8),
        }
        raw_b64 = base64.urlsafe_b64encode(json.dumps(payload, separators=(",", ":")).encode("utf-8")).decode("ascii").rstrip("=")
        sig = hmac.new(self._session_secret_bytes, raw_b64.encode("ascii"), hashlib.sha256).hexdigest()
        return f"{raw_b64}.{sig}"

    def verify_session_cookie_value(self, token: str) -> str | None:
        """Validate session token signature and expiration; returns username or None."""
        val = (token or "").strip()
        if "." not in val:
            return None
        raw_b64, sig = val.split(".", 1)
        expected_sig = hmac.new(self._session_secret_bytes, raw_b64.encode("ascii"), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(sig, expected_sig):
            return None
        padded = raw_b64 + ("=" * ((4 - len(raw_b64) % 4) % 4))
        try:
            payload = json.loads(base64.urlsafe_b64decode(padded).decode("utf-8"))
        except Exception:
            return None
        if not isinstance(payload, dict) or int(payload.get("exp", 0)) < int(time.time()):
            return None
        return str(payload.get("u") or "") or None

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
        canonical_counts, canonical_ids = get_canonical_suite_metadata()
        is_verified = incoming.measurement_source != "seed_demo_calibrated"
        for q in incoming.quants:
            if is_verified:
                completed_items = [t for t in (q.eval_tasks_detail or []) if is_task_result_complete(t)]
                if completed_items:
                    has_canon = any(str(t.get("id") or "") in canonical_ids for t in completed_items)
                    agg = summarize_eval_tasks_detail(
                        completed_items,
                        expected_domain_counts=canonical_counts if has_canon else None,
                    )
                    q.domain_scores = dict(agg["domain_scores"])
                    q.eval_pass_rate = agg["eval_pass_rate"]
                    q.eval_json_valid_rate = agg["eval_json_valid_rate"]
                    q.eval_code_pass_rate = agg["eval_code_pass_rate"]
                    q.intelligence_index = float(agg["intelligence_index"])
                    q.overall_score = compute_overall_score(q, completion_ratio=agg.get("completion_ratio"))
                elif not q.domain_scores and q.eval_pass_rate is None:
                    q.domain_scores = {}
                    q.intelligence_index = 0.0
                    q.overall_score = 0.0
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
        server_version = "AI-Portal/2.1"

        def log_message(self, format: str, *args: Any) -> None:
            if os.environ.get("AI_PORTAL_QUIET_LOGS") == "1":
                return
            super().log_message(format, *args)

        def _send_cors_headers(self) -> None:
            origin = (self.headers.get("Origin") or "").strip()
            allowed = origin and (
                origin == state.site_url
                or origin.startswith("http://localhost:")
                or origin.startswith("http://127.0.0.1:")
            )
            if allowed:
                self.send_header("Access-Control-Allow-Origin", origin)
                self.send_header("Access-Control-Allow-Credentials", "true")
                self.send_header("Vary", "Origin")
            else:
                self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization, X-API-Key")

        def _send_json(self, code: int, payload: Any, extra_headers: list[tuple[str, str]] | None = None) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self._send_cors_headers()
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            for k, v in (extra_headers or []):
                self.send_header(k, v)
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

        def _read_json_body(self, max_bytes: int = MAX_SUBMIT_BYTES) -> dict[str, Any]:
            content_len = int(self.headers.get("Content-Length", "0"))
            if content_len <= 0 or content_len > max_bytes:
                raise ValueError(f"Body size must be between 1 and {max_bytes} bytes")
            raw_body = self.rfile.read(content_len)
            payload = json.loads(raw_body.decode("utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("Payload root must be a JSON object")
            return payload

        def _get_session_user(self) -> str | None:
            cookie_hdr = self.headers.get("Cookie", "")
            if not cookie_hdr:
                return None
            jar = SimpleCookie()
            try:
                jar.load(cookie_hdr)
            except Exception:
                return None
            morsel = jar.get(SESSION_COOKIE_NAME)
            if not morsel or not morsel.value:
                return None
            return state.verify_session_cookie_value(morsel.value)

        def _check_auth(self) -> bool:
            if not state.auth_enforced:
                return True
            if self._get_session_user() is not None:
                return True
            auth = self.headers.get("Authorization", "")
            x_key = self.headers.get("X-API-Key", "")
            bearer = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
            token = bearer or x_key.strip()
            return state.verify_api_token(token)

        def _format_cookie_header(self, value: str, max_age: int) -> str:
            parts = [
                f"{SESSION_COOKIE_NAME}={value}",
                "Path=/",
                f"Max-Age={max_age}",
                "HttpOnly",
                "SameSite=Lax",
            ]
            xf_proto = (self.headers.get("X-Forwarded-Proto") or "").split(",")[0].strip().lower()
            cf_visitor = (self.headers.get("CF-Visitor") or "").lower()
            if xf_proto == "https" or '"https"' in cf_visitor:
                parts.append("Secure")
            return "; ".join(parts)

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
                        "auth_enforced": state.auth_enforced,
                        "generated_at": ds.get("generated_at"),
                        "models_count": summary.get("total_models", 0),
                        "quants_count": summary.get("total_quants", 0),
                    },
                )
                return

            if path == "/api/auth/session":
                session_user = self._get_session_user()
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "auth_enforced": state.auth_enforced,
                        "admin_configured": state.admin_configured,
                        "authenticated": session_user is not None,
                        "username": session_user,
                    },
                )
                return

            if path == "/api/auth/tokens":
                if self._get_session_user() is None:
                    self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "Admin session required"})
                    return
                self._send_json(HTTPStatus.OK, {"tokens": state.list_tokens()})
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

            if path == "/ads.txt":
                raw_pub = os.environ.get("AI_PORTAL_ADSENSE_PUB_ID", "").strip()
                if raw_pub and not raw_pub.startswith("pub-"):
                    raw_pub = raw_pub.removeprefix("ca-")
                if raw_pub.startswith("pub-") and "XXXX" not in raw_pub:
                    body = f"google.com, {raw_pub}, DIRECT, f08c47fec0942fa0\n".encode("utf-8")
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/plain; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.send_header("Cache-Control", "public, max-age=3600")
                    self.end_headers()
                    self.wfile.write(body)
                    return

            if path == "/api/eval-tasks":
                eval_file = ROOT_DIR / "runner" / "eval_tasks.json"
                if not eval_file.exists():
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "eval_tasks.json missing"})
                    return
                tasks = json.loads(eval_file.read_text(encoding="utf-8"))
                self._send_json(HTTPStatus.OK, {"tasks": tasks, "count": len(tasks), "domain_weights": DOMAIN_WEIGHTS})
                return

            if path.startswith("/presets/"):
                rel = path[len("/presets/") :].lstrip("/")
                preset_root = state.presets_dir.resolve()
                cand = (preset_root / rel).resolve()
                if cand.is_relative_to(preset_root) and cand.is_file():
                    self._send_file(cand, cache_control="no-cache")
                    return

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

            if path == "/api/auth/login":
                if not state.admin_configured:
                    self._send_json(
                        HTTPStatus.SERVICE_UNAVAILABLE,
                        {
                            "error": "Admin credentials are not configured on server (.env missing AI_PORTAL_ADMIN_PASSWORD_HASH or AI_PORTAL_ADMIN_PASSWORD)."
                        },
                    )
                    return
                try:
                    payload = self._read_json_body(max_bytes=4096)
                except Exception as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                    return
                user = str(payload.get("username", "")).strip()
                pw = str(payload.get("password", ""))
                user_ok = hmac.compare_digest(user.encode("utf-8"), state.admin_user.encode("utf-8"))
                pw_ok = verify_password(
                    pw,
                    password_hash=state.admin_password_hash,
                    plain_password=state.admin_password,
                )
                if not (user_ok and pw_ok):
                    self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "Usuario o contraseña incorrectos"})
                    return
                cookie_val = state.create_session_cookie_value(state.admin_user)
                self._send_json(
                    HTTPStatus.OK,
                    {"ok": True, "username": state.admin_user, "auth_enforced": state.auth_enforced},
                    extra_headers=[("Set-Cookie", self._format_cookie_header(cookie_val, SESSION_TTL_SECONDS))],
                )
                return

            if path == "/api/auth/logout":
                self._send_json(
                    HTTPStatus.OK,
                    {"ok": True},
                    extra_headers=[("Set-Cookie", self._format_cookie_header("", 0))],
                )
                return

            if path == "/api/auth/tokens":
                if self._get_session_user() is None:
                    self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "Inicia sesión en el portal para emitir API keys"})
                    return
                try:
                    payload = self._read_json_body(max_bytes=4096)
                except Exception:
                    payload = {}
                label = str(payload.get("label", "runner"))
                raw_token, record = state.issue_token(label)
                self._send_json(HTTPStatus.CREATED, {"ok": True, "token": raw_token, "record": record})
                return

            if path == "/api/auth/tokens/revoke":
                if self._get_session_user() is None:
                    self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "Inicia sesión en el portal para revocar API keys"})
                    return
                try:
                    payload = self._read_json_body(max_bytes=4096)
                except Exception as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                    return
                token_id = str(payload.get("id", "")).strip()
                if not state.revoke_token(token_id):
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Token ID not found"})
                    return
                self._send_json(HTTPStatus.OK, {"ok": True, "revoked_id": token_id})
                return

            if path == "/api/benchmarks/reset":
                if not self._check_auth():
                    self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "Invalid or missing API key or admin session"})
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
                self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "Invalid or missing API key or admin session"})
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
    auth_dir: Path | None = None,
    require_auth: bool = False,
    admin_user: str = "admin",
    admin_password: str = "",
    admin_password_hash: str = "",
    session_secret: str = "",
) -> tuple[ThreadingHTTPServer, PortalState]:
    """Instantiate configured ThreadingHTTPServer and PortalState (reusable in unit tests)."""
    bdir = benchmarks_dir or (ROOT_DIR / "data" / "benchmarks")
    state = PortalState(
        benchmarks_dir=bdir,
        generated_json=generated_json or (ROOT_DIR / "web" / "src" / "data" / "generated.json"),
        presets_dir=presets_dir or (ROOT_DIR / "web" / "public" / "presets"),
        dist_dir=dist_dir or (ROOT_DIR / "web" / "dist"),
        site_url=site_url,
        api_key=api_key,
        auth_dir=auth_dir or (bdir.parent / "auth"),
        require_auth=require_auth,
        admin_user=admin_user,
        admin_password=admin_password,
        admin_password_hash=admin_password_hash,
        session_secret=session_secret,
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
        "--auth-dir",
        type=Path,
        default=Path(os.environ.get("AI_PORTAL_AUTH_DIR", ROOT_DIR / "data" / "auth")),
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
    parser.add_argument(
        "--require-auth",
        action="store_true",
        default=_env_truthy(os.environ.get("AI_PORTAL_REQUIRE_AUTH", "0")),
    )
    parser.add_argument("--admin-user", default=os.environ.get("AI_PORTAL_ADMIN_USER", "admin"))
    parser.add_argument("--admin-password", default=os.environ.get("AI_PORTAL_ADMIN_PASSWORD", ""))
    parser.add_argument("--admin-password-hash", default=os.environ.get("AI_PORTAL_ADMIN_PASSWORD_HASH", ""))
    parser.add_argument("--session-secret", default=os.environ.get("AI_PORTAL_SESSION_SECRET", ""))
    parser.add_argument("--hash-password", default="", help="Print PBKDF2-SHA256 hash for a password and exit")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.hash_password:
        print(hash_password(args.hash_password))
        return 0
    httpd, state = create_server(
        host=args.host,
        port=args.port,
        benchmarks_dir=args.benchmarks_dir,
        auth_dir=args.auth_dir,
        generated_json=args.generated_json,
        presets_dir=args.presets_dir,
        dist_dir=args.dist_dir,
        site_url=args.site_url,
        api_key=args.api_key,
        require_auth=args.require_auth,
        admin_user=args.admin_user,
        admin_password=args.admin_password,
        admin_password_hash=args.admin_password_hash,
        session_secret=args.session_secret,
    )
    print(
        f"[AI-Portal] Listening on http://{args.host}:{args.port} "
        f"(models={state.dataset.get('summary', {}).get('total_models', 0)}, auth_enforced={state.auth_enforced}, site={args.site_url})"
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
