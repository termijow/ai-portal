"""Sticky TUI dashboard for AI-Portal (Colab Notebook HTML HUD, VT100 TTY scroll region, and plain fallback)."""

from __future__ import annotations

from collections import deque
import html
import os
import shutil
import sys
import time
from typing import Any, Callable


def detect_tui_mode(requested: str = "auto") -> str:
    """Resolve active TUI rendering mode: 'notebook', 'tty', or 'plain'."""
    req = (requested or "auto").strip().lower()
    if req in ("notebook", "tty", "plain"):
        return req
    try:
        from IPython import get_ipython  # type: ignore[import-not-found]

        ip = get_ipython()
        if ip is not None and getattr(ip, "kernel", None) is not None:
            return "notebook"
    except Exception:
        pass
    if sys.stdout.isatty():
        return "tty"
    return "plain"


class StickyBenchmarkHUD:
    """Live TUI showing pinned model, pass/fail, current task, tok/s, In/Out tokens, and $1/$5 API cost."""

    HEADER_ROWS = 6

    def __init__(
        self,
        *,
        total_tasks: int = 27,
        stream_tokens: bool = True,
        full_stdout_stream: bool | None = None,
        mode: str = "auto",
        display_fn: Callable[[Any], Any] | None = None,
    ) -> None:
        self.mode = detect_tui_mode(mode)
        self.total_tasks = max(1, int(total_tasks))
        self.stream_tokens = stream_tokens
        # In notebook mode, rolling TUI box streams live tokens cleanly without flooding Colab's 5,000-line stdout cap
        self.stream_to_stdout = stream_tokens and (
            bool(full_stdout_stream) if full_stdout_stream is not None else self.mode != "notebook"
        )
        self._display_fn = display_fn
        self._handle: Any = None
        self._tty_active = False

        self.model_name = "Preparando modelo..."
        self.quant_label = "-"
        self.gpu_label = ""
        self.queue_pos: tuple[int, int] | None = None
        self.tg128_tps = 0.0
        self.spec_mode = "none"
        self.sync_status = "sin envíos aún"

        self.current_idx = 0
        self.current_task_id = "-"
        self.current_category = "-"
        self.task_started_at = time.time()
        self.suite_started_at = time.time()
        self._task_active = False
        self._in_reason: bool | None = None
        self._last_hud_refresh = 0.0

        self._done_by_id: dict[str, dict[str, Any]] = {}
        self._recent_badges: deque[str] = deque(maxlen=10)
        self._live_lines: deque[str] = deque([""], maxlen=16)
        self._colab_tip_shown = False

        if self.mode == "plain" and not self._colab_tip_shown and (
            os.environ.get("COLAB_RELEASE_TAG") or os.environ.get("COLAB_GPU")
        ):
            self._colab_tip_shown = True
            print(
                "[Tip] Usa '%run -m runner.colab_run_and_push -- ...' en lugar de '!python3 -m ...' "
                "para fijar el panel TUI arriba en Colab."
            )

    def start_model(
        self,
        *,
        model_name: str,
        quant_label: str,
        gpu_label: str = "",
        queue_pos: tuple[int, int] | None = None,
        tg128_tps: float = 0.0,
        spec_mode: str = "none",
        total_tasks: int | None = None,
        existing_tasks: list[dict[str, Any]] | None = None,
    ) -> None:
        """Reset per-model counters, optionally seed resumed tasks, and pin HUD."""
        self.model_name = model_name
        self.quant_label = quant_label
        self.gpu_label = gpu_label
        self.queue_pos = queue_pos
        self.tg128_tps = float(tg128_tps or 0.0)
        self.spec_mode = spec_mode or "none"
        if total_tasks is not None:
            self.total_tasks = max(1, int(total_tasks))
        self.sync_status = "conectando..."
        self.current_idx = 0
        self.current_task_id = "esperando servidor..."
        self.current_category = "-"
        self.suite_started_at = time.time()
        self.task_started_at = self.suite_started_at
        self._task_active = False
        self._in_reason = None
        self._done_by_id = {}
        self._recent_badges.clear()
        self._live_lines = deque([""], maxlen=16)

        if existing_tasks:
            self.seed_completed(existing_tasks)
        self._setup_tty_if_needed()
        self.refresh(force=True)

    def seed_completed(self, tasks_detail: list[dict[str, Any]]) -> None:
        """Seed HUD totals from already-saved tasks (used on resume)."""
        for item in tasks_detail:
            tid = str(item.get("id") or "")
            if not tid:
                continue
            self._done_by_id[tid] = dict(item)
        self.refresh(force=True)

    def set_runtime_metrics(self, *, tg128_tps: float | None = None, spec_mode: str | None = None) -> None:
        if tg128_tps is not None:
            self.tg128_tps = float(tg128_tps)
        if spec_mode is not None:
            self.spec_mode = spec_mode or "none"
        self.refresh(force=True)

    def on_task_start(self, idx: int, task_id: str, category: str) -> None:
        self.current_idx = idx
        self.current_task_id = task_id
        self.current_category = category.upper()
        self.task_started_at = time.time()
        self._task_active = True
        self._in_reason = None
        self._append_live_line(f"[{idx:02d}/{self.total_tasks:02d}] {self.current_category} | {task_id}")
        self.refresh(force=True)
        if self.mode == "plain" and self.stream_tokens:
            for ln in self.render_text_lines():
                print(ln)
            print(f"[{idx:02d}/{self.total_tasks:02d}] {self.current_category} | {task_id}")
        elif self.stream_to_stdout:
            print(f"\n[{idx:02d}/{self.total_tasks:02d}] {self.current_category} | {task_id}")

    def on_task_skipped(self, idx: int, task_id: str, prev_item: dict[str, Any]) -> None:
        self.current_idx = idx
        self.current_task_id = task_id
        self.current_category = str(prev_item.get("category", "other")).upper()
        self._task_active = False
        if str(prev_item.get("id") or ""):
            self._done_by_id[str(prev_item["id"])] = dict(prev_item)
        ok = bool(prev_item.get("passed"))
        lbl = "PASS" if ok else (str(prev_item.get("error") or "") or "FAIL")
        self._recent_badges.append(f"#{idx:02d}:{'OK' if ok else 'X'}")
        self._append_live_line(f"[{idx:02d}/{self.total_tasks:02d}] SKIP (portal) | {task_id} -> {lbl}")
        self.refresh(force=True)
        if self.stream_tokens:
            print(f"[{idx:02d}/{self.total_tasks:02d}] SKIP (guardada en portal) | {task_id} -> {lbl}")

    def on_token(self, tok: str, is_reasoning: bool) -> None:
        if not tok:
            return
        prefix = ""
        if is_reasoning and self._in_reason is not True:
            self._in_reason = True
            prefix = "[💭 <think>] "
        elif (not is_reasoning) and self._in_reason is not False:
            if self._in_reason is True:
                prefix = "\n[💡] "
            else:
                prefix = "[💡] "
            self._in_reason = False

        if self.stream_to_stdout:
            if prefix:
                sys.stdout.write(prefix)
            sys.stdout.write(tok)
            sys.stdout.flush()

        self._append_live_text(prefix + tok)
        if self.mode == "notebook" and (time.time() - self._last_hud_refresh) >= 0.4:
            self.refresh(force=False)

    def on_task_done(self, item: dict[str, Any], *, keep_for_resume: bool = True) -> None:
        self._task_active = False
        tid = str(item.get("id") or "")
        if keep_for_resume and tid:
            self._done_by_id[tid] = dict(item)
        ok = bool(item.get("passed"))
        err = str(item.get("error") or "")
        badge = "OK" if ok else ("LOOP" if err.startswith("REPEAT_LOOP") else "X")
        idx_lbl = self.current_idx or len(self._done_by_id)
        self._recent_badges.append(f"#{idx_lbl:02d}:{badge}")
        self.refresh(force=True)

        if self.stream_tokens:
            if self.stream_to_stdout:
                sys.stdout.write("\n")
            score_val = float(item.get("score", 0.0) or 0.0)
            score_note = f" ({score_val:.0f}/100)" if item.get("check_type") in ("snake_arena_html", "python_suite_exec") else ""
            status_lbl = ("PASS" if ok else (err or "FAIL")) + score_note
            if "final_net_worth_usd" in item:
                status_lbl = f"Capital Final: ${float(item['final_net_worth_usd']):.2f} (ROI {float(item['roi_pct']):+.1f}%, Score {score_val:.1f})"
            print(
                f"  -> [{idx_lbl:02d}/{self.total_tasks:02d}] {tid}: {status_lbl} | "
                f"In:{int(item.get('input_tokens', 0) or 0)} Out:{int(item.get('output_tokens', 0) or 0)} | "
                f"${float(item.get('cost_usd_1_5', 0.0) or 0.0):.5f} ($1/$5) | "
                f"{float(item.get('latency_s', 0.0) or 0.0):.2f}s | "
                f"TTFT:{float(item.get('ttft_ms', 0.0) or 0.0):.0f}ms | {float(item.get('gen_tps', 0.0) or 0.0):.1f} tok/s"
            )
            for pc in (item.get("passed_checks") or [])[:10]:
                print(f"     [OK]   {pc}")
            for fc in (item.get("failed_checks") or [])[:6]:
                print(f"     [FAIL] {fc}")

    def on_sync(self, label: str) -> None:
        self.sync_status = label
        self.refresh(force=False)

    def snapshot(self) -> dict[str, Any]:
        """Compute deterministic cumulative counters from completed tasks."""
        items = list(self._done_by_id.values())
        passed = sum(1 for t in items if t.get("passed"))
        failed = len(items) - passed
        loops = sum(1 for t in items if str(t.get("error") or "").startswith("REPEAT_LOOP"))
        total_in = sum(int(t.get("input_tokens", 0) or 0) for t in items)
        total_out = sum(int(t.get("output_tokens", 0) or 0) for t in items)
        total_reason = sum(int(t.get("reasoning_tokens", 0) or 0) for t in items)
        total_cost = round(sum(float(t.get("cost_usd_1_5", 0.0) or 0.0) for t in items), 5)
        valid_speeds = [
            float(t.get("gen_tps", 0.0) or 0.0)
            for t in items
            if float(t.get("gen_tps", 0.0) or 0.0) > 0
            and (not t.get("error") or str(t.get("error", "")).startswith("UNCLOSED_THINK"))
        ]
        avg_eval_tps = round(sum(valid_speeds) / len(valid_speeds), 1) if valid_speeds else 0.0
        last_tps = float(items[-1].get("gen_tps", 0.0) or 0.0) if items else 0.0
        return {
            "model_name": self.model_name,
            "quant_label": self.quant_label,
            "gpu_label": self.gpu_label,
            "queue_pos": self.queue_pos,
            "done_count": len(items),
            "total_tasks": self.total_tasks,
            "passed": passed,
            "failed": failed,
            "loops": loops,
            "current_idx": self.current_idx,
            "current_task_id": self.current_task_id,
            "current_category": self.current_category,
            "task_elapsed_s": round(max(0.0, time.time() - self.task_started_at), 1),
            "suite_elapsed_s": round(max(0.0, time.time() - self.suite_started_at), 1),
            "tg128_tps": round(self.tg128_tps, 1),
            "avg_eval_tps": avg_eval_tps,
            "last_tps": round(last_tps, 1),
            "spec_mode": self.spec_mode,
            "total_in": total_in,
            "total_out": total_out,
            "total_reason": total_reason,
            "total_cost": total_cost,
            "sync_status": self.sync_status,
            "task_active": self._task_active,
        }

    def render_text_lines(self) -> list[str]:
        """Render fixed 6-line ASCII/ANSI HUD header."""
        s = self.snapshot()
        q_str = f"[{s['queue_pos'][0]}/{s['queue_pos'][1]}] " if s["queue_pos"] else ""
        gpu_str = f" | {s['gpu_label']}" if s["gpu_label"] else ""
        pct = min(100, int((s["done_count"] / max(1, s["total_tasks"])) * 100))
        filled = int((pct / 100.0) * 18)
        bar = "#" * filled + "-" * (18 - filled)
        spec_lbl = f"c/{s['spec_mode']}: {s['avg_eval_tps']:.1f}" if s["spec_mode"] != "none" else f"eval: {s['avg_eval_tps']:.1f}"
        loop_note = f" ({s['loops']} loop)" if s["loops"] > 0 else ""
        cols = max(86, shutil.get_terminal_size((100, 30)).columns)
        inner = min(cols - 2, 108)

        raw_rows = [
            f" {q_str}{s['model_name']} ({s['quant_label']}){gpu_str}",
            f" Pruebas [{bar}] {s['done_count']}/{s['total_tasks']} ({pct}%) | Bien: {s['passed']} | Mal: {s['failed']}{loop_note}",
            f" Actual  [{s['current_idx']:02d}/{s['total_tasks']:02d}] {s['current_category']} :: {s['current_task_id']} ({s['task_elapsed_s']:.0f}s)",
            f" Vel: sinMTP {s['tg128_tps']:.1f} t/s | {spec_lbl} t/s | Tokens Acum In:{s['total_in']:,} Out:{s['total_out']:,} | API($1/$5): ${s['total_cost']:.5f}",
        ]
        border = "+" + "-" * inner + "+"
        return [
            border,
            *[f"|{r[:inner]:<{inner}}|" for r in raw_rows],
            border,
        ]

    def render_html(self) -> str:
        """Render Obsidian-Crimson sticky HUD + bounded live token window for Google Colab."""
        s = self.snapshot()
        q_badge = f"QUEUE {s['queue_pos'][0]}/{s['queue_pos'][1]}" if s["queue_pos"] else "BENCHMARK LIVE"
        pct = min(100, int((s["done_count"] / max(1, s["total_tasks"])) * 100))
        spec_txt = (
            f"<b>c/{html.escape(s['spec_mode'])}:</b> {s['avg_eval_tps']:.1f} tok/s"
            if s["spec_mode"] != "none"
            else f"<b>Eval media:</b> {s['avg_eval_tps']:.1f} tok/s"
        )
        sin_mtp_txt = f"{s['tg128_tps']:.1f} tok/s" if s["tg128_tps"] > 0 else "midiendo..."
        status_dot = "● GENERANDO" if s["task_active"] else "● LISTO"
        status_color = "#ff4d5a" if s["task_active"] else "#22c55e"
        loop_pill = (
            f'<span style="color:#f59e0b;margin-left:8px;">↺ Loop: {s["loops"]}</span>'
            if s["loops"] > 0
            else ""
        )
        badges_html = " ".join(
            f'<span style="padding:1px 6px;border-radius:4px;background:#1b1f27;border:1px solid #2b303b;">{html.escape(b)}</span>'
            for b in self._recent_badges
        )
        stream_preview = html.escape("\n".join(self._live_lines))

        return (
            '<div style="font-family:ui-monospace,SFMono-Regular,Menlo,monospace;background:#0b0c10;color:#e5e7eb;'
            'border:1px solid #8b1e2b;border-radius:10px;padding:12px 14px;margin:4px 0 8px 0;box-shadow:0 4px 18px rgba(0,0,0,0.45);">'
            '  <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;border-bottom:1px solid #222630;padding-bottom:8px;margin-bottom:8px;">'
            '    <div>'
            f'      <span style="background:#9f1239;color:#fff;font-weight:700;font-size:11px;padding:2px 7px;border-radius:4px;margin-right:8px;">{html.escape(q_badge)}</span>'
            f'      <span style="font-size:14px;font-weight:700;color:#f9fafb;">{html.escape(s["model_name"])}</span>'
            f'      <span style="color:#9ca3af;font-size:12px;margin-left:6px;">({html.escape(s["quant_label"])})</span>'
            '    </div>'
            f'    <div style="font-size:12px;color:#9ca3af;">{html.escape(s["gpu_label"])} &nbsp;|&nbsp; <span style="color:{status_color};font-weight:700;">{status_dot} ({s["task_elapsed_s"]:.0f}s)</span></div>'
            '  </div>'
            '  <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(175px,1fr));gap:8px;font-size:12px;margin-bottom:8px;">'
            '    <div style="background:#12141a;border:1px solid #222630;border-radius:6px;padding:6px 9px;">'
            '      <div style="color:#9ca3af;font-size:10px;">PRUEBAS ENTREGADAS</div>'
            f'      <div style="margin-top:2px;"><b style="color:#22c55e;">✔ Bien: {s["passed"]}</b> &nbsp; <b style="color:#ef4444;">✖ Mal: {s["failed"]}</b>{loop_pill} &nbsp; <span style="color:#9ca3af;">({s["done_count"]}/{s["total_tasks"]})</span></div>'
            '    </div>'
            '    <div style="background:#12141a;border:1px solid #222630;border-radius:6px;padding:6px 9px;">'
            '      <div style="color:#9ca3af;font-size:10px;">VELOCIDAD</div>'
            f'      <div style="margin-top:2px;"><b>sin MTP:</b> {sin_mtp_txt} &nbsp;|&nbsp; {spec_txt}</div>'
            '    </div>'
            '    <div style="background:#12141a;border:1px solid #222630;border-radius:6px;padding:6px 9px;">'
            '      <div style="color:#9ca3af;font-size:10px;">TOKENS ACUMULADOS</div>'
            f'      <div style="margin-top:2px;"><b>In:</b> {s["total_in"]:,} &nbsp;|&nbsp; <b>Out:</b> {s["total_out"]:,}</div>'
            '    </div>'
            '    <div style="background:#12141a;border:1px solid #222630;border-radius:6px;padding:6px 9px;">'
            '      <div style="color:#9ca3af;font-size:10px;">COSTO API ($1 / $5)</div>'
            f'      <div style="margin-top:2px;"><b style="color:#fbbf24;">${s["total_cost"]:.5f} USD</b> &nbsp; <span style="color:#9ca3af;">⏱ {s["suite_elapsed_s"]:.0f}s</span></div>'
            '    </div>'
            '  </div>'
            '  <div style="display:flex;justify-content:space-between;align-items:center;font-size:12px;margin-bottom:6px;gap:8px;flex-wrap:wrap;">'
            f'    <div><b>Actual [{s["current_idx"]:02d}/{s["total_tasks"]:02d}]:</b> <span style="color:#fda4af;">{html.escape(s["current_category"])}</span> · {html.escape(s["current_task_id"])}</div>'
            f'    <div style="color:#9ca3af;font-size:11px;">☁ {html.escape(s["sync_status"])}</div>'
            '  </div>'
            '  <div style="background:#181b22;border-radius:4px;height:7px;overflow:hidden;margin-bottom:8px;">'
            f'    <div style="background:linear-gradient(90deg,#be123c,#fb7185);height:100%;width:{pct}%;"></div>'
            '  </div>'
            + (f'<div style="font-size:11px;margin-bottom:8px;display:flex;gap:5px;flex-wrap:wrap;">{badges_html}</div>' if badges_html else "")
            + '  <pre style="background:#07080b;color:#d1d5db;border:1px solid #1f242d;border-radius:6px;padding:8px 10px;margin:0;max-height:190px;overflow-y:auto;white-space:pre-wrap;word-break:break-word;font-size:11px;line-height:1.35;">'
            + (stream_preview or "Esperando tokens del modelo...")
            + "</pre>"
            "</div>"
        )

    def refresh(self, *, force: bool = False) -> None:
        now = time.time()
        if (not force) and (now - self._last_hud_refresh) < 0.25:
            return
        self._last_hud_refresh = now

        if self.mode == "notebook":
            html_str = self.render_html()
            if self._display_fn is not None:
                if self._handle is None:
                    self._handle = self._display_fn(html_str)
                elif hasattr(self._handle, "update"):
                    self._handle.update(html_str)
                else:
                    self._display_fn(html_str)
                return
            try:
                from IPython.display import HTML, display  # type: ignore[import-not-found]

                if self._handle is None:
                    self._handle = display(HTML(html_str), display_id=True)
                else:
                    self._handle.update(HTML(html_str))
            except Exception:
                pass
            return

        if self.mode == "tty" and self._tty_active:
            lines = self.render_text_lines()
            buf = ["\0337"]
            for row_idx, text in enumerate(lines[: self.HEADER_ROWS], 1):
                buf.append(f"\033[{row_idx};1H\033[2K{text}")
            buf.append("\0338")
            sys.stdout.write("".join(buf))
            sys.stdout.flush()

    def close(self) -> None:
        self._task_active = False
        self.refresh(force=True)
        if self._tty_active:
            self._tty_active = False
            sys.stdout.write("\033[r")
            sys.stdout.flush()

    def _setup_tty_if_needed(self) -> None:
        if self.mode != "tty" or self._tty_active:
            return
        rows = max(16, shutil.get_terminal_size((100, 30)).lines)
        start_scroll = self.HEADER_ROWS + 1
        sys.stdout.write(f"\033[2J\033[{start_scroll};{rows}r\033[{start_scroll};1H")
        sys.stdout.flush()
        self._tty_active = True

    def _append_live_line(self, line: str) -> None:
        if self._live_lines and self._live_lines[-1] == "":
            self._live_lines[-1] = line
        else:
            self._live_lines.append(line)
        self._live_lines.append("")

    def _append_live_text(self, chunk: str) -> None:
        parts = chunk.split("\n")
        for idx, part in enumerate(parts):
            if idx > 0:
                self._live_lines.append("")
            if not self._live_lines:
                self._live_lines.append("")
            cur = self._live_lines[-1] + part
            if len(cur) > 140:
                while len(cur) > 140:
                    self._live_lines[-1] = cur[:140]
                    self._live_lines.append("")
                    cur = cur[140:]
            self._live_lines[-1] = cur
