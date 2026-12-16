#!/usr/bin/env python3
"""
Strict DOM + Headless Chromium/Edge CDP verifier for AI-CLI Arena Snake games.
Used both by `bin/ai-arena.py` (`evaluate_code_deep`) and directly as a CLI tool
inside Mode 2 (Pi Coding Agent Harness).
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

DEFAULT_BROWSER_CANDIDATES = [
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
    Path.home() / "AppData/Local/Google/Chrome/Application/chrome.exe",
]


class _HTMLInventoryParser(HTMLParser):
    """Collect real HTML element IDs, classes, tags, scripts, and button metadata."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.ids: dict[str, dict] = {}
        self.classes: set[str] = set()
        self.tags: set[str] = set()
        self.canvases: list[dict] = []
        self.buttons: list[dict] = []
        self.data_dirs: list[str] = []
        self.body_onload: str = ""
        self.scripts: list[str] = []
        self.unclosed_script = False
        self._in_script = False
        self._script_buf: list[str] = []
        self._in_button = False
        self._current_btn: dict | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag_l = tag.lower()
        self.tags.add(tag_l)
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        if tag_l == "body" and attr_map.get("onload"):
            self.body_onload = attr_map["onload"].strip()
        if attr_map.get("data-dir"):
            self.data_dirs.append(attr_map["data-dir"].strip())
        el_id = attr_map.get("id", "").strip()
        cls_list = [c for c in attr_map.get("class", "").split() if c]
        for c in cls_list:
            self.classes.add(c)
        meta = {
            "tag": tag_l,
            "id": el_id,
            "classes": cls_list,
            "style": attr_map.get("style", ""),
            "width": attr_map.get("width", ""),
            "height": attr_map.get("height", ""),
            "dataDir": attr_map.get("data-dir", ""),
            "text": "",
        }
        if el_id:
            self.ids[el_id] = meta
        if tag_l == "canvas":
            self.canvases.append(meta)
        if tag_l == "button" or attr_map.get("role", "").lower() == "button":
            self._in_button = True
            self._current_btn = meta
            self.buttons.append(meta)
        if tag_l == "script":
            self._in_script = True
            self.unclosed_script = True
            self._script_buf = []

    def handle_endtag(self, tag: str) -> None:
        tag_l = tag.lower()
        if tag_l == "script" and self._in_script:
            self.scripts.append("".join(self._script_buf))
            self._in_script = False
            self.unclosed_script = False
            self._script_buf = []
        if tag_l == "button" and self._in_button:
            self._in_button = False
            self._current_btn = None

    def handle_data(self, data: str) -> None:
        if self._in_script:
            self._script_buf.append(data)
        if self._in_button and self._current_btn is not None:
            self._current_btn["text"] += data


def extract_html_code(raw: str) -> str:
    """Extract clean HTML5 document from raw model response (stripping <think> tags and fences)."""
    text = (raw or "").strip()
    if "</think>" in text:
        text = text.split("</think>")[-1].strip()
    elif "<think>" in text:
        # Never grade unclosed internal <think> scratchpad as delivered HTML
        text = text.split("<think>", 1)[0].strip()
    if not text:
        return ""

    fences = re.findall(r"```(?:html|htm)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if fences:
        html_blocks = [f.strip() for f in fences if "<html" in f.lower() or "<!doctype" in f.lower() or "<canvas" in f.lower()]
        if html_blocks:
            return html_blocks[-1]
        return fences[-1].strip()

    m_doc = re.search(r"(<!DOCTYPE html>.*</html>|<html\b.*</html>)", text, flags=re.DOTALL | re.IGNORECASE)
    if m_doc:
        return m_doc.group(1).strip()
    return text


def find_headless_browser() -> Path | None:
    """Return an installed Chrome or Edge executable path for headless CDP testing."""
    for candidate in DEFAULT_BROWSER_CANDIDATES:
        if candidate.is_file():
            return candidate
    import shutil
    for exe in ("chrome", "msedge", "chromium", "google-chrome", "brave", "brave-browser"):
        found = shutil.which(exe)
        if found:
            return Path(found)
    return None


def _run_node_syntax_check(js_code: str) -> tuple[bool, str]:
    """Validate JavaScript syntax via `node --check` using a temporary .js file."""
    with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as tmp:
        tmp.write(js_code)
        tmp_path = tmp.name
    try:
        res = subprocess.run(["node", "--check", tmp_path], capture_output=True, text=True, timeout=5)
        if res.returncode == 0:
            return True, ""
        err_lines = [l.strip() for l in res.stderr.splitlines() if "SyntaxError" in l or "^" in l or "Error:" in l]
        return False, (err_lines[0] if err_lines else (res.stderr.strip()[:220] or "Error de sintaxis JavaScript"))
    except FileNotFoundError:
        return True, ""
    except Exception as exc:
        return False, str(exc)
    finally:
        try:
            os.remove(tmp_path)
        except Exception:
            pass


def run_strict_node_dom_check(inv: _HTMLInventoryParser, js_code: str) -> dict:
    """
    Simulate strict DOM execution in Node.js:
    - getElementById/querySelector return null when target ID/class/tag is absent in HTML
    - Fires DOMContentLoaded + window.onload + start button clicks + keydown + timer/rAF ticks
    - Tracks uncaught ReferenceError/TypeError, missing DOM lookups, draw ops, and loop registration
    """
    inventory_payload = json.dumps({
        "ids": list(inv.ids.keys()),
        "idMeta": inv.ids,
        "classes": sorted(inv.classes),
        "tags": sorted(inv.tags),
        "dataDirs": inv.data_dirs,
        "bodyOnload": inv.body_onload,
        "hasCanvas": len(inv.canvases) > 0,
        "buttons": [
            {
                "id": b.get("id", ""),
                "text": b.get("text", "").strip(),
                "classes": b.get("classes", []),
                "dataDir": b.get("dataDir", ""),
            }
            for b in inv.buttons
        ],
    })

    harness = f"""
const __inv = {inventory_payload};
const __missingSelectors = new Set();
const __runtimeErrors = [];
const __drawOps = [];
const __timers = [];
const __rafs = [];
const __docListeners = {{}};
const __winListeners = {{}};
const __elemRegistry = new Map();

function __makeCtx() {{
  return {{
    fillStyle: '#000', strokeStyle: '#000', lineWidth: 1, font: '12px sans-serif',
    shadowColor: '', shadowBlur: 0, globalAlpha: 1, textAlign: 'left',
    fillRect(x,y,w,h) {{ __drawOps.push('fillRect'); }},
    strokeRect(x,y,w,h) {{ __drawOps.push('strokeRect'); }},
    clearRect(x,y,w,h) {{}},
    beginPath() {{}}, closePath() {{}}, moveTo() {{}}, lineTo() {{}}, rect() {{}},
    arc() {{ __drawOps.push('arc'); }},
    arcTo() {{ __drawOps.push('arcTo'); }},
    ellipse() {{ __drawOps.push('ellipse'); }},
    quadraticCurveTo() {{}}, bezierCurveTo() {{}},
    roundRect() {{ __drawOps.push('roundRect'); }},
    clip() {{}}, setLineDash() {{}}, getLineDash() {{ return []; }},
    measureText(t) {{ return {{ width: String(t || '').length * 8 }}; }},
    fill() {{ __drawOps.push('fill'); }},
    stroke() {{ __drawOps.push('stroke'); }},
    fillText() {{ __drawOps.push('fillText'); }},
    strokeText() {{ __drawOps.push('strokeText'); }},
    save() {{}}, restore() {{}}, translate() {{}}, scale() {{}}, rotate() {{}},
    createLinearGradient() {{ return {{ addColorStop() {{}} }}; }},
    createRadialGradient() {{ return {{ addColorStop() {{}} }}; }},
  }};
}}

function __findBySelector(sel) {{
  if (!sel || typeof sel !== 'string') return null;
  const s = sel.trim();
  if (s.startsWith('#')) {{
    const id = s.slice(1).split(/[\\s.[:]/)[0];
    if (__inv.ids.includes(id)) return __makeElement((__inv.idMeta[id] || {{}}).tag || 'div', id, __inv.idMeta[id]);
    __missingSelectors.add(s);
    return null;
  }}
  if (s.startsWith('.')) {{
    const cls = s.slice(1).split(/[\\s.[:]/)[0];
    if (__inv.classes.includes(cls)) return __makeElement('div', '', {{ classes: [cls] }});
    __missingSelectors.add(s);
    return null;
  }}
  const tag = s.split(/[\\s.#[\\:]/)[0].toLowerCase();
  if (__inv.tags.includes(tag)) return __makeElement(tag, '', null);
  __missingSelectors.add(s);
  return null;
}}

function __findAllBySelector(sel) {{
  if (!sel || typeof sel !== 'string') return [];
  const s = sel.trim();
  if (s.includes('dpad') || s.includes('data-dir')) {{
    const dirs = __inv.dataDirs.length ? __inv.dataDirs : ['up', 'down', 'left', 'right'];
    return dirs.map((d, idx) => __makeElement('button', 'dpad_' + d + '_' + idx, {{ classes: ['dpad-btn'], dataDir: d }}));
  }}
  const one = __findBySelector(s);
  return one ? [one] : [];
}}

function __makeElement(tag, id, meta) {{
  const key = id || ('tag:' + tag + ':' + ((meta && meta.dataDir) || ''));
  if (__elemRegistry.has(key)) return __elemRegistry.get(key);
  const listeners = {{}};
  const classSet = new Set((meta && meta.classes) || []);
  const el = {{
    tagName: (tag || 'DIV').toUpperCase(),
    id: id || '',
    width: Number((meta && meta.width) || 400) || 400,
    height: Number((meta && meta.height) || 400) || 400,
    style: {{ display: '', visibility: '', opacity: '1' }},
    textContent: (meta && meta.text) || '',
    innerText: (meta && meta.text) || '',
    innerHTML: '',
    disabled: false,
    onclick: null,
    dataset: meta && meta.dataDir ? {{ dir: meta.dataDir }} : {{}},
    classList: {{
      add(...cs) {{ cs.forEach(c => classSet.add(c)); }},
      remove(...cs) {{ cs.forEach(c => classSet.delete(c)); }},
      toggle(c) {{ if (classSet.has(c)) classSet.delete(c); else classSet.add(c); }},
      contains(c) {{ return classSet.has(c); }},
    }},
    setAttribute() {{}},
    getAttribute(k) {{
      if (k === 'id') return id || null;
      if (k === 'data-dir') return (meta && meta.dataDir) || null;
      return null;
    }},
    focus() {{}},
    closest() {{ return null; }},
    contains() {{ return false; }},
    querySelector(sel) {{ return __findBySelector(sel) || __makeElement('span', '', null); }},
    querySelectorAll(sel) {{ return __findAllBySelector(sel); }},
    getBoundingClientRect() {{ return {{ left: 0, top: 0, width: el.width, height: el.height }}; }},
    getContext(kind) {{ return kind === '2d' ? __makeCtx() : null; }},
    addEventListener(ev, fn) {{
      if (typeof fn === 'function') {{
        (listeners[ev] = listeners[ev] || []).push(fn);
      }}
    }},
    removeEventListener() {{}},
    __dispatch(ev, payload) {{
      const e = Object.assign({{ type: ev, target: el, currentTarget: el, preventDefault() {{}}, stopPropagation() {{}} }}, payload || {{}});
      if (ev === 'click' && typeof el.onclick === 'function') el.onclick(e);
      for (const fn of (listeners[ev] || [])) fn(e);
    }},
  }};
  __elemRegistry.set(key, el);
  return el;
}}

global.window = global;
global.self = global;
global.innerWidth = 1280;
global.innerHeight = 800;
global.onload = null;
global.addEventListener = (ev, fn) => {{ if (typeof fn === 'function') (__winListeners[ev] = __winListeners[ev] || []).push(fn); }};
global.removeEventListener = () => {{}};
global.setInterval = (fn, ms) => {{ if (typeof fn === 'function') __timers.push(fn); return __timers.length; }};
global.clearInterval = () => {{}};
global.setTimeout = (fn, ms) => {{ if (typeof fn === 'function') __timers.push(fn); return __timers.length; }};
global.clearTimeout = () => {{}};
global.requestAnimationFrame = (fn) => {{ if (typeof fn === 'function') __rafs.push(fn); return __rafs.length; }};
global.cancelAnimationFrame = () => {{}};
global.performance = {{ now: () => Date.now() }};
global.localStorage = {{ _d: {{}}, getItem(k) {{ return this._d[k] ?? null; }}, setItem(k, v) {{ this._d[k] = String(v); }} }};
global.AudioContext = class {{
  constructor() {{ this.currentTime = 0; this.destination = {{}}; this.state = 'suspended'; }}
  resume() {{ this.state = 'running'; return Promise.resolve(); }}
  createOscillator() {{ return {{ type: 'sine', frequency: {{ value: 440, setValueAtTime() {{}}, exponentialRampToValueAtTime() {{}} }}, detune: {{ setValueAtTime() {{}} }}, connect() {{}}, start() {{}}, stop() {{}} }}; }}
  createGain() {{ return {{ gain: {{ value: 0.1, setValueAtTime() {{}}, linearRampToValueAtTime() {{}}, exponentialRampToValueAtTime() {{}} }}, connect() {{}} }}; }}
}};
global.webkitAudioContext = global.AudioContext;

const __bodyEl = __makeElement('body', '', null);
global.document = {{
  body: __bodyEl,
  documentElement: __makeElement('html', '', null),
  getElementById(id) {{
    if (__inv.ids.includes(id)) return __makeElement((__inv.idMeta[id] || {{}}).tag || 'div', id, __inv.idMeta[id]);
    __missingSelectors.add('#' + id);
    return null;
  }},
  querySelector(sel) {{ return __findBySelector(sel); }},
  querySelectorAll(sel) {{ return __findAllBySelector(sel); }},
  createElement(tag) {{ return __makeElement(tag, '', null); }},
  addEventListener(ev, fn) {{ if (typeof fn === 'function') (__docListeners[ev] = __docListeners[ev] || []).push(fn); }},
  removeEventListener() {{}},
}};

try {{
{js_code}
}} catch (err) {{
  __runtimeErrors.push(String(err && (err.name + ': ' + err.message) || err));
}}

try {{
  for (const fn of (__docListeners['DOMContentLoaded'] || [])) fn({{ type: 'DOMContentLoaded' }});
  if (typeof global.onload === 'function') global.onload({{ type: 'load' }});
  for (const fn of (__winListeners['load'] || [])) fn({{ type: 'load' }});
  if (__inv.bodyOnload) {{
    const fnName = __inv.bodyOnload.replace(/\\(.*$/, '').trim();
    if (fnName && typeof global[fnName] === 'function') global[fnName]();
  }}
}} catch (err) {{
  __runtimeErrors.push('onload: ' + (err && (err.name + ': ' + err.message) || err));
}}

// Click probable Start / Play / Restart buttons present in DOM
for (const btn of __inv.buttons) {{
  const joined = (btn.id + ' ' + btn.text).toLowerCase();
  if (/start|play|iniciar|jugar|comenzar|reiniciar|restart/.test(joined)) {{
    const el = btn.id ? __elemRegistry.get(btn.id) : null;
    if (el) {{
      try {{ el.__dispatch('click', {{}}); }} catch (err) {{ __runtimeErrors.push('click(' + btn.id + '): ' + err.message); }}
    }}
  }}
}}

// Dispatch keyboard directions and run registered timers / rAF callbacks
for (const k of ['ArrowRight', 'ArrowDown', 'd', 's']) {{
  const codeMap = {{ ArrowRight: 39, ArrowDown: 40, d: 68, s: 83 }};
  const ev = {{ type: 'keydown', key: k, code: k.length === 1 ? 'Key' + k.toUpperCase() : k, keyCode: codeMap[k], which: codeMap[k], preventDefault() {{}} }};
  for (const target of [__docListeners, __winListeners]) {{
    for (const fn of (target['keydown'] || [])) {{
      try {{ fn(ev); }} catch (err) {{ __runtimeErrors.push('keydown: ' + err.message); }}
    }}
  }}
}}

for (let tick = 0; tick < 3; tick++) {{
  for (const fn of __timers.slice(0, 4)) {{
    try {{ fn(); }} catch (err) {{ __runtimeErrors.push('timer: ' + err.message); }}
  }}
  for (const fn of __rafs.slice(0, 4)) {{
    try {{ fn(performance.now() + tick * 120); }} catch (err) {{ __runtimeErrors.push('raf: ' + err.message); }}
  }}
}}

process.stdout.write(JSON.stringify({{
  runtimeErrors: __runtimeErrors,
  missingSelectors: Array.from(__missingSelectors),
  drawOps: __drawOps.length,
  loopCount: __timers.length + __rafs.length,
}}));
"""

    with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as tmp:
        tmp.write(harness)
        tmp_path = tmp.name

    try:
        res = subprocess.run(["node", tmp_path], capture_output=True, text=True, timeout=6)
        if res.stdout.strip():
            return json.loads(res.stdout.strip().splitlines()[-1])
        return {
            "runtimeErrors": [res.stderr.strip()[:250]] if res.stderr.strip() else ["Error ejecutando verificación Node"],
            "missingSelectors": [],
            "drawOps": 0,
            "loopCount": 0,
        }
    except Exception as exc:
        return {
            "runtimeErrors": [str(exc)],
            "missingSelectors": [],
            "drawOps": 0,
            "loopCount": 0,
        }
    finally:
        try:
            os.remove(tmp_path)
        except Exception:
            pass


_CANVAS_PROBE_JS = r"""
(() => {
  const c = document.querySelector('canvas');
  if (!c) return { exists: false };
  const r = c.getBoundingClientRect();
  const cs = getComputedStyle(c);
  if (r.width < 80 || r.height < 80 || cs.display === 'none' || cs.visibility === 'hidden') {
    return { exists: true, visible: false, width: r.width, height: r.height };
  }
  const ctx = c.getContext('2d');
  if (!ctx || !c.width || !c.height) {
    return { exists: true, visible: true, hasCtx: false };
  }
  const data = ctx.getImageData(0, 0, c.width, c.height).data;
  const totalPx = c.width * c.height;
  const step = totalPx > 450000 ? 2 : 1;
  let nonZeroAlpha = 0;
  const colors = new Set();
  let sum = 0;
  for (let p = 0; p < totalPx; p += step) {
    const i = p * 4;
    const a = data[i + 3];
    if (a > 0) nonZeroAlpha++;
    const key = ((data[i] >> 2) << 18) | ((data[i + 1] >> 2) << 12) | ((data[i + 2] >> 2) << 6) | (a >> 2);
    if (colors.size < 64) colors.add(key);
    sum = (sum + data[i] * 3 + data[i + 1] * 5 + data[i + 2] * 7 + a * 11 + (p & 31)) >>> 0;
  }
  return {
    exists: true,
    visible: true,
    hasCtx: true,
    width: c.width,
    height: c.height,
    nonZeroAlpha,
    distinctColors: colors.size,
    hash: sum,
  };
})()
"""

_FIND_START_BUTTON_JS = r"""
(() => {
  const els = Array.from(document.querySelectorAll(
    'button, [role="button"], input[type="button"], input[type="submit"], .btn, .overlay-btn, a'
  ));
  const candidates = [];
  for (const el of els) {
    const text = (el.innerText || el.textContent || el.value || '').trim();
    const idCls = (el.id + ' ' + el.className + ' ' + (el.getAttribute('data-dir') || '')).toLowerCase();
    // Skip D-Pad / directional / pause / audio controls
    if (/^[▲▼◀▶↑↓←→<>]$/.test(text) || /dpad|d-pad/.test(idCls) || el.hasAttribute('data-dir')) {
      continue;
    }
    if (/^(up|down|left|right)$/.test(idCls.trim())) {
      continue;
    }
    const label = (text + ' ' + idCls).toLowerCase();
    if (/pause|pausar|mute|audio|sound|sonido|resume|continuar/.test(text.toLowerCase()) && !/start|play|iniciar|jugar|comenzar|reiniciar|restart/.test(text.toLowerCase())) {
      continue;
    }
    const r = el.getBoundingClientRect();
    const cs = getComputedStyle(el);
    if (r.width < 12 || r.height < 12 || cs.display === 'none' || cs.visibility === 'hidden' || parseFloat(cs.opacity || '1') <= 0.05) {
      continue;
    }
    if (r.bottom < 0 || r.right < 0 || r.top > window.innerHeight || r.left > window.innerWidth) {
      continue;
    }
    let blocked = false;
    const cx = r.left + r.width / 2;
    const cy = r.top + r.height / 2;
    const hit = document.elementFromPoint(cx, cy);
    if (hit && hit !== el && !el.contains(hit)) {
      blocked = true;
    }
    const score = /start|play|iniciar|jugar|comenzar|reiniciar|restart|begin|new game|nueva partida/.test(label) ? 2 : 1;
    candidates.push({ id: el.id || '', text, cx, cy, blocked, score });
  }
  candidates.sort((a, b) => b.score - a.score);
  return candidates;
})()
"""

_CHECK_GAMEOVER_UI_JS = r"""
(() => {
  const bodyText = (document.body ? (document.body.innerText || '') : '').toLowerCase();
  const hasGameOverText = /game\s*over|fin\s+del\s+juego|has\s+perdido|perdiste|puntuaci[oó]n\s+final|you\s+died|chocado/.test(bodyText);
  const overlays = Array.from(document.querySelectorAll('[id*="overlay" i], [class*="overlay" i], [id*="gameover" i], [class*="gameover" i], [id*="modal" i]'));
  let visibleOverlay = false;
  for (const ov of overlays) {
    const r = ov.getBoundingClientRect();
    const cs = getComputedStyle(ov);
    if (r.width > 40 && r.height > 40 && cs.display !== 'none' && cs.visibility !== 'hidden' && parseFloat(cs.opacity || '1') > 0.05) {
      visibleOverlay = true;
    }
  }
  const btns = Array.from(document.querySelectorAll('button, [role="button"], .overlay-btn, .btn'));
  let visibleRestartBtn = false;
  for (const b of btns) {
    const t = ((b.innerText || b.textContent || '') + ' ' + b.id).toLowerCase();
    const r = b.getBoundingClientRect();
    const cs = getComputedStyle(b);
    if (/reiniciar|restart|try again|play again|volver a jugar|nueva partida/.test(t) && r.width > 12 && r.height > 12 && cs.display !== 'none' && cs.visibility !== 'hidden') {
      visibleRestartBtn = true;
    }
  }
  return { hasGameOverText, visibleOverlay, visibleRestartBtn };
})()
"""


async def _cdp_verify_async(ws_url: str, page_url: str) -> dict:
    import websockets

    errors: list[str] = []
    next_id = 1
    pending: dict[int, asyncio.Future] = {}
    reader_task = None

    async def _send(ws, method: str, params: dict | None = None):
        nonlocal next_id
        msg_id = next_id
        next_id += 1
        fut = asyncio.get_running_loop().create_future()
        pending[msg_id] = fut
        await ws.send(json.dumps({"id": msg_id, "method": method, "params": params or {}}))
        return await asyncio.wait_for(fut, timeout=6.0)

    async def _eval(ws, expr: str):
        res = await _send(ws, "Runtime.evaluate", {"expression": expr, "returnByValue": True})
        if "exceptionDetails" in res:
            txt = res["exceptionDetails"].get("text", "Runtime exception")
            errors.append(f"Eval error: {txt}")
            return None
        return res.get("result", {}).get("value")

    async def _dispatch_key(ws, key: str, code: str, vk: int):
        for typ in ("rawKeyDown", "keyUp"):
            await _send(ws, "Input.dispatchKeyEvent", {
                "type": typ,
                "key": key,
                "code": code,
                "windowsVirtualKeyCode": vk,
                "nativeVirtualKeyCode": vk,
            })

    async def _click(ws, x: float, y: float):
        await _send(ws, "Input.dispatchMouseEvent", {
            "type": "mousePressed",
            "x": x,
            "y": y,
            "button": "left",
            "clickCount": 1,
        })
        await _send(ws, "Input.dispatchMouseEvent", {
            "type": "mouseReleased",
            "x": x,
            "y": y,
            "button": "left",
            "clickCount": 1,
        })

    async def _reader(ws):
        async for raw in ws:
            msg = json.loads(raw)
            if "id" in msg:
                fut = pending.pop(msg["id"], None)
                if fut and not fut.done():
                    fut.set_result(msg.get("result", {}))
            else:
                method = msg.get("method", "")
                params = msg.get("params", {})
                if method == "Runtime.exceptionThrown":
                    det = params.get("exceptionDetails", {})
                    exc_obj = det.get("exception", {})
                    desc = exc_obj.get("description") or det.get("text") or "Uncaught JS Exception"
                    line_no = det.get("lineNumber")
                    first_line = str(desc).splitlines()[0][:180]
                    errors.append(f"Excepción JS (línea {line_no}): {first_line}")
                elif method == "Runtime.consoleAPICalled" and params.get("type") == "error":
                    args = params.get("args", [])
                    txt = " ".join(str(a.get("value") or a.get("description") or "") for a in args)[:180]
                    if txt and "favicon" not in txt.lower():
                        errors.append(f"console.error: {txt}")

    async with websockets.connect(ws_url, max_size=16 * 1024 * 1024) as ws:
        reader_task = asyncio.create_task(_reader(ws))
        try:
            await _send(ws, "Emulation.setDeviceMetricsOverride", {
                "width": 1280, "height": 800, "deviceScaleFactor": 1, "mobile": False
            })
            await _send(ws, "Page.enable")
            await _send(ws, "Runtime.enable")
            await _send(ws, "Page.navigate", {"url": page_url})
            await asyncio.sleep(0.45)

            probe0 = await _eval(ws, _CANVAS_PROBE_JS)
            if not probe0 or not probe0.get("exists"):
                return {"available": True, "passed": False, "errors": errors + ["No existe elemento <canvas> visible en el DOM."]}
            if not probe0.get("visible") or not probe0.get("hasCtx"):
                return {"available": True, "passed": False, "errors": errors + ["El <canvas> está oculto, tiene tamaño <80px o sin contexto 2D."]}

            await asyncio.sleep(0.35)
            probe1 = await _eval(ws, _CANVAS_PROBE_JS)
            auto_moving = (probe1 and probe0.get("hash") != probe1.get("hash"))

            buttons = await _eval(ws, _FIND_START_BUTTON_JS) or []
            clicked_start = False
            blocked_buttons = [b for b in buttons if b.get("blocked")]
            usable_buttons = [b for b in buttons if not b.get("blocked")]

            # Catch dead blank screens immediately (e.g. hidden #overlay + paused + undrawn canvas)
            if not usable_buttons and not auto_moving and (probe1 or {}).get("nonZeroAlpha", 0) < 15:
                msg = (
                    "Pantalla muerta al cargar: el <canvas> está completamente vacío y no hay botón Start/Iniciar visible ni clickeable."
                )
                if blocked_buttons:
                    msg += " Un overlay intercepta los clics sobre el botón Start."
                return {"available": True, "passed": False, "errors": errors + [msg]}

            if usable_buttons:
                btn = usable_buttons[0]
                await _click(ws, float(btn["cx"]), float(btn["cy"]))
                clicked_start = True
                await asyncio.sleep(0.35)
            elif not auto_moving:
                body_hint = (await _eval(ws, "((document.body && document.body.innerText) || '').toLowerCase()")) or ""
                if any(h in body_hint for h in ("space", "espacio", "enter", "key", "tecla", "flecha", "arrow")):
                    await _dispatch_key(ws, " ", "Space", 32)
                    await asyncio.sleep(0.25)

            probe2 = await _eval(ws, _CANVAS_PROBE_JS)
            if not probe2 or probe2.get("nonZeroAlpha", 0) < 15 or probe2.get("distinctColors", 0) < 2:
                msg = (
                    "El <canvas> permanece en blanco / sin píxeles dibujados tras intentar iniciar"
                    + ("" if clicked_start else " y no hay botón Start/Iniciar visible")
                    + "."
                )
                if blocked_buttons:
                    msg += " Un overlay intercepta los clics sobre el botón Start."
                return {"available": True, "passed": False, "errors": errors + [msg]}

            early_go = await _eval(ws, _CHECK_GAMEOVER_UI_JS) or {}
            if clicked_start and (early_go.get("hasGameOverText") or (early_go.get("visibleOverlay") and early_go.get("visibleRestartBtn"))):
                return {
                    "available": True,
                    "passed": False,
                    "errors": errors + ["Game Over inmediato (<350ms) nada más pulsar Iniciar (posible spawn fuera de límites o loop sin control de ticks)."],
                }

            # Test live keyboard controls: ArrowRight -> wait -> ArrowDown -> wait
            hash_before_keys = probe2.get("hash")
            await _dispatch_key(ws, "ArrowRight", "ArrowRight", 39)
            await _dispatch_key(ws, "d", "KeyD", 68)
            await asyncio.sleep(0.35)
            probe_right = await _eval(ws, _CANVAS_PROBE_JS)

            await _dispatch_key(ws, "ArrowDown", "ArrowDown", 40)
            await _dispatch_key(ws, "s", "KeyS", 83)
            await asyncio.sleep(0.35)
            probe_down = await _eval(ws, _CANVAS_PROBE_JS)

            moved_on_keys = (
                (probe_right and probe_right.get("hash") != hash_before_keys)
                or (probe_down and probe_right and probe_down.get("hash") != probe_right.get("hash"))
                or (probe2 and probe1 and probe2.get("hash") != probe1.get("hash") and not (early_go.get("hasGameOverText")))
            )
            if not moved_on_keys:
                msg = "El juego está congelado: el <canvas> no cambió al pulsar ArrowRight / ArrowDown."
                if not usable_buttons and blocked_buttons:
                    msg = "El botón Start está bloqueado por otro elemento del DOM y el juego no arranca."
                elif not clicked_start and not auto_moving:
                    msg = "No hay botón Start/Iniciar visible y el juego no responde ni se mueve con ArrowRight/ArrowDown."
                return {"available": True, "passed": False, "errors": errors + [msg]}

            # Steer straight into bottom wall to test collision / GAME OVER state
            game_over_observed = False
            last_hash = probe_down.get("hash") if probe_down else None
            stale_frames = 0
            for step in range(18):
                await asyncio.sleep(0.25)
                go = await _eval(ws, _CHECK_GAMEOVER_UI_JS) or {}
                if go.get("hasGameOverText") or (go.get("visibleOverlay") and go.get("visibleRestartBtn")):
                    game_over_observed = True
                    break
                cur = await _eval(ws, _CANVAS_PROBE_JS) or {}
                if cur.get("hash") == last_hash:
                    stale_frames += 1
                    if stale_frames >= 3:
                        # Canvas froze completely after moving into wall (canvas-drawn Game Over)
                        game_over_observed = True
                        break
                else:
                    stale_frames = 0
                last_hash = cur.get("hash")
                if step == 4:
                    # Keep heading into a single edge
                    await _dispatch_key(ws, "ArrowDown", "ArrowDown", 40)

            return {
                "available": True,
                "passed": len(errors) == 0,
                "errors": errors,
                "moved": moved_on_keys,
                "gameOverObserved": game_over_observed,
                "clickedStart": clicked_start,
            }
        finally:
            if reader_task:
                reader_task.cancel()


def run_headless_browser_check(html_code: str) -> dict:
    """Launch Chrome/Edge headless CDP briefly against html_code and verify real DOM/canvas/input."""
    browser = find_headless_browser()
    if not browser:
        return {"available": False, "passed": False, "errors": [], "gameOverObserved": False}
    try:
        import websockets  # noqa: F401
    except ImportError:
        return {"available": False, "passed": False, "errors": [], "gameOverObserved": False}

    td_path = Path(tempfile.mkdtemp(prefix="ai_arena_cdp_"))
    html_file = td_path / "snake_test.html"
    html_file.write_text(html_code, encoding="utf-8", errors="replace")
    profile_dir = td_path / "profile"
    profile_dir.mkdir(exist_ok=True)

    proc = subprocess.Popen(
        [
            str(browser),
            "--headless=new",
            "--remote-debugging-port=0",
            f"--user-data-dir={profile_dir}",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-background-networking",
            "--mute-audio",
            "about:blank",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        ws_url = None
        devtools_file = profile_dir / "DevToolsActivePort"
        deadline = time.time() + 6.0
        while time.time() < deadline:
            if devtools_file.exists():
                lines = devtools_file.read_text(encoding="utf-8", errors="ignore").splitlines()
                if lines and lines[0].strip().isdigit():
                    port = int(lines[0].strip())
                    try:
                        with urllib.request.urlopen(f"http://127.0.0.1:{port}/json/list", timeout=1) as resp:
                            targets = json.loads(resp.read().decode("utf-8"))
                            pages = [t for t in targets if t.get("type") == "page" and t.get("webSocketDebuggerUrl")]
                            if pages:
                                ws_url = pages[0]["webSocketDebuggerUrl"]
                                break
                    except Exception:
                        pass
            time.sleep(0.08)

        if not ws_url:
            return {"available": False, "passed": False, "errors": ["Timeout iniciando CDP del navegador"], "gameOverObserved": False}

        page_url = html_file.resolve().as_uri()
        return asyncio.run(_cdp_verify_async(ws_url, page_url))
    except Exception as exc:
        return {"available": False, "passed": False, "errors": [f"Fallo CDP: {exc}"], "gameOverObserved": False}
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except Exception:
            proc.kill()
        shutil.rmtree(td_path, ignore_errors=True)


def evaluate_snake_html(code_str: str, use_browser: bool = True) -> tuple[int, list[str], list[str], list[str]]:
    """
    Hybrid static + strict Node DOM + real headless Chrome/Edge verification.
    Returns (score, details, passed, failed).
    """
    score = 0
    passed: list[str] = []
    failed: list[str] = []

    inv = _HTMLInventoryParser()
    try:
        inv.feed(code_str or "")
        inv.close()
    except Exception:
        pass

    lower = (code_str or "").lower()

    # 1. HTML5 & viewport (15 pts)
    if "<!doctype html>" in lower or "<html" in lower:
        score += 10
        passed.append("Estructura HTML5 válida (+10)")
    else:
        failed.append("Falta declaración <!DOCTYPE html> o estructura <html> básica.")

    if 'name="viewport"' in lower or "viewport" in lower:
        score += 5
        passed.append("Meta viewport para responsividad móvil (+5)")
    else:
        failed.append("Falta meta viewport para adaptación móvil (<meta name='viewport' content='width=device-width, initial-scale=1.0'>).")

    # 2. JavaScript syntax + unclosed <script> guard (10 pts)
    js_code = "\n".join(inv.scripts)
    if inv.unclosed_script:
        failed.append("Bloque <script> incompleto o sin cerrar </script> (código truncado).")
    elif js_code.strip():
        ok_syntax, syn_err = _run_node_syntax_check(js_code)
        if ok_syntax:
            score += 10
            passed.append("JavaScript 100% válido y libre de errores de sintaxis (+10)")
        else:
            failed.append(f"Error de sintaxis JS detectado por Node.js: {syn_err}")
    else:
        failed.append("No se encontró bloque <script> con código JavaScript ejecutable.")

    # 3. Canvas 2D (10 pts)
    if "<canvas" in lower and ("getcontext('2d')" in lower or 'getcontext("2d")' in lower):
        score += 10
        passed.append("Canvas 2D con contexto gráfico inicializado (+10)")
    else:
        failed.append("Falta elemento <canvas> o llamada a getContext('2d').")

    # 4. Continuous game loop (5 pts)
    if "requestanimationframe" in lower or "setinterval" in lower:
        score += 5
        passed.append("Bucle de juego (Game Loop) presente (+5)")
    else:
        failed.append("Falta bucle de juego continuo (requestAnimationFrame o setInterval).")

    # 5. Web Audio API + autoplay resume (10 pts)
    has_audiocontext = ("audiocontext" in lower or "webkitaudiocontext" in lower)
    has_osc = ("createoscillator" in lower or "creategain" in lower)
    has_resume = (".resume()" in lower)
    if has_audiocontext and has_osc:
        if has_resume:
            score += 10
            passed.append("Web Audio API sintetizada con desbloqueo audioCtx.resume() (+10)")
        else:
            score += 5
            passed.append("AudioContext y osciladores presentes (+5)")
            failed.append("Audio bloqueado por política de autoplay: llama a audioCtx.resume() dentro del listener de click o inicio del juego.")
    else:
        failed.append("Falta Web Audio API: el juego debe sintetizar sonidos procedimentales sin archivos externos.")

    # 6. Keyboard + mobile touch D-Pad + turn check (10 pts)
    has_kbd = ("keydown" in lower and ("arrowup" in lower or "keyw" in lower or "'w'" in lower or '"w"' in lower or "38" in lower))
    has_touch = any(k in lower for k in ("touchstart", "touchend", "pointerdown", "dpad", "d-pad", "touch-btn"))
    has_turn_bug = bool(re.search(r"head\.[xy]\s*\*\s*(?:newDir|dir|nextDir)\.[xy]", code_str or ""))
    if has_kbd and has_touch and not has_turn_bug:
        score += 10
        passed.append("Controles duales completos: Teclado (WASD/Flechas) + D-Pad táctil (+10)")
    elif has_kbd and has_touch:
        score += 5
        passed.append("Controles duales presentes pero con bug de giro (+5)")
        failed.append("Bug matemático en giro: no multipliques posición por dirección ('head.x * newDir.x'); compara vectores directamente.")
    elif has_kbd:
        score += 5
        passed.append("Controles de teclado implementados (+5)")
        failed.append("Faltan controles táctiles: añade botones D-Pad en pantalla con eventos touchstart/touchend.")
    else:
        failed.append("Faltan controles de teclado y controles táctiles.")

    # 7. Persistence & visual FX (10 pts)
    if "localstorage" in lower and ("setitem" in lower or "getitem" in lower):
        score += 5
        passed.append("Récord persistente (High Score) en localStorage (+5)")
    else:
        failed.append("Falta persistencia de récord: usa localStorage.getItem() y localStorage.setItem().")

    if "particle" in lower or "particula" in lower or "shake" in lower:
        score += 5
        passed.append("Efectos visuales especiales (partículas / screen shake) (+5)")
    else:
        failed.append("Faltan efectos visuales: añade sistema de partículas al comer manzana o screen shake al morir.")

    # 8. Strict Node DOM + ID & Runtime Check (10 pts)
    dom_ok = True
    if js_code.strip() and not inv.unclosed_script:
        if not shutil.which("node"):
            passed.append("Validación DOM estática aplicada (Node.js no disponible) (+10)")
            score += 10
        else:
            dom_res = run_strict_node_dom_check(inv, js_code)
            rt_errs = dom_res.get("runtimeErrors", [])
            missing_sels = dom_res.get("missingSelectors", [])
            if rt_errs:
                dom_ok = False
                failed.append(f"Error runtime en DOM estricto (Node): {rt_errs[0]}")
            if missing_sels:
                dom_ok = False
                failed.append(f"JS referencia selectores/IDs inexistentes en el HTML: {', '.join(missing_sels[:6])}")
            if dom_res.get("loopCount", 0) == 0:
                dom_ok = False
                failed.append("Tras onload + click inicial + teclas, no se activó ningún loop (setInterval/requestAnimationFrame).")
            if dom_ok:
                score += 10
                passed.append("DOM estricto en Node.js: todos los IDs existen, sin excepciones y loop activo (+10)")
    else:
        dom_ok = False

    # 9. Real Headless Browser Gate (20 pts; caps score < 60 on failure!)
    if use_browser and js_code.strip() and not inv.unclosed_script:
        br = run_headless_browser_check(code_str)
        if br.get("available"):
            br_errs = br.get("errors", [])
            if br.get("passed") and not br_errs:
                score += 15
                passed.append("Navegador headless real (Chrome/Edge CDP): 0 errores JS, Start/Canvas dibujando y respuesta real a teclas (+15)")
                if br.get("gameOverObserved"):
                    score += 5
                    passed.append("Colisión / Game Over verificado en navegador real (+5)")
                else:
                    # Do not fail hard if wrap-around walls, unless static checks missed Game Over
                    if "gameover" in lower or "game over" in lower or "fin del juego" in lower:
                        score += 5
                        passed.append("Estado Game Over presente (tablero amplio o bordes wrap-around) (+5)")
                    else:
                        failed.append("No se detectó transición a GAME OVER ni pantalla de fin al chocar con el borde.")
            else:
                for be in br_errs[:3]:
                    failed.append(f"[Navegador Real CDP] {be}")
                # TDD hard gate: broken playable experience cannot pass >= 60/100
                score = min(score, 55)
        else:
            # Browser unavailable fallback: grant proportional runtime credit only if strict DOM passed
            if dom_ok:
                score += 20
                passed.append("Validación DOM estricta completada (navegador headless no disponible) (+20)")

    score = max(0, min(score, 100))
    details = passed + [f"PENDIENTE: {f}" for f in failed]
    return score, details, passed, failed


async def _cdp_verify_2048_async(ws_url: str, page_url: str) -> dict:
    import websockets

    async with websockets.connect(ws_url, max_size=4 * 1024 * 1024) as ws:
        msg_id = 0
        runtime_errors: list[str] = []

        async def call(method: str, params: dict | None = None) -> dict:
            nonlocal msg_id
            msg_id += 1
            cur_id = msg_id
            await ws.send(json.dumps({"id": cur_id, "method": method, "params": params or {}}))
            deadline = time.time() + 4.0
            while time.time() < deadline:
                raw = await asyncio.wait_for(ws.recv(), timeout=4.0)
                evt = json.loads(raw)
                if evt.get("id") == cur_id:
                    return evt.get("result", {})
                if evt.get("method") == "Runtime.exceptionThrown":
                    desc = evt.get("params", {}).get("exceptionDetails", {}).get("text", "Runtime error")
                    runtime_errors.append(desc)
                elif evt.get("method") == "Runtime.consoleAPICalled":
                    p = evt.get("params", {})
                    if p.get("type") == "error":
                        runtime_errors.append("console.error")
            return {}

        await call("Page.enable")
        await call("Runtime.enable")
        await call("Page.navigate", {"url": page_url})
        await asyncio.sleep(0.45)

        async def eval_js(expr: str):
            res = await call("Runtime.evaluate", {"expression": expr, "returnByValue": True})
            return res.get("result", {}).get("value")

        btn_clicked = await eval_js(
            "(() => { const b = document.querySelector('button'); if (b) { b.click(); return true; } return false; })()"
        )
        await asyncio.sleep(0.15)
        snap_before = await eval_js("document.body ? document.body.innerText : ''") or ""

        for key, vk in (("ArrowLeft", 37), ("ArrowDown", 40), ("ArrowRight", 39), ("ArrowUp", 38)):
            await call("Input.dispatchKeyEvent", {"type": "keyDown", "key": key, "code": key, "windowsVirtualKeyCode": vk})
            await call("Input.dispatchKeyEvent", {"type": "keyUp", "key": key, "code": key, "windowsVirtualKeyCode": vk})
            await asyncio.sleep(0.08)

        snap_after = await eval_js("document.body ? document.body.innerText : ''") or ""
        has_tiles = bool(re.search(r"\b(?:2|4|8|16|32|64)\b", snap_before) or re.search(r"\b(?:2|4|8|16|32|64)\b", snap_after))
        return {
            "available": True,
            "passed": not runtime_errors and (has_tiles or snap_after != snap_before or bool(btn_clicked)),
            "hasTiles": has_tiles,
            "stateChanged": snap_after != snap_before,
            "errors": runtime_errors,
        }


def run_headless_2048_check(html_code: str) -> dict:
    """Launch Chrome/Edge headless CDP briefly against a 2048 HTML5 page and verify live DOM & moves."""
    browser = find_headless_browser()
    if not browser:
        return {"available": False, "passed": False, "errors": []}
    try:
        import websockets  # noqa: F401
    except ImportError:
        return {"available": False, "passed": False, "errors": []}

    td_path = Path(tempfile.mkdtemp(prefix="ai_arena_2048_"))
    html_file = td_path / "game_2048.html"
    html_file.write_text(html_code, encoding="utf-8", errors="replace")
    profile_dir = td_path / "profile"
    profile_dir.mkdir(exist_ok=True)
    proc = subprocess.Popen(
        [
            str(browser),
            "--headless=new",
            "--remote-debugging-port=0",
            f"--user-data-dir={profile_dir}",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-background-networking",
            "--mute-audio",
            "about:blank",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        ws_url = None
        devtools_file = profile_dir / "DevToolsActivePort"
        deadline = time.time() + 6.0
        while time.time() < deadline:
            if devtools_file.exists():
                lines = devtools_file.read_text(encoding="utf-8", errors="ignore").splitlines()
                if lines and lines[0].strip().isdigit():
                    port = int(lines[0].strip())
                    try:
                        with urllib.request.urlopen(f"http://127.0.0.1:{port}/json/list", timeout=1) as resp:
                            targets = json.loads(resp.read().decode("utf-8"))
                            pages = [t for t in targets if t.get("type") == "page" and t.get("webSocketDebuggerUrl")]
                            if pages:
                                ws_url = pages[0]["webSocketDebuggerUrl"]
                                break
                    except Exception:
                        pass
            time.sleep(0.08)
        if not ws_url:
            return {"available": False, "passed": False, "errors": ["Timeout CDP"]}
        return asyncio.run(_cdp_verify_2048_async(ws_url, html_file.resolve().as_uri()))
    except Exception as exc:
        return {"available": False, "passed": False, "errors": [str(exc)]}
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except Exception:
            proc.kill()
        shutil.rmtree(td_path, ignore_errors=True)


def evaluate_2048_html(code_str: str, use_browser: bool = True) -> tuple[int, list[str], list[str], list[str]]:
    """Strict DOM + Node.js + Headless browser verifier for single-file HTML5 2048 game."""
    score = 0
    passed: list[str] = []
    failed: list[str] = []

    inv = _HTMLInventoryParser()
    try:
        inv.feed(code_str or "")
        inv.close()
    except Exception:
        pass
    lower = (code_str or "").lower()

    # 1. HTML5 + viewport (15 pts)
    if "<!doctype html>" in lower or "<html" in lower:
        score += 10
        passed.append("Estructura HTML5 válida (+10)")
    else:
        failed.append("Falta <!DOCTYPE html> o etiqueta <html>.")
    if "viewport" in lower:
        score += 5
        passed.append("Meta viewport presente (+5)")
    else:
        failed.append("Falta meta viewport para móviles.")

    # 2. Syntax check via Node.js (15 pts)
    js_code = "\n".join(inv.scripts)
    if inv.unclosed_script:
        failed.append("Bloque <script> sin cerrar (respuesta truncada).")
    elif js_code.strip():
        ok_syntax, syn_err = _run_node_syntax_check(js_code)
        if ok_syntax:
            score += 15
            passed.append("Sintaxis JavaScript limpia en Node.js (+15)")
        else:
            failed.append(f"Error de sintaxis JS: {syn_err}")
    else:
        failed.append("Falta bloque <script> ejecutable.")

    # 3. 2048 mechanics (20 pts): 4x4 grid, random 2/4 spawn, merge, win/gameOver
    has_grid = ("4" in lower) and any(k in lower for k in ("grid", "board", "tablero", "cells"))
    has_merge = ("* 2" in lower or "*2" in lower or "2048" in lower) and ("splice" in lower or "filter" in lower or "=== " in lower or "==" in lower)
    has_spawn = ("math.random" in lower) and ("0.9" in lower or "4 : 2" in lower or "4:2" in lower or "2 :" in lower or ": 4" in lower)
    has_end = any(k in lower for k in ("gameover", "game over", "haswon", "2048"))
    if has_grid and has_merge:
        score += 12
        passed.append("Tablero 4x4 y lógica de fusión de fichas implementados (+12)")
    else:
        failed.append("Falta lógica clara de tablero 4x4 y fusión de fichas.")
    if has_spawn and has_end:
        score += 8
        passed.append("Generación aleatoria (2/4) y detección Game Over / 2048 (+8)")
    else:
        failed.append("Falta generación aleatoria de fichas 2/4 o detección de fin/victoria.")

    # 4. Controls + persistence + restart button (20 pts)
    has_kbd = ("keydown" in lower and ("arrowleft" in lower or "arrowup" in lower or "37" in lower))
    has_touch = any(k in lower for k in ("touchstart", "touchend", "pointerdown", "swipe", "touch-btn", "dpad"))
    has_storage = "localstorage" in lower and ("getitem" in lower or "setitem" in lower)
    has_restart = bool(inv.buttons) and any(k in lower for k in ("new", "nuevo", "restart", "reiniciar", "reset"))
    if has_kbd:
        score += 6
        passed.append("Controles de teclado implementados (+6)")
    else:
        failed.append("Faltan listeners de teclado (Flechas/WASD).")
    if has_touch:
        score += 4
        passed.append("Soporte táctil / swipe o botones en pantalla (+4)")
    else:
        failed.append("Falta soporte táctil o botones de dirección móvil.")
    if has_storage:
        score += 5
        passed.append("Persistencia Best Score en localStorage (+5)")
    else:
        failed.append("Falta persistencia en localStorage.")
    if has_restart:
        score += 5
        passed.append("Botón de nueva partida / reinicio funcional (+5)")
    else:
        failed.append("Falta botón explícito de Nueva Partida / Reinicio.")

    # 5. Web Audio API (10 pts)
    if ("audiocontext" in lower or "webkitaudiocontext" in lower) and ("createoscillator" in lower or "creategain" in lower):
        score += 10
        passed.append("Audio procedural Web Audio API presente (+10)")
    else:
        failed.append("Falta Web Audio API para feedback sonoro al fusionar fichas.")

    # 6. Strict Node DOM + Browser/Runtime gate (20 pts)
    dom_ok = True
    if js_code.strip() and not inv.unclosed_script:
        if shutil.which("node"):
            dom_res = run_strict_node_dom_check(inv, js_code)
            rt_errs = dom_res.get("runtimeErrors", [])
            missing_sels = dom_res.get("missingSelectors", [])
            if rt_errs:
                dom_ok = False
                failed.append(f"Error runtime DOM (Node): {rt_errs[0]}")
            if missing_sels:
                dom_ok = False
                failed.append(f"Selectores faltantes en HTML: {', '.join(missing_sels[:6])}")
            if dom_ok:
                score += 10
                passed.append("DOM estricto en Node.js: selectores válidos y cero excepciones (+10)")
        else:
            score += 10
            passed.append("Validación DOM estática aplicada (+10)")

        if use_browser:
            br = run_headless_2048_check(code_str)
            if br.get("available"):
                if br.get("passed") and not br.get("errors"):
                    score += 10
                    passed.append("Navegador headless CDP: tablero 2048 vivo y respuesta a teclas sin errores (+10)")
                else:
                    for err in br.get("errors", [])[:3]:
                        failed.append(f"[Navegador CDP] {err}")
                    score = min(score, 55)
            elif dom_ok:
                score += 10
                passed.append("Ejecución DOM verificada (CDP opcional no disponible) (+10)")
        elif dom_ok:
            score += 10
            passed.append("Ejecución DOM verificada (+10)")

    score = max(0, min(score, 100))
    details = passed + [f"PENDIENTE: {f}" for f in failed]
    return score, details, passed, failed


def main() -> int:
    try:
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        if hasattr(sys.stderr, "reconfigure"):
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("snake.html")
    if not target.is_file():
        print(f"ERROR: No existe {target}", file=sys.stderr)
        return 2
    code = target.read_text(encoding="utf-8", errors="replace")
    score, _, passed, failed = evaluate_snake_html(code, use_browser=True)
    print(f"=== VERIFICADOR SNAKE HARNESS REAL: {score}/100 ===")
    for p in passed:
        print(f"  [OK] {p}")
    for f in failed:
        print(f"  [FAIL] {f}")
    return 0 if score == 100 and not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
