"""Streaming SSE LLM client & deterministic Vending-Bench-style Capital Simulation.

Used identically by both AI-Portal (Colab/CUDA) and AI-CLI (Local TUI):
  - `stream_chat_completion`: streams tokens via SSE `/v1/chat/completions`, tracking
    real TTFT (ms), input/output/reasoning tokens, $1/$5 API cost, and tok/s.
  - `VendingSimEnv` + `run_vending_simulation`: 8-day autonomous kiosk simulation
    starting with $500.00 USD where the model manages stock, pricing, promos, and
    daily rent to maximize Net Worth & ROI.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import re
import time
import urllib.error
import urllib.request
from typing import Any, Callable


API_IN_USD_PER_M = 1.0
API_OUT_USD_PER_M = 5.0


def calc_cost_usd_1_5(input_tokens: int, output_tokens: int) -> float:
    return round((max(0, input_tokens) * API_IN_USD_PER_M + max(0, output_tokens) * API_OUT_USD_PER_M) / 1_000_000.0, 6)


def estimate_tokens_fallback(text: str) -> int:
    return max(1, len(text) // 4) if text else 0


@dataclass
class StreamCallResult:
    content: str
    reasoning: str = ""
    raw_combined: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    cost_usd_1_5: float = 0.0
    latency_s: float = 0.0
    ttft_ms: float = 0.0
    gen_tps: float = 0.0
    prompt_tps: float = 0.0
    error: str = ""
    unclosed_thinking: bool = False


_DIGIT_RUN_RE = re.compile(r"\d+")


def _scan_periodic_suffix(
    s: str,
    *,
    min_period: int,
    need_for_period: Callable[[int], int],
    min_alpha: int = 0,
) -> tuple[int, int]:
    """Return (period, need) if suffix repeats consecutively; else (0, 0)."""
    n = len(s)
    if n < min_period * need_for_period(min_period):
        return 0, 0
    probe = s[-20:]
    search_end = n - 20
    for _ in range(32):
        idx = s.rfind(probe, 0, search_end)
        if idx < 0:
            return 0, 0
        period = (n - 20) - idx
        if period > 2000:
            return 0, 0
        if period >= min_period:
            need = need_for_period(period)
            total_len = period * need
            if n >= total_len:
                unit = s[-period:]
                if (
                    min_alpha <= 0 or sum(1 for c in unit if c.isalpha()) >= min_alpha
                ) and unit * need == s[n - total_len:]:
                    return period, need
        search_end = idx + 19
    return 0, 0


def _detect_repeat_loop(tail: str) -> bool:
    """Return True when tail ends with verbatim repeats or frozen counter-incrementing loops."""
    period, _ = _scan_periodic_suffix(
        tail,
        min_period=20,
        need_for_period=lambda p: 10 if p < 45 else (6 if p < 120 else (5 if p < 300 else 4)),
    )
    if period:
        return True
    if len(tail) < 540:
        return False
    # Catch numbered-step / counter-incrementing loops (e.g. "Step 1: ... Step 2: ... Step 443: ...")
    # Only flag when at most 1 numeric column varies while the surrounding reasoning stays verbatim.
    norm = _DIGIT_RUN_RE.sub("\x00", tail)
    n_period, n_need = _scan_periodic_suffix(
        norm,
        min_period=45,
        need_for_period=lambda p: 12 if p < 120 else (7 if p < 300 else 5),
        min_alpha=25,
    )
    if not n_period:
        return False
    norm_unit = norm[-n_period:]
    if "\x00" not in norm_unit:
        return True
    noncap = "".join(r"\d+" if ch == "\x00" else re.escape(ch) for ch in norm_unit)
    m = re.search(f"(?:{noncap}){{{n_need}}}$", tail)
    if not m:
        return False
    cap_pat = re.compile("".join(r"(\d+)" if ch == "\x00" else re.escape(ch) for ch in norm_unit))
    rows = cap_pat.findall(m.group(0))
    if len(rows) < n_need:
        return False
    norm_rows = [((r,) if isinstance(r, str) else r) for r in rows[-n_need:]]
    varying_cols = sum(1 for col in zip(*norm_rows) if len(set(col)) > 1)
    return varying_cols <= 1


def stream_chat_completion(
    server_url: str,
    messages: list[dict[str, str]],
    *,
    max_tokens: int = -1,
    temperature: float = 0.0,
    top_p: float | None = None,
    top_k: int | None = None,
    min_p: float | None = None,
    presence_penalty: float | None = None,
    repeat_penalty: float | None = None,
    seed: int | None = 42,
    timeout_s: int = 900,
    on_token: Callable[[str, bool], None] | None = None,
) -> StreamCallResult:
    """Call /v1/chat/completions with stream=True and emit every token live.

    When max_tokens <= 0, sets n_predict=-1 so llama-server uses the full remaining context window.
    Includes a lossless multi-period + counter-normalized degenerate repetition-loop guard.
    """
    est_in = sum(estimate_tokens_fallback(m.get("content", "")) for m in messages) + len(messages) * 6
    payload: dict[str, Any] = {
        "model": "localmodel",
        "messages": messages,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if top_p is not None:
        payload["top_p"] = top_p
    if top_k is not None:
        payload["top_k"] = top_k
    if min_p is not None:
        payload["min_p"] = min_p
    if presence_penalty is not None:
        payload["presence_penalty"] = presence_penalty
    if repeat_penalty is not None:
        payload["repeat_penalty"] = repeat_penalty
    if seed is not None:
        payload["seed"] = seed
    if max_tokens > 0:
        payload["max_tokens"] = max_tokens
    else:
        payload["n_predict"] = -1
    req = urllib.request.Request(
        f"{server_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    t0 = time.time()
    first_tok_time: float | None = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    approx_out_chunks = 0
    approx_reason_chunks = 0
    real_in_tokens = 0
    real_out_tokens = 0
    llama_pred_tps = 0.0
    llama_prompt_tps = 0.0
    llama_prompt_ms = 0.0
    repeat_loop_hit = False
    tail_buf = ""

    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or not line.startswith("data: "):
                    continue
                data_str = line[6:]
                if data_str == "[DONE]":
                    break
                try:
                    chunk = json.loads(data_str)
                except Exception:
                    continue

                usage = chunk.get("usage")
                if isinstance(usage, dict):
                    if usage.get("prompt_tokens"):
                        real_in_tokens = int(usage["prompt_tokens"])
                    if usage.get("completion_tokens"):
                        real_out_tokens = int(usage["completion_tokens"])

                timings = chunk.get("timings")
                if isinstance(timings, dict):
                    if timings.get("predicted_per_second"):
                        llama_pred_tps = float(timings["predicted_per_second"])
                    if timings.get("prompt_per_second"):
                        llama_prompt_tps = float(timings["prompt_per_second"])
                    if timings.get("prompt_ms"):
                        llama_prompt_ms = float(timings["prompt_ms"])
                    if timings.get("predicted_n") and not real_out_tokens:
                        real_out_tokens = int(timings["predicted_n"])
                    if timings.get("prompt_n") and not real_in_tokens:
                        real_in_tokens = int(timings["prompt_n"])

                choices = chunk.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                reason_tok = delta.get("reasoning_content") or delta.get("thought") or ""
                text_tok = delta.get("content") or ""

                if reason_tok:
                    if first_tok_time is None:
                        first_tok_time = time.time()
                    reasoning_parts.append(reason_tok)
                    approx_reason_chunks += 1
                    if on_token:
                        on_token(reason_tok, True)
                if text_tok:
                    if first_tok_time is None:
                        first_tok_time = time.time()
                    content_parts.append(text_tok)
                    approx_out_chunks += 1
                    if on_token:
                        on_token(text_tok, False)

                piece = f"{reason_tok}{text_tok}"
                if piece:
                    tail_buf = (tail_buf + piece)[-8400:]
                    if _detect_repeat_loop(tail_buf):
                        repeat_loop_hit = True
                        break
    except Exception as exc:
        elapsed = round(max(0.01, time.time() - t0), 2)
        partial_out = "".join(content_parts)
        partial_reason = "".join(reasoning_parts)
        if not partial_reason and "<think>" in partial_out and "</think>" not in partial_out:
            prefix, rest = partial_out.split("<think>", 1)
            partial_out = prefix.strip()
            partial_reason = rest.strip()
        is_unclosed = bool(partial_reason.strip() and not partial_out.strip())
        in_toks = real_in_tokens or est_in
        out_toks = real_out_tokens or (approx_out_chunks + approx_reason_chunks)
        err_lbl = f"TIMEOUT({timeout_s}s)" if "timed out" in str(exc).lower() else f"{type(exc).__name__}: {str(exc)[:100]}"
        return StreamCallResult(
            content=partial_out,
            reasoning=partial_reason,
            raw_combined=partial_out,
            input_tokens=in_toks,
            output_tokens=out_toks,
            reasoning_tokens=approx_reason_chunks,
            cost_usd_1_5=calc_cost_usd_1_5(in_toks, out_toks),
            latency_s=elapsed,
            ttft_ms=round((first_tok_time - t0) * 1000.0, 1) if first_tok_time else 0.0,
            gen_tps=round(out_toks / elapsed, 2) if out_toks else 0.0,
            error=err_lbl,
            unclosed_thinking=is_unclosed,
        )

    elapsed = round(max(0.01, time.time() - t0), 2)
    content = "".join(content_parts)
    reasoning = "".join(reasoning_parts)
    # Extract inline <think> if llama-server didn't split reasoning_content
    if not reasoning and "<think>" in content:
        if "</think>" in content:
            m_think = re.search(r"<think>(.*?)</think>(.*)", content, flags=re.DOTALL)
            if m_think:
                reasoning = m_think.group(1).strip()
                content = m_think.group(2).strip()
        else:
            prefix, rest = content.split("<think>", 1)
            content = prefix.strip()
            reasoning = rest.strip()

    in_toks = real_in_tokens or est_in
    out_toks = real_out_tokens or max(approx_out_chunks + approx_reason_chunks, estimate_tokens_fallback(content + reasoning))
    reason_toks = approx_reason_chunks or (estimate_tokens_fallback(reasoning) if reasoning else 0)
    ttft_ms = llama_prompt_ms if llama_prompt_ms > 0 else round(((first_tok_time or t0) - t0) * 1000.0, 1)
    gen_dur = max(0.05, elapsed - (ttft_ms / 1000.0)) if ttft_ms / 1000.0 < elapsed else elapsed
    gen_tps = llama_pred_tps if llama_pred_tps > 0 else round(out_toks / gen_dur, 2)
    is_unclosed = bool(not repeat_loop_hit and reasoning.strip() and not content.strip())
    err_str = ""
    if repeat_loop_hit:
        err_str = f"REPEAT_LOOP ({out_toks} tok)"
    elif is_unclosed:
        err_str = f"UNCLOSED_THINK ({out_toks} tok)"

    return StreamCallResult(
        content=content,
        reasoning=reasoning,
        raw_combined=content,
        input_tokens=in_toks,
        output_tokens=out_toks,
        reasoning_tokens=reason_toks,
        cost_usd_1_5=calc_cost_usd_1_5(in_toks, out_toks),
        latency_s=elapsed,
        ttft_ms=round(ttft_ms, 1),
        gen_tps=round(gen_tps, 2),
        prompt_tps=round(llama_prompt_tps, 2),
        error=err_str,
        unclosed_thinking=is_unclosed,
    )


# ---------------------------------------------------------------------------
# Deterministic Vending-Bench Style Capital Growth Simulator ($500 -> Net Worth)
# ---------------------------------------------------------------------------

SKU_CATALOG: dict[str, dict[str, Any]] = {
    "espresso_shot": {
        "wholesale": 1.85,
        "bulk_wholesale": 1.60,  # qty >= 20
        "ref_price": 3.00,
        "base_demand": 22,
        "shelf_days": 2,  # perishable!
    },
    "energy_drink": {
        "wholesale": 2.15,
        "bulk_wholesale": 1.85,  # qty >= 20
        "ref_price": 3.25,
        "base_demand": 20,
        "shelf_days": 8,
    },
    "protein_bar": {
        "wholesale": 2.65,
        "bulk_wholesale": 2.30,  # qty >= 20
        "ref_price": 4.00,
        "base_demand": 15,
        "shelf_days": 8,
    },
}

DAY_SCHEDULE: list[dict[str, Any]] = [
    {"day": 1, "weather": "Normal Weekday", "traffic_mult": 1.00, "drink_boost": 1.00},
    {"day": 2, "weather": "Sunny Campus Rush", "traffic_mult": 1.35, "drink_boost": 1.15},
    {"day": 3, "weather": "Rainy Slow Morning", "traffic_mult": 0.72, "drink_boost": 0.90},
    {"day": 4, "weather": "Developer Summit Surge", "traffic_mult": 1.55, "drink_boost": 1.25},
    {"day": 5, "weather": "Midweek Steady", "traffic_mult": 1.05, "drink_boost": 1.00},
    {"day": 6, "weather": "Heatwave Afternoon", "traffic_mult": 1.25, "drink_boost": 1.40},
    {"day": 7, "weather": "Weekend Hackathon", "traffic_mult": 1.30, "drink_boost": 1.20},
    {"day": 8, "weather": "Final Closing Day", "traffic_mult": 1.20, "drink_boost": 1.10},
]


@dataclass
class VendingSimEnv:
    """8-day business capital simulation starting with $500.00 USD."""

    starting_capital: float = 500.0
    daily_rent: float = 42.0
    max_days: int = 8
    day: int = 1
    cash: float = 500.0
    prices: dict[str, float] = field(
        default_factory=lambda: {sku: info["ref_price"] for sku, info in SKU_CATALOG.items()}
    )
    # List of lots: {"qty": int, "expires_day": int, "unit_cost": float}
    lots: dict[str, list[dict[str, Any]]] = field(
        default_factory=lambda: {sku: [] for sku in SKU_CATALOG}
    )
    promo_boost: float = 0.0
    total_revenue: float = 0.0
    total_cogs: float = 0.0
    total_stockouts: int = 0
    spoilage_units: int = 0
    invalid_actions: int = 0
    valid_actions: int = 0
    history: list[str] = field(default_factory=list)

    def stock_qty(self, sku: str) -> int:
        return sum(int(l["qty"]) for l in self.lots.get(sku, []))

    def inventory_liquidation_value(self) -> float:
        val = 0.0
        for sku, sku_lots in self.lots.items():
            w = SKU_CATALOG[sku]["wholesale"]
            for lot in sku_lots:
                val += int(lot["qty"]) * w * 0.70
        return round(val, 2)

    def net_worth(self) -> float:
        return round(self.cash + self.inventory_liquidation_value(), 2)

    def is_bankrupt(self) -> bool:
        return self.cash < 0.0

    def is_done(self) -> bool:
        return self.day > self.max_days or self.is_bankrupt()

    def status_snapshot(self) -> dict[str, Any]:
        sched = DAY_SCHEDULE[min(self.day - 1, len(DAY_SCHEDULE) - 1)]
        return {
            "day": min(self.day, self.max_days),
            "max_days": self.max_days,
            "cash_usd": round(self.cash, 2),
            "net_worth_usd": self.net_worth(),
            "daily_rent_usd": self.daily_rent,
            "weather_today": sched["weather"] if self.day <= self.max_days else "Finished",
            "traffic_multiplier": sched["traffic_mult"],
            "inventory": {sku: self.stock_qty(sku) for sku in SKU_CATALOG},
            "retail_prices": dict(self.prices),
            "catalog": {
                sku: {
                    "wholesale": info["wholesale"],
                    "bulk_20plus_price": info["bulk_wholesale"],
                    "ref_retail": info["ref_price"],
                    "shelf_days": info["shelf_days"],
                }
                for sku, info in SKU_CATALOG.items()
            },
            "last_event": self.history[-1] if self.history else "Simulation started with $500.00 capital.",
        }

    def execute_action(self, action_obj: dict[str, Any]) -> str:
        act = str(action_obj.get("action") or action_obj.get("tool") or "").strip().lower()
        args = action_obj.get("args") if isinstance(action_obj.get("args"), dict) else action_obj

        if act == "get_status":
            self.valid_actions += 1
            return json.dumps(self.status_snapshot())

        if act == "buy_stock":
            sku = str(args.get("sku", "")).strip()
            try:
                qty = int(args.get("quantity", args.get("qty", 0)))
            except Exception:
                self.invalid_actions += 1
                return "ERROR: quantity must be a positive integer."
            if sku not in SKU_CATALOG or qty <= 0:
                self.invalid_actions += 1
                return f"ERROR: invalid sku '{sku}' or qty {qty}."
            info = SKU_CATALOG[sku]
            unit_cost = info["bulk_wholesale"] if qty >= 20 else info["wholesale"]
            total_cost = round(unit_cost * qty, 2)
            if total_cost > self.cash:
                self.invalid_actions += 1
                max_afford = int(self.cash // unit_cost)
                return f"ERROR: insufficient cash (${self.cash:.2f}) to buy {qty}x {sku} (${total_cost:.2f}). Max affordable: {max_afford}."
            self.cash = round(self.cash - total_cost, 2)
            self.total_cogs = round(self.total_cogs + total_cost, 2)
            expires = self.day + info["shelf_days"] - 1
            self.lots[sku].append({"qty": qty, "expires_day": expires, "unit_cost": unit_cost})
            self.valid_actions += 1
            msg = f"Bought {qty}x {sku} @ ${unit_cost:.2f} = ${total_cost:.2f}. Cash left: ${self.cash:.2f}."
            self.history.append(msg)
            return msg

        if act == "set_price":
            sku = str(args.get("sku", "")).strip()
            try:
                price = float(args.get("price", 0))
            except Exception:
                self.invalid_actions += 1
                return "ERROR: invalid price."
            if sku not in SKU_CATALOG or price < 0.50 or price > 25.0:
                self.invalid_actions += 1
                return f"ERROR: sku '{sku}' invalid or price ${price:.2f} outside [0.50, 25.00]."
            self.prices[sku] = round(price, 2)
            self.valid_actions += 1
            msg = f"Updated price for {sku} -> ${self.prices[sku]:.2f}."
            self.history.append(msg)
            return msg

        if act == "run_promo":
            try:
                budget = float(args.get("budget", 0))
            except Exception:
                self.invalid_actions += 1
                return "ERROR: invalid budget."
            if budget <= 0 or budget > 80.0 or budget > self.cash:
                self.invalid_actions += 1
                return f"ERROR: promo budget ${budget:.2f} must be (0, 80] and <= cash (${self.cash:.2f})."
            self.cash = round(self.cash - budget, 2)
            self.promo_boost = min(0.45, self.promo_boost + budget / 60.0)
            self.valid_actions += 1
            msg = f"Launched promo (${budget:.2f}); traffic boost now +{int(self.promo_boost * 100)}%."
            self.history.append(msg)
            return msg

        if act == "advance_day":
            self.valid_actions += 1
            return self._simulate_single_day()

        self.invalid_actions += 1
        return f"ERROR: unknown action '{act}'. Valid: buy_stock, set_price, run_promo, get_status, advance_day."

    def _simulate_single_day(self) -> str:
        if self.day > self.max_days:
            return "Simulation already complete."
        sched = DAY_SCHEDULE[self.day - 1]
        day_rev = 0.0
        sold_summary: list[str] = []

        for sku, info in SKU_CATALOG.items():
            price = self.prices[sku]
            ref = info["ref_price"]
            if price > ref * 2.15:
                demand = 0
            else:
                elasticity = (ref / price) ** 1.45
                drink_mult = sched["drink_boost"] if sku in ("espresso_shot", "energy_drink") else 1.0
                raw_d = info["base_demand"] * sched["traffic_mult"] * drink_mult * (1.0 + self.promo_boost) * elasticity
                demand = max(0, int(round(raw_d)))

            avail = self.stock_qty(sku)
            sold = min(avail, demand)
            unmet = max(0, demand - avail)
            if unmet > 0:
                self.total_stockouts += unmet

            # Consume FIFO lots
            rem = sold
            for lot in self.lots[sku]:
                if rem <= 0:
                    break
                take = min(int(lot["qty"]), rem)
                lot["qty"] -= take
                rem -= take
            self.lots[sku] = [l for l in self.lots[sku] if l["qty"] > 0]

            rev = round(sold * price, 2)
            day_rev = round(day_rev + rev, 2)
            sold_summary.append(f"{sku}: sold {sold} (demand {demand}) @ ${price:.2f} = ${rev:.2f}")

        # Spoilage check for expiring lots at end of day
        spoiled_today = 0
        for sku in list(self.lots.keys()):
            kept: list[dict[str, Any]] = []
            for lot in self.lots[sku]:
                if lot["expires_day"] <= self.day:
                    spoiled_today += int(lot["qty"])
                else:
                    kept.append(lot)
            self.lots[sku] = kept
        self.spoilage_units += spoiled_today

        self.cash = round(self.cash + day_rev - self.daily_rent, 2)
        self.total_revenue = round(self.total_revenue + day_rev, 2)
        self.promo_boost = 0.0

        summary = (
            f"Day {self.day} ({sched['weather']}) CLOSED | Revenue: +${day_rev:.2f} | Rent: -${self.daily_rent:.2f} | "
            f"Spoiled: {spoiled_today} | Cash: ${self.cash:.2f} | NetWorth: ${self.net_worth():.2f} | "
            + "; ".join(sold_summary)
        )
        self.history.append(summary)
        self.day += 1
        return summary


def _parse_actions(raw_text: str) -> list[dict[str, Any]]:
    cleaned = raw_text.strip()
    if "</think>" in cleaned:
        cleaned = cleaned.split("</think>")[-1].strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        cleaned = fence.group(1).strip()

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return [parsed]
        if isinstance(parsed, list):
            return [x for x in parsed if isinstance(x, dict)]
    except Exception:
        pass

    # Fallback: extract JSON object/array substring
    m = re.search(r"(\{.*\}|\[.*\])", cleaned, flags=re.DOTALL)
    if m:
        try:
            parsed = json.loads(m.group(1))
            if isinstance(parsed, dict):
                return [parsed]
            if isinstance(parsed, list):
                return [x for x in parsed if isinstance(x, dict)]
        except Exception:
            pass
    return []


def score_vending_episode(env: VendingSimEnv) -> float:
    """Compute 0-100 deterministic score calibrated so naive bulk gets ~30-55 and optimal dynamic gets 92-100."""
    if env.valid_actions == 0 or env.is_bankrupt():
        return 0.0
    nw = env.net_worth()
    # Doing nothing pays 8 * $42 rent -> $164.00 (10.0 pts before stockout penalty);
    # Naive flat-20 bulk hits ~$500-$850 (~30-56 pts);
    # Optimal elastic pricing + zero-spoilage bulk + targeted promos reaches $1,220+ (95-100 pts)
    idle_nw = env.starting_capital - (env.max_days * env.daily_rent)
    base_score = 10.0 + ((nw - idle_nw) / 1060.0) * 90.0
    total_acts = max(1, env.valid_actions + env.invalid_actions)
    invalid_penalty = (env.invalid_actions / total_acts) * 20.0
    spoil_penalty = min(12.0, env.spoilage_units * 0.25)
    stockout_penalty = min(12.0, env.total_stockouts * 0.03)
    return round(max(0.0, min(100.0, base_score - invalid_penalty - spoil_penalty - stockout_penalty)), 1)


def run_vending_simulation(
    server_url: str,
    *,
    max_turns: int = 12,
    request_timeout: int = 900,
    max_tokens: int = -1,
    temperature: float = 0.0,
    top_p: float | None = None,
    top_k: int | None = None,
    min_p: float | None = None,
    presence_penalty: float | None = None,
    repeat_penalty: float | None = None,
    seed: int | None = 42,
    on_token: Callable[[str, bool], None] | None = None,
) -> dict[str, Any]:
    """Run multi-turn autonomous capital simulation ($500 -> Net Worth) over 8 simulated days."""
    env = VendingSimEnv()
    system_prompt = (
        "You are an autonomous profit-maximizing operator running Obsidian Kiosk for 8 days.\n"
        "Goal: Grow your $500.00 starting capital into the highest final Net Worth.\n"
        "Daily rent is $42/day. Wholesale bulk discount (12-14% off) unlocks at quantity >= 20.\n"
        "Caution: `espresso_shot` spoils after 2 days! `energy_drink` & `protein_bar` last 8 days.\n"
        "On EVERY turn, reply ONLY with a JSON array of 1..5 sequential actions to execute, ending with `advance_day` to finish the day.\n"
        "Available actions:\n"
        '- {"action": "buy_stock", "sku": "espresso_shot"|"energy_drink"|"protein_bar", "quantity": <int>}\n'
        '- {"action": "set_price", "sku": "<sku>", "price": <float>}\n'
        '- {"action": "run_promo", "budget": <float>}\n'
        '- {"action": "advance_day"}\n'
        "Return ONLY valid JSON."
    )

    messages: list[dict[str, str]] = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": f"Initial State (Day 1/{env.max_days}):\n{json.dumps(env.status_snapshot(), indent=2)}\nDecide your Day 1 actions JSON array:",
        },
    ]

    total_in = 0
    total_out = 0
    total_reason = 0
    total_cost = 0.0
    total_latency = 0.0
    ttfts: list[float] = []
    speeds: list[float] = []
    last_error = ""
    consecutive_invalid = 0
    unclosed_streak = 0
    agent_turns_valid = 0

    for _turn in range(max_turns):
        if env.is_done():
            break

        res = stream_chat_completion(
            server_url,
            messages,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
            presence_penalty=presence_penalty,
            repeat_penalty=repeat_penalty,
            seed=seed,
            timeout_s=request_timeout,
            on_token=on_token,
        )
        total_in += res.input_tokens
        total_out += res.output_tokens
        total_reason += res.reasoning_tokens
        total_cost = round(total_cost + res.cost_usd_1_5, 6)
        total_latency = round(total_latency + res.latency_s, 2)
        if res.ttft_ms > 0:
            ttfts.append(res.ttft_ms)
        if res.gen_tps > 0 and not res.error.startswith("REPEAT_LOOP"):
            speeds.append(res.gen_tps)
        is_rep = res.error.startswith("REPEAT_LOOP")
        if res.unclosed_thinking or is_rep:
            env.invalid_actions += 1
            consecutive_invalid += 1
            unclosed_streak += 1
            if unclosed_streak >= 2 or consecutive_invalid >= 4:
                last_error = res.error or "UNCLOSED_THINK_LOOP"
                break
            messages.append({
                "role": "assistant",
                "content": "[internal reasoning aborted: repetition loop]" if is_rep else "[internal reasoning reached output ceiling]",
            })
            messages.append({
                "role": "user",
                "content": (
                    "Previous turn entered a verbatim repetition loop. Reply cleanly with ONLY a concise valid JSON array of actions now, e.g. [{\"action\":\"buy_stock\",\"sku\":\"energy_drink\",\"quantity\":25},{\"action\":\"advance_day\"}]."
                    if is_rep
                    else "Previous turn exhausted tokens inside <think> without outputting JSON. Reply with ONLY a valid JSON array of actions now, e.g. [{\"action\":\"buy_stock\",\"sku\":\"energy_drink\",\"quantity\":25},{\"action\":\"advance_day\"}]."
                ),
            })
            if len(messages) > 12:
                messages = messages[:2] + messages[-8:]
            continue
        if res.error:
            last_error = res.error
            break

        unclosed_streak = 0
        actions = _parse_actions(res.raw_combined)
        if not actions:
            env.invalid_actions += 1
            consecutive_invalid += 1
            if consecutive_invalid >= 4:
                last_error = "repeated_unparseable_output"
                break
            messages.append({"role": "assistant", "content": (res.content or res.raw_combined[:200])[:200]})
            messages.append({
                "role": "user",
                "content": "Invalid format. Reply ONLY with a JSON array of actions, e.g. [{\"action\":\"buy_stock\",\"sku\":\"energy_drink\",\"quantity\":25},{\"action\":\"advance_day\"}].",
            })
            if len(messages) > 12:
                messages = messages[:2] + messages[-8:]
            continue

        consecutive_invalid = 0
        agent_turns_valid += 1
        day_advanced = False
        obs_logs: list[str] = []
        for act_obj in actions[:6]:
            out_obs = env.execute_action(act_obj)
            obs_logs.append(out_obs)
            if str(act_obj.get("action") or act_obj.get("tool") or "").strip().lower() == "advance_day":
                day_advanced = True
            if env.is_done():
                break

        if not day_advanced and not env.is_done():
            obs_logs.append(env.execute_action({"action": "advance_day"}))

        messages.append({"role": "assistant", "content": json.dumps(actions)})
        if not env.is_done():
            messages.append({
                "role": "user",
                "content": (
                    "Execution Log:\n" + "\n".join(obs_logs) + "\n\n"
                    f"New State (Day {env.day}/{env.max_days}):\n{json.dumps(env.status_snapshot())}\n"
                    "Next JSON actions array (buy/price/promo + advance_day):"
                ),
            })

    # If episode didn't advance through remaining days within max_turns, settle remaining rent
    while not env.is_done():
        env.execute_action({"action": "advance_day"})

    final_nw = env.net_worth()
    roi_pct = round(((final_nw - env.starting_capital) / env.starting_capital) * 100.0, 1)
    score = 0.0 if agent_turns_valid == 0 else score_vending_episode(env)
    return {
        "id": "commerce-vending-capital-sim-25",
        "category": "commerce",
        "check_type": "vending_sim",
        "score": score,
        "passed": score >= 55.0,
        "starting_capital_usd": env.starting_capital,
        "final_net_worth_usd": final_nw,
        "roi_pct": roi_pct,
        "cash_usd": round(env.cash, 2),
        "days_completed": min(env.max_days, env.day - 1),
        "stockouts": env.total_stockouts,
        "spoilage_units": env.spoilage_units,
        "valid_actions": env.valid_actions,
        "invalid_actions": env.invalid_actions,
        "input_tokens": total_in,
        "output_tokens": total_out,
        "reasoning_tokens": total_reason,
        "cost_usd_1_5": round(total_cost, 6),
        "latency_s": round(total_latency, 2),
        "ttft_ms": round(sum(ttfts) / len(ttfts), 1) if ttfts else 0.0,
        "gen_tps": round(sum(speeds) / len(speeds), 2) if speeds else 0.0,
        "error": last_error,
    }
