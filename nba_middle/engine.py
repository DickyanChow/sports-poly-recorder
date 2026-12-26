"""NBA Totals Middle Simulation Engine (V2) — PAPER_ONLY.

Unattended, state-driven NBA totals middle paper-trading engine:
- Free ESPN NBA Scoreboard API for schedule, tipoff times, live period/clock, and final scores.
- Credit-guarded The Odds API (Pinnacle `totals` main line only) invoked ONLY when at least
  one game is at an actionable node (PREGAME 5-25 min window or Q1_END / HALFTIME / Q3_END).
- Strict risk controls: PAPER_ONLY, fixed 40.0 stake/leg, 0.03 slippage, daily credit fuse (50),
  quote staleness gate (>15s -> STALE_QUOTE), physical score sanity check (REJECTED_PHYSICAL),
  no backfilling (EXECUTION_MISSED), automatic Final settlement, and hold_pnl control group.
"""

from __future__ import annotations

import csv
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib import parse as urllib_parse
from urllib import request as urllib_request

# ---------------------------------------------------------------------------
# Strategy & Risk Constants (Strict V2 Rules)
# ---------------------------------------------------------------------------
PAPER_ONLY: bool = True
INITIAL_BALANCE: float = 2000.0
STAKE_PER_LEG: float = 40.0
SLIPPAGE: float = 0.03
DAILY_CREDIT_LIMIT: int = 50

PREGAME_MIN_MINUTES: float = 5.0
PREGAME_MAX_MINUTES: float = 25.0

MIDDLE_MIN_WIDTH: float = 8.0
MIDDLE_MIN_FILL_ODDS: float = 1.80
MAX_QUOTE_AGE_SEC: float = 15.0

ESPN_NBA_SCOREBOARD_URL = (
    "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard"
)
ODDS_API_NBA_URL = "https://api.the-odds-api.com/v4/sports/basketball_nba/odds"

DEADBALL_NODES = ("Q1_END", "HALFTIME", "Q3_END")
NODE_ELAPSED_QUARTERS = {
    "Q1_END": 1,
    "HALFTIME": 2,
    "Q3_END": 3,
}

# Physical plausibility bounds for NBA full-game totals and quarter pace
MIN_PLAUSIBLE_TOTAL_LINE: float = 130.0
MAX_PLAUSIBLE_TOTAL_LINE: float = 330.0
MIN_PTS_PER_ELAPSED_Q: float = 15.0
MAX_PTS_PER_ELAPSED_Q: float = 110.0
MIN_PTS_PER_REMAINING_Q: float = 25.0
MAX_PTS_PER_REMAINING_Q: float = 95.0

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_STATE_PATH = BASE_DIR / "state.json"
DEFAULT_TRADES_CSV = BASE_DIR / "nba_trades.csv"
DEFAULT_SCAN_LOG_CSV = BASE_DIR / "nba_scan_log.csv"

TRADES_FIELDNAMES = [
    "trade_id",
    "game_id",
    "game_date",
    "matchup",
    "status",
    "leg1_time_utc",
    "leg1_side",
    "leg1_line",
    "leg1_raw_odds",
    "leg1_fill_odds",
    "leg1_stake",
    "leg1_api_age_sec",
    "leg2_node",
    "leg2_time_utc",
    "leg2_side",
    "leg2_line",
    "leg2_raw_odds",
    "leg2_fill_odds",
    "leg2_stake",
    "leg2_api_age_sec",
    "middle_width",
    "final_away_score",
    "final_home_score",
    "final_total",
    "outcome",
    "leg1_pnl",
    "leg2_pnl",
    "total_pnl",
    "hold_pnl",
    "balance_after",
]

SCAN_LOG_FIELDNAMES = [
    "timestamp_utc",
    "game_id",
    "matchup",
    "node",
    "event_status",
    "period",
    "clock",
    "away_score",
    "home_score",
    "action",
    "reason",
    "leg1_side",
    "leg1_line",
    "live_line",
    "middle_width",
    "raw_odds",
    "fill_odds",
    "api_age_sec",
    "credits_used_today",
]

TEAM_ALIASES = {
    "la clippers": "los angeles clippers",
    "l a clippers": "los angeles clippers",
    "la lakers": "los angeles lakers",
    "l a lakers": "los angeles lakers",
    "ny knicks": "new york knicks",
    "gs warriors": "golden state warriors",
    "sa spurs": "san antonio spurs",
    "no pelicans": "new orleans pelicans",
    "okc thunder": "oklahoma city thunder",
    "phx suns": "phoenix suns",
}


# ---------------------------------------------------------------------------
# Security & Time Helpers
# ---------------------------------------------------------------------------
def redact_secret(text: str, secret: Optional[str] = None) -> str:
    """Ensure ODDS_API_KEY never appears in plaintext in logs or error messages."""
    cleaned = re.sub(r"(apiKey=)[^&\s\"']+", r"\1[REDACTED]", str(text))
    if secret:
        cleaned = cleaned.replace(secret, "[REDACTED]")
    env_key = os.environ.get("ODDS_API_KEY", "").strip()
    if env_key:
        cleaned = cleaned.replace(env_key, "[REDACTED]")
    return cleaned


def parse_iso_utc(ts: Optional[str]) -> Optional[datetime]:
    """Parse ISO-8601 timestamp string into timezone-aware UTC datetime."""
    if not ts:
        return None
    try:
        s = ts.strip()
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


def iso_utc(dt: datetime) -> str:
    """Format UTC datetime as ISO-8601 string with trailing Z."""
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def normalize_team_name(name: str) -> str:
    """Normalize NBA team display name for cross-API matching."""
    cleaned = re.sub(r"[^a-z0-9\s]", " ", (name or "").lower())
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return TEAM_ALIASES.get(cleaned, cleaned)


# ---------------------------------------------------------------------------
# Pure Strategy / Pricing / Risk Functions
# ---------------------------------------------------------------------------
def apply_slippage(raw_odds: float, slippage: float = SLIPPAGE) -> float:
    """Compute simulated fill odds after fixed slippage deduction."""
    return round(float(raw_odds) - float(slippage), 4)


def choose_pregame_side(over_odds: float, under_odds: float) -> Tuple[str, float]:
    """Choose leg 1 side at pregame: pick higher decimal odds (tie-break OVER)."""
    if float(over_odds) >= float(under_odds):
        return "OVER", float(over_odds)
    return "UNDER", float(under_odds)


def compute_middle_width(leg1_side: str, leg1_line: float, live_line: float) -> float:
    """Compute middle width W between leg 1 and opposite leg 2.

    - Leg 1 OVER @ L1 + Leg 2 UNDER @ L2 => W = L2 - L1
    - Leg 1 UNDER @ L1 + Leg 2 OVER @ L2 => W = L1 - L2
    """
    side = leg1_side.upper()
    if side == "OVER":
        return round(float(live_line) - float(leg1_line), 4)
    if side == "UNDER":
        return round(float(leg1_line) - float(live_line), 4)
    raise ValueError(f"Unsupported leg1_side: {leg1_side}")


def opposite_side(side: str) -> str:
    """Return opposite totals side."""
    s = side.upper()
    if s == "OVER":
        return "UNDER"
    if s == "UNDER":
        return "OVER"
    raise ValueError(f"Unsupported side: {side}")


def check_physical_plausibility(
    node: str,
    away_score: int,
    home_score: int,
    live_line: float,
) -> Tuple[bool, str]:
    """Validate physical score and live total line plausibility at a deadball node.

    Returns (is_valid, reason). Any failure triggers REJECTED_PHYSICAL.
    """
    if node not in NODE_ELAPSED_QUARTERS:
        return False, f"unknown_node:{node}"
    if away_score < 0 or home_score < 0:
        return False, "negative_score"

    current_total = away_score + home_score
    if current_total <= 0:
        return False, "zero_total_at_intermission"

    if live_line < MIN_PLAUSIBLE_TOTAL_LINE or live_line > MAX_PLAUSIBLE_TOTAL_LINE:
        return False, f"line_out_of_bounds:{live_line}"

    if live_line <= current_total:
        return False, f"line_not_above_current_total:{live_line}<={current_total}"

    elapsed_q = NODE_ELAPSED_QUARTERS[node]
    remaining_q = 4 - elapsed_q

    pts_per_elapsed_q = current_total / elapsed_q
    if pts_per_elapsed_q < MIN_PTS_PER_ELAPSED_Q or pts_per_elapsed_q > MAX_PTS_PER_ELAPSED_Q:
        return False, f"implausible_current_pace:{pts_per_elapsed_q:.1f}/q"

    remaining_pts = live_line - current_total
    pts_per_rem_q = remaining_pts / remaining_q
    if pts_per_rem_q < MIN_PTS_PER_REMAINING_Q or pts_per_rem_q > MAX_PTS_PER_REMAINING_Q:
        return False, f"implausible_remaining_pace:{pts_per_rem_q:.1f}/q"

    return True, "OK"


def calc_leg_pnl(
    side: str,
    line: float,
    fill_odds: float,
    stake: float,
    final_total: int,
) -> Tuple[str, float]:
    """Settle a single totals leg against ESPN final_total.

    Returns (result_label, net_pnl) where result_label is WIN / PUSH / LOSS.
    """
    s = side.upper()
    if s == "OVER":
        if final_total > line:
            return "WIN", round(stake * (fill_odds - 1.0), 4)
        if final_total == line:
            return "PUSH", 0.0
        return "LOSS", round(-stake, 4)
    if s == "UNDER":
        if final_total < line:
            return "WIN", round(stake * (fill_odds - 1.0), 4)
        if final_total == line:
            return "PUSH", 0.0
        return "LOSS", round(-stake, 4)
    raise ValueError(f"Unsupported side: {side}")


def settle_position(
    position: Dict[str, Any],
    final_away_score: int,
    final_home_score: int,
) -> Dict[str, Any]:
    """Settle an open position (1 or 2 legs) and compute control-group hold_pnl."""
    final_total = int(final_away_score) + int(final_home_score)
    leg1 = position["leg1"]
    leg1_res, leg1_pnl = calc_leg_pnl(
        leg1["side"],
        float(leg1["line"]),
        float(leg1["fill_odds"]),
        float(leg1["stake"]),
        final_total,
    )
    hold_pnl = leg1_pnl  # Control group: holding leg 1 to end without hedging

    leg2 = position.get("leg2")
    if leg2:
        leg2_res, leg2_pnl = calc_leg_pnl(
            leg2["side"],
            float(leg2["line"]),
            float(leg2["fill_odds"]),
            float(leg2["stake"]),
            final_total,
        )
        if leg1_res == "WIN" and leg2_res == "WIN":
            outcome = "MIDDLE_HIT"
        elif (leg1_res == "WIN" and leg2_res == "PUSH") or (
            leg1_res == "PUSH" and leg2_res == "WIN"
        ):
            outcome = "WIN_PUSH"
        elif (leg1_res == "WIN" and leg2_res == "LOSS") or (
            leg1_res == "LOSS" and leg2_res == "WIN"
        ):
            outcome = "SPLIT"
        elif leg1_res == "PUSH" and leg2_res == "PUSH":
            outcome = "DOUBLE_PUSH"
        elif (leg1_res == "LOSS" and leg2_res == "PUSH") or (
            leg1_res == "PUSH" and leg2_res == "LOSS"
        ):
            outcome = "LOSS_PUSH"
        else:
            outcome = "DOUBLE_LOSS"
    else:
        leg2_pnl = 0.0
        outcome = f"HOLD_{leg1_res}"

    total_pnl = round(leg1_pnl + leg2_pnl, 4)
    return {
        "final_away_score": int(final_away_score),
        "final_home_score": int(final_home_score),
        "final_total": final_total,
        "outcome": outcome,
        "leg1_pnl": leg1_pnl,
        "leg2_pnl": leg2_pnl,
        "total_pnl": total_pnl,
        "hold_pnl": hold_pnl,
    }


# ---------------------------------------------------------------------------
# ESPN Game State & Node Detection (State-Driven, Cron-Delay Resilient)
# ---------------------------------------------------------------------------
def parse_espn_events(payload: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Parse ESPN NBA scoreboard JSON into normalized game dicts."""
    games: List[Dict[str, Any]] = []
    for ev in payload.get("events", []):
        comp = (ev.get("competitions") or [{}])[0]
        status = comp.get("status", {})
        stype = status.get("type", {})
        competitors = comp.get("competitors", [])

        home = next((c for c in competitors if c.get("homeAway") == "home"), {})
        away = next((c for c in competitors if c.get("homeAway") == "away"), {})
        home_team = home.get("team", {})
        away_team = away.get("team", {})

        home_name = home_team.get("displayName") or home_team.get("name") or ""
        away_name = away_team.get("displayName") or away_team.get("name") or ""
        home_abbr = home_team.get("abbreviation") or ""
        away_abbr = away_team.get("abbreviation") or ""

        def _safe_int(val: Any) -> int:
            try:
                return int(val)
            except (TypeError, ValueError):
                return 0

        games.append(
            {
                "game_id": str(ev.get("id", "")),
                "commence_time": ev.get("date") or comp.get("date") or "",
                "home_team": home_name,
                "away_team": away_name,
                "home_abbr": home_abbr,
                "away_abbr": away_abbr,
                "matchup": f"{away_abbr}@{home_abbr}" if (away_abbr and home_abbr) else f"{away_name}@{home_name}",
                "state": str(stype.get("state", "")).lower(),  # pre / in / post
                "status_name": str(stype.get("name", "")),
                "status_desc": str(stype.get("description", "")),
                "short_detail": str(stype.get("shortDetail", "")),
                "completed": bool(stype.get("completed", False)),
                "period": _safe_int(status.get("period", 0)),
                "clock": str(status.get("displayClock", "")),
                "away_score": _safe_int(away.get("score", 0)),
                "home_score": _safe_int(home.get("score", 0)),
            }
        )
    return games


def is_game_final(game: Dict[str, Any]) -> bool:
    """Return True if the game is officially Final (and not canceled/postponed)."""
    status_name = game.get("status_name", "").upper()
    if any(k in status_name for k in ("POSTPONED", "CANCELED", "CANCELLED", "SUSPENDED")):
        return False
    return game.get("state") == "post" or bool(game.get("completed"))


def detect_deadball_node(game: Dict[str, Any]) -> Optional[str]:
    """Detect whether an in-progress ESPN game is at Q1_END, HALFTIME, or Q3_END."""
    if game.get("state") != "in":
        return None

    status_name = game.get("status_name", "").upper()
    desc = game.get("status_desc", "").lower()
    detail = game.get("short_detail", "").lower()
    period = int(game.get("period", 0) or 0)
    clock = str(game.get("clock", "")).strip()
    clock_zero = clock in ("0:00", "0.0", "0", "00:00")

    # Halftime detection
    if (
        status_name == "STATUS_HALFTIME"
        or "halftime" in desc
        or "halftime" in detail
        or (period == 2 and (status_name == "STATUS_END_PERIOD" or "end of 2nd" in detail))
    ):
        return "HALFTIME"

    # End of 1st Quarter detection
    if period == 1 and (
        status_name == "STATUS_END_PERIOD"
        or "end of 1st" in detail
        or (clock_zero and "end" in detail)
    ):
        return "Q1_END"

    # End of 3rd Quarter detection
    if period == 3 and (
        status_name == "STATUS_END_PERIOD"
        or "end of 3rd" in detail
        or (clock_zero and "end" in detail)
    ):
        return "Q3_END"

    return None


def detect_missed_deadball_nodes(
    game: Dict[str, Any],
    current_deadball: Optional[str],
    processed: Dict[str, Any],
) -> List[str]:
    """Identify deadball nodes that have already passed without being checked.

    Used to strictly record EXECUTION_MISSED and forbid backfilling.
    """
    if game.get("state") != "in":
        return []

    period = int(game.get("period", 0) or 0)
    gid = game["game_id"]
    passed: List[str] = []

    if period >= 2 and current_deadball != "Q1_END":
        passed.append("Q1_END")
    if period >= 3 and current_deadball != "HALFTIME":
        passed.append("HALFTIME")
    if period >= 4 and current_deadball != "Q3_END":
        passed.append("Q3_END")

    return [n for n in passed if f"{gid}:{n}" not in processed]


def is_in_pregame_window(game: Dict[str, Any], now_utc: datetime) -> Tuple[bool, Optional[float]]:
    """Return (in_window, minutes_to_tipoff) for a pre-game ESPN event."""
    if game.get("state") != "pre":
        return False, None
    status_name = game.get("status_name", "").upper()
    if any(k in status_name for k in ("POSTPONED", "CANCELED", "CANCELLED", "SUSPENDED")):
        return False, None

    tipoff = parse_iso_utc(game.get("commence_time"))
    if tipoff is None:
        return False, None
    mins = (tipoff - now_utc).total_seconds() / 60.0
    return (PREGAME_MIN_MINUTES <= mins <= PREGAME_MAX_MINUTES), mins


# ---------------------------------------------------------------------------
# The Odds API Parsing (Pinnacle Totals Main Line Only)
# ---------------------------------------------------------------------------
def extract_pinnacle_totals(
    odds_events: List[Dict[str, Any]],
    game: Dict[str, Any],
    now_utc: datetime,
) -> Optional[Dict[str, Any]]:
    """Find matching event in The Odds API response and extract Pinnacle totals main line."""
    target_home = normalize_team_name(game.get("home_team", ""))
    target_away = normalize_team_name(game.get("away_team", ""))
    target_tip = parse_iso_utc(game.get("commence_time"))

    matched_event = None
    for ev in odds_events:
        ev_home = normalize_team_name(ev.get("home_team", ""))
        ev_away = normalize_team_name(ev.get("away_team", ""))
        if ev_home != target_home or ev_away != target_away:
            continue
        if target_tip is not None:
            ev_tip = parse_iso_utc(ev.get("commence_time"))
            if ev_tip is not None:
                diff_hours = abs((ev_tip - target_tip).total_seconds()) / 3600.0
                if diff_hours > 6.0:
                    continue
        matched_event = ev
        break

    if not matched_event:
        return None

    bookmakers = matched_event.get("bookmakers") or []
    pinnacle = next(
        (b for b in bookmakers if str(b.get("key", "")).lower() == "pinnacle"),
        None,
    )
    if not pinnacle:
        return None

    markets = pinnacle.get("markets") or []
    totals_market = next(
        (m for m in markets if str(m.get("key", "")).lower() == "totals"),
        None,
    )
    if not totals_market:
        return None

    outcomes = totals_market.get("outcomes") or []
    over_out = next(
        (o for o in outcomes if str(o.get("name", "")).lower() == "over"),
        None,
    )
    under_out = next(
        (o for o in outcomes if str(o.get("name", "")).lower() == "under"),
        None,
    )
    if not over_out or not under_out:
        return None

    try:
        over_point = float(over_out["point"])
        under_point = float(under_out["point"])
        over_price = float(over_out["price"])
        under_price = float(under_out["price"])
    except (KeyError, TypeError, ValueError):
        return None

    # Main totals line should have identical Over and Under point
    if abs(over_point - under_point) > 1e-6:
        return None

    last_update_str = totals_market.get("last_update") or pinnacle.get("last_update")
    last_update_dt = parse_iso_utc(last_update_str)
    if last_update_dt is None:
        api_age_sec = 9999.0
    else:
        api_age_sec = round(max(0.0, (now_utc - last_update_dt).total_seconds()), 2)

    return {
        "line": over_point,
        "over_odds": over_price,
        "under_odds": under_price,
        "last_update": last_update_str or "",
        "api_age_sec": api_age_sec,
    }


# ---------------------------------------------------------------------------
# Persistence Helpers (state.json, nba_trades.csv, nba_scan_log.csv)
# ---------------------------------------------------------------------------
def default_state(today_utc: str) -> Dict[str, Any]:
    return {
        "paper_only": PAPER_ONLY,
        "balance": INITIAL_BALANCE,
        "initial_balance": INITIAL_BALANCE,
        "stake_per_leg": STAKE_PER_LEG,
        "slippage": SLIPPAGE,
        "realized_pnl": 0.0,
        "hold_realized_pnl": 0.0,
        "daily_credit_limit": DAILY_CREDIT_LIMIT,
        "api_credits": {
            "date": today_utc,
            "used": 0,
        },
        "processed": {},
        "open_positions": {},
    }


def load_state(state_path: Path, now_utc: datetime) -> Dict[str, Any]:
    today_utc = now_utc.strftime("%Y-%m-%d")
    if not state_path.exists():
        return default_state(today_utc)
    with state_path.open("r", encoding="utf-8") as f:
        state = json.load(f)

    # Ensure required keys exist
    base = default_state(today_utc)
    for k, v in base.items():
        state.setdefault(k, v)

    # Reset daily API credit counter on new UTC day
    credits = state.get("api_credits") or {}
    if credits.get("date") != today_utc:
        state["api_credits"] = {"date": today_utc, "used": 0}

    state["paper_only"] = True
    return state


def save_state(state_path: Path, state: Dict[str, Any]) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    with state_path.open("w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, ensure_ascii=False, sort_keys=False)
        f.write("\n")


def ensure_csv_header(csv_path: Path, fieldnames: List[str]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()


def append_scan_log(csv_path: Path, row: Dict[str, Any]) -> None:
    ensure_csv_header(csv_path, SCAN_LOG_FIELDNAMES)
    sanitized = {
        k: redact_secret(str(row.get(k, ""))) if row.get(k) is not None else ""
        for k in SCAN_LOG_FIELDNAMES
    }
    with csv_path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SCAN_LOG_FIELDNAMES)
        writer.writerow(sanitized)


def upsert_trade_row(csv_path: Path, trade_row: Dict[str, Any]) -> None:
    """Insert or update a game's trade record in nba_trades.csv by game_id."""
    ensure_csv_header(csv_path, TRADES_FIELDNAMES)
    rows: List[Dict[str, str]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for existing in reader:
            rows.append(existing)

    normalized_new = {
        k: "" if trade_row.get(k) is None else str(trade_row.get(k))
        for k in TRADES_FIELDNAMES
    }

    updated = False
    for idx, existing in enumerate(rows):
        if existing.get("game_id") == normalized_new["game_id"]:
            rows[idx] = normalized_new
            updated = True
            break
    if not updated:
        rows.append(normalized_new)

    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=TRADES_FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)


def build_trade_row(
    position: Dict[str, Any],
    status: str,
    settlement: Optional[Dict[str, Any]] = None,
    balance_after: Optional[float] = None,
) -> Dict[str, Any]:
    leg1 = position["leg1"]
    leg2 = position.get("leg2") or {}
    settle = settlement or {}
    return {
        "trade_id": position["trade_id"],
        "game_id": position["game_id"],
        "game_date": position["game_date"],
        "matchup": position["matchup"],
        "status": status,
        "leg1_time_utc": leg1.get("time_utc", ""),
        "leg1_side": leg1.get("side", ""),
        "leg1_line": leg1.get("line", ""),
        "leg1_raw_odds": leg1.get("raw_odds", ""),
        "leg1_fill_odds": leg1.get("fill_odds", ""),
        "leg1_stake": leg1.get("stake", ""),
        "leg1_api_age_sec": leg1.get("api_age_sec", ""),
        "leg2_node": leg2.get("node", ""),
        "leg2_time_utc": leg2.get("time_utc", ""),
        "leg2_side": leg2.get("side", ""),
        "leg2_line": leg2.get("line", ""),
        "leg2_raw_odds": leg2.get("raw_odds", ""),
        "leg2_fill_odds": leg2.get("fill_odds", ""),
        "leg2_stake": leg2.get("stake", ""),
        "leg2_api_age_sec": leg2.get("api_age_sec", ""),
        "middle_width": leg2.get("middle_width", ""),
        "final_away_score": settle.get("final_away_score", ""),
        "final_home_score": settle.get("final_home_score", ""),
        "final_total": settle.get("final_total", ""),
        "outcome": settle.get("outcome", ""),
        "leg1_pnl": settle.get("leg1_pnl", ""),
        "leg2_pnl": settle.get("leg2_pnl", ""),
        "total_pnl": settle.get("total_pnl", ""),
        "hold_pnl": settle.get("hold_pnl", ""),
        "balance_after": balance_after if balance_after is not None else "",
    }


# ---------------------------------------------------------------------------
# Live Network Fetchers
# ---------------------------------------------------------------------------
def fetch_espn_scoreboard(timeout: int = 12) -> Dict[str, Any]:
    req = urllib_request.Request(
        ESPN_NBA_SCOREBOARD_URL,
        headers={"User-Agent": "Mozilla/5.0"},
    )
    with urllib_request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_pinnacle_odds(api_key: str, timeout: int = 15) -> Tuple[List[Dict[str, Any]], int]:
    """Fetch NBA totals from The Odds API restricted to Pinnacle only.

    Returns (events_list, credit_cost). Never exposes api_key in errors.
    """
    params = urllib_parse.urlencode(
        {
            "apiKey": api_key,
            "bookmakers": "pinnacle",
            "markets": "totals",
            "oddsFormat": "decimal",
            "dateFormat": "iso",
        }
    )
    url = f"{ODDS_API_NBA_URL}?{params}"
    req = urllib_request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib_request.urlopen(req, timeout=timeout) as resp:
            raw_cost = resp.headers.get("x-requests-last")
            try:
                cost = max(1, int(raw_cost)) if raw_cost is not None else 1
            except ValueError:
                cost = 1
            data = json.loads(resp.read().decode("utf-8"))
            if not isinstance(data, list):
                return [], cost
            return data, cost
    except Exception as exc:
        raise RuntimeError(redact_secret(f"The Odds API request failed: {exc}", api_key)) from None


# ---------------------------------------------------------------------------
# Main Engine Cycle
# ---------------------------------------------------------------------------
def run_cycle(
    *,
    now_utc: Optional[datetime] = None,
    state_path: Path = DEFAULT_STATE_PATH,
    trades_csv: Path = DEFAULT_TRADES_CSV,
    scan_log_csv: Path = DEFAULT_SCAN_LOG_CSV,
    espn_fetcher: Callable[[], Dict[str, Any]] = fetch_espn_scoreboard,
    odds_fetcher: Callable[[str], Tuple[List[Dict[str, Any]], int]] = fetch_pinnacle_odds,
    api_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Execute one complete unattended scan/trade/settle cycle."""
    now = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    now_iso = iso_utc(now)
    state = load_state(state_path, now)
    ensure_csv_header(trades_csv, TRADES_FIELDNAMES)
    ensure_csv_header(scan_log_csv, SCAN_LOG_FIELDNAMES)

    processed: Dict[str, Any] = state["processed"]
    open_positions: Dict[str, Any] = state["open_positions"]
    daily_limit: int = int(state.get("daily_credit_limit", DAILY_CREDIT_LIMIT))

    summary: Dict[str, Any] = {
        "timestamp_utc": now_iso,
        "games_seen": 0,
        "odds_api_called": False,
        "leg1_opened": 0,
        "leg2_opened": 0,
        "settled": 0,
        "skipped_no_active_nodes": False,
        "credits_used_today": int(state["api_credits"]["used"]),
    }

    # Step 1: Always fetch free ESPN NBA Scoreboard first
    try:
        espn_payload = espn_fetcher()
    except Exception as exc:
        append_scan_log(
            scan_log_csv,
            {
                "timestamp_utc": now_iso,
                "action": "ESPN_ERROR",
                "reason": redact_secret(str(exc)),
                "credits_used_today": state["api_credits"]["used"],
            },
        )
        save_state(state_path, state)
        return summary

    games = parse_espn_events(espn_payload)
    summary["games_seen"] = len(games)

    actionable_pregame: List[Tuple[Dict[str, Any], float]] = []
    actionable_deadball: List[Tuple[Dict[str, Any], str]] = []
    state_dirty = False

    def _log(game: Dict[str, Any], node: str, action: str, reason: str, **extra: Any) -> None:
        row = {
            "timestamp_utc": now_iso,
            "game_id": game.get("game_id", ""),
            "matchup": game.get("matchup", ""),
            "node": node,
            "event_status": game.get("short_detail") or game.get("status_name", ""),
            "period": game.get("period", ""),
            "clock": game.get("clock", ""),
            "away_score": game.get("away_score", ""),
            "home_score": game.get("home_score", ""),
            "action": action,
            "reason": reason,
            "credits_used_today": state["api_credits"]["used"],
        }
        row.update(extra)
        append_scan_log(scan_log_csv, row)

    # Step 2: Classify games using ESPN data ONLY (zero Odds API credits spent here)
    for game in games:
        gid = game["game_id"]
        if not gid:
            continue

        # 2a. Auto-settle Final games with open positions
        if is_game_final(game):
            if gid in open_positions and f"{gid}:SETTLED" not in processed:
                pos = open_positions[gid]
                settlement = settle_position(pos, game["away_score"], game["home_score"])
                state["balance"] = round(float(state["balance"]) + settlement["total_pnl"], 4)
                state["realized_pnl"] = round(
                    float(state.get("realized_pnl", 0.0)) + settlement["total_pnl"], 4
                )
                state["hold_realized_pnl"] = round(
                    float(state.get("hold_realized_pnl", 0.0)) + settlement["hold_pnl"], 4
                )
                upsert_trade_row(
                    trades_csv,
                    build_trade_row(pos, "SETTLED", settlement, state["balance"]),
                )
                _log(
                    game,
                    "FINAL",
                    "SETTLED",
                    f"{settlement['outcome']}|pnl={settlement['total_pnl']}|hold_pnl={settlement['hold_pnl']}",
                    leg1_side=pos["leg1"]["side"],
                    leg1_line=pos["leg1"]["line"],
                )
                processed[f"{gid}:SETTLED"] = now_iso
                del open_positions[gid]
                summary["settled"] += 1
                state_dirty = True
            continue

        # 2b. Check PREGAME window or missed PREGAME (strictly no backfilling)
        if gid not in open_positions and f"{gid}:PREGAME" not in processed:
            in_window, mins_to_tip = is_in_pregame_window(game, now)
            if in_window and mins_to_tip is not None:
                actionable_pregame.append((game, mins_to_tip))
            elif game["state"] == "in" or (
                game["state"] == "pre"
                and mins_to_tip is not None
                and mins_to_tip < PREGAME_MIN_MINUTES
            ):
                _log(
                    game,
                    "PREGAME",
                    "EXECUTION_MISSED",
                    "pregame_window_missed_no_backfill",
                )
                processed[f"{gid}:PREGAME"] = now_iso
                state_dirty = True
            continue

        # 2c. For games with an open Leg 1 (and no Leg 2 yet), check deadball nodes
        if gid in open_positions and not open_positions[gid].get("leg2"):
            deadball_node = detect_deadball_node(game)

            # Mark any skipped earlier deadball nodes as EXECUTION_MISSED (never backfill)
            for missed_node in detect_missed_deadball_nodes(game, deadball_node, processed):
                _log(
                    game,
                    missed_node,
                    "EXECUTION_MISSED",
                    "deadball_window_missed_no_backfill",
                    leg1_side=open_positions[gid]["leg1"]["side"],
                    leg1_line=open_positions[gid]["leg1"]["line"],
                )
                processed[f"{gid}:{missed_node}"] = now_iso
                state_dirty = True

            if deadball_node and f"{gid}:{deadball_node}" not in processed:
                actionable_deadball.append((game, deadball_node))

    # Step 3: Strict Credit-Saving Gate — exit immediately if no actionable nodes
    if not actionable_pregame and not actionable_deadball:
        summary["skipped_no_active_nodes"] = True
        if state_dirty:
            save_state(state_path, state)
        return summary

    # Step 4: Daily API Credit Hard Fuse (limit = 50)
    if int(state["api_credits"]["used"]) >= daily_limit:
        for game, _ in actionable_pregame:
            _log(game, "PREGAME", "CREDIT_LIMIT_EXCEEDED", f"used>={daily_limit}")
        for game, node in actionable_deadball:
            pos = open_positions[game["game_id"]]
            _log(
                game,
                node,
                "CREDIT_LIMIT_EXCEEDED",
                f"used>={daily_limit}",
                leg1_side=pos["leg1"]["side"],
                leg1_line=pos["leg1"]["line"],
            )
        save_state(state_path, state)
        return summary

    # Step 5: Read ODDS_API_KEY securely from env (or injected param in tests)
    resolved_key = (
        api_key if api_key is not None else os.environ.get("ODDS_API_KEY", "")
    ).strip()
    if not resolved_key:
        for game, _ in actionable_pregame:
            _log(game, "PREGAME", "MISSING_API_KEY", "ODDS_API_KEY_not_set")
        for game, node in actionable_deadball:
            pos = open_positions[game["game_id"]]
            _log(
                game,
                node,
                "MISSING_API_KEY",
                "ODDS_API_KEY_not_set",
                leg1_side=pos["leg1"]["side"],
                leg1_line=pos["leg1"]["line"],
            )
        save_state(state_path, state)
        return summary

    # Step 6: Single batched call to The Odds API (Pinnacle totals only)
    try:
        odds_events, credit_cost = odds_fetcher(resolved_key)
        state["api_credits"]["used"] = int(state["api_credits"]["used"]) + int(credit_cost)
        summary["odds_api_called"] = True
        summary["credits_used_today"] = int(state["api_credits"]["used"])
        state_dirty = True
    except Exception as exc:
        safe_err = redact_secret(str(exc), resolved_key)
        for game, _ in actionable_pregame:
            _log(game, "PREGAME", "ODDS_API_ERROR", safe_err)
        for game, node in actionable_deadball:
            pos = open_positions[game["game_id"]]
            _log(
                game,
                node,
                "ODDS_API_ERROR",
                safe_err,
                leg1_side=pos["leg1"]["side"],
                leg1_line=pos["leg1"]["line"],
            )
        save_state(state_path, state)
        return summary

    # Step 7: Process PREGAME leg 1 entries
    for game, mins_to_tip in actionable_pregame:
        gid = game["game_id"]
        quote = extract_pinnacle_totals(odds_events, game, now)
        if not quote:
            _log(game, "PREGAME", "NO_PINNACLE_QUOTE", f"mins_to_tip={mins_to_tip:.1f}")
            continue

        if quote["api_age_sec"] > MAX_QUOTE_AGE_SEC:
            _log(
                game,
                "PREGAME",
                "STALE_QUOTE",
                f"api_age_sec={quote['api_age_sec']}>{MAX_QUOTE_AGE_SEC}",
                live_line=quote["line"],
                api_age_sec=quote["api_age_sec"],
            )
            continue

        side, raw_odds = choose_pregame_side(quote["over_odds"], quote["under_odds"])
        fill_odds = apply_slippage(raw_odds, SLIPPAGE)
        if fill_odds <= 1.0:
            _log(
                game,
                "PREGAME",
                "INVALID_ODDS",
                f"fill_odds={fill_odds}",
                live_line=quote["line"],
                raw_odds=raw_odds,
                fill_odds=fill_odds,
                api_age_sec=quote["api_age_sec"],
            )
            continue

        tip_dt = parse_iso_utc(game.get("commence_time"))
        game_date = tip_dt.strftime("%Y-%m-%d") if tip_dt else now.strftime("%Y-%m-%d")
        position = {
            "trade_id": f"NBA-{game_date.replace('-', '')}-{gid}",
            "game_id": gid,
            "game_date": game_date,
            "matchup": game["matchup"],
            "leg1": {
                "time_utc": now_iso,
                "side": side,
                "line": quote["line"],
                "raw_odds": raw_odds,
                "fill_odds": fill_odds,
                "stake": STAKE_PER_LEG,
                "api_age_sec": quote["api_age_sec"],
            },
            "leg2": None,
        }
        open_positions[gid] = position
        processed[f"{gid}:PREGAME"] = now_iso
        upsert_trade_row(trades_csv, build_trade_row(position, "OPEN"))
        _log(
            game,
            "PREGAME",
            "FILLED_LEG1",
            f"mins_to_tip={mins_to_tip:.1f}",
            leg1_side=side,
            leg1_line=quote["line"],
            live_line=quote["line"],
            raw_odds=raw_odds,
            fill_odds=fill_odds,
            api_age_sec=quote["api_age_sec"],
        )
        summary["leg1_opened"] += 1
        state_dirty = True

    # Step 8: Process DEADBALL leg 2 middle opportunities
    for game, node in actionable_deadball:
        gid = game["game_id"]
        pos = open_positions[gid]
        leg1 = pos["leg1"]
        leg2_side = opposite_side(leg1["side"])

        quote = extract_pinnacle_totals(odds_events, game, now)
        if not quote:
            _log(
                game,
                node,
                "NO_PINNACLE_QUOTE",
                "missing_live_totals",
                leg1_side=leg1["side"],
                leg1_line=leg1["line"],
            )
            continue

        raw_odds = quote["over_odds"] if leg2_side == "OVER" else quote["under_odds"]
        fill_odds = apply_slippage(raw_odds, SLIPPAGE)
        width = compute_middle_width(leg1["side"], float(leg1["line"]), float(quote["line"]))

        # 8a. Quote freshness gate (> 15s -> STALE_QUOTE, skip without filling)
        if quote["api_age_sec"] > MAX_QUOTE_AGE_SEC:
            _log(
                game,
                node,
                "STALE_QUOTE",
                f"api_age_sec={quote['api_age_sec']}>{MAX_QUOTE_AGE_SEC}",
                leg1_side=leg1["side"],
                leg1_line=leg1["line"],
                live_line=quote["line"],
                middle_width=width,
                raw_odds=raw_odds,
                fill_odds=fill_odds,
                api_age_sec=quote["api_age_sec"],
            )
            continue

        # 8b. Physical score plausibility gate (-> REJECTED_PHYSICAL)
        is_valid, phys_reason = check_physical_plausibility(
            node, game["away_score"], game["home_score"], float(quote["line"])
        )
        if not is_valid:
            _log(
                game,
                node,
                "REJECTED_PHYSICAL",
                phys_reason,
                leg1_side=leg1["side"],
                leg1_line=leg1["line"],
                live_line=quote["line"],
                middle_width=width,
                raw_odds=raw_odds,
                fill_odds=fill_odds,
                api_age_sec=quote["api_age_sec"],
            )
            processed[f"{gid}:{node}"] = now_iso
            state_dirty = True
            continue

        # 8c. Middle trigger gate: W >= 8.0 and fill_odds >= 1.80
        if width >= MIDDLE_MIN_WIDTH and fill_odds >= MIDDLE_MIN_FILL_ODDS:
            pos["leg2"] = {
                "node": node,
                "time_utc": now_iso,
                "side": leg2_side,
                "line": quote["line"],
                "raw_odds": raw_odds,
                "fill_odds": fill_odds,
                "stake": STAKE_PER_LEG,
                "api_age_sec": quote["api_age_sec"],
                "middle_width": width,
            }
            processed[f"{gid}:{node}"] = now_iso
            upsert_trade_row(trades_csv, build_trade_row(pos, "HEDGED"))
            _log(
                game,
                node,
                "FILLED_LEG2",
                f"W={width}>={MIDDLE_MIN_WIDTH}&fill_odds={fill_odds}>={MIDDLE_MIN_FILL_ODDS}",
                leg1_side=leg1["side"],
                leg1_line=leg1["line"],
                live_line=quote["line"],
                middle_width=width,
                raw_odds=raw_odds,
                fill_odds=fill_odds,
                api_age_sec=quote["api_age_sec"],
            )
            summary["leg2_opened"] += 1
            state_dirty = True
        else:
            reasons = []
            if width < MIDDLE_MIN_WIDTH:
                reasons.append(f"W={width}<{MIDDLE_MIN_WIDTH}")
            if fill_odds < MIDDLE_MIN_FILL_ODDS:
                reasons.append(f"fill_odds={fill_odds}<{MIDDLE_MIN_FILL_ODDS}")
            _log(
                game,
                node,
                "NO_TRIGGER",
                "&".join(reasons),
                leg1_side=leg1["side"],
                leg1_line=leg1["line"],
                live_line=quote["line"],
                middle_width=width,
                raw_odds=raw_odds,
                fill_odds=fill_odds,
                api_age_sec=quote["api_age_sec"],
            )
            processed[f"{gid}:{node}"] = now_iso
            state_dirty = True

    if state_dirty:
        save_state(state_path, state)
    return summary


def main() -> int:
    summary = run_cycle()
    print(
        f"[nba_middle] {summary['timestamp_utc']} | games={summary['games_seen']} "
        f"| odds_called={summary['odds_api_called']} | leg1={summary['leg1_opened']} "
        f"| leg2={summary['leg2_opened']} | settled={summary['settled']} "
        f"| credits_today={summary['credits_used_today']}/{DAILY_CREDIT_LIMIT}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
