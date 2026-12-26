"""Unit tests for NBA Totals Middle Simulation Engine (V2)."""

from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

# Ensure repo root is importable
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from nba_middle import engine


def make_espn_event(
    *,
    game_id: str = "401700001",
    commence_time: str = "2026-12-26T20:15:00Z",
    away_name: str = "LA Clippers",
    away_abbr: str = "LAC",
    home_name: str = "Boston Celtics",
    home_abbr: str = "BOS",
    state: str = "pre",
    status_name: str = "STATUS_SCHEDULED",
    status_desc: str = "Scheduled",
    short_detail: str = "12/26 - 3:15 PM EST",
    completed: bool = False,
    period: int = 0,
    clock: str = "0:00",
    away_score: int = 0,
    home_score: int = 0,
) -> dict:
    return {
        "id": game_id,
        "date": commence_time,
        "competitions": [
            {
                "date": commence_time,
                "status": {
                    "period": period,
                    "displayClock": clock,
                    "type": {
                        "state": state,
                        "name": status_name,
                        "description": status_desc,
                        "shortDetail": short_detail,
                        "completed": completed,
                    },
                },
                "competitors": [
                    {
                        "homeAway": "home",
                        "score": str(home_score),
                        "team": {"displayName": home_name, "abbreviation": home_abbr},
                    },
                    {
                        "homeAway": "away",
                        "score": str(away_score),
                        "team": {"displayName": away_name, "abbreviation": away_abbr},
                    },
                ],
            }
        ],
    }


def make_odds_event(
    *,
    commence_time: str = "2026-12-26T20:15:00Z",
    away_team: str = "Los Angeles Clippers",
    home_team: str = "Boston Celtics",
    line: float = 220.5,
    over_odds: float = 1.93,
    under_odds: float = 1.91,
    last_update: str = "2026-12-26T19:59:55Z",
) -> dict:
    return {
        "commence_time": commence_time,
        "away_team": away_team,
        "home_team": home_team,
        "bookmakers": [
            {
                "key": "pinnacle",
                "last_update": last_update,
                "markets": [
                    {
                        "key": "totals",
                        "last_update": last_update,
                        "outcomes": [
                            {"name": "Over", "price": over_odds, "point": line},
                            {"name": "Under", "price": under_odds, "point": line},
                        ],
                    }
                ],
            }
        ],
    }


class TestNBAMiddleEngine(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        root = Path(self.tmpdir.name)
        self.state_path = root / "state.json"
        self.trades_csv = root / "nba_trades.csv"
        self.scan_log_csv = root / "nba_scan_log.csv"

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def _read_csv(self, path: Path) -> list[dict]:
        with path.open("r", encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    def _read_state(self) -> dict:
        with self.state_path.open("r", encoding="utf-8") as f:
            return json.load(f)

    def test_no_active_nodes_never_calls_odds_api(self) -> None:
        """Credit-saving gate: when no game is in pregame 5-25m or deadball, Odds API must NOT be called."""
        now = datetime(2026, 12, 26, 18, 0, 0, tzinfo=timezone.utc)
        # Game tips off in 120 minutes (outside 5-25 min window)
        espn_data = {"events": [make_espn_event(commence_time="2026-12-26T20:00:00Z")]}

        calls = {"count": 0}

        def fake_odds(_key: str):
            calls["count"] += 1
            return [], 1

        summary = engine.run_cycle(
            now_utc=now,
            state_path=self.state_path,
            trades_csv=self.trades_csv,
            scan_log_csv=self.scan_log_csv,
            espn_fetcher=lambda: espn_data,
            odds_fetcher=fake_odds,
            api_key="dummy-test-key",
        )
        self.assertEqual(calls["count"], 0)
        self.assertFalse(summary["odds_api_called"])
        self.assertTrue(summary["skipped_no_active_nodes"])

    def test_pregame_entry_slippage_and_no_duplicate_fill(self) -> None:
        """PREGAME 5-25m window opens Leg 1 with 0.03 slippage and team alias matching (LA Clippers)."""
        now = datetime(2026, 12, 26, 20, 0, 0, tzinfo=timezone.utc)
        espn_data = {"events": [make_espn_event(commence_time="2026-12-26T20:15:00Z")]}
        odds_data = [
            make_odds_event(
                commence_time="2026-12-26T20:15:00Z",
                line=220.5,
                over_odds=1.94,
                under_odds=1.90,
                last_update="2026-12-26T19:59:52Z",  # 8s old (fresh)
            )
        ]

        calls = {"count": 0}

        def fake_odds(_key: str):
            calls["count"] += 1
            return odds_data, 1

        summary = engine.run_cycle(
            now_utc=now,
            state_path=self.state_path,
            trades_csv=self.trades_csv,
            scan_log_csv=self.scan_log_csv,
            espn_fetcher=lambda: espn_data,
            odds_fetcher=fake_odds,
            api_key="dummy-test-key",
        )
        self.assertEqual(calls["count"], 1)
        self.assertEqual(summary["leg1_opened"], 1)

        state = self._read_state()
        self.assertTrue(state["paper_only"])
        self.assertEqual(state["balance"], 2000.0)
        self.assertEqual(state["api_credits"]["used"], 1)
        pos = state["open_positions"]["401700001"]
        self.assertEqual(pos["leg1"]["side"], "OVER")
        self.assertEqual(pos["leg1"]["line"], 220.5)
        self.assertEqual(pos["leg1"]["raw_odds"], 1.94)
        self.assertEqual(pos["leg1"]["fill_odds"], 1.91)  # 1.94 - 0.03
        self.assertEqual(pos["leg1"]["stake"], 40.0)

        trades = self._read_csv(self.trades_csv)
        self.assertEqual(len(trades), 1)
        self.assertEqual(trades[0]["status"], "OPEN")
        self.assertEqual(float(trades[0]["leg1_fill_odds"]), 1.91)

        # Second run 5 min later: already processed PREGAME -> must NOT call Odds API
        summary2 = engine.run_cycle(
            now_utc=now + timedelta(minutes=5),
            state_path=self.state_path,
            trades_csv=self.trades_csv,
            scan_log_csv=self.scan_log_csv,
            espn_fetcher=lambda: espn_data,
            odds_fetcher=fake_odds,
            api_key="dummy-test-key",
        )
        self.assertEqual(calls["count"], 1)
        self.assertTrue(summary2["skipped_no_active_nodes"])

    def test_stale_quote_skipped_without_fill(self) -> None:
        """Quotes with api_age_sec > 15 must log STALE_QUOTE and NOT fill."""
        now = datetime(2026, 12, 26, 20, 0, 0, tzinfo=timezone.utc)
        espn_data = {"events": [make_espn_event(commence_time="2026-12-26T20:15:00Z")]}
        stale_odds = [
            make_odds_event(
                last_update="2026-12-26T19:59:40Z",  # 20s old > 15s
            )
        ]

        summary = engine.run_cycle(
            now_utc=now,
            state_path=self.state_path,
            trades_csv=self.trades_csv,
            scan_log_csv=self.scan_log_csv,
            espn_fetcher=lambda: espn_data,
            odds_fetcher=lambda _k: (stale_odds, 1),
            api_key="dummy-test-key",
        )
        self.assertEqual(summary["leg1_opened"], 0)
        state = self._read_state()
        self.assertEqual(state["open_positions"], {})

        logs = self._read_csv(self.scan_log_csv)
        self.assertEqual(logs[-1]["action"], "STALE_QUOTE")

    def test_daily_credit_hard_fuse(self) -> None:
        """When daily credits reach 50, Odds API must be skipped and CREDIT_LIMIT_EXCEEDED logged."""
        now = datetime(2026, 12, 26, 20, 0, 0, tzinfo=timezone.utc)
        init_state = engine.default_state("2026-12-26")
        init_state["api_credits"]["used"] = 50
        engine.save_state(self.state_path, init_state)

        espn_data = {"events": [make_espn_event(commence_time="2026-12-26T20:15:00Z")]}
        calls = {"count": 0}

        def fake_odds(_k: str):
            calls["count"] += 1
            return [], 1

        summary = engine.run_cycle(
            now_utc=now,
            state_path=self.state_path,
            trades_csv=self.trades_csv,
            scan_log_csv=self.scan_log_csv,
            espn_fetcher=lambda: espn_data,
            odds_fetcher=fake_odds,
            api_key="dummy-test-key",
        )
        self.assertEqual(calls["count"], 0)
        self.assertFalse(summary["odds_api_called"])
        logs = self._read_csv(self.scan_log_csv)
        self.assertEqual(logs[-1]["action"], "CREDIT_LIMIT_EXCEEDED")

    def test_deadball_middle_trigger_and_settlement_middle_hit(self) -> None:
        """Full lifecycle: PREGAME -> HALFTIME middle (W>=8.0, fill>=1.80) -> Final MIDDLE_HIT + hold_pnl."""
        t_pre = datetime(2026, 12, 26, 20, 0, 0, tzinfo=timezone.utc)
        espn_pre = {"events": [make_espn_event(commence_time="2026-12-26T20:15:00Z")]}
        odds_pre = [
            make_odds_event(
                line=220.5,
                over_odds=1.91,  # fill 1.88
                under_odds=1.89,
                last_update="2026-12-26T19:59:55Z",
            )
        ]
        engine.run_cycle(
            now_utc=t_pre,
            state_path=self.state_path,
            trades_csv=self.trades_csv,
            scan_log_csv=self.scan_log_csv,
            espn_fetcher=lambda: espn_pre,
            odds_fetcher=lambda _k: (odds_pre, 1),
            api_key="dummy-test-key",
        )

        # Halftime: 64-62 (total 126), live total rises to 229.5 => W = 9.0 >= 8.0
        t_ht = datetime(2026, 12, 26, 21, 15, 0, tzinfo=timezone.utc)
        espn_ht = {
            "events": [
                make_espn_event(
                    state="in",
                    status_name="STATUS_HALFTIME",
                    status_desc="Halftime",
                    short_detail="Halftime",
                    period=2,
                    clock="0:00",
                    away_score=64,
                    home_score=62,
                )
            ]
        }
        odds_ht = [
            make_odds_event(
                line=229.5,
                over_odds=1.89,
                under_odds=1.93,  # fill 1.90 >= 1.80
                last_update="2026-12-26T21:14:55Z",
            )
        ]
        sum_ht = engine.run_cycle(
            now_utc=t_ht,
            state_path=self.state_path,
            trades_csv=self.trades_csv,
            scan_log_csv=self.scan_log_csv,
            espn_fetcher=lambda: espn_ht,
            odds_fetcher=lambda _k: (odds_ht, 1),
            api_key="dummy-test-key",
        )
        self.assertEqual(sum_ht["leg2_opened"], 1)

        # Final: 112-113 = 225 -> lands in middle (220.5, 229.5)! Both legs WIN!
        t_final = datetime(2026, 12, 26, 22, 45, 0, tzinfo=timezone.utc)
        espn_final = {
            "events": [
                make_espn_event(
                    state="post",
                    status_name="STATUS_FINAL",
                    status_desc="Final",
                    short_detail="Final",
                    completed=True,
                    period=4,
                    clock="0:00",
                    away_score=112,
                    home_score=113,
                )
            ]
        }
        odds_calls = {"count": 0}
        sum_final = engine.run_cycle(
            now_utc=t_final,
            state_path=self.state_path,
            trades_csv=self.trades_csv,
            scan_log_csv=self.scan_log_csv,
            espn_fetcher=lambda: espn_final,
            odds_fetcher=lambda _k: (odds_calls.update(count=odds_calls["count"] + 1) or [], 1),
            api_key="dummy-test-key",
        )
        # Settlement must NOT call Odds API
        self.assertEqual(odds_calls["count"], 0)
        self.assertEqual(sum_final["settled"], 1)

        # Leg 1: 40 * (1.88 - 1) = +35.2; Leg 2: 40 * (1.90 - 1) = +36.0; Total = +71.2
        state = self._read_state()
        self.assertAlmostEqual(state["balance"], 2071.2, places=4)
        self.assertAlmostEqual(state["realized_pnl"], 71.2, places=4)
        self.assertAlmostEqual(state["hold_realized_pnl"], 35.2, places=4)
        self.assertEqual(state["open_positions"], {})

        trades = self._read_csv(self.trades_csv)
        self.assertEqual(len(trades), 1)
        self.assertEqual(trades[0]["status"], "SETTLED")
        self.assertEqual(trades[0]["outcome"], "MIDDLE_HIT")
        self.assertAlmostEqual(float(trades[0]["total_pnl"]), 71.2, places=4)
        self.assertAlmostEqual(float(trades[0]["hold_pnl"]), 35.2, places=4)

    def test_physical_score_rejection(self) -> None:
        """Corrupted live line/score (e.g. live_line <= current_total) triggers REJECTED_PHYSICAL."""
        t_pre = datetime(2026, 12, 26, 20, 0, 0, tzinfo=timezone.utc)
        engine.run_cycle(
            now_utc=t_pre,
            state_path=self.state_path,
            trades_csv=self.trades_csv,
            scan_log_csv=self.scan_log_csv,
            espn_fetcher=lambda: {"events": [make_espn_event()]},
            odds_fetcher=lambda _k: ([make_odds_event(line=220.5, over_odds=1.94, under_odds=1.90, last_update="2026-12-26T19:59:55Z")], 1),
            api_key="dummy-test-key",
        )

        # Q3_END: score 120-115 (total 235), corrupted live_line 230.5 <= 235
        t_q3 = datetime(2026, 12, 26, 21, 50, 0, tzinfo=timezone.utc)
        espn_q3 = {
            "events": [
                make_espn_event(
                    state="in",
                    status_name="STATUS_END_PERIOD",
                    status_desc="End of Period",
                    short_detail="End of 3rd",
                    period=3,
                    clock="0:00",
                    away_score=120,
                    home_score=115,
                )
            ]
        }
        odds_bad = [
            make_odds_event(
                line=230.5,
                over_odds=1.90,
                under_odds=1.95,
                last_update="2026-12-26T21:49:56Z",
            )
        ]
        summary = engine.run_cycle(
            now_utc=t_q3,
            state_path=self.state_path,
            trades_csv=self.trades_csv,
            scan_log_csv=self.scan_log_csv,
            espn_fetcher=lambda: espn_q3,
            odds_fetcher=lambda _k: (odds_bad, 1),
            api_key="dummy-test-key",
        )
        self.assertEqual(summary["leg2_opened"], 0)
        logs = self._read_csv(self.scan_log_csv)
        actions = [r["action"] for r in logs]
        self.assertIn("REJECTED_PHYSICAL", actions)

    def test_odds_threshold_and_width_threshold(self) -> None:
        """Leg 2 must not fill if W < 8.0 or fill_odds < 1.80 (after 0.03 slippage)."""
        t_pre = datetime(2026, 12, 26, 20, 0, 0, tzinfo=timezone.utc)
        engine.run_cycle(
            now_utc=t_pre,
            state_path=self.state_path,
            trades_csv=self.trades_csv,
            scan_log_csv=self.scan_log_csv,
            espn_fetcher=lambda: {"events": [make_espn_event()]},
            odds_fetcher=lambda _k: ([make_odds_event(line=220.5, over_odds=1.94, under_odds=1.90, last_update="2026-12-26T19:59:55Z")], 1),
            api_key="dummy-test-key",
        )

        # Q1_END: W = 8.5 >= 8.0, but raw_odds = 1.82 -> fill_odds = 1.79 < 1.80 -> NO_TRIGGER
        t_q1 = datetime(2026, 12, 26, 20, 42, 0, tzinfo=timezone.utc)
        espn_q1 = {
            "events": [
                make_espn_event(
                    state="in",
                    status_name="STATUS_END_PERIOD",
                    short_detail="End of 1st",
                    period=1,
                    clock="0:00",
                    away_score=34,
                    home_score=32,
                )
            ]
        }
        odds_low = [
            make_odds_event(
                line=229.0,
                over_odds=2.05,
                under_odds=1.82,  # 1.82 - 0.03 = 1.79 < 1.80
                last_update="2026-12-26T20:41:55Z",
            )
        ]
        sum_q1 = engine.run_cycle(
            now_utc=t_q1,
            state_path=self.state_path,
            trades_csv=self.trades_csv,
            scan_log_csv=self.scan_log_csv,
            espn_fetcher=lambda: espn_q1,
            odds_fetcher=lambda _k: (odds_low, 1),
            api_key="dummy-test-key",
        )
        self.assertEqual(sum_q1["leg2_opened"], 0)
        logs = self._read_csv(self.scan_log_csv)
        self.assertEqual(logs[-1]["action"], "NO_TRIGGER")

        # HALFTIME: W = 7.5 < 8.0 even with good odds -> NO_TRIGGER
        t_ht = datetime(2026, 12, 26, 21, 15, 0, tzinfo=timezone.utc)
        espn_ht = {
            "events": [
                make_espn_event(
                    state="in",
                    status_name="STATUS_HALFTIME",
                    short_detail="Halftime",
                    period=2,
                    clock="0:00",
                    away_score=60,
                    home_score=58,
                )
            ]
        }
        odds_narrow = [
            make_odds_event(
                line=228.0,  # W = 7.5 < 8.0
                over_odds=1.91,
                under_odds=1.95,
                last_update="2026-12-26T21:14:55Z",
            )
        ]
        sum_ht = engine.run_cycle(
            now_utc=t_ht,
            state_path=self.state_path,
            trades_csv=self.trades_csv,
            scan_log_csv=self.scan_log_csv,
            espn_fetcher=lambda: espn_ht,
            odds_fetcher=lambda _k: (odds_narrow, 1),
            api_key="dummy-test-key",
        )
        self.assertEqual(sum_ht["leg2_opened"], 0)
        logs = self._read_csv(self.scan_log_csv)
        self.assertEqual(logs[-1]["action"], "NO_TRIGGER")

    def test_execution_missed_strictly_no_backfill(self) -> None:
        """Missed PREGAME or deadball windows log EXECUTION_MISSED and never call Odds API."""
        now = datetime(2026, 12, 26, 20, 30, 0, tzinfo=timezone.utc)
        # Game already in Q1 with 8:00 left, no Leg 1
        espn_in = {
            "events": [
                make_espn_event(
                    state="in",
                    status_name="STATUS_IN_PROGRESS",
                    short_detail="8:00 - 1st",
                    period=1,
                    clock="8:00",
                    away_score=10,
                    home_score=12,
                )
            ]
        }
        calls = {"count": 0}
        summary = engine.run_cycle(
            now_utc=now,
            state_path=self.state_path,
            trades_csv=self.trades_csv,
            scan_log_csv=self.scan_log_csv,
            espn_fetcher=lambda: espn_in,
            odds_fetcher=lambda _k: (calls.update(count=calls["count"] + 1) or [], 1),
            api_key="dummy-test-key",
        )
        self.assertEqual(calls["count"], 0)
        self.assertEqual(summary["leg1_opened"], 0)
        logs = self._read_csv(self.scan_log_csv)
        self.assertEqual(logs[-1]["action"], "EXECUTION_MISSED")
        self.assertEqual(logs[-1]["node"], "PREGAME")

    def test_secret_redaction_never_leaks_api_key(self) -> None:
        """Error logs must never contain plaintext ODDS_API_KEY."""
        secret = "SUPER_SECRET_ODDS_KEY_99999"
        leaked_msg = f"401 Client Error for url: https://api.the-odds-api.com/v4/odds?apiKey={secret}&markets=totals"
        sanitized = engine.redact_secret(leaked_msg, secret)
        self.assertNotIn(secret, sanitized)
        self.assertIn("apiKey=[REDACTED]", sanitized)

    def test_settlement_split_and_hold_pnl_comparison(self) -> None:
        """When final score falls outside middle, hedged split loses small vig vs hold_pnl losing full stake."""
        pos = {
            "leg1": {"side": "OVER", "line": 220.5, "fill_odds": 1.88, "stake": 40.0},
            "leg2": {"side": "UNDER", "line": 229.5, "fill_odds": 1.90, "stake": 40.0},
        }
        res = engine.settle_position(pos, 105, 110)  # total 215 -> Leg 1 LOSS (-40), Leg 2 WIN (+36)
        self.assertEqual(res["outcome"], "SPLIT")
        self.assertAlmostEqual(res["leg1_pnl"], -40.0, places=4)
        self.assertAlmostEqual(res["leg2_pnl"], 36.0, places=4)
        self.assertAlmostEqual(res["total_pnl"], -4.0, places=4)
        self.assertAlmostEqual(res["hold_pnl"], -40.0, places=4)


if __name__ == "__main__":
    unittest.main()
