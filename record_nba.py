import os
import json
import time
import argparse
import requests
import pandas as pd
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor, as_completed

GAMMA_URL = "https://gamma-api.polymarket.com"
CLOB_URL = "https://clob.polymarket.com"
ESPN_NBA_URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard"

POLL_INTERVAL_SEC = 20
REFRESH_TOKENS_SEC = 900
MAX_WORKERS = 10

# 过滤单节盘、半场盘及球员数据盘，只保留全场核心盘口（胜负 / 让分 / 大小分）
SKIP_KEYWORDS = (
    "1st quarter", "2nd quarter", "3rd quarter", "4th quarter",
    "1q ", "2q ", "3q ", "4q ", "1st half", "2nd half", "1h ", "2h ",
    "points", "rebounds", "assists", "threes", "3-pointers",
    "double-double", "triple-double", "steals", "blocks", "turnovers", "pra"
)

session = requests.Session()
session.headers.update({"User-Agent": "Mozilla/5.0"})


def is_core_nba_market(question: str, group_title: str) -> bool:
    text = f"{question} {group_title}".lower()
    return not any(k in text for k in SKIP_KEYWORDS)


def discover_poly_nba_tokens():
    try:
        sports = session.get(f"{GAMMA_URL}/sports", timeout=15).json()
        nba_meta = next((s for s in sports if str(s.get("sport", "")).lower() == "nba"), None)
        params = {"active": "true", "closed": "false", "limit": 60}
        if nba_meta and nba_meta.get("series"):
            params["series_id"] = nba_meta["series"]
        else:
            params["tag_slug"] = "nba"

        events = session.get(f"{GAMMA_URL}/events", params=params, timeout=15).json()
        tokens = []
        for ev in events:
            ev_title = ev.get("title", "")
            ev_slug = ev.get("slug", "")
            for m in ev.get("markets", []):
                if m.get("closed"):
                    continue
                question = m.get("question", "") or ""
                group_title = m.get("groupItemTitle", "") or ""
                if not is_core_nba_market(question, group_title):
                    continue

                outcomes = m.get("outcomes", "[]")
                outcomes = json.loads(outcomes) if isinstance(outcomes, str) else outcomes
                raw_ids = m.get("clobTokenIds") or m.get("positionIds") or "[]"
                tids = json.loads(raw_ids) if isinstance(raw_ids, str) else raw_ids

                for name, tid in zip(outcomes, tids):
                    tokens.append({
                        "event_slug": ev_slug,
                        "event_title": ev_title,
                        "market_id": m.get("id", ""),
                        "question": question,
                        "group_title": group_title,
                        "outcome": name,
                        "token_id": tid,
                    })
        return tokens
    except Exception as e:
        print(f"[Gamma NBA 警告] {e}", flush=True)
        return []


def fetch_nba_scores():
    try:
        data = session.get(ESPN_NBA_URL, timeout=10).json()
        rows = []
        for ev in data.get("events", []):
            comp = (ev.get("competitions") or [{}])[0]
            status = comp.get("status", {})
            stype = status.get("type", {})
            competitors = comp.get("competitors", [])
            home = next((c for c in competitors if c.get("homeAway") == "home"), {})
            away = next((c for c in competitors if c.get("homeAway") == "away"), {})

            away_abbr = away.get("team", {}).get("abbreviation", "")
            home_abbr = home.get("team", {}).get("abbreviation", "")
            rows.append({
                "espn_game_id": ev.get("id"),
                "matchup": f"{away_abbr}@{home_abbr}",
                "game_state": stype.get("state"),         # pre / in / post
                "status_detail": stype.get("shortDetail"),
                "period": status.get("period"),
                "time_rem": status.get("displayClock"),
                "away_score": away.get("score", "0"),
                "home_score": home.get("score", "0"),
            })
        return rows
    except Exception as e:
        print(f"[ESPN NBA 警告] {e}", flush=True)
        return []


def fetch_single_book(t):
    try:
        r = session.get(f"{CLOB_URL}/book", params={"token_id": t["token_id"]}, timeout=6)
        if r.status_code != 200:
            return None
        b = r.json()
        bids = sorted(
            [(float(x["price"]), float(x["size"])) for x in b.get("bids", [])],
            key=lambda x: x[0], reverse=True
        )
        asks = sorted(
            [(float(x["price"]), float(x["size"])) for x in b.get("asks", [])],
            key=lambda x: x[0]
        )
        bb, b_sz = bids[0] if bids else (None, 0.0)
        ba, a_sz = asks[0] if asks else (None, 0.0)
        spread = round(ba - bb, 4) if (bb is not None and ba is not None) else None

        return {
            **t,
            "best_bid": bb,
            "best_bid_usd": round(bb * b_sz, 2) if bb else 0.0,
            "best_ask": ba,
            "best_ask_usd": round(ba * a_sz, 2) if ba else 0.0,
            "spread": spread,
            "bid_top3_usd": round(sum(p * s for p, s in bids[:3]), 2),
            "ask_top3_usd": round(sum(p * s for p, s in asks[:3]), 2),
        }
    except Exception:
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--minutes", type=int, default=1)
    parser.add_argument("--segment", type=str, default="test")
    args = parser.parse_args()

    os.makedirs("output", exist_ok=True)
    date_tag = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M")
    poly_csv = f"output/nba_poly_l2_{args.segment}_{date_tag}.csv"
    nba_csv = f"output/nba_scores_{args.segment}_{date_tag}.csv"

    tokens = discover_poly_nba_tokens()
    last_refresh = time.time()
    end_ts = time.time() + args.minutes * 60
    print(f"启动 NBA 录制 | 分段: {args.segment} | 时长: {args.minutes}m | 核心子盘口: {len(tokens)} 个", flush=True)

    round_num = 0
    while time.time() < end_ts:
        t0 = time.time()
        round_num += 1
        ts_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")

        if time.time() - last_refresh >= REFRESH_TOKENS_SEC:
            new_tokens = discover_poly_nba_tokens()
            if new_tokens:
                tokens = new_tokens
            last_refresh = time.time()

        scores = fetch_nba_scores()
        if scores:
            for s in scores:
                s["ts_utc"] = ts_utc
            pd.DataFrame(scores).to_csv(nba_csv, mode="a", header=not os.path.exists(nba_csv), index=False)

        book_rows = []
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
            futures = [ex.submit(fetch_single_book, t) for t in tokens]
            for f in as_completed(futures):
                res = f.result()
                if res:
                    res["ts_utc"] = ts_utc
                    book_rows.append(res)

        if book_rows:
            pd.DataFrame(book_rows).to_csv(poly_csv, mode="a", header=not os.path.exists(poly_csv), index=False)

        elapsed = time.time() - t0
        live_cnt = sum(1 for s in scores if s.get("game_state") == "in")
        print(
            f"[{ts_utc}] 第{round_num}轮 | 盘口 {len(book_rows)}/{len(tokens)} | 比赛 {len(scores)}场(进行中{live_cnt}) | 耗时 {elapsed:.1f}s",
            flush=True
        )

        rem = end_ts - time.time()
        if rem <= 1:
            break
        time.sleep(min(rem, max(1.0, POLL_INTERVAL_SEC - elapsed)))

    print("本段 NBA 录制完成。", flush=True)


if __name__ == "__main__":
    main()
