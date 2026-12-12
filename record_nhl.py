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
NHL_SCORE_URL = "https://api-web.nhle.com/v1/score/now"

POLL_INTERVAL_SEC = 20        # 每 20 秒录一轮
REFRESH_TOKENS_SEC = 900      # 每 15 分钟刷新一次活跃盘口
MAX_WORKERS = 10              # 并发拉取订单簿线程数

# 过滤掉低流动性深盘和单节盘，只保留核心三腿（ML / ±1.5 / 主大小分）
SKIP_KEYWORDS = (
    "-2.5", "-3.5", "-4.5", "+2.5", "+3.5", "+4.5",
    "o/u 8.5", "o/u 9.5", "o/u 10.5", "o/u 4.5",
    "1st period", "2nd period", "3rd period", "1p ", "2p ", "3p "
)

session = requests.Session()


def is_core_market(question: str, group_title: str) -> bool:
    text = f"{question} {group_title}".lower()
    return not any(k in text for k in SKIP_KEYWORDS)


def discover_poly_nhl_tokens():
    try:
        sports = session.get(f"{GAMMA_URL}/sports", timeout=15).json()
        nhl_meta = next((s for s in sports if str(s.get("sport", "")).lower() == "nhl"), None)
        params = {"active": "true", "closed": "false", "limit": 60}
        if nhl_meta and nhl_meta.get("series"):
            params["series_id"] = nhl_meta["series"]
        else:
            params["tag_slug"] = "nhl"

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
                if not is_core_market(question, group_title):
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
        print(f"[Gamma 警告] {e}", flush=True)
        return []


def fetch_nhl_scores():
    try:
        data = session.get(NHL_SCORE_URL, timeout=10).json()
        rows = []
        for g in data.get("games", []):
            away = g.get("awayTeam", {})
            home = g.get("homeTeam", {})
            clock = g.get("clock", {})
            rows.append({
                "nhl_game_id": g.get("id"),
                "matchup": f"{away.get('abbrev', '')}@{home.get('abbrev', '')}",
                "game_state": g.get("gameState"),
                "period": g.get("period"),
                "time_rem": clock.get("timeRemaining"),
                "in_intermission": clock.get("inIntermission"),
                "away_score": away.get("score", 0),
                "home_score": home.get("score", 0),
                "situation": json.dumps(g.get("situation", {}), ensure_ascii=False),
            })
        return rows
    except Exception as e:
        print(f"[NHL API 警告] {e}", flush=True)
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
    poly_csv = f"output/poly_l2_{args.segment}_{date_tag}.csv"
    nhl_csv = f"output/nhl_scores_{args.segment}_{date_tag}.csv"

    tokens = discover_poly_nhl_tokens()
    last_refresh = time.time()
    end_ts = time.time() + args.minutes * 60
    print(f"启动录制 | 分段: {args.segment} | 时长: {args.minutes}m | 锁定核心子盘口: {len(tokens)} 个", flush=True)

    round_num = 0
    while time.time() < end_ts:
        t0 = time.time()
        round_num += 1
        ts_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")

        if time.time() - last_refresh >= REFRESH_TOKENS_SEC:
            new_tokens = discover_poly_nhl_tokens()
            if new_tokens:
                tokens = new_tokens
            last_refresh = time.time()

        # 1. 拉取 NHL 官方比分
        scores = fetch_nhl_scores()
        if scores:
            for s in scores:
                s["ts_utc"] = ts_utc
            pd.DataFrame(scores).to_csv(nhl_csv, mode="a", header=not os.path.exists(nhl_csv), index=False)

        # 2. 并发拉取 Polymarket 订单簿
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
        live_cnt = sum(1 for s in scores if s.get("game_state") in ("LIVE", "CRIT"))
        print(
            f"[{ts_utc}] 第{round_num}轮 | 盘口 {len(book_rows)}/{len(tokens)} | 比赛 {len(scores)}场(进行中{live_cnt}) | 耗时 {elapsed:.1f}s",
            flush=True
        )

        rem = end_ts - time.time()
        if rem <= 1:
            break
        time.sleep(min(rem, max(1.0, POLL_INTERVAL_SEC - elapsed)))

    print("本段录制完成。", flush=True)


if __name__ == "__main__":
    main()
