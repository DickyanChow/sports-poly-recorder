#!/usr/bin/env python3
"""
Polymarket APAC Weather Paper Trader V2 (GitHub Actions Unattended Edition)
Upgrades over Colab V1 Baseline:
  1. Hong Kong aligns to Hong Kong Observatory (HKO Tsim Sha Tsui 22.3019, 114.1742) instead of VHHH Airport.
  2. Strict Routine-Only METAR filtering (excludes SPECI reports) + tenth-degree T-group parsing + Half-Up rounding.
  3. Live CLOB /fee-rate/{token_id} dynamic taker fee lookup (exact bps -> feeRate).
  4. Deterministic twice-daily execution via GitHub Actions (09:30 & 21:30 CST) with auto git commit.
"""
import os, json, re, time, io, uuid, math
from datetime import datetime, timezone, timedelta
import requests
import numpy as np
import pandas as pd

# ==========================================
# 0. 安全锁与路径配置
# ==========================================
PAPER_ONLY = True
assert PAPER_ONLY is True, "安全锁已触发：当前仅允许纸面模拟交易（PAPER_ONLY = True）！"

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(DATA_DIR, exist_ok=True)
CALIB_CACHE_PATH = os.path.join(DATA_DIR, "gha_mos_calib_cache.json")
LEDGER_PATH = os.path.join(DATA_DIR, "gha_paper_ledger.csv")
REPORT_PATH = os.path.join(DATA_DIR, "gha_latest_report.txt")

# 资金与风控参数（与 Colab V1 保持一致，确保 A/B 对比公平）
INITIAL_BANKROLL = 500.0
KELLY_FRACTION = 0.25
MAX_SINGLE_STAKE = 25.0
MIN_SINGLE_STAKE = 5.0
MAX_CITY_DAY_EXPOSURE = 30.0

# 筛选与执行参数
CALIB_DAYS = 30
MIN_STATION_BIAS_C = 0.45
MAX_DAYS_AHEAD = 2
MIN_ASK_USD = 30.0
MIN_EDGE_NEAR = 0.06
MIN_EDGE_FAR = 0.10
SLIPPAGE_BUF = 0.01
DEFAULT_FEE_RATE = 0.01

HEADERS_WEB = {"User-Agent": "PolymarketWeatherGHA/2.0 (paper-ab-test)"}

# 亚太专注池（香港改用 HKO 尖沙咀天文台官方坐标与数据源）
APAC_STATIONS = {
    "HKO":  {"city": "Hong Kong",  "source": "HKO", "iem": "HKO",  "lat": 22.3019, "lon": 114.1742, "unit": "C"},
    "ZGGG": {"city": "Guangzhou",  "source": "IEM", "iem": "ZGGG", "lat": 23.3924, "lon": 113.2988, "unit": "C"},
    "ZGSZ": {"city": "Shenzhen",   "source": "IEM", "iem": "ZGSZ", "lat": 22.6393, "lon": 113.8107, "unit": "C"},
    "ZSPD": {"city": "Shanghai",   "source": "IEM", "iem": "ZSPD", "lat": 31.1443, "lon": 121.8083, "unit": "C"},
    "RJTT": {"city": "Tokyo",      "source": "IEM", "iem": "RJTT", "lat": 35.5494, "lon": 139.7798, "unit": "C"},
    "NZWN": {"city": "Wellington", "source": "IEM", "iem": "NZWN", "lat": -41.3272,"lon": 174.8052, "unit": "C"},
    "WSSS": {"city": "Singapore",  "source": "IEM", "iem": "WSSS", "lat": 1.3644,  "lon": 103.9915, "unit": "C"},
    "ZBAA": {"city": "Beijing",    "source": "IEM", "iem": "ZBAA", "lat": 40.0799, "lon": 116.6031, "unit": "C"},
    "RCSS": {"city": "Taipei",     "source": "IEM", "iem": "RCSS", "lat": 25.0694, "lon": 121.5517, "unit": "C"},
    "RKSI": {"city": "Seoul",      "source": "IEM", "iem": "RKSI", "lat": 37.4602, "lon": 126.4407, "unit": "C"},
}

CITY_STATION_FALLBACK = {v["city"].lower(): k for k, v in APAC_STATIONS.items()}
CITY_STATION_FALLBACK["seoul (incheon)"] = "RKSI"

def round_half_up(val):
    """Polymarket 官方规则：Half-up 进位（例如 16.5 -> 17, -8.5 -> -8）"""
    return int(math.floor(float(val) + 0.5))

def round_half_up_vec(arr):
    return np.floor(np.asarray(arr, dtype=float) + 0.5).astype(int)

def to_unit(val_c, unit):
    return (val_c * 9.0 / 5.0 + 32.0) if unit == "F" else val_c

def parse_metar_temp_c(raw_ob, fallback_temp):
    """优先提取 METAR 报文中的十分位温度备注 T01390133 -> 13.9°C，否则回退整度"""
    if raw_ob:
        m = re.search(r"\bT([01])(\d{3})([01])(\d{3})\b", str(raw_ob))
        if m:
            sign = -1.0 if m.group(1) == "1" else 1.0
            return sign * (int(m.group(2)) / 10.0)
    return float(fallback_temp) if fallback_temp is not None else None

def fetch_with_retry(url, params=None, headers=None, timeout=25, retries=3, base_sleep=0.8):
    for attempt in range(retries):
        try:
            r = requests.get(url, params=params, headers=headers, timeout=timeout)
            if r.status_code == 200 and len(r.text.strip()) > 0:
                return r
        except Exception:
            pass
        time.sleep(base_sleep * (2 ** attempt))
    return None

def fetch_hko_daily_max_map():
    """拉取香港天文台 (HKO) 官方日最高温归档 (CLMMAXT) 与昨日天气页"""
    hko_map = {}
    r_csv = fetch_with_retry(
        "https://data.weather.gov.hk/weatherAPI/opendata/opendata.php",
        params={"dataType": "CLMMAXT", "rformat": "csv", "station": "HKO"},
        headers=HEADERS_WEB, timeout=20, retries=2,
    )
    if r_csv:
        for line in r_csv.text.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 4 and parts[0].isdigit() and parts[1].isdigit() and parts[2].isdigit():
                try:
                    d_str = f"{int(parts[0]):04d}-{int(parts[1]):02d}-{int(parts[2]):02d}"
                    val = float(parts[3])
                    hko_map[d_str] = val
                except Exception:
                    continue

    r_yes = fetch_with_retry(
        "https://www.hko.gov.hk/en/wxinfo/pastwx/ryes.htm",
        headers=HEADERS_WEB, timeout=20, retries=2,
    )
    if r_yes:
        txt = re.sub(r"<[^>]+>", " ", r_yes.text)
        m_dt = re.search(r"Yesterday's\s*\((\d{1,2})\s+([A-Za-z]+)\s+(\d{4})\)", txt)
        m_mx = re.search(r"Maximum\s+Air\s+Temperature\s+(-?\d+(?:\.\d+)?)\s*C", txt, re.I)
        if m_dt and m_mx:
            try:
                dt_obj = datetime.strptime(f"{m_dt.group(1)} {m_dt.group(2)} {m_dt.group(3)}", "%d %B %Y")
                hko_map[dt_obj.strftime("%Y-%m-%d")] = float(m_mx.group(1))
            except Exception:
                pass
    return hko_map

# ==========================================
# 1. 加载或更新 30 天 MAD 校准库（Routine-Only + HKO 官方对齐）
# ==========================================
now_utc = datetime.now(timezone.utc)
today_str = now_utc.strftime("%Y-%m-%d")
print(f"🧪 [1/5] 检查 V2 校准库（HKO 官方源 + 剔除 SPECI 例行报模式 | 基准: {today_str} UTC）...", flush=True)

calib_params = {}
need_recalib = True
if os.path.exists(CALIB_CACHE_PATH):
    try:
        with open(CALIB_CACHE_PATH, "r", encoding="utf-8") as f:
            cached = json.load(f)
        if cached.get("calib_date") == today_str and len(cached.get("stations", {})) >= 5:
            calib_params = cached["stations"]
            need_recalib = False
            print(f"  ✅ 命中今日 V2 校准缓存（{len(calib_params)} 站）。", flush=True)
    except Exception:
        pass

hko_daily_cache = fetch_hko_daily_max_map()

if need_recalib:
    end_cal_date = (now_utc - timedelta(days=2)).date()
    start_cal_date = end_cal_date - timedelta(days=CALIB_DAYS - 1)
    s_str, e_str = start_cal_date.strftime("%Y-%m-%d"), end_cal_date.strftime("%Y-%m-%d")

    for st_id, info in APAC_STATIONS.items():
        unit = info["unit"]
        r_hf = fetch_with_retry(
            "https://historical-forecast-api.open-meteo.com/v1/forecast",
            params={
                "latitude": info["lat"], "longitude": info["lon"],
                "start_date": s_str, "end_date": e_str,
                "hourly": "temperature_2m", "timezone": "auto",
            },
            timeout=20, retries=3, base_sleep=0.5,
        )
        if not r_hf:
            continue
        jd = r_hf.json()
        utc_offset = int(jd.get("utc_offset_seconds", 0))
        times = jd.get("hourly", {}).get("time", [])
        temps = jd.get("hourly", {}).get("temperature_2m", [])
        by_d = {}
        for ts_s, tv in zip(times, temps):
            if tv is not None:
                by_d.setdefault(ts_s[:10], []).append(to_unit(float(tv), unit))
        fcst_daily = {d_k: max(vals) for d_k, vals in by_d.items() if len(vals) >= 18}

        obs_daily = {}
        if info["source"] == "HKO":
            for d_k, val_c in hko_daily_cache.items():
                if s_str <= d_k <= e_str:
                    obs_daily[d_k] = to_unit(val_c, unit)
            iem_code = "VHHH" if len(obs_daily) < 12 else None
        else:
            iem_code = info["iem"]

        if iem_code:
            d1_q = start_cal_date - timedelta(days=1)
            d2_q = end_cal_date + timedelta(days=2)
            # report_type=3: 严格仅拉取 Routine METAR，剔除 SPECI 特选报
            r_iem = fetch_with_retry(
                "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py",
                params={
                    "station": iem_code, "data": "tmpc",
                    "year1": d1_q.year, "month1": d1_q.month, "day1": d1_q.day,
                    "year2": d2_q.year, "month2": d2_q.month, "day2": d2_q.day,
                    "tz": "Etc/UTC", "format": "onlycomma",
                    "latlon": "no", "elev": "no", "missing": "M", "trace": "T",
                    "direct": "no", "report_type": "3",
                },
                headers=HEADERS_WEB, timeout=25, retries=3, base_sleep=0.9,
            )
            if r_iem and "valid" in r_iem.text[:250]:
                df_obs = pd.read_csv(io.StringIO(r_iem.text), comment="#")
                if "valid" in df_obs.columns and "tmpc" in df_obs.columns:
                    df_obs["tmpc"] = pd.to_numeric(df_obs["tmpc"], errors="coerce")
                    df_obs = df_obs.dropna(subset=["valid", "tmpc"])
                    dt_utc = pd.to_datetime(df_obs["valid"], utc=True, errors="coerce")
                    dt_loc = dt_utc + pd.to_timedelta(utc_offset, unit="s")
                    df_obs["loc_date"] = dt_loc.dt.strftime("%Y-%m-%d")
                    df_obs["loc_hour"] = dt_loc.dt.hour
                    df_obs["temp_u"] = to_unit(df_obs["tmpc"], unit)
                    for d_k, grp in df_obs.groupby("loc_date"):
                        if d_k in obs_daily:
                            continue
                        daytime_cnt = int(((grp["loc_hour"] >= 11) & (grp["loc_hour"] <= 17)).sum())
                        if s_str <= d_k <= e_str and len(grp) >= 6 and daytime_cnt >= 2:
                            obs_daily[d_k] = float(grp["temp_u"].max())

        common_dates = sorted(set(fcst_daily.keys()) & set(obs_daily.keys()))
        if len(common_dates) >= 12:
            errs = np.array([obs_daily[d] - fcst_daily[d] for d in common_dates], dtype=float)
            q10, q90 = np.percentile(errs, [10, 90])
            trimmed = errs[(errs >= q10) & (errs <= q90)]
            med_err = float(np.median(errs))
            trim_mean = float(np.mean(trimmed)) if len(trimmed) > 0 else float(np.mean(errs))
            bias_est = float(0.5 * med_err + 0.5 * trim_mean)

            raw_std = float(np.std(errs, ddof=1))
            mad_std = float(1.4826 * np.median(np.abs(errs - med_err)))
            robust_std = float(max(0.65, min(raw_std, mad_std * 1.15 if mad_std > 0 else raw_std)))
            mae_raw = float(np.mean(np.abs(errs)))
            mae_cal = float(np.mean(np.abs(errs - bias_est)))

            calib_params[st_id] = {
                "city": info["city"], "unit": unit, "utc_offset": utc_offset,
                "bias": round(bias_est, 3), "std": round(robust_std, 3),
                "mae_raw": round(mae_raw, 3), "mae_cal": round(mae_cal, 3),
                "n": len(common_dates),
            }
            print(f"    • {st_id:4s} ({info['city']:10s}): {len(common_dates)}天 | 冷偏差 {bias_est:+.2f}°C | MADσ {robust_std:.2f}°C", flush=True)
        time.sleep(0.55)

    if calib_params:
        with open(CALIB_CACHE_PATH, "w", encoding="utf-8") as f:
            json.dump({"calib_date": today_str, "stations": calib_params}, f, ensure_ascii=False, indent=2)

eligible_stations = {st for st, p in calib_params.items() if p["bias"] >= MIN_STATION_BIAS_C}
print(f"  🎯 V2 通过冷偏差门槛 (≥+{MIN_STATION_BIAS_C}°C) 站点: {sorted(eligible_stations)}\n", flush=True)

# ==========================================
# 2. 加载 GHA 独立模拟账本并执行官方口径自动结算
# ==========================================
LEDGER_COLS = [
    "trade_id", "created_utc", "city", "station_id", "target_date", "horizon",
    "bucket_label", "lo", "hi", "unit", "side", "p_raw", "p_cal",
    "best_ask", "fill_price", "fee_rate", "net_edge", "stake_usd", "fee_usd",
    "total_cost_usd", "shares", "status", "settled_utc", "settle_source",
    "actual_high_u", "actual_high_int", "payout_usd", "net_pnl_usd",
]

if os.path.exists(LEDGER_PATH):
    ledger_df = pd.read_csv(LEDGER_PATH)
    for col in LEDGER_COLS:
        if col not in ledger_df.columns:
            ledger_df[col] = np.nan
    ledger_df = ledger_df[LEDGER_COLS]
else:
    ledger_df = pd.DataFrame(columns=LEDGER_COLS)

print("⚖️ [2/5] 检查并自动结算已到期的 V2 模拟持仓（HKO 官方 / Routine-Only METAR）...", flush=True)
newly_settled_rows = []
open_mask = ledger_df["status"] == "OPEN"

if open_mask.any():
    metar_codes = sorted({("VHHH" if s == "HKO" else s) for s in ledger_df.loc[open_mask, "station_id"].unique()})
    recent_routine_metar = {}
    rm = fetch_with_retry(
        "https://aviationweather.gov/api/data/metar",
        params={"ids": ",".join(metar_codes), "format": "json", "hours": 48},
        headers=HEADERS_WEB, timeout=20, retries=2,
    )
    if rm:
        for ob in rm.json():
            ic = str(ob.get("icaoId", "")).upper()
            raw_ob = str(ob.get("rawOb", "")).strip().upper()
            if raw_ob.startswith("SPECI") or str(ob.get("metarType", "")).upper() == "SPECI":
                continue
            tc = parse_metar_temp_c(raw_ob, ob.get("temp"))
            if ic and tc is not None and ob.get("obsTime") is not None:
                recent_routine_metar.setdefault(ic, []).append((int(ob["obsTime"]), tc))

    now_ep = int(time.time())
    for idx in ledger_df[open_mask].index:
        row = ledger_df.loc[idx]
        st_id = str(row["station_id"])
        tdate = str(row["target_date"])
        unit = str(row["unit"])
        offset_sec = int(calib_params.get(st_id, {}).get("utc_offset", 8 * 3600))
        local_now = datetime.fromtimestamp(now_ep + offset_sec, tz=timezone.utc)
        target_dt = datetime.strptime(tdate, "%Y-%m-%d").date()

        if local_now.date() < target_dt + timedelta(days=1) or (local_now.date() == target_dt + timedelta(days=1) and local_now.hour < 2):
            continue

        act_max = None
        settle_src = ""

        if st_id == "HKO" and tdate in hko_daily_cache:
            act_max = to_unit(float(hko_daily_cache[tdate]), unit)
            settle_src = "HKO_OFFICIAL"
        else:
            query_ic = "VHHH" if st_id == "HKO" else st_id
            obs_vals_u = [
                to_unit(tc, unit) for ts_ep, tc in recent_routine_metar.get(query_ic, [])
                if datetime.fromtimestamp(ts_ep + offset_sec, tz=timezone.utc).strftime("%Y-%m-%d") == tdate
            ]
            if len(obs_vals_u) < 6:
                d_q1 = target_dt - timedelta(days=1)
                d_q2 = target_dt + timedelta(days=2)
                r_iem_s = fetch_with_retry(
                    "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py",
                    params={
                        "station": query_ic, "data": "tmpc",
                        "year1": d_q1.year, "month1": d_q1.month, "day1": d_q1.day,
                        "year2": d_q2.year, "month2": d_q2.month, "day2": d_q2.day,
                        "tz": "Etc/UTC", "format": "onlycomma",
                        "latlon": "no", "elev": "no", "missing": "M", "trace": "T",
                        "direct": "no", "report_type": "3",
                    },
                    headers=HEADERS_WEB, timeout=25, retries=2,
                )
                if r_iem_s and "valid" in r_iem_s.text[:250]:
                    df_s = pd.read_csv(io.StringIO(r_iem_s.text), comment="#")
                    if "valid" in df_s.columns and "tmpc" in df_s.columns:
                        df_s["tmpc"] = pd.to_numeric(df_s["tmpc"], errors="coerce")
                        df_s = df_s.dropna(subset=["valid", "tmpc"])
                        dt_l = pd.to_datetime(df_s["valid"], utc=True, errors="coerce") + pd.to_timedelta(offset_sec, unit="s")
                        sub_s = df_s[dt_l.dt.strftime("%Y-%m-%d") == tdate]
                        if len(sub_s) >= 6:
                            obs_vals_u = [to_unit(float(x), unit) for x in sub_s["tmpc"]]
            if len(obs_vals_u) >= 6:
                act_max = float(max(obs_vals_u))
                settle_src = "VHHH_FALLBACK_ROUTINE" if st_id == "HKO" else "ROUTINE_METAR"

        if act_max is not None:
            act_int = round_half_up(act_max)
            in_bucket = (int(row["lo"]) <= act_int <= int(row["hi"]))
            won = in_bucket if str(row["side"]) == "BUY YES" else (not in_bucket)
            payout = float(row["shares"]) * (1.0 if won else 0.0)
            net_pnl = payout - float(row["total_cost_usd"])

            ledger_df.at[idx, "status"] = "SETTLED_WIN" if won else "SETTLED_LOSS"
            ledger_df.at[idx, "settled_utc"] = now_utc.strftime("%Y-%m-%d %H:%M")
            ledger_df.at[idx, "settle_source"] = settle_src
            ledger_df.at[idx, "actual_high_u"] = round(act_max, 1)
            ledger_df.at[idx, "actual_high_int"] = act_int
            ledger_df.at[idx, "payout_usd"] = round(payout, 2)
            ledger_df.at[idx, "net_pnl_usd"] = round(net_pnl, 2)
            newly_settled_rows.append(ledger_df.loc[idx].to_dict())

print(f"  ✅ 本次 V2 新结算 {len(newly_settled_rows)} 笔（在途 OPEN: {(ledger_df['status'] == 'OPEN').sum()} 笔）。\n", flush=True)

# ==========================================
# 3. 扫描 Polymarket 活跃盘口、CLOB 深度与实时动态费率
# ==========================================
MONTH_MAP = {
    "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3,
    "april": 4, "apr": 4, "may": 5, "june": 6, "jun": 6, "july": 7, "jul": 7,
    "august": 8, "aug": 8, "september": 9, "sep": 9, "sept": 9,
    "october": 10, "oct": 10, "november": 11, "nov": 11, "december": 12, "dec": 12,
}

def parse_target_date(title, slug, end_date_str):
    m_slug = re.search(r"on-([a-z]+)-(\d{1,2})(?:-(\d{4}))?", str(slug).lower())
    if m_slug and m_slug.group(1) in MONTH_MAP:
        mo, dy = MONTH_MAP[m_slug.group(1)], int(m_slug.group(2))
        yr = int(m_slug.group(3)) if m_slug.group(3) else now_utc.year
        return f"{yr:04d}-{mo:02d}-{dy:02d}"
    m_tit = re.search(r"on\s+([A-Za-z]+)\s+(\d{1,2})(?:,?\s*(\d{4}))?", str(title))
    if m_tit and m_tit.group(1).lower() in MONTH_MAP:
        mo, dy = MONTH_MAP[m_tit.group(1).lower()], int(m_tit.group(2))
        yr = int(m_tit.group(3)) if m_tit.group(3) else now_utc.year
        return f"{yr:04d}-{mo:02d}-{dy:02d}"
    return str(end_date_str)[:10] if end_date_str else None

def parse_station_id(text, city_name=""):
    s = f"{text} {city_name}"
    if re.search(r"hong\s*kong\s*observatory|hko\.gov\.hk|\bhong\s*kong\b", s, re.I):
        return "HKO"
    if text:
        m = re.search(r"wunderground\.com/[^\s\)\"']+/([A-Z]{4})\b", str(text))
        if m: return m.group(1).upper()
        for m2 in re.finditer(r"(?:\(|Station\s+)([A-Z]{4})(?:\)|\b)", str(text)):
            cand = m2.group(1)
            if cand not in {"NOAA", "WMOI", "TEMP", "HIGH", "DATE", "TIME", "FROM", "WITH"}:
                return cand
    c_low = str(city_name).strip().lower()
    if c_low in CITY_STATION_FALLBACK:
        return CITY_STATION_FALLBACK[c_low]
    for k, v in CITY_STATION_FALLBACK.items():
        if k in c_low:
            return v
    return None

def parse_bucket(text):
    if not text: return None
    s = str(text).strip().replace("–", "-").replace("−", "-")
    unit = "F" if ("°F" in s or " F" in s or s.endswith("F")) else ("C" if ("°C" in s or " C" in s or s.endswith("C")) else None)
    if unit is None: return None
    low_s = s.lower()
    m = re.search(r"(-?\d+)\s*°?[fc]?\s*(?:or below|or lower|or less|and below)", low_s)
    if m: return (-999, int(m.group(1)), unit)
    m = re.search(r"(?:below|under|less than)\s*(-?\d+)", low_s)
    if m: return (-999, int(m.group(1)) - 1, unit)
    m = re.search(r"(-?\d+)\s*°?[fc]?\s*(?:or higher|or above|or more|and above|\+)", low_s)
    if m: return (int(m.group(1)), 999, unit)
    m = re.search(r"(?:above|over|more than)\s*(-?\d+)", low_s)
    if m: return (int(m.group(1)) + 1, 999, unit)
    m = re.search(r"(-?\d+)\s*(?:-|to|and)\s*(-?\d+)\s*°?[fc]?", low_s)
    if m:
        a, b = int(m.group(1)), int(m.group(2))
        return (min(a, b), max(a, b), unit)
    m = re.search(r"(-?\d+)\s*°[fc]", low_s)
    if m:
        v = int(m.group(1))
        return (v, v, unit)
    return None

def safe_json_list(val):
    if isinstance(val, list): return val
    if isinstance(val, str):
        try: return json.loads(val)
        except Exception: return []
    return []

print("🔎 [3/5] 正在扫描 Polymarket 活跃盘口、CLOB 深度与实时动态吃单费率...", flush=True)
events = []
for offset in range(0, 300, 100):
    r = fetch_with_retry(
        "https://gamma-api.polymarket.com/events",
        params={"tag_slug": "weather", "active": "true", "closed": "false", "limit": 100, "offset": offset},
        timeout=20, retries=2,
    )
    if not r: break
    batch = r.json()
    if not batch: break
    events.extend(batch)
    if len(batch) < 100: break

today_utc = now_utc.date()
parsed_events = []
for ev in events:
    title = str(ev.get("title", ""))
    if "highest temperature" not in title.lower(): continue
    tdate = parse_target_date(title, ev.get("slug", ""), ev.get("endDate"))
    if not tdate: continue
    try:
        days_diff = (datetime.strptime(tdate, "%Y-%m-%d").date() - today_utc).days
    except Exception:
        continue
    if days_diff < 0 or days_diff > MAX_DAYS_AHEAD:
        continue

    m_city = re.search(r"highest temperature in\s+(.+?)\s+on\s+", title, re.I)
    city = m_city.group(1).strip() if m_city else title
    st_id = parse_station_id(f"{ev.get('resolutionSource', '')} {ev.get('description', '')}", city)
    buckets, ev_unit = [], None
    for mk in (ev.get("markets", []) or []):
        if mk.get("closed"): continue
        if not st_id:
            st_id = parse_station_id(f"{mk.get('resolutionSource', '')} {mk.get('description', '')}", city)
        label = mk.get("groupItemTitle") or mk.get("question") or ""
        b = parse_bucket(label) or parse_bucket(mk.get("question", ""))
        if not b: continue
        lo, hi, unit = b
        ev_unit = ev_unit or unit
        outcomes = [str(x).strip().lower() for x in safe_json_list(mk.get("outcomes"))]
        toks = [str(x) for x in safe_json_list(mk.get("clobTokenIds"))]
        if len(outcomes) != len(toks) or "yes" not in outcomes or "no" not in outcomes: continue
        buckets.append({
            "label": label if label else f"{lo}~{hi}°{unit}",
            "lo": lo, "hi": hi, "unit": unit,
            "yes_tok": toks[outcomes.index("yes")],
            "no_tok": toks[outcomes.index("no")],
        })
    if buckets and st_id in eligible_stations:
        parsed_events.append({
            "city": APAC_STATIONS[st_id]["city"], "date": tdate, "days_diff": days_diff,
            "station_id": st_id, "unit": ev_unit or APAC_STATIONS[st_id]["unit"],
            "buckets": sorted(buckets, key=lambda x: (x["lo"], x["hi"])),
        })

needed_toks = list({t for ev in parsed_events for b in ev["buckets"] for t in (b["yes_tok"], b["no_tok"])})
book_map = {}
for i in range(0, len(needed_toks), 50):
    chunk = [{"token_id": tid} for tid in needed_toks[i : i + 50]]
    rb = requests.post("https://clob.polymarket.com/books", json=chunk, timeout=20)
    if rb.status_code == 200:
        for item in rb.json():
            aid = str(item.get("asset_id", ""))
            asks = [(float(x["price"]), float(x["size"])) for x in item.get("asks", []) if float(x["size"]) > 0]
            if asks:
                best_ask = min(p for p, _ in asks)
                ask_usd = sum(p * s for p, s in asks if abs(p - best_ask) < 1e-6)
                book_map[aid] = {"ask": best_ask, "ask_usd": ask_usd}

fee_rate_cache = {}
def get_live_fee_rate(token_id):
    if token_id in fee_rate_cache:
        return fee_rate_cache[token_id]
    try:
        rf = requests.get(f"https://clob.polymarket.com/fee-rate/{token_id}", timeout=8)
        if rf.status_code == 200:
            bps = int(rf.json().get("base_fee", 100))
            rate = max(0.0, bps / 10000.0)
            fee_rate_cache[token_id] = rate
            return rate
    except Exception:
        pass
    fee_rate_cache[token_id] = DEFAULT_FEE_RATE
    return DEFAULT_FEE_RATE

# ==========================================
# 4. 计算 V2 校准概率并执行纸面建仓
# ==========================================
print("🌍 [4/5] 正在计算 V2 校准概率并执行模拟建仓...", flush=True)
active_stations = sorted({ev["station_id"] for ev in parsed_events})
metar_codes_live = sorted({("VHHH" if s == "HKO" else s) for s in active_stations})
metar_live = {}
if metar_codes_live:
    rm2 = fetch_with_retry(
        "https://aviationweather.gov/api/data/metar",
        params={"ids": ",".join(metar_codes_live), "format": "json", "hours": 36},
        headers=HEADERS_WEB, timeout=20, retries=2,
    )
    if rm2:
        for ob in rm2.json():
            ic = str(ob.get("icaoId", "")).upper()
            raw_ob = str(ob.get("rawOb", "")).strip().upper()
            if raw_ob.startswith("SPECI") or str(ob.get("metarType", "")).upper() == "SPECI":
                continue
            tc = parse_metar_temp_c(raw_ob, ob.get("temp"))
            if ic and tc is not None and ob.get("obsTime") is not None:
                metar_live.setdefault(ic, []).append((int(ob["obsTime"]), tc))

ens_cache = {}
for st_id in active_stations:
    info = APAC_STATIONS[st_id]
    re_resp = fetch_with_retry(
        "https://ensemble-api.open-meteo.com/v1/ensemble",
        params={
            "latitude": info["lat"], "longitude": info["lon"],
            "hourly": "temperature_2m", "models": "ecmwf_ifs025,gfs_seamless",
            "timezone": "auto", "forecast_days": 4,
        },
        timeout=20, retries=2,
    )
    if re_resp:
        ens_cache[st_id] = re_resp.json()
    time.sleep(0.08)

realized_pnl_total = float(ledger_df.loc[ledger_df["status"].str.startswith("SETTLED", na=False), "net_pnl_usd"].sum())
open_cost_total = float(ledger_df.loc[ledger_df["status"] == "OPEN", "total_cost_usd"].sum())
current_equity = max(50.0, INITIAL_BANKROLL + realized_pnl_total)
available_cash = max(0.0, current_equity - open_cost_total)

existing_keys = set(
    zip(ledger_df["target_date"].astype(str), ledger_df["station_id"].astype(str),
        ledger_df["bucket_label"].astype(str), ledger_df["side"].astype(str))
)
city_day_exposure = {}
for _, r_ex in ledger_df[ledger_df["status"] == "OPEN"].iterrows():
    k_cd = (str(r_ex["target_date"]), str(r_ex["station_id"]))
    city_day_exposure[k_cd] = city_day_exposure.get(k_cd, 0.0) + float(r_ex["total_cost_usd"])

rng = np.random.default_rng(42)
z_noise = rng.standard_normal(40)
candidates = []
now_epoch = int(time.time())

for ev in parsed_events:
    st_id, tdate, unit = ev["station_id"], ev["date"], ev["unit"]
    if st_id not in ens_cache: continue
    cal = calib_params[st_id]
    bias_u, std_hist = cal["bias"], cal["std"]

    edata = ens_cache[st_id]
    offset_sec = int(edata.get("utc_offset_seconds", 0))
    local_now = datetime.fromtimestamp(now_epoch + offset_sec, tz=timezone.utc)
    local_today_str = local_now.strftime("%Y-%m-%d")

    query_ic = "VHHH" if st_id == "HKO" else st_id
    obs_vals_c = [tc for ts_ep, tc in metar_live.get(query_ic, [])
                  if datetime.fromtimestamp(ts_ep + offset_sec, tz=timezone.utc).strftime("%Y-%m-%d") == tdate]
    obs_max_u = to_unit(max(obs_vals_c), unit) if obs_vals_c else np.nan

    hourly = edata.get("hourly", {})
    times = hourly.get("time", [])
    idx_target = [i for i, t_s in enumerate(times)
                  if t_s[:10] == tdate and (tdate != local_today_str or int(t_s[11:13]) >= int(local_now.hour))]

    member_keys = [k for k in hourly.keys() if k.startswith("temperature_2m")]
    raw_fut_list = []
    for mk in member_keys:
        arr = hourly[mk]
        fut_c = [arr[i] for i in idx_target if i < len(arr) and arr[i] is not None]
        if fut_c:
            raw_fut_list.append(to_unit(max(fut_c), unit))
    if len(raw_fut_list) < 10:
        continue

    raw_fut_arr = np.array(raw_fut_list, dtype=float)
    raw_eff = np.maximum(raw_fut_arr, obs_max_u) if pd.notna(obs_max_u) else raw_fut_arr
    raw_ints = round_half_up_vec(raw_eff)

    ens_std = float(np.std(raw_fut_arr, ddof=1))
    extra_std = float(np.sqrt(max(0.0, std_hist ** 2 - ens_std ** 2)))
    cal_fut_samples = (raw_fut_arr[:, None] + bias_u + extra_std * z_noise[None, :]).ravel()
    cal_eff = np.maximum(cal_fut_samples, obs_max_u) if pd.notna(obs_max_u) else cal_fut_samples
    cal_ints = round_half_up_vec(cal_eff)

    is_near = (ev["days_diff"] <= 1)
    edge_thresh = MIN_EDGE_NEAR if is_near else MIN_EDGE_FAR
    horizon_tag = "今日/明日" if is_near else "后天(48h+)"

    for b in ev["buckets"]:
        yb = book_map.get(b["yes_tok"], {})
        nb = book_map.get(b["no_tok"], {})
        p_yes_raw = float(np.mean((raw_ints >= b["lo"]) & (raw_ints <= b["hi"])))
        p_yes_cal = float(np.mean((cal_ints >= b["lo"]) & (cal_ints <= b["hi"])))

        for side, tok_id, p_raw, p_cal, ask_p, usd_d in [
            ("BUY YES", b["yes_tok"], p_yes_raw, p_yes_cal, yb.get("ask", np.nan), yb.get("ask_usd", 0.0)),
            ("BUY NO",  b["no_tok"],  1.0 - p_yes_raw, 1.0 - p_yes_cal, nb.get("ask", np.nan), nb.get("ask_usd", 0.0)),
        ]:
            if pd.isna(ask_p) or ask_p <= 0.02 or ask_p >= 0.96 or usd_d < MIN_ASK_USD:
                continue
            if (tdate, st_id, b["label"], side) in existing_keys:
                continue

            fee_rate = get_live_fee_rate(tok_id)
            fill_p = min(0.99, float(ask_p) + SLIPPAGE_BUF)
            fee_per_share = fee_rate * fill_p * (1.0 - fill_p)
            eff_cost = fill_p + fee_per_share
            net_edge = p_cal - eff_cost

            if net_edge >= edge_thresh:
                b_odds = (1.0 - eff_cost) / eff_cost
                kelly_f = max(0.0, (p_cal * b_odds - (1.0 - p_cal)) / b_odds)
                raw_stake = current_equity * KELLY_FRACTION * kelly_f
                candidates.append({
                    "city": ev["city"], "station_id": st_id, "target_date": tdate, "horizon": horizon_tag,
                    "bucket_label": b["label"], "lo": b["lo"], "hi": b["hi"], "unit": unit,
                    "side": side, "p_raw": p_raw, "p_cal": p_cal,
                    "best_ask": float(ask_p), "fill_price": fill_p, "fee_rate": fee_rate,
                    "fee_per_share": fee_per_share, "eff_cost": eff_cost,
                    "net_edge": net_edge, "raw_stake": raw_stake, "ask_usd": usd_d,
                })

candidates.sort(key=lambda x: x["net_edge"], reverse=True)
newly_opened_rows = []
created_ts_str = now_utc.strftime("%Y-%m-%d %H:%M")

for c in candidates:
    k_cd = (c["target_date"], c["station_id"])
    rem_city_cap = MAX_CITY_DAY_EXPOSURE - city_day_exposure.get(k_cd, 0.0)
    if rem_city_cap < MIN_SINGLE_STAKE or available_cash < MIN_SINGLE_STAKE:
        continue

    total_cost = min(MAX_SINGLE_STAKE, c["raw_stake"], rem_city_cap, available_cash, c["ask_usd"])
    if total_cost < MIN_SINGLE_STAKE:
        continue

    shares = total_cost / c["eff_cost"]
    stake_usd = shares * c["fill_price"]
    fee_usd = shares * c["fee_per_share"]

    new_row = {
        "trade_id": f"G-{now_utc.strftime('%m%d%H%M')}-{uuid.uuid4().hex[:4].upper()}",
        "created_utc": created_ts_str,
        "city": c["city"], "station_id": c["station_id"], "target_date": c["target_date"],
        "horizon": c["horizon"], "bucket_label": c["bucket_label"],
        "lo": c["lo"], "hi": c["hi"], "unit": c["unit"], "side": c["side"],
        "p_raw": round(c["p_raw"] * 100, 1),
        "p_cal": round(c["p_cal"] * 100, 1),
        "best_ask": round(c["best_ask"] * 100, 1),
        "fill_price": round(c["fill_price"] * 100, 1),
        "fee_rate": round(c["fee_rate"], 4),
        "net_edge": round(c["net_edge"] * 100, 1),
        "stake_usd": round(stake_usd, 2),
        "fee_usd": round(fee_usd, 2),
        "total_cost_usd": round(total_cost, 2),
        "shares": round(shares, 2),
        "status": "OPEN",
        "settled_utc": "", "settle_source": "", "actual_high_u": np.nan, "actual_high_int": np.nan,
        "payout_usd": np.nan, "net_pnl_usd": np.nan,
    }
    newly_opened_rows.append(new_row)
    existing_keys.add((c["target_date"], c["station_id"], c["bucket_label"], c["side"]))
    city_day_exposure[k_cd] = city_day_exposure.get(k_cd, 0.0) + total_cost
    available_cash -= total_cost

if newly_opened_rows:
    ledger_df = pd.concat([ledger_df, pd.DataFrame(newly_opened_rows)], ignore_index=True)

ledger_df.to_csv(LEDGER_PATH, index=False, encoding="utf-8-sig")

# ==========================================
# 5. 输出战报快照至仓库
# ==========================================
settled_df = ledger_df[ledger_df["status"].str.startswith("SETTLED", na=False)]
open_df = ledger_df[ledger_df["status"] == "OPEN"]
n_settled = len(settled_df)
n_wins = int((settled_df["status"] == "SETTLED_WIN").sum())
win_rate_str = f"{(n_wins / n_settled * 100):.1f}% ({n_wins}/{n_settled})" if n_settled > 0 else "暂无已结算单"
realized_pnl_final = float(settled_df["net_pnl_usd"].sum()) if n_settled > 0 else 0.0
open_exposure_final = float(open_df["total_cost_usd"].sum()) if not open_df.empty else 0.0
equity_final = INITIAL_BANKROLL + realized_pnl_final
cash_final = equity_final - open_exposure_final

lines = [
    "=" * 110,
    f"🤖 GitHub Actions V2（实盘口径对齐版）模拟战报 | UTC {created_ts_str} | PAPER_ONLY = True",
    "=" * 110,
    f"💰 初始本金: ${INITIAL_BANKROLL:.2f} | 当前净值: ${equity_final:.2f} (已实现净盈亏: ${realized_pnl_final:+.2f})",
    f"📂 在途持仓: ${open_exposure_final:.2f} ({len(open_df)} 笔 OPEN) | 可用余额: ${cash_final:.2f} | 胜率: {win_rate_str}",
    f"🆕 本次新开仓: {len(newly_opened_rows)} 笔 | ⚖️ 本次新结算: {len(newly_settled_rows)} 笔",
]
if not open_df.empty:
    lines.append("\n当前在途 OPEN 持仓：")
    lines.append(open_df[["trade_id", "city", "station_id", "target_date", "side", "bucket_label", "p_cal", "fill_price", "fee_rate", "net_edge", "total_cost_usd"]].to_string(index=False))

report_txt = "\n".join(lines)
print("\n" + report_txt, flush=True)
with open(REPORT_PATH, "w", encoding="utf-8") as f:
    f.write(report_txt + "\n")
