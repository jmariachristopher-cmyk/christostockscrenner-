import streamlit as st
import pandas as pd
import requests
import datetime
import time
import os
import gzip
import json
import concurrent.futures

# ============================================================
# CE / PE STRIKE LEVEL SCANNER  (standalone)
#
# Logic:
#   For each stock's ATM strike:
#     CE HL Avg        = (CE High + CE Low) / 2
#     PE HL Avg        = (PE High + PE Low) / 2
#     CE-PE Close Avg  = (CE Close + PE Close) / 2
#
#   CE Data keeps a strike only if:
#     CE Open > CE HL Avg   AND   CE Open > CE-PE Close Avg
#
#   PE Data keeps a strike only if:
#     PE Open > PE HL Avg   AND   PE Open > CE-PE Close Avg
#
#   ON TOP OF THAT, a Moving Average trend filter is checked on the
#   UNDERLYING STOCK (the future's own price series, i.e. the candles
#   shown on the stock's own chart):
#     - Fast MA (default 20) crossing ABOVE Slow MA (default 50)  -> Bullish/Upside
#     - Fast MA (default 20) crossing BELOW Slow MA (default 50)  -> Bearish/Downside
#
#   CE Data additionally requires the underlying to be Bullish (upside cross / uptrend)
#   PE Data additionally requires the underlying to be Bearish (downside cross / downtrend)
# ============================================================


st.set_page_config(page_title="CE/PE Strike Level Scanner", layout="wide")
st.title("CE / PE Strike Level Scanner")
st.caption(
    "ATM Call/Put Open price is compared against the High-Low Average and the "
    "CE-PE Close Average to filter stocks."
)


def get_ist_now():
    return datetime.datetime.utcnow() + datetime.timedelta(hours=5, minutes=30)


def get_today_str():
    return str(get_ist_now().date())


# ------------------------------------------------------------
# Token handling
# ------------------------------------------------------------
TOKEN_FILE = ".token_cache_strike_scanner"


def load_cached_token():
    if os.path.exists(TOKEN_FILE):
        try:
            with open(TOKEN_FILE, "r") as f:
                data = json.load(f)
                if data.get("date") == get_today_str():
                    return data.get("token")
        except Exception:
            pass
    return None


def save_token_to_cache(token):
    with open(TOKEN_FILE, "w") as f:
        json.dump({"token": token, "date": get_today_str()}, f)


st.sidebar.header("Access Token")
cached_token = load_cached_token()
access_token = st.sidebar.text_input(
    "Upstox Access Token", type="password", value=cached_token if cached_token else ""
)
if access_token:
    if access_token != cached_token:
        save_token_to_cache(access_token)
        st.sidebar.success("✅ New token saved for today")
    else:
        st.sidebar.success("✅ Token loaded from cache")
else:
    st.warning("Enter your Upstox access token in the sidebar to continue.")
    st.stop()

# ------------------------------------------------------------
# Instruments (NSE F&O master list)
# ------------------------------------------------------------
INSTRUMENTS_URL = "https://assets.upstox.com/market-quote/instruments/exchange/NSE.json.gz"
INSTRUMENTS_FILE = "NSE_strike_scanner.json"
CACHE_FILE = "instruments_cache_strike_scanner.pkl"


def is_file_fresh(path):
    if not os.path.exists(path):
        return False
    try:
        return datetime.datetime.fromtimestamp(os.path.getmtime(path)).date() == datetime.date.today()
    except Exception:
        return False


def download_instruments():
    r = requests.get(INSTRUMENTS_URL, stream=True, timeout=30)
    r.raise_for_status()
    with gzip.GzipFile(fileobj=r.raw) as gz, open(INSTRUMENTS_FILE, "wb") as out:
        while True:
            chunk = gz.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)


@st.cache_data(ttl=3600 * 4, show_spinner=False)
def load_instruments():
    if is_file_fresh(CACHE_FILE):
        try:
            return pd.read_pickle(CACHE_FILE), None
        except Exception:
            pass
    if not is_file_fresh(INSTRUMENTS_FILE):
        try:
            download_instruments()
        except Exception as e:
            if not os.path.exists(INSTRUMENTS_FILE):
                return pd.DataFrame(), f"Download failed: {e}"
    try:
        with open(INSTRUMENTS_FILE, "r") as f:
            data = json.load(f)
        filtered = [
            row for row in data
            if row.get("segment") == "NSE_FO" and row.get("asset_type") in ["EQUITY", "INDEX"]
        ]
        del data
        df = pd.DataFrame(filtered)
        df.to_pickle(CACHE_FILE)
        return df, None
    except Exception as e:
        return pd.DataFrame(), f"Parse failed: {e}"


st.sidebar.markdown("---")
if st.sidebar.button("🔄 Clear Instrument Cache"):
    for f in [INSTRUMENTS_FILE, CACHE_FILE]:
        if os.path.exists(f):
            os.remove(f)
    st.cache_data.clear()
    st.sidebar.success("Cleared. Reloading...")
    time.sleep(0.5)
    st.rerun()

with st.spinner("Loading instruments..."):
    inst_df, inst_err = load_instruments()

if inst_df.empty:
    st.error("Could not load instruments data.")
    if inst_err:
        st.error(f"Reason: {inst_err}")
    st.info("Try '🔄 Clear Instrument Cache' in the sidebar, then reload.")
    st.stop()

inst_df["expiry_date"] = pd.to_datetime(inst_df["expiry"], unit="ms")

futures_df = inst_df[inst_df["instrument_type"].str.contains("FUT", na=False)].copy()
current_date = get_ist_now().date()
futures_df = futures_df[futures_df["expiry_date"].dt.date >= current_date]
if futures_df.empty:
    st.error("No active (unexpired) futures found in the instrument file.")
    st.stop()
nearest_expiry = futures_df["expiry_date"].min()
futures_df = futures_df[futures_df["expiry_date"] == nearest_expiry]
futures_df = futures_df.sort_values("expiry_date").drop_duplicates(subset=["name"], keep="first")

options_df = inst_df[inst_df["instrument_type"].isin(["CE", "PE"])].copy()

# ------------------------------------------------------------
# API helpers
# ------------------------------------------------------------
def get_ohlc(instrument_keys, token):
    """Fetch OHLC (v3) for a comma-separated batch of instrument keys."""
    url = "https://api.upstox.com/v3/market-quote/ohlc"
    params = {"instrument_key": instrument_keys, "interval": "1d"}
    headers = {"Accept": "application/json", "Authorization": f"Bearer {token}"}
    try:
        r = requests.get(url, headers=headers, params=params, timeout=15)
        r.raise_for_status()
        data = r.json()
        if data.get("status") == "success":
            return data.get("data", {}), None
        return {}, f"API status: {data.get('status')} - {data.get('errors', data)}"
    except requests.exceptions.HTTPError as e:
        body = ""
        try:
            body = e.response.text[:300]
        except Exception:
            pass
        return {}, f"HTTP error: {e} | {body}"
    except Exception as e:
        return {}, f"Error: {e}"


def chunked(lst, n):
    for i in range(0, len(lst), n):
        yield lst[i:i + n]


def fetch_ohlc_batch(keys, token, chunk_size=20, max_workers=6):
    result = {}
    errors = []
    keys = [k for k in keys if k]
    if not keys:
        return result, errors
    chunks = list(chunked(keys, chunk_size))
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = {ex.submit(get_ohlc, ",".join(c), token): c for c in chunks}
        for fut in concurrent.futures.as_completed(futs):
            try:
                d, err = fut.result()
                if d:
                    result.update(d)
                if err:
                    errors.append(err)
            except Exception as e:
                errors.append(str(e))
    return result, errors


def build_lookup(raw):
    m = {}
    for k, v in raw.items():
        m[k] = v
        if isinstance(v, dict) and v.get("instrument_token"):
            m[str(v["instrument_token"])] = v
        try:
            m[k.replace(":", "|").split("|")[-1]] = v
        except Exception:
            pass
    return m


def get_val(m, key):
    if not key:
        return None
    if key in m:
        return m[key]
    try:
        tok = key.replace(":", "|").split("|")[-1]
        return m.get(tok)
    except Exception:
        return None


def extract_ohlc(d):
    """Pull open/high/low/close out of an OHLC quote object."""
    if not d:
        return None, None, None, None
    src = d.get("ohlc") or d.get("live_ohlc") or d.get("prev_ohlc")
    if not src:
        return None, None, None, None
    o = src.get("open")
    h = src.get("high")
    l = src.get("low")
    c = src.get("close")
    if c is None:
        c = d.get("last_price")
    return o, h, l, c


# ------------------------------------------------------------
# Moving Average Trend Filter (checked on the underlying stock's
# own price series - i.e. the future/equity candles, NOT the option)
# Supports any timeframe: intraday minute candles (e.g. 5 minute) or daily.
# ------------------------------------------------------------
def get_historical_candles(instrument_key, token, unit, interval, from_date, to_date):
    """
    Returns ascending list of candles: [timestamp, open, high, low, close, volume, oi]
    unit: 'minutes' or 'days'. Covers completed days only (NOT today's live/forming candles).
    """
    url = f"https://api.upstox.com/v3/historical-candle/{instrument_key}/{unit}/{interval}/{to_date}/{from_date}"
    headers = {"Accept": "application/json", "Authorization": f"Bearer {token}"}
    try:
        r = requests.get(url, headers=headers, timeout=15)
        r.raise_for_status()
        data = r.json()
        if data.get("status") == "success":
            candles = data.get("data", {}).get("candles", [])
            return sorted(candles, key=lambda c: c[0]), None
        return [], f"API status: {data.get('status')}"
    except Exception as e:
        return [], str(e)


def get_intraday_candles(instrument_key, token, unit, interval):
    """Returns ascending list of TODAY's live/forming candles (only meaningful for unit='minutes')."""
    url = f"https://api.upstox.com/v3/historical-candle/intraday/{instrument_key}/{unit}/{interval}"
    headers = {"Accept": "application/json", "Authorization": f"Bearer {token}"}
    try:
        r = requests.get(url, headers=headers, timeout=15)
        r.raise_for_status()
        data = r.json()
        if data.get("status") == "success":
            candles = data.get("data", {}).get("candles", [])
            return sorted(candles, key=lambda c: c[0]), None
        return [], f"API status: {data.get('status')}"
    except Exception as e:
        return [], str(e)


def fetch_historical_series_batch(symbol_key_map, token, unit, interval, from_date, to_date, max_workers=8):
    """Historical (completed) candles only - safe to cache for the whole trading day."""
    closes_map = {}
    errors = []

    def _fetch_one(name, key):
        candles, err = get_historical_candles(key, token, unit, interval, from_date, to_date)
        closes = [c[4] for c in candles]
        return name, closes, err

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = {ex.submit(_fetch_one, name, key): name for name, key in symbol_key_map.items()}
        for fut in concurrent.futures.as_completed(futs):
            try:
                name, closes, err = fut.result()
                closes_map[name] = closes
                if err:
                    errors.append(f"{name}: {err}")
            except Exception as e:
                errors.append(str(e))
    return closes_map, errors


def fetch_intraday_series_batch(symbol_key_map, token, unit, interval, max_workers=8):
    """Today's live/forming candles - must be fetched fresh on every run, never cached."""
    closes_map = {}
    errors = []

    def _fetch_one(name, key):
        candles, err = get_intraday_candles(key, token, unit, interval)
        closes = [c[4] for c in candles]
        return name, closes, err

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = {ex.submit(_fetch_one, name, key): name for name, key in symbol_key_map.items()}
        for fut in concurrent.futures.as_completed(futs):
            try:
                name, closes, err = fut.result()
                closes_map[name] = closes
                if err:
                    errors.append(f"{name}: {err}")
            except Exception as e:
                errors.append(str(e))
    return closes_map, errors


def compute_ma_series(closes, period, ma_type):
    s = pd.Series(closes, dtype=float)
    if ma_type == "EMA":
        return s.ewm(span=period, adjust=False).mean()
    return s.rolling(window=period).mean()


def compute_ma_signal(closes, fast_period, slow_period, ma_type, lookback):
    """
    Returns dict with fast_val, slow_val, trend ('up'/'down'/'flat'),
    crossover ('bullish'/'bearish'/None within the lookback window),
    or None if there isn't enough price history yet.
    """
    if len(closes) < slow_period + 2:
        return None

    fast_ma = compute_ma_series(closes, fast_period, ma_type)
    slow_ma = compute_ma_series(closes, slow_period, ma_type)
    diff = (fast_ma - slow_ma).dropna()
    if diff.empty:
        return None

    diff_vals = diff.values
    latest_diff = diff_vals[-1]
    trend = "up" if latest_diff > 0 else ("down" if latest_diff < 0 else "flat")

    crossover = None
    lb = min(lookback, len(diff_vals) - 1)
    for i in range(len(diff_vals) - lb, len(diff_vals)):
        if i <= 0:
            continue
        prev_v, curr_v = diff_vals[i - 1], diff_vals[i]
        if prev_v <= 0 and curr_v > 0:
            crossover = "bullish"
        elif prev_v >= 0 and curr_v < 0:
            crossover = "bearish"

    return {
        "fast_val": round(float(fast_ma.iloc[-1]), 2),
        "slow_val": round(float(slow_ma.iloc[-1]), 2),
        "trend": trend,
        "crossover": crossover,
    }


# ------------------------------------------------------------
# Sidebar controls
# ------------------------------------------------------------
st.sidebar.markdown("---")
st.sidebar.header("Filter")
enable_filter = st.sidebar.checkbox(
    "Apply Strike Level Filter", value=True,
    help=(
        "CE Data: keep only if CE Open > CE High-Low Avg AND CE Open > CE-PE Close Avg.\n"
        "PE Data: keep only if PE Open > PE High-Low Avg AND PE Open > CE-PE Close Avg."
    )
)

st.sidebar.markdown("---")
st.sidebar.header("Moving Average Trend Filter (Underlying)")
enable_ma_filter = st.sidebar.checkbox(
    "Apply MA Crossover Filter", value=True,
    help="Checked on the underlying stock's own price series (not the option)."
)
ma_timeframe_label = st.sidebar.selectbox(
    "MA Timeframe",
    ["1 Minute", "3 Minute", "5 Minute", "15 Minute", "30 Minute", "1 Day"],
    index=2,  # default: 5 Minute
    help="Candle timeframe the Fast/Slow MA and crossover are calculated on."
)
TIMEFRAME_MAP = {
    "1 Minute":  ("minutes", 1),
    "3 Minute":  ("minutes", 3),
    "5 Minute":  ("minutes", 5),
    "15 Minute": ("minutes", 15),
    "30 Minute": ("minutes", 30),
    "1 Day":     ("days", 1),
}
ma_unit, ma_interval = TIMEFRAME_MAP[ma_timeframe_label]

ma_fast = st.sidebar.number_input("Fast MA Period", min_value=2, max_value=200, value=20, step=1)
ma_slow = st.sidebar.number_input("Slow MA Period", min_value=3, max_value=300, value=50, step=1)
ma_type = st.sidebar.radio("MA Type", ["SMA", "EMA"], index=0, horizontal=True)
ma_mode = st.sidebar.radio(
    "MA Condition",
    ["Recent Crossover", "Current Trend Only"],
    index=0,
    help=(
        "Recent Crossover: Fast MA must have crossed above/below Slow MA within the lookback window.\n"
        "Current Trend Only: Fast MA just needs to currently be above (CE) or below (PE) Slow MA, "
        "regardless of when the cross happened."
    )
)
ma_lookback = 3
if ma_mode == "Recent Crossover":
    ma_lookback = st.sidebar.number_input(
        "Crossover Lookback (candles)", min_value=1, max_value=30, value=3, step=1,
        help="How many of the most recent candles (on the selected MA Timeframe) to scan for a fresh crossover."
    )

st.sidebar.caption(
    "CE Data additionally requires the underlying to be Bullish (fast MA above/crossing above slow MA).\n"
    "PE Data additionally requires the underlying to be Bearish (fast MA below/crossing below slow MA).\n"
    f"Currently checking on the **{ma_timeframe_label}** timeframe."
)

st.sidebar.markdown("---")
run = st.sidebar.button("🔄 Run Scanner", type="primary")

if run:
    st.session_state.pop("scan_error", None)

    with st.spinner("Step 1/4: Fetching futures reference (open) prices..."):
        fut_keys = futures_df["instrument_key"].tolist()
        fut_raw, fut_errors = fetch_ohlc_batch(fut_keys, access_token)
        fut_map = build_lookup(fut_raw)

    if not fut_raw:
        st.error("No futures OHLC data came back from Upstox. Your token may be invalid/expired, or the market is closed with no prior data cached.")
        if fut_errors:
            with st.expander("API error details"):
                for e in fut_errors[:10]:
                    st.code(e)
        st.stop()

    atm_info = {}
    for _, frow in futures_df.iterrows():
        name = frow["name"]
        key = frow["instrument_key"]
        d = get_val(fut_map, key)
        ref_open, _, _, ref_close = extract_ohlc(d)
        if not ref_open or ref_open <= 0:
            continue

        opts = options_df[(options_df["name"] == name) & (options_df["expiry_date"] == frow["expiry_date"])]
        if opts.empty:
            continue

        strikes = sorted(opts["strike_price"].unique())
        atm_strike = min(strikes, key=lambda x: abs(x - ref_open))

        ce_row = opts[(opts["strike_price"] == atm_strike) & (opts["instrument_type"] == "CE")]
        pe_row = opts[(opts["strike_price"] == atm_strike) & (opts["instrument_type"] == "PE")]

        atm_info[name] = {
            "display": frow.get("asset_symbol") or frow.get("underlying_symbol") or name,
            "strike": atm_strike,
            "ce_key": ce_row.iloc[0]["instrument_key"] if not ce_row.empty else None,
            "pe_key": pe_row.iloc[0]["instrument_key"] if not pe_row.empty else None,
            "underlying_key": key,
            "underlying_today_close": ref_close if (ref_close and ref_close > 0) else ref_open,
        }

    if not atm_info:
        st.error("Could not determine ATM strikes for any stock. Check that the instrument file and futures data are current.")
        st.stop()

    # --- MA Trend Filter data: fetch price history for each underlying on the chosen timeframe ---
    ma_signals = {}
    ma_hist_errors = []
    if enable_ma_filter:
        hist_cache_key = f"price_series_{get_today_str()}_{ma_unit}_{ma_interval}"
        if hist_cache_key not in st.session_state:
            st.session_state[hist_cache_key] = {}
        hist_cache = st.session_state[hist_cache_key]

        symbols_needed = {name: info["underlying_key"] for name, info in atm_info.items() if name not in hist_cache}

        if symbols_needed:
            if ma_unit == "days":
                lookback_days = max(ma_slow * 3, 150)
            else:
                lookback_days = 10  # enough calendar days back to cover several trading sessions

            to_date = (get_ist_now().date() - datetime.timedelta(days=1)).strftime("%Y-%m-%d")
            from_date = (get_ist_now().date() - datetime.timedelta(days=lookback_days)).strftime("%Y-%m-%d")

            with st.spinner(f"Step 2/4: Fetching underlying {ma_timeframe_label} history for {len(symbols_needed)} stocks (MA filter)..."):
                fetched_closes, hist_errs = fetch_historical_series_batch(
                    symbols_needed, access_token, ma_unit, ma_interval, from_date, to_date
                )
                hist_cache.update(fetched_closes)
                ma_hist_errors.extend(hist_errs)

        # Today's live/forming candles must always be fetched fresh (never cached) so the
        # crossover check reflects the current 5-min (or chosen timeframe) bar.
        intraday_map = {}
        if ma_unit != "days":
            all_underlying_keys = {name: info["underlying_key"] for name, info in atm_info.items()}
            with st.spinner(f"Step 2b/4: Fetching today's live {ma_timeframe_label} candles..."):
                intraday_map, intra_errs = fetch_intraday_series_batch(
                    all_underlying_keys, access_token, ma_unit, ma_interval
                )
                ma_hist_errors.extend(intra_errs)

        for name, info in atm_info.items():
            past_closes = list(hist_cache.get(name, []))
            if ma_unit == "days":
                # daily timeframe: today's still-forming candle isn't in history yet, append it manually
                full_closes = past_closes + [info["underlying_today_close"]]
            else:
                # intraday timeframe: append today's freshly-fetched candles (incl. the live/forming one)
                full_closes = past_closes + list(intraday_map.get(name, []))
            sig = compute_ma_signal(full_closes, ma_fast, ma_slow, ma_type, ma_lookback)
            ma_signals[name] = sig

    all_opt_keys = []
    for v in atm_info.values():
        if v["ce_key"]:
            all_opt_keys.append(v["ce_key"])
        if v["pe_key"]:
            all_opt_keys.append(v["pe_key"])

    with st.spinner(f"Step 3/4: Fetching CE/PE OHLC for {len(all_opt_keys)} contracts..."):
        opt_raw, opt_errors = fetch_ohlc_batch(all_opt_keys, access_token)
        opt_map = build_lookup(opt_raw)

    if not opt_raw:
        st.error("No CE/PE OHLC data came back from Upstox for any option contract.")
        if opt_errors:
            with st.expander("API error details"):
                for e in opt_errors[:10]:
                    st.code(e)
        st.stop()

    with st.spinner("Step 4/4: Calculating averages, MA trend and filtering..."):
        rows = []
        skipped_missing_data = 0
        for name, info in atm_info.items():
            ce_d = get_val(opt_map, info["ce_key"])
            pe_d = get_val(opt_map, info["pe_key"])

            ce_o, ce_h, ce_l, ce_c = extract_ohlc(ce_d)
            pe_o, pe_h, pe_l, pe_c = extract_ohlc(pe_d)

            if None in (ce_o, ce_h, ce_l, ce_c, pe_o, pe_h, pe_l, pe_c):
                skipped_missing_data += 1
                continue

            ce_hl_avg = (ce_h + ce_l) / 2
            pe_hl_avg = (pe_h + pe_l) / 2
            cepe_close_avg = (ce_c + pe_c) / 2

            ce_avg_ok = ce_o > ce_hl_avg and ce_o > cepe_close_avg
            pe_avg_ok = pe_o > pe_hl_avg and pe_o > cepe_close_avg

            # --- MA Trend on the underlying ---
            sig = ma_signals.get(name) if enable_ma_filter else None
            if enable_ma_filter:
                if sig is None:
                    ma_state = "Insufficient Data"
                    ma_ok_ce = False
                    ma_ok_pe = False
                elif ma_mode == "Recent Crossover":
                    ma_ok_ce = sig["crossover"] == "bullish"
                    ma_ok_pe = sig["crossover"] == "bearish"
                    ma_state = (
                        "Bullish Cross" if sig["crossover"] == "bullish"
                        else "Bearish Cross" if sig["crossover"] == "bearish"
                        else f"No Cross ({'Up' if sig['trend']=='up' else 'Down' if sig['trend']=='down' else 'Flat'})"
                    )
                else:  # Current Trend Only
                    ma_ok_ce = sig["trend"] == "up"
                    ma_ok_pe = sig["trend"] == "down"
                    ma_state = "Uptrend" if sig["trend"] == "up" else "Downtrend" if sig["trend"] == "down" else "Flat"
            else:
                ma_state = "Filter Off"
                ma_ok_ce = True
                ma_ok_pe = True

            ce_signal = ce_avg_ok and ma_ok_ce
            pe_signal = pe_avg_ok and ma_ok_pe

            strike_disp = int(info["strike"]) if float(info["strike"]).is_integer() else info["strike"]

            rows.append({
                "Stock": info["display"],
                "Strike": strike_disp,
                "CE Open": round(ce_o, 2), "CE High": round(ce_h, 2), "CE Low": round(ce_l, 2), "CE Close": round(ce_c, 2),
                "CE HL Avg": round(ce_hl_avg, 2),
                "PE Open": round(pe_o, 2), "PE High": round(pe_h, 2), "PE Low": round(pe_l, 2), "PE Close": round(pe_c, 2),
                "PE HL Avg": round(pe_hl_avg, 2),
                "CE-PE Close Avg": round(cepe_close_avg, 2),
                "MA Trend": ma_state,
                f"Fast MA({ma_fast})": sig["fast_val"] if sig else None,
                f"Slow MA({ma_slow})": sig["slow_val"] if sig else None,
                "_CE_AvgOK": ce_avg_ok,
                "_PE_AvgOK": pe_avg_ok,
                "_CE_MAOK": ma_ok_ce,
                "_PE_MAOK": ma_ok_pe,
                "_CE_Signal": ce_signal,
                "_PE_Signal": pe_signal,
            })

    df = pd.DataFrame(rows)
    st.session_state["scan_result"] = df
    st.session_state["scan_meta"] = {
        "total_stocks": len(atm_info),
        "rows_built": len(rows),
        "skipped_missing_data": skipped_missing_data,
        "fut_errors": fut_errors,
        "opt_errors": opt_errors,
        "ma_hist_errors": ma_hist_errors,
        "time": get_ist_now().strftime("%H:%M:%S"),
    }

# ------------------------------------------------------------
# Display
# ------------------------------------------------------------
if "scan_result" in st.session_state:
    df = st.session_state["scan_result"]
    meta = st.session_state.get("scan_meta", {})

    st.caption(
        f"Last run: {meta.get('time', '-')} IST · "
        f"Stocks with ATM strike resolved: {meta.get('total_stocks', 0)} · "
        f"Rows with complete CE+PE OHLC: {meta.get('rows_built', 0)} · "
        f"Skipped (missing data): {meta.get('skipped_missing_data', 0)}"
    )

    if (meta.get("fut_errors") or meta.get("opt_errors") or meta.get("ma_hist_errors")):
        with st.expander("⚠️ API errors encountered during last run"):
            for e in (meta.get("fut_errors") or [])[:10]:
                st.code(f"[Futures] {e}")
            for e in (meta.get("opt_errors") or [])[:10]:
                st.code(f"[Options] {e}")
            for e in (meta.get("ma_hist_errors") or [])[:10]:
                st.code(f"[MA History] {e}")

    if df.empty:
        st.info("No rows were produced. Expand the error panel above, or click '🔄 Run Scanner' again.")
    else:
        ma_cols = ["MA Trend"] + [c for c in df.columns if c.startswith("Fast MA(") or c.startswith("Slow MA(")]
        ce_cols = ["Stock", "Strike", "CE Open", "CE High", "CE Low", "CE Close", "CE HL Avg", "CE-PE Close Avg"] + ma_cols
        pe_cols = ["Stock", "Strike", "PE Open", "PE High", "PE Low", "PE Close", "PE HL Avg", "CE-PE Close Avg"] + ma_cols

        ce_mask = pd.Series(True, index=df.index)
        pe_mask = pd.Series(True, index=df.index)
        if enable_filter:
            ce_mask &= df["_CE_AvgOK"]
            pe_mask &= df["_PE_AvgOK"]
        if enable_ma_filter:
            ce_mask &= df["_CE_MAOK"]
            pe_mask &= df["_PE_MAOK"]

        df_ce = df[ce_mask][ce_cols].copy()
        df_pe = df[pe_mask][pe_cols].copy()

        c1, c2 = st.columns(2)
        with c1:
            st.subheader(f"CE Data ({len(df_ce)})")
            st.dataframe(df_ce, use_container_width=True, hide_index=True)
        with c2:
            st.subheader(f"PE Data ({len(df_pe)})")
            st.dataframe(df_pe, use_container_width=True, hide_index=True)
else:
    st.info("Click '🔄 Run Scanner' in the sidebar to start.")
