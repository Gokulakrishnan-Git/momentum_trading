from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from io import StringIO
from pathlib import Path
import base64
import json
import os
import time
import uuid
from zoneinfo import ZoneInfo

import pandas as pd
import pandas_market_calendars as mcal
import requests
import streamlit as st
import yfinance as yf
import altair as alt
from forward_test import STATE_PATH as FORWARD_STATE_PATH, UNIVERSES as FORWARD_UNIVERSES, current_quotes, market_state

from strategy_engine import MarketRegime, REGIME_CONFIG, run_strategy_backtest
from sp500_history import membership_mask, prepare_sp500_history


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "market_data"
OUTPUT_DIR = ROOT / "backtest_output"
FORWARD_CONFIG_PATH = ROOT / "forward_test.json"
STARTUP_CHECK_PATH = ROOT / ".market_data_last_checked.json"
GITHUB_REPOSITORY = "Gokulakrishnan-Git/momentum_trading"
GITHUB_BRANCH = "main"
GITHUB_WORKFLOW = "us-forward-test.yml"
WARMUP_DAYS = 400
UNIVERSES = {
    "NIFTY500": {"label": "NIFTY 500", "market": "INDIA", "currency": "INR", "ticker": "^CRSLDX", "benchmark": "Nifty 500", "calendar": "NSE"},
    "SP500": {"label": "S&P 500", "market": "US", "currency": "USD", "ticker": "^GSPC", "benchmark": "S&P 500", "calendar": "NYSE"},
    "TOPIX500": {"label": "TOPIX 500", "market": "JAPAN", "currency": "JPY", "ticker": "1306.T", "benchmark": "TOPIX", "calendar": "JPX"},
}


def _read_csv(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, index_col=0, parse_dates=True)
    frame.index = pd.to_datetime(frame.index).tz_localize(None)
    return frame.sort_index()


def _write_merged(path: Path, fresh: pd.DataFrame) -> None:
    old = _read_csv(path) if path.exists() else pd.DataFrame()
    combined = pd.concat([old, fresh]).sort_index()
    combined = combined.loc[~combined.index.duplicated(keep="last")]
    temp = path.with_suffix(path.suffix + ".tmp")
    combined.to_csv(temp)
    os.replace(temp, path)


def _latest_saved(universe: str) -> pd.Timestamp | None:
    paths = [DATA_DIR / f"{universe}_{kind}.csv" for kind in ("open", "high", "low", "close", "index_close")]
    if not all(p.exists() for p in paths):
        return None
    latest = []
    for path in paths:
        frame = _read_csv(path)
        if not frame.empty:
            latest.append(frame.index.max())
    return min(latest) if len(latest) == len(paths) else None


def _last_market_check_date() -> date | None:
    try:
        value = json.loads(STARTUP_CHECK_PATH.read_text(encoding="utf-8"))
        return date.fromisoformat(value["checked_date"])
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
        return None


def _claim_market_data_check(today: date) -> bool:
    """Claim the once-daily update so reloads and parallel sessions don't repeat it."""
    lock_path = ROOT / f".market_data_check_{today.isoformat()}.lock"
    if _last_market_check_date() == today:
        return False
    try:
        with lock_path.open("x", encoding="utf-8") as lock:
            lock.write(today.isoformat())
    except FileExistsError:
        return False
    if _last_market_check_date() == today:
        lock_path.unlink(missing_ok=True)
        return False
    return True


def _finish_market_data_check(today: date) -> None:
    lock_path = ROOT / f".market_data_check_{today.isoformat()}.lock"
    temporary = STARTUP_CHECK_PATH.with_suffix(".tmp")
    temporary.write_text(json.dumps({"checked_date": today.isoformat()}), encoding="utf-8")
    os.replace(temporary, STARTUP_CHECK_PATH)
    lock_path.unlink(missing_ok=True)


def _last_market_session(universe: str, through: date) -> pd.Timestamp:
    """Return the last exchange session on or before a requested calendar date."""
    end = pd.Timestamp(through).normalize()
    schedule = mcal.get_calendar(UNIVERSES[universe]["calendar"]).schedule(
        start_date=(end - pd.Timedelta(days=45)).date(),
        end_date=end.date(),
    )
    if schedule.empty:
        return end
    session = pd.Timestamp(schedule.index[-1])
    if session.tz is not None:
        session = session.tz_localize(None)
    return session.normalize()


def update_universe(universe: str, through: date) -> tuple[str, bool]:
    """Incrementally extend saved adjusted OHLC and benchmark CSVs."""
    DATA_DIR.mkdir(exist_ok=True)
    names = ["open", "high", "low", "close", "index_close"]
    paths = {name: DATA_DIR / f"{universe}_{name}.csv" for name in names}
    cfg = UNIVERSES[universe]
    old_latest = _latest_saved(universe)
    if old_latest is None:
        return ("Required OHLC or benchmark CSV is missing; restore the notebook's initial download first.", False)

    expected_session = _last_market_session(universe, through)
    if old_latest.normalize() >= expected_session:
        return (f"Already current through {old_latest.date()} (latest required session: {expected_session.date()}).", True)

    tickers = _read_csv(paths["close"]).columns.astype(str).tolist()
    start = (old_latest + pd.Timedelta(days=1)).date().isoformat()
    end = (pd.Timestamp(through).normalize() + pd.Timedelta(days=1)).date().isoformat()  # yfinance end is exclusive
    try:
        bars = yf.download(
            tickers, start=start, end=end, auto_adjust=True,
            progress=False, group_by="column", threads=True,
        )
        if bars is not None and not bars.empty:
            for kind in ("Open", "High", "Low", "Close"):
                fresh = bars[kind]
                if isinstance(fresh, pd.Series):
                    fresh = fresh.to_frame(name=tickers[0])
                fresh.index = pd.to_datetime(fresh.index)
                if fresh.index.tz is not None:
                    fresh.index = fresh.index.tz_localize(None)
                fresh.index = fresh.index.normalize()
                _write_merged(paths[kind.lower()], fresh)

        index = yf.download(cfg["ticker"], start=start, end=end, auto_adjust=True, progress=False)
        if index is not None and not index.empty:
            close = index["Close"]
            if isinstance(close, pd.DataFrame):
                close = close.iloc[:, 0]
            close = close.dropna().astype(float)
            close.index = pd.to_datetime(close.index)
            if close.index.tz is not None:
                close.index = close.index.tz_localize(None)
            close.index = close.index.normalize()
            _write_merged(paths["index_close"], close.to_frame(name="Close"))

        latest = _latest_saved(universe)
        if latest is None:
            return ("Downloaded bars, but could not verify the saved files.", False)
        if latest.normalize() < expected_session:
            return (
                f"Yahoo Finance data is only saved through {latest.date()}, but the latest "
                f"required {cfg['label']} session is {expected_session.date()}. "
                "The update did not complete; check data-source availability and try again.",
                False,
            )
        return (f"Updated and verified through {latest.date()}.", True)
    except Exception as exc:
        return (f"Market data update failed: {exc}", False)


def load_universe(universe: str, start_date: date, end_date: date):
    requested_start = pd.Timestamp(start_date)
    requested_end = pd.Timestamp(end_date)
    warmup_start = requested_start - pd.Timedelta(days=WARMUP_DAYS)
    frames = {kind: _read_csv(DATA_DIR / f"{universe}_{kind}.csv") for kind in ("open", "high", "low", "close")}
    common_dates = frames["open"].index
    common_tickers = frames["open"].columns
    for frame in list(frames.values())[1:]:
        common_dates = common_dates.intersection(frame.index)
        common_tickers = common_tickers.intersection(frame.columns)
    common_dates = common_dates.sort_values()
    mask = (common_dates >= warmup_start) & (common_dates <= requested_end)
    dates = common_dates[mask]
    frames = {kind: frame.loc[dates, common_tickers] for kind, frame in frames.items()}
    if dates.empty:
        raise ValueError("No OHLC data is available in the requested date range and warm-up period.")
    benchmark_frame = _read_csv(DATA_DIR / f"{universe}_index_close.csv")
    benchmark_frame = benchmark_frame.loc[(benchmark_frame.index >= warmup_start) & (benchmark_frame.index <= requested_end)]
    benchmark = benchmark_frame.iloc[:, 0].dropna()
    if benchmark.empty:
        raise ValueError(f"No benchmark data is available for {UNIVERSES[universe]['label']} in the selected date range.")

    latest_available = min(pd.Timestamp(dates.max()).normalize(), pd.Timestamp(benchmark.index.max()).normalize())
    expected_session = _last_market_session(universe, end_date)
    if latest_available < expected_session:
        raise ValueError(
            f"{UNIVERSES[universe]['label']} saved OHLC/benchmark data only reaches "
            f"{latest_available.date()}, but the selected end date {requested_end.date()} "
            f"includes the market session {expected_session.date()}. The backtest stopped "
            "before the requested end date because those bars are missing. Refresh market data and run again."
        )
    return frames["open"], frames["open"], frames["high"], frames["low"], frames["close"], benchmark


def csv_bytes(frame: pd.DataFrame, index: bool = False) -> bytes:
    buffer = StringIO()
    frame.to_csv(buffer, index=index, encoding="utf-8-sig")
    return buffer.getvalue().encode("utf-8-sig")


def output_frames(result: dict, cfg: dict) -> dict[str, pd.DataFrame]:
    trades = result["trade_log"].copy()
    if not trades.empty and "Ticker" in trades:
        frequency = trades.groupby("Ticker").size().sort_values(ascending=False).head(5).rename("TradeFrequency").reset_index()
    else:
        frequency = pd.DataFrame(columns=["Ticker", "TradeFrequency"])
    strategy_curve = result["strategy_curve"].rename("PortfolioValue").to_frame()
    benchmark_curve = result["benchmark_curve"].rename(cfg["benchmark"]).to_frame()
    monthly = result["monthly_returns"].copy()
    # Match the notebook's *_backtest_results.csv (daily engine output).
    summary = result["results"].copy()
    regime = result["regime"]
    if regime is None:
        regime = pd.DataFrame()
    return {
        "Trade log": trades,
        "Top 5 trade frequency": frequency,
        "Strategy curve": strategy_curve,
        "Benchmark curve": benchmark_curve,
        "Monthly returns": monthly,
        "Backtest results": summary,
        "Regime": regime,
    }


def bull_regime_criteria_frame(regime: pd.DataFrame | None, start_date: date, end_date: date) -> pd.DataFrame:
    """Build per-session bull activation and deactivation diagnostics."""
    if regime is None or regime.empty:
        return pd.DataFrame()
    required = {"Smoothed_MACD", "Smoothed_RSI", "Raw_Bull", "Raw_Bear", "Regime"}
    if not required.issubset(regime.columns):
        return pd.DataFrame()

    data = regime.copy().sort_index()
    bull_signal = data["Raw_Bull"].fillna(False).astype(bool)
    bear_signal = data["Raw_Bear"].fillna(False).astype(bool)
    bull_streak = bull_signal.astype(int).groupby((~bull_signal).cumsum()).cumsum()
    bear_streak = bear_signal.astype(int).groupby((~bear_signal).cumsum()).cumsum()

    previous_regime = data["Regime"].shift(1)
    current_regime = data["Regime"]
    activated = current_regime.eq("Bull") & ~previous_regime.eq("Bull")
    deactivated = previous_regime.eq("Bull") & current_regime.notna() & current_regime.ne("Bull")

    event = pd.Series("Waiting for bull confirmation", index=data.index, dtype="object")
    event.loc[current_regime.eq("Bull")] = "Bull remains active"
    event.loc[activated] = "Bull activated"
    event.loc[deactivated] = "Bull deactivated"

    source_dates = pd.Series(data.index, index=data.index).shift(1)
    frame = pd.DataFrame({
        "Backtest session": data.index,
        "Benchmark data date": source_dates,
        "Smoothed normalized MACD": data["Smoothed_MACD"],
        "Bull MACD threshold": REGIME_CONFIG["bull_macd_threshold"],
        "Bull MACD criterion met": data["Smoothed_MACD"].ge(REGIME_CONFIG["bull_macd_threshold"]),
        "Smoothed RSI": data["Smoothed_RSI"],
        "Bull RSI threshold": REGIME_CONFIG["bull_rsi_threshold"],
        "Bull RSI criterion met": data["Smoothed_RSI"].ge(REGIME_CONFIG["bull_rsi_threshold"]),
        "Bull criteria met": bull_signal,
        "Consecutive bull-signal sessions": bull_streak,
        "Bull confirmation sessions required": REGIME_CONFIG["bull_confirmation_days"],
        "Bear MACD threshold": REGIME_CONFIG["bear_macd_threshold"],
        "Bear MACD criterion met": data["Smoothed_MACD"].le(REGIME_CONFIG["bear_macd_threshold"]),
        "Bear RSI threshold": REGIME_CONFIG["bear_rsi_threshold"],
        "Bear RSI criterion met": data["Smoothed_RSI"].le(REGIME_CONFIG["bear_rsi_threshold"]),
        "Bear criteria met": bear_signal,
        "Consecutive bear-signal sessions": bear_streak,
        "Bear confirmation sessions required": REGIME_CONFIG["bear_confirmation_days"],
        "Backtest regime": current_regime,
        "Bull regime event": event,
    }, index=data.index)

    start = pd.Timestamp(start_date).normalize()
    end = pd.Timestamp(end_date).normalize()
    frame = frame.loc[(frame.index.normalize() >= start) & (frame.index.normalize() <= end)].copy()
    frame.index.name = "Decision date"
    frame["Backtest session"] = pd.to_datetime(frame["Backtest session"]).dt.strftime("%Y-%m-%d")
    frame["Benchmark data date"] = pd.to_datetime(frame["Benchmark data date"]).dt.strftime("%Y-%m-%d")
    return frame.reset_index()


def fixed_chart(frame: pd.DataFrame, *, kind: str = "line", height: int = 300) -> None:
    """Render a static Vega-Lite chart without pan or zoom interactions."""
    chart_data = frame.copy()
    if len(chart_data) > 2500:
        stride = (len(chart_data) + 2499) // 2500
        chart_data = chart_data.iloc[::stride]
        if not chart_data.index[-1] == frame.index[-1]:
            chart_data = pd.concat([chart_data, frame.iloc[[-1]]])
    chart_data.index.name = chart_data.index.name or "Time"
    long_data = chart_data.reset_index().melt(
        id_vars=[chart_data.index.name], var_name="Series", value_name="Value"
    )
    time_field = chart_data.index.name
    mark = alt.Chart(long_data)
    if kind == "area":
        mark = mark.mark_area(opacity=0.55)
    else:
        mark = mark.mark_line()
    chart = mark.encode(
        x=alt.X(f"{time_field}:T", title=None),
        y=alt.Y("Value:Q", title=None),
        color=alt.Color("Series:N", title=None),
    ).properties(height=height)
    st.altair_chart(chart, use_container_width=True)


def read_forward_config() -> dict | None:
    if not FORWARD_CONFIG_PATH.exists():
        return None
    try:
        return json.loads(FORWARD_CONFIG_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def write_forward_config(config: dict) -> None:
    temporary = FORWARD_CONFIG_PATH.with_suffix(".tmp")
    temporary.write_text(json.dumps(config, indent=2), encoding="utf-8")
    os.replace(temporary, FORWARD_CONFIG_PATH)


def _github_write_token() -> str | None:
    """Read the write token from Streamlit secrets or a local environment variable."""
    try:
        token = st.secrets.get("GITHUB_TOKEN") or st.secrets.get("github", {}).get("token")
    except Exception:
        token = None
    return str(token).strip() if token else os.getenv("GITHUB_TOKEN", "").strip() or None


def publish_forward_config(config: dict, commit_message: str) -> tuple[bool, bool, str]:
    """Commit config through GitHub and dispatch one immediate paper-test run."""
    token = _github_write_token()
    if not token:
        return False, False, (
            "The test was not sent to GitHub. Add a GITHUB_TOKEN secret in Streamlit Cloud "
            "with Contents: read/write and Actions: write access, then try again."
        )

    headers = {
        "Accept": "application/vnd.github+json",
        "Authorization": f"Bearer {token}",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    contents_url = f"https://api.github.com/repos/{GITHUB_REPOSITORY}/contents/{FORWARD_CONFIG_PATH.name}"
    try:
        current = requests.get(contents_url, params={"ref": GITHUB_BRANCH}, headers=headers, timeout=20)
        if current.status_code not in (200, 404):
            detail = current.json().get("message", current.text[:250])
            return False, False, f"Could not read the GitHub config ({current.status_code}): {detail}"

        payload = {
            "message": commit_message,
            "content": base64.b64encode(json.dumps(config, indent=2).encode("utf-8")).decode("ascii"),
            "branch": GITHUB_BRANCH,
        }
        if current.status_code == 200:
            payload["sha"] = current.json()["sha"]
        saved = requests.put(contents_url, headers=headers, json=payload, timeout=20)
        if not saved.ok:
            detail = saved.json().get("message", saved.text[:250])
            return False, False, f"GitHub rejected the config update ({saved.status_code}): {detail}"
        write_forward_config(config)

        dispatch_url = (
            f"https://api.github.com/repos/{GITHUB_REPOSITORY}/actions/workflows/"
            f"{GITHUB_WORKFLOW}/dispatches"
        )
        try:
            dispatched = requests.post(
                dispatch_url, headers=headers, json={"ref": GITHUB_BRANCH}, timeout=20
            )
        except requests.RequestException as exc:
            return True, False, (
                "The test configuration reached GitHub, but the immediate Actions request did not "
                f"complete: {exc}. The scheduled five-minute workflow remains enabled."
            )
        if dispatched.status_code != 204:
            try:
                detail = dispatched.json().get("message", dispatched.text[:250])
            except ValueError:
                detail = dispatched.text[:250]
            return True, False, (
                "The test configuration reached GitHub, but the immediate Actions run could not be "
                f"started ({dispatched.status_code}): {detail}. Check that the token has Actions: write access."
            )
        return True, True, "Configuration published and an immediate GitHub Actions run was started."
    except requests.RequestException as exc:
        return False, False, f"Could not contact GitHub to publish the forward test: {exc}"


def read_forward_state() -> dict:
    """Read the latest state Actions committed; fall back to a local copy."""
    try:
        response = requests.get(
            f"https://raw.githubusercontent.com/Gokulakrishnan-Git/momentum_trading/main/forward_state.json?ts={int(time.time())}",
            timeout=4,
        )
        if response.ok:
            return response.json()
    except (requests.RequestException, json.JSONDecodeError):
        pass
    if FORWARD_STATE_PATH.exists():
        try:
            return json.loads(FORWARD_STATE_PATH.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            pass
    return {"tests": {}}


def refresh_forward_display(test: dict, test_state: dict) -> tuple[dict | None, str]:
    """Refresh the visible mark-to-market on each page render, without trading."""
    positions = test_state.get("positions", {})
    selected_tickers = test_state.get("selected_tickers", [])
    tracked_tickers = list(dict.fromkeys(list(positions) + list(selected_tickers)))
    snapshots = test_state.get("snapshots", [])
    persisted_latest = snapshots[-1] if snapshots else {}
    fallback = {ticker: float(value) for ticker, value in test_state.get("last_prices", {}).items()
                if value is not None}
    fallback.update({ticker: float(value) for ticker, value in persisted_latest.get("prices", {}).items()
                    if value is not None})
    benchmark_ticker = FORWARD_UNIVERSES.get(test.get("universe", "SP500"), {}).get("index", "^GSPC")
    persisted_benchmark_ticker = persisted_latest.get("benchmark_ticker", "^GSPC")
    if (persisted_latest.get("benchmark_value") is not None
            and persisted_benchmark_ticker == benchmark_ticker):
        fallback[benchmark_ticker] = float(persisted_latest["benchmark_value"])
    if not tracked_tickers:
        return persisted_latest or None, ""
    try:
        fetched, _, _ = current_quotes(tracked_tickers + [benchmark_ticker], fallback)
    except Exception as error:
        return persisted_latest or None, f"Live price refresh failed; showing the last saved snapshot ({error})."

    prices = {ticker: float(fetched[ticker]) for ticker in tracked_tickers if ticker in fetched}
    if not prices:
        return persisted_latest or None, "Yahoo Finance returned no newer prices; showing the last saved snapshot."
    cash = float(test_state.get("cash", test_state.get("initial_capital", 0.0)))
    initial = float(test_state.get("initial_capital", 0.0))
    value = cash + sum(float(position["shares"]) * prices.get(ticker, float(position["entry_price"]))
                       for ticker, position in positions.items())
    unrealized = sum((prices.get(ticker, float(position["entry_price"])) - float(position["entry_price"]))
                     * float(position["shares"]) for ticker, position in positions.items())
    universe = test.get("universe", "SP500")
    timezone_name = FORWARD_UNIVERSES.get(universe, {}).get("timezone", "UTC")
    checked_at = datetime.now(timezone.utc).astimezone(ZoneInfo(timezone_name)).isoformat(timespec="seconds")
    live_snapshot = {
        "timestamp": checked_at,
        "portfolio_value": value,
        "pnl": value - initial,
        "pnl_pct": value / initial - 1 if initial else 0.0,
        "cash": cash,
        "unrealized_pnl": unrealized,
        "realized_pnl": float(test_state.get("realized_pnl_cumulative", 0.0)),
        "holdings": len(positions),
        "prices": prices,
        "benchmark_ticker": benchmark_ticker,
        "benchmark_value": fetched.get(benchmark_ticker),
    }
    # This page-load mark is display-only. The scheduled GitHub Action remains
    # the writer of the durable portfolio state and trade history.
    test_state["snapshots"] = [*snapshots, live_snapshot]
    return live_snapshot, f"Latest available Yahoo Finance prices checked at {checked_at} (display refresh)."


def refresh_forward_regime_metrics(test: dict, test_state: dict, now: datetime) -> tuple[dict, str]:
    """Recalculate display-only regime diagnostics from the latest completed daily benchmark bars."""
    existing = test_state.get("regime_metrics") or {}
    if not test.get("parameters", {}).get("use_regime_filter", False):
        return existing, ""

    universe = test.get("universe", "SP500")
    cfg = FORWARD_UNIVERSES.get(universe)
    data_path = DATA_DIR / f"{universe}_index_close.csv"
    try:
        if not cfg or not data_path.exists():
            return existing, "Saved benchmark history is unavailable; showing the last saved regime diagnostics."
        saved = _read_csv(data_path)
        benchmark = saved.iloc[:, 0].astype(float) if not saved.empty else pd.Series(dtype=float)
        benchmark.index = pd.to_datetime(benchmark.index).tz_localize(None).normalize()

        # Pull the latest daily bars on every page render. This keeps the display
        # current even when the scheduled Actions runner has not run yet.
        bars = yf.download(
            cfg["index"], period="10d", interval="1d", auto_adjust=True,
            progress=False, threads=True,
        )
        if bars is not None and not bars.empty:
            close = bars["Close"]
            if isinstance(close, pd.DataFrame):
                close = close.iloc[:, 0]
            fresh = close.dropna().astype(float).copy()
            fresh.index = pd.to_datetime(fresh.index)
            if fresh.index.tz is not None:
                fresh.index = fresh.index.tz_localize(None)
            fresh.index = fresh.index.normalize()
            benchmark = pd.concat([benchmark, fresh]).sort_index()
            benchmark = benchmark.loc[~benchmark.index.duplicated(keep="last")]

        local_now = now.astimezone(ZoneInfo(cfg["timezone"]))
        today = pd.Timestamp(local_now.date())
        schedule = mcal.get_calendar(cfg["calendar"]).schedule(
            start_date=local_now.date(), end_date=local_now.date()
        )
        # During a trading session, only completed prior sessions may drive
        # the displayed regime. After the close, today's finalized close joins
        # the history. Weekends and exchange holidays naturally use the latest
        # two rows in the benchmark series (for example Thu/Fri).
        if not schedule.empty:
            close_at = pd.Timestamp(schedule.iloc[0]["market_close"]).to_pydatetime()
            close_at = close_at.astimezone(local_now.tzinfo)
            if local_now < close_at:
                benchmark = benchmark.loc[benchmark.index < today]
            else:
                benchmark = benchmark.loc[benchmark.index <= today]

        benchmark = benchmark.dropna().sort_index()
        if benchmark.empty:
            return existing, "No completed benchmark bars are available; showing the last saved regime diagnostics."

        regime_history = MarketRegime(**REGIME_CONFIG).detect(benchmark)
        if regime_history.empty:
            return existing, "Not enough benchmark history to calculate regime diagnostics."
        row = regime_history.iloc[-1]
        macd_threshold = float(REGIME_CONFIG["bull_macd_threshold"])
        rsi_threshold = float(REGIME_CONFIG["bull_rsi_threshold"])
        criteria_history = []
        for session_date, session in regime_history.iterrows():
            session_macd = session.get("Smoothed_MACD")
            session_rsi = session.get("Smoothed_RSI")
            raw_bull = session.get("Raw_Bull")
            raw_bear = session.get("Raw_Bear")
            confirmed = session.get("Regime")
            criteria_history.append({
                "date": pd.Timestamp(session_date).date().isoformat(),
                "smoothed_normalized_macd": float(session_macd) if pd.notna(session_macd) else None,
                "smoothed_rsi": float(session_rsi) if pd.notna(session_rsi) else None,
                "bull_criteria_met": bool(raw_bull) if pd.notna(raw_bull) else False,
                "bear_criteria_met": bool(raw_bear) if pd.notna(raw_bear) else False,
                "confirmed_regime": str(confirmed) if pd.notna(confirmed) else None,
            })

        recent_sessions = []
        for session_date, session in regime_history.tail(int(REGIME_CONFIG["bull_confirmation_days"])).iterrows():
            macd = session.get("Smoothed_MACD")
            rsi = session.get("Smoothed_RSI")
            macd = float(macd) if pd.notna(macd) else None
            rsi = float(rsi) if pd.notna(rsi) else None
            macd_passes = None if macd is None else macd >= macd_threshold
            rsi_passes = None if rsi is None else rsi >= rsi_threshold
            signal = None if macd_passes is None or rsi_passes is None else macd_passes and rsi_passes
            confirmed = session.get("Regime")
            recent_sessions.append({
                "date": pd.Timestamp(session_date).date().isoformat(),
                "smoothed_normalized_macd": macd,
                "smoothed_rsi": rsi,
                "macd_meets_bull": macd_passes,
                "rsi_meets_bull": rsi_passes,
                "bull_signal": signal,
                "confirmed_regime": str(confirmed) if pd.notna(confirmed) else None,
            })

        regime = row.get("Regime")
        macd = row.get("Smoothed_MACD")
        rsi = row.get("Smoothed_RSI")
        return {
            "enabled": True,
            "current_regime": str(regime) if pd.notna(regime) else None,
            "smoothed_normalized_macd": float(macd) if pd.notna(macd) else None,
            "smoothed_rsi": float(rsi) if pd.notna(rsi) else None,
            "data_date": pd.Timestamp(regime_history.index[-1]).date().isoformat(),
            "recent_sessions": recent_sessions,
            "criteria_history": criteria_history,
            "updated_at": now.astimezone(ZoneInfo(cfg["timezone"])).isoformat(timespec="seconds"),
        }, ""
    except Exception as error:
        return existing, f"Regime display refresh failed; showing the last saved diagnostics ({error})."


def forward_regime_criteria_frame(regime_metrics: dict, test: dict, test_state: dict) -> pd.DataFrame:
    """Build the dated bull activation and bear deactivation criteria for one forward test."""
    records = regime_metrics.get("criteria_history") or []
    if not records:
        return pd.DataFrame()

    frame = pd.DataFrame(records).sort_values("date").reset_index(drop=True)
    frame["date"] = pd.to_datetime(frame["date"])
    bull_signal = frame["bull_criteria_met"].fillna(False).astype(bool)
    bear_signal = frame["bear_criteria_met"].fillna(False).astype(bool)
    frame["Consecutive bull-signal sessions"] = bull_signal.astype(int).groupby((~bull_signal).cumsum()).cumsum()
    frame["Consecutive bear-signal sessions"] = bear_signal.astype(int).groupby((~bear_signal).cumsum()).cumsum()

    previous_regime = frame["confirmed_regime"].shift(1)
    current_regime = frame["confirmed_regime"]
    activated = current_regime.eq("Bull") & ~previous_regime.eq("Bull")
    deactivated = previous_regime.eq("Bull") & current_regime.notna() & current_regime.ne("Bull")
    frame["Bull regime event"] = "Waiting for bull confirmation"
    frame.loc[current_regime.eq("Bull"), "Bull regime event"] = "Bull remains active"
    frame.loc[activated, "Bull regime event"] = "Bull activated"
    frame.loc[deactivated, "Bull regime event"] = "Bull deactivated"

    started = test_state.get("started_at") or test.get("frozen_at")
    if started:
        start_date = pd.Timestamp(str(started).split("T")[0]).normalize()
        frame = frame.loc[frame["date"].dt.normalize() >= start_date].copy()

    frame.insert(0, "Regime data date", frame.pop("date").dt.strftime("%Y-%m-%d"))
    frame["Bull MACD threshold"] = REGIME_CONFIG["bull_macd_threshold"]
    frame["Bull MACD criterion met"] = pd.to_numeric(
        frame["smoothed_normalized_macd"], errors="coerce"
    ).ge(REGIME_CONFIG["bull_macd_threshold"])
    frame["Bull RSI threshold"] = REGIME_CONFIG["bull_rsi_threshold"]
    frame["Bull RSI criterion met"] = pd.to_numeric(
        frame["smoothed_rsi"], errors="coerce"
    ).ge(REGIME_CONFIG["bull_rsi_threshold"])
    frame["Bull confirmation sessions required"] = REGIME_CONFIG["bull_confirmation_days"]
    frame["Bear MACD threshold"] = REGIME_CONFIG["bear_macd_threshold"]
    frame["Bear MACD criterion met"] = pd.to_numeric(
        frame["smoothed_normalized_macd"], errors="coerce"
    ).le(REGIME_CONFIG["bear_macd_threshold"])
    frame["Bear RSI threshold"] = REGIME_CONFIG["bear_rsi_threshold"]
    frame["Bear RSI criterion met"] = pd.to_numeric(
        frame["smoothed_rsi"], errors="coerce"
    ).le(REGIME_CONFIG["bear_rsi_threshold"])
    frame["Bear confirmation sessions required"] = REGIME_CONFIG["bear_confirmation_days"]
    frame = frame.rename(columns={
        "smoothed_normalized_macd": "Smoothed normalized MACD",
        "smoothed_rsi": "Smoothed RSI",
        "bull_criteria_met": "Bull criteria met",
        "bear_criteria_met": "Bear criteria met",
        "confirmed_regime": "Current benchmark regime",
    })
    return frame[[
        "Regime data date",
        "Smoothed normalized MACD",
        "Bull MACD threshold",
        "Bull MACD criterion met",
        "Smoothed RSI",
        "Bull RSI threshold",
        "Bull RSI criterion met",
        "Bull criteria met",
        "Consecutive bull-signal sessions",
        "Bull confirmation sessions required",
        "Bear MACD threshold",
        "Bear MACD criterion met",
        "Bear RSI threshold",
        "Bear RSI criterion met",
        "Bear criteria met",
        "Consecutive bear-signal sessions",
        "Bear confirmation sessions required",
        "Current benchmark regime",
        "Bull regime event",
    ]].reset_index(drop=True)


st.set_page_config(page_title="Momentum strategy", page_icon="📈", layout="wide")
st.markdown("""
<style>
:root {
  --app-bg: #0b1220;
  --surface: #111c2d;
  --surface-raised: #172438;
  --border: rgba(148, 163, 184, .16);
  --muted: #91a2b8;
  --text: #e8eef7;
  --accent: #39c6a5;
  --accent-strong: #1ca889;
}
.stApp {
  background:
    radial-gradient(ellipse at 12% -12%, rgba(38, 105, 122, .23), transparent 40%),
    radial-gradient(ellipse at 92% 0%, rgba(52, 83, 148, .17), transparent 35%),
    var(--app-bg);
  color: var(--text);
}
.block-container { max-width: 1520px; padding: 1.5rem 2rem 3rem; }
.hero {
  position: relative; overflow: hidden; padding: 1.8rem 2rem;
  border: 1px solid rgba(118, 213, 196, .22); border-radius: 20px;
  background: linear-gradient(115deg, rgba(17, 43, 61, .97), rgba(19, 48, 63, .88) 58%, rgba(26, 57, 81, .92));
  box-shadow: 0 18px 50px rgba(0, 0, 0, .2); margin: .25rem 0 1.5rem;
}
.hero:after {
  content: ""; position: absolute; width: 240px; height: 240px; right: -65px; top: -130px;
  border: 1px solid rgba(91, 218, 185, .25); border-radius: 50%;
  box-shadow: 0 0 0 28px rgba(91, 218, 185, .04), 0 0 0 58px rgba(91, 218, 185, .035);
}
.hero h1 { margin: 0 0 .35rem; color: #f4fbff; font-size: clamp(1.8rem, 3vw, 2.5rem); letter-spacing: -.035em; }
.hero p { margin: 0; color: #b8cbd9; font-size: 1rem; }
h2, h3 { letter-spacing: -.02em; }
h2 { color: #edf5fb; }
h3 { color: #dce9f3; }
[data-testid="stTabs"] [data-baseweb="tab-list"] {
  gap: .45rem; border-bottom: 1px solid var(--border); padding: 0 .15rem;
}
[data-testid="stTabs"] [data-baseweb="tab"] {
  height: 3.15rem; padding: 0 1.2rem; border-radius: 11px 11px 0 0;
  color: var(--muted); font-weight: 650; transition: color .16s ease, background .16s ease;
}
[data-testid="stTabs"] [data-baseweb="tab"]:hover { color: var(--text); background: rgba(148, 163, 184, .07); }
[data-testid="stTabs"] [aria-selected="true"] { color: #73e0c3 !important; background: rgba(57, 198, 165, .09); }
[data-testid="stTabs"] [data-baseweb="tab-highlight"] { background: var(--accent) !important; height: 3px; }
[data-testid="stMetric"] {
  background: linear-gradient(145deg, rgba(23, 36, 56, .94), rgba(17, 28, 45, .9));
  border: 1px solid var(--border); border-radius: 15px; padding: 1rem 1.1rem;
  box-shadow: 0 8px 22px rgba(0, 0, 0, .12); min-height: 108px;
}
[data-testid="stMetricLabel"] { color: #9eafc3; font-size: .83rem; font-weight: 600; }
[data-testid="stMetricValue"], [data-testid="stMetricValue"] div {
  color: #eff7fb; white-space: normal !important; overflow: visible !important;
  text-overflow: clip !important; overflow-wrap: anywhere;
  font-size: clamp(1.25rem, 2.2vw, 1.85rem) !important; font-weight: 700;
}
[data-testid="stVerticalBlockBorderWrapper"] {
  border-color: var(--border) !important; border-radius: 16px !important;
  background: rgba(17, 28, 45, .58);
}
[data-testid="stTextInput"] input, [data-testid="stNumberInput"] input,
[data-testid="stDateInput"] input, [data-baseweb="select"] > div {
  border-radius: 10px !important; border-color: rgba(148, 163, 184, .22) !important;
  background: rgba(11, 18, 32, .62) !important;
}
[data-testid="stTextInput"] input:focus, [data-testid="stNumberInput"] input:focus,
[data-testid="stDateInput"] input:focus {
  border-color: rgba(57, 198, 165, .8) !important;
  box-shadow: 0 0 0 2px rgba(57, 198, 165, .14) !important;
}
[data-testid="stButton"] button, [data-testid="stDownloadButton"] button {
  border-radius: 10px; font-weight: 650; transition: transform .15s ease, filter .15s ease;
}
[data-testid="stButton"] button:hover, [data-testid="stDownloadButton"] button:hover {
  transform: translateY(-1px); filter: brightness(1.08);
}
[data-testid="stButton"] button[kind="primary"] {
  border: 1px solid rgba(95, 224, 193, .35);
  background: linear-gradient(110deg, #159b82, #22b99a);
  color: #f4fffc; box-shadow: 0 7px 18px rgba(21, 155, 130, .18);
}
[data-testid="stAlert"] { border-radius: 12px; }
[data-testid="stDataFrame"], [data-testid="stTable"] { border: 1px solid var(--border); border-radius: 12px; overflow: hidden; }
[data-testid="stExpander"] {
  border: 1px solid var(--border); border-radius: 12px; background: rgba(17, 28, 45, .45);
}
hr { border-color: var(--border); }
@media (max-width: 700px) {
  .block-container { padding: 1rem 1rem 2rem; }
  .hero { padding: 1.35rem 1.25rem; border-radius: 16px; }
  [data-testid="stTabs"] [data-baseweb="tab"] { padding: 0 .8rem; }
}
</style>
""", unsafe_allow_html=True)
st.markdown('<section class="hero"><h1>Momentum strategy</h1><p>Backtest and monitor frozen forward paper tests.</p></section>', unsafe_allow_html=True)

today = datetime.now(ZoneInfo("Asia/Kolkata")).date()
yesterday = today - timedelta(days=1)
if st.session_state.get("startup_update_date") != today:
    if _last_market_check_date() == today:
        messages = [(name, f"Daily OHLC check already completed for {today.isoformat()}.", True)
                    for name in UNIVERSES]
    elif _claim_market_data_check(today):
        messages = []
        try:
            with st.spinner(f"Checking market data through {yesterday}…"):
                for name in UNIVERSES:
                    msg, okay = update_universe(name, yesterday)
                    messages.append((name, msg, okay))
        finally:
            if messages and all(okay for _, _, okay in messages):
                _finish_market_data_check(today)
            else:
                (ROOT / f".market_data_check_{today.isoformat()}.lock").unlink(missing_ok=True)
    else:
        messages = [(name, "Today's market data check is already running in another session.", True)
                    for name in UNIVERSES]
    st.session_state.startup_update = messages
    st.session_state.startup_update_date = (
        today if messages and all(okay for _, _, okay in messages) else None
    )
for name, msg, okay in st.session_state.startup_update:
    (st.success if okay else st.warning)(f"{UNIVERSES[name]['label']}: {msg}")

backtest_tab, forward_tab = st.tabs(["Backtest", "Forward test"])

with backtest_tab:
    st.subheader("Backtest inputs")
    input_market, input_strategy, input_risk = st.columns(3)
    with input_market:
        universe = st.selectbox("Universe", list(UNIVERSES), format_func=lambda k: UNIVERSES[k]["label"])
        start = st.date_input("Start date", value=date(2024, 1, 1), min_value=date(2016, 1, 1), max_value=yesterday)
        end = st.date_input("End date", value=yesterday, min_value=date(2016, 1, 1), max_value=yesterday)
        use_historical_sp500 = st.toggle(
            "Use historical S&P 500 constituents", value=True, disabled=universe != "SP500",
            help="Includes former constituents in the backtest and downloads missing adjusted OHLC into a local cache when you run it.",
        )
    with input_strategy:
        use_regime = st.toggle("Use regime filter", value=True)
        allowed = st.multiselect("Allowed market regimes", ["Bull", "Bear"], default=["Bull"], disabled=not use_regime)
        frequency_choice = st.selectbox("Trade frequency", ["Monthly", "Every 2 weeks", "Weekly", "Every N trading days"])
        if frequency_choice == "Every N trading days":
            frequency = st.number_input("Trading days between rebalance", min_value=1, max_value=252, value=3)
        else:
            frequency = {"Monthly": "monthly", "Every 2 weeks": "2weeks", "Weekly": "weekly"}[frequency_choice]
        top_n = st.number_input("Number of holdings", min_value=1, max_value=100, value=5)
        allocation_labels = {
            "Equal weight": "equal_weight",
            "Score weighted (current default)": "score_weight",
            "Rank weighted": "rank_weight",
            "Inverse volatility (60-day)": "inverse_volatility",
        }
        allocation_label = st.selectbox(
            "Portfolio allocation", list(allocation_labels),
            index=list(allocation_labels).index("Score weighted (current default)"),
        )
        allocation_method = allocation_labels[allocation_label]
    with input_risk:
        fractional_shares = st.toggle(
            "Allow fractional US shares", value=True, disabled=universe != "SP500",
            help="When enabled, US target allocations can be held as fractional shares. Non-US backtests use whole shares.",
        )
        fractional_shares = bool(fractional_shares and universe == "SP500")
        use_stop = st.toggle("Use stop loss", value=False)
        stop_type = st.selectbox("Stop loss type", ["Fixed percent", "Trailing percent"], disabled=not use_stop)
        stop_pct = st.slider("Stop loss (%)", min_value=1, max_value=50, value=8, disabled=not use_stop) / 100
        use_charges = st.toggle("Include notebook fee model charges", value=True)
        capital = st.number_input("Initial capital", min_value=1, value=1_000_000, step=100_000)
    run = st.button("Run backtest", type="primary", use_container_width=True)
    st.caption("OHLC files are adjusted prices from Yahoo Finance. The app checks all saved universes once per day (IST) and appends any newer bars available through yesterday; reloading again that day skips the download check.")
    if run:
        if start > end:
            st.error("Start date must be on or before end date.")
        elif use_regime and not allowed:
            st.error("Choose at least one allowed regime, or turn off the regime filter.")
        else:
            cfg = UNIVERSES[universe]
            try:
                prices, open_prices, high_prices, low_prices, close_prices, benchmark_prices = load_universe(universe, start, end)
                historical_report = None
                point_in_time_membership = None
                if universe == "SP500" and use_historical_sp500:
                    progress = st.progress(0.0, text="Preparing historical S&P 500 constituent data…")

                    def update_history_progress(done, total, message):
                        progress.progress(done / total if total else 1.0, text=message)

                    cached_ohlc, historical_report = prepare_sp500_history(
                        start, end, warmup_days=WARMUP_DAYS,
                        progress_callback=update_history_progress,
                        existing_tickers=open_prices.columns,
                    )
                    for field, cached_frame in cached_ohlc.items():
                        if cached_frame.empty:
                            continue
                        if field == "open":
                            open_prices = open_prices.combine_first(cached_frame)
                            prices = open_prices
                        elif field == "high":
                            high_prices = high_prices.combine_first(cached_frame)
                        elif field == "low":
                            low_prices = low_prices.combine_first(cached_frame)
                        elif field == "close":
                            close_prices = close_prices.combine_first(cached_frame)
                    point_in_time_membership = membership_mask(open_prices.index, open_prices.columns)
                    progress.empty()
                    st.session_state.historical_sp500_report = historical_report
                    st.caption(
                        f"Historical S&P 500 data: {historical_report['available_symbols']} of "
                        f"{historical_report['requested_symbols']} constituents have cached OHLC; "
                        f"{historical_report['downloaded_symbols']} downloaded for this run."
                    )
                    if historical_report["unavailable_symbols"] or historical_report["failed_symbols"]:
                        missing_count = len(set(historical_report["unavailable_symbols"] + historical_report["failed_symbols"]))
                        st.warning(
                            f"Yahoo Finance did not provide complete OHLC for {missing_count} historical constituents. "
                            "Those symbols are excluded when their prices are missing; the local cache will be reused on later runs."
                        )
                else:
                    st.session_state.historical_sp500_report = None
                with st.spinner("Running backtest and building reports…"):
                    result = run_strategy_backtest(
                        universe_name=universe, prices=prices, open_prices=open_prices, high_prices=high_prices,
                        low_prices=low_prices, close_prices=close_prices, benchmark_ticker=cfg["ticker"],
                        benchmark_name=cfg["benchmark"], benchmark_prices=benchmark_prices,
                        regime_index_prices=benchmark_prices, backtest_start_date=start, backtest_end_date=end,
                        use_regime_filter=use_regime, allowed_regimes=tuple(allowed or ["Bull"]),
                        use_stop_loss=use_stop, stop_loss_type="fixed" if stop_type == "Fixed percent" else "trailing",
                        stop_loss_pct=stop_pct, rebalance_frequency=int(frequency) if isinstance(frequency, (int, float)) else frequency,
                        top_n=int(top_n), allocation_method=allocation_method,
                        fractional_shares=fractional_shares,
                        point_in_time_membership=point_in_time_membership,
                        use_charges=use_charges, market=cfg["market"], currency=cfg["currency"],
                        initial_capital=float(capital), show_plots=False, save_csv=True, output_dir=str(OUTPUT_DIR),
                    )
                st.session_state.last_report = (result, cfg, universe, start, end, allocation_label, fractional_shares)
            except Exception as exc:
                st.exception(exc)

    if "last_report" in st.session_state:
        saved_report = st.session_state.last_report
        if len(saved_report) == 6:
            result, cfg, report_universe, report_start, report_end, report_allocation = saved_report
            report_fractional_shares = False
        else:
            result, cfg, report_universe, report_start, report_end, report_allocation, report_fractional_shares = saved_report
        frames = output_frames(result, cfg)
        st.subheader(f"{cfg['label']} report · {report_start:%d %b %Y} – {report_end:%d %b %Y}")
        report_share_mode = "fractional shares" if report_fractional_shares else "whole shares"
        st.caption(f"Portfolio allocation: {report_allocation} · {report_share_mode}")
        bull_criteria = bull_regime_criteria_frame(
            result.get("regime"), report_start, report_end
        )
        if bull_criteria.empty:
            st.info("Run the backtest with the regime filter enabled to export per-date bull activation and deactivation criteria.")
        else:
            st.download_button(
                "Download bull regime criteria CSV",
                csv_bytes(bull_criteria),
                file_name=f"{report_universe}_bull_regime_criteria.csv",
                mime="text/csv",
                key="download_bull_regime_criteria",
                help="Includes prior-session smoothed indicators, bull and bear thresholds, consecutive signal counts, and regime transitions.",
            )
        if report_universe == "SP500":
            historical_report = st.session_state.get("historical_sp500_report")
            if historical_report:
                st.caption(
                    f"Point-in-time S&P 500 membership enabled · "
                    f"{historical_report['available_symbols']} constituent price histories available · "
                    f"local OHLC cache"
                )
        metrics = result["metrics"]
        metric_specs = [
            ("Strategy return", "total_return", "percent"), ("Benchmark return", "benchmark_total_return", "percent"),
            ("Strategy CAGR", "cagr", "percent"), ("Benchmark CAGR", "benchmark_cagr", "percent"),
            ("Volatility", "volatility", "percent"), ("Sharpe", "sharpe", "number"),
            ("Max drawdown", "max_drawdown", "percent"), ("Final value", "final_value", "money"),
        ]
        for offset in (0, 4):
            cols = st.columns(4)
            for col, (label, key, display) in zip(cols, metric_specs[offset:offset + 4]):
                value = metrics.get(key)
                if value is None or pd.isna(value):
                    rendered = "—"
                elif display == "percent":
                    rendered = f"{value:.2%}"
                elif display == "money":
                    rendered = f"{value:,.2f}"
                else:
                    rendered = f"{value:.2f}"
                col.metric(label, rendered)
        st.subheader("Equity curves")
        curve = pd.concat([frames["Strategy curve"], frames["Benchmark curve"]], axis=1).sort_index().dropna(how="all")
        fixed_chart(curve, height=360)
        left, right = st.columns(2)
        with left:
            st.subheader("Monthly return heatmap")
            monthly_strategy = result["strategy_monthly_returns"] * 100
            if not monthly_strategy.empty:
                heatmap_data = pd.DataFrame({"Year": monthly_strategy.index.year, "Month": monthly_strategy.index.strftime("%b"), "Return": monthly_strategy.values})
                month_order = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
                heatmap = heatmap_data.pivot(index="Year", columns="Month", values="Return").reindex(columns=month_order)
                st.dataframe(heatmap.style.background_gradient(cmap="RdYlGn", axis=None).format("{:.1f}%", na_rep=""), use_container_width=True)
            else:
                st.info("No monthly returns are available for this period.")
        with right:
            st.subheader("Portfolio drawdown")
            drawdown = result["drawdown"] * 100
            fixed_chart(drawdown.rename("Drawdown (%)").to_frame(), kind="area", height=240)
        tab_names = list(frames)
        tabs = st.tabs(tab_names)
        slug = {"Trade log": "trade_log", "Top 5 trade frequency": "top5_trade_frequency", "Strategy curve": "strategy_curve", "Benchmark curve": "benchmark_curve", "Monthly returns": "monthly_returns", "Backtest results": "backtest_results", "Regime": "regime"}
        for tab, name in zip(tabs, tab_names):
            with tab:
                frame = frames[name]
                st.dataframe(frame, use_container_width=True, height=420)
                st.download_button(f"Download {name} CSV", csv_bytes(frame, index=name in ("Strategy curve", "Benchmark curve", "Monthly returns", "Regime")), file_name=f"{report_universe}_{slug[name]}.csv", mime="text/csv", key=f"download_{slug[name]}")


@st.fragment(run_every="60s")
def render_forward_tab():
        st.subheader("Forward paper tests")
        st.write("Each frozen test uses the same momentum, MACD, RSI, eligibility, and score threshold as the backtest, plus its selected allocation method, regime filter, stop-loss rules, and fee model. Freezing requests an immediate Actions run; if the exchange is open, that run builds the first portfolio. The test then holds until the selected rebalance schedule. Orders remain simulated.")
        st.caption("GitHub Actions runs immediately when you freeze, pause, resume, or delete a test, and keeps its five-minute schedule for price checks. Each page load also checks Yahoo Finance and refreshes the displayed portfolio value and P&L without trading; that page-load quote is display-only until the next GitHub Action saves a snapshot.")
        notice = st.session_state.pop("forward_action_notice", None)
        if notice:
            getattr(st, notice[0])(notice[1])
        if not _github_write_token():
            st.warning("Hosted test controls need a GITHUB_TOKEN Streamlit secret with Contents read/write and Actions write permissions.")

        config = read_forward_config() or {}
        frozen_tests = config.get("tests", []) if isinstance(config.get("tests"), list) else []
        active_count = sum(test.get("status", "active") == "active" for test in frozen_tests)
        st.markdown("### Freeze a new test")
        with st.form("forward_setup"):
            f1, f2, f3 = st.columns(3)
            with f1:
                f_name = st.text_input("Test name", value=f"Forward test {len(frozen_tests) + 1}")
                f_universe = st.selectbox("Market universe", list(UNIVERSES), index=1,
                                          format_func=lambda key: UNIVERSES[key]["label"])
                f_capital = st.number_input("Starting capital", min_value=1, value=1_000_000, step=100_000)
                f_fractional_shares = st.toggle(
                    "Allow fractional US shares", value=True,
                    disabled=f_universe != "SP500", key="forward_fractional_shares",
                    help="When enabled, dollar allocations are converted to fractional share quantities. Other markets use whole shares.",
                )
                f_fractional_shares = bool(f_fractional_shares and f_universe == "SP500")
                f_allocation_label = st.selectbox(
                    "Portfolio allocation", list(allocation_labels),
                    index=list(allocation_labels).index("Score weighted (current default)"),
                    key="forward_allocation",
                )
                f_allocation_method = allocation_labels[f_allocation_label]
            with f2:
                f_top_n = st.number_input("Number of holdings", min_value=1, max_value=100, value=5)
                f_frequency_label = st.selectbox("Rebalance frequency", ["Monthly", "Every 2 weeks", "Weekly", "Every N trading days"])
                f_frequency_days = st.number_input("Trading days between rebalances", min_value=1, max_value=252, value=3)
                st.caption("Used when rebalance frequency is Every N trading days.")
            with f3:
                f_use_regime = st.toggle("Use market regime filter", value=True)
                f_allowed = st.multiselect("Allowed regimes", ["Bull", "Bear"], default=["Bull"], disabled=not f_use_regime)
                f_use_stop = st.toggle("Use stop loss", value=False)
                f_stop_type = st.selectbox("Stop type", ["Fixed percent", "Trailing percent"], disabled=not f_use_stop)
                f_stop_pct = st.slider("Stop distance (%)", min_value=1, max_value=50, value=8) / 100
                st.caption("Used when stop loss is enabled.")
            f4, f5 = st.columns(2)
            with f4:
                f_charges = st.toggle("Include backtest fee model", value=True)
            with f5:
                f_latency = st.number_input("Simulated order latency (seconds)", min_value=0.0, max_value=10.0, value=1.0, step=0.25)
                f_slippage = st.number_input("Adverse slippage (basis points)", min_value=0.0, max_value=100.0, value=5.0, step=1.0)
            freeze = st.form_submit_button("Freeze and start test", type="primary")

        if freeze:
            if not f_name.strip():
                st.error("Enter a name for this forward test.")
            elif f_use_regime and not f_allowed:
                st.error("Choose at least one allowed regime, or turn off the regime filter.")
            else:
                frequency = int(f_frequency_days) if f_frequency_label == "Every N trading days" else {
                    "Monthly": "monthly", "Every 2 weeks": "2weeks", "Weekly": "weekly"
                }[f_frequency_label]
                new_test = {
                    "id": uuid.uuid4().hex[:12], "name": f_name.strip(), "universe": f_universe,
                    "status": "active", "frozen_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "parameters": {
                        "top_n": int(f_top_n), "rebalance_frequency": frequency,
                        "allocation_method": f_allocation_method,
                        "fractional_shares": f_fractional_shares,
                        "use_regime_filter": f_use_regime, "allowed_regimes": f_allowed or ["Bull"],
                        "use_stop_loss": f_use_stop,
                        "stop_loss_type": "fixed" if f_stop_type == "Fixed percent" else "trailing",
                        "stop_loss_pct": float(f_stop_pct), "use_charges": f_charges,
                        "initial_capital": float(f_capital),
                        "simulated_latency_seconds": float(f_latency),
                        "simulated_slippage_bps": float(f_slippage),
                    },
                }
                updated_config = {"schema_version": 2, "tests": [*frozen_tests, new_test]}
                published, started, publish_message = publish_forward_config(
                    updated_config, f"Freeze forward test: {new_test['name']}"
                )
                if published:
                    frozen_tests.append(new_test)
                    active_count += 1
                (st.success if started else st.warning if published else st.error)(publish_message)

        forward_state = read_forward_state()
        states_by_id = forward_state.get("tests", {})
        st.markdown(f"### Frozen tests · {active_count} active")
        st.components.v1.html("""
        <div id="actions-countdown" style="font: 15px sans-serif; color: #c8d1dc; padding: 5px 0"></div>
        <script>
          (() => {
            const output = document.getElementById("actions-countdown");
            const timeFormatter = new Intl.DateTimeFormat("en-IN", {
              timeZone: "Asia/Kolkata", hour: "2-digit", minute: "2-digit", hour12: false
            });
            function nextScheduledRun(after) {
              const candidate = new Date(after);
              candidate.setUTCSeconds(0, 0);
              candidate.setUTCMinutes(candidate.getUTCMinutes() - candidate.getUTCMinutes() % 5);
              if (candidate.getTime() <= after.getTime()) candidate.setUTCMinutes(candidate.getUTCMinutes() + 5);
              for (let i = 0; i < 5000; i++) {
                const day = candidate.getUTCDay();
                const hour = candidate.getUTCHours();
                if (day >= 1 && day <= 5 && ((hour >= 0 && hour <= 10) || (hour >= 13 && hour <= 21))) {
                  return candidate;
                }
                candidate.setUTCMinutes(candidate.getUTCMinutes() + 5);
              }
              return candidate;
            }
            let target = nextScheduledRun(new Date());
            function render() {
              let remaining = target.getTime() - Date.now();
              if (remaining <= 0) {
                target = nextScheduledRun(new Date());
                remaining = target.getTime() - Date.now();
              }
              const totalSeconds = Math.max(0, Math.floor(remaining / 1000));
              const minutes = Math.floor(totalSeconds / 60);
              const seconds = String(totalSeconds % 60).padStart(2, "0");
              output.textContent = `Next GitHub Actions check scheduled in ${minutes}m ${seconds}s · ${timeFormatter.format(target)} IST`;
            }
            render();
            setInterval(render, 1000);
          })();
        </script>
        """, height=38, scrolling=False)
        st.caption("The countdown shows the next five-minute scheduled slot in the workflow's UTC schedule, displayed in IST. GitHub may start a scheduled run late.")
        if not frozen_tests:
            st.caption("No forward tests are frozen yet. Freezing a test publishes it to GitHub Actions; you can create additional tests with different parameters at any time.")
        for test in frozen_tests:
            with st.container(border=True):
                test_id = test.get("id", "unknown")
                params = test.get("parameters", {})
                test_state = states_by_id.get(test_id, {})
                latest, price_refresh_message = refresh_forward_display(test, test_state)
                if latest is None:
                    latest = (test_state.get("snapshots") or [{}])[-1]
                currency = UNIVERSES.get(test.get("universe"), {}).get("currency", "USD")
                status = test.get("status", "active")
                name_col, name_action_col = st.columns([4, 1])
                with name_col:
                    edited_name = st.text_input(
                        "Forward test name", value=test.get("name", test_id),
                        key=f"edit_forward_name_{test_id}",
                    )
                with name_action_col:
                    st.markdown(f"**{test.get('universe', '')} · {status.title()}**")
                    if st.button("Save name", key=f"save_forward_name_{test_id}"):
                        if not edited_name.strip():
                            st.error("Forward test name cannot be empty.")
                        else:
                            renamed_tests = [
                                {**item, "name": edited_name.strip()} if item.get("id") == test_id else item
                                for item in frozen_tests
                            ]
                            published, started, message = publish_forward_config(
                                {"schema_version": 2, "tests": renamed_tests},
                                f"Rename forward test: {edited_name.strip()}",
                            )
                            if published:
                                st.session_state["forward_action_notice"] = (
                                    "success" if started else "warning", message
                                )
                                st.rerun()
                            else:
                                st.error(message)
                pause_col, delete_col = st.columns([1, 1])
                with pause_col:
                    if st.button("Pause test" if status == "active" else "Resume test", key=f"toggle_test_{test_id}"):
                        updated_tests = [
                            {**item, "status": ("paused" if status == "active" else "active")}
                            if item.get("id") == test_id else item
                            for item in frozen_tests
                        ]
                        published, started, message = publish_forward_config(
                            {"schema_version": 2, "tests": updated_tests},
                            f"{'Pause' if status == 'active' else 'Resume'} forward test: {test.get('name', test_id)}",
                        )
                        if published:
                            st.session_state["forward_action_notice"] = (
                                "success" if started else "warning", message
                            )
                            st.rerun()
                        else:
                            st.error(message)
                with delete_col:
                    if st.button("Delete test", key=f"delete_test_{test_id}"):
                        st.session_state["confirm_delete_forward_test"] = test_id
                        st.rerun()
                if st.session_state.get("confirm_delete_forward_test") == test_id:
                    with st.container(border=True):
                        st.warning("are you sure to delete the forward tests?")
                        yes_col, no_col = st.columns(2)
                        with yes_col:
                            if st.button("Yes", key=f"confirm_delete_yes_{test_id}", type="primary"):
                                updated_tests = [item for item in frozen_tests if item.get("id") != test_id]
                                published, started, message = publish_forward_config(
                                    {"schema_version": 2, "tests": updated_tests},
                                    f"Delete forward test: {test.get('name', test_id)}",
                                )
                                if published:
                                    st.session_state.pop("confirm_delete_forward_test", None)
                                if published:
                                    st.session_state["forward_action_notice"] = (
                                        "success" if started else "warning", message
                                    )
                                    st.rerun()
                                else:
                                    st.error(message)
                        with no_col:
                            if st.button("No", key=f"confirm_delete_no_{test_id}"):
                                st.session_state.pop("confirm_delete_forward_test", None)
                                st.rerun()
                open_now, market_message = market_state(datetime.now(timezone.utc), test.get("universe", "SP500"))
                (st.success if open_now else st.info)(market_message)
                regime_metrics, regime_refresh_message = refresh_forward_regime_metrics(
                    test, test_state, datetime.now(timezone.utc)
                )
                if regime_refresh_message:
                    st.caption(regime_refresh_message)
                if params.get("use_regime_filter", False):
                    regime_label = regime_metrics.get("current_regime") or "Awaiting confirmation"
                    macd_value = regime_metrics.get("smoothed_normalized_macd")
                    rsi_value = regime_metrics.get("smoothed_rsi")
                    macd_display = f"{float(macd_value) * 100:.3f}%" if macd_value is not None else "Unavailable"
                    rsi_display = f"{float(rsi_value):.2f}" if rsi_value is not None else "Unavailable"
                    regime_col, macd_col, rsi_col = st.columns(3)
                    regime_col.metric("Current benchmark regime", regime_label)
                    macd_col.metric("Smoothed normalized MACD", macd_display)
                    rsi_col.metric("Smoothed RSI", rsi_display)
                    bull_macd = float(REGIME_CONFIG["bull_macd_threshold"]) * 100
                    bear_macd = float(REGIME_CONFIG["bear_macd_threshold"]) * 100
                    bull_rsi = float(REGIME_CONFIG["bull_rsi_threshold"])
                    bear_rsi = float(REGIME_CONFIG["bear_rsi_threshold"])
                    bull_days = int(REGIME_CONFIG["bull_confirmation_days"])
                    bear_days = int(REGIME_CONFIG["bear_confirmation_days"])
                    st.caption(
                        f"Bull: MACD ≥ {bull_macd:.2f}% and RSI ≥ {bull_rsi:.0f} for {bull_days} consecutive sessions. "
                        f"Bear: MACD ≤ {bear_macd:.2f}% and RSI ≤ {bear_rsi:.0f} for {bear_days} consecutive sessions. "
                        "Intermediate signals keep the prior regime; indicators use the benchmark index."
                    )
                    recent_sessions = regime_metrics.get("recent_sessions", [])
                    if recent_sessions:
                        recent_rows = [{
                            "Session": row.get("date"),
                            "Smoothed MACD (%)": (float(row["smoothed_normalized_macd"]) * 100
                                                   if row.get("smoothed_normalized_macd") is not None else None),
                            f"MACD ≥ {bull_macd:.2f}%": row.get("macd_meets_bull"),
                            "Smoothed RSI": row.get("smoothed_rsi"),
                            f"RSI ≥ {bull_rsi:.0f}": row.get("rsi_meets_bull"),
                            "Bull signal": row.get("bull_signal"),
                            "Confirmed regime": row.get("confirmed_regime") or "Unconfirmed",
                        } for row in recent_sessions]
                        st.dataframe(pd.DataFrame(recent_rows), use_container_width=True, hide_index=True)
                    else:
                        st.caption("The two-session regime history will appear after the next forward-test update.")
                    if regime_metrics.get("data_date"):
                        updated_at = regime_metrics.get("updated_at")
                        update_note = f" · calculated {updated_at}" if updated_at else ""
                        st.caption(f"Regime inputs through {regime_metrics['data_date']}{update_note}.")
                    regime_criteria_csv = forward_regime_criteria_frame(
                        regime_metrics, test, test_state
                    )
                    if not regime_criteria_csv.empty:
                        st.download_button(
                            "Download regime criteria CSV",
                            csv_bytes(regime_criteria_csv),
                            file_name=f"{test_id}_regime_criteria.csv",
                            mime="text/csv",
                            key=f"download_forward_regime_criteria_{test_id}",
                            help="Daily benchmark indicator thresholds, consecutive confirmation counts, and bull activation/deactivation events for this test.",
                        )
                    allowed_regimes = params.get("allowed_regimes", [])
                    current_regime = regime_metrics.get("current_regime")
                    if (allowed_regimes and test_state.get("selected_tickers")
                            and not test_state.get("positions")):
                        if current_regime in allowed_regimes:
                            st.info(
                                f"{current_regime} regime confirmed. This flat test will enter at the next eligible "
                                "forward-test run using that session's opening prices."
                            )
                        else:
                            st.info(
                                f"Waiting for an allowed regime ({', '.join(allowed_regimes)}). "
                                f"Current benchmark regime: {current_regime or 'not confirmed yet'}; the test stays in cash."
                            )
                if price_refresh_message:
                    st.caption(price_refresh_message)
                allocation_display = next((label for label, method in allocation_labels.items()
                                           if method == params.get("allocation_method", "score_weight")),
                                          "Score weighted (current default)")
                share_mode = ("fractional shares" if params.get("fractional_shares", False)
                              and test.get("universe") == "SP500" else "whole shares")
                st.caption(f"{params.get('top_n', 5)} holdings · {allocation_display} · {share_mode} · {params.get('rebalance_frequency', 'monthly')} rebalance · Frozen {test.get('frozen_at', 'unknown')}")
                frequency = params.get("rebalance_frequency", "monthly")
                if isinstance(frequency, int):
                    frequency_display = f"Every {frequency} trading days"
                else:
                    frequency_display = {"monthly": "Monthly", "2weeks": "Every 2 weeks", "weekly": "Weekly"}.get(
                        str(frequency), str(frequency)
                    )
                allowed_regimes = ", ".join(params.get("allowed_regimes", [])) or "None selected"
                stop_type_display = {"fixed": "Fixed percent", "trailing": "Trailing percent"}.get(
                    params.get("stop_loss_type", "fixed"), str(params.get("stop_loss_type", "fixed"))
                )
                stop_display = (
                    f"Enabled · {stop_type_display} · {float(params.get('stop_loss_pct', 0.08)):.0%}"
                    if params.get("use_stop_loss", False)
                    else f"Disabled · configured {stop_type_display} at {float(params.get('stop_loss_pct', 0.08)):.0%}"
                )
                regime_display = (
                    f"Enabled · {allowed_regimes}"
                    if params.get("use_regime_filter", False)
                    else f"Disabled · configured regimes: {allowed_regimes}"
                )
                with st.expander("Frozen parameters", expanded=False):
                    frozen_parameters = [
                        ("Starting capital", f"{currency} {float(params.get('initial_capital', 0)):,.2f}"),
                        ("Number of holdings", str(params.get("top_n", 5))),
                        ("Portfolio allocation", allocation_display),
                        ("Share mode", share_mode),
                        ("Rebalance frequency", frequency_display),
                        ("Market regime filter", regime_display),
                        ("Stop loss", stop_display),
                        ("Backtest fee model", "Included" if params.get("use_charges", True) else "Excluded"),
                        ("Simulated order latency", f"{float(params.get('simulated_latency_seconds', 0)):.2f} seconds"),
                        ("Adverse slippage", f"{float(params.get('simulated_slippage_bps', 0)):.2f} bps"),
                    ]
                    left, right = st.columns(2)
                    for index, (label, value) in enumerate(frozen_parameters):
                        column = left if index % 2 == 0 else right
                        column.markdown(f"**{label}:** {value}")
                if latest:
                    c1, c2, c3 = st.columns(3)
                    c1.metric("Portfolio value", f"{currency} {float(latest.get('portfolio_value', 0)):,.2f}")
                    c2.metric("Total P&L", f"{currency} {float(latest.get('pnl', 0)):,.2f}", f"{float(latest.get('pnl_pct', 0)):.2%}")
                    c3.metric("Unrealized P&L", f"{currency} {float(latest.get('unrealized_pnl', 0)):,.2f}")
                    c4, c5, c6 = st.columns(3)
                    c4.metric("Realized P&L", f"{currency} {float(latest.get('realized_pnl', 0)):,.2f}")
                    c5.metric("Cash", f"{currency} {float(latest.get('cash', 0)):,.2f}")
                    c6.metric("Holdings", int(latest.get("holdings", 0)))
                    snapshots = test_state.get("snapshots", [])
                    st.metric("Next rebalance date", test_state.get("next_rebalance_date") or "Pending")
                    initial_capital = float(params.get("initial_capital", 0))
                    benchmark_ticker = FORWARD_UNIVERSES.get(test.get("universe", "SP500"), {}).get("index", "^GSPC")
                    benchmark_name = UNIVERSES.get(test.get("universe", "SP500"), {}).get("benchmark", "Benchmark")
                    benchmark_return_label = f"{benchmark_name} return (%)"
                    curve_rows = [{
                        "Time": pd.to_datetime(row["timestamp"], utc=True).tz_convert("Asia/Kolkata"),
                        "Portfolio value": float(row["portfolio_value"]),
                        "Portfolio P&L": float(row["portfolio_value"]) - initial_capital,
                        "Portfolio return (%)": 100 * (float(row["portfolio_value"]) / initial_capital - 1),
                        "Benchmark value": (row.get("benchmark_value")
                                             if row.get("benchmark_ticker", "^GSPC") == benchmark_ticker else None),
                    } for row in snapshots if row.get("timestamp") and initial_capital > 0]
                    if curve_rows:
                        curve = pd.DataFrame(curve_rows).set_index("Time")
                        benchmark_values = pd.to_numeric(curve["Benchmark value"], errors="coerce").dropna()
                        if not benchmark_values.empty and float(benchmark_values.iloc[0]) > 0:
                            curve[benchmark_return_label] = 100 * (
                                pd.to_numeric(curve["Benchmark value"], errors="coerce")
                                / float(benchmark_values.iloc[0]) - 1
                            )
                        curve = curve.drop(columns=["Benchmark value", "Portfolio value"])
                        st.subheader("Portfolio P&L")
                        st.caption(f"Cumulative paper P&L from the frozen starting capital, in {currency}.")
                        fixed_chart(curve[["Portfolio P&L"]], kind="area", height=220)
                        st.subheader(f"Portfolio return vs {benchmark_name}")
                        return_series = ["Portfolio return (%)"]
                        if benchmark_return_label in curve:
                            return_series.append(benchmark_return_label)
                        fixed_chart(curve[return_series], height=260)
                        st.caption(f"Returns are percentages from the starting capital / first {benchmark_name} reading. The Total P&L metric above shows both the currency amount and percentage.")
                    selected_tickers = test_state.get("selected_tickers") or list(test_state.get("positions", {}))
                    if selected_tickers:
                        st.markdown(f"**Top {len(selected_tickers)} selected** · {test_state.get('selected_at', 'selection date pending')}")
                        positions = test_state.get("positions", {})
                        last_prices = latest.get("prices", {})
                        selected_rows = [{
                            "Rank": rank, "Ticker": ticker,
                            "Shares held": positions.get(ticker, {}).get("shares", 0),
                            "Latest price": last_prices.get(ticker),
                        } for rank, ticker in enumerate(selected_tickers, 1)]
                        st.dataframe(
                            pd.DataFrame(selected_rows), use_container_width=True, hide_index=True,
                            column_config={"Shares held": st.column_config.NumberColumn("Shares held", format="%.6f")},
                        )
                    st.caption(f"Last update: {test_state.get('last_updated_at', 'pending')}")
                    if test_state.get("trades"):
                        with st.expander(f"Recent simulated trades · {len(test_state['trades'])} total"):
                            st.dataframe(pd.DataFrame(test_state["trades"][-20:]), use_container_width=True, hide_index=True)
                else:
                    st.info("Waiting for the next market-open Actions run to build the first portfolio.")


with forward_tab:
    render_forward_tab()
