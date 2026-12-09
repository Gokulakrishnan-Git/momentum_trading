"""Refresh and verify saved adjusted OHLC and benchmark data for each universe."""
from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pandas_market_calendars as mcal
import yfinance as yf


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "market_data"
UNIVERSES = {
    "NIFTY500": {"label": "NIFTY 500", "ticker": "^CRSLDX", "calendar": "NSE"},
    "SP500": {"label": "S&P 500", "ticker": "^GSPC", "calendar": "NYSE"},
    "TOPIX500": {"label": "TOPIX 500", "ticker": "1306.T", "calendar": "JPX"},
}


def read_csv(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, index_col=0, parse_dates=True)
    frame.index = pd.to_datetime(frame.index)
    if frame.index.tz is not None:
        frame.index = frame.index.tz_localize(None)
    return frame.sort_index()


def write_merged(path: Path, fresh: pd.DataFrame) -> None:
    old = read_csv(path) if path.exists() else pd.DataFrame()
    combined = pd.concat([old, fresh]).sort_index()
    combined = combined.loc[~combined.index.duplicated(keep="last")]
    temp = path.with_suffix(path.suffix + ".tmp")
    combined.to_csv(temp)
    temp.replace(path)


def latest_saved(universe: str) -> pd.Timestamp:
    paths = [DATA_DIR / f"{universe}_{kind}.csv" for kind in ("open", "high", "low", "close", "index_close")]
    missing = [path.name for path in paths if not path.exists()]
    if missing:
        raise RuntimeError(f"{universe}: required saved files are missing: {', '.join(missing)}")
    latest = [read_csv(path).index.max() for path in paths]
    return min(pd.Timestamp(value) for value in latest)


def last_market_session(universe: str, through: date) -> pd.Timestamp:
    end = pd.Timestamp(through).normalize()
    schedule = mcal.get_calendar(UNIVERSES[universe]["calendar"]).schedule(
        start_date=(end - pd.Timedelta(days=45)).date(),
        end_date=end.date(),
    )
    if schedule.empty:
        raise RuntimeError(f"{universe}: could not find an exchange session through {through}.")
    session = pd.Timestamp(schedule.index[-1])
    if session.tz is not None:
        session = session.tz_localize(None)
    return session.normalize()


def update_universe(universe: str, through: date) -> str:
    cfg = UNIVERSES[universe]
    paths = {kind: DATA_DIR / f"{universe}_{kind}.csv" for kind in ("open", "high", "low", "close", "index_close")}
    old_latest = latest_saved(universe)
    expected = last_market_session(universe, through)
    if old_latest.normalize() >= expected:
        return f"{cfg['label']}: already current through {old_latest.date()} (required session {expected.date()})."

    tickers = read_csv(paths["close"]).columns.astype(str).tolist()
    if not tickers:
        raise RuntimeError(f"{universe}: saved close-price file has no tickers.")
    start = (old_latest + pd.Timedelta(days=1)).date().isoformat()
    end = (pd.Timestamp(through).normalize() + pd.Timedelta(days=1)).date().isoformat()

    print(f"{cfg['label']}: downloading {start} through {through} (expected last session {expected.date()})")
    bars = yf.download(
        tickers, start=start, end=end, auto_adjust=True, progress=False,
        group_by="column", threads=True,
    )
    if bars is not None and not bars.empty:
        for kind in ("Open", "High", "Low", "Close"):
            if kind not in bars:
                raise RuntimeError(f"{universe}: Yahoo response omitted {kind} prices.")
            fresh = bars[kind]
            if isinstance(fresh, pd.Series):
                fresh = fresh.to_frame(name=tickers[0])
            fresh.index = pd.to_datetime(fresh.index)
            if fresh.index.tz is not None:
                fresh.index = fresh.index.tz_localize(None)
            fresh.index = fresh.index.normalize()
            write_merged(paths[kind.lower()], fresh)

    index = yf.download(cfg["ticker"], start=start, end=end, auto_adjust=True, progress=False)
    if index is not None and not index.empty:
        if "Close" not in index:
            raise RuntimeError(f"{universe}: Yahoo response omitted benchmark close prices.")
        close = index["Close"]
        if isinstance(close, pd.DataFrame):
            close = close.iloc[:, 0]
        close = close.dropna().astype(float)
        close.index = pd.to_datetime(close.index)
        if close.index.tz is not None:
            close.index = close.index.tz_localize(None)
        close.index = close.index.normalize()
        if not close.empty:
            write_merged(paths["index_close"], close.to_frame(name="Close"))

    latest = latest_saved(universe)
    if latest.normalize() < expected:
        raise RuntimeError(
            f"{cfg['label']}: data is only saved through {latest.date()}, but the latest "
            f"required exchange session is {expected.date()}. The update is incomplete."
        )
    return f"{cfg['label']}: refreshed and verified through {latest.date()}."


def main() -> None:
    today_ist = datetime.now(ZoneInfo("Asia/Kolkata")).date()
    through = today_ist - timedelta(days=1)
    DATA_DIR.mkdir(exist_ok=True)
    errors = []
    for universe in UNIVERSES:
        try:
            print(update_universe(universe, through))
        except Exception as exc:
            errors.append(f"{universe}: {exc}")
            print(f"ERROR: {errors[-1]}")
    if errors:
        raise SystemExit("Market data refresh failed: " + " | ".join(errors))


if __name__ == "__main__":
    main()
