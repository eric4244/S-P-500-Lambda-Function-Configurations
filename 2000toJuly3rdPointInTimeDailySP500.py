# sp500_point_in_time_yfinance.py
# Requires: pandas, requests, python-dateutil, yfinance, lxml (for read_html)
#   pip install pandas requests python-dateutil yfinance lxml

import os
import time
import math
import json
import warnings
from datetime import date, datetime, timedelta

import pandas as pd
import requests
import yfinance as yf
from dateutil.parser import parse as dtparse

START = date(2000, 1, 1)
END   = date(2025, 7, 3)   # inclusive target end date for your backfill
OUT_CSV = f"sp500_point_in_time_{START.isoformat()}_{END.isoformat()}_yfinance.csv"

WIKI_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"

# Optional manual ticker rename patches (Yahoo symbols)
# Add known historical -> current where Yahoo expects a different symbol
TICKER_PATCH = {
    # "GOOG": "GOOGL",  # example if needed, but yfinance usually handles both
}

# yfinance polite rate limiting
PAUSE_BETWEEN_REQ = 1.0  # seconds per ticker to be nice to Yahoo

def flatten_cols(cols):
    """
    Return a list of string column names for any Index/MultiIndex.
    - For a plain Index: str(c)
    - For a MultiIndex: join levels with a single space
    """
    try:
        # Works for normal Index
        return [str(c) for c in cols]
    except TypeError:
        # Fallback for MultiIndex
        return [" ".join([str(x) for x in tup]).strip() for tup in cols.to_flat_index()]

def get_wikipedia_tables():
    """
    Pull Wikipedia tables:
      - Current constituents
      - Selected changes (adds/removes with dates)
    Returns (df_current, df_changes_raw)
    """
    # Try to read with a header row; Wikipedia sometimes has multi-row headers
    dfs = pd.read_html(WIKI_URL, flavor="lxml", header=0)

    df_current = None
    df_changes = None

    for df in dfs:
        # Normalize/flatten columns safely
        df = df.copy()
        df.columns = flatten_cols(df.columns)

        cols_lower = [c.lower() for c in df.columns]

        # Heuristic 1: current constituents (usually has 'Symbol' and 'Security')
        if "symbol" in cols_lower and any("security" in c for c in cols_lower):
            df_current = df
            continue

        # Heuristic 2: selected changes (look for date + added/removed variants)
        if "date" in cols_lower and (
            any("added" in c or "additions" in c for c in cols_lower)
            and any("removed" in c or "deletions" in c for c in cols_lower)
        ):
            df_changes = df
            continue

    # Fallback heuristics if initial pass failed
    if df_current is None:
        for df in dfs:
            d = df.copy()
            d.columns = flatten_cols(d.columns)
            if any(c.lower().startswith("symbol") for c in d.columns):
                df_current = d
                break

    if df_changes is None:
        for df in dfs:
            d = df.copy()
            d.columns = flatten_cols(d.columns)
            cols_lower = [c.lower() for c in d.columns]
            if "date" in cols_lower and (
                any("added" in c or "additions" in c for c in cols_lower)
                and any("removed" in c or "deletions" in c for c in cols_lower)
            ):
                df_changes = d
                break

    if df_current is None or df_changes is None:
        raise RuntimeError(
            "Could not locate required Wikipedia tables (current constituents / selected changes). "
            "Wikipedia structure may have changed—try upgrading pandas/lxml or re-run."
        )

    return df_current, df_changes


def clean_symbol(sym):
    """Normalize a ticker from Wikipedia to a Yahoo Finance symbol."""
    sym = str(sym).strip().upper()
    # Some tickers have dots (e.g., BRK.B on Yahoo is BRK-B)
    sym = sym.replace(".", "-")
    # Apply manual patches if provided
    sym = TICKER_PATCH.get(sym, sym)
    return sym

def parse_changes(df_changes):
    """
    Expect a table with columns like: Date, Added, Removed (tickers sometimes inside parentheses).
    Returns a tidy frame of events: [date, added(list), removed(list)]
    """
    # Normalize columns
    df = df_changes.copy()
    df.columns = [str(c).strip().title() for c in df.columns]

    # try to standardize to ['Date','Added','Removed']
    # handle variants like 'Added', 'Added Ticker', 'Additions'; same for 'Removed'
    def find_col(candidates):
        for c in df.columns:
            c_low = c.lower()
            if any(k in c_low for k in candidates):
                return c
        return None

    col_date = find_col(["date"])
    col_add  = find_col(["added", "additions"])
    col_rem  = find_col(["removed", "deletions"])

    if not col_date or not (col_add and col_rem):
        raise RuntimeError("Could not find Date/Added/Removed columns in changes table")

    # Clean rows
    events = []
    for _, row in df[[col_date, col_add, col_rem]].dropna(how="all").iterrows():
        # Parse date (some rows might be notes/non-dates)
        try:
            d = dtparse(str(row[col_date])).date()
        except Exception:
            continue

        def extract_syms(cell):
            if pd.isna(cell):
                return []
            txt = str(cell)
            # Sometimes entries look like "Company Name (TICKER)" or "TICKER"
            # Grab stuff in parentheses OR bare tokens separated by commas/and
            parts = []
            # First, try parentheses patterns
            import re
            paren = re.findall(r"\(([A-Za-z0-9.\-]+)\)", txt)
            parts.extend(paren)
            if not parts:
                # fallback: split by commas or 'and'
                rough = re.split(r",| and ", txt)
                parts.extend([p.strip() for p in rough if p.strip()])
            syms = [clean_symbol(p) for p in parts]
            # Filter clearly non-ticker values
            syms = [s for s in syms if len(s) <= 6 or "-" in s]  # heuristic
            return syms

        added = extract_syms(row[col_add])
        removed = extract_syms(row[col_rem])

        # Some rows are “rebalancing” with many entries; we keep as lists
        events.append({"Date": d, "Added": added, "Removed": removed})

    # Keep only events within our window (buffer a bit earlier to be safe)
    events = [e for e in events if e["Date"] >= date(1995,1,1)]
    events.sort(key=lambda x: x["Date"])
    return pd.DataFrame(events)

def get_current_constituents(df_current):
    # Expect a column 'Symbol'
    if "Symbol" not in df_current.columns:
        # Try relaxed match
        candidates = [c for c in df_current.columns if str(c).lower().startswith("symbol")]
        if not candidates:
            raise RuntimeError("Could not find 'Symbol' column in current constituents table.")
        sym_col = candidates[0]
    else:
        sym_col = "Symbol"

    cur = df_current[[sym_col]].copy()
    cur[sym_col] = cur[sym_col].map(clean_symbol)
    cur = cur.dropna().drop_duplicates()
    return set(cur[sym_col].tolist())

def build_membership_intervals(events_df, current_members, start=START, end=END):
    """
    Build intervals per ticker from change events.
    Rule:
      - On 'Added' at D: start interval at D
      - On 'Removed' at D: end interval at D (exclusive of that date, or treat as last day D-1)
    For tickers that are in current_members but have no 'Added' during window,
    assume they were already members before START -> interval (start, end_of_last_removal_or_end).
    """
    # Build event lists per ticker
    adds = {}
    removals = {}

    for _, row in events_df.iterrows():
        d = row["Date"]
        for t in row["Added"]:
            adds.setdefault(t, []).append(d)
        for t in row["Removed"]:
            removals.setdefault(t, []).append(d)

    # Unique tickers that ever appear in changes + those currently present
    all_syms = set(adds.keys()) | set(removals.keys()) | set(current_members)

    intervals = {t: [] for t in all_syms}

    for t in all_syms:
        a = sorted(adds.get(t, []))
        r = sorted(removals.get(t, []))

        # Pair up add/remove events
        ai = 0
        ri = 0
        open_start = None

        while ai < len(a) or ri < len(r):
            next_add = a[ai] if ai < len(a) else None
            next_rem = r[ri] if ri < len(r) else None

            if open_start is None:
                # Need an add to open, otherwise if ticker is known to be current and has no add yet, assume it was open before START
                if next_add is not None and (next_rem is None or next_add <= next_rem):
                    open_start = max(next_add, start)
                    ai += 1
                else:
                    # No add prior to a removal means it was already in before the first removal we see
                    if next_rem is not None:
                        # Open from START until the day before removal
                        open_start = start
                    else:
                        # Neither add nor remove exists: if it’s in current set, assume full-range; else no membership
                        if t in current_members:
                            intervals[t].append((start, end))
                        break
            else:
                # We have an open interval; close it at removal or at END if none
                if next_rem is not None and (next_add is None or next_rem <= next_add):
                    # Close at day before removal date
                    close = min(end, next_rem - timedelta(days=1))
                    if open_start <= close:
                        intervals[t].append((open_start, close))
                    open_start = None
                    ri += 1
                else:
                    # Another add before we saw a removal => overlapping anomaly; close current at day before next_add
                    if next_add is None:
                        # No more adds, we will fall through to END
                        break
                    close = min(end, next_add - timedelta(days=1))
                    if open_start <= close:
                        intervals[t].append((open_start, close))
                    open_start = max(next_add, start)
                    ai += 1

        # If still open at the end
        if open_start is not None:
            intervals[t].append((open_start, end))

    # Dedup/merge touching intervals
    def merge_intervals(iv):
        if not iv: return iv
        iv = sorted(iv)
        out = [iv[0]]
        for s,e in iv[1:]:
            ps,pe = out[-1]
            if s <= pe + timedelta(days=1):
                out[-1] = (ps, max(pe, e))
            else:
                out.append((s,e))
        return out

    return {t: merge_intervals(iv) for t, iv in intervals.items() if iv}

def download_prices_yf(tickers, start=START, end=END):
    """
    Pull daily OHLC for each ticker individually (more reliable than batched for large sets).
    Returns concatenated DataFrame with columns:
      Date, Ticker, Open, High, Low, Close, Adj Close, Volume
    """
    # Map possible Yahoo/yfinance column variants to canonical names
    canon = {
        "open": "Open",
        "high": "High",
        "low": "Low",
        "close": "Close",
        "adj close": "Adj Close",
        "adjclose": "Adj Close",
        "volume": "Volume",
    }

    frames = []
    for i, t in enumerate(sorted(tickers), 1):
        yt = TICKER_PATCH.get(t, t)
        try:
            df = yf.download(
                yt,
                start=start.isoformat(),
                end=(end + timedelta(days=1)).isoformat(),
                interval="1d",
                progress=False,
                auto_adjust=False,
                threads=False,
                group_by="column",  # helps avoid MultiIndex with tickers
            )
        except Exception as e:
            print(f"[{i}/{len(tickers)}] {t}: error {e}")
            time.sleep(PAUSE_BETWEEN_REQ)
            continue

        if df is None or df.empty:
            print(f"[{i}/{len(tickers)}] {t}: no data")
            time.sleep(PAUSE_BETWEEN_REQ)
            continue

        # --- NEW: flatten any MultiIndex/tuple columns safely ---
        df = df.copy()
        df.columns = flatten_cols(df.columns)

        # --- NEW: normalize column names case-insensitively ---
        new_cols = []
        for c in df.columns:
            cl = str(c).strip()
            key = cl.lower().replace("_", " ").replace("-", " ")
            new_cols.append(canon.get(key, cl))
        df.columns = new_cols

        # Expect these to exist; if not, keep what we have
        keep = [c for c in ["Open", "High", "Low", "Close", "Adj Close", "Volume"] if c in df.columns]

        # Ensure Date as a column (yfinance returns DatetimeIndex)
        df = df.reset_index()
        if "Date" not in df.columns:
            # yfinance sometimes uses 'index' if no name set
            if df.columns[0] != "Date":
                df.rename(columns={df.columns[0]: "Date"}, inplace=True)

        # Convert to date (not datetime) for consistent joins
        df["Date"] = pd.to_datetime(df["Date"]).dt.date

        df = df[["Date"] + keep]
        df["Ticker"] = t
        frames.append(df)

        if i % 10 == 0:
            print(f"Downloaded {i}/{len(tickers)}")
        time.sleep(PAUSE_BETWEEN_REQ)

    if not frames:
        return pd.DataFrame()

    out = pd.concat(frames, ignore_index=True)
    return out

def filter_to_membership(prices, intervals_by_ticker):
    """
    Keep only dates within membership intervals for each ticker.
    """
    # Build per-ticker interval lookup as a list; then vectorize via merge-on-date ranges
    # Simple approach: per ticker apply boolean mask by iterating intervals (fast enough for ~1k tickers)
    keep_masks = []
    prices = prices.sort_values(["Ticker", "Date"]).reset_index(drop=True)
    grp = prices.groupby("Ticker", sort=False)

    mask = pd.Series(False, index=prices.index)
    for t, idx in grp.indices.items():
        idx = pd.Index(idx)
        if t not in intervals_by_ticker:
            continue
        dates = prices.loc[idx, "Date"].values
        m = pd.Series(False, index=idx)
        for (s,e) in intervals_by_ticker[t]:
            m |= (prices.loc[idx, "Date"] >= s) & (prices.loc[idx, "Date"] <= e)
        mask.loc[idx] = m

    return prices.loc[mask].copy()

def add_changes(prices):
    prices = prices.sort_values(["Ticker", "Date"]).reset_index(drop=True)
    prices["PrevClose"] = prices.groupby("Ticker")["Close"].shift(1)
    prices["Change"] = prices["Close"] - prices["PrevClose"]
    prices["PctChange"] = prices["Change"] / prices["PrevClose"] * 100.0
    prices["RetrievedAt"] = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")
    return prices

def main():
    print("Scraping Wikipedia…")
    df_current, df_changes_raw = get_wikipedia_tables()
    current_members = get_current_constituents(df_current)
    events_df = parse_changes(df_changes_raw)

    print(f"Found {len(current_members)} current members; {len(events_df)} change events rows.")

    intervals = build_membership_intervals(events_df, current_members, START, END)

    # Union of all symbols that ever appear (so we download enough prices once)
    universe = set(intervals.keys())

    print(f"Tickers with intervals: {len(universe)}. Downloading prices via yfinance…")
    prices = download_prices_yf(universe, START, END)
    if prices.empty:
        raise RuntimeError("No price data retrieved from yfinance.")

    print("Filtering to point-in-time membership…")
    pit = filter_to_membership(prices, intervals)

    print("Computing changes…")
    pit = add_changes(pit)

    # Optional: attach static company metadata from your own dimension here (merge by Ticker)

    # Order and write
    cols = ["Date", "Ticker", "Open", "High", "Low", "Close", "PrevClose", "Change", "PctChange", "Adj Close", "Volume", "RetrievedAt"]
    cols = [c for c in cols if c in pit.columns]  # keep only present
    pit.sort_values(["Date", "Ticker"], inplace=True)
    pit.to_csv(OUT_CSV, index=False)
    print(f"Done. Wrote {OUT_CSV}")

if __name__ == "__main__":
    warnings.simplefilter("ignore", FutureWarning)
    main()