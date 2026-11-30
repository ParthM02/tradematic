"""Build the hourly-market cache from local recorder downloads."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from backend.recorder.records import hour_files, iter_records

DATA = Path(__file__).resolve().parent.parent / "backend/data"
PREFIXES = ("KXBTCD-", "KXETHD-", "KXSOLD-")


def extract(task):
    stream, path = task
    rows = []
    for record in iter_records(path):
        data = record.get("data", {})
        recv = record["recv_ns"] // 1_000_000
        if stream == "webull":
            if record.get("type") != "event-quote":
                continue
            symbol = data.get("basic", {}).get("symbol", "")
            if not symbol.startswith(PREFIXES):
                continue
            yes, no = data.get("yes_bids", []), data.get("no_bids", [])

            def number(book, key):
                try:
                    return float(book[0][key])
                except (IndexError, KeyError, ValueError, TypeError):
                    return None

            rows.append(
                {
                    "symbol": symbol,
                    "recv": recv,
                    "yes_bid": number(yes, "price"),
                    "no_bid": number(no, "price"),
                    "yes_bid_sz": number(yes, "size"),
                    "no_bid_sz": number(no, "size"),
                }
            )
        else:
            ticker = data.get("ticker", "")
            if not ticker.startswith(PREFIXES):
                continue
            if stream == "markets" and record.get("type") == "market":
                rows.append(
                    {
                        "ticker": ticker,
                        "recv": recv,
                        "open_time": data.get("open_time"),
                        "close_time": data.get("close_time"),
                    }
                )
            elif stream == "settlements" and record.get("type") == "settlement":
                rows.append({"ticker": ticker, "result": data.get("result")})
    return stream, rows


def main():
    roots = [DATA / f"pi_kaggle_refresh_{date}" for date in ("20261122", "20261124", "20261125")]
    tasks = []
    for stream in ("markets", "settlements", "webull"):
        by_hour = {}
        for root in roots:
            for path in hour_files(root, stream):
                by_hour[path.name.split(".")[0]] = path
        tasks.extend((stream, path) for path in by_hour.values())
    output = DATA / "frontend_hourly"
    output.mkdir(exist_ok=True)
    parts = {"markets": [], "settlements": [], "webull": []}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for stream, rows in pool.map(extract, tasks):
            if rows:
                parts[stream].append(pd.DataFrame(rows))
    for stream, frames in parts.items():
        if frames:
            name = "wb_quote" if stream == "webull" else stream
            df = pd.concat(frames, ignore_index=True).drop_duplicates()
            df.to_parquet(output / f"{name}.parquet", index=False)
            print(name, len(df), flush=True)


if __name__ == "__main__":
    main()
