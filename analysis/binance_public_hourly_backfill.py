"""Build a separate USD-M hourly research archive with earlier public candles."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


BASE = "https://data.binance.vision/data/futures/um/monthly/klines"
COLUMNS = ("open", "high", "low", "close", "volume", "value", "taker_buy_value")
SOURCE_COLUMNS = (1, 2, 3, 4, 5, 7, 10)
FIRST_MONTH = pd.Period("2022-12", freq="M")
END = pd.Timestamp("2024-01-01")


def month_bars(web, contract, month):
    url = f"{BASE}/{contract}/1h/{contract}-1h-{month}.zip"
    response = web.get(url, timeout=(8, 20))
    if response.status_code == 404:
        return None
    response.raise_for_status()
    with ZipFile(BytesIO(response.content)) as zipped:
        if len(zipped.namelist()) != 1:
            raise ValueError(f"Unexpected monthly kline archive for {contract} {month}")
        with zipped.open(zipped.namelist()[0]) as stream:
            raw = pd.read_csv(stream, header=None, usecols=[0, *SOURCE_COLUMNS], low_memory=False)
    stamp = pd.to_numeric(raw[0], errors="coerce")
    values = raw.loc[stamp.notna(), list(SOURCE_COLUMNS)].apply(pd.to_numeric)
    utc = pd.to_datetime(stamp.dropna().astype("int64"), unit="ms")
    if values.empty or not utc.dt.to_period("M").eq(month).all() or utc.duplicated().any():
        raise ValueError(f"Invalid monthly kline calendar for {contract} {month}")
    return values.set_axis(COLUMNS, axis=1).assign(ts_kst=utc + pd.Timedelta(hours=9), ts_utc=utc)


def build(source: Path, output: Path):
    if source.resolve() == output.resolve():
        raise ValueError("The historical research archive needs a separate directory")
    manifest = output / "hourly_2023_manifest.json"
    output.mkdir(parents=True, exist_ok=True)
    catalog = (source / "_symbols.json").read_bytes()
    subtype = source / "_subtypes.json"
    subtype_raw = subtype.read_bytes() if subtype.is_file() else b"{}"
    kinds = json.loads(subtype_raw.decode("utf-8-sig"))
    identity = sha256(catalog + subtype_raw).hexdigest()
    if manifest.is_file():
        prior = json.loads(manifest.read_bytes())
        paths = [(output / name, evidence["sha256"]) for name, evidence in prior["files"].items()]
        complete = all(path.is_file() and sha256(path.read_bytes()).hexdigest() == digest for path, digest in paths)
        if prior.get("catalog_sha256") == identity and complete:
            return prior
    members = json.loads(catalog.decode("utf-8-sig"))
    contracts = [(name, meta) for name, meta in members.items() if name.endswith("USDT") and meta.get("onboard")
                 and (kinds.get(meta["coin"]) or ["COIN"])[-1] == "COIN"
                 and pd.to_datetime(meta["onboard"], unit="ms") < END
                 and (source / f"binance_{meta['coin']}_1h.csv").is_file()]

    def download(item):
        name, meta = item
        filename = f"binance_{meta['coin']}_1h.csv"
        fields = ["ts_kst", "ts_utc", *COLUMNS]
        existing = pd.read_csv(source / filename, usecols=fields, parse_dates=fields[:2])
        target = output / filename
        opening = pd.to_datetime(meta["onboard"], unit="ms").to_period("M")
        append_until = min((existing.ts_utc.min()).to_period("M"), pd.Period("2023-12", freq="M"))
        missing, history = [], []
        downloaded = set()
        if target.is_file():
            cached = pd.read_csv(target, usecols=fields, parse_dates=fields[:2])
            cached = cached.loc[cached.ts_utc.lt(existing.ts_utc.min())].sort_values("ts_utc")
            valid = (cached.ts_kst.eq(cached.ts_utc + pd.Timedelta(hours=9)).all() and
                     not cached.ts_utc.duplicated().any() and np.isfinite(cached[list(COLUMNS)]).all(axis=None))
            if valid:
                history.append(cached)
                downloaded.update(cached.ts_utc.dt.to_period("M").unique())
        with requests.Session() as web:
            web.mount("https://", HTTPAdapter(max_retries=Retry(total=3, backoff_factor=.5,
                                                               status_forcelist=(429, 500, 502, 503, 504))))
            for month in pd.period_range(max(opening, FIRST_MONTH), append_until, freq="M"):
                if month < append_until and month in downloaded:
                    continue
                rows = month_bars(web, name, month)
                if rows is None:
                    missing.append(str(month))
                else:
                    history.append(rows)
                    downloaded.add(month)
        old = pd.concat(history, ignore_index=True) if history else existing.iloc[:0]
        old = old.drop_duplicates("ts_utc", keep="last")
        both = old.merge(existing, on="ts_utc", suffixes=("_archive", "_local"))
        differences = {key: int((~np.isclose(both[key + "_archive"], both[key + "_local"], rtol=1e-7, atol=1e-9)).sum())
                       for key in COLUMNS}
        merged = pd.concat([old, existing], ignore_index=True)[fields].drop_duplicates("ts_kst", keep="last").sort_values("ts_kst")
        pending = target.with_suffix(".tmp")
        merged.to_csv(pending, index=False, date_format="%Y-%m-%dT%H:%M:%S")
        pending.replace(target)
        return filename, {"sha256": sha256(target.read_bytes()).hexdigest(), "exchange": name, "archive_rows": len(old),
                          "local_overlap_rows": len(both), "overlap_differences": {key: n for key, n in differences.items() if n},
                          "monthly_files": len(downloaded), "missing_months": missing}

    files = {}
    with ThreadPoolExecutor(max_workers=20) as pool:
        for i, (name, evidence) in enumerate(pool.map(download, sorted(contracts)), 1):
            files[name] = evidence
            if i % 20 == 0:
                print("Historical Binance archive contracts checked", i, "of", len(contracts), flush=True)
    (output / "_symbols.json").write_bytes(catalog)
    (output / "_subtypes.json").write_bytes(subtype_raw)
    result = {"catalog_sha256": identity, "source": BASE, "files": files}
    pending = manifest.with_suffix(".tmp")
    pending.write_text(json.dumps(result, indent=2), encoding="utf-8")
    pending.replace(manifest)
    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.source, args.output)
