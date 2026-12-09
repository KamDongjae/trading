"""Research-only candidate labels; not a validated backtest."""
import argparse
from pathlib import Path
import pandas as pd
import numpy as np

def labels(path):
    d=pd.read_csv(path)
    d["ts"]=pd.to_datetime(d.ts_utc,utc=True)
    d=d.sort_values("ts").drop_duplicates("ts").set_index("ts").asfreq("h")
    c=d.close
    valid=d[["open","high","low","close"]].gt(0).all(axis=1)
    f=pd.DataFrame(index=d.index)
    for h in (4,24,72):
        f[f"past_{h}"]=c.pct_change(h,fill_method=None)
    f["ema_gap"]=c/c.ewm(span=20,min_periods=20).mean()-1
    f["liquidity"]=np.log1p(d.value.rolling(24).sum())
    f["flow"]=2*d.taker_buy_value.rolling(24).sum()/d.value.rolling(24).sum()-1
    entry=d.open.shift(-1)
    for h in (4,12,24,48):
        hi=d.high.rolling(h).max().shift(-h)
        lo=d.low.rolling(h).min().shift(-h)
        complete=valid.rolling(h).sum().shift(-h).eq(h)&entry.gt(0)
        for side,sign,adv in (("long",1,1-lo/entry),("short",-1,hi/entry-1)):
            hit=adv.ge(.313)
            f[f"{side}_risk_{h}"]=hit.where(complete)
            f[f"{side}_net_{h}"]=(3*sign*(c.shift(-h)/entry-1)-.042).where(~hit,-.9).where(complete)
    f.index+=pd.Timedelta(hours=1)
    f["ticker"]=path.stem
    return f

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--history",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    paths=sorted(a.history.glob("binance_*_1h.csv"))
    if not paths: p.error("No candle CSV files")
    a.out.mkdir(parents=True,exist_ok=True)
    for path in paths:
        labels(path).to_csv(a.out/(path.stem+".csv"))
    print("Processed",len(paths),"symbols; labels only, no model or portfolio evaluation")
if __name__=="__main__": main()
