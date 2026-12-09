"""Research only; hourly trade-price proxy, not exchange liquidation engine."""
import argparse,json
from pathlib import Path
import pandas as pd
import numpy as np

def replay(pred, candles, funding, capital=1000., margin=30., max_entries=3):
    cash=capital; active={}; blocked={}; peak=capital; dd=0.; trades=liq=0; fees=0.
    pred=pred.sort_values(["ts","score","ticker"],ascending=[True,False,True])
    groups=dict(tuple(pred.groupby("ts")))
    if not groups: return {"trades":0}
    start=min(groups); end=max(groups)+pd.Timedelta(hours=int(pred.horizon.max()))
    for ts in pd.date_range(start,end,freq="h"):
        # settle previous candle before making decisions at this boundary
        prev=ts-pd.Timedelta(hours=1)
        for tk,p in list(active.items()):
            row=candles[tk].loc[prev]
            if not np.isfinite(row[["high","low","close"]].to_numpy(dtype=float)).all(): raise ValueError("Missing active price path")
            s=p["sign"]; entry=p["entry"]
            adverse=1-row.low/entry if s==1 else row.high/entry-1
            hit=adverse>=.313
            rate=float(funding.get(tk,{}).get(ts,0.))
            if not hit: p["fund"]-=s*3*margin*row.close/entry*rate
            if hit or ts>=p["end"]:
                net=-.9*margin if hit else margin*(3*s*(row.close/entry-1)-.042)
                cash+=max(0.,margin+net+p["fund"]); fees+=p["fund"]
                liq+=int(hit); del active[tk]
                if hit: blocked[tk]=ts+pd.Timedelta(days=7)
            else: p["mark"]=max(0.,margin*(1+3*s*(row.close/entry-1)-.042)+p["fund"])
        equity=cash+sum(p["mark"] for p in active.values())
        peak=max(peak,equity); dd=max(dd,peak-equity)
        count=0
        for r in groups.get(ts,pd.DataFrame()).itertuples():
            if count>=max_entries or cash<margin or r.score<=0: break
            if r.ticker in active or blocked.get(r.ticker,ts)>ts: continue
            entry=float(candles[r.ticker].at[ts,"open"])
            if not np.isfinite(entry) or entry<=0: raise ValueError("Missing entry")
            active[r.ticker]=dict(entry=entry,sign=1 if r.side=="long" else -1,end=ts+pd.Timedelta(hours=int(r.horizon)),fund=0.,mark=margin)
            cash-=margin; trades+=1; count+=1
    if active: raise ValueError("Unsettled positions")
    return dict(trades=trades,pnl=cash-capital,liquidations=liq,liquidation_rate=liq/trades if trades else None,hourly_mdd=dd,funding_pnl=fees)

def main():
    p=argparse.ArgumentParser(); p.add_argument("--predictions",type=Path,required=True); p.add_argument("--history",type=Path,required=True); p.add_argument("--out",type=Path,required=True); a=p.parse_args()
    d=pd.read_csv(a.predictions); d.ts=pd.to_datetime(d.ts,utc=True)
    candles={}; funding={}
    for tk in d.ticker.unique():
        x=pd.read_csv(a.history/(tk+".csv")); x.index=pd.to_datetime(x.ts_utc,utc=True); candles[tk]=x.sort_index()
        f=a.history/(tk.replace("_1h","_funding")+".csv")
        if not f.exists(): raise ValueError("Missing funding file: "+str(f))
        z=pd.read_csv(f); funding[tk]=dict(zip(pd.to_datetime(z.ts_utc,utc=True),z.funding_rate))
    results=[]
    for (phase,h),g in d.groupby(["phase","horizon"]):
        for side in ("long","short","both"):
            results.append(dict(phase=phase,horizon=int(h),side=side,**replay(g if side=="both" else g[g.side==side],candles,funding)))
    a.out.parent.mkdir(parents=True,exist_ok=True); a.out.write_text(json.dumps(results,indent=2))
if __name__=="__main__": main()
