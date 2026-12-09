"""Research replay of out-of-sample predictions. No live trading imports."""
import argparse
import heapq
import json
from pathlib import Path
import pandas as pd

def replay(d, capital=1000, margin=30, risk_penalty=.25):
    cash=capital; peak=capital; dd=0.; pnl=0.; n=0; liq=0; missing=0
    active=[]; busy=set(); blocked={}; serial=0
    def settle(until):
        nonlocal cash,peak,dd,pnl,liq
        while active and active[0][0]<=until:
            end,_,ticker,net,risk=heapq.heappop(active)
            busy.remove(ticker); cash+=margin*(1+net); pnl+=margin*net
            liq+=risk
            if risk: blocked[ticker]=end+pd.Timedelta(days=7)
            equity=cash+margin*len(active)
            peak=max(peak,equity); dd=max(dd,peak-equity)
    for ts,g in d.groupby("ts",sort=True):
        settle(ts)
        g=g.assign(rank=g.expected_net-risk_penalty*g.risk_prob).sort_values(["rank","ticker"],ascending=[False,True])
        for r in g.itertuples():
            if r.rank<=0 or cash<margin: break
            if r.ticker in busy or blocked.get(r.ticker,ts)>ts: continue
            if pd.isna(r.net) or pd.isna(r.risk):
                missing+=1; break
            cash-=margin; busy.add(r.ticker); serial+=1; n+=1
            heapq.heappush(active,(ts+pd.Timedelta(hours=int(r.horizon)),serial,r.ticker,float(r.net),int(r.risk)))
            break
    settle(pd.Timestamp.max.tz_localize("UTC"))
    return dict(trades=n,pnl=pnl,liquidations=liq,liquidation_rate=liq/n if n else None,realized_mdd=dd,missing_selected=missing,valid=missing==0)

def main():
    p=argparse.ArgumentParser(); p.add_argument("--predictions",type=Path,required=True); p.add_argument("--out",type=Path,required=True); a=p.parse_args()
    d=pd.read_csv(a.predictions); d.ts=pd.to_datetime(d.ts,utc=True)
    results=[]
    for (phase,h),g in d.groupby(["phase","horizon"]):
        for side in ("long","short","both"):
            x=g if side=="both" else g[g.side==side]
            results.append(dict(phase=phase,horizon=int(h),side=side,**replay(x)))
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps({"results":results,"limitations":["fixed 1000 capital and 30 margin","settlement at horizon even for liquidation","realized equity only","funding cashflows omitted","not comparable to V3 until baseline replayed identically"]},indent=2),encoding="utf-8")
if __name__=="__main__": main()
