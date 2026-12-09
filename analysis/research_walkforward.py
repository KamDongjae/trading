"""Research only. Input: CSVs from research_multi_horizon.py."""
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
FEATURES=["past_4","past_24","past_72","ema_gap","liquidity","flow","btc24"]
def evaluate(d, start, end, h, side, regime):
    y=f"{side}_net_{h}"; risk=f"{side}_risk_{h}"
    tr=d[(d.ts<start-pd.Timedelta(hours=h)) & (d.ts>=start-pd.Timedelta(days=180)) & (d.regime==regime)].dropna(subset=[y,risk])
    te=d[(d.ts>=start)&(d.ts+pd.Timedelta(hours=h)<end)&(d.regime==regime)].copy()
    if len(tr)<1000 or te.empty: return None
    m=HistGradientBoostingRegressor(max_iter=60,max_leaf_nodes=15,early_stopping=False,random_state=42)
    m.fit(tr[FEATURES],tr[y]); te["expected_net"]=m.predict(te[FEATURES])
    target=tr[risk].astype(int)
    if target.nunique()>1:
        m=HistGradientBoostingClassifier(max_iter=60,max_leaf_nodes=7,early_stopping=False,random_state=42)
        m.fit(tr[FEATURES],target); te["risk_prob"]=m.predict_proba(te[FEATURES])[:,1]
    else: te["risk_prob"]=(target.sum()+.5)/(len(target)+1)
    te["score"]=te.expected_net-.25*te.risk_prob
    te["side"]=side; te["horizon"]=h; te["fold"]=start; te["net"]=te[y]; te["risk"]=te[risk]
    return te[["ts","ticker","side","horizon","fold","regime","expected_net","risk_prob","score","net","risk"]]
def main():
    p=argparse.ArgumentParser(); p.add_argument("--labels",type=Path,required=True); p.add_argument("--out",type=Path,required=True); p.add_argument("--as-of",required=True); a=p.parse_args()
    paths=sorted(a.labels.glob("binance_*_1h.csv"))
    if not paths: p.error("No label files")
    d=pd.concat([pd.read_csv(x) for x in paths],ignore_index=True)
    d.ts=pd.to_datetime(d.ts,utc=True); cutoff=pd.to_datetime(a.as_of,utc=True)
    d=d[d.ts<cutoff].replace([np.inf,-np.inf],np.nan)
    btc=d[d.ticker.eq("binance_BTC_1h")].drop_duplicates("ts").set_index("ts").past_24
    if btc.empty: p.error("BTC data required")
    d["btc24"]=d.ts.map(btc); d=d.dropna(subset=["btc24"])
    d["regime"]=np.select([d.btc24>.02,d.btc24<-.02],["up","down"],default="flat")
    holdout=cutoff-pd.Timedelta(days=60)
    parts=[]
    for start in pd.date_range(d.ts.min()+pd.Timedelta(days=180),holdout,freq="30D",inclusive="left").tolist()+[holdout]:
        end=cutoff if start==holdout else min(start+pd.Timedelta(days=30),holdout)
        for h in (4,12,24,48):
            for side in ("long","short"):
                for regime in ("up","down","flat"):
                    x=evaluate(d,start,end,h,side,regime)
                    if x is not None:
                        x["phase"]="holdout" if start==holdout else "development"; parts.append(x)
    if not parts: p.error("Insufficient training data")
    a.out.parent.mkdir(parents=True,exist_ok=True); pd.concat(parts).to_csv(a.out,index=False)
if __name__=="__main__": main()
