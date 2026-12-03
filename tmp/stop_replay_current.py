import csv,glob,collections,datetime,bisect
def rows(f):
 with open(f,encoding='utf-8-sig') as h: yield from csv.DictReader(h)
ts=list(rows('claude_view/trade_history_usd.csv'))
ss={(r['ticker'],r['time']):r['exchange'] for r in rows('claude_view/entry_snapshots.csv')}
needed={r['ticker'] for r in ts}
data=collections.defaultdict(list)
for ex,p in [('binance','market_data_log_binance*.csv'),('upbit','claude_view/upbit_market_log*.csv'),('bithumb','market_data_log_v3_202611[2-3]*.csv'),('bithumb','market_data_log_v3_202612*.csv')]:
 for f in glob.glob(p):
  for r in rows(f):
   if r['ticker'] not in needed or r['timestamp']<'2026-11-26': continue
   if ex=='upbit': cols=[('krw','price'),('usd','price_usd')]
   else: cols=[('krw','price_krw'),('usd','price_usd')] if ex!='binance' else [('usd','price_usd')]
   for c,k in cols:
    try: v=float(r[k])
    except (TypeError,ValueError): continue
    if v>0: data[r['ticker'],ex,c].append((r['timestamp'],v))
def mins(a,b): return (datetime.datetime.fromisoformat(b)-datetime.datetime.fromisoformat(a)).total_seconds()/60
alltr=[]
for r in ts:
 t,a,b=r['ticker'],r['entry_time'],r['exit_time']
 e,x,m,l,y=map(float,[r['entry_price'],r['exit_price'],r['amount'],r['leverage'],r['pnl']])
 s=1 if r['direction']=='롱' else -1
 ex=ss.get((t,a)); cand=[]
 if ex is None:
  ex=next((ss.get((t,(datetime.datetime.fromisoformat(a)+datetime.timedelta(seconds=d)).isoformat(sep=' '))) for d in (1,2,-1,-2) if (t,(datetime.datetime.fromisoformat(a)+datetime.timedelta(seconds=d)).isoformat(sep=' ')) in ss),None)
 for (tk,src,c),p in data.items():
  if tk!=t or ex and src!=ex:continue
  p.sort(); i=bisect.bisect_left(p,(a,0)); j=bisect.bisect_left(p,(b,0))
  near=min(p[max(i-1,0):i+1],key=lambda q:abs(mins(q[0],a)))
  err=abs(near[1]/e-1)
  cand.append((err,src,c,p[i:j],abs(mins(near[0],a))))
 if cand:
  err,src,c,p,dt=min(cand)
  gap=max([mins(u,v) for u,v in zip([a]+[q[0] for q in p],[q[0] for q in p]+[b])])
  if gap>120 and src=='binance':
   import os
   h=f'history_binance/binance_{t}_1h.csv'
   if os.path.exists(h):
    gaps=[(u,v) for u,v in zip([a]+[q[0] for q in p],[q[0] for q in p]+[b]) if mins(u,v)>120]
    added=[]
    for bar in rows(h):
     z=bar['ts_kst'].replace('T',' ')
     for u,v in gaps:
      if u<=z and mins(z,v)>=60:
       added.append((z,float(bar['low' if s==1 else 'high'])))
       break
    p=sorted(p+added)
    gap=max(mins(u,v) for u,v in zip([a]+[q[0] for q in p],[q[0] for q in p]+[b]))
    print('hourly fallback',t,len(added))
  print(t,ex,src,c,len(p),round(err*100,1),round(dt),round(gap),y)
  if err<.04 and dt<=25 and p and gap<=120:
   alltr.append((r,t,e,x,m,l,y,s,p))
 else: print('missing',t,ex,y)
print('baseline all',len(ts),sum(float(r['pnl']) for r in ts))
for label,rr in [('all',alltr),('long',[q for q in alltr if q[7]==1]),('short',[q for q in alltr if q[7]==-1])]:
 for mode in ['price','roi']:
  out=[]
  for k in [None]+[i/2 for i in range(1,61 if mode=='price' else 181)]:
   n=w=0; total=loss=0; changes=[]
   for r,t,e,x,m,l,y,s,p in rr:
    hit=None
    if k is not None:
     th=k/100/(l if mode=='roi' else 1)
     hit=next((v for _,v in p if s*(v/e-1)<=-th),None)
    z=y if hit is None else m*l*s*(hit*(1-s*.007)/e-1)
    if hit is not None:
     n+=1;w+=y>0;changes.append((t,round(z-y,2)))
    total+=z;loss+=min(z,0)
   out.append((round(total,2),k,n,w,round(loss,2),changes))
  print(label,mode,len(rr),'base',out[0],'best',sorted(out,key=lambda q:q[0],reverse=True)[:4])
  if label=='all': print('selected',[q[:5] for q in out if q[1] in ([2,3,4,5,6,7,8,9,10,12,15,20] if mode=='price' else [10,15,20,25,30,35,40,45,50,60,70,80])])
