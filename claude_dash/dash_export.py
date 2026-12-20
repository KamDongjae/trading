# 모의 계좌 대시보드용 CSV 만들기 (점검 루틴이 실행)
# 사용: python dash_export.py <claude_view 폴더> <출력 폴더> [이전 equity.csv]
import csv, json, sys, os, datetime as D
src, out = sys.argv[1], sys.argv[2]
prev_eq = sys.argv[3] if len(sys.argv) > 3 else None
os.makedirs(out, exist_ok=True)
def f(x):
    try: return float(x)
    except: return 0.0
lines = open(os.path.join(src, 'server_account.csv'), encoding='utf-8-sig').read().splitlines()
head = {}
pi = len(lines)
for k, l in enumerate(lines):
    if l.startswith('positions'): pi = k; break
    p = l.split(',', 1)
    if len(p) == 2: head[p[0]] = p[1]
pos = list(csv.DictReader(lines[pi:])) if pi < len(lines) else []
cash = f(head.get('balance')); seed = f(head.get('bank_total_deposit')) or 1000.0
ts = head.get('ts', '')
margin = sum(f(p['amount']) for p in pos); upnl = sum(f(p['pnl']) for p in pos)
total = cash + margin + upnl
th = list(csv.DictReader(open(os.path.join(src, 'trade_history_usd.csv'), encoding='utf-8-sig')))
real = sum(f(t['pnl']) for t in th); wins = sum(f(t['pnl']) > 0 for t in th)
liq = sum('강제청산' in t['type'] for t in th)
DIR = {'long': '롱', 'short': '숏', '롱': '롱', '숏': '숏'}
with open(os.path.join(out, 'summary.csv'), 'w', newline='', encoding='utf-8') as o:
    w = csv.writer(o)
    w.writerow(['기준시각', '총자산', '시드', '시드대비_usd', '시드대비_pct', '현금', '증거금', '미실현', '미실현_pct', '정리건수', '승', '실현손익', '강제청산', '보유수'])
    w.writerow([ts, round(total, 2), seed, round(total - seed, 2), round((total - seed) / seed * 100, 2), round(cash, 2), round(margin, 2), round(upnl, 2),
                round(upnl / margin * 100, 2) if margin else 0, len(th), wins, round(real, 2), liq, len(pos)])
with open(os.path.join(out, 'positions.csv'), 'w', newline='', encoding='utf-8') as o:
    w = csv.writer(o)
    w.writerow(['종목', '방향', '증거금', '레버리지', '진입시각', '손익', '손익률'])
    for p in sorted(pos, key=lambda p: -f(p['pnl_rate_pct'])):
        w.writerow([p['positions'], DIR.get(p['type'], p['type']), f(p['amount']), p['leverage'], p['entry_time'], f(p['pnl']), f(p['pnl_rate_pct'])])
with open(os.path.join(out, 'trades.csv'), 'w', newline='', encoding='utf-8') as o:
    w = csv.writer(o)
    w.writerow(['정리시각', '종목', '방향', '구분', '증거금', '손익', '손익률', '진입시각'])
    for t in sorted(th, key=lambda t: t['exit_time'], reverse=True):
        w.writerow([t['exit_time'], t['ticker'], DIR.get(t['direction'], t['direction']), t['type'], f(t['amount']), f(t['pnl']), f(t['pnl_rate_pct']), t['entry_time']])
rows = []
if prev_eq and os.path.exists(prev_eq):
    rows = list(csv.DictReader(open(prev_eq, encoding='utf-8-sig')))
if ts and not any(r['기준시각'] == ts for r in rows):
    rows.append({'기준시각': ts, '총자산': round(total, 2), '시드대비_pct': round((total - seed) / seed * 100, 2)})
rows = rows[-2000:]
with open(os.path.join(out, 'equity.csv'), 'w', newline='', encoding='utf-8') as o:
    w = csv.DictWriter(o, fieldnames=['기준시각', '총자산', '시드대비_pct']); w.writeheader(); w.writerows(rows)
print('ok', ts, round(total, 2), len(pos), len(th), len(rows))
