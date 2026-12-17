# -*- coding: utf-8 -*-
"""live_tab.py — trading_client.py 의 '실전' 탭 (바이낸스 USDT-M 선물 계좌 조회 + 수동 주문)

⚠️ 이 파일은 실제 돈으로 주문한다.

[2026-12-15 사용자 요청]
- API 키 등록 팝업 → binance_api_key.txt 저장(첫 줄 API 키, 둘째 줄 시크릿) → 켤 때마다 자동으로 불러옴
    윈도우: D:\\binance_api_key.txt / 안드로이드: /storage/emulated/0/Documents/binance_api_key.txt
  live_trader.py 와 같은 파일·같은 형식이라 한 번 등록하면 둘 다 쓴다.
- 깃: 윈도우는 저장소 밖이고, .gitignore 에 binance_api_key.txt 가 있어 어느 폴더에 있어도 안 올라간다.
- 키는 화면·로그·claude_view 어디에도 쓰지 않는다.
- 수동 주문: 시장가·격리 마진. 클라이언트 아래쪽 티커/금액/배율 칸과 롱·숏·청산 버튼을 그대로 쓰고, 확인창에서 '예'를 눌러야 나간다.
- 자동 주문(기본 꺼짐): 바이낸스 탭 점수 판정 / 예측 탭 신호를 각각 따로 켠다. 모의 자동진입과 설정·기록이 완전히 별개.
  신호 찾기는 trading_client.py 가 하고(모의와 같은 신호), 여기서는 실전 설정으로 주문만 한다.
- 자동 정리: 여기서 연 포지션만 보유 시간(기본 48h)·가격 손절(기본 20%)로 청산. 클라이언트가 켜져 있어야 동작하고,
  꺼진 사이 시간이 지났으면 켜자마자 청산. 다른 데서 연 포지션은 건드리지 않는다.
- 설정·추적 포지션은 live_auto.cfg(JSON), 기록은 live_auto_log.csv — 둘 다 자동 push 대상이 아닌 확장자(저장소가 public).
- 한 PC에서 클라이언트를 여러 개 켜도 하나만 실전 주문을 맡는다(로컬 포트로 잠금). 다른 기기끼리는 못 막는다.
"""
import csv
import json
import math
import os
import re
import socket
import threading
import time
import tkinter as tk
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from tkinter import messagebox, ttk

import live_trader
import sizing_rule
from live_trader import BinanceError, BinanceFutures, floor_step, fmt_qty

KEY_SAVE_FILE = live_trader.KEY_CANDIDATES[0 if os.name == "nt" else 1]
KST = timezone(timedelta(hours=9))
REFRESH_SEC = 10         # 잔고·포지션
INCOME_SEC = 60          # 실현손익(요청 비용이 커서 천천히)
ERROR_RETRY_SEC = 30
INCOME_MAX_PAGES = 10
AUTH_ERRORS = (-2014, -2015, -1022, -2008)   # 키·권한·IP·서명 문제 → 자동 재시도 안 함
MAX_LEVERAGE = 20        # live_trader_gui 수동 주문과 같은 상한
MAX_PRICE_MOVE = 0.01    # 확인창을 띄운 뒤 가격이 이만큼 넘게 움직였으면 주문 안 함
AUTH_RETRY_SEC = 60      # 자동 정리할 포지션이 있으면 키 오류여도 이 간격으로 계속 시도
LOCK_PORT = 47653        # 이 포트를 잡은 클라이언트만 실전 주문을 맡음(프로그램이 꺼지면 바로 풀림)
LIQ_BLOCK_H = live_trader.LIQ_BLOCK_H
SOURCES = {"score": "점수", "cf": "예측"}
AMT_MODES = ("usd", "pct", "rule")       # 1회 증거금: 고정 금액 / 총자산의 % / 사용자 정의(sizing_rule.py, 모의와 같은 문법)
MAX_ENTRY_CASH_PCT = live_trader.MAX_ENTRY_CASH_PCT   # %·사용자 정의 결과가 사용가능 잔고의 이 %를 넘으면 여기까지로 줄임
AUTO_DEFAULT = {"score_on": False, "cf_on": False, "amt_mode": "usd", "margin": 30.0, "pct": 3.0, "rule": "",
                "start_seed": 0.0, "lev": 3, "max_pos": 5,
                "hold_h": 48.0, "stop_pct": 20.0, "skip_bear_long": True, "strong_x2": False}
REALIZED_TYPES = ("REALIZED_PNL", "COMMISSION", "FUNDING_FEE")


def load_keys():
    """저장된 (API 키, 시크릿). 없으면 ("", "")."""
    live_trader.KEY_FILE = next((p for p in live_trader.KEY_CANDIDATES if os.path.exists(p)), KEY_SAVE_FILE)
    return live_trader.load_keys()


def save_keys(key, secret):
    tmp = KEY_SAVE_FILE + ".tmp"
    try:
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(f"{key}\n{secret}\n")
        os.replace(tmp, KEY_SAVE_FILE)
    except OSError:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


def error_text(e):
    code = getattr(e, "code", None)
    if code == -2015:
        return "키 거부(-2015): 키가 틀렸거나, 선물 권한이 없거나, 이 기기 IP가 허용 목록에 없음"
    if code in (-2014, -2008):
        return f"API 키가 올바르지 않음({code})"
    if code == -1022:
        return "시크릿 키가 올바르지 않음(-1022)"
    if code == -1:
        return "바이낸스 연결 실패(네트워크 오류 또는 요청 제한)"
    return re.sub(r"signature=\w+", "signature=***", str(e))[:300]


def fetch_account(api):
    """USDT 지갑 요약 + USDT 무기한·선물 포지션."""
    acc = api._req("GET", "/fapi/v3/account", signed=True)
    usdt = next((a for a in acc.get("assets", []) if a.get("asset") == "USDT"), {})
    positions = []
    for p in api._req("GET", "/fapi/v3/positionRisk", signed=True):
        qty = float(p.get("positionAmt") or 0)
        if not qty or p.get("marginAsset") != "USDT":
            continue
        entry, mark = float(p["entryPrice"]), float(p["markPrice"])
        init = float(p.get("positionInitialMargin") or 0)
        lev = max(1, round(abs(qty) * mark / init)) if init else None
        margin = abs(qty) * entry / lev if lev else None      # 진입 시점 증거금(모의 계좌와 같은 기준)
        upnl = float(p.get("unRealizedProfit") or 0)
        positions.append({
            "symbol": p["symbol"], "side": "long" if qty > 0 else "short", "qty": abs(qty),
            "entry": entry, "mark": mark, "liq": float(p.get("liquidationPrice") or 0),
            "lev": lev, "isolated": float(p.get("isolatedMargin") or 0) > 0,
            "margin": margin, "upnl": upnl, "roi": upnl / margin * 100 if margin else None,
        })
    positions.sort(key=lambda p: -(p["roi"] or 0))
    return {"wallet": float(usdt.get("walletBalance") or 0), "available": float(usdt.get("availableBalance") or 0),
            "upnl": float(usdt.get("unrealizedProfit") or 0), "equity": float(usdt.get("marginBalance") or 0),
            "positions": positions}


def fetch_income(api, now=None):
    """최근 7일 실현손익(USDT, 수수료·펀딩 포함)과 정리 내역(코인·분 단위로 묶음).

    [2026-12-17] page 번호 대신 시각 커서로 이어 받고 중복을 제거한다. 받은 내역은 api 객체에 캐시해서
    다음 조회는 새 내역만 받는다. 한 번에 다 못 받으면 partial=True, 다음 조회가 이어서 받는다."""
    now = now or datetime.now(KST)
    today = int(now.replace(hour=0, minute=0, second=0, microsecond=0).timestamp() * 1000)
    start = int((now - timedelta(days=7)).timestamp() * 1000) + 60_000
    cache = getattr(api, "_income_cache", None)
    if cache is None:
        cache = api._income_cache = {"rows": {}, "cursor": start}
    seen = cache["rows"]
    # 늦게 올라오는 내역을 위해 다 따라잡은 뒤에는 10분 겹쳐서 다시 읽음(중복은 키로 걸러짐)
    cursor = max(start, cache["cursor"] - (600_000 if cache.get("done") else 0))
    cache["done"] = False
    for _ in range(INCOME_MAX_PAGES * 3):
        rows = api._req("GET", "/fapi/v1/income", {"startTime": cursor, "limit": 1000}, signed=True)
        last = cursor
        for r in rows:
            ms = int(r["time"])
            last = max(last, ms)
            key = (r.get("incomeType"), str(r.get("tranId", "")), r.get("symbol"), str(r.get("tradeId", "")),
                   ms, r.get("income"), r.get("asset"))
            seen[key] = r
        cache["cursor"] = last
        if len(rows) < 1000:
            cache["done"] = True
            break
        cursor = last if last > cursor else cursor + 1   # 경계 ms는 다시 포함. 한 ms가 1000건이면 다음 ms로
        cache["cursor"] = cursor
    out = {"today": 0.0, "week": 0.0, "partial": not cache["done"], "closed": []}
    closed = {}
    for key, r in list(seen.items()):
        ms = int(r["time"])
        if ms < start:
            del seen[key]
            continue
        if r.get("asset") != "USDT" or r.get("incomeType") not in REALIZED_TYPES:
            continue
        v = float(r["income"])
        out["week"] += v
        if ms >= today:
            out["today"] += v
        if r["incomeType"] == "REALIZED_PNL":
            k = (ms // 60000, r["symbol"])
            closed[k] = closed.get(k, 0.0) + v
    out["closed"] = [(datetime.fromtimestamp(m * 60, KST), s_, v) for (m, s_), v in sorted(closed.items(), reverse=True)]
    return out


class OrderError(Exception):
    """주문을 넣기 전에 막은 경우(사용자에게 그대로 보여줄 문구)."""


def to_symbol(coin, symbols):
    coin = coin.strip().upper()
    if coin in symbols:
        return coin
    coin = coin.removesuffix("USDT")
    return next((c for c in (f"{coin}USDT", f"1000{coin}USDT", f"1000000{coin}USDT", f"1M{coin}USDT")
                 if c in symbols), None)


def plan_order(api, coin, side, margin, lev, allow_add=False):
    """주문 전 확인용 계산. 거래소 설정이나 주문은 건드리지 않는다."""
    api.load_symbols()
    symbol = to_symbol(coin, api.symbols)
    if not symbol:
        raise OrderError(f"{coin}: 바이낸스 USDT 무기한 선물에 없는 코인이야.")
    positions = api.positions().get(symbol, [])
    existing = next((p for p in positions if p['side'] == side.upper()), None) if allow_add else None
    if positions and existing is None:
        raise OrderError(f"{symbol}: 이미 포지션이 있어. 청산한 뒤에 다시 진입해줘.")
    if existing:
        lev = existing['lev']
        if not lev:
            raise OrderError(f"{symbol}: 기존 포지션 배율을 확인할 수 없어.")
    avail, _ = api.usdt_balance()
    if avail < margin * 1.05:
        raise OrderError(f"사용가능 잔고 {avail:,.2f} USDT — 증거금 {margin:,.2f} + 수수료 여유 5%가 안 돼.")
    info, mark = api.symbols[symbol], api.mark_price(symbol)
    qty = floor_step(margin * lev / mark, info["step"])
    notional = float(qty) * mark
    if qty <= 0 or qty < info["min_qty"] or notional < info["min_notional"]:
        raise OrderError(f"{symbol}: 주문 금액이 최소 주문({info['min_notional']:g} USDT)보다 작아. 증거금이나 배율을 올려줘.")
    if info["max_qty"] > 0 and qty > info["max_qty"]:
        raise OrderError(f"{symbol}: 시장가 최대 수량({fmt_qty(info['max_qty'])})을 넘어. 증거금이나 배율을 낮춰줘.")
    return {"symbol": symbol, "side": side, "lev": lev, "qty": qty, "mark": mark,
            "notional": notional, "margin": notional / lev, "existing": existing}


def entry_margin(cfg, acc, short=False, strong=False, *, cap_cash=True):
    """설정과 지금 계좌로 1회 증거금(USDT) 계산. 총자산 = 지갑잔고 + 미실현 손익."""
    mult = 2 if strong and cfg["strong_x2"] else 1
    if cfg["amt_mode"] == "usd":
        return cfg["margin"] * mult
    if cfg["amt_mode"] == "pct":
        margin = acc["equity"] * cfg["pct"] / 100
    else:
        try:
            margin = sizing_rule.run(cfg["rule"], cfg["start_seed"], acc["equity"], len(acc["positions"]),
                                     int(short), int(strong), cfg["lev"], cash=acc["available"])
        except Exception as e:
            raise OrderError(f"사용자 정의 식 오류: {e}")
    margin *= mult
    if not math.isfinite(margin) or margin < 1:
        raise OrderError(f"계산된 증거금이 {margin:g} USDT라 진입 안 해 (총자산 {acc['equity']:,.2f}).")
    if cap_cash and MAX_ENTRY_CASH_PCT > 0:
        margin = min(margin, acc["available"] * MAX_ENTRY_CASH_PCT / 100)
    return math.floor(margin * 100) / 100


def plan_auto(api, cfg, coin, side, strong):
    """자동 주문: 그 순간 계좌로 증거금을 계산한 뒤 plan_order."""
    acc = fetch_account(api) if cfg["amt_mode"] != "usd" else None
    return plan_order(api, coin, side, entry_margin(cfg, acc, side == "short", strong), cfg["lev"])


def amount_text(cfg):
    return {"usd": f"{cfg['margin']:g} USDT", "pct": f"총자산의 {cfg['pct']:g}%", "rule": "사용자 정의 식"}[cfg["amt_mode"]]


def _filled(res, symbol):
    qty = float(res.get("executedQty") or 0)
    if qty <= 0:
        raise BinanceError(-3, f"{symbol}: 체결된 수량이 없어(상태 {res.get('status')}). 바이낸스에서 확인해줘.")
    return qty, float(res.get("avgPrice") or 0)


def execute_order(api, plan):
    """plan_order 결과대로 격리·배율 설정 후 시장가 진입. (체결 수량, 평균가) 반환."""
    symbol, long_ = plan["symbol"], plan["side"] == "long"
    if abs(api.mark_price(symbol) / plan["mark"] - 1) > MAX_PRICE_MOVE:
        raise OrderError(f"{symbol}: 확인하는 사이 가격이 {MAX_PRICE_MOVE:.0%} 넘게 움직여서 주문 안 넣었어. 다시 눌러줘.")
    api.load_position_mode()
    positions = api.positions().get(symbol, [])
    base = plan.get('existing')
    if base is not None:
        live = next((p for p in positions if p['side'] == base['side']), None)
        if (live is None or live['lev'] != base['lev'] or live['qty'] != base['qty']
                or not math.isclose(live['entry'], base['entry'], rel_tol=1e-9)):
            raise OrderError(f"{symbol}: 확인 중 기존 포지션이 바뀌었어. 다시 확인해줘.")
    else:
        if positions:
            raise OrderError(f"{symbol}: 그 사이 포지션이 생겨서 주문 안 넣었어.")
        api.set_margin_type(symbol, "ISOLATED")
        real = api.set_leverage(symbol, plan["lev"])
        if real != plan["lev"]:
            raise OrderError(f"{symbol}: {plan['lev']}배는 안 되고 {real}배까지 가능해. 주문 안 넣었어.")
    return _filled(api.market_order(symbol, "BUY" if long_ else "SELL", fmt_qty(plan["qty"]),
                                    position_side="LONG" if long_ else "SHORT", client_order_id=plan.get('order_id')), symbol)


def execute_close(api, symbol, side):
    """지금 거래소에 있는 수량 전량을 reduce-only 시장가로 청산. (체결 수량, 평균가) 반환."""
    api.load_position_mode()
    pos = next((p for p in api.positions().get(symbol, []) if p["side"] == side.upper()), None)
    if pos is None:
        raise OrderError(f"{symbol}: 포지션이 이미 없어.")
    return _filled(api.market_order(symbol, "SELL" if side == "long" else "BUY", fmt_qty(Decimal(str(pos["qty"]))),
                                    position_side=side.upper(), reduce_only=True), symbol)


def bot_running():
    """실전 봇(live_trader)이 이 기기에서 돌고 있나 — 같은 점수 신호로 두 번 사지 않게."""
    try:
        with open(live_trader.LOCK_FILE) as f:
            return live_trader._pid_alive(int(f.read().strip() or 0))
    except (OSError, ValueError):
        return False


def exit_text(hold_h, stop_pct):
    parts = ([f"{hold_h:g}시간 뒤"] if hold_h else []) + ([f"가격 {stop_pct:g}% 역행 시"] if stop_pct else [])
    if not parts:
        return "자동 정리 없음 — 직접 청산해야 해."
    return " 또는 ".join(parts) + " 자동 정리 (클라이언트가 켜져 있을 때만)"


def _price(v):
    return f"{v:.6g}" if v else "-"


class LivePanel(tk.Frame):
    def __init__(self, root, font_size, data_dir, ticker_entry, amount_entry, lev_entry):
        super().__init__(root)
        self.root = root
        self.fs = font_size
        self.active = False
        self.api = None
        self._busy = False
        self._gen = 0            # 키가 바뀌면 올려서, 이전 키로 보낸 조회 결과는 버림
        self._results = []       # 백그라운드 스레드 → 화면 스레드
        self._next_at = 0.0
        self._income_at = 0.0
        self._dlg = None
        self._ordering = False   # 주문·청산 하나가 끝날 때까지 다음 주문을 막음(중복 클릭 방지)
        self._positions = {}     # "심볼|방향" -> 포지션
        self._ticker_entry, self._amount_entry, self._lev_entry = ticker_entry, amount_entry, lev_entry
        self._state_file = os.path.join(data_dir, "live_auto.cfg")
        self._log_file = os.path.join(data_dir, "live_auto_log.csv")
        self.cfg = dict(AUTO_DEFAULT)
        self._tracked = {}       # "심볼|방향" -> {t, hold_h, stop_pct, src, entry}: 여기서 연 포지션
        self._liq = {}           # "심볼|방향" -> 강제청산으로 사라진 시각
        self._signals = []       # 주문 차례를 기다리는 자동 신호
        self._closing = set()
        self._picked = None
        self._acc = None         # 마지막으로 조회한 계좌
        self._amount_default = ("", "")   # 아래 금액·배율 칸에 자동으로 채운 값(사용자가 고치면 안 덮음)
        self._close_retry = {}
        self._lock_sock = None
        self._lock_try_at = 0.0
        self._state_ok = False
        self._build()
        self._own()
        self.reload_keys()
        self.root.after(500, self._tick)

    # ── 화면 ──
    def _build(self):
        f, fb = ("Arial", self.fs), ("Arial", self.fs, "bold")
        top = tk.Frame(self)
        top.pack(side="top", fill="x")
        tk.Label(top, text="실전 · 바이낸스 USDT 선물", font=fb, fg="#b36b00").pack(side="left", padx=4)
        tk.Button(top, text="API 키 등록", font=fb, bg="#b36b00", fg="white", padx=8, pady=2,
                  command=self.open_key_dialog).pack(side="left", padx=4, pady=2)
        tk.Button(top, text="새로고침", font=f, padx=6, pady=2, command=self.refresh_now).pack(side="left", padx=2)
        tk.Button(top, text="모두 정리", font=fb, bg="#e04040", fg="white", padx=8, pady=2,
                  command=self.request_close_all).pack(side="left", padx=2)
        self.info_label = tk.Label(self, text="", anchor="w", font=f, fg="#555555")
        self.info_label.pack(side="top", fill="x", padx=4)

        box = tk.Frame(self, bd=1, relief="groove")
        box.pack(side="top", fill="x", padx=4, pady=2)
        self.summary = {}
        for i, (k, label) in enumerate((("equity", "평가금액"), ("wallet", "지갑잔고"), ("available", "사용가능"),
                                        ("upnl", "미실현"), ("today", "오늘 실현"), ("week", "7일 실현"))):
            tk.Label(box, text=label, font=f, fg="#666666").grid(row=i // 3 * 2, column=i % 3, sticky="ew")
            v = tk.Label(box, text="-", font=fb)
            v.grid(row=i // 3 * 2 + 1, column=i % 3, sticky="ew", pady=(0, 3))
            box.grid_columnconfigure(i % 3, weight=1)
            self.summary[k] = v

        self.btn_auto = tk.Button(self, font=fb, fg="white", padx=8, pady=2, command=self.open_auto_dialog)
        self.btn_auto.pack(side="top", fill="x", padx=4, pady=2)
        self.order_info = tk.Label(self, text="아래 실전 롱·숏·청산 버튼 = 실제 주문 (시장가 · 격리 마진)",
                                   anchor="w", font=f, fg="#555555")
        self.order_info.pack(side="top", fill="x", padx=4)

        self.pos_title = tk.Label(self, text="포지션", anchor="w", font=fb)
        self.pos_title.pack(side="top", fill="x", padx=4)
        self.pos_tree = self._tree((("코인", 100), ("방향", 50), ("배율", 80), ("증거금", 80), ("미실현", 80),
                                    ("증거금 대비", 80), ("진입가", 85), ("현재가", 85), ("청산가", 85), ("자동 정리", 130)), 10, True)
        self.pos_tree.bind("<<TreeviewSelect>>", self._pos_selected)
        tk.Label(self, text="최근 7일 정리 내역 (수수료·펀딩 제외)", anchor="w", font=fb).pack(side="top", fill="x", padx=4)
        self.closed_tree = self._tree((("시각", 120), ("코인", 120), ("실현손익", 120)), 6, False)

    def _tree(self, cols, height, expand):
        body = tk.Frame(self)
        body.pack(side="top", fill="both", expand=expand, padx=4, pady=(0, 4))
        tree = ttk.Treeview(body, columns=[c for c, _ in cols], show="headings", selectmode="browse", height=height)
        for c, w in cols:
            tree.heading(c, text=c)
            tree.column(c, width=w, anchor="center")
        sb = ttk.Scrollbar(body, orient="vertical", command=tree.yview)
        tree.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        tree.pack(side="left", fill="both", expand=True)
        tree.tag_configure("up", foreground="#2fa84f")
        tree.tag_configure("down", foreground="#e04040")
        return tree

    def _set_info(self, text, error=False):
        self.info_label.config(text=text, fg="#e04040" if error else "#555555")

    def _clear(self):
        for v in self.summary.values():
            v.config(text="-", fg="black")
        for t in (self.pos_tree, self.closed_tree):
            t.delete(*t.get_children())
        self._positions = {}
        self._acc = None
        self.pos_title.config(text="포지션")

    # ── 조회 ──
    def set_active(self, on):
        """탭이 보이거나, 자동 정리할 포지션이 있을 때만 바이낸스에 조회한다."""
        self.active = on

    def fill_amount(self, *, reset_defaults=False):
        """실전 수동 주문의 기본 금액·배율을 채운다. 계좌 갱신 시 사용자 입력을 보존한다."""
        if not self.active or self._lock_sock is None:
            return
        amount = ""
        if self._acc is not None or self.cfg["amt_mode"] == "usd":
            try:
                amount = f"{entry_margin(self.cfg, self._acc, cap_cash=False):.2f}".rstrip("0").rstrip(".")
            except OrderError:
                pass
        new = (amount, str(self.cfg["lev"]))
        for entry, old, value in zip((self._amount_entry, self._lev_entry), self._amount_default, new):
            current = entry.get()
            if (reset_defaults or current == old) and current != value:
                entry.delete(0, tk.END)
                entry.insert(0, value)
        self._amount_default = new

    def _watching(self):
        return bool(self._tracked) and self._lock_sock is not None

    def reload_keys(self):
        self._gen += 1
        self._busy = False
        self._next_at = self._income_at = 0.0
        self._clear()
        try:
            key, secret = load_keys()
        except Exception as e:
            self.api = None
            self._set_info(f"API 키 파일 읽기 실패: {type(e).__name__} ({live_trader.KEY_FILE})", True)
            return
        self.api = BinanceFutures(key, secret) if key and secret else None
        self._set_info("저장된 API 키 불러옴 · 조회 대기" if self.api else "등록된 API 키 없음 — 'API 키 등록'을 눌러줘")

    def refresh_now(self):
        if self.api is None:
            self.reload_keys()
        self._next_at = self._income_at = 0.0

    def _tick(self):
        # 확인창이 떠 있는 동안에도 자동 정리가 멈추지 않게 다음 차례부터 예약
        self.root.after(500, self._tick)
        try:
            if self._lock_sock is None:
                self._own()
            while self._results:
                handler, args = self._results.pop(0)
                handler(*args)
            now = time.monotonic()
            if (self.active or self._watching()) and self.api is not None and not self._busy and now >= self._next_at:
                self._busy = True
                with_income = self.active and now >= self._income_at
                threading.Thread(target=self._worker, args=(self._gen, self.api, with_income), daemon=True).start()
            if self._signals and not self._ordering:
                self._next_signal()
        except Exception as e:
            print(f"실전 탭 갱신 실패: {error_text(e)}")

    def _worker(self, gen, api, with_income):
        acc = income = err = None
        try:
            acc = fetch_account(api)
            if with_income:
                income = fetch_income(api)
        except Exception as e:
            err = e
        self._results.append((self._show, (gen, acc, income, err)))

    def _show(self, gen, acc, income, err):
        if gen != self._gen:
            return
        self._busy = False
        now = time.monotonic()
        self._next_at = now + ERROR_RETRY_SEC     # 아래 표시 중 예외가 나도 0.5초마다 재조회하지 않게 먼저 잡아둠
        if acc:
            self._manage(acc["positions"])
            self._show_account(acc)
        if income:
            self._income_at = now + INCOME_SEC
            self._show_income(income)
        if err is None:
            self._next_at = now + REFRESH_SEC
            self._set_info(f"정상 · {datetime.now():%H:%M:%S} 갱신 · {REFRESH_SEC}초마다")
        elif getattr(err, "code", None) in AUTH_ERRORS:
            self._next_at = now + AUTH_RETRY_SEC if self._watching() else float("inf")
            self._clear()
            self._set_info(error_text(err) + " — 고친 뒤 '새로고침'", True)
        else:
            self._set_info(f"{error_text(err)} · {ERROR_RETRY_SEC}초 뒤 재시도 · 표시값은 이전 조회", True)

    def _put(self, k, v, signed=False, suffix=""):
        self.summary[k].config(text=(f"{v:+,.2f}" if signed else f"{v:,.2f}") + suffix,
                               fg="black" if not signed else ("#2fa84f" if v >= 0 else "#e04040"))

    def _show_account(self, a):
        self._acc = a
        for k in ("equity", "wallet", "available"):
            self._put(k, a[k])
        self._put("upnl", a["upnl"], True)
        self.pos_title.config(text=f"포지션 ({len(a['positions'])})")
        t = self.pos_tree
        selected = t.selection()      # 10초마다 표를 다시 그려도 고른 줄은 유지
        t.delete(*t.get_children())
        self._positions = {f"{p['symbol']}|{p['side']}": p for p in a["positions"]}
        for iid, p in self._positions.items():
            lev = f"{'격리' if p['isolated'] else '교차'} {p['lev']}x" if p["lev"] else "-"
            t.insert("", "end", iid=iid, tags=("up" if p["upnl"] >= 0 else "down",), values=[
                p["symbol"], "롱" if p["side"] == "long" else "숏", lev,
                f"{p['margin']:,.2f}" if p["margin"] else "-", f"{p['upnl']:+,.2f}",
                f"{p['roi']:+.1f}%" if p["roi"] is not None else "-",
                _price(p["entry"]), _price(p["mark"]), _price(p["liq"]), self._exit_cell(iid)])
        t.selection_set([i for i in selected if i in self._positions])
        self.fill_amount()

    def _show_income(self, r):
        suffix = " (일부)" if r["partial"] else ""
        self._put("today", r["today"], True, suffix)
        self._put("week", r["week"], True, suffix)
        t = self.closed_tree
        t.delete(*t.get_children())
        for when, symbol, v in r["closed"][:100]:
            t.insert("", "end", tags=("up" if v >= 0 else "down",),
                     values=[f"{when:%m-%d %H:%M}", symbol, f"{v:+,.2f}"])

    def _exit_cell(self, key):
        t = self._tracked.get(key)
        if t is None:
            return "안 함"
        parts = [f"{datetime.fromtimestamp(t['t'] + t['hold_h'] * 3600):%m-%d %H:%M}"] if t["hold_h"] else []
        if t["stop_pct"]:
            parts.append(f"-{t['stop_pct']:g}%")
        addition = t.get('loss_add')
        if addition:
            parts.append('물타기 1회' if addition.get('filled_qty') else '물타기 확인 중')
        return " / ".join(parts) or "안 함"

    # ── 저장·잠금 ──
    def _own(self):
        """이 클라이언트가 실전 주문 담당인지. 처음 잡았을 때 저장된 설정·포지션을 읽는다."""
        if self._lock_sock is not None:
            return True
        now = time.monotonic()
        if now < self._lock_try_at:
            return False
        self._lock_try_at = now + 5
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            sock.bind(("127.0.0.1", LOCK_PORT))
        except OSError:
            sock.close()
            self._refresh_auto_button()
            return False
        self._lock_sock = sock
        self._load_state()
        self._refresh_auto_button()
        return True

    def _load_state(self):
        try:
            if os.path.exists(self._state_file):
                with open(self._state_file, encoding="utf-8") as f:
                    d = json.load(f)
                self.cfg.update({k: v for k, v in d["cfg"].items() if k in AUTO_DEFAULT})
                self._tracked, self._liq = d["tracked"], d["liq"]
            self._state_ok = True
        except Exception as e:
            # 추적 포지션을 잃지 않게 덮어쓰지 않고 실전 주문을 막는다
            print(f"실전 자동주문 설정 읽기 실패: {e}")
            self._set_order_info(f"{self._state_file} 읽기 실패 — 실전 진입을 막았어. 파일을 확인해줘.", "#e04040")

    def _save_state(self):
        live_trader.atomic_write_json(self._state_file,
                                      {"cfg": self.cfg, "tracked": self._tracked, "liq": self._liq})

    def _try_save(self):
        try:
            self._save_state()
        except OSError as e:
            print(f"실전 자동주문 상태 저장 실패: {e}")

    def _log(self, src, what, status, msg):
        try:
            new = not os.path.exists(self._log_file)
            with open(self._log_file, "a", newline="", encoding="utf-8-sig" if new else "utf-8") as f:
                w = csv.writer(f)
                if new:
                    w.writerow(("time", "source", "target", "status", "message"))
                w.writerow((f"{datetime.now():%Y-%m-%d %H:%M:%S}", src, what, status, msg))
        except OSError as e:
            print(f"실전 주문 기록 실패: {e}")

    def _set_order_info(self, text, color="#555555"):
        self.order_info.config(text=f"{datetime.now():%H:%M:%S} {text}", fg=color)

    # ── 주문 공통 ──
    def _order_ready(self):
        """수동 주문을 시작해도 되면 현재 API."""
        why = None
        if self.api is None:
            why = "먼저 실전 탭에서 API 키를 등록해줘."
        elif not self._own():
            why = "다른 클라이언트 창이 실전 주문을 맡고 있어. 그 창에서 하거나, 그 창을 끄고 5초 뒤에 다시 해줘."
        elif self._ordering:
            why = "앞 주문을 처리 중이야. 잠깐 뒤에 다시 눌러줘."
        if why:
            messagebox.showwarning("실전 주문", why)
            return None
        return self.api

    def _order_end(self, text, color="#555555"):
        self._ordering = False
        self._after_order(text, color)

    def _after_order(self, text, color):
        self._set_order_info(text, color)
        self._gen += 1                            # 주문 전에 시작한 조회 결과는 버리고 바로 다시 조회
        self._busy = False
        self._next_at = self._income_at = 0.0

    def _order_run(self, fn, args, done):
        """fn(*args) 를 백그라운드에서 돌리고 화면 스레드에서 done(결과, 오류)."""
        def work():
            res = err = None
            try:
                res = fn(*args)
            except Exception as e:
                err = e
            self._results.append((done, (res, err)))
        threading.Thread(target=work, daemon=True).start()

    @staticmethod
    def _why(err):
        return str(err) if isinstance(err, OrderError) else error_text(err)

    def _place(self, api, plan, src):
        """추적 목록에 먼저 저장하고 주문 — 주문 직후 프로그램이 꺼져도 자동 정리를 잊지 않게."""
        key = f"{plan['symbol']}|{plan['side']}"
        what = f"{plan['symbol']} {'롱' if plan['side'] == 'long' else '숏'}"
        self._tracked[key] = {"t": time.time(), "hold_h": self.cfg["hold_h"], "stop_pct": self.cfg["stop_pct"],
                              "src": src, "entry": None, "account": live_trader.account_token(api),
                              "initial_leverage": plan['lev']}
        try:
            self._save_state()
        except OSError as e:
            self._tracked.pop(key, None)
            self._entry_done(src, what, key, None, OrderError(f"상태 파일 저장 실패({e.strerror}) — 주문 안 넣었어."))
            return
        self._set_order_info(f"[{src}] {what} 주문 중...", "#b36b00")
        self._order_run(execute_order, (api, plan),
                        lambda res, err: self._entry_done(src, what, key, res, err, plan))

    def _entry_done(self, src, what, key, res, err, plan=None):
        if err is None:
            qty, price = res
            if key in self._tracked:
                self._tracked[key]["entry"] = price or None
                self._tracked[key]["qty"] = qty
                self._tracked[key]["initial_margin"] = qty * price / plan['lev']
            self._try_save()
            msg = f"수량 {qty:g} · 평균가 {_price(price)} · {plan['lev']}배 · 증거금 약 {plan['margin']:,.2f}"
            self._log(src, what, "진입", msg)
            self._order_end(f"[{src}] {what} 진입 체결 · {msg}", "#2fa84f")
            return
        # OrderError·거래소 거절이면 주문이 없는 게 확실 → 추적 해제. 그 외(체결 여부 모름)는 남겨 두고 실제 포지션으로 판단
        unknown = not isinstance(err, OrderError) and getattr(err, "code", -3) == -3
        if not unknown:
            self._tracked.pop(key, None)
            self._try_save()
        title = f"{what} 진입 {'결과 확인 필요' if unknown else '실패'}"
        self._log(src, what, "확인 필요" if unknown else "실패", self._why(err))
        self._order_end(f"[{src}] {title}: {self._why(err)}", "#e04040")
        if src == "수동":
            messagebox.showerror(title, self._why(err))

    # ── 수동 주문 (클라이언트 아래쪽 입력칸·버튼) ──
    def _pos_selected(self, event=None):
        """포지션 줄을 누르면 아래 티커 칸에 채움."""
        selected = self.pos_tree.selection()
        p = self._positions.get(selected[0]) if selected else None
        if p is not None and self._picked != selected[0]:
            self._ticker_entry.delete(0, tk.END)
            self._ticker_entry.insert(0, p["symbol"].removesuffix("USDT"))
        self._picked = selected[0] if selected else None

    def request_order(self, side):
        coin = self._ticker_entry.get().strip().upper()
        try:
            margin, lev = float(self._amount_entry.get()), int(self._lev_entry.get())
        except ValueError:
            margin = lev = 0
        if not coin or not math.isfinite(margin) or margin <= 0 or not 1 <= lev <= MAX_LEVERAGE:
            messagebox.showwarning("실전 주문", f"티커, 금액(0보다 큰 숫자), 배율(1~{MAX_LEVERAGE} 정수)을 확인해줘.")
            return
        api = self._order_ready()
        if api is None:
            return
        if not self._state_ok:
            messagebox.showerror("실전 주문", f"{self._state_file} 을 못 읽어서 진입을 막았어. 파일을 확인해줘.")
            return
        self._ordering = True
        self._set_order_info(f"{coin} 주문 확인 중...", "#b36b00")
        self._order_run(plan_order, (api, coin, side, margin, lev, True),
                        lambda plan, err: self._confirm_order(api, plan, err))

    def _confirm_order(self, api, plan, err):
        if err is not None:
            self._order_end(f"주문 안 함: {self._why(err)}", "#e04040")
            messagebox.showerror("주문 안 함", self._why(err))
            return
        name = "롱" if plan["side"] == "long" else "숏"
        base = plan.get('existing')
        margin_label = "기존 포지션에 추가" if base else "격리"
        detail = (f"기존 수량 {base['qty']:g} · 기존 배율 {base['lev']}배 적용" if base else
                  exit_text(self.cfg['hold_h'], self.cfg['stop_pct']))
        ok = messagebox.askyesno(
            "실전 주문 확인",
            f"⚠️ 실제 돈으로 나가는 주문이야.\n\n{plan['symbol']} {name} · {plan['lev']}배 · {margin_label} · 시장가\n"
            f"증거금 약 {plan['margin']:,.2f} USDT (주문 금액 {plan['notional']:,.2f} USDT)\n"
            f"수량 {fmt_qty(plan['qty'])} · 현재가 {_price(plan['mark'])}\n\n"
            f"{detail}\n주문할까?", icon="warning", default=messagebox.NO)
        if not ok or api is not self.api:
            self._order_end("주문 취소함")
            return
        if base:
            self._place_manual_add(api, plan)
        else:
            self._place(api, plan, "수동")

    def _place_manual_add(self, api, plan):
        base = plan['existing']
        key = f"{plan['symbol']}|{plan['side']}"
        if key in self._closing:
            self._order_end(f"{key} 청산 중 · 추가 진입 생략", '#e04040')
            return
        tracked = self._tracked.get(key)
        account = live_trader.account_token(api)
        plan['order_id'] = live_trader.new_loss_add_id()
        if tracked and tracked.get('account') in (None, account):
            automatic = tracked.get('loss_add')
            if tracked.get('manual_add') or (automatic and not automatic.get('applied') and
                    (automatic.get('filled_qty') or base['qty'] > tracked.get('qty', base['qty']))):
                self._order_end(f"{key} 이전 추가 주문 확인 중", '#b36b00')
                return
            tracked['manual_add'] = {'id': plan['order_id'], 'account': account, 'base_qty': base['qty']}
            try:
                self._save_state()
            except OSError as exc:
                tracked.pop('manual_add')
                self._order_end(f"추가 진입 상태 저장 실패: {exc}", '#e04040')
                return
        else:
            tracked = None

        def done(res, err):
            if err is None:
                if tracked is not None:
                    tracked['manual_add']['filled_qty'] = res[0]
                    self._try_save()
                detail = f"추가 수량 {res[0]:g} · 체결가 {_price(res[1])}"
                self._log('수동', key, '추가 진입', detail)
                self._order_end(f"{key} 추가 진입 체결 · {detail}", '#2fa84f')
                return
            code = getattr(err, 'code', None)
            if tracked is not None and (isinstance(err, OrderError) or
                    (isinstance(code, int) and code < -1 and code not in (-3, -1000, -1001, -1006, -1007))):
                tracked.pop('manual_add', None)
                self._try_save()
            detail = self._why(err)
            self._log('수동', key, '추가 진입 확인 필요', detail)
            self._order_end(f"{key} 추가 진입 결과 · {detail}", '#e04040')
        self._order_run(execute_order, (api, plan), done)

    def request_close(self):
        coin = self._ticker_entry.get().strip().upper()
        symbol = to_symbol(coin, {p["symbol"] for p in self._positions.values()}) if coin else None
        keys = [k for k, p in self._positions.items() if p["symbol"] == symbol]
        if len(keys) > 1:      # 헤지 모드로 롱·숏을 둘 다 들고 있으면 표에서 고른 쪽
            keys = [k for k in keys if k in self.pos_tree.selection()]
        if len(keys) != 1:
            messagebox.showinfo("실전 청산", "청산할 실전 포지션을 표에서 누르거나 티커 칸에 넣어줘.")
            return
        key = keys[0]
        p = self._positions[key]
        api = self._order_ready()
        if api is None:
            return
        name = "롱" if p["side"] == "long" else "숏"
        if not messagebox.askyesno(
                "실전 청산 확인",
                f"⚠️ 실제 포지션을 시장가로 전량 청산해.\n\n{p['symbol']} {name} · 수량 {p['qty']:g}\n"
                f"미실현 손익 약 {p['upnl']:+,.2f} USDT\n\n청산할까?", icon="warning", default=messagebox.NO) \
                or api is not self.api:
            return
        if key in self._closing:
            messagebox.showinfo("실전 청산", "이미 청산 중이야.")
            return
        self._close(key, "수동", "사용자 청산")

    def request_close_all(self):
        """[2026-12-17] 확인창에 띄운 실전 포지션을 전부 시장가 청산."""
        api = self._order_ready()
        if api is None:
            return
        snap = {k: p for k, p in self._positions.items() if k not in self._closing}
        if not snap:
            messagebox.showinfo("모두 정리", "정리할 실전 포지션이 없어.")
            return
        lines = [f"{p['symbol']} {'롱' if p['side'] == 'long' else '숏'}  {p['upnl']:+,.2f}" for p in snap.values()]
        more = f"\n… 외 {len(lines) - 15}개" if len(lines) > 15 else ""
        if not messagebox.askyesno(
                "실전 모두 정리 확인",
                f"⚠️ 실제 포지션 {len(snap)}개를 전부 시장가로 청산해.\n\n" + "\n".join(lines[:15]) + more +
                f"\n\n미실현 손익 합계 약 {sum(p['upnl'] for p in snap.values()):+,.2f} USDT\n"
                "자동주문이 켜져 있으면 다음 신호에 다시 진입할 수 있어.\n\n모두 청산할까?",
                icon="warning", default=messagebox.NO) or api is not self.api:
            return
        if self._ordering:      # 확인창이 떠 있는 동안 자동 주문이 시작됐을 수 있음
            messagebox.showwarning("모두 정리", "방금 다른 주문이 시작됐어. 끝난 뒤에 다시 눌러줘.")
            return
        keys = [k for k in snap if k not in self._closing]
        if not keys:
            return
        for _, source, ticker, side, _strong in self._signals:   # 정리 직후 대기 신호로 다시 사지 않게
            self._auto_skip(source, ticker, side, "모두 정리로 취소")
        self._signals.clear()
        self._ordering = True
        self._closing.update(keys)
        self._set_order_info(f"[수동] {len(keys)}개 모두 정리 중...", "#b36b00")

        def work():
            out = []
            for key in keys:      # 하나가 실패해도 나머지는 계속
                try:
                    out.append((key, execute_close(api, *key.split("|")), None))
                except Exception as e:
                    out.append((key, None, e))
            return out
        self._order_run(work, (), lambda res, err: self._close_all_done(keys, res, err))

    def _close_all_done(self, keys, results, err):
        self._closing.difference_update(keys)
        failed = []
        for key, res, e in results or [(k, None, err) for k in keys]:
            symbol, side = key.split("|")
            what = f"{symbol} {'롱' if side == 'long' else '숏'}"
            if e is None:
                self._tracked.pop(key, None)
                self._log("수동", what, "청산", f"모두 정리 · 수량 {res[0]:g} · 평균가 {_price(res[1])}")
            else:
                self._close_retry[key] = time.time() + 60
                self._log("수동", what, "청산 실패", f"모두 정리 · {self._why(e)}")
                failed.append(f"{what}: {self._why(e)}")
        self._try_save()
        done = len(keys) - len(failed)
        self._order_end(f"[수동] 모두 정리 · {done}개 청산" + (f" · {len(failed)}개 실패" if failed else ""),
                        "#e04040" if failed else "#2fa84f")
        if failed:
            messagebox.showerror("모두 정리 — 일부 실패", f"{done}개 청산, {len(failed)}개 실패\n\n" + "\n".join(failed[:15]))

    # ── 청산·자동 정리 ──
    def _close(self, key, src, why):
        symbol, side = key.split("|")
        self._closing.add(key)
        self._set_order_info(f"[{src}] {symbol} 청산 중... ({why})", "#b36b00")
        self._order_run(execute_close, (self.api, symbol, side), lambda res, err: self._close_done(key, src, why, res, err))

    def _close_done(self, key, src, why, res, err):
        symbol, side = key.split("|")
        what = f"{symbol} {'롱' if side == 'long' else '숏'}"
        self._closing.discard(key)
        if err is None:
            self._tracked.pop(key, None)
            self._try_save()
            msg = f"{why} · 수량 {res[0]:g} · 평균가 {_price(res[1])}"
            self._log(src, what, "청산", msg)
            self._after_order(f"[{src}] {what} 청산 체결 · {msg}", "#2fa84f")
            return
        self._close_retry[key] = time.time() + 60
        self._log(src, what, "청산 실패", f"{why} · {self._why(err)}")
        self._after_order(f"[{src}] {what} 청산 실패: {self._why(err)}", "#e04040")
        if src == "수동":
            messagebox.showerror(f"{what} 청산 실패", self._why(err))

    def _start_loss_add(self, key, tracked, pos):
        order_id = live_trader.new_loss_add_id()
        tracked['loss_add'] = {'id': order_id}
        try:
            self._save_state()
        except OSError as exc:
            tracked.pop('loss_add')
            tracked['add_retry_at'] = time.time() + ERROR_RETRY_SEC
            self._log('자동 물타기', key, '건너뜀', f'상태 저장 실패: {exc}')
            return False
        self._ordering = True
        self._set_order_info(f"{pos['symbol']} 자동 물타기 1회 주문 중", '#b36b00')
        args = (self.api, pos['symbol'], pos['side'].upper(), tracked['initial_margin'],
                tracked['initial_leverage'], tracked['entry'], tracked['qty'], order_id)
        self._order_run(live_trader.execute_loss_add, args,
                        lambda res, err: self._loss_add_done(key, tracked, res, err))
        return True

    def _loss_add_done(self, key, tracked, res, err):
        if isinstance(err, live_trader.LossAddUnavailable):
            tracked.pop('loss_add', None)
            tracked['add_retry_at'] = time.time() + ERROR_RETRY_SEC
            status, detail = '건너뜀', str(err)
        elif err is not None:
            status, detail = '확인 필요', self._why(err)
        else:
            qty = float(res.get('executedQty') or 0)
            if qty > 0:
                tracked['loss_add']['filled_qty'] = qty
                status, detail = '체결', f"수량 {qty:g} · 평균가 {_price(float(res.get('avgPrice') or 0))}"
            else:
                status, detail = '미체결', str(res.get('status') or '상태 미확인')
        self._try_save()
        self._log('자동 물타기', key, status, detail)
        self._order_end(f"{key} 자동 물타기 {status} · {detail}", '#2fa84f' if status == '체결' else '#b36b00')

    def _recover_add(self, key, tracked, field, res, err):
        self._ordering = False
        if err is None and self._tracked.get(key) is tracked:
            qty = float(res.get('executedQty') or 0)
            if qty > 0:
                tracked[field]['filled_qty'] = qty
                self._try_save()
                self._log('수동' if field == 'manual_add' else '자동 물타기', key, '체결 확인', f'수량 {qty:g}')

    def _manage(self, positions):
        """방금 조회한 실제 포지션으로 추적 목록을 맞추고, 시간·손절에 걸린 것을 청산한다."""
        if self._lock_sock is None:
            return
        now, live, changed = time.time(), {f"{p['symbol']}|{p['side']}": p for p in positions}, False
        account = live_trader.account_token(self.api)
        for key, t in list(self._tracked.items()):
            if key in self._closing:
                continue
            p = live.get(key)
            if p is None:     # 조회 누락일 수 있으니 90초 넘게 3번 연속 안 보여야 지움
                t["miss"] = t.get("miss", 0) + 1
                t.setdefault("miss_at", now)
                if t["miss"] >= 3 and now - t["miss_at"] >= 90:
                    del self._tracked[key]
                    changed = True
                    liquidated = (t.get("roi") or 0) <= -live_trader.LIQ_DETECT_PCT
                    if liquidated:
                        self._liq[key] = now
                    self._log("정리", key, "사라짐", "강제청산으로 봄" if liquidated else "다른 곳에서 청산된 것으로 봄")
                continue
            t.pop("miss", None)
            t.pop("miss_at", None)
            t["roi"] = p["roi"]
            field = 'manual_add' if t.get('manual_add') else 'loss_add'
            addition = t.get(field)
            if addition and not addition.get('applied') and addition.get('account', t.get('account')) == account:
                if self._ordering:
                    continue
                base_qty = addition['base_qty'] if field == 'manual_add' else t['qty']
                filled_qty = addition.get('filled_qty')
                if filled_qty and math.isclose(p['qty'], base_qty + filled_qty, rel_tol=1e-9):
                    t.update(entry=p['entry'], qty=p['qty'])
                    if field == 'manual_add':
                        t.pop(field)
                    else:
                        addition['applied'] = True
                    changed = True
                elif not filled_qty and p['qty'] > base_qty:
                    # Restart or timeout after the market order. Only look up the original ID.
                    self._ordering = True
                    self._order_run(self.api.query_order, (p['symbol'], addition['id']),
                                    lambda res, err, k=key, tr=t, f=field: self._recover_add(k, tr, f, res, err))
                    continue
                elif filled_qty and math.isclose(p['qty'], base_qty, rel_tol=1e-9):
                    # The position snapshot has not caught up with the confirmed fill yet.
                    continue
            if not t["entry"]:
                t["entry"] = p["entry"]
                changed = True
            elif abs(p["entry"] / t["entry"] - 1) > 0.001:
                del self._tracked[key]
                changed = True
                msg = "진입가가 바뀜(다른 곳에서 추가·재진입) → 자동 정리 안 함"
                self._log("정리", key, "추적 해제", msg)
                self._set_order_info(f"{key.split('|')[0]} {msg}", "#e04040")
                continue
            expired = t['hold_h'] and now - t['t'] >= t['hold_h'] * 3600
            if (not expired and not self._ordering and self._state_ok and not t.get('loss_add') and not t.get('manual_add')
                    and t.get('account') == account and t.get('initial_margin', 0) > 0
                    and math.isclose(p['qty'], t.get('qty', 0), rel_tol=1e-9)
                    and now >= t.get('add_retry_at', 0) and p['roi'] is not None
                    and p['roi'] <= live_trader.LOSS_ADD_ROI_PCT + 1e-9):
                if self._start_loss_add(key, t, p):
                    continue
            gain = (p["mark"] / p["entry"] - 1) * (100 if p["side"] == "long" else -100)
            why = None
            if t["stop_pct"] and gain <= -t["stop_pct"]:
                why = f"손절({gain:.1f}%)"
            elif t["hold_h"] and now - t["t"] >= t["hold_h"] * 3600:
                why = f"{t['hold_h']:g}시간 경과"
            if why and now >= self._close_retry.get(key, 0):
                self._close(key, "자동 정리", why)
        if changed:
            self._try_save()

    # ── 자동 주문 (신호는 trading_client 가 넘겨줌) ──
    def auto_on(self, source):
        return bool(self.cfg[f"{source}_on"]) and self.api is not None and self._lock_sock is not None and self._state_ok

    def auto_signal(self, source, ticker, side, block="", strong=False):
        """새 신호 하나. block 이 있으면(상장일·레짐 등 클라이언트 필터) 기록만 하고 건너뛴다."""
        if block:
            self._auto_skip(source, ticker, side, block)
        else:
            self._signals.append((time.time(), source, ticker, side, strong))

    def _auto_skip(self, source, ticker, side, why):
        what = f"{ticker} {'롱' if side == 'long' else '숏'}"
        self._log(SOURCES[source], what, "건너뜀", why)
        self._set_order_info(f"[{SOURCES[source]}] {what} 건너뜀: {why}")

    def _next_signal(self):
        at, source, ticker, side, strong = self._signals.pop(0)
        why = None
        if not self.auto_on(source):
            why = "실전 자동주문 꺼짐"
        elif time.time() - at > live_trader.MAX_SIGNAL_AGE_MIN * 60:
            why = "신호가 오래됨"
        elif sum(t["src"] != "수동" for t in self._tracked.values()) >= self.cfg["max_pos"]:
            why = f"자동 포지션 최대 {self.cfg['max_pos']}개"
        elif bot_running():
            why = "실전 봇(live_trader)이 켜져 있음 — 중복 주문 방지"
        if why:
            self._auto_skip(source, ticker, side, why)
            return
        api = self.api
        self._ordering = True

        def planned(plan, err):
            if err is None and api is self.api and self.auto_on(source):
                until = self._liq.get(f"{plan['symbol']}|{side}", 0) + LIQ_BLOCK_H * 3600
                if until <= time.time():
                    self._place(api, plan, SOURCES[source])
                    return
                err = OrderError(f"강제청산 후 {LIQ_BLOCK_H:g}h 차단(~{datetime.fromtimestamp(until):%m-%d %H:%M})")
            self._ordering = False
            self._auto_skip(source, ticker, side, self._why(err) if err else "실전 자동주문 꺼짐")
        self._order_run(plan_auto, (api, dict(self.cfg), ticker, side, strong), planned)

    def _refresh_auto_button(self):
        if self._lock_sock is None:
            self.btn_auto.config(text="다른 클라이언트 창이 실전 주문 담당 중", bg="#888888")
            return
        c = self.cfg
        on = c["score_on"] or c["cf_on"]
        text = f"실전 자동주문 설정 · 점수 {'ON' if c['score_on'] else 'OFF'} · 예측 {'ON' if c['cf_on'] else 'OFF'}"
        if on:
            text += f" · {amount_text(c)} × {c['lev']}배 · 최대 {c['max_pos']}개"
        self.btn_auto.config(text=text, bg="#c0392b" if on else "#555555")

    def open_auto_dialog(self):
        if not self._own() or not self._state_ok:
            messagebox.showwarning("실전 자동주문", "다른 클라이언트 창이 실전 주문을 맡고 있거나, 설정 파일을 못 읽었어.")
            return
        if self._dlg is not None and self._dlg.winfo_exists():
            self._dlg.lift()
            return
        f, fb = ("Arial", self.fs), ("Arial", self.fs, "bold")
        dlg = self._dlg = tk.Toplevel(self.root)
        dlg.title("실전 자동주문 설정 (바이낸스 USDT 선물)")
        dlg.transient(self.root)
        dlg.grab_set()
        body = tk.Frame(dlg, padx=14, pady=12)
        body.pack(fill="both", expand=True)
        tk.Label(body, text="⚠️ 켜면 확인창 없이 실제 돈으로 주문해. 모의 자동진입 설정과는 완전히 별개야.",
                 font=fb, fg="#c0392b").pack(anchor="w", pady=(0, 6))
        flags = {}
        for k, text in (("score_on", "실전 · 점수 자동주문 (바이낸스 탭 롱/숏 판정)"),
                        ("cf_on", "실전 · 예측 자동주문 (예측 탭 진입 신호)"),
                        ("skip_bear_long", "하락장이면 롱 안 함"),
                        ("strong_x2", "강한 숏(4h예상 -1% 이하)은 증거금 2배")):
            flags[k] = tk.BooleanVar(value=bool(self.cfg[k]))
            tk.Checkbutton(body, text=text, variable=flags[k], font=fb if k.endswith("_on") else f).pack(anchor="w")
        box = tk.LabelFrame(body, text=" 1회 진입 금액 (증거금) ", font=fb, padx=8, pady=6)
        box.pack(fill="x", pady=(8, 0))
        mode = tk.StringVar(value=self.cfg["amt_mode"])
        amounts = {k: tk.StringVar(value=f"{self.cfg[k]:g}") for k in ("margin", "pct")}
        seed = self.cfg["start_seed"] or (round(self._acc["equity"], 2) if self._acc else 0)
        amounts["start_seed"] = tk.StringVar(value=f"{seed:.2f}".rstrip("0").rstrip(".") if seed else "")
        for m, label, k, unit in (("usd", "고정 금액", "margin", "USDT"), ("pct", "전체 금액(총자산)의", "pct", "%"),
                                  ("rule", "사용자 정의 (C언어 식)  처음 시드(start_seed)", "start_seed", "USDT")):
            row = tk.Frame(box)
            row.pack(fill="x", pady=1)
            tk.Radiobutton(row, text=label, variable=mode, value=m, font=f).pack(side="left")
            tk.Entry(row, textvariable=amounts[k], width=9, font=f).pack(side="left", padx=3)
            tk.Label(row, text=unit, font=f).pack(side="left")
        rule = tk.Text(box, width=58, height=7, font=("Consolas", self.fs), undo=True)
        rule.pack(fill="x", pady=(3, 2))
        rule.insert("1.0", self.cfg["rule"] or self._mock_rule() or sizing_rule.EXAMPLE)
        tk.Label(box, justify="left", anchor="w", font=f, fg="#555555",
                 text="변수: start_seed current_seed(총자산) cash(사용가능) open_positions is_short strong_short leverage\n"
                      "결과: position_size = 금액;  (1 미만이면 진입 안 함)  함수: int round min max abs\n"
                      f"자동 주문의 %·사용자 정의에는 가용 잔고 {MAX_ENTRY_CASH_PCT:g}% 상한이 적용돼.").pack(anchor="w")
        check_label = tk.Label(box, text="", justify="left", anchor="w", font=f)
        form = {"flags": flags, "nums": None, "mode": mode, "amounts": amounts, "rule": rule, "check": check_label}
        tk.Button(box, text="계산해보기", font=f, command=lambda: self._check_amount(dlg, form)).pack(anchor="w")
        check_label.pack(fill="x")
        grid = tk.Frame(body)
        grid.pack(anchor="w", pady=6)
        nums = {}
        for i, (k, text) in enumerate((("lev", f"배율 (1~{MAX_LEVERAGE})"),
                                       ("max_pos", "자동 포지션 최대 개수"),
                                       ("hold_h", "몇 시간 뒤 자동 정리 (0 = 안 함)"),
                                       ("stop_pct", "가격 몇 % 역행하면 손절 (0 = 안 함)"))):
            tk.Label(grid, text=text, font=f).grid(row=i, column=0, sticky="w", pady=2)
            nums[k] = tk.StringVar(value=f"{self.cfg[k]:g}")
            tk.Entry(grid, textvariable=nums[k], width=8, font=f).grid(row=i, column=1, padx=6)
        tk.Label(body, justify="left", anchor="w", font=f, fg="#555555",
                 text="· 자동 정리·손절은 새로 여는 포지션부터 적용되고, 수동 실전 주문에도 똑같이 적용돼.\n"
                      "· 클라이언트가 꺼져 있으면 진입도 정리도 안 해. 다시 켜면 이어서 관리해.\n"
                      "· 폰과 PC 중 한 곳에서만 켜줘. 둘 다 켜면 주문이 두 번 나갈 수 있어.").pack(anchor="w", pady=4)
        form["nums"] = nums
        btns = tk.Frame(body)
        btns.pack(pady=(6, 0))
        tk.Button(btns, text="저장", font=fb, bg="#2fa84f", fg="white", padx=14,
                  command=lambda: self._save_auto(dlg, form)).pack(side="left", padx=4)
        tk.Button(btns, text="취소", font=f, padx=10, command=dlg.destroy).pack(side="left", padx=4)

    def _mock_rule(self):
        """처음 열 때 모의 자동진입에 저장된 사용자 정의 식을 가져온다."""
        try:
            with open(os.path.join(os.path.dirname(self._state_file), "auto_entry.json"), encoding="utf-8") as f:
                return str(json.load(f).get("rule") or "")
        except (OSError, ValueError):
            return ""

    def _read_auto_form(self, dlg, form):
        """설정 창 값을 검사해서 새 설정으로. 잘못됐으면 안내하고 None."""
        new, mode = dict(self.cfg), form["mode"].get()
        used = {"usd": ("margin",), "pct": ("pct",), "rule": ("start_seed",)}[mode]
        try:
            new.update({k: float(v.get()) for k, v in form["nums"].items()})
            for k, v in form["amounts"].items():      # 안 쓰는 방식의 칸은 비어 있거나 틀려도 예전 값 유지
                try:
                    value = float(v.get())
                    if not math.isfinite(value) or value <= 0 or (k == "pct" and value > 100):
                        raise ValueError
                    new[k] = value
                except ValueError:
                    if k in used:
                        raise
            ok = (all(math.isfinite(new[k]) for k in form["nums"]) and new["hold_h"] >= 0
                  and 0 <= new["stop_pct"] < 100 and 1 <= new["lev"] <= MAX_LEVERAGE and new["max_pos"] >= 1
                  and new["lev"].is_integer() and new["max_pos"].is_integer())
        except ValueError:
            ok = False
        if not ok:
            messagebox.showwarning("입력 오류", "숫자를 확인해줘. 금액은 0보다 커야 하고, %는 100 이하, 배율과 최대 개수는 정수야.",
                                   parent=dlg)
            return None
        new.update(lev=int(new["lev"]), max_pos=int(new["max_pos"]), amt_mode=mode,
                   **{k: bool(v.get()) for k, v in form["flags"].items()})
        rule = form["rule"].get("1.0", "end").strip()
        if mode == "rule":
            good, msg, _ = sizing_rule.check(rule, new["start_seed"], new["lev"])
            if not good:
                form["check"].config(text=f"❌ {msg}", fg="#e04040")
                messagebox.showwarning("사용자 정의 식 오류", msg, parent=dlg)
                return None
        new["rule"] = rule
        return new

    def _amount_preview(self, cfg):
        if self._acc is None and cfg["amt_mode"] != "usd":
            return "계좌 조회 전이라 지금 금액은 계산 못 했어."
        try:
            base = entry_margin(cfg, self._acc, cap_cash=False)
            automatic = entry_margin(cfg, self._acc)
        except OrderError as e:
            return str(e)
        if automatic < base:
            return f"수동 기본 증거금 {base:,.2f} USDT · 자동 주문 {automatic:,.2f} USDT (가용 잔고 상한)"
        return f"지금 계좌 기준 1회 증거금 {base:,.2f} USDT"

    def _check_amount(self, dlg, form):
        new = self._read_auto_form(dlg, form)
        if new is None:
            return
        text = "✅ " + self._amount_preview(new)
        if new["amt_mode"] == "rule":
            rows = sizing_rule.check(new["rule"], new["start_seed"], new["lev"])[2]
            text += "\n" + "  ".join(f"{name}: {cur:,.0f} → {size:g}" for name, cur, size in rows)
        form["check"].config(text=text, fg="#2fa84f")

    def _save_auto(self, dlg, form):
        new = self._read_auto_form(dlg, form)
        if new is None:
            return
        if new["score_on"] or new["cf_on"]:
            if self.api is None:
                messagebox.showwarning("실전 자동주문", "먼저 API 키를 등록해줘.", parent=dlg)
                return
            which = " + ".join(n for k, n in SOURCES.items() if new[f"{k}_on"])
            if not messagebox.askyesno(
                    "실전 자동주문 켜기",
                    f"⚠️ 앞으로 {which} 신호가 새로 뜨면 묻지 않고 실제 주문을 넣어.\n\n"
                    f"1회 증거금 {amount_text(new)} × {new['lev']}배 · 최대 {new['max_pos']}개\n"
                    f"{self._amount_preview(new)}{' (강한 숏은 2배)' if new['strong_x2'] else ''}\n"
                    f"{exit_text(new['hold_h'], new['stop_pct'])}\n\n켤까?",
                    icon="warning", default=messagebox.NO, parent=dlg):
                return
        old, self.cfg = self.cfg, new
        try:
            self._save_state()
        except OSError as e:
            self.cfg = old
            messagebox.showerror("저장 실패", f"{self._state_file}\n{e.strerror}", parent=dlg)
            return
        self._refresh_auto_button()
        self.fill_amount(reset_defaults=True)
        dlg.destroy()

    # ── API 키 등록 팝업 ──
    def open_key_dialog(self):
        if self._dlg is not None and self._dlg.winfo_exists():
            self._dlg.lift()
            return
        f, fb = ("Arial", self.fs), ("Arial", self.fs, "bold")
        dlg = self._dlg = tk.Toplevel(self.root)
        dlg.title("바이낸스 API 키 등록")
        dlg.transient(self.root)
        dlg.grab_set()
        body = tk.Frame(dlg, padx=14, pady=12)
        body.pack(fill="both", expand=True)
        entries = []
        for i, label in enumerate(("API 키", "시크릿 키")):
            tk.Label(body, text=label, font=fb).grid(row=i, column=0, sticky="w", pady=3)
            e = tk.Entry(body, width=44, font=f, show="*")
            e.grid(row=i, column=1, padx=6, pady=3)
            # 한글 입력 상태면 Ctrl+V 가 안 먹는 경우가 있어서 버튼도 둔다
            tk.Button(body, text="붙여넣기", font=f, command=lambda e_=e: self._paste(e_)).grid(row=i, column=2)
            entries.append(e)
        show = tk.BooleanVar(value=False)
        tk.Checkbutton(body, text="입력 내용 보기", font=f, variable=show,
                       command=lambda: [e.config(show="" if show.get() else "*") for e in entries]).grid(
            row=2, column=1, sticky="w")
        tk.Label(body, justify="left", anchor="w", font=f, fg="#555555",
                 text=f"저장 위치: {KEY_SAVE_FILE}\n암호화 안 된 txt로 저장돼 (깃에는 안 올라감).\n"
                      "바이낸스에서 출금 권한은 끄고, IP 제한은 꼭 걸어줘.\n"
                      "live_trader(실전 봇)도 이 파일을 같이 써.").grid(row=3, column=0, columnspan=3, sticky="w", pady=6)
        status = tk.Label(body, text="", font=f, fg="#555555")
        status.grid(row=4, column=0, columnspan=3, sticky="w")
        btns = tk.Frame(body)
        btns.grid(row=5, column=0, columnspan=3, pady=(6, 0))
        save = tk.Button(btns, text="확인 후 저장", font=fb, bg="#2fa84f", fg="white", padx=10)
        save.config(command=lambda: self._check_and_save(dlg, entries, status, save))
        save.pack(side="left", padx=4)
        tk.Button(btns, text="취소", font=f, padx=10, command=dlg.destroy).pack(side="left", padx=4)
        entries[0].focus_set()

    def _paste(self, entry):
        try:
            text = self.root.clipboard_get()
        except tk.TclError:
            return
        entry.delete(0, tk.END)
        entry.insert(0, text.strip())

    def _check_and_save(self, dlg, entries, status, button):
        key, secret = (e.get().strip() for e in entries)
        if not all(re.fullmatch(r"[A-Za-z0-9]{20,}", s) for s in (key, secret)):
            messagebox.showwarning("API 키", "키와 시크릿을 둘 다 빈칸 없이 그대로 붙여넣어줘.\n"
                                             "(HMAC 방식 키만 지원)", parent=dlg)
            return
        button.config(state="disabled")
        status.config(text="바이낸스에 확인 중...")

        def work():
            err = None
            try:
                fetch_account(BinanceFutures(key, secret))
            except Exception as e:
                err = e
            self._results.append((self._finish_save, (dlg, status, button, key, secret, err)))
        threading.Thread(target=work, daemon=True).start()

    def _finish_save(self, dlg, status, button, key, secret, err):
        if not dlg.winfo_exists():      # 확인 중에 취소함
            return
        button.config(state="normal")
        status.config(text="")
        if err is not None and not messagebox.askyesno(
                "확인 실패", f"{error_text(err)}\n\n그래도 이 키로 저장할까?", default=messagebox.NO, parent=dlg):
            return
        if os.path.exists(KEY_SAVE_FILE) and not messagebox.askyesno(
                "덮어쓰기", f"{KEY_SAVE_FILE} 에 이미 저장된 키가 있어.\n새 키로 바꿀까?", parent=dlg):
            return
        try:
            save_keys(key, secret)
        except OSError as e:
            messagebox.showerror("저장 실패", f"{KEY_SAVE_FILE}\n{e.strerror}", parent=dlg)
            return
        dlg.destroy()
        if self._lock_sock is not None and self._state_ok and (self.cfg["score_on"] or self.cfg["cf_on"]):
            self.cfg.update(score_on=False, cf_on=False)      # 계좌가 바뀌었을 수 있으니 자동주문은 다시 켜게
            self._try_save()
            self._refresh_auto_button()
            self._set_order_info("API 키가 바뀌어서 실전 자동주문을 껐어. 필요하면 다시 켜줘.", "#b36b00")
        self.reload_keys()
