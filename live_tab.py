# -*- coding: utf-8 -*-
"""live_tab.py — trading_client.py 의 '실전' 탭 (바이낸스 USDT-M 선물 계좌, 조회 전용)

[2026-12-15 사용자 요청]
- API 키 등록 팝업 → binance_api_key.txt 저장(첫 줄 API 키, 둘째 줄 시크릿) → 켤 때마다 자동으로 불러옴
    윈도우: D:\\binance_api_key.txt / 안드로이드: /storage/emulated/0/Documents/binance_api_key.txt
  live_trader.py 와 같은 파일·같은 형식이라 한 번 등록하면 둘 다 쓴다.
- 깃: 윈도우는 저장소 밖이고, .gitignore 에 binance_api_key.txt 가 있어 어느 폴더에 있어도 안 올라간다.
- 이 파일에는 주문·청산 코드가 없다(GET 조회만). 키는 화면·로그·claude_view 어디에도 쓰지 않는다.
"""
import os
import re
import threading
import time
import tkinter as tk
from datetime import datetime, timedelta, timezone
from tkinter import messagebox, ttk

import live_trader
from live_trader import BinanceError, BinanceFutures

KEY_SAVE_FILE = live_trader.KEY_CANDIDATES[0 if os.name == "nt" else 1]
KST = timezone(timedelta(hours=9))
REFRESH_SEC = 10         # 잔고·포지션
INCOME_SEC = 60          # 실현손익(요청 비용이 커서 천천히)
ERROR_RETRY_SEC = 30
INCOME_MAX_PAGES = 10
AUTH_ERRORS = (-2014, -2015, -1022, -2008)   # 키·권한·IP·서명 문제 → 자동 재시도 안 함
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
    return re.sub(r"signature=\w+", "signature=***", str(e))[:160]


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
    """최근 7일 실현손익(USDT, 수수료·펀딩 포함)과 정리 내역(코인·분 단위로 묶음)."""
    now = now or datetime.now(KST)
    today = int(now.replace(hour=0, minute=0, second=0, microsecond=0).timestamp() * 1000)
    start = int((now - timedelta(days=7)).timestamp() * 1000) + 60_000
    out = {"today": 0.0, "week": 0.0, "partial": False, "closed": []}
    closed = {}
    for page in range(1, INCOME_MAX_PAGES + 1):
        rows = api._req("GET", "/fapi/v1/income", {"startTime": start, "limit": 1000, "page": page}, signed=True)
        for r in rows:
            if r.get("asset") != "USDT" or r.get("incomeType") not in REALIZED_TYPES:
                continue
            v, ms = float(r["income"]), int(r["time"])
            out["week"] += v
            if ms >= today:
                out["today"] += v
            if r["incomeType"] == "REALIZED_PNL":
                k = (ms // 60000, r["symbol"])
                closed[k] = closed.get(k, 0.0) + v
        if len(rows) < 1000:
            break
    else:
        out["partial"] = True
    out["closed"] = [(datetime.fromtimestamp(m * 60, KST), s, v) for (m, s), v in sorted(closed.items(), reverse=True)]
    return out


def _price(v):
    return f"{v:.6g}" if v else "-"


class LivePanel(tk.Frame):
    def __init__(self, root, font_size):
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
        self._build()
        self.reload_keys()
        self.root.after(500, self._tick)

    # ── 화면 ──
    def _build(self):
        f, fb = ("Arial", self.fs), ("Arial", self.fs, "bold")
        top = tk.Frame(self)
        top.pack(side="top", fill="x")
        tk.Label(top, text="실전 · 바이낸스 USDT 선물 (조회 전용)", font=fb, fg="#b36b00").pack(side="left", padx=4)
        tk.Button(top, text="API 키 등록", font=fb, bg="#b36b00", fg="white", padx=8, pady=2,
                  command=self.open_key_dialog).pack(side="left", padx=4, pady=2)
        tk.Button(top, text="새로고침", font=f, padx=6, pady=2, command=self.refresh_now).pack(side="left", padx=2)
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

        self.pos_title = tk.Label(self, text="포지션", anchor="w", font=fb)
        self.pos_title.pack(side="top", fill="x", padx=4)
        self.pos_tree = self._tree((("코인", 100), ("방향", 50), ("배율", 80), ("증거금", 80), ("미실현", 80),
                                    ("증거금 대비", 80), ("진입가", 85), ("현재가", 85), ("청산가", 85)), 10, True)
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
        self.pos_title.config(text="포지션")

    # ── 조회 ──
    def set_active(self, on):
        """탭이 보일 때만 바이낸스에 조회한다."""
        self.active = on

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
        try:
            while self._results:
                handler, args = self._results.pop(0)
                handler(*args)
            now = time.monotonic()
            if self.active and self.api is not None and not self._busy and now >= self._next_at:
                self._busy = True
                with_income = now >= self._income_at
                threading.Thread(target=self._worker, args=(self._gen, self.api, with_income), daemon=True).start()
        except Exception as e:
            print(f"실전 탭 갱신 실패: {error_text(e)}")
        finally:
            self.root.after(500, self._tick)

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
            self._show_account(acc)
        if income:
            self._income_at = now + INCOME_SEC
            self._show_income(income)
        if err is None:
            self._next_at = now + REFRESH_SEC
            self._set_info(f"정상 · {datetime.now():%H:%M:%S} 갱신 · {REFRESH_SEC}초마다")
        elif getattr(err, "code", None) in AUTH_ERRORS:
            self._next_at = float("inf")
            self._clear()
            self._set_info(error_text(err) + " — 고친 뒤 '새로고침'", True)
        else:
            self._set_info(f"{error_text(err)} · {ERROR_RETRY_SEC}초 뒤 재시도 · 표시값은 이전 조회", True)

    def _put(self, k, v, signed=False, suffix=""):
        self.summary[k].config(text=(f"{v:+,.2f}" if signed else f"{v:,.2f}") + suffix,
                               fg="black" if not signed else ("#2fa84f" if v >= 0 else "#e04040"))

    def _show_account(self, a):
        for k in ("equity", "wallet", "available"):
            self._put(k, a[k])
        self._put("upnl", a["upnl"], True)
        self.pos_title.config(text=f"포지션 ({len(a['positions'])})")
        t = self.pos_tree
        t.delete(*t.get_children())
        for p in a["positions"]:
            lev = f"{'격리' if p['isolated'] else '교차'} {p['lev']}x" if p["lev"] else "-"
            t.insert("", "end", tags=("up" if p["upnl"] >= 0 else "down",), values=[
                p["symbol"], "롱" if p["side"] == "long" else "숏", lev,
                f"{p['margin']:,.2f}" if p["margin"] else "-", f"{p['upnl']:+,.2f}",
                f"{p['roi']:+.1f}%" if p["roi"] is not None else "-",
                _price(p["entry"]), _price(p["mark"]), _price(p["liq"])])

    def _show_income(self, r):
        suffix = " (일부)" if r["partial"] else ""
        self._put("today", r["today"], True, suffix)
        self._put("week", r["week"], True, suffix)
        t = self.closed_tree
        t.delete(*t.get_children())
        for when, symbol, v in r["closed"][:100]:
            t.insert("", "end", tags=("up" if v >= 0 else "down",),
                     values=[f"{when:%m-%d %H:%M}", symbol, f"{v:+,.2f}"])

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
        self.reload_keys()
