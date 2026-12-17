"""모의 계좌 비용 정산 공통 계산(외부 입출력 없음). trading_server.py와 analysis/가 같이 쓴다.

기준: s=+1 롱, -1 숏 / 수수료 = 체결 수량 x 체결가 x 요율 / 펀딩 = -s x 수량 x markPrice x fundingRate (수취가 양수)
"""
import math

HOUR_MS = 3_600_000
PUBLISH_GRACE_MS = 120_000  # 정산 시각 뒤 공개 이력에 올라올 때까지 두는 여유


def side_sign(position_type):
    return 1 if str(position_type).lower() == 'long' else -1


def merged_entry_price(old_notional, old_price, add_notional, add_price):
    """추가진입 후 평균가 = 총 명목금액 / 총 수량."""
    return (old_notional + add_notional) / (old_notional / old_price + add_notional / add_price)


def exit_commission(entry_notional, entry_price, exit_price, rate, fx_ratio=1.0):
    """청산 체결금액 기준 수수료. fx_ratio = 진입환율/청산환율 (원화시세 포지션)."""
    if entry_price <= 0 or exit_price <= 0:
        return entry_notional * rate
    return entry_notional * (exit_price / entry_price) * fx_ratio * rate


def funding_due(checked_ms, now_ms):
    """checked_ms 이후로 (공개 여유까지 지난) 정시가 하나라도 있으면 조회 대상. 펀딩 주기 1/4/8h 모두 정시."""
    return (now_ms - PUBLISH_GRACE_MS) // HOUR_MS > checked_ms // HOUR_MS


def settle_events(events, position_type, qty, checked_ms, end_ms, fallback_mark=0.0):
    """공개 fundingRate 응답에서 checked_ms < t <= end_ms 이벤트를 정산.
    반환: (현금흐름, 새 checked_ms, 건수, 추정 mark를 썼는지)"""
    s = side_sign(position_type)
    cash, count, estimated, last, seen = 0.0, 0, False, checked_ms, set()
    for ev in events:
        t = int(ev['fundingTime'])
        key = (t, ev.get('rateType', ''))
        if t <= checked_ms or t > end_ms or key in seen:
            continue
        seen.add(key)
        rate = float(ev['fundingRate'])
        raw = ev.get('markPrice')
        mark = float(raw) if raw not in ('', None) else 0.0
        if not (math.isfinite(mark) and mark > 0):
            mark, estimated = fallback_mark, True
        if not math.isfinite(rate) or mark <= 0:
            raise ValueError(f'펀딩 이벤트 값 오류: {ev}')
        cash -= s * qty * mark * rate
        count += 1
        last = max(last, t)
    return cash, max(last, end_ms - PUBLISH_GRACE_MS, checked_ms), count, estimated


def replay_trade(position_type, margin, leverage, entry_ref, exit_ref, events=(),
                 entry_ms=0, exit_ms=0, fee_rate=0.0004, entry_slip=0.007, exit_slip=0.007):
    """단일 진입~전량청산의 비용 분해(백테스트·검증용)."""
    s = side_sign(position_type)
    entry_fill = entry_ref * (1 + s * entry_slip)
    exit_fill = exit_ref * (1 - s * exit_slip)
    qty = margin * leverage / entry_fill
    gross = s * qty * (exit_ref - entry_ref)
    price_pnl = s * qty * (exit_fill - entry_fill)
    entry_fee = qty * entry_fill * fee_rate
    exit_fee = qty * exit_fill * fee_rate
    funding = 0.0
    for ev in events:
        t = int(ev['fundingTime'])
        if entry_ms < t <= exit_ms:
            funding -= s * qty * float(ev['markPrice']) * float(ev['fundingRate'])
    return {'entry_fill': entry_fill, 'exit_fill': exit_fill, 'qty': qty, 'gross_pnl': gross,
            'price_pnl': price_pnl, 'slippage_cost': gross - price_pnl,
            'entry_commission': entry_fee, 'exit_commission': exit_fee,
            'funding_cashflow': funding, 'net_pnl': price_pnl - entry_fee - exit_fee + funding}
