"""Technical indicator stock screener gated by >60% index backtest win rate."""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from data_fetcher import (
    _make_session,
    fetch_all_market_data,
    fetch_sina_kline,
    fetch_tencent_kline,
)

logger = logging.getLogger(__name__)
CN_TZ = timezone(timedelta(hours=8))


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    return (100.0 - 100.0 / (1.0 + rs)).fillna(50.0)


def _kdj(df: pd.DataFrame) -> Tuple[pd.Series, pd.Series, pd.Series]:
    low9 = df["low"].astype(float).rolling(9, min_periods=9).min()
    high9 = df["high"].astype(float).rolling(9, min_periods=9).max()
    rsv = (df["close"].astype(float) - low9) / (high9 - low9).replace(0.0, np.nan) * 100.0
    k = rsv.ewm(com=2, adjust=False).mean()
    d = k.ewm(com=2, adjust=False).mean()
    j = 3.0 * k - 2.0 * d
    return k.fillna(50.0), d.fillna(50.0), j.fillna(50.0)


def _compute_features(df: pd.DataFrame) -> Dict[str, pd.Series]:
    c = df["close"].astype(float)
    o = df["open"].astype(float)
    l = df["low"].astype(float)
    v = df["volume"].astype(float)

    ma20 = c.rolling(20, min_periods=20).mean()
    ma60 = c.rolling(60, min_periods=60).mean()
    ma250 = c.rolling(250, min_periods=250).mean()
    r14 = _rsi(c, 14)
    _, _, j = _kdj(df)

    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    dif = ema12 - ema26
    dea = dif.ewm(span=9, adjust=False).mean()

    bias20 = (c / ma20 - 1.0) * 100.0
    bias60 = (c / ma60 - 1.0) * 100.0
    vol20 = v.rolling(20, min_periods=20).mean()
    vol_ratio = v / vol20.replace(0.0, np.nan)

    return {
        "c": c,
        "o": o,
        "l": l,
        "v": v,
        "ma20": ma20,
        "ma60": ma60,
        "ma250": ma250,
        "rsi14": r14,
        "j": j,
        "dif": dif,
        "dea": dea,
        "bias20": bias20,
        "bias60": bias60,
        "vol20": vol20,
        "vol_ratio": vol_ratio.fillna(1.0),
    }


def _rule_macd_golden_above_zero(f: Dict[str, pd.Series]) -> pd.Series:
    return (f["dif"] > 0) & (f["dea"] > 0) & (f["dif"].shift(1) <= f["dea"].shift(1)) & (f["dif"] > f["dea"])


def _rule_bull_rsi_pullback(f: Dict[str, pd.Series]) -> pd.Series:
    return (
        (f["c"] > f["ma250"])
        & (f["ma60"] > f["ma60"].shift(10))
        & (f["rsi14"].shift(1) < 42.0)
        & (f["rsi14"] > f["rsi14"].shift(1))
        & (f["c"] > f["o"])
    )


def _rule_oversold_bias_reversal(f: Dict[str, pd.Series]) -> pd.Series:
    return (f["bias20"].shift(1) < -8.0) & (f["c"] > f["o"]) & (f["c"] > f["c"].shift(1))


def _rule_kdj_oversold_bias60(f: Dict[str, pd.Series]) -> pd.Series:
    return (f["j"].shift(1) < 15.0) & (f["j"] > f["j"].shift(1)) & (f["bias60"] < -10.0) & (f["c"] > f["o"])


def _rule_bull_shrink_pullback_ma20(f: Dict[str, pd.Series]) -> pd.Series:
    return (
        (f["ma20"] > f["ma60"])
        & (f["ma60"] > f["ma250"])
        & (f["l"] <= f["ma20"] * 1.005)
        & (f["c"] > f["ma20"])
        & (f["v"] < f["vol20"])
    )


def _rule_breakout_ma60_vol(f: Dict[str, pd.Series]) -> pd.Series:
    return (
        (f["c"].shift(1) < f["ma60"].shift(1))
        & (f["c"] > f["ma60"])
        & (f["ma250"] > f["ma250"].shift(10))
        & (f["v"] > f["vol20"] * 1.25)
    )


STRATEGY_SPECS: List[Dict[str, Any]] = [
    {
        "id": "macd_zero_golden",
        "name": "MACD零轴上金叉",
        "desc": "DIF与DEA均在零轴上方，且DIF上穿DEA形成强势金叉",
        "fn": _rule_macd_golden_above_zero,
    },
    {
        "id": "bull_rsi_pullback",
        "name": "年线多头+RSI回调企稳",
        "desc": "股价站稳年线(MA250)且60日线向上，前日RSI14<42后拐头收阳",
        "fn": _rule_bull_rsi_pullback,
    },
    {
        "id": "oversold_bias_rev",
        "name": "深跌乖离+阳线反转",
        "desc": "前日20日乖离率<-8%，当日放缓企稳收阳且收盘高于前日",
        "fn": _rule_oversold_bias_reversal,
    },
    {
        "id": "kdj_oversold_bias60",
        "name": "KDJ超卖+60日深乖离",
        "desc": "前日KDJ J值<15且60日乖离<-10%，当日J值拐头向上并收阳",
        "fn": _rule_kdj_oversold_bias60,
    },
    {
        "id": "bull_ma20_pullback",
        "name": "多头排列缩量回踩MA20",
        "desc": "MA20>MA60>MA250多头排列，盘中回踩20日线缩量企稳收复",
        "fn": _rule_bull_shrink_pullback_ma20,
    },
    {
        "id": "breakout_ma60_vol",
        "name": "牛熊线放量突破",
        "desc": "年线向上趋势中，放量(>20日均量1.25倍)向上突破60日线",
        "fn": _rule_breakout_ma60_vol,
    },
]


def backtest_rule_on_index(
    df: pd.DataFrame,
    rule_fn: Callable[[Dict[str, pd.Series]], pd.Series],
    horizons: Tuple[int, ...] = (10, 20),
) -> Optional[Dict[str, Any]]:
    """Backtest a technical rule on an index and return best horizon stats."""
    if df is None or len(df) < 280:
        return None
    feats = _compute_features(df)
    cond = rule_fn(feats).fillna(False).to_numpy()
    close = feats["c"].to_numpy()

    max_h = max(horizons)
    indices = np.where(cond)[0]
    filtered: List[int] = []
    last = -999
    for idx in indices:
        if idx - last >= 5 and idx + max_h < len(close):
            filtered.append(int(idx))
            last = int(idx)

    if len(filtered) < 10:
        return None

    best: Optional[Dict[str, Any]] = None
    for h in horizons:
        fwd = (close[[i + h for i in filtered]] / close[filtered] - 1.0) * 100.0
        win_rate = float((fwd > 0).mean() * 100.0)
        avg_ret = float(fwd.mean())
        if best is None or win_rate > best["win_rate"]:
            best = {
                "horizon_days": h,
                "samples": len(filtered),
                "win_rate": round(win_rate, 1),
                "avg_return_pct": round(avg_ret, 2),
            }
    return best


def get_qualified_strategies(
    market_data: Dict[str, pd.DataFrame],
    min_win_rate: float = 60.0,
) -> Dict[str, List[Dict[str, Any]]]:
    """Evaluate all strategies on A-share and H-share indices and keep those > min_win_rate."""
    a_indices = [("sz399317", "国证A指"), ("sh000300", "沪深300"), ("sh000905", "中证500"), ("sz399006", "创业板指")]
    h_indices = [("hkHSCEI", "恒生国企"), ("hkHSI", "恒生指数")]

    qualified: Dict[str, List[Dict[str, Any]]] = {"A": [], "H": []}

    for market_key, idx_list in [("A", a_indices), ("H", h_indices)]:
        for spec in STRATEGY_SPECS:
            best_overall: Optional[Dict[str, Any]] = None
            for sym, idx_name in idx_list:
                df = market_data.get(sym)
                if df is None:
                    continue
                res = backtest_rule_on_index(df, spec["fn"])
                if res is None:
                    continue
                if res["win_rate"] > min_win_rate:
                    if best_overall is None or res["win_rate"] > best_overall["win_rate"]:
                        best_overall = {
                            "id": spec["id"],
                            "name": spec["name"],
                            "desc": spec["desc"],
                            "market": "A股" if market_key == "A" else "H股",
                            "benchmark": idx_name,
                            **res,
                        }
            if best_overall is not None:
                qualified[market_key].append(best_overall)
        qualified[market_key].sort(key=lambda x: x["win_rate"], reverse=True)

    return qualified


def fetch_active_a_stocks(count: int = 60) -> List[Dict[str, Any]]:
    """Fetch top active A-share stocks by turnover from Sina Finance."""
    url = (
        "https://vip.stock.finance.sina.com.cn/quotes_service/api/json_v2.php/"
        f"Market_Center.getHQNodeData?page=1&num={count}&sort=amount&asc=0&node=hs_a"
    )
    session = _make_session()
    try:
        resp = session.get(url, timeout=8)
        resp.raise_for_status()
        items = resp.json()
        out = []
        for it in items:
            sym = str(it.get("symbol", ""))
            name = str(it.get("name", ""))
            if not sym or "ST" in name.upper():
                continue
            out.append(
                {
                    "symbol": sym,
                    "code": str(it.get("code", sym)),
                    "name": name,
                    "price": float(it.get("trade") or 0.0),
                    "change_pct": float(it.get("changepercent") or 0.0),
                    "amount_yi": round(float(it.get("amount") or 0.0) / 1e8, 2),
                }
            )
        return out
    except Exception as exc:
        logger.warning("Failed to fetch active A-share list: %s", exc)
        return []


def fetch_active_hk_stocks(count: int = 40) -> List[Dict[str, Any]]:
    """Fetch top active HK-share stocks by turnover from Sina Finance."""
    url = (
        "https://vip.stock.finance.sina.com.cn/quotes_service/api/json_v2.php/"
        f"Market_Center.getHKStockData?page=1&num={count}&sort=amount&asc=0&node=qbgg_hk"
    )
    session = _make_session()
    try:
        resp = session.get(url, timeout=8)
        resp.raise_for_status()
        items = resp.json()
        out = []
        for it in items:
            code = str(it.get("symbol", "")).strip()
            if not code:
                continue
            out.append(
                {
                    "symbol": f"hk{code}",
                    "code": f"{code}.HK",
                    "name": str(it.get("name", code)),
                    "price": float(it.get("lasttrade") or 0.0),
                    "change_pct": float(it.get("changepercent") or 0.0),
                    "amount_yi": round(float(it.get("amount") or 0.0) / 1e8, 2),
                }
            )
        return out
    except Exception as exc:
        logger.warning("Failed to fetch active HK-share list: %s", exc)
        return []


def _scan_stock(
    stock: Dict[str, Any],
    strategies: List[Dict[str, Any]],
    market_label: str,
    spec_map: Dict[str, Callable[[Dict[str, pd.Series]], pd.Series]],
) -> Optional[Dict[str, Any]]:
    if not strategies:
        return None
    sym = stock["symbol"]
    if sym.startswith("hk"):
        df = fetch_tencent_kline(sym, limit=300, full_history=False)
    else:
        df = fetch_sina_kline(sym, datalen=300)

    if df is None or len(df) < 255:
        return None

    feats = _compute_features(df)
    matched: List[Dict[str, Any]] = []
    # Check signal triggered within the latest 3 trading days
    for strat in strategies:
        rule_fn = spec_map[strat["id"]]
        sig = rule_fn(feats).fillna(False).iloc[-3:]
        if sig.any():
            true_dates = df["date"].iloc[-3:][sig.values].tolist()
            matched.append(
                {
                    "strategy_id": strat["id"],
                    "strategy_name": strat["name"],
                    "win_rate": strat["win_rate"],
                    "horizon_days": strat["horizon_days"],
                    "benchmark": strat["benchmark"],
                    "signal_date": str(true_dates[-1]),
                }
            )

    if not matched:
        return None

    matched.sort(key=lambda x: x["win_rate"], reverse=True)
    return {
        "market": market_label,
        "code": stock["code"],
        "name": stock["name"],
        "price": round(stock["price"] or float(feats["c"].iloc[-1]), 2),
        "change_pct": round(stock["change_pct"], 2),
        "amount_yi": stock["amount_yi"],
        "rsi14": round(float(feats["rsi14"].iloc[-1]), 1),
        "kdj_j": round(float(feats["j"].iloc[-1]), 1),
        "bias20": round(float(feats["bias20"].iloc[-1]), 2),
        "vol_ratio": round(float(feats["vol_ratio"].iloc[-1]), 2),
        "best_win_rate": matched[0]["win_rate"],
        "matched_signals": matched,
    }


def run_stock_screener(
    market_data: Optional[Dict[str, pd.DataFrame]] = None,
    min_win_rate: float = 60.0,
) -> Dict[str, Any]:
    """Run index-backtest-gated (>60%) technical stock screening for A-shares and H-shares."""
    if market_data is None:
        market_data = fetch_all_market_data(full_history=True)

    qualified = get_qualified_strategies(market_data, min_win_rate=min_win_rate)
    spec_map = {s["id"]: s["fn"] for s in STRATEGY_SPECS}

    a_pool = fetch_active_a_stocks(count=60)
    h_pool = fetch_active_hk_stocks(count=40)

    a_picks: List[Dict[str, Any]] = []
    h_picks: List[Dict[str, Any]] = []

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = []
        for st in a_pool:
            futures.append(("A", pool.submit(_scan_stock, st, qualified["A"], "A股", spec_map)))
        for st in h_pool:
            futures.append(("H", pool.submit(_scan_stock, st, qualified["H"], "H股", spec_map)))

        for mtype, fut in futures:
            try:
                res = fut.result()
                if res is not None:
                    if mtype == "A":
                        a_picks.append(res)
                    else:
                        h_picks.append(res)
            except Exception as exc:
                logger.debug("Stock scan error: %s", exc)

    a_picks.sort(key=lambda x: (x["best_win_rate"], x["amount_yi"]), reverse=True)
    h_picks.sort(key=lambda x: (x["best_win_rate"], x["amount_yi"]), reverse=True)

    return {
        "updated_at": datetime.now(CN_TZ).strftime("%Y-%m-%d %H:%M:%S CST"),
        "min_win_rate_threshold": min_win_rate,
        "qualified_strategies": {
            "a_share": qualified["A"],
            "h_share": qualified["H"],
        },
        "scanned_counts": {
            "a_share": len(a_pool),
            "h_share": len(h_pool),
        },
        "picks": a_picks + h_picks,
    }
