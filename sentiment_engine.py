"""Quantitative Fear & Greed sentiment engine for A-shares and H-shares."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

CN_TZ = timezone(timedelta(hours=8))


def clamp(value: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return float(max(lo, min(hi, value)))


def _scale_series(series: pd.Series, low_val: float, high_val: float) -> pd.Series:
    if high_val == low_val:
        return pd.Series(50.0, index=series.index)
    scaled = ((series - low_val) / (high_val - low_val)) * 100.0
    return scaled.clip(0.0, 100.0).fillna(50.0)


def classify_sentiment(score: float) -> Dict[str, str]:
    if score < 25:
        return {"label": "极度恐惧", "en": "Extreme Fear", "level": "extreme_fear"}
    if score < 45:
        return {"label": "恐惧", "en": "Fear", "level": "fear"}
    if score < 55:
        return {"label": "中性", "en": "Neutral", "level": "neutral"}
    if score < 75:
        return {"label": "贪婪", "en": "Greed", "level": "greed"}
    return {"label": "极度贪婪", "en": "Extreme Greed", "level": "extreme_greed"}


def compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.fillna(50.0)


def compute_bollinger_pct_b(close: pd.Series, period: int = 20) -> pd.Series:
    ma = close.rolling(period, min_periods=period).mean()
    std = close.rolling(period, min_periods=period).std()
    upper = ma + 2.0 * std
    lower = ma - 2.0 * std
    band = (upper - lower).replace(0.0, np.nan)
    pct_b = (close - lower) / band
    return pct_b.fillna(0.5)


def _align_series(
    df: Optional[pd.DataFrame],
    target_dates: pd.Index,
    col: str = "close",
    ffill: bool = True,
) -> pd.Series:
    if df is None or df.empty:
        return pd.Series(np.nan, index=target_dates, dtype=float)
    s = df.set_index("date")[col].astype(float)
    reindexed = s.reindex(target_dates)
    return reindexed.ffill() if ffill else reindexed


def _rolling_pct_rank(
    series: pd.Series,
    window: int = 756,
    min_periods: int = 20,
    invert: bool = False,
) -> pd.Series:
    """Compute historical percentile rank (<= current value) over up to `window` valid days."""
    arr = series.to_numpy(dtype=float)
    n = len(arr)
    out = np.full(n, np.nan, dtype=float)
    for i in range(n):
        v = arr[i]
        if np.isnan(v):
            continue
        start = max(0, i - window + 1)
        win = arr[start : i + 1]
        valid = win[~np.isnan(win)]
        if len(valid) < min_periods:
            continue
        pct = (np.count_nonzero(valid <= v) / len(valid)) * 100.0
        out[i] = (100.0 - pct) if invert else pct
    return pd.Series(out, index=series.index)


def _broad_index_pressure(close: pd.Series, window: int = 756) -> pd.Series:
    """Compute single broad-index price pressure: median of (20d ret, 60d dd, 120d dd) pct ranks."""
    ret_20 = (close / close.shift(20)) - 1.0
    dd_60 = (close / close.rolling(60, min_periods=20).max()) - 1.0
    dd_120 = (close / close.rolling(120, min_periods=30).max()) - 1.0

    p_ret20 = _rolling_pct_rank(ret_20, window=window, min_periods=20)
    p_dd60 = _rolling_pct_rank(dd_60, window=window, min_periods=20)
    p_dd120 = _rolling_pct_rank(dd_120, window=window, min_periods=20)

    stacked = pd.concat([p_ret20, p_dd60, p_dd120], axis=1)
    return stacked.median(axis=1, skipna=True)


def _compute_a_share_frame(
    data: Dict[str, pd.DataFrame],
    realtime_stats: Optional[Dict[str, Optional[int]]] = None,
) -> pd.DataFrame:
    hs300 = data["sh000300"].set_index("date")
    dates = hs300.index
    close_300 = hs300["close"].astype(float)

    close_sh = _align_series(data["sh000001"], dates, "close")
    vol_sh = _align_series(data["sh000001"], dates, "volume").fillna(0.0)
    close_sz = _align_series(data.get("sz399001"), dates, "close")
    close_zz500 = _align_series(data.get("sh000905"), dates, "close")
    close_zz1000 = _align_series(data["sh000852"], dates, "close")
    close_cyb = _align_series(data["sz399006"], dates, "close")
    close_sz50 = _align_series(data["sh000016"], dates, "close")

    chart_all_a = _align_series(data.get("sz399317"), dates, "close", ffill=False)
    chart_cyb = _align_series(data.get("sz399006"), dates, "close", ffill=False)
    chart_kc50 = _align_series(data.get("sh000688"), dates, "close", ffill=False)

    # Use 国证A指 where available, fallback to 上证/沪深300 for early history
    mkt_close = chart_all_a.fillna(close_300)
    mkt_vol = _align_series(data.get("sz399317"), dates, "volume", ffill=False).fillna(vol_sh)

    # === Part 1: 短期市场情绪 (6项加权, 占 50%) ===
    # 1. 波动率 (权重 25%): 20日年化波动率在近756日中的反向百分位 (越低越贪婪)
    rets = mkt_close.pct_change()
    vol_20 = rets.rolling(20, min_periods=10).std() * np.sqrt(252.0) * 100.0
    s_vol = _rolling_pct_rank(vol_20, window=756, min_periods=20, invert=True).fillna(50.0)

    # 2. 相对换手率 (权重 20%): 5日均量/60日均量 在近756日中的历史百分位
    vol5 = mkt_vol.rolling(5, min_periods=1).mean()
    vol60 = mkt_vol.rolling(60, min_periods=15).mean()
    vol_ratio = (vol5 / vol60.replace(0.0, np.nan)).fillna(1.0)
    s_turnover = _rolling_pct_rank(vol_ratio, window=756, min_periods=20).fillna(50.0)

    # 3. 融资融券 (权重 20%): 融资余额占流通市值比 RZYEZB 在近756日中的历史百分位
    margin_df = data.get("margin_history")
    if margin_df is not None and not margin_df.empty and "rzyezb" in margin_df.columns:
        rzyezb_s = _align_series(margin_df, dates, "rzyezb", ffill=True)
        s_margin_raw = _rolling_pct_rank(rzyezb_s, window=756, min_periods=20)
        fallback_margin = _rolling_pct_rank(mkt_close.pct_change(20), window=756, min_periods=20).fillna(50.0)
        s_margin = s_margin_raw.fillna(fallback_margin)
        latest_rzyezb = float(rzyezb_s.iloc[-1]) if pd.notna(rzyezb_s.iloc[-1]) else None
    else:
        s_margin = _rolling_pct_rank(mkt_close.pct_change(20), window=756, min_periods=20).fillna(50.0)
        latest_rzyezb = None

    # 4. 市场宽度 (权重 15%): 7个主要宽基/风格指数的上涨比例 + 5日平滑，最新一日若有全市场涨跌家数则优先使用
    panel_closes = pd.concat(
        [close_sz, close_300, close_zz500, close_zz1000, close_cyb, close_sz50, close_sh],
        axis=1,
    )
    panel_daily_up = (panel_closes.pct_change() > 0).mean(axis=1) * 100.0
    breadth_proxy = panel_daily_up.rolling(5, min_periods=1).mean()
    s_breadth = breadth_proxy.copy().fillna(50.0)
    breadth_note = "宽基涨跌分布代理"
    if realtime_stats and realtime_stats.get("up_count") is not None and realtime_stats.get("down_count") is not None:
        up_c = realtime_stats["up_count"] or 0
        dn_c = realtime_stats["down_count"] or 0
        if up_c + dn_c > 100:
            s_breadth.iloc[-1] = clamp((up_c / (up_c + dn_c)) * 100.0)
            breadth_note = f"上涨 {up_c} / 下跌 {dn_c}"

    # 5. RSI (权重 10%): 14日RSI 映射 0-100
    rsi_s = compute_rsi(mkt_close, 14)
    s_rsi = _scale_series(rsi_s, 20.0, 80.0)

    # 6. 涨跌停比 (权重 10%): 最新一日若有真实涨跌停家数优先使用；历史用强势动量代理
    zt_proxy = _rolling_pct_rank(mkt_close.pct_change(5), window=756, min_periods=20).fillna(50.0)
    s_zt_dt = zt_proxy.copy()
    zt_note = "短期强势动量代理"
    if realtime_stats and realtime_stats.get("zt_count") is not None and realtime_stats.get("dt_count") is not None:
        zt_c = realtime_stats["zt_count"] or 0
        dt_c = realtime_stats["dt_count"] or 0
        if zt_c + dt_c > 0:
            s_zt_dt.iloc[-1] = clamp((zt_c / (zt_c + dt_c)) * 100.0)
            zt_note = f"涨停 {zt_c} / 跌停 {dt_c}"

    short_term_score = (
        0.25 * s_vol
        + 0.20 * s_turnover
        + 0.20 * s_margin
        + 0.15 * s_breadth
        + 0.10 * s_rsi
        + 0.10 * s_zt_dt
    ).clip(0.0, 100.0)

    # === Part 2: 五宽基价格压力 (两次取中位数, 占 50%) ===
    p_sz = _broad_index_pressure(close_sz, window=756)
    p_hs300 = _broad_index_pressure(close_300, window=756)
    p_zz500 = _broad_index_pressure(close_zz500, window=756)
    p_zz1000 = _broad_index_pressure(close_zz1000, window=756)
    p_cyb = _broad_index_pressure(close_cyb, window=756)

    broad_df = pd.concat([p_sz, p_hs300, p_zz500, p_zz1000, p_cyb], axis=1)
    broad_pressure_score = broad_df.median(axis=1, skipna=True).fillna(50.0).clip(0.0, 100.0)

    composite = (0.50 * short_term_score + 0.50 * broad_pressure_score).clip(0.0, 100.0)
    daily_chg = (close_300.pct_change(1) * 100.0).fillna(0.0)

    out = pd.DataFrame(
        {
            "date": dates,
            "close": close_300.values,
            "daily_change_pct": daily_chg.values,
            "score": composite.round(2).values,
            "short_term_score": short_term_score.round(2).values,
            "broad_pressure_score": broad_pressure_score.round(2).values,
            "s_vol": s_vol.round(2).values,
            "vol_20": vol_20.fillna(0.0).values,
            "s_turnover": s_turnover.round(2).values,
            "vol_ratio": vol_ratio.values,
            "s_margin": s_margin.round(2).values,
            "s_breadth": s_breadth.round(2).values,
            "s_rsi": s_rsi.round(2).values,
            "rsi": rsi_s.values,
            "s_zt_dt": s_zt_dt.round(2).values,
            "p_sz": p_sz.fillna(50.0).round(2).values,
            "p_hs300": p_hs300.fillna(50.0).round(2).values,
            "p_zz500": p_zz500.fillna(50.0).round(2).values,
            "p_zz1000": p_zz1000.fillna(50.0).round(2).values,
            "p_cyb": p_cyb.fillna(50.0).round(2).values,
            "chart_all_a": chart_all_a.values,
            "chart_cyb": chart_cyb.values,
            "chart_kc50": chart_kc50.values,
        }
    )
    out.attrs["latest_rzyezb"] = latest_rzyezb
    out.attrs["breadth_note"] = breadth_note
    out.attrs["zt_note"] = zt_note
    return out.iloc[29:].reset_index(drop=True)


def _compute_h_share_frame(data: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    hscei = data["hkHSCEI"].set_index("date")
    dates = hscei.index
    close_ce = hscei["close"].astype(float)
    vol_ce = hscei["volume"].astype(float).fillna(0.0)

    close_hsi = _align_series(data["hkHSI"], dates, "close")
    close_tech = _align_series(data["hkHSTECH"], dates, "close", ffill=False)
    chart_hsi = _align_series(data["hkHSI"], dates, "close", ffill=False)
    close_hscci = _align_series(data.get("hkHSCCI"), dates, "close", ffill=False)
    close_vhsi = _align_series(data.get("hkVHSI"), dates, "close", ffill=False)
    close_ah = _align_series(data.get("hkHSAHP"), dates, "close", ffill=False)

    # === Part 1: 短期市场情绪 (6项加权, 占 50%) ===
    # 1. 隐含恐慌/波动率 (权重 25%): 优先使用恒指波幅指数 VHSI 近756日反向百分位
    rets = close_ce.pct_change()
    vol_20 = rets.rolling(20, min_periods=10).std() * np.sqrt(252.0) * 100.0
    s_rv_fallback = _rolling_pct_rank(vol_20, window=756, min_periods=20, invert=True).fillna(50.0)
    s_vhsi_rank = _rolling_pct_rank(close_vhsi, window=756, min_periods=20, invert=True)
    has_vhsi = close_vhsi.notna() & s_vhsi_rank.notna()
    s_vol = pd.Series(np.where(has_vhsi, s_vhsi_rank, s_rv_fallback), index=dates).fillna(50.0)

    # 2. 相对成交额活跃度 (权重 20%): HSCEI 5日均额/60日均额 在近756日中的历史百分位
    vol5 = vol_ce.rolling(5, min_periods=1).mean()
    vol60 = vol_ce.rolling(60, min_periods=15).mean()
    vol_ratio = (vol5 / vol60.replace(0.0, np.nan)).fillna(1.0)
    s_turnover = _rolling_pct_rank(vol_ratio, window=756, min_periods=20).fillna(50.0)

    # 3. 南向资金热度 (权重 20%): 港股通(沪+深)近5日累计净流入在近756日中的历史百分位
    sb_df = data.get("southbound_history")
    if sb_df is not None and not sb_df.empty and "net_inflow" in sb_df.columns:
        sb_s = _align_series(sb_df, dates, "net_inflow", ffill=False)
        sb_5d = sb_s.rolling(5, min_periods=1).sum()
        s_sb_raw = _rolling_pct_rank(sb_5d, window=756, min_periods=20)
        sb_fallback = _rolling_pct_rank(close_ce.pct_change(20), window=756, min_periods=20).fillna(50.0)
        s_southbound = s_sb_raw.fillna(sb_fallback)
        latest_sb_5d = float(sb_5d.iloc[-1]) if pd.notna(sb_5d.iloc[-1]) else None
    else:
        s_southbound = _rolling_pct_rank(close_ce.pct_change(20), window=756, min_periods=20).fillna(50.0)
        latest_sb_5d = None

    # 4. 科技风险偏好 (权重 15%): 恒生科技 vs 恒指 20日超额收益在近756日中的百分位
    ret_hsi_20 = close_hsi.pct_change(20) * 100.0
    ret_tech_20 = close_tech.pct_change(20) * 100.0
    ret_ce_20 = close_ce.pct_change(20) * 100.0
    tech_spread = (ret_tech_20 - ret_hsi_20).fillna(ret_ce_20 - ret_hsi_20).fillna(0.0)
    s_tech_pref = _rolling_pct_rank(tech_spread, window=756, min_periods=20).fillna(50.0)

    # 5. RSI (权重 10%): HSCEI 14日RSI映射 0-100
    rsi_s = compute_rsi(close_ce, 14)
    s_rsi = _scale_series(rsi_s, 20.0, 80.0)

    # 6. 短期动量与AH溢价 (权重 10%): HSCEI 5日涨跌幅百分位 (如有HSAHP则融合其反向百分位)
    s_mom5 = _rolling_pct_rank(close_ce.pct_change(5), window=756, min_periods=20).fillna(50.0)
    s_ah_rank = _rolling_pct_rank(close_ah, window=756, min_periods=20, invert=True)
    has_ah = close_ah.notna() & s_ah_rank.notna()
    s_mom_ah = pd.Series(
        np.where(has_ah, 0.5 * s_mom5 + 0.5 * s_ah_rank, s_mom5),
        index=dates,
    ).fillna(50.0)

    short_term_score = (
        0.25 * s_vol
        + 0.20 * s_turnover
        + 0.20 * s_southbound
        + 0.15 * s_tech_pref
        + 0.10 * s_rsi
        + 0.10 * s_mom_ah
    ).clip(0.0, 100.0)

    # === Part 2: 四宽基价格压力 (两次取中位数, 占 50%) ===
    p_hscei = _broad_index_pressure(close_ce, window=756)
    p_hsi = _broad_index_pressure(close_hsi, window=756)
    p_hstech = _broad_index_pressure(close_tech, window=756)
    p_hscci = _broad_index_pressure(close_hscci, window=756)

    broad_df = pd.concat([p_hscei, p_hsi, p_hstech, p_hscci], axis=1)
    broad_pressure_score = broad_df.median(axis=1, skipna=True).fillna(50.0).clip(0.0, 100.0)

    composite = (0.50 * short_term_score + 0.50 * broad_pressure_score).clip(0.0, 100.0)
    daily_chg = (close_ce.pct_change(1) * 100.0).fillna(0.0)

    out = pd.DataFrame(
        {
            "date": dates,
            "close": close_ce.values,
            "daily_change_pct": daily_chg.values,
            "score": composite.round(2).values,
            "short_term_score": short_term_score.round(2).values,
            "broad_pressure_score": broad_pressure_score.round(2).values,
            "s_vol": s_vol.round(2).values,
            "vhsi_val": close_vhsi.values,
            "has_vhsi": has_vhsi.values,
            "vol_20": vol_20.fillna(0.0).values,
            "s_turnover": s_turnover.round(2).values,
            "vol_ratio": vol_ratio.values,
            "s_southbound": s_southbound.round(2).values,
            "s_tech_pref": s_tech_pref.round(2).values,
            "tech_spread": tech_spread.values,
            "s_rsi": s_rsi.round(2).values,
            "rsi": rsi_s.values,
            "s_mom_ah": s_mom_ah.round(2).values,
            "ret_5d": (close_ce.pct_change(5) * 100.0).fillna(0.0).values,
            "ah_val": close_ah.values,
            "has_ah": has_ah.values,
            "p_hscei": p_hscei.fillna(50.0).round(2).values,
            "p_hsi": p_hsi.fillna(50.0).round(2).values,
            "p_hstech": p_hstech.fillna(50.0).round(2).values,
            "p_hscci": p_hscci.fillna(50.0).round(2).values,
            "chart_hsi": chart_hsi.values,
            "chart_hstech": close_tech.values,
        }
    )
    out.attrs["latest_sb_5d"] = latest_sb_5d
    return out.iloc[29:].reset_index(drop=True)


def _opt_round(val: float) -> Optional[float]:
    return None if pd.isna(val) else round(float(val), 2)


def _format_a_payload(df: pd.DataFrame, history_days: Optional[int]) -> Dict[str, Any]:
    if df.empty:
        raise ValueError("Insufficient data to compute sentiment for A股")

    hist_df = df.iloc[-history_days:] if history_days else df
    history = [
        {
            "date": str(r.date),
            "score": float(r.score),
            "all_a": _opt_round(r.chart_all_a),
            "cyb": _opt_round(r.chart_cyb),
            "kc50": _opt_round(r.chart_kc50),
        }
        for r in hist_df.itertuples(index=False)
    ]

    last = df.iloc[-1]
    score = float(last["score"])
    prev_score = float(df.iloc[-2]["score"]) if len(df) >= 2 else score
    week_score = float(df.iloc[-6]["score"]) if len(df) >= 6 else float(df.iloc[0]["score"])
    month_score = float(df.iloc[-22]["score"]) if len(df) >= 22 else float(df.iloc[0]["score"])

    latest_rzyezb = df.attrs.get("latest_rzyezb")
    margin_raw = f"融资占流通市值 {latest_rzyezb:.2f}%" if latest_rzyezb is not None else "756日动量代理分位"
    breadth_note = df.attrs.get("breadth_note", "宽基涨跌分布代理")
    zt_note = df.attrs.get("zt_note", "短期强势动量代理")

    short_term_items = [
        {
            "id": "volatility",
            "name": "波动率",
            "weight": 25,
            "score": float(last["s_vol"]),
            "raw_value": f"20日年化波动 {last['vol_20']:.1f}%",
            "desc": "观察市场波动带来的紧张程度",
        },
        {
            "id": "turnover",
            "name": "相对换手率",
            "weight": 20,
            "score": float(last["s_turnover"]),
            "raw_value": f"5日/60日量比 {last['vol_ratio']:.2f}x",
            "desc": "比较当前交易活跃度与日常水平",
        },
        {
            "id": "margin",
            "name": "融资融券",
            "weight": 20,
            "score": float(last["s_margin"]),
            "raw_value": margin_raw,
            "desc": "观察杠杆资金的参与热度",
        },
        {
            "id": "breadth",
            "name": "市场宽度",
            "weight": 15,
            "score": float(last["s_breadth"]),
            "raw_value": breadth_note,
            "desc": "观察上涨与下跌股票的整体分布",
        },
        {
            "id": "rsi",
            "name": "RSI",
            "weight": 10,
            "score": float(last["s_rsi"]),
            "raw_value": f"RSI(14) {last['rsi']:.1f}",
            "desc": "衡量价格涨跌的短期动能",
        },
        {
            "id": "limit_ratio",
            "name": "涨跌停比",
            "weight": 10,
            "score": float(last["s_zt_dt"]),
            "raw_value": zt_note,
            "desc": "比较涨停与跌停股票的强弱",
        },
    ]

    broad_pressure_items = [
        {"name": "深证成指", "score": float(last["p_sz"])},
        {"name": "沪深300", "score": float(last["p_hs300"])},
        {"name": "中证500", "score": float(last["p_zz500"])},
        {"name": "中证1000", "score": float(last["p_zz1000"])},
        {"name": "创业板指", "score": float(last["p_cyb"])},
    ]

    return {
        "market": "A股",
        "benchmark_name": "沪深300",
        "benchmark_code": "000300.SH",
        "as_of_date": str(last["date"]),
        "benchmark_close": round(float(last["close"]), 2),
        "benchmark_change_pct": round(float(last["daily_change_pct"]), 2),
        "score": round(score, 2),
        "score_change_1d": round(score - prev_score, 2),
        "score_change_1w": round(score - week_score, 2),
        "score_change_1m": round(score - month_score, 2),
        "sentiment": classify_sentiment(score),
        "ah_premium": None,
        "model_breakdown": {
            "short_term_score": float(last["short_term_score"]),
            "short_term_weight": 50,
            "short_term_items": short_term_items,
            "broad_pressure_score": float(last["broad_pressure_score"]),
            "broad_pressure_weight": 50,
            "broad_pressure_items": broad_pressure_items,
        },
        "indicators": short_term_items,
        "history": history,
    }


def _format_h_payload(df: pd.DataFrame, history_days: Optional[int]) -> Dict[str, Any]:
    if df.empty:
        raise ValueError("Insufficient data to compute sentiment for H股")

    hist_df = df.iloc[-history_days:] if history_days else df
    history = [
        {
            "date": str(r.date),
            "score": float(r.score),
            "hscei": round(float(r.close), 2),
            "hsi": _opt_round(r.chart_hsi),
            "hstech": _opt_round(r.chart_hstech),
        }
        for r in hist_df.itertuples(index=False)
    ]

    last = df.iloc[-1]
    score = float(last["score"])
    prev_score = float(df.iloc[-2]["score"]) if len(df) >= 2 else score
    week_score = float(df.iloc[-6]["score"]) if len(df) >= 6 else float(df.iloc[0]["score"])
    month_score = float(df.iloc[-22]["score"]) if len(df) >= 22 else float(df.iloc[0]["score"])

    ah_val = round(float(last["ah_val"]), 2) if bool(last["has_ah"]) else None
    vol_raw = (
        f"恒指波幅 VHSI {last['vhsi_val']:.2f}"
        if bool(last["has_vhsi"])
        else f"20日年化波动 {last['vol_20']:.1f}%"
    )
    latest_sb_5d = df.attrs.get("latest_sb_5d")
    sb_raw = (
        f"5日南向净流入 {latest_sb_5d / 100.0:+.1f}亿元"
        if latest_sb_5d is not None
        else "756日动量代理分位"
    )
    mom_ah_raw = (
        f"5日 {last['ret_5d']:+.2f}% / AH溢价 {ah_val:.1f}"
        if ah_val is not None
        else f"国企5日 {last['ret_5d']:+.2f}%"
    )

    short_term_items = [
        {
            "id": "volatility",
            "name": "隐含恐慌/波动率",
            "weight": 25,
            "score": float(last["s_vol"]),
            "raw_value": vol_raw,
            "desc": "恒指波幅指数(VHSI)近756日反向分位，越低越偏贪婪",
        },
        {
            "id": "turnover",
            "name": "相对成交额活跃度",
            "weight": 20,
            "score": float(last["s_turnover"]),
            "raw_value": f"5日/60日额比 {last['vol_ratio']:.2f}x",
            "desc": "国企指数近5日成交额相对60日均额的756日分位",
        },
        {
            "id": "southbound",
            "name": "南向资金热度",
            "weight": 20,
            "score": float(last["s_southbound"]),
            "raw_value": sb_raw,
            "desc": "港股通(沪+深)近5日净流入在756日中的历史分位",
        },
        {
            "id": "tech_pref",
            "name": "科技风险偏好",
            "weight": 15,
            "score": float(last["s_tech_pref"]),
            "raw_value": f"科指-恒指 {last['tech_spread']:+.2f}%",
            "desc": "恒生科技相对恒指20日超额收益的756日分位",
        },
        {
            "id": "rsi",
            "name": "RSI",
            "weight": 10,
            "score": float(last["s_rsi"]),
            "raw_value": f"RSI(14) {last['rsi']:.1f}",
            "desc": "国企指数14日相对强弱动能",
        },
        {
            "id": "mom_ah",
            "name": "短期动量与AH溢价",
            "weight": 10,
            "score": float(last["s_mom_ah"]),
            "raw_value": mom_ah_raw,
            "desc": "国企5日短期强弱及AH股溢价反向分位",
        },
    ]

    broad_pressure_items = [
        {"name": "恒生国企指数", "score": float(last["p_hscei"])},
        {"name": "恒生指数", "score": float(last["p_hsi"])},
        {"name": "恒生科技指数", "score": float(last["p_hstech"])},
        {"name": "红筹指数", "score": float(last["p_hscci"])},
    ]

    return {
        "market": "H股",
        "benchmark_name": "恒生中国企业指数",
        "benchmark_code": "HSCEI",
        "as_of_date": str(last["date"]),
        "benchmark_close": round(float(last["close"]), 2),
        "benchmark_change_pct": round(float(last["daily_change_pct"]), 2),
        "score": round(score, 2),
        "score_change_1d": round(score - prev_score, 2),
        "score_change_1w": round(score - week_score, 2),
        "score_change_1m": round(score - month_score, 2),
        "sentiment": classify_sentiment(score),
        "ah_premium": ah_val,
        "model_breakdown": {
            "short_term_score": float(last["short_term_score"]),
            "short_term_weight": 50,
            "short_term_items": short_term_items,
            "broad_pressure_score": float(last["broad_pressure_score"]),
            "broad_pressure_weight": 50,
            "broad_pressure_items": broad_pressure_items,
        },
        "indicators": short_term_items,
        "history": history,
    }


def analyze_markets(
    data: Dict[str, pd.DataFrame],
    history_days: Optional[int] = None,
    realtime_stats: Optional[Dict[str, Optional[int]]] = None,
) -> Dict[str, Any]:
    """Compute Fear & Greed analysis for both A-shares and H-shares."""
    required_a = ["sh000300", "sh000001", "sz399006", "sh000852", "sh000016"]
    required_h = ["hkHSCEI", "hkHSI", "hkHSTECH"]

    for sym in required_a + required_h:
        if sym not in data or data[sym].empty:
            raise RuntimeError(f"Missing required market data: {sym}")

    a_df = _compute_a_share_frame(data, realtime_stats=realtime_stats)
    h_df = _compute_h_share_frame(data)

    a_share = _format_a_payload(a_df, history_days)
    h_share = _format_h_payload(h_df, history_days)

    spread = round(a_share["score"] - h_share["score"], 1)
    if spread >= 12:
        spread_comment = "A股情绪显著强于H股，内资风险偏好高于港股离岸市场"
    elif spread <= -12:
        spread_comment = "H股情绪显著强于A股，港股科技/国企相对走强"
    else:
        spread_comment = "A股与H股情绪基本同步，两地风险偏好差异不大"

    return {
        "updated_at": datetime.now(CN_TZ).strftime("%Y-%m-%d %H:%M:%S CST"),
        "a_share": a_share,
        "h_share": h_share,
        "cross_market": {
            "sentiment_spread_a_minus_h": spread,
            "ah_premium_index": h_share.get("ah_premium"),
            "comment": spread_comment,
        },
    }
