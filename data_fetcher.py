"""Market data fetcher for A-share and H-share Fear & Greed analysis."""

from __future__ import annotations

import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import requests

logger = logging.getLogger(__name__)

CACHE_DIR = Path(__file__).absolute().parent / "cache"

# Tencent/Sina symbols -> (Eastmoney secid, Human name)
INDEX_DEFINITIONS: Dict[str, tuple[str, str]] = {
    "sh000300": ("1.000300", "沪深300"),
    "sh000001": ("1.000001", "上证指数"),
    "sz399001": ("0.399001", "深证成指"),
    "sh000905": ("1.000905", "中证500"),
    "sz399006": ("0.399006", "创业板指"),
    "sh000852": ("1.000852", "中证1000"),
    "sh000016": ("1.000016", "上证50"),
    "sh000688": ("1.000688", "科创50"),
    "sz399317": ("0.399317", "国证A指(万得全A替代)"),
    "hkHSCEI": ("100.HSCEI", "恒生中国企业指数"),
    "hkHSI": ("100.HSI", "恒生指数"),
    "hkHSTECH": ("124.HSTECH", "恒生科技指数"),
    "hkHSCCI": ("100.HSCCI", "红筹指数"),
    "hkVHSI": ("100.VHSI", "恒指波幅指数"),
    "hkHSAHP": ("100.HSAHP", "AH股溢价指数"),
}


def _make_session() -> requests.Session:
    session = requests.Session()
    session.trust_env = False
    session.headers.update(
        {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36"
            ),
            "Connection": "close",
        }
    )
    return session


def _prev_day_str(date_str: str) -> str:
    dt = datetime.strptime(date_str, "%Y-%m-%d") - timedelta(days=1)
    return dt.strftime("%Y-%m-%d")


def _load_disk_cache(symbol: str, max_age_seconds: int = 1800) -> Optional[pd.DataFrame]:
    path = CACHE_DIR / f"{symbol}.json"
    if not path.is_file():
        return None
    try:
        age = time.time() - path.stat().st_mtime
        if age > max_age_seconds:
            return None
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not raw:
            return None
        return pd.DataFrame(raw)
    except Exception:
        return None


def _load_disk_cache_stale(symbol: str) -> Optional[pd.DataFrame]:
    path = CACHE_DIR / f"{symbol}.json"
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return pd.DataFrame(raw) if raw else None
    except Exception:
        return None


def _save_disk_cache(symbol: str, df: pd.DataFrame) -> None:
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        path = CACHE_DIR / f"{symbol}.json"
        path.write_text(df.to_json(orient="records"), encoding="utf-8")
    except Exception as exc:
        logger.debug("Failed to save disk cache for %s: %s", symbol, exc)


def fetch_sina_kline(symbol: str, datalen: int = 6000) -> Optional[pd.DataFrame]:
    """Fetch daily OHLCV klines from Sina Finance (A-share indices)."""
    if symbol.startswith("hk"):
        return None
    url = (
        "https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/"
        f"CN_MarketData.getKLineData?symbol={symbol}&scale=240&ma=no&datalen={datalen}"
    )
    session = _make_session()
    try:
        resp = session.get(url, timeout=10)
        resp.raise_for_status()
        payload = resp.json()
        if not isinstance(payload, list) or not payload:
            return None
        rows = []
        for item in payload:
            rows.append(
                {
                    "date": str(item["day"]),
                    "open": float(item["open"]),
                    "close": float(item["close"]),
                    "high": float(item["high"]),
                    "low": float(item["low"]),
                    "volume": float(item.get("volume") or 0.0),
                }
            )
        df = pd.DataFrame(rows)
        df = df.drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)
        return df
    except Exception as exc:
        logger.warning("Sina kline fetch failed for %s: %s", symbol, exc)
        return None


def fetch_tencent_kline(
    symbol: str,
    limit: Optional[int] = None,
    full_history: bool = True,
) -> Optional[pd.DataFrame]:
    """Fetch daily OHLCV klines from Tencent Finance (paginating for full history)."""
    if symbol == "hkHSAHP":
        return None
    endpoint = "hkfqkline" if symbol.startswith("hk") else "fqkline"
    page_size = min(limit, 2000) if limit else 2000
    max_pages = 1 if (limit and limit <= 2000 and not full_history) else 12

    all_rows: List[Dict[str, object]] = []
    end_date = ""
    session = _make_session()

    for _ in range(max_pages):
        url = (
            f"https://web.ifzq.gtimg.cn/appstock/app/{endpoint}/get"
            f"?param={symbol},day,,{end_date},{page_size},qfq"
        )
        try:
            resp = session.get(url, timeout=10)
            resp.raise_for_status()
            payload = resp.json()
            data_obj = payload.get("data")
            if not isinstance(data_obj, dict):
                break
            raw_days = data_obj.get(symbol, {}).get("day", [])
            if not raw_days:
                break

            page_rows = []
            for item in raw_days:
                if len(item) < 6:
                    continue
                page_rows.append(
                    {
                        "date": str(item[0]),
                        "open": float(item[1]),
                        "close": float(item[2]),
                        "high": float(item[3]),
                        "low": float(item[4]),
                        "volume": float(item[5]) if item[5] not in ("", None) else 0.0,
                    }
                )
            if not page_rows:
                break

            all_rows.extend(page_rows)
            if not full_history or len(raw_days) < page_size:
                break

            earliest = min(r["date"] for r in page_rows)
            next_end = _prev_day_str(str(earliest))
            if next_end == end_date:
                break
            end_date = next_end
        except Exception as exc:
            logger.warning("Tencent kline fetch failed for %s (end=%s): %s", symbol, end_date, exc)
            break

    if not all_rows:
        return None
    df = pd.DataFrame(all_rows)
    df = df.drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)
    if limit and not full_history:
        df = df.iloc[-limit:].reset_index(drop=True)
    return df


def fetch_eastmoney_kline(secid: str, limit: int = 10000) -> Optional[pd.DataFrame]:
    """Fetch daily OHLCV klines from Eastmoney as primary (for HSAHP) or fallback."""
    url = (
        "https://push2his.eastmoney.com/api/qt/stock/kline/get"
        f"?secid={secid}&fields1=f1,f2,f3,f4,f5,f6"
        f"&fields2=f51,f52,f53,f54,f55,f56,f57,f58&klt=101&fqt=1&end=20500101&lmt={limit}"
    )
    for attempt in range(2):
        session = _make_session()
        try:
            resp = session.get(url, timeout=10)
            resp.raise_for_status()
            data = resp.json().get("data") or {}
            klines = data.get("klines") or []
            if not klines:
                return None
            rows = []
            for line in klines:
                parts = line.split(",")
                if len(parts) < 6:
                    continue
                rows.append(
                    {
                        "date": parts[0],
                        "open": float(parts[1]),
                        "close": float(parts[2]),
                        "high": float(parts[3]),
                        "low": float(parts[4]),
                        "volume": float(parts[5]),
                    }
                )
            if not rows:
                return None
            df = pd.DataFrame(rows)
            df = df.drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)
            return df
        except Exception as exc:
            logger.warning("Eastmoney kline attempt %d failed for %s: %s", attempt + 1, secid, exc)
            time.sleep(0.25)
    return None


def fetch_single_index(
    symbol: str,
    limit: Optional[int] = None,
    full_history: bool = True,
) -> Optional[pd.DataFrame]:
    """Fetch daily klines for a symbol with multi-source fallback and disk cache."""
    cached = _load_disk_cache(symbol, max_age_seconds=900)
    if cached is not None and len(cached) >= 60:
        return cached

    secid, _ = INDEX_DEFINITIONS[symbol]
    df: Optional[pd.DataFrame] = None

    if symbol == "hkHSAHP":
        df = fetch_eastmoney_kline(secid, limit=limit or 10000)
    elif not symbol.startswith("hk"):
        # Use Sina first for A-share indices (single fast request, no burst 501)
        df = fetch_sina_kline(symbol, datalen=limit or 6000)
        if df is None or len(df) < 60:
            df = fetch_tencent_kline(symbol, limit=limit, full_history=full_history)
        if df is None or len(df) < 60:
            df = fetch_eastmoney_kline(secid, limit=limit or 10000)
    else:
        df = fetch_tencent_kline(symbol, limit=limit, full_history=full_history)
        if df is None or len(df) < 60:
            df = fetch_eastmoney_kline(secid, limit=limit or 10000)

    if df is not None and not df.empty:
        _save_disk_cache(symbol, df)
        return df

    stale = _load_disk_cache_stale(symbol)
    if stale is not None and not stale.empty:
        logger.warning("Using stale disk cache for %s", symbol)
        return stale
    return None


def fetch_margin_history(page_size: int = 800) -> Optional[pd.DataFrame]:
    """Fetch A-share margin trading history from Eastmoney Datacenter."""
    cached = _load_disk_cache("margin_history", max_age_seconds=1800)
    if cached is not None and len(cached) >= 100:
        return cached

    url = (
        "https://datacenter-web.eastmoney.com/api/data/v1/get"
        "?reportName=RPTA_RZRQ_LSHJ&columns=DIM_DATE,RZYE,RZYEZB,RZMRE"
        f"&pageNumber=1&pageSize={page_size}&sortColumns=DIM_DATE&sortTypes=-1"
    )
    session = _make_session()
    try:
        resp = session.get(url, timeout=10)
        resp.raise_for_status()
        rows_raw = resp.json().get("result", {}).get("data") or []
        if not rows_raw:
            return _load_disk_cache_stale("margin_history")
        rows = []
        for item in rows_raw:
            dt = str(item.get("DIM_DATE", ""))[:10]
            if not dt:
                continue
            rows.append(
                {
                    "date": dt,
                    "rzye": float(item.get("RZYE") or 0.0),
                    "rzyezb": float(item.get("RZYEZB") or 0.0),
                    "rzmre": float(item.get("RZMRE") or 0.0),
                }
            )
        df = pd.DataFrame(rows).drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)
        if not df.empty:
            _save_disk_cache("margin_history", df)
        return df
    except Exception as exc:
        logger.warning("Failed to fetch margin history: %s", exc)
        return _load_disk_cache_stale("margin_history")


def fetch_southbound_history(page_size: int = 1600) -> Optional[pd.DataFrame]:
    """Fetch Southbound Stock Connect daily net inflow history from Eastmoney."""
    cached = _load_disk_cache("southbound_history", max_age_seconds=1800)
    if cached is not None and len(cached) >= 100:
        return cached

    url = (
        "https://datacenter-web.eastmoney.com/api/data/v1/get"
        "?reportName=RPT_MUTUAL_DEAL_HISTORY"
        "&columns=TRADE_DATE,MUTUAL_TYPE,NET_DEAL_AMT"
        '&filter=(MUTUAL_TYPE%20in%20(%22002%22,%22004%22))'
        f"&pageNumber=1&pageSize={page_size}&sortColumns=TRADE_DATE&sortTypes=-1"
    )
    session = _make_session()
    try:
        resp = session.get(url, timeout=10)
        resp.raise_for_status()
        rows_raw = resp.json().get("result", {}).get("data") or []
        if not rows_raw:
            return _load_disk_cache_stale("southbound_history")
        daily: Dict[str, float] = {}
        for item in rows_raw:
            dt = str(item.get("TRADE_DATE", ""))[:10]
            if not dt:
                continue
            amt = float(item.get("NET_DEAL_AMT") or 0.0)
            daily[dt] = daily.get(dt, 0.0) + amt
        df = pd.DataFrame([{"date": k, "net_inflow": v} for k, v in daily.items()])
        df = df.sort_values("date").reset_index(drop=True)
        if not df.empty:
            _save_disk_cache("southbound_history", df)
        return df
    except Exception as exc:
        logger.warning("Failed to fetch southbound history: %s", exc)
        return _load_disk_cache_stale("southbound_history")


def fetch_a_share_realtime_stats() -> Dict[str, Optional[int]]:
    """Fetch latest A-share limit-up/down and up/down counts when available."""
    stats: Dict[str, Optional[int]] = {
        "zt_count": None,
        "dt_count": None,
        "up_count": None,
        "down_count": None,
    }
    session = _make_session()
    today_str = datetime.now().strftime("%Y%m%d")
    try:
        r_zt = session.get(
            f"https://push2ex.eastmoney.com/getTopicZTPool?ut=7eea3edcaed734bea9cbfc24409ed989&dpt=wz.ztzt&Pageindex=0&pagesize=1&sort=fbt%3Aasc&date={today_str}",
            timeout=5,
        )
        if r_zt.ok:
            stats["zt_count"] = r_zt.json().get("data", {}).get("tc")
    except Exception:
        pass
    try:
        r_dt = session.get(
            f"https://push2ex.eastmoney.com/getTopicDTPool?ut=7eea3edcaed734bea9cbfc24409ed989&dpt=wz.ztzt&Pageindex=0&pagesize=1&sort=fund%3Aasc&date={today_str}",
            timeout=5,
        )
        if r_dt.ok:
            stats["dt_count"] = r_dt.json().get("data", {}).get("tc")
    except Exception:
        pass
    try:
        r_sh = session.get("https://push2.eastmoney.com/api/qt/stock/get?secid=1.000001&fields=f104,f105", timeout=5)
        r_sz = session.get("https://push2.eastmoney.com/api/qt/stock/get?secid=0.399001&fields=f104,f105", timeout=5)
        if r_sh.ok and r_sz.ok:
            d_sh = r_sh.json().get("data") or {}
            d_sz = r_sz.json().get("data") or {}
            up = int(d_sh.get("f104") or 0) + int(d_sz.get("f104") or 0)
            down = int(d_sh.get("f105") or 0) + int(d_sz.get("f105") or 0)
            if up + down > 100:
                stats["up_count"] = up
                stats["down_count"] = down
    except Exception:
        pass
    return stats


def fetch_all_market_data(
    limit: Optional[int] = None,
    full_history: bool = True,
) -> Dict[str, pd.DataFrame]:
    """Fetch all A-share and H-share benchmark indices concurrently."""
    results: Dict[str, pd.DataFrame] = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        future_map = {
            pool.submit(fetch_single_index, sym, limit, full_history): sym
            for sym in INDEX_DEFINITIONS
        }
        margin_future = pool.submit(fetch_margin_history, 800)
        southbound_future = pool.submit(fetch_southbound_history, 1600)
        for future in as_completed(future_map):
            sym = future_map[future]
            try:
                df = future.result()
                if df is not None and not df.empty:
                    results[sym] = df
            except Exception as exc:
                logger.warning("Unexpected error fetching %s: %s", sym, exc)
        try:
            margin_df = margin_future.result()
            if margin_df is not None and not margin_df.empty:
                results["margin_history"] = margin_df
        except Exception as exc:
            logger.warning("Margin history future failed: %s", exc)
        try:
            sb_df = southbound_future.result()
            if sb_df is not None and not sb_df.empty:
                results["southbound_history"] = sb_df
        except Exception as exc:
            logger.warning("Southbound history future failed: %s", exc)
    return results
