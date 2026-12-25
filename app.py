"""Web service for A-share & H-share Fear & Greed sentiment analysis."""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Optional
from urllib.parse import parse_qs, urlparse

from data_fetcher import fetch_a_share_realtime_stats, fetch_all_market_data
from sentiment_engine import analyze_markets
from stock_screener import run_stock_screener

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("fear_greed_web")

BASE_DIR = Path(__file__).absolute().parent
STATIC_DIR = BASE_DIR / "static"
CACHE_TTL_SECONDS = int(os.environ.get("CACHE_TTL_SECONDS", "300"))
PORT = int(os.environ.get("PORT", "8787"))

_cache_lock = threading.Lock()
_cache_payload: Optional[Dict[str, Any]] = None
_cache_timestamp: float = 0.0

_screener_lock = threading.Lock()
_screener_payload: Optional[Dict[str, Any]] = None
_screener_timestamp: float = 0.0
SCREENER_TTL_SECONDS = int(os.environ.get("SCREENER_TTL_SECONDS", "600"))


def get_sentiment_report(force_refresh: bool = False) -> Dict[str, Any]:
    """Return cached or freshly computed sentiment analysis."""
    global _cache_payload, _cache_timestamp
    now = time.time()
    with _cache_lock:
        if (
            not force_refresh
            and _cache_payload is not None
            and (now - _cache_timestamp) < CACHE_TTL_SECONDS
        ):
            return {**_cache_payload, "cached": True}

    logger.info("Fetching fresh A-share & H-share market data...")
    market_data = fetch_all_market_data(full_history=True)
    realtime_stats = fetch_a_share_realtime_stats()
    report = analyze_markets(market_data, history_days=None, realtime_stats=realtime_stats)

    with _cache_lock:
        _cache_payload = report
        _cache_timestamp = time.time()

    return {**report, "cached": False}


def get_screener_report(force_refresh: bool = False) -> Dict[str, Any]:
    """Return cached or freshly scanned high-win-rate stock screener results."""
    global _screener_payload, _screener_timestamp
    now = time.time()
    with _screener_lock:
        if (
            not force_refresh
            and _screener_payload is not None
            and (now - _screener_timestamp) < SCREENER_TTL_SECONDS
        ):
            return {**_screener_payload, "cached": True}

    logger.info("Running index-gated (>60%%) technical stock screener...")
    market_data = fetch_all_market_data(full_history=True)
    result = run_stock_screener(market_data=market_data, min_win_rate=60.0)

    with _screener_lock:
        _screener_payload = result
        _screener_timestamp = time.time()

    return {**result, "cached": False}


class SentimentRequestHandler(BaseHTTPRequestHandler):
    """HTTP handler serving the dashboard UI and JSON APIs."""

    server_version = "FearGreedService/1.0"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        logger.info("%s - %s", self.address_string(), format % args)

    def _send_json(self, status: int, body: Dict[str, Any]) -> None:
        raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _send_file(self, path: Path, content_type: str) -> None:
        if not path.is_file():
            self.send_error(HTTPStatus.NOT_FOUND, "File not found")
            return
        raw = path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path

        if path in ("/", "/index.html"):
            self._send_file(STATIC_DIR / "index.html", "text/html; charset=utf-8")
            return

        if path == "/api/health":
            self._send_json(
                HTTPStatus.OK,
                {"status": "ok", "cache_ttl_seconds": CACHE_TTL_SECONDS},
            )
            return

        if path == "/api/sentiment":
            qs = parse_qs(parsed.query)
            force_refresh = qs.get("refresh", ["0"])[0] in ("1", "true", "yes")
            try:
                report = get_sentiment_report(force_refresh=force_refresh)
                self._send_json(HTTPStatus.OK, report)
            except Exception as exc:
                logger.exception("Failed to generate sentiment report")
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"error": "数据抓取或情绪计算失败", "detail": str(exc)},
                )
            return

        if path == "/api/screener":
            qs = parse_qs(parsed.query)
            force_refresh = qs.get("refresh", ["0"])[0] in ("1", "true", "yes")
            try:
                screener = get_screener_report(force_refresh=force_refresh)
                self._send_json(HTTPStatus.OK, screener)
            except Exception as exc:
                logger.exception("Failed to run stock screener")
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"error": "技术指标选股扫描失败", "detail": str(exc)},
                )
            return

        self.send_error(HTTPStatus.NOT_FOUND, "Not Found")


def run_server(host: str = "127.0.0.1", port: int = PORT) -> None:
    server = ThreadingHTTPServer((host, port), SentimentRequestHandler)
    logger.info("Fear & Greed Web Service listening at http://%s:%d", host, port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("Shutting down server...")
    finally:
        server.server_close()


if __name__ == "__main__":
    run_server()
