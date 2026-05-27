from __future__ import annotations

import asyncio
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import aiohttp
import pandas as pd

from .utils import RateLimiter, pick_ua, sleep_jitter


class SinaError(RuntimeError):
    pass


def _strip_jsonp(text: str) -> str:
    """
    新浪部分接口返回 JSONP：callback({...})
    """
    m = re.search(r"\((\{.*\}|\[.*\])\)\s*;?\s*$", text, flags=re.S)
    if m:
        return m.group(1)
    return text


@dataclass
class SinaClient:
    concurrency: int = 8
    max_rps: float = 3.0
    timeout_s: int = 30
    max_retries: int = 6

    def __post_init__(self) -> None:
        self._sem = asyncio.Semaphore(self.concurrency)
        self._limiter = RateLimiter(self.max_rps)

    async def _fetch_text(self, session: aiohttp.ClientSession, url: str) -> str:
        """
        带重试与反限流策略的 GET。
        """
        # 对可能被风控的状态码更保守
        backoff = 0.6
        for attempt in range(1, self.max_retries + 1):
            await self._limiter.wait()
            async with self._sem:
                headers = {
                    "User-Agent": pick_ua(),
                    "Accept": "*/*",
                    "Connection": "keep-alive",
                    "Referer": "https://vip.stock.finance.sina.com.cn/",
                }
                try:
                    async with session.get(url, headers=headers, timeout=self.timeout_s) as resp:
                        text = await resp.text(encoding="utf-8", errors="ignore")
                        if resp.status == 200 and text:
                            return text

                        if resp.status in (403, 418, 429, 500, 502, 503, 504):
                            # 进入退避
                            await sleep_jitter(backoff * (2 ** (attempt - 1)), jitter=0.35)
                            continue

                        raise SinaError(f"HTTP {resp.status}: {text[:200]}")
                except (aiohttp.ClientError, asyncio.TimeoutError) as e:
                    if attempt >= self.max_retries:
                        raise SinaError(f"请求失败（{attempt}次重试后放弃）：{url}") from e
                    await sleep_jitter(backoff * (2 ** (attempt - 1)), jitter=0.35)

        raise SinaError(f"请求失败：{url}")

    async def fetch_stock_list(self) -> pd.DataFrame:
        """
        获取沪深A股列表。

        使用新浪 Market Center API（JSONP）。
        返回字段：symbol（sh600000/sz000001）、code（600000/000001）、name、exchange（sh/sz）
        """
        # 部分网络环境对 https / vip 子域访问不稳定，提供 http 兜底
        base_candidates = [
            "https://vip.stock.finance.sina.com.cn/mkt/api/jsonp.php",
            "http://vip.stock.finance.sina.com.cn/mkt/api/jsonp.php",
        ]
        node = "hs_a"

        last_err: Exception | None = None
        rows: list[dict[str, Any]] = []

        for base in base_candidates:
            try:
                async with aiohttp.ClientSession() as session:
                    # 用一页探测接口是否正常
                    first_url = (
                        f"{base}/var%20t1=/Market_Center.getHQNodeData?"
                        f"page=1&num=80&sort=symbol&asc=1&node={node}&symbol=&_s_r_a=init"
                    )
                    text = await self._fetch_text(session, first_url)
                    raw = json.loads(_strip_jsonp(text))
                    if not isinstance(raw, list):
                        raise SinaError(f"股票列表返回格式异常：{text[:200]}")

                    # 继续翻页直到为空
                    page = 1
                    while True:
                        url = (
                            f"{base}/var%20t{page}=/Market_Center.getHQNodeData?"
                            f"page={page}&num=200&sort=symbol&asc=1&node={node}&symbol=&_s_r_a=init"
                        )
                        text = await self._fetch_text(session, url)
                        arr = json.loads(_strip_jsonp(text))
                        if not arr:
                            break
                        if not isinstance(arr, list):
                            break
                        rows.extend(arr)
                        page += 1
                        # 轻微随机间隔，进一步降低风控概率
                        await sleep_jitter(0.15, jitter=0.5)

                # 若成功拿到数据则退出候选循环
                if rows:
                    break
            except Exception as e:
                last_err = e
                rows = []
                continue

        if not rows and last_err is not None:
            raise SinaError("获取股票列表失败（所有候选域名均不可用）。") from last_err

        # 标准化
        out = []
        for r in rows:
            sym = r.get("symbol") or ""
            name = r.get("name") or r.get("sname") or ""
            m = re.match(r"^(sh|sz)(\d{6})$", sym)
            if not m:
                continue
            exch, code = m.group(1), m.group(2)
            out.append({"symbol": sym, "code": code, "name": name, "exchange": exch})

        df = pd.DataFrame(out).drop_duplicates(subset=["symbol"]).reset_index(drop=True)
        return df

    async def _fetch_daily_kline_with_session(
        self, session: aiohttp.ClientSession, symbol: str, datalen: int
    ) -> pd.DataFrame:
        """
        获取单只股票日线K线（最近 datalen 条，建议 240~260 覆盖近一年交易日）。

        注意：新浪该接口通常返回字段 day/open/high/low/close/volume，
        部分情况下包含 amount（成交额）。本工程会尽量兼容。
        """
        base_candidates = [
            "https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/",
            "http://money.finance.sina.com.cn/quotes_service/api/json_v2.php/",
        ]

        last_err: Exception | None = None
        text: str | None = None
        for base in base_candidates:
            try:
                url = f"{base}CN_MarketData.getKLineData?symbol={symbol}&scale=240&ma=no&datalen={datalen}"
                text = await self._fetch_text(session, url)
                if text:
                    break
            except Exception as e:
                last_err = e
                continue
        if not text:
            raise SinaError(f"K线获取失败：{symbol}") from last_err

        try:
            arr = json.loads(_strip_jsonp(text))
        except json.JSONDecodeError as e:
            raise SinaError(f"K线JSON解析失败：{symbol} / {text[:200]}") from e

        if not isinstance(arr, list) or not arr:
            return pd.DataFrame()

        df = pd.DataFrame(arr)

        # 类型转换
        for col in ["open", "high", "low", "close", "volume", "amount"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        if "day" in df.columns:
            df["date"] = pd.to_datetime(df["day"], errors="coerce")
        elif "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"], errors="coerce")

        df = df.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
        df["symbol"] = symbol
        return df

    async def fetch_daily_kline(self, symbol: str, datalen: int = 260) -> pd.DataFrame:
        async with aiohttp.ClientSession() as session:
            return await self._fetch_daily_kline_with_session(session, symbol=symbol, datalen=datalen)

    async def fetch_daily_kline_cached(
        self,
        symbol: str,
        datalen: int,
        cache_dir: Path,
        force: bool = False,
    ) -> pd.DataFrame:
        """
        带本地缓存的日线获取（parquet）。
        """
        cache_dir.mkdir(parents=True, exist_ok=True)
        fp = cache_dir / f"{symbol}.parquet"

        if (not force) and fp.exists():
            try:
                return pd.read_parquet(fp)
            except Exception:
                # 缓存损坏则强制重拉
                pass

        df = await self.fetch_daily_kline(symbol=symbol, datalen=datalen)
        if not df.empty:
            df.to_parquet(fp, index=False)
        return df

    async def fetch_many_daily(
        self,
        symbols: list[str],
        datalen: int,
        cache_dir: Path,
        force: bool = False,
    ) -> dict[str, pd.DataFrame]:
        """
        批量获取日线（带缓存），返回 symbol->DataFrame。
        """

        async with aiohttp.ClientSession() as session:

            async def _one(sym: str) -> tuple[str, pd.DataFrame]:
                cache_dir.mkdir(parents=True, exist_ok=True)
                fp = cache_dir / f"{sym}.parquet"

                if (not force) and fp.exists():
                    try:
                        return sym, pd.read_parquet(fp)
                    except Exception:
                        pass

                df = await self._fetch_daily_kline_with_session(session, symbol=sym, datalen=datalen)
                if not df.empty:
                    df.to_parquet(fp, index=False)
                return sym, df

            tasks = [_one(s) for s in symbols]
            out: dict[str, pd.DataFrame] = {}
            for coro in asyncio.as_completed(tasks):
                sym, df = await coro
                out[sym] = df
                if random.random() < 0.03:
                    await sleep_jitter(0.2, jitter=0.6)
            return out
