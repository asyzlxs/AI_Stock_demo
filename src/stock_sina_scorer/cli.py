from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from .backtest import backtest_score_strategy
from .scoring import ScoreWeights, score_latest, total_score
from .sina_client import SinaClient


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="stock-sina", description="新浪数据源：沪深A股打分与回测")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_score = sub.add_parser("score-all", help="批量拉取沪深A股近一年日线并计算最新得分，输出 hgt/sgt 两个 CSV")
    p_score.add_argument("--datalen", type=int, default=260, help="每只股票拉取的K线条数（近一年交易日建议 240~260）")
    p_score.add_argument("--concurrency", type=int, default=8, help="并发数上限（建议 4~12）")
    p_score.add_argument("--max-rps", type=float, default=3.0, help="全局每秒请求数上限（防限流）")
    p_score.add_argument("--cache-dir", type=str, default="./cache", help="K线缓存目录（parquet）")
    p_score.add_argument("--out-dir", type=str, default="./outputs", help="输出目录")
    p_score.add_argument("--force", action="store_true", help="忽略缓存，强制重新抓取")
    p_score.add_argument("--limit", type=int, default=0, help="仅处理前 N 只股票（调试用，0 表示全部）")

    p_bt = sub.add_parser("backtest", help="单股回测：score>=阈值买入，N天后卖出（最近一年范围）")
    p_bt.add_argument("--symbol", required=True, help="股票symbol，如 sh600519 / sz000001")
    p_bt.add_argument("--datalen", type=int, default=260, help="拉取K线条数")
    p_bt.add_argument("--threshold", type=int, default=40, help="触发买入的总分阈值")
    p_bt.add_argument("--hold-days", type=int, default=10, help="持有交易日数")
    p_bt.add_argument("--cache-dir", type=str, default="./cache", help="K线缓存目录（parquet）")
    p_bt.add_argument("--force", action="store_true", help="忽略缓存，强制重新抓取")
    p_bt.add_argument("--concurrency", type=int, default=4, help="并发数上限")
    p_bt.add_argument("--max-rps", type=float, default=2.0, help="全局每秒请求数上限")

    return p


async def _run_score_all(args: argparse.Namespace) -> None:
    client = SinaClient(concurrency=args.concurrency, max_rps=args.max_rps)
    cache_dir = Path(args.cache_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    stock_list = await client.fetch_stock_list()
    if args.limit and args.limit > 0:
        stock_list = stock_list.head(args.limit).reset_index(drop=True)

    symbols = stock_list["symbol"].tolist()

    # 批量抓取
    data = await client.fetch_many_daily(symbols=symbols, datalen=args.datalen, cache_dir=cache_dir, force=args.force)

    # 计算最新得分并组装输出
    rows = []
    for _, r in tqdm(stock_list.iterrows(), total=len(stock_list), desc="Scoring"):
        sym = r["symbol"]
        name = r["name"]
        code = r["code"]
        exch = r["exchange"]

        df = data.get(sym)
        if df is None or df.empty:
            continue

        s = score_latest(df, weights=ScoreWeights())
        row = {
            "name": name,
            "code": code,
            "symbol": sym,
            "exchange": exch,
            "latest_close": float(df["close"].iloc[-1]),
            "total_score": total_score(s),
            **s,
        }
        rows.append(row)

    out_df = pd.DataFrame(rows)
    if out_df.empty:
        print("未生成任何结果（可能网络失败或接口变更）。")
        return

    # 分市场输出：hgt(沪) / sgt(深)
    hgt = out_df[out_df["exchange"] == "sh"].sort_values(["total_score", "symbol"], ascending=[False, True])
    sgt = out_df[out_df["exchange"] == "sz"].sort_values(["total_score", "symbol"], ascending=[False, True])

    hgt_fp = out_dir / "hgt_scores.csv"
    sgt_fp = out_dir / "sgt_scores.csv"

    hgt.to_csv(hgt_fp, index=False, encoding="utf-8-sig")
    sgt.to_csv(sgt_fp, index=False, encoding="utf-8-sig")

    print(f"完成：{hgt_fp} / {sgt_fp}")


async def _run_backtest(args: argparse.Namespace) -> None:
    client = SinaClient(concurrency=args.concurrency, max_rps=args.max_rps)
    cache_dir = Path(args.cache_dir)

    df = await client.fetch_daily_kline_cached(args.symbol, datalen=args.datalen, cache_dir=cache_dir, force=args.force)
    if df.empty:
        print("未获取到K线数据。")
        return

    res, trades_df = backtest_score_strategy(
        symbol=args.symbol,
        df=df,
        threshold=args.threshold,
        hold_days=args.hold_days,
    )

    print(
        f"{args.symbol} 回测结果：交易次数={res.trades}，胜率={res.win_rate:.2%}，"
        f"平均收益={res.avg_return:.2%}，累计简单收益(求和)={res.total_return_simple:.2%}"
    )
    if not trades_df.empty:
        print(trades_df.tail(20).to_string(index=False))


def main() -> None:
    args = _build_parser().parse_args()
    if args.cmd == "score-all":
        asyncio.run(_run_score_all(args))
    elif args.cmd == "backtest":
        asyncio.run(_run_backtest(args))
    else:
        raise SystemExit(f"未知命令：{args.cmd}")
 
