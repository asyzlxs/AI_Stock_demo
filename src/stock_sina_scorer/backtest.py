from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .scoring import ScoreWeights, enrich_with_latest_indicators


@dataclass(frozen=True)
class BacktestResult:
    symbol: str
    trades: int
    win_rate: float
    avg_return: float
    total_return_simple: float


def compute_daily_scores(df: pd.DataFrame, weights: ScoreWeights = ScoreWeights()) -> pd.DataFrame:
     """
     计算每个交易日的指标得分与总分（用于回测）。
     """
     if df is None or df.empty:
         return pd.DataFrame()
 
     d = enrich_with_latest_indicators(df).copy()
 
     # 金叉：MA5 上穿 MA20
     d["golden_cross"] = (
         (d["ma5"].shift(1) <= d["ma20"].shift(1)) & (d["ma5"] > d["ma20"])
     ).astype(int) * weights.golden_cross
 
     # 多头排列：Close > MA5 > MA20 > MA60
     d["bull_stack"] = (
         (d["close"] > d["ma5"]) & (d["ma5"] > d["ma20"]) & (d["ma20"] > d["ma60"])
     ).astype(int) * weights.bull_stack
 
     # RSI 超卖反弹：RSI 昨日 <30 今日 >=30
     d["rsi_rebound"] = ((d["rsi14"].shift(1) < 30) & (d["rsi14"] >= 30)).astype(int) * weights.rsi_rebound
 
     # MACD 柱转正：hist 昨日<=0 今日>0
     d["macd_hist_pos"] = ((d["macd_hist"].shift(1) <= 0) & (d["macd_hist"] > 0)).astype(int) * weights.macd_hist_pos
 
     # MACD 底背离：为性能起见，使用“滚动近似”——对每一日用过去窗口判定会很慢，
     # 回测里通常只需一个可复现的近似：当前 close 创近 120 日新低，但 DIF 高于 120 日内前低时 DIF
     lookback = 120
     min_gap = 5
     c = d["close"]
     dif = d["macd_dif"]
     rolling_min = c.rolling(lookback, min_periods=lookback).min()
 
     # 找到窗口内“前低点”的 DIF：用 expanding + mask 近似（可解释、速度快）
     # 具体：在 lookback 窗口中，除去最近 min_gap 天，取最小 close 对应的 DIF
     prev_low_dif = pd.Series(index=d.index, dtype="float64")
     for i in range(len(d)):
         if i < lookback:
             continue
         start = i - lookback + 1
         end = max(start, i - min_gap)  # 不含最近 min_gap 天
         if end <= start:
             continue
         window_close = c.iloc[start:end]
         j = int(window_close.values.argmin())
         prev_low_dif.iloc[i] = dif.iloc[start + j]
 
     d["macd_bull_div"] = ((c <= rolling_min) & (dif > prev_low_dif)).astype(int) * weights.macd_bull_div
 
     # 放量突破：volume > 2 * 20日均量
     d["vol_breakout"] = (d["volume"] > 2.0 * d["vol_ma20"]).astype(int) * weights.vol_breakout
 
     # 60日新高：close >= rolling max 60
     d["high_60d"] = (d["close"] >= d["high_60"]).astype(int) * weights.high_60d
 
     # ATR 收缩后放大：最近 20 日 ATR 最小值在近 10 日内，且今日 ATR > 1.5 * min
     atr_lb = 20
     recent_min_within = 10
     expand_multiple = 1.5
     atr20 = d["atr14"].rolling(atr_lb, min_periods=atr_lb)
     atr_min = atr20.min()
 
     # min 位置：用 rolling apply 返回距离末尾的距离（性能可接受：atr_lb=20）
     def _dist_to_end(x: np.ndarray) -> float:
         if np.all(~np.isfinite(x)):
             return np.nan
         idx = int(np.nanargmin(x))
         return (len(x) - 1) - idx
 
     atr_min_dist = d["atr14"].rolling(atr_lb, min_periods=atr_lb).apply(_dist_to_end, raw=True)
     d["atr_breakout"] = (
         (atr_min_dist <= recent_min_within) & (d["atr14"] > expand_multiple * atr_min)
     ).astype(int) * weights.atr_breakout
 
     score_cols = [
         "golden_cross",
         "bull_stack",
         "rsi_rebound",
         "macd_hist_pos",
         "macd_bull_div",
         "vol_breakout",
         "high_60d",
         "atr_breakout",
     ]
     d["total_score"] = d[score_cols].sum(axis=1).astype(int)
 
     return d
 
 
def backtest_score_strategy(
    symbol: str,
    df: pd.DataFrame,
    threshold: int = 40,
    hold_days: int = 10,
    weights: ScoreWeights = ScoreWeights(),
) -> tuple[BacktestResult, pd.DataFrame]:
     """
     回测规则：
     - 当日 total_score >= threshold 时买入（以当日收盘价计）
     - 持有 hold_days 个交易日后卖出（以卖出日收盘价计）
     - 每个触发独立作为一笔交易（允许重叠；如需“持仓中不重复开仓”可自行改造）
 
     返回：(统计结果, trades_df)
     """
     scored = compute_daily_scores(df, weights=weights)
     if scored.empty:
         res = BacktestResult(symbol=symbol, trades=0, win_rate=0.0, avg_return=0.0, total_return_simple=0.0)
         return res, pd.DataFrame()
 
     triggers = scored.index[scored["total_score"] >= threshold].tolist()
 
     trades = []
     for idx in triggers:
         sell_idx = idx + hold_days
         if sell_idx >= len(scored):
             continue
         buy_price = float(scored.loc[idx, "close"])
         sell_price = float(scored.loc[sell_idx, "close"])
         if not (np.isfinite(buy_price) and np.isfinite(sell_price) and buy_price > 0):
             continue
         ret = (sell_price / buy_price) - 1.0
         trades.append(
             {
                 "buy_date": scored.loc[idx, "date"],
                 "sell_date": scored.loc[sell_idx, "date"],
                 "buy_close": buy_price,
                 "sell_close": sell_price,
                 "return": ret,
                 "buy_score": int(scored.loc[idx, "total_score"]),
             }
         )
 
     trades_df = pd.DataFrame(trades)
     if trades_df.empty:
         res = BacktestResult(symbol=symbol, trades=0, win_rate=0.0, avg_return=0.0, total_return_simple=0.0)
         return res, trades_df
 
     trades_n = len(trades_df)
     win_rate = float((trades_df["return"] > 0).mean())
     avg_return = float(trades_df["return"].mean())
     total_return_simple = float(trades_df["return"].sum())
 
     res = BacktestResult(
         symbol=symbol,
         trades=trades_n,
         win_rate=win_rate,
         avg_return=avg_return,
         total_return_simple=total_return_simple,
     )
     return res, trades_df
