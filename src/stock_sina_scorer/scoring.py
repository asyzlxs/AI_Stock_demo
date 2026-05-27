from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
import pandas as pd

from .indicators import atr, ma, macd, rsi


@dataclass(frozen=True)
class ScoreWeights:
    golden_cross: int = 15
    bull_stack: int = 10
    rsi_rebound: int = 15
    macd_hist_pos: int = 10
    macd_bull_div: int = 20
    vol_breakout: int = 10
    high_60d: int = 10
    atr_breakout: int = 10
 
 
def _golden_cross(ma5: pd.Series, ma20: pd.Series) -> bool:
    if len(ma5) < 2:
        return False
    return bool(ma5.iloc[-2] <= ma20.iloc[-2] and ma5.iloc[-1] > ma20.iloc[-1])
 
 
def _bull_stack(close: pd.Series, ma5: pd.Series, ma20: pd.Series, ma60: pd.Series) -> bool:
    return bool(close.iloc[-1] > ma5.iloc[-1] > ma20.iloc[-1] > ma60.iloc[-1])
 
 
def _rsi_rebound(rsi14: pd.Series) -> bool:
    if len(rsi14) < 2:
        return False
    return bool((rsi14.iloc[-2] < 30) and (rsi14.iloc[-1] >= 30))
 
 
def _macd_hist_turn_pos(hist: pd.Series) -> bool:
    if len(hist) < 2:
        return False
    return bool((hist.iloc[-2] <= 0) and (hist.iloc[-1] > 0))
 
 
def _vol_breakout(volume: pd.Series, window: int = 20, multiple: float = 2.0) -> bool:
    if len(volume) < window + 1:
        return False
    mean_vol = volume.rolling(window, min_periods=window).mean().iloc[-1]
    if np.isnan(mean_vol) or mean_vol <= 0:
        return False
    return bool(volume.iloc[-1] > multiple * mean_vol)
 
 
def _high_n(close: pd.Series, n: int = 60) -> bool:
    if len(close) < n:
        return False
    return bool(close.iloc[-1] >= close.iloc[-n:].max())
 
 
def _atr_breakout(
    atr14: pd.Series,
    lookback: int = 20,
    recent_min_within: int = 10,
    expand_multiple: float = 1.5,
) -> bool:
    """
    ATR 收缩后放大（近似实现）：
    - 最近 lookback 日内最小 ATR 出现在近 recent_min_within 日内
    - 今日 ATR > expand_multiple * 该最小 ATR
    """
    if len(atr14) < lookback + 1:
        return False
    window = atr14.iloc[-lookback:]
    if window.isna().all():
        return False
 
    min_val = window.min()
    if not np.isfinite(min_val) or min_val <= 0:
        return False
 
    # min 出现位置（距离末尾）
    min_idx = window.values.argmin()
    dist_to_end = (len(window) - 1) - min_idx
    if dist_to_end > recent_min_within:
        return False
 
    today = atr14.iloc[-1]
    return bool(np.isfinite(today) and today > expand_multiple * min_val)
 
 
def _macd_bottom_divergence(
    close: pd.Series,
    macd_dif: pd.Series,
    lookback: int = 120,
    min_gap: int = 5,
    min_drop_pct: float = 0.005,
) -> bool:
    """
    底背离（工程版近似实现）：
    - 在近 lookback 交易日里找“两个低点”（以收盘价最低点近似）
    - 第二个低点价格更低（至少低 min_drop_pct）
    - 但 MACD DIF 在第二个低点更高
 
    备注：真实背离通常基于分型/拐点，这里用“两个最低点”做可解释的近似，
    方便批量跑全市场，且参数可调。
    """
    if len(close) < lookback:
        return False
 
    c = close.iloc[-lookback:].reset_index(drop=True)
    m = macd_dif.iloc[-lookback:].reset_index(drop=True)
 
    if c.isna().all() or m.isna().all():
        return False
 
    # 第一个低点
    i1 = int(c.values.argmin())
    if i1 > len(c) - 1 - min_gap:
        # 低点离末尾过近，不利于寻找第二低点
        return False
 
    # 在 i1+min_gap 之后再找第二低点
    c2 = c.iloc[i1 + min_gap :]
    m2 = m.iloc[i1 + min_gap :]
    if c2.empty:
        return False
    i2_rel = int(c2.values.argmin())
    i2 = i1 + min_gap + i2_rel
 
    p1, p2 = float(c.iloc[i1]), float(c.iloc[i2])
    d1, d2 = float(m.iloc[i1]), float(m.iloc[i2])
 
    if not (np.isfinite(p1) and np.isfinite(p2) and np.isfinite(d1) and np.isfinite(d2)):
        return False
 
    if p2 >= p1 * (1 - min_drop_pct):
        return False
 
    # 价格更低，但 DIF 更高 -> 底背离
    return bool(d2 > d1)
 
 
def score_latest(df: pd.DataFrame, weights: ScoreWeights = ScoreWeights()) -> Dict[str, int]:
    """
    对单股日线数据（按 date 升序）计算“最新一根K线”的各指标得分。
 
    df 需要至少包含：date, close, high, low, volume
    """
    if df is None or df.empty:
        return {k: 0 for k in weights.__dict__.keys()}
 
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]
 
    ma5 = ma(close, 5)
    ma20 = ma(close, 20)
    ma60 = ma(close, 60)
    rsi14 = rsi(close, 14)
    macd_df = macd(close)
    atr14 = atr(high, low, close, 14)
 
    scores: Dict[str, int] = {}
 
    scores["golden_cross"] = weights.golden_cross if _golden_cross(ma5, ma20) else 0
    scores["bull_stack"] = weights.bull_stack if _bull_stack(close, ma5, ma20, ma60) else 0
    scores["rsi_rebound"] = weights.rsi_rebound if _rsi_rebound(rsi14) else 0
    scores["macd_hist_pos"] = weights.macd_hist_pos if _macd_hist_turn_pos(macd_df["macd_hist"]) else 0
    scores["macd_bull_div"] = weights.macd_bull_div if _macd_bottom_divergence(close, macd_df["macd_dif"]) else 0
    scores["vol_breakout"] = weights.vol_breakout if _vol_breakout(volume) else 0
    scores["high_60d"] = weights.high_60d if _high_n(close, 60) else 0
    scores["atr_breakout"] = weights.atr_breakout if _atr_breakout(atr14) else 0
 
    return scores
 
 
def total_score(scores: Dict[str, int]) -> int:
    return int(sum(scores.values()))
 
 
def enrich_with_latest_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    给 df 增加用于回测/调试的指标列（MA/RSI/MACD/ATR），返回新 df。
    """
    if df is None or df.empty:
        return df
 
    out = df.copy()
    out["ma5"] = ma(out["close"], 5)
    out["ma20"] = ma(out["close"], 20)
    out["ma60"] = ma(out["close"], 60)
    out["rsi14"] = rsi(out["close"], 14)
    macd_df = macd(out["close"])
    out = pd.concat([out, macd_df], axis=1)
    out["atr14"] = atr(out["high"], out["low"], out["close"], 14)
    out["vol_ma20"] = out["volume"].rolling(20, min_periods=20).mean()
    out["high_60"] = out["close"].rolling(60, min_periods=60).max()
    return out
