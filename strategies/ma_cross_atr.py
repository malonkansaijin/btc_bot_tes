"""移動平均クロス戦略 + ATRベースTP/SL + トレンドフィルタ

改善点:
- エントリー: MAクロス + トレンドフィルタ
- エグジット: ATRベースのTP/SL（MAクロスではなく固定比率で決済）
- TPはATRの2倍、SLはATRの1倍 → RR比2:1を狙う
"""

import pandas as pd
import numpy as np
from .base import BaseStrategy


class MACrossATRStrategy(BaseStrategy):

    @property
    def name(self) -> str:
        return "ma_cross_atr"

    def __init__(self, params: dict = None):
        super().__init__(params)
        self.fast_period = self.params.get("fast_period", 10)
        self.slow_period = self.params.get("slow_period", 30)
        self.trend_period = self.params.get("trend_period", 100)
        self.atr_period = self.params.get("atr_period", 14)
        self.tp_atr_mult = self.params.get("tp_atr_mult", 2.0)
        self.sl_atr_mult = self.params.get("sl_atr_mult", 1.0)

    def calculate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()

        # MA
        df["ma_fast"] = df["close"].rolling(window=self.fast_period).mean()
        df["ma_slow"] = df["close"].rolling(window=self.slow_period).mean()

        # トレンドフィルタ
        df["ma_trend"] = df["close"].rolling(window=self.trend_period).mean()
        df["trend"] = np.where(df["close"] > df["ma_trend"], 1, -1)

        # ATR
        high_low = df["high"] - df["low"]
        high_close = (df["high"] - df["close"].shift(1)).abs()
        low_close = (df["low"] - df["close"].shift(1)).abs()
        true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        df["atr"] = true_range.rolling(window=self.atr_period).mean()

        # TP/SL価格を計算
        df["tp_distance"] = df["atr"] * self.tp_atr_mult
        df["sl_distance"] = df["atr"] * self.sl_atr_mult

        # クロス判定
        cross_up = (df["ma_fast"] > df["ma_slow"]) & (df["ma_fast"].shift(1) <= df["ma_slow"].shift(1))
        cross_down = (df["ma_fast"] < df["ma_slow"]) & (df["ma_fast"].shift(1) >= df["ma_slow"].shift(1))

        df["signal"] = 0
        df.loc[cross_up & (df["trend"] == 1), "signal"] = 1
        df.loc[cross_down & (df["trend"] == -1), "signal"] = -1

        return df
