"""移動平均クロス戦略 + トレンドフィルタ

改善点:
- 上位足（4h相当）のMAでトレンド方向を判定
- トレンド方向と一致するシグナルのみエントリー
- ATR（ボラティリティ）が低すぎる時はエントリーしない
"""

import pandas as pd
import numpy as np
from .base import BaseStrategy


class MACrossFilteredStrategy(BaseStrategy):

    @property
    def name(self) -> str:
        return "ma_cross_filtered"

    def __init__(self, params: dict = None):
        super().__init__(params)
        self.fast_period = self.params.get("fast_period", 10)
        self.slow_period = self.params.get("slow_period", 30)
        self.trend_period = self.params.get("trend_period", 100)
        self.atr_period = self.params.get("atr_period", 14)
        self.atr_threshold = self.params.get("atr_threshold", 0.3)

    def calculate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()

        # === 売買シグナル用MA ===
        df["ma_fast"] = df["close"].rolling(window=self.fast_period).mean()
        df["ma_slow"] = df["close"].rolling(window=self.slow_period).mean()

        # === トレンドフィルタ: 長期MA ===
        df["ma_trend"] = df["close"].rolling(window=self.trend_period).mean()
        # 価格が長期MAより上 → 上昇トレンド、下 → 下降トレンド
        df["trend"] = np.where(df["close"] > df["ma_trend"], 1, -1)

        # === ボラティリティフィルタ: ATR ===
        high_low = df["high"] - df["low"]
        high_close = (df["high"] - df["close"].shift(1)).abs()
        low_close = (df["low"] - df["close"].shift(1)).abs()
        true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        df["atr"] = true_range.rolling(window=self.atr_period).mean()
        # ATRを価格の%で正規化
        df["atr_pct"] = df["atr"] / df["close"] * 100
        # ATRが閾値以上 = ボラがある = トレード可能
        df["vol_ok"] = df["atr_pct"] >= self.atr_threshold

        # === シグナル生成 ===
        df["signal"] = 0

        cross_up = (df["ma_fast"] > df["ma_slow"]) & (df["ma_fast"].shift(1) <= df["ma_slow"].shift(1))
        cross_down = (df["ma_fast"] < df["ma_slow"]) & (df["ma_fast"].shift(1) >= df["ma_slow"].shift(1))

        # トレンド方向と一致 & ボラ十分な場合のみエントリー
        df.loc[cross_up & (df["trend"] == 1) & df["vol_ok"], "signal"] = 1
        df.loc[cross_down & (df["trend"] == -1) & df["vol_ok"], "signal"] = -1

        return df
