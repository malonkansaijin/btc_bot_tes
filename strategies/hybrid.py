"""ハイブリッド戦略: MAクロス × RSIフィルタ

ma_cross_atrのエントリーに、RSI条件を追加:
- ロング: MAクロス上抜け + RSIが売られすぎゾーンから回復中(勢いあり)
- ショート: MAクロス下抜け + RSIが買われすぎゾーンから回復中(勢いあり)

RSIが中途半端な位置でのシグナルは見送る。
"""

import pandas as pd
import numpy as np
from .base import BaseStrategy


class HybridStrategy(BaseStrategy):

    @property
    def name(self) -> str:
        return "hybrid"

    def __init__(self, params: dict = None):
        super().__init__(params)
        # MAクロス
        self.fast_period = self.params.get("fast_period", 20)
        self.slow_period = self.params.get("slow_period", 40)
        # トレンド
        self.trend_period = self.params.get("trend_period", 80)
        # RSIフィルタ
        self.rsi_period = self.params.get("rsi_period", 14)
        self.rsi_long_max = self.params.get("rsi_long_max", 50)   # ロング時RSIがこれ以下なら許可
        self.rsi_short_min = self.params.get("rsi_short_min", 50)  # ショート時RSIがこれ以上なら許可
        # ATR TP/SL
        self.atr_period = self.params.get("atr_period", 14)
        self.tp_atr_mult = self.params.get("tp_atr_mult", 1.5)
        self.sl_atr_mult = self.params.get("sl_atr_mult", 0.5)

    def _calc_rsi(self, series: pd.Series, period: int) -> pd.Series:
        delta = series.diff()
        gain = delta.where(delta > 0, 0.0)
        loss = -delta.where(delta < 0, 0.0)
        avg_gain = gain.ewm(alpha=1/period, min_periods=period).mean()
        avg_loss = loss.ewm(alpha=1/period, min_periods=period).mean()
        rs = avg_gain / avg_loss
        return 100 - (100 / (1 + rs))

    def calculate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()

        # MA
        df["ma_fast"] = df["close"].rolling(window=self.fast_period).mean()
        df["ma_slow"] = df["close"].rolling(window=self.slow_period).mean()

        # トレンド
        df["ma_trend"] = df["close"].rolling(window=self.trend_period).mean()
        df["trend"] = np.where(df["close"] > df["ma_trend"], 1, -1)

        # RSI
        df["rsi"] = self._calc_rsi(df["close"], self.rsi_period)

        # ATR
        high_low = df["high"] - df["low"]
        high_close = (df["high"] - df["close"].shift(1)).abs()
        low_close = (df["low"] - df["close"].shift(1)).abs()
        true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        df["atr"] = true_range.rolling(window=self.atr_period).mean()
        df["tp_distance"] = df["atr"] * self.tp_atr_mult
        df["sl_distance"] = df["atr"] * self.sl_atr_mult

        # MAクロス
        cross_up = (df["ma_fast"] > df["ma_slow"]) & (df["ma_fast"].shift(1) <= df["ma_slow"].shift(1))
        cross_down = (df["ma_fast"] < df["ma_slow"]) & (df["ma_fast"].shift(1) >= df["ma_slow"].shift(1))

        # シグナル: MAクロス + トレンド方向 + RSIフィルタ
        df["signal"] = 0
        df.loc[cross_up & (df["trend"] == 1) & (df["rsi"] <= self.rsi_long_max), "signal"] = 1
        df.loc[cross_down & (df["trend"] == -1) & (df["rsi"] >= self.rsi_short_min), "signal"] = -1

        return df
