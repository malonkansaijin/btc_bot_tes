"""ブレイクアウト戦略 + ATRベースTP/SL + トレンドフィルタ

ロジック:
- 直近N本の高値を上抜け → ロング
- 直近N本の安値を下抜け → ショート
- トレンドフィルタで逆方向を除外
- ATRベースのTP/SLで決済
"""

import pandas as pd
import numpy as np
from .base import BaseStrategy


class BreakoutATRStrategy(BaseStrategy):

    @property
    def name(self) -> str:
        return "breakout_atr"

    def __init__(self, params: dict = None):
        super().__init__(params)
        self.lookback = self.params.get("lookback", 20)
        self.trend_period = self.params.get("trend_period", 100)
        self.atr_period = self.params.get("atr_period", 14)
        self.tp_atr_mult = self.params.get("tp_atr_mult", 2.0)
        self.sl_atr_mult = self.params.get("sl_atr_mult", 1.0)
        # ブレイクアウトのダマシ防止: 終値がチャネル外で確定したらエントリー
        self.confirm_close = self.params.get("confirm_close", True)

    def calculate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()

        # ドンチャンチャネル（直近N本の高値/安値）
        df["channel_high"] = df["high"].rolling(window=self.lookback).max().shift(1)
        df["channel_low"] = df["low"].rolling(window=self.lookback).min().shift(1)

        # トレンドフィルタ
        df["ma_trend"] = df["close"].rolling(window=self.trend_period).mean()
        df["trend"] = np.where(df["close"] > df["ma_trend"], 1, -1)

        # ATR
        high_low = df["high"] - df["low"]
        high_close = (df["high"] - df["close"].shift(1)).abs()
        low_close = (df["low"] - df["close"].shift(1)).abs()
        true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        df["atr"] = true_range.rolling(window=self.atr_period).mean()

        # TP/SL距離
        df["tp_distance"] = df["atr"] * self.tp_atr_mult
        df["sl_distance"] = df["atr"] * self.sl_atr_mult

        # ブレイクアウト判定
        df["signal"] = 0

        if self.confirm_close:
            # 終値ベース: 終値がチャネルを超えたらシグナル
            breakout_up = df["close"] > df["channel_high"]
            breakout_down = df["close"] < df["channel_low"]
        else:
            # 高値/安値ベース
            breakout_up = df["high"] > df["channel_high"]
            breakout_down = df["low"] < df["channel_low"]

        # 前の足ではブレイクしていない（新規ブレイクのみ）
        prev_no_breakout_up = df["close"].shift(1) <= df["channel_high"].shift(1)
        prev_no_breakout_down = df["close"].shift(1) >= df["channel_low"].shift(1)

        df.loc[breakout_up & prev_no_breakout_up & (df["trend"] == 1), "signal"] = 1
        df.loc[breakout_down & prev_no_breakout_down & (df["trend"] == -1), "signal"] = -1

        return df
