"""トレンドプルバック戦略（Claude's Choice）

コンセプト:
  トレンド方向への押し目買い・戻り売り。
  トレンド中にRSIが一時的に逆方向に振れ、再びトレンド方向に戻った瞬間にエントリー。

  MAクロスとの違い:
  - MAクロス = トレンド転換を狙う（遅延しがち）
  - これ = トレンド継続中の押し目を狙う（トレンドに乗る）

ロジック:
  1. EMA(長期)でトレンド方向を判定
  2. 上昇トレンド中にRSIが売られすぎゾーンまで下落（押し目）
  3. RSIがゾーンから回復した瞬間にロング
  4. 下降トレンド中にRSIが買われすぎゾーンまで上昇（戻り）
  5. RSIがゾーンから回復した瞬間にショート
  6. ATRベースTP/SLで決済
"""

import pandas as pd
import numpy as np
from .base import BaseStrategy


class TrendPullbackStrategy(BaseStrategy):

    @property
    def name(self) -> str:
        return "trend_pullback"

    def __init__(self, params: dict = None):
        super().__init__(params)
        self.ema_period = self.params.get("ema_period", 50)
        self.rsi_period = self.params.get("rsi_period", 14)
        self.rsi_oversold = self.params.get("rsi_oversold", 35)
        self.rsi_overbought = self.params.get("rsi_overbought", 65)
        self.atr_period = self.params.get("atr_period", 14)
        self.tp_atr_mult = self.params.get("tp_atr_mult", 2.0)
        self.sl_atr_mult = self.params.get("sl_atr_mult", 1.0)
        # EMAの傾きでトレンド強度も確認
        self.ema_slope_period = self.params.get("ema_slope_period", 5)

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

        # === EMAでトレンド判定 ===
        df["ema"] = df["close"].ewm(span=self.ema_period, adjust=False).mean()
        # EMAの傾き（正=上昇トレンド、負=下降トレンド）
        df["ema_slope"] = df["ema"] - df["ema"].shift(self.ema_slope_period)

        # トレンド判定: 価格がEMAの上 AND EMAが上向き → 上昇トレンド
        df["trend"] = 0
        df.loc[(df["close"] > df["ema"]) & (df["ema_slope"] > 0), "trend"] = 1
        df.loc[(df["close"] < df["ema"]) & (df["ema_slope"] < 0), "trend"] = -1

        # === RSI ===
        df["rsi"] = self._calc_rsi(df["close"], self.rsi_period)

        # === ATR ===
        high_low = df["high"] - df["low"]
        high_close = (df["high"] - df["close"].shift(1)).abs()
        low_close = (df["low"] - df["close"].shift(1)).abs()
        true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        df["atr"] = true_range.rolling(window=self.atr_period).mean()
        df["tp_distance"] = df["atr"] * self.tp_atr_mult
        df["sl_distance"] = df["atr"] * self.sl_atr_mult

        # === プルバックシグナル ===
        df["signal"] = 0

        # RSIが売られすぎゾーンから回復 = 押し目完了
        rsi_was_oversold = df["rsi"].shift(1) <= self.rsi_oversold
        rsi_recovered_up = df["rsi"] > self.rsi_oversold

        # RSIが買われすぎゾーンから回復 = 戻り完了
        rsi_was_overbought = df["rsi"].shift(1) >= self.rsi_overbought
        rsi_recovered_down = df["rsi"] < self.rsi_overbought

        # 上昇トレンド中の押し目回復 → ロング
        df.loc[rsi_was_oversold & rsi_recovered_up & (df["trend"] == 1), "signal"] = 1

        # 下降トレンド中の戻り回復 → ショート
        df.loc[rsi_was_overbought & rsi_recovered_down & (df["trend"] == -1), "signal"] = -1

        return df
