"""移動平均クロス戦略

シンプルな戦略:
- 短期MAが長期MAを上抜け → ロング
- 短期MAが長期MAを下抜け → ショート
"""

import pandas as pd
from .base import BaseStrategy


class MACrossStrategy(BaseStrategy):

    @property
    def name(self) -> str:
        return "ma_cross"

    def __init__(self, params: dict = None):
        super().__init__(params)
        self.fast_period = self.params.get("fast_period", 10)
        self.slow_period = self.params.get("slow_period", 30)

    def calculate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()

        # 移動平均を計算
        df["ma_fast"] = df["close"].rolling(window=self.fast_period).mean()
        df["ma_slow"] = df["close"].rolling(window=self.slow_period).mean()

        # クロス判定
        df["signal"] = 0
        # 短期MAが長期MAを上回った瞬間 → ロング
        cross_up = (df["ma_fast"] > df["ma_slow"]) & (df["ma_fast"].shift(1) <= df["ma_slow"].shift(1))
        # 短期MAが長期MAを下回った瞬間 → ショート
        cross_down = (df["ma_fast"] < df["ma_slow"]) & (df["ma_fast"].shift(1) >= df["ma_slow"].shift(1))

        df.loc[cross_up, "signal"] = 1
        df.loc[cross_down, "signal"] = -1

        return df
