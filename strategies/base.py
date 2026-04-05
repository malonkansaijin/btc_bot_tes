"""戦略の基底クラス"""

from abc import ABC, abstractmethod
import pandas as pd


class BaseStrategy(ABC):
    """すべての戦略が継承する基底クラス"""

    def __init__(self, params: dict = None):
        self.params = params or {}

    @abstractmethod
    def calculate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """シグナルを計算してDataFrameに追加する

        dfに 'signal' カラムを追加:
          1  = ロング（買い）
         -1  = ショート（売り）
          0  = シグナルなし
        """
        pass

    @property
    @abstractmethod
    def name(self) -> str:
        """戦略の名前"""
        pass
