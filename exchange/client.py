"""取引所との接続を管理するクライアント"""

import ccxt
import yaml
import pandas as pd
from pathlib import Path


class ExchangeClient:
    """ccxtを使った取引所クライアント"""

    def __init__(self, config_dir: str = "config"):
        config_path = Path(config_dir)
        with open(config_path / "settings.yaml", "r", encoding="utf-8") as f:
            self.settings = yaml.safe_load(f)

        # APIキーの読み込み（存在する場合のみ）
        secrets_path = config_path / "secrets.yaml"
        self.secrets = {}
        if secrets_path.exists():
            with open(secrets_path, "r", encoding="utf-8") as f:
                self.secrets = yaml.safe_load(f)

        self.exchange = self._create_exchange()

    def _create_exchange(self) -> ccxt.Exchange:
        """取引所インスタンスを作成"""
        exchange_name = self.settings["exchange"]["name"]
        testnet = self.settings["exchange"]["testnet"]

        exchange_class = getattr(ccxt, exchange_name)
        config = {"enableRateLimit": True}

        # APIキーがあれば設定
        if self.secrets.get("exchange"):
            config["apiKey"] = self.secrets["exchange"]["api_key"]
            config["secret"] = self.secrets["exchange"]["api_secret"]

        exchange = exchange_class(config)

        if testnet:
            exchange.set_sandbox_mode(True)

        return exchange

    def fetch_ohlcv(self, symbol: str = None, timeframe: str = None,
                    limit: int = 500) -> pd.DataFrame:
        """ローソク足データを取得してDataFrameで返す"""
        symbol = symbol or self.settings["trading"]["symbol"]
        timeframe = timeframe or self.settings["trading"]["timeframe"]

        ohlcv = self.exchange.fetch_ohlcv(symbol, timeframe, limit=limit)

        df = pd.DataFrame(ohlcv, columns=["timestamp", "open", "high", "low", "close", "volume"])
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
        df.set_index("timestamp", inplace=True)
        return df

    def get_balance(self) -> dict:
        """残高を取得"""
        return self.exchange.fetch_balance()

    def create_order(self, side: str, amount: float, price: float = None,
                     symbol: str = None) -> dict:
        """注文を作成（side: 'buy' or 'sell'）"""
        symbol = symbol or self.settings["trading"]["symbol"]
        order_type = "market" if price is None else "limit"
        return self.exchange.create_order(symbol, order_type, side, amount, price)

    def get_positions(self, symbol: str = None) -> list:
        """オープンポジションを取得"""
        symbol = symbol or self.settings["trading"]["symbol"]
        return self.exchange.fetch_positions([symbol])
