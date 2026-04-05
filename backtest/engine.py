"""バックテストエンジン"""

import pandas as pd
import numpy as np
from strategies.base import BaseStrategy


class BacktestEngine:
    """シンプルなバックテストエンジン"""

    def __init__(self, initial_balance: float = 2000.0, leverage: int = 3,
                 position_size_pct: float = 5.0, max_loss_pct: float = 2.0,
                 fee_rate: float = 0.075):
        self.initial_balance = initial_balance
        self.leverage = leverage
        self.position_size_pct = position_size_pct
        self.max_loss_pct = max_loss_pct
        self.fee_rate = fee_rate / 100  # 0.075% → 0.00075

    def run(self, df: pd.DataFrame, strategy: BaseStrategy) -> dict:
        """バックテストを実行"""
        df = strategy.calculate_signals(df)
        df = df.dropna()

        balance = self.initial_balance
        position = None  # {"side": "long"/"short", "entry_price": float, "size": float}
        trades = []
        equity_curve = []

        has_atr_tp_sl = "tp_distance" in df.columns and "sl_distance" in df.columns

        for i, (timestamp, row) in enumerate(df.iterrows()):
            signal = row["signal"]
            price = row["close"]
            high = row["high"]
            low = row["low"]

            # ポジション保有中 → 決済判定
            if position is not None:
                exit_price = None
                exit_reason = None

                if has_atr_tp_sl and "tp_price" in position:
                    # ATRベースTP/SL判定（高値/安値で判定）
                    if position["side"] == "long":
                        if high >= position["tp_price"]:
                            exit_price = position["tp_price"]
                            exit_reason = "TP"
                        elif low <= position["sl_price"]:
                            exit_price = position["sl_price"]
                            exit_reason = "SL"
                    else:  # short
                        if low <= position["tp_price"]:
                            exit_price = position["tp_price"]
                            exit_reason = "TP"
                        elif high >= position["sl_price"]:
                            exit_price = position["sl_price"]
                            exit_reason = "SL"
                else:
                    # 反対シグナルで決済（従来ロジック）
                    if (position["side"] == "long" and signal == -1) or \
                       (position["side"] == "short" and signal == 1):
                        exit_price = price
                        exit_reason = "signal"
                    else:
                        # 最大損失%ストップ
                        unrealized_pnl = self._calc_pnl(position, price)
                        loss_pct = abs(unrealized_pnl) / balance * 100
                        if unrealized_pnl < 0 and loss_pct >= self.max_loss_pct:
                            exit_price = price
                            exit_reason = "stop_loss"

                if exit_price is not None:
                    pnl = self._calc_pnl(position, exit_price)
                    fee = position["size"] * exit_price * self.fee_rate
                    net_pnl = pnl - fee
                    balance += net_pnl
                    trades.append({
                        "entry_time": position["entry_time"],
                        "exit_time": timestamp,
                        "side": position["side"],
                        "entry_price": position["entry_price"],
                        "exit_price": exit_price,
                        "size": position["size"],
                        "pnl": net_pnl,
                        "balance": balance,
                        "exit_reason": exit_reason,
                    })
                    position = None

            # ポジションなし → 新規エントリー
            if position is None and signal != 0:
                size_usd = balance * (self.position_size_pct / 100) * self.leverage
                size_btc = size_usd / price
                fee = size_usd * self.fee_rate
                balance -= fee

                side = "long" if signal == 1 else "short"
                position = {
                    "side": side,
                    "entry_price": price,
                    "size": size_btc,
                    "entry_time": timestamp,
                }

                # ATRベースTP/SL価格を設定
                if has_atr_tp_sl:
                    tp_dist = row["tp_distance"]
                    sl_dist = row["sl_distance"]
                    if side == "long":
                        position["tp_price"] = price + tp_dist
                        position["sl_price"] = price - sl_dist
                    else:
                        position["tp_price"] = price - tp_dist
                        position["sl_price"] = price + sl_dist

            equity_curve.append({"timestamp": timestamp, "balance": balance})

        # 未決済ポジションを最終価格で決済
        if position is not None:
            price = df.iloc[-1]["close"]
            pnl = self._calc_pnl(position, price)
            fee = position["size"] * price * self.fee_rate
            balance += pnl - fee
            trades.append({
                "entry_time": position["entry_time"],
                "exit_time": df.index[-1],
                "side": position["side"],
                "entry_price": position["entry_price"],
                "exit_price": price,
                "size": position["size"],
                "pnl": pnl - fee,
                "balance": balance,
            })

        return self._build_report(trades, equity_curve)

    def _calc_pnl(self, position: dict, current_price: float) -> float:
        """損益計算"""
        if position["side"] == "long":
            return position["size"] * (current_price - position["entry_price"])
        else:
            return position["size"] * (position["entry_price"] - current_price)

    def _build_report(self, trades: list, equity_curve: list) -> dict:
        """バックテスト結果レポートを生成"""
        if not trades:
            return {
                "total_trades": 0,
                "message": "トレードなし",
                "initial_balance": self.initial_balance,
                "final_balance": self.initial_balance,
            }

        trades_df = pd.DataFrame(trades)
        equity_df = pd.DataFrame(equity_curve)

        wins = trades_df[trades_df["pnl"] > 0]
        losses = trades_df[trades_df["pnl"] <= 0]
        total_pnl = trades_df["pnl"].sum()

        # 最大ドローダウン計算
        equity_df["peak"] = equity_df["balance"].cummax()
        equity_df["drawdown"] = (equity_df["peak"] - equity_df["balance"]) / equity_df["peak"] * 100
        max_dd = equity_df["drawdown"].max()

        avg_win = wins["pnl"].mean() if len(wins) > 0 else 0
        avg_loss = abs(losses["pnl"].mean()) if len(losses) > 0 else 0
        rr_ratio = avg_win / avg_loss if avg_loss > 0 else float("inf")

        return {
            "total_trades": len(trades_df),
            "win_rate": len(wins) / len(trades_df) * 100,
            "total_pnl": round(total_pnl, 2),
            "avg_win": round(avg_win, 2),
            "avg_loss": round(-abs(avg_loss), 2),
            "rr_ratio": round(rr_ratio, 2),
            "max_drawdown_pct": round(max_dd, 2),
            "initial_balance": self.initial_balance,
            "final_balance": round(self.initial_balance + total_pnl, 2),
            "return_pct": round(total_pnl / self.initial_balance * 100, 2),
            "trades": trades_df,
            "equity_curve": equity_df,
        }
