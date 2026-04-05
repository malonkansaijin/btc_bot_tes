"""長期データでの検証

Bybit APIは1回1000本制限なので、複数回取得して結合する。
1h足で数ヶ月分のデータを取得してバックテスト。
"""

import sys
import io
import json
import yaml
import time
import webbrowser
import pandas as pd
from pathlib import Path

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

from exchange.client import ExchangeClient
from strategies.ma_cross_atr import MACrossATRStrategy
from backtest.engine import BacktestEngine


def fetch_long_data(client, symbol="BTC/USDT", timeframe="1h", total_bars=3000):
    """複数回に分けて長期データを取得"""
    all_data = []
    since = None
    batch_size = 1000

    while len(all_data) < total_bars:
        remaining = total_bars - len(all_data)
        limit = min(batch_size, remaining)

        if since is None:
            # 最新から取得
            ohlcv = client.exchange.fetch_ohlcv(symbol, timeframe, limit=limit)
        else:
            ohlcv = client.exchange.fetch_ohlcv(symbol, timeframe, since=since, limit=limit)

        if not ohlcv:
            break

        all_data = ohlcv + all_data if since else all_data + ohlcv

        # 次は最も古いデータより前から取得
        oldest_ts = ohlcv[0][0]
        timeframe_ms = {"1h": 3600000, "2h": 7200000, "4h": 14400000}
        since = oldest_ts - (batch_size * timeframe_ms.get(timeframe, 3600000))

        print(f"  取得済み: {len(all_data)}本...")
        time.sleep(0.5)  # レートリミット対策

        if len(ohlcv) < limit:
            break

    # 重複除去 & ソート
    seen = set()
    unique = []
    for row in all_data:
        if row[0] not in seen:
            seen.add(row[0])
            unique.append(row)
    unique.sort(key=lambda x: x[0])

    df = pd.DataFrame(unique, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
    df.set_index("timestamp", inplace=True)
    return df


def main():
    with open("config/settings.yaml", "r", encoding="utf-8") as f:
        settings = yaml.safe_load(f)

    print("=== 長期データ検証 ===")
    print("データを取得中（複数回取得）...")
    client = ExchangeClient()
    df = fetch_long_data(client, total_bars=3000)
    print(f"  合計: {len(df)}本 ({df.index[0]} ~ {df.index[-1]})")

    days = (df.index[-1] - df.index[0]).days
    print(f"  期間: 約{days}日間\n")

    strategy = MACrossATRStrategy(settings["strategy"]["params"])

    engine = BacktestEngine(
        initial_balance=2000.0,
        leverage=settings["trading"]["leverage"],
        position_size_pct=settings["trading"]["position_size_pct"],
        max_loss_pct=settings["risk"]["max_loss_pct"],
    )

    result = engine.run(df, strategy)

    if result["total_trades"] == 0:
        print("トレードなし")
        return

    print(f"  取引回数: {result['total_trades']}")
    print(f"  勝率:     {result['win_rate']:.1f}%")
    print(f"  損益:     ${result['total_pnl']:+.2f} ({result['return_pct']:+.1f}%)")
    print(f"  最大DD:   {result['max_drawdown_pct']:.2f}%")
    print(f"  RR比:     {result['rr_ratio']:.2f}")
    print(f"  平均勝ち: ${result['avg_win']:+.2f}")
    print(f"  平均負け: ${result['avg_loss']:.2f}")

    # レポート生成
    trades_data = []
    for _, t in result["trades"].iterrows():
        trades_data.append({
            "side": t["side"],
            "pnl": round(t["pnl"], 2),
            "entry_time": t["entry_time"].strftime("%m/%d %H:%M"),
            "exit_time": t["exit_time"].strftime("%m/%d %H:%M"),
        })

    equity = result["equity_curve"]
    step = max(1, len(equity) // 300)
    equity_data = []
    for i in range(0, len(equity), step):
        row = equity.iloc[i]
        equity_data.append({
            "timestamp": row["timestamp"].strftime("%m/%d %H:%M"),
            "balance": round(row["balance"], 2),
        })

    report_data = {
        "strategy_name": f"{strategy.name} (長期{days}日間検証)",
        "timeframe": settings["trading"]["timeframe"],
        "leverage": settings["trading"]["leverage"],
        "period_start": df.index[0].strftime("%Y/%m/%d %H:%M"),
        "period_end": df.index[-1].strftime("%Y/%m/%d %H:%M"),
        "initial_balance": result["initial_balance"],
        "final_balance": result["final_balance"],
        "total_trades": result["total_trades"],
        "win_rate": result["win_rate"],
        "total_pnl": result["total_pnl"],
        "avg_win": result["avg_win"],
        "avg_loss": result["avg_loss"],
        "rr_ratio": result["rr_ratio"],
        "max_drawdown_pct": result["max_drawdown_pct"],
        "return_pct": result["return_pct"],
        "trades": trades_data,
        "equity_curve": equity_data,
    }

    template = Path("dashboard/report.html").read_text(encoding="utf-8")
    html = template.replace("__BACKTEST_DATA__", json.dumps(report_data, ensure_ascii=False))
    output = Path("dashboard/result_longterm.html")
    output.write_text(html, encoding="utf-8")
    print(f"\nレポート: {output.resolve()}")
    webbrowser.open(str(output.resolve()))


if __name__ == "__main__":
    main()
