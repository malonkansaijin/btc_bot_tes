"""バックテスト実行スクリプト

使い方:
  python run_backtest.py

取引所からBTC/USDTのデータを取得し、MA クロス戦略でバックテストを実行します。
APIキー不要（公開データのみ使用）。
"""

import sys
import io
import yaml
from pathlib import Path

# Windows日本語出力の文字化け対策
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

from exchange.client import ExchangeClient
from strategies.ma_cross import MACrossStrategy
from backtest.engine import BacktestEngine


def main():
    # 設定読み込み
    with open("config/settings.yaml", "r", encoding="utf-8") as f:
        settings = yaml.safe_load(f)

    # データ取得（APIキー不要）
    print("データを取得中...")
    client = ExchangeClient()
    df = client.fetch_ohlcv(limit=500)
    print(f"  取得完了: {len(df)}本のローソク足 ({df.index[0]} ~ {df.index[-1]})")

    # 戦略の設定
    strategy_params = settings["strategy"]["params"]
    strategy = MACrossStrategy(strategy_params)
    print(f"\n戦略: {strategy.name} (fast={strategy.fast_period}, slow={strategy.slow_period})")

    # バックテスト実行
    engine = BacktestEngine(
        initial_balance=2000.0,
        leverage=settings["trading"]["leverage"],
        position_size_pct=settings["trading"]["position_size_pct"],
        max_loss_pct=settings["risk"]["max_loss_pct"],
    )

    print("バックテスト実行中...\n")
    result = engine.run(df, strategy)

    # 結果表示
    print("=" * 50)
    print("  バックテスト結果")
    print("=" * 50)

    if result["total_trades"] == 0:
        print("  トレードが発生しませんでした。")
        return

    print(f"  取引回数:      {result['total_trades']}")
    print(f"  勝率:          {result['win_rate']:.1f}%")
    print(f"  損益合計:      ${result['total_pnl']:+.2f}")
    print(f"  平均勝ち:      ${result['avg_win']:+.2f}")
    print(f"  平均負け:      ${result['avg_loss']:.2f}")
    print(f"  RR比:          {result['rr_ratio']:.2f}")
    print(f"  最大DD:        {result['max_drawdown_pct']:.2f}%")
    print(f"  初期資金:      ${result['initial_balance']:.2f}")
    print(f"  最終資金:      ${result['final_balance']:.2f}")
    print(f"  リターン:      {result['return_pct']:+.2f}%")
    print("=" * 50)

    # 直近のトレード一覧
    trades = result["trades"]
    print(f"\n  直近トレード（最新10件）:")
    print("-" * 50)
    for _, t in trades.tail(10).iterrows():
        win_loss = "WIN " if t["pnl"] > 0 else "LOSE"
        side = t["side"].upper()
        print(f"  {win_loss}  {side:5s}  ${t['pnl']:+8.2f}  "
              f"{t['entry_time'].strftime('%m/%d %H:%M')} → {t['exit_time'].strftime('%m/%d %H:%M')}")


if __name__ == "__main__":
    main()
