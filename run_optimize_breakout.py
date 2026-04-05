"""ブレイクアウト戦略のパラメータ最適化

使い方:
  python run_optimize_breakout.py
"""

import sys
import io
import yaml
import itertools

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

from exchange.client import ExchangeClient
from strategies.breakout_atr import BreakoutATRStrategy
from backtest.engine import BacktestEngine


def main():
    with open("config/settings.yaml", "r", encoding="utf-8") as f:
        settings = yaml.safe_load(f)

    print("データを取得中...")
    client = ExchangeClient()
    df = client.fetch_ohlcv(limit=500)
    print(f"  取得完了: {len(df)}本\n")

    # パラメータ範囲
    lookback_range = [10, 15, 20, 30, 40, 50]
    trend_range = [50, 80, 100, 150, 200]
    tp_sl_range = [
        (1.5, 1.0),
        (2.0, 1.0),
        (2.5, 1.0),
        (3.0, 1.0),
        (2.0, 0.5),   # タイトSL
        (1.5, 0.5),
    ]
    confirm_range = [True, False]

    engine = BacktestEngine(
        initial_balance=2000.0,
        leverage=settings["trading"]["leverage"],
        position_size_pct=settings["trading"]["position_size_pct"],
        max_loss_pct=settings["risk"]["max_loss_pct"],
    )

    results = []
    total = len(lookback_range) * len(trend_range) * len(tp_sl_range) * len(confirm_range)
    count = 0

    print(f"最適化開始: {total}パターンをテスト")
    print("-" * 70)

    for lookback, trend, (tp_mult, sl_mult), confirm in itertools.product(
        lookback_range, trend_range, tp_sl_range, confirm_range
    ):
        params = {
            "lookback": lookback,
            "trend_period": trend,
            "atr_period": 14,
            "tp_atr_mult": tp_mult,
            "sl_atr_mult": sl_mult,
            "confirm_close": confirm,
        }

        strategy = BreakoutATRStrategy(params)
        result = engine.run(df, strategy)

        count += 1
        if count % 50 == 0:
            print(f"  進捗: {count}/{total}")

        if result["total_trades"] < 3:
            continue

        results.append({
            "lookback": lookback,
            "trend": trend,
            "tp_mult": tp_mult,
            "sl_mult": sl_mult,
            "confirm": confirm,
            "trades": result["total_trades"],
            "win_rate": result["win_rate"],
            "total_pnl": result["total_pnl"],
            "max_dd": result["max_drawdown_pct"],
            "rr_ratio": result["rr_ratio"],
            "return_pct": result["return_pct"],
        })

    results.sort(key=lambda x: (-x["total_pnl"], x["max_dd"]))

    print(f"\n{'='*75}")
    print(f"  ブレイクアウト最適化結果 TOP 10")
    print(f"{'='*75}")
    print(f"{'Rank':>4}  {'LB':>3} {'Trend':>5} {'TP':>4} {'SL':>4} {'Conf':>5}  "
          f"{'PnL':>8} {'WR%':>5} {'DD%':>5} {'RR':>4} {'#':>3}")
    print(f"{'-'*75}")

    for i, r in enumerate(results[:10]):
        conf = "Yes" if r["confirm"] else "No"
        print(f"  #{i+1:>2}  {r['lookback']:>3} {r['trend']:>5} "
              f"{r['tp_mult']:>4.1f} {r['sl_mult']:>4.1f} {conf:>5}  "
              f"${r['total_pnl']:>+7.2f} {r['win_rate']:>5.1f} {r['max_dd']:>5.2f} "
              f"{r['rr_ratio']:>4.2f} {r['trades']:>3}")

    if results:
        best = results[0]
        print(f"\n{'='*75}")
        print(f"  ベストパラメータ:")
        print(f"    lookback: {best['lookback']}")
        print(f"    trend_period: {best['trend']}")
        print(f"    tp_atr_mult: {best['tp_mult']}")
        print(f"    sl_atr_mult: {best['sl_mult']}")
        print(f"    confirm_close: {best['confirm']}")
        print(f"  結果:")
        print(f"    損益: ${best['total_pnl']:+.2f} ({best['return_pct']:+.1f}%)")
        print(f"    勝率: {best['win_rate']:.1f}%")
        print(f"    最大DD: {best['max_dd']:.2f}%")
        print(f"    RR比: {best['rr_ratio']:.2f}")
        print(f"    取引回数: {best['trades']}")
        print(f"{'='*75}")


if __name__ == "__main__":
    main()
