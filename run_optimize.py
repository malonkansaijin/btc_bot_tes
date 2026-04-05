"""パラメータ最適化スクリプト

使い方:
  python run_optimize.py

fast/slow/trend_periodの組み合わせを総当たりで検証し、
最もパフォーマンスが良い組み合わせを見つけます。
"""

import sys
import io
import yaml
import itertools
from operator import itemgetter

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

from exchange.client import ExchangeClient
from strategies.ma_cross_atr import MACrossATRStrategy
from backtest.engine import BacktestEngine


def main():
    with open("config/settings.yaml", "r", encoding="utf-8") as f:
        settings = yaml.safe_load(f)

    # データ取得
    print("データを取得中...")
    client = ExchangeClient()
    df = client.fetch_ohlcv(limit=500)
    print(f"  取得完了: {len(df)}本\n")

    # パラメータ範囲
    fast_range = [5, 8, 10, 15, 20]
    slow_range = [20, 30, 40, 50, 60]
    trend_range = [50, 80, 100, 150, 200]

    # TP/SL比率も試す
    tp_sl_range = [
        (1.5, 1.0),  # RR 1.5:1
        (2.0, 1.0),  # RR 2:1
        (2.5, 1.0),  # RR 2.5:1
        (3.0, 1.0),  # RR 3:1
    ]

    engine = BacktestEngine(
        initial_balance=2000.0,
        leverage=settings["trading"]["leverage"],
        position_size_pct=settings["trading"]["position_size_pct"],
        max_loss_pct=settings["risk"]["max_loss_pct"],
    )

    results = []
    total = len(fast_range) * len(slow_range) * len(trend_range) * len(tp_sl_range)
    count = 0

    print(f"最適化開始: {total}パターンをテスト")
    print("-" * 70)

    for fast, slow, trend, (tp_mult, sl_mult) in itertools.product(
        fast_range, slow_range, trend_range, tp_sl_range
    ):
        # fast >= slow は無意味なのでスキップ
        if fast >= slow:
            count += 1
            continue

        params = {
            "fast_period": fast,
            "slow_period": slow,
            "trend_period": trend,
            "atr_period": 14,
            "tp_atr_mult": tp_mult,
            "sl_atr_mult": sl_mult,
        }

        strategy = MACrossATRStrategy(params)
        result = engine.run(df, strategy)

        count += 1
        if count % 50 == 0:
            print(f"  進捗: {count}/{total}")

        if result["total_trades"] < 3:
            continue

        results.append({
            "fast": fast,
            "slow": slow,
            "trend": trend,
            "tp_mult": tp_mult,
            "sl_mult": sl_mult,
            "trades": result["total_trades"],
            "win_rate": result["win_rate"],
            "total_pnl": result["total_pnl"],
            "max_dd": result["max_drawdown_pct"],
            "rr_ratio": result["rr_ratio"],
            "return_pct": result["return_pct"],
        })

    # ソート: PnLベスト → DD低い順
    results.sort(key=lambda x: (-x["total_pnl"], x["max_dd"]))

    print(f"\n{'='*70}")
    print(f"  最適化結果 TOP 10")
    print(f"{'='*70}")
    print(f"{'Rank':>4}  {'Fast':>4} {'Slow':>4} {'Trend':>5} {'TP':>4} {'SL':>4}  "
          f"{'PnL':>8} {'WR%':>5} {'DD%':>5} {'RR':>4} {'#':>3}")
    print(f"{'-'*70}")

    for i, r in enumerate(results[:10]):
        print(f"  #{i+1:>2}  {r['fast']:>4} {r['slow']:>4} {r['trend']:>5} "
              f"{r['tp_mult']:>4.1f} {r['sl_mult']:>4.1f}  "
              f"${r['total_pnl']:>+7.2f} {r['win_rate']:>5.1f} {r['max_dd']:>5.2f} "
              f"{r['rr_ratio']:>4.2f} {r['trades']:>3}")

    # ベストパラメータ表示
    if results:
        best = results[0]
        print(f"\n{'='*70}")
        print(f"  ベストパラメータ:")
        print(f"    fast_period: {best['fast']}")
        print(f"    slow_period: {best['slow']}")
        print(f"    trend_period: {best['trend']}")
        print(f"    tp_atr_mult: {best['tp_mult']}")
        print(f"    sl_atr_mult: {best['sl_mult']}")
        print(f"  結果:")
        print(f"    損益: ${best['total_pnl']:+.2f} ({best['return_pct']:+.1f}%)")
        print(f"    勝率: {best['win_rate']:.1f}%")
        print(f"    最大DD: {best['max_dd']:.2f}%")
        print(f"    RR比: {best['rr_ratio']:.2f}")
        print(f"    取引回数: {best['trades']}")
        print(f"{'='*70}")
        print(f"\n  → settings.yaml の strategy.params を上記に書き換えて")
        print(f"    python run_backtest_report.py で結果を確認してください")


if __name__ == "__main__":
    main()
