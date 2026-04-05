"""TP/SL比率の細かい最適化（ma_cross_atr用）

fast=20, slow=40, trend=100 を固定し、TP/SLの組み合わせを細かく探索
"""

import sys
import io
import yaml
import itertools

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

from exchange.client import ExchangeClient
from strategies.ma_cross_atr import MACrossATRStrategy
from backtest.engine import BacktestEngine


def main():
    with open("config/settings.yaml", "r", encoding="utf-8") as f:
        settings = yaml.safe_load(f)

    print("データを取得中...")
    client = ExchangeClient()
    df = client.fetch_ohlcv(limit=500)
    print(f"  取得完了: {len(df)}本\n")

    # MA固定、TP/SLを細かく探索
    tp_range = [1.0, 1.2, 1.5, 1.8, 2.0, 2.5, 3.0]
    sl_range = [0.5, 0.7, 0.8, 1.0, 1.2, 1.5]

    engine = BacktestEngine(
        initial_balance=2000.0,
        leverage=settings["trading"]["leverage"],
        position_size_pct=settings["trading"]["position_size_pct"],
        max_loss_pct=settings["risk"]["max_loss_pct"],
    )

    results = []
    total = len(tp_range) * len(sl_range)

    print(f"最適化開始: {total}パターン (fast=20, slow=40, trend=100 固定)")
    print("-" * 70)

    for tp_mult, sl_mult in itertools.product(tp_range, sl_range):
        params = {
            "fast_period": 20,
            "slow_period": 40,
            "trend_period": 100,
            "atr_period": 14,
            "tp_atr_mult": tp_mult,
            "sl_atr_mult": sl_mult,
        }

        strategy = MACrossATRStrategy(params)
        result = engine.run(df, strategy)

        if result["total_trades"] < 3:
            continue

        results.append({
            "tp_mult": tp_mult,
            "sl_mult": sl_mult,
            "rr_setting": round(tp_mult / sl_mult, 2),
            "trades": result["total_trades"],
            "win_rate": result["win_rate"],
            "total_pnl": result["total_pnl"],
            "avg_win": result["avg_win"],
            "avg_loss": result["avg_loss"],
            "max_dd": result["max_drawdown_pct"],
            "rr_ratio": result["rr_ratio"],
            "return_pct": result["return_pct"],
        })

    results.sort(key=lambda x: (-x["total_pnl"], x["max_dd"]))

    print(f"\n{'='*75}")
    print(f"  TP/SL最適化結果 (fast=20, slow=40, trend=100)")
    print(f"{'='*75}")
    print(f"{'Rank':>4}  {'TP':>4} {'SL':>4} {'設定RR':>6}  "
          f"{'PnL':>8} {'WR%':>5} {'DD%':>5} {'実RR':>5} {'AvgW':>7} {'AvgL':>7} {'#':>3}")
    print(f"{'-'*75}")

    for i, r in enumerate(results[:15]):
        print(f"  #{i+1:>2}  {r['tp_mult']:>4.1f} {r['sl_mult']:>4.1f} {r['rr_setting']:>5.1f}x  "
              f"${r['total_pnl']:>+7.2f} {r['win_rate']:>5.1f} {r['max_dd']:>5.2f} "
              f"{r['rr_ratio']:>5.2f} ${r['avg_win']:>+6.2f} ${r['avg_loss']:>6.2f} {r['trades']:>3}")

    if results:
        best = results[0]
        prev_pnl = 134.65  # 前回のベスト
        diff = best["total_pnl"] - prev_pnl
        print(f"\n{'='*75}")
        print(f"  ベスト: TP={best['tp_mult']} SL={best['sl_mult']} (RR {best['rr_setting']}:1)")
        print(f"  損益: ${best['total_pnl']:+.2f} ({best['return_pct']:+.1f}%)")
        print(f"  前回比: ${diff:+.2f}")
        print(f"  勝率: {best['win_rate']:.1f}%  DD: {best['max_dd']:.2f}%  RR: {best['rr_ratio']:.2f}")
        print(f"{'='*75}")


if __name__ == "__main__":
    main()
