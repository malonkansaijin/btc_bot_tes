"""ストレステスト

1. 連敗耐性テスト — 最大何連敗まで資金が持つか
2. スリッページ耐性 — スリッページを加えた場合の影響
3. 複数期間ウォークフォワード — 期間をスライドして複数回検証
"""

import sys
import io
import yaml
import itertools

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

from exchange.client import ExchangeClient
from strategies.ma_cross_atr import MACrossATRStrategy
from backtest.engine import BacktestEngine


def consecutive_loss_test(result, initial_balance):
    """連敗耐性テスト"""
    print(f"\n{'='*55}")
    print(f"  1. 連敗耐性テスト")
    print(f"{'='*55}")

    pnls = result["trades"]["pnl"].values
    losses = [p for p in pnls if p <= 0]

    if not losses:
        print("  負けトレードなし")
        return

    avg_loss = sum(losses) / len(losses)
    max_loss = min(losses)

    print(f"  平均負け額: ${avg_loss:.2f}")
    print(f"  最大負け額: ${max_loss:.2f}")
    print(f"  初期資金:   ${initial_balance:.2f}")

    # 平均負けで何連敗まで耐えられるか
    balance = initial_balance
    consec = 0
    while balance > initial_balance * 0.5:  # 資金半減まで
        balance += avg_loss
        consec += 1
    print(f"\n  平均負け(${avg_loss:.2f})の連敗:")
    print(f"    資金半減まで: {consec}連敗")

    # 最大負けで何連敗まで耐えられるか
    balance = initial_balance
    consec = 0
    while balance > initial_balance * 0.5:
        balance += max_loss
        consec += 1
    print(f"  最大負け(${max_loss:.2f})の連敗:")
    print(f"    資金半減まで: {consec}連敗")

    # 実データでの最大連敗
    max_consec = 0
    current = 0
    for p in pnls:
        if p <= 0:
            current += 1
            max_consec = max(max_consec, current)
        else:
            current = 0
    print(f"\n  実データの最大連敗: {max_consec}回")


def slippage_test(df, settings):
    """スリッページ耐性テスト"""
    print(f"\n{'='*55}")
    print(f"  2. スリッページ耐性テスト")
    print(f"{'='*55}")

    slippage_rates = [0.0, 0.01, 0.02, 0.05, 0.1]  # %

    print(f"  {'Slip%':>6} {'PnL':>10} {'WR%':>6} {'DD%':>6} {'RR':>5}")
    print(f"  {'-'*45}")

    for slip in slippage_rates:
        engine = BacktestEngine(
            initial_balance=2000.0,
            leverage=settings["trading"]["leverage"],
            position_size_pct=settings["trading"]["position_size_pct"],
            max_loss_pct=settings["risk"]["max_loss_pct"],
            fee_rate=0.075 + slip,  # 手数料にスリッページを上乗せ
        )
        strategy = MACrossATRStrategy(settings["strategy"]["params"])
        result = engine.run(df, strategy)

        if result["total_trades"] == 0:
            continue

        print(f"  {slip:>5.2f}% ${result['total_pnl']:>+8.2f} "
              f"{result['win_rate']:>5.1f} {result['max_drawdown_pct']:>5.2f} "
              f"{result['rr_ratio']:>5.2f}")

    print(f"\n  ※スリッページ0.05%以上でも黒字なら実運用に耐えうる")


def rolling_walkforward(df, settings):
    """複数期間ウォークフォワード"""
    print(f"\n{'='*55}")
    print(f"  3. ローリングウォークフォワード検証")
    print(f"{'='*55}")

    total = len(df)
    window = int(total * 0.5)  # 最適化用ウィンドウ
    test_size = int(total * 0.2)  # テスト用ウィンドウ
    step = test_size  # スライド幅

    fast_range = [10, 15, 20]
    slow_range = [30, 40, 50]
    trend_range = [50, 80, 100, 150]
    tp_sl_range = [(1.5, 0.5), (1.5, 0.7), (2.0, 0.7), (2.0, 1.0)]

    engine = BacktestEngine(
        initial_balance=2000.0,
        leverage=settings["trading"]["leverage"],
        position_size_pct=settings["trading"]["position_size_pct"],
        max_loss_pct=settings["risk"]["max_loss_pct"],
    )

    results = []
    period = 0

    start = 0
    while start + window + test_size <= total:
        period += 1
        train_df = df.iloc[start:start + window]
        test_df = df.iloc[start + window:start + window + test_size]

        # 最適化
        best_pnl = -999999
        best_params = None

        for fast, slow, trend, (tp, sl) in itertools.product(
            fast_range, slow_range, trend_range, tp_sl_range
        ):
            if fast >= slow:
                continue
            params = {
                "fast_period": fast, "slow_period": slow,
                "trend_period": trend, "atr_period": 14,
                "tp_atr_mult": tp, "sl_atr_mult": sl,
            }
            strategy = MACrossATRStrategy(params)
            r = engine.run(train_df, strategy)
            if r.get("total_pnl", -999999) > best_pnl:
                best_pnl = r["total_pnl"]
                best_params = params

        # テスト
        strategy = MACrossATRStrategy(best_params)
        test_result = engine.run(test_df, strategy)

        test_pnl = test_result.get("total_pnl", 0)
        test_trades = test_result.get("total_trades", 0)
        test_wr = test_result.get("win_rate", 0)

        results.append({
            "period": period,
            "train_start": train_df.index[0].strftime("%m/%d"),
            "test_start": test_df.index[0].strftime("%m/%d"),
            "test_end": test_df.index[-1].strftime("%m/%d"),
            "test_pnl": test_pnl,
            "test_trades": test_trades,
            "test_wr": test_wr,
        })

        start += step

    print(f"  {'#':>3} {'最適化期間':>12} {'テスト期間':>15} {'PnL':>8} {'WR%':>5} {'#':>3}")
    print(f"  {'-'*55}")

    total_pnl = 0
    wins = 0
    for r in results:
        verdict = "✓" if r["test_pnl"] > 0 else "✗"
        print(f"  {r['period']:>3} {r['train_start']:>12} "
              f"{r['test_start']}~{r['test_end']:>10} "
              f"${r['test_pnl']:>+7.2f} {r['test_wr']:>5.1f} {r['test_trades']:>3} {verdict}")
        total_pnl += r["test_pnl"]
        if r["test_pnl"] > 0:
            wins += 1

    print(f"\n  期間勝率: {wins}/{len(results)} ({wins/len(results)*100:.0f}%)")
    print(f"  合計PnL:  ${total_pnl:+.2f}")


def main():
    with open("config/settings.yaml", "r", encoding="utf-8") as f:
        settings = yaml.safe_load(f)

    print("=== ストレステスト ===")
    print("データを取得中...")
    client = ExchangeClient()
    df = client.fetch_ohlcv(limit=1000)
    print(f"  取得完了: {len(df)}本\n")

    strategy = MACrossATRStrategy(settings["strategy"]["params"])
    engine = BacktestEngine(
        initial_balance=2000.0,
        leverage=settings["trading"]["leverage"],
        position_size_pct=settings["trading"]["position_size_pct"],
        max_loss_pct=settings["risk"]["max_loss_pct"],
    )
    result = engine.run(df, strategy)

    # 1. 連敗耐性
    consecutive_loss_test(result, 2000.0)

    # 2. スリッページ耐性
    slippage_test(df, settings)

    # 3. ローリングウォークフォワード
    rolling_walkforward(df, settings)


if __name__ == "__main__":
    main()
