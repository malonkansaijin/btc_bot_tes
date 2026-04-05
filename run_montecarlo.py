"""モンテカルロシミュレーション

実際のトレード結果をランダムに並び替えて1000回シミュレーション。
「運が悪い時」の最大DDや資金推移を推定する。
"""

import sys
import io
import yaml
import numpy as np

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

from exchange.client import ExchangeClient
from strategies.ma_cross_atr import MACrossATRStrategy
from backtest.engine import BacktestEngine


def main():
    with open("config/settings.yaml", "r", encoding="utf-8") as f:
        settings = yaml.safe_load(f)

    print("=== モンテカルロシミュレーション ===")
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
    if result["total_trades"] == 0:
        print("トレードなし")
        return

    # 実際のトレード結果からPnLリストを取得
    pnls = result["trades"]["pnl"].values
    initial_balance = 2000.0
    n_simulations = 1000

    print(f"  実トレード数: {len(pnls)}")
    print(f"  シミュレーション回数: {n_simulations}")
    print(f"  初期資金: ${initial_balance}")
    print(f"\n  シミュレーション中...")

    final_balances = []
    max_drawdowns = []
    max_consecutive_losses = []
    ruin_count = 0  # 資金が半分以下になった回数

    np.random.seed(42)

    for i in range(n_simulations):
        # トレード順序をランダムに並び替え
        shuffled = np.random.permutation(pnls)

        balance = initial_balance
        peak = initial_balance
        max_dd = 0
        consec_loss = 0
        max_consec = 0

        for pnl in shuffled:
            balance += pnl
            if balance <= 0:
                balance = 0
                break

            if balance > peak:
                peak = balance
            dd = (peak - balance) / peak * 100
            if dd > max_dd:
                max_dd = dd

            if pnl <= 0:
                consec_loss += 1
                max_consec = max(max_consec, consec_loss)
            else:
                consec_loss = 0

        final_balances.append(balance)
        max_drawdowns.append(max_dd)
        max_consecutive_losses.append(max_consec)
        if balance < initial_balance * 0.5:
            ruin_count += 1

    final_balances = np.array(final_balances)
    max_drawdowns = np.array(max_drawdowns)
    max_consecutive_losses = np.array(max_consecutive_losses)

    print(f"\n{'='*55}")
    print(f"  モンテカルロ結果 ({n_simulations}回)")
    print(f"{'='*55}")

    print(f"\n  --- 最終資金 ---")
    print(f"  最良ケース:   ${np.max(final_balances):.2f}")
    print(f"  上位5%:       ${np.percentile(final_balances, 95):.2f}")
    print(f"  中央値:       ${np.median(final_balances):.2f}")
    print(f"  平均:         ${np.mean(final_balances):.2f}")
    print(f"  下位5%:       ${np.percentile(final_balances, 5):.2f}")
    print(f"  最悪ケース:   ${np.min(final_balances):.2f}")

    print(f"\n  --- 最大ドローダウン ---")
    print(f"  平均DD:       {np.mean(max_drawdowns):.2f}%")
    print(f"  中央値DD:     {np.median(max_drawdowns):.2f}%")
    print(f"  95%タイルDD:  {np.percentile(max_drawdowns, 95):.2f}%")
    print(f"  最悪DD:       {np.max(max_drawdowns):.2f}%")

    print(f"\n  --- 連敗 ---")
    print(f"  平均最大連敗: {np.mean(max_consecutive_losses):.1f}回")
    print(f"  最悪連敗:     {np.max(max_consecutive_losses)}回")

    print(f"\n  --- リスク ---")
    print(f"  黒字確率:     {np.mean(final_balances > initial_balance) * 100:.1f}%")
    print(f"  破綻リスク:   {ruin_count / n_simulations * 100:.1f}% (資金半減)")

    # 判定
    print(f"\n{'='*55}")
    median_dd = np.median(max_drawdowns)
    worst_dd = np.percentile(max_drawdowns, 95)
    profit_prob = np.mean(final_balances > initial_balance) * 100

    if profit_prob >= 70 and worst_dd < 20:
        print(f"  判定: ✓ 実運用に耐えうる（黒字率{profit_prob:.0f}%, 95%DD {worst_dd:.1f}%）")
    elif profit_prob >= 50:
        print(f"  判定: △ 要注意（黒字率{profit_prob:.0f}%, 95%DD {worst_dd:.1f}%）")
    else:
        print(f"  判定: ✗ 実運用は危険（黒字率{profit_prob:.0f}%, 95%DD {worst_dd:.1f}%）")
    print(f"{'='*55}")


if __name__ == "__main__":
    main()
