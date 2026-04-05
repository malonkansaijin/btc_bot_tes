"""ウォークフォワード検証

データを前半（最適化用）と後半（検証用）に分割し、
前半で見つけたベストパラメータが後半でも通用するか確認する。
"""

import sys
import io
import yaml
import itertools

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

from exchange.client import ExchangeClient
from strategies.ma_cross_atr import MACrossATRStrategy
from backtest.engine import BacktestEngine


def optimize(df, engine):
    """前半データでパラメータ最適化"""
    fast_range = [5, 8, 10, 15, 20]
    slow_range = [20, 30, 40, 50, 60]
    trend_range = [50, 80, 100, 150, 200]
    tp_sl_range = [
        (1.5, 0.5), (1.5, 0.7), (1.5, 1.0),
        (2.0, 0.7), (2.0, 1.0), (2.5, 1.0),
    ]

    best = None
    best_pnl = -999999

    for fast, slow, trend, (tp_mult, sl_mult) in itertools.product(
        fast_range, slow_range, trend_range, tp_sl_range
    ):
        if fast >= slow:
            continue

        params = {
            "fast_period": fast, "slow_period": slow,
            "trend_period": trend, "atr_period": 14,
            "tp_atr_mult": tp_mult, "sl_atr_mult": sl_mult,
        }

        strategy = MACrossATRStrategy(params)
        result = engine.run(df, strategy)

        if result["total_trades"] < 3 and best is not None:
            continue

        if result.get("total_pnl", -999999) > best_pnl:
            best_pnl = result["total_pnl"]
            best = params

    return best


def test(df, engine, params):
    """後半データでテスト"""
    strategy = MACrossATRStrategy(params)
    return engine.run(df, strategy)


def run_for_timeframe(timeframe, settings):
    print(f"\n{'='*60}")
    print(f"  ウォークフォワード検証: {timeframe}")
    print(f"{'='*60}")

    client = ExchangeClient()
    df = client.fetch_ohlcv(timeframe=timeframe, limit=1000)
    print(f"  全データ: {len(df)}本 ({df.index[0]} ~ {df.index[-1]})")

    # 前半70% = 最適化用、後半30% = 検証用
    split = int(len(df) * 0.7)
    df_train = df.iloc[:split]
    df_test = df.iloc[split:]

    print(f"  前半（最適化用）: {len(df_train)}本 ({df_train.index[0]} ~ {df_train.index[-1]})")
    print(f"  後半（検証用）  : {len(df_test)}本 ({df_test.index[0]} ~ {df_test.index[-1]})")

    engine = BacktestEngine(
        initial_balance=2000.0,
        leverage=settings["trading"]["leverage"],
        position_size_pct=settings["trading"]["position_size_pct"],
        max_loss_pct=settings["risk"]["max_loss_pct"],
    )

    # 前半で最適化
    print(f"\n  前半データで最適化中...")
    best_params = optimize(df_train, engine)
    print(f"  ベストパラメータ: fast={best_params['fast_period']} slow={best_params['slow_period']} "
          f"trend={best_params['trend_period']} TP={best_params['tp_atr_mult']} SL={best_params['sl_atr_mult']}")

    # 前半でのスコア
    train_result = test(df_train, engine, best_params)
    print(f"\n  --- 前半（最適化データ）の結果 ---")
    print(f"  損益: ${train_result['total_pnl']:+.2f} ({train_result['return_pct']:+.1f}%)")
    print(f"  勝率: {train_result['win_rate']:.1f}%  取引: {train_result['total_trades']}  "
          f"DD: {train_result['max_drawdown_pct']:.2f}%  RR: {train_result['rr_ratio']:.2f}")

    # 後半でテスト（未知のデータ）
    test_result = test(df_test, engine, best_params)
    print(f"\n  --- 後半（未知データ）の結果 ---")
    if test_result["total_trades"] == 0:
        print(f"  トレードなし")
        return train_result, None

    print(f"  損益: ${test_result['total_pnl']:+.2f} ({test_result['return_pct']:+.1f}%)")
    print(f"  勝率: {test_result['win_rate']:.1f}%  取引: {test_result['total_trades']}  "
          f"DD: {test_result['max_drawdown_pct']:.2f}%  RR: {test_result['rr_ratio']:.2f}")

    # 判定
    if test_result["total_pnl"] > 0:
        print(f"\n  ✓ 後半でも黒字 → パラメータに信頼性あり")
    else:
        print(f"\n  ✗ 後半で赤字 → 過学習の可能性が高い")

    return train_result, test_result


def main():
    with open("config/settings.yaml", "r", encoding="utf-8") as f:
        settings = yaml.safe_load(f)

    results = {}
    for tf in ["1h", "30m"]:
        train_r, test_r = run_for_timeframe(tf, settings)
        results[tf] = {"train": train_r, "test": test_r}

    # 最終比較
    print(f"\n\n{'='*60}")
    print(f"  最終比較")
    print(f"{'='*60}")
    print(f"{'':>6} {'前半PnL':>10} {'後半PnL':>10} {'後半WR%':>8} {'後半DD':>8} {'判定':>6}")
    print(f"{'-'*60}")

    for tf in ["1h", "30m"]:
        r = results[tf]
        train_pnl = f"${r['train']['total_pnl']:+.2f}"
        if r["test"] is None or r["test"]["total_trades"] == 0:
            print(f"  {tf:>4} {train_pnl:>10} {'N/A':>10} {'N/A':>8} {'N/A':>8} {'?':>6}")
        else:
            test_pnl = f"${r['test']['total_pnl']:+.2f}"
            test_wr = f"{r['test']['win_rate']:.1f}%"
            test_dd = f"{r['test']['max_drawdown_pct']:.2f}%"
            verdict = "OK" if r["test"]["total_pnl"] > 0 else "NG"
            print(f"  {tf:>4} {train_pnl:>10} {test_pnl:>10} {test_wr:>8} {test_dd:>8} {verdict:>6}")

    print(f"{'='*60}")


if __name__ == "__main__":
    main()
