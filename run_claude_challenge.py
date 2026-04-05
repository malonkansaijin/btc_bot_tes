"""Claude's Challenge: trend_pullback vs ma_cross_atr

両戦略を同条件で比較:
1. パラメータ最適化（前半70%）
2. ウォークフォワード検証（後半30%）
3. 長期データテスト
4. モンテカルロシミュレーション
"""

import sys
import io
import json
import yaml
import time
import itertools
import webbrowser
import numpy as np
import pandas as pd
from pathlib import Path

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

from exchange.client import ExchangeClient
from strategies.ma_cross_atr import MACrossATRStrategy
from strategies.trend_pullback import TrendPullbackStrategy
from backtest.engine import BacktestEngine


def fetch_long_data(client, symbol="BTC/USDT", timeframe="1h", total_bars=3000):
    all_data = []
    since = None
    batch_size = 1000
    while len(all_data) < total_bars:
        remaining = total_bars - len(all_data)
        limit = min(batch_size, remaining)
        if since is None:
            ohlcv = client.exchange.fetch_ohlcv(symbol, timeframe, limit=limit)
        else:
            ohlcv = client.exchange.fetch_ohlcv(symbol, timeframe, since=since, limit=limit)
        if not ohlcv:
            break
        all_data = ohlcv + all_data if since else all_data + ohlcv
        oldest_ts = ohlcv[0][0]
        since = oldest_ts - (batch_size * 3600000)
        time.sleep(0.5)
        if len(ohlcv) < limit:
            break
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


def optimize_pullback(df, engine):
    ema_range = [30, 50, 80, 100]
    rsi_period_range = [10, 14, 20]
    rsi_zones = [(30, 70), (35, 65), (40, 60), (25, 75)]
    slope_range = [3, 5, 8]
    tp_sl_range = [(1.5, 0.5), (1.5, 0.7), (2.0, 0.7), (2.0, 1.0), (2.5, 1.0), (3.0, 1.0)]

    best_pnl = -999999
    best_params = None
    count = 0

    for ema, rsi_p, (rsi_os, rsi_ob), slope, (tp, sl) in itertools.product(
        ema_range, rsi_period_range, rsi_zones, slope_range, tp_sl_range
    ):
        params = {
            "ema_period": ema, "rsi_period": rsi_p,
            "rsi_oversold": rsi_os, "rsi_overbought": rsi_ob,
            "ema_slope_period": slope, "atr_period": 14,
            "tp_atr_mult": tp, "sl_atr_mult": sl,
        }
        strategy = TrendPullbackStrategy(params)
        result = engine.run(df, strategy)
        count += 1
        if count % 200 == 0:
            print(f"    進捗: {count}パターン...")

        if result["total_trades"] < 3:
            continue
        if result.get("total_pnl", -999999) > best_pnl:
            best_pnl = result["total_pnl"]
            best_params = params

    return best_params


def optimize_macross(df, engine):
    fast_range = [10, 15, 20]
    slow_range = [30, 40, 50]
    trend_range = [50, 80, 100, 150]
    tp_sl_range = [(1.5, 0.5), (1.5, 0.7), (2.0, 0.7), (2.0, 1.0)]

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
        result = engine.run(df, strategy)
        if result["total_trades"] < 3:
            continue
        if result.get("total_pnl", -999999) > best_pnl:
            best_pnl = result["total_pnl"]
            best_params = params

    return best_params


def run_montecarlo(pnls, initial_balance=2000.0, n=1000):
    np.random.seed(42)
    max_dds = []
    finals = []
    for _ in range(n):
        shuffled = np.random.permutation(pnls)
        balance = initial_balance
        peak = initial_balance
        max_dd = 0
        for pnl in shuffled:
            balance += pnl
            if balance <= 0:
                balance = 0
                break
            if balance > peak:
                peak = balance
            dd = (peak - balance) / peak * 100
            max_dd = max(max_dd, dd)
        finals.append(balance)
        max_dds.append(max_dd)
    return {
        "profit_pct": np.mean(np.array(finals) > initial_balance) * 100,
        "median_final": np.median(finals),
        "worst_dd_95": np.percentile(max_dds, 95),
    }


def test_strategy(name, strategy_class, optimizer_fn, df_short, df_long, engine):
    print(f"\n{'='*60}")
    print(f"  [{name}]")
    print(f"{'='*60}")

    # --- ウォークフォワード（短期データ） ---
    split = int(len(df_short) * 0.7)
    df_train = df_short.iloc[:split]
    df_test = df_short.iloc[split:]

    print(f"  最適化中（前半{len(df_train)}本）...")
    best_params = optimizer_fn(df_train, engine)
    if best_params is None:
        print(f"  最適化失敗（有効なパラメータなし）")
        return None

    # 前半結果
    strategy = strategy_class(best_params)
    train_result = engine.run(df_train, strategy)

    # 後半結果（未知データ）
    strategy = strategy_class(best_params)
    wf_result = engine.run(df_test, strategy)

    print(f"  ベストパラメータ: {best_params}")
    print(f"  前半: ${train_result['total_pnl']:+.2f} 勝率{train_result['win_rate']:.1f}%")
    if wf_result["total_trades"] > 0:
        print(f"  後半(WF): ${wf_result['total_pnl']:+.2f} 勝率{wf_result['win_rate']:.1f}% DD{wf_result['max_drawdown_pct']:.2f}%")
    else:
        print(f"  後半(WF): トレードなし")

    # --- 長期テスト ---
    strategy = strategy_class(best_params)
    long_result = engine.run(df_long, strategy)
    print(f"  長期({len(df_long)}本): ${long_result['total_pnl']:+.2f} "
          f"勝率{long_result['win_rate']:.1f}% DD{long_result['max_drawdown_pct']:.2f}% "
          f"RR{long_result['rr_ratio']:.2f} 取引{long_result['total_trades']}")

    # --- モンテカルロ ---
    if long_result["total_trades"] > 0:
        mc = run_montecarlo(long_result["trades"]["pnl"].values)
        print(f"  MC: 黒字率{mc['profit_pct']:.0f}% 95%DD{mc['worst_dd_95']:.2f}%")
    else:
        mc = {"profit_pct": 0, "worst_dd_95": 100, "median_final": 2000}

    return {
        "name": name,
        "params": best_params,
        "wf_pnl": wf_result.get("total_pnl", 0) if wf_result["total_trades"] > 0 else 0,
        "wf_trades": wf_result.get("total_trades", 0),
        "long_pnl": long_result["total_pnl"],
        "long_wr": long_result["win_rate"],
        "long_dd": long_result["max_drawdown_pct"],
        "long_rr": long_result["rr_ratio"],
        "long_trades": long_result["total_trades"],
        "mc_profit_pct": mc["profit_pct"],
        "mc_worst_dd": mc["worst_dd_95"],
    }


def main():
    with open("config/settings.yaml", "r", encoding="utf-8") as f:
        settings = yaml.safe_load(f)

    engine = BacktestEngine(
        initial_balance=2000.0,
        leverage=settings["trading"]["leverage"],
        position_size_pct=settings["trading"]["position_size_pct"],
        max_loss_pct=settings["risk"]["max_loss_pct"],
    )

    print("=== Claude's Challenge: trend_pullback vs ma_cross_atr ===\n")

    # データ取得
    print("短期データ取得中...")
    client = ExchangeClient()
    df_short = client.fetch_ohlcv(limit=1000)
    print(f"  短期: {len(df_short)}本 ({df_short.index[0]} ~ {df_short.index[-1]})")

    print("長期データ取得中...")
    df_long = fetch_long_data(client, total_bars=3000)
    print(f"  長期: {len(df_long)}本 ({df_long.index[0]} ~ {df_long.index[-1]})")

    days = (df_long.index[-1] - df_long.index[0]).days

    # 対決
    r1 = test_strategy("ma_cross_atr（現チャンプ）", MACrossATRStrategy, optimize_macross,
                        df_short, df_long, engine)
    r2 = test_strategy("trend_pullback（Claude作）", TrendPullbackStrategy, optimize_pullback,
                        df_short, df_long, engine)

    # 最終結果
    print(f"\n\n{'='*65}")
    print(f"  === 最終対決結果（{days}日間長期データ） ===")
    print(f"{'='*65}")
    print(f"  {'':>25} {'ma_cross_atr':>14} {'trend_pullback':>14}")
    print(f"  {'-'*55}")

    for r in [r1, r2]:
        if r is None:
            continue

    if r1 and r2:
        print(f"  {'WF検証(後半PnL)':>25} ${r1['wf_pnl']:>+10.2f}   ${r2['wf_pnl']:>+10.2f}")
        print(f"  {'長期PnL':>25} ${r1['long_pnl']:>+10.2f}   ${r2['long_pnl']:>+10.2f}")
        print(f"  {'長期勝率':>25} {r1['long_wr']:>10.1f}%   {r2['long_wr']:>10.1f}%")
        print(f"  {'長期DD':>25} {r1['long_dd']:>10.2f}%   {r2['long_dd']:>10.2f}%")
        print(f"  {'長期RR比':>25} {r1['long_rr']:>11.2f}   {r2['long_rr']:>11.2f}")
        print(f"  {'取引回数':>25} {r1['long_trades']:>11}   {r2['long_trades']:>11}")
        print(f"  {'MC黒字率':>25} {r1['mc_profit_pct']:>10.0f}%   {r2['mc_profit_pct']:>10.0f}%")
        print(f"  {'MC最悪DD(95%)':>25} {r1['mc_worst_dd']:>10.2f}%   {r2['mc_worst_dd']:>10.2f}%")

        # 勝者判定（長期PnL, DD, MC黒字率で総合判定）
        score1, score2 = 0, 0
        if r1["long_pnl"] > r2["long_pnl"]: score1 += 1
        else: score2 += 1
        if r1["long_dd"] < r2["long_dd"]: score1 += 1
        else: score2 += 1
        if r1["mc_profit_pct"] > r2["mc_profit_pct"]: score1 += 1
        else: score2 += 1
        if r1["long_rr"] > r2["long_rr"]: score1 += 1
        else: score2 += 1
        if r1["wf_pnl"] > r2["wf_pnl"]: score1 += 1
        else: score2 += 1

        print(f"\n  スコア: ma_cross_atr {score1} - {score2} trend_pullback")
        if score1 > score2:
            print(f"  勝者: ma_cross_atr（現チャンプ防衛）")
        elif score2 > score1:
            print(f"  勝者: trend_pullback（Claude作が勝利！）")
        else:
            print(f"  引き分け")

    print(f"{'='*65}")


if __name__ == "__main__":
    main()
