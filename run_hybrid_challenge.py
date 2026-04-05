"""ハイブリッド戦略 vs ma_cross_atr 対決

同条件で比較: WF検証 + 長期テスト + モンテカルロ
"""

import sys
import io
import yaml
import time
import itertools
import numpy as np
import pandas as pd

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

from exchange.client import ExchangeClient
from strategies.ma_cross_atr import MACrossATRStrategy
from strategies.hybrid import HybridStrategy
from backtest.engine import BacktestEngine


def fetch_long_data(client, total_bars=3000):
    all_data = []
    since = None
    while len(all_data) < total_bars:
        limit = min(1000, total_bars - len(all_data))
        if since is None:
            ohlcv = client.exchange.fetch_ohlcv("BTC/USDT", "1h", limit=limit)
        else:
            ohlcv = client.exchange.fetch_ohlcv("BTC/USDT", "1h", since=since, limit=limit)
        if not ohlcv:
            break
        all_data = ohlcv + all_data if since else all_data + ohlcv
        since = ohlcv[0][0] - (1000 * 3600000)
        time.sleep(0.5)
        if len(ohlcv) < limit:
            break
    seen = set()
    unique = [row for row in all_data if not (row[0] in seen or seen.add(row[0]))]
    unique.sort(key=lambda x: x[0])
    df = pd.DataFrame(unique, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
    df.set_index("timestamp", inplace=True)
    return df


def optimize_hybrid(df, engine):
    fast_range = [10, 15, 20]
    slow_range = [30, 40, 50]
    trend_range = [50, 80, 100]
    rsi_long_max_range = [40, 45, 50, 55]
    rsi_short_min_range = [45, 50, 55, 60]
    tp_sl_range = [(1.5, 0.5), (1.5, 0.7), (2.0, 0.7), (2.0, 1.0)]

    best_pnl = -999999
    best_params = None
    count = 0

    for fast, slow, trend, rsi_lm, rsi_sm, (tp, sl) in itertools.product(
        fast_range, slow_range, trend_range, rsi_long_max_range, rsi_short_min_range, tp_sl_range
    ):
        if fast >= slow:
            continue

        params = {
            "fast_period": fast, "slow_period": slow,
            "trend_period": trend, "rsi_period": 14,
            "rsi_long_max": rsi_lm, "rsi_short_min": rsi_sm,
            "atr_period": 14, "tp_atr_mult": tp, "sl_atr_mult": sl,
        }
        strategy = HybridStrategy(params)
        result = engine.run(df, strategy)
        count += 1
        if count % 500 == 0:
            print(f"    進捗: {count}...")

        if result["total_trades"] < 3:
            continue
        if result.get("total_pnl", -999999) > best_pnl:
            best_pnl = result["total_pnl"]
            best_params = params

    print(f"    完了: {count}パターン")
    return best_params


def optimize_macross(df, engine):
    best_pnl = -999999
    best_params = None
    for fast, slow, trend, (tp, sl) in itertools.product(
        [10, 15, 20], [30, 40, 50], [50, 80, 100, 150],
        [(1.5, 0.5), (1.5, 0.7), (2.0, 0.7), (2.0, 1.0)]
    ):
        if fast >= slow:
            continue
        params = {
            "fast_period": fast, "slow_period": slow,
            "trend_period": trend, "atr_period": 14,
            "tp_atr_mult": tp, "sl_atr_mult": sl,
        }
        result = engine.run(df, MACrossATRStrategy(params))
        if result["total_trades"] < 3:
            continue
        if result.get("total_pnl", -999999) > best_pnl:
            best_pnl = result["total_pnl"]
            best_params = params
    return best_params


def run_mc(pnls):
    np.random.seed(42)
    dds = []
    finals = []
    for _ in range(1000):
        bal = 2000.0
        peak = 2000.0
        mdd = 0
        for p in np.random.permutation(pnls):
            bal += p
            if bal <= 0: bal = 0; break
            peak = max(peak, bal)
            mdd = max(mdd, (peak - bal) / peak * 100)
        finals.append(bal)
        dds.append(mdd)
    return np.mean(np.array(finals) > 2000) * 100, np.percentile(dds, 95)


def evaluate(name, cls, opt_fn, df_short, df_long, engine):
    print(f"\n--- {name} ---")
    split = int(len(df_short) * 0.7)
    df_train, df_test = df_short.iloc[:split], df_short.iloc[split:]

    print(f"  最適化中...")
    params = opt_fn(df_train, engine)
    if not params:
        print(f"  失敗"); return None

    wf = engine.run(df_test, cls(params))
    long_r = engine.run(df_long, cls(params))

    wf_pnl = wf["total_pnl"] if wf["total_trades"] > 0 else 0
    mc_profit, mc_dd = run_mc(long_r["trades"]["pnl"].values) if long_r["total_trades"] > 0 else (0, 100)

    print(f"  パラメータ: {params}")
    print(f"  WF後半:  ${wf_pnl:+.2f}")
    print(f"  長期:    ${long_r['total_pnl']:+.2f} 勝率{long_r['win_rate']:.1f}% "
          f"DD{long_r['max_drawdown_pct']:.2f}% RR{long_r['rr_ratio']:.2f} 取引{long_r['total_trades']}")
    print(f"  MC:      黒字率{mc_profit:.0f}% 95%DD{mc_dd:.2f}%")

    return {
        "wf": wf_pnl, "pnl": long_r["total_pnl"], "wr": long_r["win_rate"],
        "dd": long_r["max_drawdown_pct"], "rr": long_r["rr_ratio"],
        "trades": long_r["total_trades"], "mc_p": mc_profit, "mc_dd": mc_dd,
    }


def main():
    with open("config/settings.yaml", "r", encoding="utf-8") as f:
        settings = yaml.safe_load(f)

    engine = BacktestEngine(
        initial_balance=2000.0, leverage=settings["trading"]["leverage"],
        position_size_pct=settings["trading"]["position_size_pct"],
        max_loss_pct=settings["risk"]["max_loss_pct"],
    )

    print("=== Hybrid Challenge ===\n")
    client = ExchangeClient()
    df_short = client.fetch_ohlcv(limit=1000)
    print(f"短期: {len(df_short)}本")
    df_long = fetch_long_data(client)
    days = (df_long.index[-1] - df_long.index[0]).days
    print(f"長期: {len(df_long)}本 ({days}日間)")

    r1 = evaluate("ma_cross_atr", MACrossATRStrategy, optimize_macross, df_short, df_long, engine)
    r2 = evaluate("hybrid (MA+RSI)", HybridStrategy, optimize_hybrid, df_short, df_long, engine)

    if r1 and r2:
        print(f"\n{'='*60}")
        print(f"  最終対決（{days}日間）")
        print(f"{'='*60}")
        print(f"  {'':>20} {'ma_cross_atr':>14} {'hybrid':>14}")
        print(f"  {'-'*50}")
        print(f"  {'WF後半PnL':>20} ${r1['wf']:>+10.2f}   ${r2['wf']:>+10.2f}")
        print(f"  {'長期PnL':>20} ${r1['pnl']:>+10.2f}   ${r2['pnl']:>+10.2f}")
        print(f"  {'勝率':>20} {r1['wr']:>10.1f}%   {r2['wr']:>10.1f}%")
        print(f"  {'DD':>20} {r1['dd']:>10.2f}%   {r2['dd']:>10.2f}%")
        print(f"  {'RR比':>20} {r1['rr']:>11.2f}   {r2['rr']:>11.2f}")
        print(f"  {'取引回数':>20} {r1['trades']:>11}   {r2['trades']:>11}")
        print(f"  {'MC黒字率':>20} {r1['mc_p']:>10.0f}%   {r2['mc_p']:>10.0f}%")
        print(f"  {'MC最悪DD':>20} {r1['mc_dd']:>10.2f}%   {r2['mc_dd']:>10.2f}%")

        s1, s2 = 0, 0
        for a, b, lower_better in [
            (r1["pnl"], r2["pnl"], False),
            (r1["dd"], r2["dd"], True),
            (r1["rr"], r2["rr"], False),
            (r1["wf"], r2["wf"], False),
            (r1["mc_dd"], r2["mc_dd"], True),
        ]:
            if lower_better:
                if a < b: s1 += 1
                else: s2 += 1
            else:
                if a > b: s1 += 1
                else: s2 += 1

        print(f"\n  スコア: ma_cross_atr {s1} - {s2} hybrid")
        winner = "ma_cross_atr" if s1 > s2 else "hybrid" if s2 > s1 else "引き分け"
        print(f"  勝者: {winner}")
        print(f"{'='*60}")


if __name__ == "__main__":
    main()
