"""バックテスト実行 + HTMLレポート生成

使い方:
  python run_backtest_report.py

結果をブラウザで表示します。
"""

import sys
import io
import json
import webbrowser
import yaml
from pathlib import Path

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

from exchange.client import ExchangeClient
from strategies.ma_cross import MACrossStrategy
from strategies.ma_cross_filtered import MACrossFilteredStrategy
from strategies.ma_cross_atr import MACrossATRStrategy
from strategies.breakout_atr import BreakoutATRStrategy
from backtest.engine import BacktestEngine


STRATEGIES = {
    "ma_cross": MACrossStrategy,
    "ma_cross_filtered": MACrossFilteredStrategy,
    "ma_cross_atr": MACrossATRStrategy,
    "breakout_atr": BreakoutATRStrategy,
}


def main():
    with open("config/settings.yaml", "r", encoding="utf-8") as f:
        settings = yaml.safe_load(f)

    # データ取得（コマンドライン引数で本数指定可能: python run_backtest_report.py 1000）
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 500
    print(f"データを取得中... ({limit}本)")
    client = ExchangeClient()
    df = client.fetch_ohlcv(limit=limit)
    print(f"  取得完了: {len(df)}本のローソク足")

    # 戦略（settings.yamlのnameで切り替え）
    strategy_name = settings["strategy"]["name"]
    strategy_params = settings["strategy"]["params"]
    strategy_class = STRATEGIES.get(strategy_name)
    if strategy_class is None:
        print(f"不明な戦略: {strategy_name}")
        print(f"使用可能: {', '.join(STRATEGIES.keys())}")
        return
    strategy = strategy_class(strategy_params)

    # バックテスト実行
    engine = BacktestEngine(
        initial_balance=2000.0,
        leverage=settings["trading"]["leverage"],
        position_size_pct=settings["trading"]["position_size_pct"],
        max_loss_pct=settings["risk"]["max_loss_pct"],
    )

    print("バックテスト実行中...")
    result = engine.run(df, strategy)

    if result["total_trades"] == 0:
        print("トレードが発生しませんでした。")
        return

    # HTMLレポート用データ作成
    trades_data = []
    for _, t in result["trades"].iterrows():
        trades_data.append({
            "side": t["side"],
            "pnl": round(t["pnl"], 2),
            "entry_time": t["entry_time"].strftime("%m/%d %H:%M"),
            "exit_time": t["exit_time"].strftime("%m/%d %H:%M"),
        })

    # エクイティカーブ（間引き）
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
        "strategy_name": f"{strategy.name} ({', '.join(f'{k}={v}' for k, v in strategy.params.items())})",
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

    # HTMLテンプレート読み込み → データ埋め込み
    template_path = Path("dashboard/report.html")
    template = template_path.read_text(encoding="utf-8")

    html = template.replace("__BACKTEST_DATA__", json.dumps(report_data, ensure_ascii=False))

    # 出力
    output_path = Path("dashboard/result.html")
    output_path.write_text(html, encoding="utf-8")

    print(f"\nレポート生成完了: {output_path.resolve()}")
    print("ブラウザで開きます...")
    webbrowser.open(str(output_path.resolve()))


if __name__ == "__main__":
    main()
