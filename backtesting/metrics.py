import pandas as pd
import numpy as np

def calcular_metricas_trading(operations_df):
    if operations_df.empty:
        print("No hay operaciones registradas.")
        return {}

    profits = operations_df['profit'].values
    total_ops = len(operations_df)

    wins = profits > 0
    losses = profits < 0
    win_count = wins.sum()
    loss_count = losses.sum()
    win_rate = win_count / total_ops if total_ops > 0 else 0

    avg_win = profits[wins].mean() if win_count > 0 else 0
    avg_loss = abs(profits[losses].mean()) if loss_count > 0 else 0

    total_wins = profits[wins].sum() if win_count > 0 else 0
    total_losses = abs(profits[losses].sum()) if loss_count > 0 else 0
    profit_factor = total_wins / total_losses if total_losses > 0 else np.inf

    cumulative = operations_df['profit'].cumsum()
    running_max = cumulative.expanding().max()
    drawdown = cumulative - running_max
    max_drawdown = abs(drawdown.min())

    returns = operations_df['profit'].values
    sharpe = np.mean(returns) / np.std(returns) if np.std(returns) != 0 else 0

    total_profit = profits.sum()
    avg_profit_per_op = profits.mean()

    metrics = {
        'Total Operations': total_ops,
        'Win Rate': round(win_rate * 100, 2),
        'Profit Factor': round(profit_factor, 2),
        'Total Profit': round(total_profit, 5),
        'Avg Profit per Op': round(avg_profit_per_op, 5),
        'Avg Win': round(avg_win, 5),
        'Avg Loss': round(avg_loss, 5),
        'Max Drawdown': round(max_drawdown, 5),
        'Sharpe Ratio': round(sharpe, 2),
        'Win Count': win_count,
        'Loss Count': loss_count
    }

    return metrics

def imprimir_metricas(metrics):
    for key, value in metrics.items():
        print(f"{key}: {value}")