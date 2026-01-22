import pandas as pd
from .simulation import run_backtesting_trading_book_horizon
from .metrics import calcular_metricas_trading

def backtest_and_evaluate(csv_file, modelo_path, prob_threshold=0.7, horizon_seconds=120, start_row=0, end_row=None):
    """
    Ejecuta backtesting, calcula métricas y exporta resultados.
    """
    print("Ejecutando backtesting...")
    operations = run_backtesting_trading_book_horizon(
        csv_file=csv_file,
        prob_threshold=prob_threshold,
        horizon_seconds=horizon_seconds,
        start_row=start_row,
        end_row=end_row
    )

    if operations.empty:
        print("No se generaron operaciones.")
        return None, {}

    print("Calculando métricas...")
    metrics = calcular_metricas_trading(operations)

    print("Exportando libro de trading...")
    operations.to_csv('processed_data/libro_trading.csv', index=False)

    return operations, metrics