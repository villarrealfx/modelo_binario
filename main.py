from backtesting.core import backtest_and_evaluate

def main():
    operations, metrics = backtest_and_evaluate(
        csv_file='raw_data/datos_historicos.csv',
        modelo_path='models/modelo_xgb_binario_optimized.pkl',
        prob_threshold=0.7,
        horizon_seconds=120,
        start_row=0,
        end_row=2000
    )

    if metrics:
        from backtesting.metrics import imprimir_metricas
        imprimir_metricas(metrics)

if __name__ == "__main__":
    main()
