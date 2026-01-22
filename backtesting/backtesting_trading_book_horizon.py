import pandas as pd
import numpy as np
from collections import deque
import pandas_ta as ta
import joblib

# Cargar modelo entrenado
model = joblib.load('models/modelo_xgb_binario_optimized.pkl')

# Configurar buffer de datos
MAX_WINDOW = 50
data_buffer = deque(maxlen=MAX_WINDOW)

def compute_latest_features_optimized(df):
    df = df.copy()
    df['Close_log_return'] = np.log(df['Close'] / df['Close'].shift(1))
    df['volatility'] = df['Close_log_return'].rolling(10).std() * np.sqrt(10)
    df['momentum'] = df['Close'] - df['Close'].shift(5)
    df['rsi'] = ta.rsi(df['Close'], length=14)
    bbands = ta.bbands(df['Close'], length=20, std=2)
    df['bb_upper'] = bbands['BBU_20_2.0']
    df['bb_lower'] = bbands['BBL_20_2.0']
    df['bb_width'] = bbands['BBW_20_2.0']
    df['bb_position'] = (df['Close'] - df['bb_lower']) / df['bb_width']
    df['body_size'] = abs(df['Close'] - df['Open'])
    df['upper_shadow'] = df['High'] - df[['Close', 'Open']].max(axis=1)
    df['lower_shadow'] = df[['Close', 'Open']].min(axis=1) - df['Low']
    df['candle_color'] = np.where(df['Close'] >= df['Open'], 1, -1)

    for lag in [1, 2, 3, 5]:
        df[f'Close_lag_{lag}'] = df['Close'].shift(lag)

    for window in [3, 5, 10]:
        df[f'Close_mean_{window}'] = df['Close'].rolling(window).mean()
        df[f'Close_std_{window}'] = df['Close'].rolling(window).std()
        df[f'Close_max_{window}'] = df['Close'].rolling(window).max()
        df[f'Close_min_{window}'] = df['Close'].rolling(window).min()
        df[f'Close_ratio_to_ma_{window}'] = df['Close'] / df[f'Close_mean_{window}']

    return df.iloc[-1:]

def predecir_nuevo_registro_opt(nuevo_registro_ohlc):
    global data_buffer
    data_buffer.append(nuevo_registro_ohlc)
    df_temp = pd.DataFrame(data_buffer)

    if len(df_temp) < 20:
        return None, None

    latest_features = compute_latest_features_optimized(df_temp)
    X_new = latest_features[model.feature_names_in_]

    prediccion = model.predict(X_new)[0]
    probabilidades = model.predict_proba(X_new)[0]

    return prediccion, probabilidades

def run_backtesting_trading_book_horizon(csv_file, prob_threshold=0.7, horizon_seconds=120, start_row=0, end_row=None):
    """
    Ejecuta backtesting y genera libro de trading con cierre por horizonte.
    """
    df = pd.read_csv(csv_file, index_col=0, parse_dates=True)
    if end_row is None:
        end_row = len(df)
    df_subset = df.iloc[start_row:end_row]

    operations = []
    open_trade = None  # {'datetime_entry': ..., 'action': ..., 'price_entry': ..., 'type': 'long'/'short', 'exit_time': ...}

    for idx, row in df_subset.iterrows():
        nuevo_registro = {
            'Open': row['Open'],
            'High': row['High'],
            'Low': row['Low'],
            'Close': row['Close']
        }

        prediccion, probabilidades = predecir_nuevo_registro_opt(nuevo_registro)

        if prediccion is None:
            continue

        prob_subida = probabilidades[1]

        # Generar señal
        signal = 0
        if prob_subida >= prob_threshold:
            signal = 1  # Compra
        elif 1 - prob_subida >= prob_threshold:
            signal = -1  # Venta

        # Abrir operación
        if signal == 1 and open_trade is None:
            exit_time = idx + pd.Timedelta(seconds=horizon_seconds)
            open_trade = {
                'datetime_entry': idx,
                'action': 'BUY',
                'price_entry': row['Close'],
                'exit_time': exit_time
            }
        elif signal == -1 and open_trade is None:
            exit_time = idx + pd.Timedelta(seconds=horizon_seconds)
            open_trade = {
                'datetime_entry': idx,
                'action': 'SELL',
                'price_entry': row['Close'],
                'exit_time': exit_time
            }

        # Cerrar operación si se alcanza el horizonte
        if open_trade and idx >= open_trade['exit_time']:
            exit_price = row['Close']
            trade_type = 'LONG' if open_trade['action'] == 'BUY' else 'SHORT'
            profit = (exit_price - open_trade['price_entry']) if trade_type == 'LONG' else (
                open_trade['price_entry'] - exit_price)
            duration = (idx - open_trade['datetime_entry']).total_seconds()

            operations.append({
                'datetime_entry': open_trade['datetime_entry'],
                'datetime_exit': idx,
                'action_entry': open_trade['action'],
                'action_exit': 'EXIT_LONG' if trade_type == 'LONG' else 'EXIT_SHORT',
                'price_entry': open_trade['price_entry'],
                'price_exit': exit_price,
                'profit': profit,
                'duration_seconds': duration,
                'trade_type': trade_type
            })

            open_trade = None

    operations_df = pd.DataFrame(operations)
    return operations_df

def exportar_libro_trading(operations_df, path='processed_data/libro_trading.csv'):
    """
    Exporta el libro de trading a CSV.
    """
    operations_df.to_csv(path, index=False)
    print(f"Libro de trading exportado a: {path}")
    return path

# Ejemplo de uso
if __name__ == "__main__":
    operations = run_backtesting_trading_book_horizon(
        csv_file='raw_data/datos_historicos.csv',
        prob_threshold=0.7,
        horizon_seconds=120,  # Cerrar a los 120 segundos
        start_row=0,
        end_row=2000  # Probar con una muestra
    )
    print(operations.head())

    exportar_libro_trading(operations)