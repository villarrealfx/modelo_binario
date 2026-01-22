import pandas as pd
import numpy as np
from collections import deque
import pandas_ta as ta
import joblib

# Cargar modelo entrenado
model = joblib.load('models/modelo_xgb_binario_optimized.pkl')

# Configurar buffer de datos
MAX_WINDOW = 50  # Máximo histórico que guardamos para cálculos de rolling, RSI, etc.
data_buffer = deque(maxlen=MAX_WINDOW)

# Función para calcular features en tiempo real (optimizado con pandas_ta)
def compute_latest_features_optimized(df):
    """
    Calcula features usando pandas_ta de la última fila de df
    """
    df = df.copy()

    # Log returns
    df['Close_log_return'] = np.log(df['Close'] / df['Close'].shift(1))
    df['volatility'] = df['Close_log_return'].rolling(10).std() * np.sqrt(10)
    df['momentum'] = df['Close'] - df['Close'].shift(5)

    # Indicadores con pandas_ta
    df['rsi'] = ta.rsi(df['Close'], length=14)
    bbands = ta.bbands(df['Close'], length=20, std=2)
    df['bb_upper'] = bbands['BBU_20_2.0']
    df['bb_lower'] = bbands['BBL_20_2.0']
    df['bb_width'] = bbands['BBW_20_2.0']
    df['bb_position'] = (df['Close'] - df['bb_lower']) / df['bb_width']

    # Candlestick features
    df['body_size'] = abs(df['Close'] - df['Open'])
    df['upper_shadow'] = df['High'] - df[['Close', 'Open']].max(axis=1)
    df['lower_shadow'] = df[['Close', 'Open']].min(axis=1) - df['Low']
    df['candle_color'] = np.where(df['Close'] >= df['Open'], 1, -1)

    # Lags
    for lag in [1, 2, 3, 5]:
        df[f'Close_lag_{lag}'] = df['Close'].shift(lag)

    # Medias móviles y estadísticas con pandas_ta o pandas
    for window in [3, 5, 10]:
        df[f'Close_mean_{window}'] = df['Close'].rolling(window).mean()
        df[f'Close_std_{window}'] = df['Close'].rolling(window).std()
        df[f'Close_max_{window}'] = df['Close'].rolling(window).max()
        df[f'Close_min_{window}'] = df['Close'].rolling(window).min()
        df[f'Close_ratio_to_ma_{window}'] = df['Close'] / df[f'Close_mean_{window}']

    return df.iloc[-1:]  # Solo la última fila con las features calculadas

def predecir_nuevo_registro_opt(nuevo_registro_ohlc):
    """
    Recibe un diccionario u objeto con:
    {'Timestamp': ..., 'Open': ..., 'High': ..., 'Low': ..., 'Close': ...}
    Retorna: predicción (0 o 1), probabilidad
    """
    global data_buffer

    # Agregar nuevo registro al buffer
    data_buffer.append(nuevo_registro_ohlc)

    # Convertir buffer a DataFrame
    df_temp = pd.DataFrame(data_buffer)

    # Calcular features solo para la última fila
    if len(df_temp) < 20:  # Necesitamos al menos 20 para RSI y BB
        print("Aún no hay suficientes datos para calcular features.")
        return None, None

    latest_features = compute_latest_features_optimized(df_temp)

    # Asegurarnos de que solo tomamos las columnas que el modelo espera
    X_new = latest_features[model.feature_names_in_]

    # Predicción
    prediccion = model.predict(X_new)[0]
    probabilidades = model.predict_proba(X_new)[0]

    return prediccion, probabilidades

def run_backtesting_real_time_simulation(csv_file, prob_threshold=0.7, start_row=0, end_row=None):
    """
    Ejecuta backtesting simulando tiempo real con prediccion por fila.
    """
    df = pd.read_csv(csv_file, index_col=0, parse_dates=True)
    if end_row is None:
        end_row = len(df)
    df_subset = df.iloc[start_row:end_row]

    operations = []
    position = 0  # 0: sin posición, 1: comprado, -1: vendido

    for idx, row in df_subset.iterrows():
        nuevo_registro = {
            'Open': row['Open'],
            'High': row['High'],
            'Low': row['Low'],
            'Close': row['Close']
        }

        prediccion, probabilidades = predecir_nuevo_registro_opt(nuevo_registro)

        if prediccion is None:
            continue  # Aún no hay suficientes datos

        prob_subida = probabilidades[1]  # Probabilidad de clase 1 (sube)

        # Generar señal si probabilidad es alta
        signal = 0
        if prob_subida >= prob_threshold:
            signal = 1  # Compra
        elif 1 - prob_subida >= prob_threshold:
            signal = -1  # Venta

        # Registrar operaciones
        if signal == 1 and position == 0:  # Comprar
            operations.append({'datetime': idx, 'action': 'BUY', 'price': row['Close']})
            position = 1
        elif signal == -1 and position == 0:  # Vender
            operations.append({'datetime': idx, 'action': 'SELL', 'price': row['Close']})
            position = -1
        elif position != 0 and signal == 0:  # Salir si no hay señal
            action = 'EXIT_LONG' if position == 1 else 'EXIT_SHORT'
            operations.append({'datetime': idx, 'action': action, 'price': row['Close']})
            position = 0

    operations_df = pd.DataFrame(operations)
    return operations_df

# Ejemplo de uso
if __name__ == "__main__":
    operations = run_backtesting_real_time_simulation(
        csv_file='raw_data/datos_historicos.csv',
        prob_threshold=0.7,
        start_row=0,
        end_row=1000  # Probar con una muestra
    )
    print(operations.head())