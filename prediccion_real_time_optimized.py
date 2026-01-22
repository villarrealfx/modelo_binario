import pandas as pd
import numpy as np
import joblib
from collections import deque
import pandas_ta as ta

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

# Ejemplo de uso:
if __name__ == "__main__":
    # Simulamos un nuevo registro OHLC del broker
    nuevo_registro = {
        'Timestamp': '2026-01-02 00:00:01',
        'Open': 0.79105,
        'High': 0.79106,
        'Low': 0.79105,
        'Close': 0.79106
    }

    prediccion, probas = predecir_nuevo_registro_opt(nuevo_registro)

    if prediccion is not None:
        print(f'Predicción: {"Sube" if prediccion == 1 else "Baja"}')
        print(f'Confianza: {max(probas):.2f}')
    else:
        print("Aún no hay suficientes datos.")