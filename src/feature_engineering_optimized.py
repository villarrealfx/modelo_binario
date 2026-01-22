import numpy as np
import pandas as pd
import pandas_ta as ta

class FeatureEngineerForexOptimized:
    def __init__(self, lookback_periods=[3, 5, 10, 20], target_freq='1min'):
        self.lookback_periods = lookback_periods
        self.target_freq = target_freq

    def add_log_returns(self, df, columns=['Close']):
        """Agregar retornos logarítmicos"""
        for col in columns:
            df[f'{col}_log_return'] = np.log(df[col] / df[col].shift(1))
        return df

    def add_pct_change(self, df, columns=['Close']):
        """Agregar cambio porcentual"""
        for col in columns:
            df[f'{col}_pct_change'] = df[col].pct_change()
        return df

    def add_volatility_features(self, df, window=10):
        """Agregar volatilidad (desviación de retornos)"""
        df['volatility'] = df['Close_log_return'].rolling(window).std() * np.sqrt(window)
        return df

    def add_momentum_features(self, df, window=5):
        """Agregar momentum"""
        df[f'momentum'] = df['Close'] - df['Close'].shift(window)
        return df

    def add_rsi(self, df, window=14):
        """Agregar RSI usando pandas_ta"""
        df['rsi'] = ta.rsi(df['Close'], length=window)
        return df

    def add_bollinger_bands(self, df, window=20, std_dev=2):
        """Agregar bandas de Bollinger usando pandas_ta"""
        bbands = ta.bbands(df['Close'], length=window, std=std_dev)
        df['bb_upper'] = bbands['BBU_20_2.0']
        df['bb_lower'] = bbands['BBL_20_2.0']
        df['bb_width'] = bbands['BBW_20_2.0']
        df['bb_position'] = (df['Close'] - df['bb_lower']) / df['bb_width']
        return df

    def add_candlestick_features(self, df):
        """Agregar características de velas japonesas"""
        df['body_size'] = abs(df['Close'] - df['Open'])
        df['upper_shadow'] = df['High'] - df[['Close', 'Open']].max(axis=1)
        df['lower_shadow'] = df[['Close', 'Open']].min(axis=1) - df['Low']
        df['candle_color'] = np.where(df['Close'] >= df['Open'], 1, -1)  # Verde = 1, Roja = -1
        return df

    def add_target_labels(self, df, forward_window):
        """
        Crear etiquetas objetivo: 1 si sube, -1 si baja, 0 si lateral
        """
        future_close = df['Close'].shift(-forward_window)
        df['future_close'] = future_close
        df['target'] = np.where(future_close > df['Close'], 1,
                                np.where(future_close < df['Close'], -1, 0))
        return df

    def create_all_features(self, df):
        """Aplicar todas las funciones de feature engineering"""
        df = self.add_log_returns(df)
        df = self.add_pct_change(df)
        df = self.add_volatility_features(df)
        df = self.add_momentum_features(df)
        df = self.add_rsi(df)
        df = self.add_bollinger_bands(df)
        df = self.add_candlestick_features(df)
        # Agregar lags y rolling de la clase original
        df = self.create_lagged_features(df, 'Close', lags=[1, 2, 3, 5])
        df = self.create_rolling_features(df, 'Close', windows=[3, 5, 10])
        return df

    def create_lagged_features(self, df, column, lags=[1, 2, 3, 5]):
        for lag in lags:
            df[f'{column}_lag_{lag}'] = df[column].shift(lag)
        return df

    def create_rolling_features(self, df, column, windows=[3, 5, 10]):
        for window in windows:
            df[f'{column}_mean_{window}'] = df[column].rolling(window).mean()
            df[f'{column}_std_{window}'] = df[column].rolling(window).std()
            df[f'{column}_max_{window}'] = df[column].rolling(window).max()
            df[f'{column}_min_{window}'] = df[column].rolling(window).min()
            df[f'{column}_ratio_to_ma_{window}'] = df[column] / df[f'{column}_mean_{window}']
        return df