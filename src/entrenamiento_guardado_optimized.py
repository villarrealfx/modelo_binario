import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import xgboost as xgb
from sklearn.metrics import classification_report
import joblib

from .feature_engineering_optimized import FeatureEngineerForexOptimized

def entrenar_y_guardar_modelo_optimized(df_original, forward_window, modelo_path='../models/modelo_xgb_binario_optimized.pkl'):
    """
    Entrena un modelo XGBoost binario con features calculadas usando pandas_ta.
    """
    # Inicializar FeatureEngineer
    fe = FeatureEngineerForexOptimized()

    # Agregar todas las features
    df_with_features = fe.create_all_features(df_original)

    # Agregar etiquetas objetivo
    df_with_features = fe.add_target_labels(df_with_features, forward_window=forward_window)

    # Consolidar clases: 0 -> 1, -1 -> 0
    df_binary = df_with_features.copy()
    df_binary['target'] = df_binary['target'].replace({0: 1, -1: 0})

    # Definir características (X) y etiquetas (y)
    X = df_binary.drop(['target'], axis=1)
    y = df_binary['target']

    # Dividir en entrenamiento y prueba
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Entrenar modelo binario
    model = xgb.XGBClassifier(
        objective='binary:logistic',
        max_depth=6,
        learning_rate=0.1,
        n_estimators=100,
        random_state=42
    )

    print("Entrenando modelo...")
    model.fit(X_train, y_train)

    # Predicciones
    y_pred = model.predict(X_test)

    # Reporte de clasificación
    print("\n--- Reporte de Clasificación ---")
    print(classification_report(y_test, y_pred))

    # Guardar modelo
    joblib.dump(model, modelo_path)
    print(f"\nModelo guardado en: {modelo_path}")

    # Retornar modelo y métricas
    return model, classification_report(y_test, y_pred, output_dict=True)