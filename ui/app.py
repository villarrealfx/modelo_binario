import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os

# Configuración de Streamlit
st.set_page_config(layout="wide")

# Sidebar: Selectores
st.sidebar.header("Configuración")

# Selector de par
pares_disponibles = ['EURUSD.csv', 'GBPUSD.csv', 'USDJPY.csv']  # Agrega los tuyos
par_seleccionado = st.sidebar.selectbox("Selecciona el par", pares_disponibles)

# Cargar datos
ruta_datos = os.path.join('../raw_data/', par_seleccionado)
df = pd.read_csv(ruta_datos, index_col=0, parse_dates=True)

# Selector de horizonte
horizontes = [60, 120, 180, 240, 300]
horizonte_seleccionado = st.sidebar.selectbox("Horizonte (segundos)", horizontes)

# Cargar archivo de operaciones
ruta_operaciones = '../processed_data/libro_trading.csv'

try:
    ops = pd.read_csv(ruta_operaciones, parse_dates=['datetime_entry', 'datetime_exit'])
except FileNotFoundError:
    st.error("Archivo de operaciones no encontrado. Ejecuta el backtesting primero.")
    st.stop()

# Selector de ventana de velas a mostrar
ventana_velas = st.sidebar.slider("Cantidad de velas a mostrar", 50, 500, 200)

# Estado de sesión
if 'indice_inicio' not in st.session_state:
    st.session_state.indice_inicio = 0

# Botones de control
col1, col2, col3, col4 = st.columns([1, 1, 1, 1])

with col1:
    if st.button("⏪ Retroceder"):
        st.session_state.indice_inicio = max(0, st.session_state.indice_inicio - 10)

with col2:
    if st.button("⏩ Avanzar"):
        st.session_state.indice_inicio = min(len(df) - ventana_velas, st.session_state.indice_inicio + 10)

with col3:
    if st.button("⏮️ Inicio"):
        st.session_state.indice_inicio = 0

with col4:
    if st.button("⏭️ Final"):
        st.session_state.indice_inicio = max(0, len(df) - ventana_velas)

# Seleccionar datos a graficar
inicio = st.session_state.indice_inicio
fin = inicio + ventana_velas
df_vista = df.iloc[inicio:fin].copy()

# Filtrar operaciones en el rango de tiempo visible
ops_vista = ops[(ops['datetime_entry'] >= df_vista.index[0]) & (ops['datetime_exit'] <= df_vista.index[-1])]

# Gráfico principal
fig = go.Figure()

# Velas
fig.add_trace(go.Candlestick(x=df_vista.index,
                             open=df_vista['Open'],
                             high=df_vista['High'],
                             low=df_vista['Low'],
                             close=df_vista['Close'],
                             name="Precio"))

# WMA 60
wma = df_vista['Close'].ewm(span=60).mean()
fig.add_trace(go.Scatter(x=df_vista.index, y=wma, line=dict(color='orange'), name='WMA 60'))

# Señales de entrada
entradas_compra = ops_vista[ops_vista['action_entry'] == 'BUY']
entradas_venta = ops_vista[ops_vista['action_entry'] == 'SELL']

pip_value = 0.00005  # 5 pips (ajusta según el par)

if not entradas_compra.empty:
    fig.add_trace(go.Scatter(
        x=entradas_compra['datetime_entry'],
        y=entradas_compra['price_entry'] - pip_value,
        mode='markers',
        marker=dict(size=10, color='green', symbol='circle'),
        name='Compra'
    ))

if not entradas_venta.empty:
    fig.add_trace(go.Scatter(
        x=entradas_venta['datetime_entry'],
        y=entradas_venta['price_entry'] + pip_value,
        mode='markers',
        marker=dict(size=10, color='red', symbol='circle'),
        name='Venta'
    ))

# Cierres de operaciones
for _, op in ops_vista.iterrows():
    fig.add_shape(
        type="rect",
        xref="x",
        yref="y",
        x0=op['datetime_entry'],
        y0=min(op['price_entry'], op['price_exit']),
        x1=op['datetime_exit'],
        y1=max(op['price_entry'], op['price_exit']),
        fillcolor="gray",
        opacity=0.3,
        layer="below",
        line_width=0,
        name="Cierre"
    )

# Configuración del gráfico
fig.update_layout(height=800, title=f"{par_seleccionado.upper()} - Horizonte: {horizonte_seleccionado}s",
                  xaxis_rangeslider_visible=False)

st.plotly_chart(fig, use_container_width=True)