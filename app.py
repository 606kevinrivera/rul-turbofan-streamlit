"""App de despliegue (Fase 6): predicción de la vida útil remanente (RUL) de motores turbofán C-MAPSS FD001.

Correr en local:  streamlit run app.py
"""
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import rul_servicio as rs

RAIZ = Path(__file__).parent
EJEMPLOS = {
    'Prueba oficial FD001 (100 motores, con su RUL real)': ('test_FD001.txt', 'RUL_FD001.txt', False),
    'Motores de validación seguidos hasta la falla (20)': ('validacion_hasta_la_falla_FD001.txt', None, True),
    'Motores con datos dañados (para ver la validación)': ('motores_con_problemas.txt', None, False),
}
AZUL, ROJO, GRIS, NARANJA = '#0268B2', '#C62828', '#8A8984', '#B5481A'
COLOR_ESTADO = alt.Scale(domain=['Normal', 'ALARMA: programar mantenimiento'], range=[AZUL, ROJO])

st.set_page_config(page_title='RUL de turbofanes · C-MAPSS FD001', page_icon='✈️', layout='wide')


@st.cache_resource
def redes():
    return rs.cargar_redes()


# ------------------------------------------------------------------ barra lateral
with st.sidebar:
    st.header('✈️ Ajustes')
    umbral = st.slider('Umbral de alarma (ciclos)', 10, 80, 35, 5,
                       help='Se programa mantenimiento si el RUL predicho es igual o menor. 35 se eligió en validación.')
    st.caption('Alarma si el RUL predicho ≤ umbral. "Cerca de la falla" = RUL real ≤ 30 ciclos.')
    st.divider()
    st.subheader('El modelo')
    st.markdown(
        '- **DCNN réplica** de Li, Ding y Sun (2018)\n'
        '- **3 redes** (semillas 0, 1 y 2), se promedian\n'
        '- Ventana de **30 ciclos × 14 sensores**\n'
        '- RUL con tope en **125 ciclos**\n'
        '- RMSE en la prueba oficial: **12.27 ciclos**')
    st.caption('Kevin Y. Rivera S. · Electiva de Machine Learning · Universidad del Cauca')

# ------------------------------------------------------------------ encabezado
st.title('Vida útil remanente de motores turbofán')
st.markdown('Sube los ciclos registrados de uno o varios motores y la app estima **cuántos ciclos de vuelo le quedan '
            'a cada uno antes de fallar**, con la red entrenada en el proyecto (datos C-MAPSS de la NASA, subconjunto FD001). '
            'Si el RUL baja del umbral, levanta la alarma de mantenimiento.')

with st.expander('¿Qué formato debe tener el archivo?'):
    st.markdown(
        '- El de la NASA: **26 columnas separadas por espacios, sin encabezado** (motor, ciclo, 3 ajustes de '
        'operación y 21 sensores), como `test_FD001.txt`.\n'
        '- O un **CSV con encabezado** que tenga las columnas `unit`, `cycle` y los sensores `s_2`, `s_3`, …, `s_21`.\n'
        '- Cada motor necesita al menos **30 ciclos** para tener predicción.\n'
        '- Opcional: el archivo con el **RUL real** de cada motor (como `RUL_FD001.txt`) para medir el error.')

# ------------------------------------------------------------------ 1. datos
st.header('1. Cargar los datos')
col_a, col_b = st.columns([3, 2])
with col_a:
    origen = st.radio('¿De dónde salen los datos?', ['Usar un archivo de ejemplo', 'Subir mi archivo'], horizontal=True)
datos, rul_real, hasta_falla, nombre = None, None, False, ''
try:
    if origen == 'Usar un archivo de ejemplo':
        with col_a:
            ejemplo = st.selectbox('Archivo de ejemplo', list(EJEMPLOS))
        archivo, archivo_rul, hasta_falla = EJEMPLOS[ejemplo]
        datos = rs.leer_archivo((RAIZ / 'datos_ejemplo' / archivo).read_bytes())
        nombre = archivo
        if archivo_rul:
            rul_real = rs.leer_rul_real((RAIZ / 'datos_ejemplo' / archivo_rul).read_bytes())
        with col_b:
            st.download_button('⬇️ Descargar este ejemplo', (RAIZ / 'datos_ejemplo' / archivo).read_bytes(), archivo,
                               help='Para probar luego la opción de subir un archivo.')
    else:
        with col_a:
            subido = st.file_uploader('Archivo de ciclos de los motores (.txt o .csv)', type=['txt', 'csv'])
        with col_b:
            subido_rul = st.file_uploader('RUL real por motor (opcional)', type=['txt', 'csv'])
            hasta_falla = st.checkbox('Estos motores llegaron hasta la falla',
                                      help='Si cada serie termina en la falla, el RUL real de cada ciclo se puede calcular.')
        if subido is not None:
            datos = rs.leer_archivo(subido.getvalue())
            nombre = subido.name
            if subido_rul is not None:
                rul_real = rs.leer_rul_real(subido_rul.getvalue())
except Exception as error:  # el archivo no se pudo leer
    st.error(f'No pude leer el archivo: {error}')
    datos = None

if datos is None:
    st.info('👆 Elige un ejemplo o sube un archivo para empezar.')
    st.stop()

n_motores = datos['unit'].nunique() if 'unit' in datos else 0
c1, c2, c3 = st.columns(3)
c1.metric('Motores', n_motores)
c2.metric('Ciclos registrados', f'{len(datos):,}'.replace(',', ' '))
c3.metric('Ciclos por motor (mediana)', int(datos.groupby('unit').size().median()) if n_motores else 0)
with st.expander(f'Ver las primeras filas de {nombre}'):
    st.dataframe(datos.head(20), width='stretch')
if rul_real is not None and len(rul_real) != n_motores:
    st.warning(f'El archivo de RUL real tiene {len(rul_real)} valores y hay {n_motores} motores: no lo voy a usar.')
    rul_real = None

# ------------------------------------------------------------------ 2. predicción
st.header('2. Predecir el RUL')
clave = (nombre, len(datos), umbral)
if st.button('🔮 Predecir', type='primary', width='stretch'):
    with st.spinner('Validando los datos y pasando los últimos 30 ciclos de cada motor por las 3 redes…'):
        st.session_state['flota'] = rs.predecir_flota(redes(), datos, umbral)
        st.session_state['clave'] = clave
if st.session_state.get('clave') != clave:
    st.info('Pulsa **Predecir** para correr el modelo con estos datos y este umbral.')
    st.stop()

flota = st.session_state['flota'].copy()
if rul_real is not None:
    flota['rul_real'] = rul_real
validos = flota['rul_predicho'].notna()
en_alarma = flota['estado'].str.startswith('ALARMA')

# mensajes
n_prob = int((flota['estado'] == 'Revisar datos').sum())
n_corto = int(flota['estado'].str.startswith('Historia').sum())
if n_prob:
    st.error(f'⚠️ {n_prob} motor(es) con problemas en los datos: no se usa su predicción. Revisa la tabla.')
if n_corto:
    st.warning(f'⏳ {n_corto} motor(es) con menos de 30 ciclos: todavía no hay suficiente historia.')
if en_alarma.any():
    st.error(f'🔧 {int(en_alarma.sum())} motor(es) en alarma: programar mantenimiento.')
    if hasta_falla:
        st.caption('Estos motores llegaron hasta la falla, así que en su último ciclo todos están en alarma. '
                   'Lo interesante es ver en la sección 3 cuándo se encendió la alarma en cada uno.')
elif validos.any():
    st.success('✅ Ningún motor está por debajo del umbral.')

k1, k2, k3, k4 = st.columns(4)
k1.metric('Motores con predicción', int(validos.sum()))
k2.metric('En alarma', int(en_alarma.sum()))
k3.metric('RUL más bajo', f"{flota['rul_predicho'].min():.0f} ciclos" if validos.any() else '—')
k4.metric('Dispersión media entre redes', f"{flota['dispersion'].mean():.1f} ciclos" if validos.any() else '—')

# cola de mantenimiento
st.subheader('Cola de mantenimiento')
cola = flota.sort_values('rul_predicho', na_position='last').reset_index()
tabla = cola.rename(columns={'motor': 'Motor', 'ciclos_observados': 'Ciclos observados', 'rul_predicho': 'RUL predicho',
                             'dispersion': 'Dispersión', 'estado': 'Estado', 'problemas': 'Problemas', 'rul_real': 'RUL real'})
st.dataframe(tabla.style.format({'RUL predicho': '{:.1f}', 'Dispersión': '{:.1f}'}, na_rep='—')
             .map(lambda v: f'color: {ROJO}; font-weight: 600' if str(v).startswith('ALARMA') else '', subset=['Estado']),
             width='stretch', hide_index=True, height=320)
st.download_button('⬇️ Descargar resultados (CSV)', tabla.to_csv(index=False).encode('utf-8'), 'predicciones_rul.csv', 'text/csv')

# gráfica de la flota
if validos.any():
    st.subheader('RUL predicho por motor')
    g = cola[cola['rul_predicho'].notna()].copy()
    g['Motor'] = g['motor'].astype(str)
    g['Estado'] = np.where(g['estado'].str.startswith('ALARMA'), 'ALARMA: programar mantenimiento', 'Normal')
    barras = alt.Chart(g).mark_bar().encode(
        x=alt.X('Motor:N', sort=None, title='Motor (de menor a mayor RUL)', axis=alt.Axis(labelAngle=0, labelOverlap=True)),
        y=alt.Y('rul_predicho:Q', title='RUL predicho (ciclos)', scale=alt.Scale(domain=[0, 130])),
        color=alt.Color('Estado:N', scale=COLOR_ESTADO, legend=alt.Legend(orient='top', title=None)),
        tooltip=[alt.Tooltip('Motor:N'), alt.Tooltip('rul_predicho:Q', title='RUL predicho', format='.1f'),
                 alt.Tooltip('dispersion:Q', title='Dispersión', format='.1f'), alt.Tooltip('Estado:N')])
    linea = alt.Chart(pd.DataFrame({'u': [umbral]})).mark_rule(color=ROJO, strokeDash=[6, 4]).encode(y='u:Q')
    st.altair_chart((barras + linea).properties(height=320), width='stretch')

# comparación con el RUL real
if rul_real is not None and validos.any():
    st.subheader('¿Qué tan bien le fue? (comparación con el RUL real)')
    r = flota[validos]
    real_tope = np.minimum(r['rul_real'], rs.R_EARLY)
    err = r['rul_predicho'] - real_tope
    rmse = float(np.sqrt(np.mean(err ** 2)))
    score = float(np.sum(np.where(err < 0, np.exp(-err / 13) - 1, np.exp(err / 10) - 1)))
    cerca = r['rul_real'] <= 30
    aviso = r['rul_predicho'] <= umbral
    m1, m2, m3, m4 = st.columns(4)
    m1.metric('RMSE', f'{rmse:.2f} ciclos', help='Contra el RUL real con tope en 125, como en el paper.')
    m2.metric('Score PHM08', f'{score:.0f}', help='Castiga más las predicciones tardías. Menor es mejor.')
    m3.metric('Cerca de la falla avisados', f'{int((cerca & aviso).sum())} de {int(cerca.sum())}')
    m4.metric('Falsas alarmas', f'{int((~cerca & aviso).sum())} de {int((~cerca).sum())}')
    disp = alt.Chart(pd.DataFrame({'RUL real': r['rul_real'], 'RUL predicho': r['rul_predicho'], 'Motor': r.index,
                                   'Cerca de la falla': np.where(cerca, 'Sí (RUL real ≤ 30)', 'No')})).mark_circle(size=80).encode(
        x=alt.X('RUL real:Q', title='RUL real (ciclos)'), y=alt.Y('RUL predicho:Q', title='RUL predicho (ciclos)'),
        color=alt.Color('Cerca de la falla:N', scale=alt.Scale(range=[GRIS, NARANJA]), legend=alt.Legend(orient='top')),
        tooltip=['Motor', alt.Tooltip('RUL real:Q'), alt.Tooltip('RUL predicho:Q', format='.1f')])
    diag = alt.Chart(pd.DataFrame({'a': [0, 125], 'b': [0, 125]})).mark_line(color=AZUL, strokeDash=[4, 4]).encode(x='a:Q', y='b:Q')
    st.altair_chart((disp + diag).properties(height=360), width='stretch')
    st.caption('Cada punto es un motor. Sobre la diagonal la predicción es exacta; por encima, el modelo cree que le queda más vida (tarde).')

# ------------------------------------------------------------------ 3. detalle por motor
st.header('3. Mirar un motor ciclo a ciclo')
opciones = [int(u) for u in cola.loc[cola['rul_predicho'].notna(), 'motor']]
if not opciones:
    st.info('No hay motores con predicción para mirar en detalle.')
    st.stop()
motor = st.selectbox('Motor', opciones, help='Ordenados de menor a mayor RUL predicho.')
m = datos[datos['unit'] == motor].sort_values('cycle')
hist = rs.historia_motor(redes(), m)
fila = flota.loc[motor]
d1, d2, d3 = st.columns(3)
d1.metric('RUL predicho hoy', f"{fila['rul_predicho']:.1f} ciclos", help=f"Dispersión entre las 3 redes: ±{fila['dispersion']:.1f} ciclos")
d2.metric('Ciclos observados', int(fila['ciclos_observados']))
d3.metric('Estado', 'ALARMA' if fila['estado'].startswith('ALARMA') else 'Normal')

serie = hist.rename(columns={'rul_predicho': 'RUL'}).assign(Serie='RUL predicho (3 redes)')
if hasta_falla:
    ultimo = int(m['cycle'].max())
    real = pd.DataFrame({'ciclo': hist['ciclo'], 'RUL': np.minimum(ultimo - hist['ciclo'], rs.R_EARLY), 'Serie': 'RUL real (tope 125)'})
    serie = pd.concat([serie, real])
    primera = hist.loc[hist['rul_predicho'] <= umbral, 'ciclo']
    if len(primera):
        st.success(f'En este motor la alarma se habría encendido por primera vez en el ciclo {int(primera.iloc[0])}, '
                   f'**{ultimo - int(primera.iloc[0])} ciclos antes de la falla**.')
lineas = alt.Chart(serie).mark_line(strokeWidth=3).encode(
    x=alt.X('ciclo:Q', title='Ciclo'), y=alt.Y('RUL:Q', title='RUL (ciclos)', scale=alt.Scale(domain=[0, 130])),
    color=alt.Color('Serie:N', scale=alt.Scale(range=[AZUL, GRIS]), legend=alt.Legend(orient='top', title=None)),
    strokeDash=alt.StrokeDash('Serie:N', scale=alt.Scale(range=[[1, 0], [6, 4]]), legend=None),
    tooltip=[alt.Tooltip('ciclo:Q'), alt.Tooltip('RUL:Q', format='.1f'), 'Serie:N'])
linea_u = alt.Chart(pd.DataFrame({'u': [umbral]})).mark_rule(color=ROJO, strokeDash=[6, 4]).encode(y='u:Q')
st.altair_chart((lineas + linea_u).properties(height=320), width='stretch')
st.caption('Lo que el servicio habría predicho en cada ciclo, usando solo los 30 ciclos anteriores. Línea roja: umbral de alarma.')

sens = st.multiselect('Sensores para graficar', rs.SENSORES, default=['s_11', 's_14'],
                      format_func=lambda s: f'{s} · {rs.NOMBRE_SENSOR[s]}')
if sens:
    norm = pd.DataFrame(rs.normalizar(m), columns=rs.SENSORES)[sens]
    norm['ciclo'] = m['cycle'].to_numpy()
    largo = norm.melt('ciclo', var_name='Sensor', value_name='Valor normalizado')
    st.altair_chart(alt.Chart(largo).mark_line().encode(
        x=alt.X('ciclo:Q', title='Ciclo'), y=alt.Y('Valor normalizado:Q', title='Valor normalizado (−1 a 1)'),
        color=alt.Color('Sensor:N', legend=alt.Legend(orient='top')),
        tooltip=['ciclo', 'Sensor', alt.Tooltip('Valor normalizado:Q', format='.2f')]).properties(height=280), width='stretch')

# ------------------------------------------------------------------ cómo funciona
with st.expander('¿Cómo funciona por dentro?'):
    st.markdown(
        '1. **Validar** cada motor: columnas completas, sin vacíos, ciclos consecutivos y sensores dentro del rango de entrenamiento.\n'
        '2. **Normalizar** los 14 sensores a [−1, 1] con los mínimos y máximos del entrenamiento (Fase 3).\n'
        '3. **Ventana**: los últimos 30 ciclos de cada motor.\n'
        '4. **3 redes DCNN** (4 convoluciones de 10 filtros de 10 × 1, una de 3 × 1, una capa densa de 100): '
        'se promedian y el resultado se recorta a [0, 125]. La dispersión entre redes indica la confianza.\n'
        '5. **Alarma** si el RUL predicho es igual o menor que el umbral.\n\n'
        'La red se calcula con NumPy a partir de los pesos entrenados, para que la app sea liviana; da las mismas '
        'predicciones que Keras (diferencia menor a 0.0001 ciclos).')
