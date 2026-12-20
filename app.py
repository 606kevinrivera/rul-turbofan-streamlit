"""App de despliegue (Fase 6): predicción de la vida útil remanente (RUL) de motores turbofán C-MAPSS FD001.

Correr en local:  streamlit run app.py
"""
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import rul_servicio as rs

RAIZ = Path(__file__).parent
AZUL, AZUL_OSC, ROJO, VERDE, AMBAR, GRIS = '#0268B2', '#042C92', '#C62828', '#1B8A5A', '#E0A100', '#8A8984'
REPO = 'https://github.com/606kevinrivera/rul-turbofan-streamlit'
DRIVE = 'https://drive.google.com/drive/folders/1OgG3Jtiu_U2Azp7vz9iaod53rdtb_0q6'

EJEMPLOS = {
    'prueba': dict(icono='✈️', titulo='Prueba oficial', archivo='test_FD001.txt', rul='RUL_FD001.txt', hasta_falla=False,
                   texto='100 motores cortados antes de fallar, con su RUL real. Sirve para ver el desempeño del modelo.'),
    'falla': dict(icono='⏱️', titulo='Hasta la falla', archivo='validacion_hasta_la_falla_FD001.txt', rul=None, hasta_falla=True,
                  texto='20 motores seguidos hasta que fallan. Sirve para ver cuándo se habría encendido la alarma.'),
    'danados': dict(icono='⚠️', titulo='Con errores', archivo='motores_con_problemas.txt', rul=None, hasta_falla=False,
                    texto='4 motores con fallas en los datos a propósito. Sirve para ver cómo la página los detecta.'),
}
ESTADOS = {'alarma': ('🔴 Alarma', ROJO, 'Programar mantenimiento'), 'normal': ('🟢 Normal', VERDE, 'Sigue operando'),
           'revisar': ('🟡 Revisar datos', AMBAR, 'No se usa la predicción'), 'corto': ('⚪ Historia corta', GRIS, 'Menos de 30 ciclos')}

st.set_page_config(page_title='Predictor de RUL · Turbofanes', page_icon='✈️', layout='wide')
st.markdown(f'''<style>
.hero {{background: linear-gradient(110deg, {AZUL} 0%, {AZUL_OSC} 100%); border-radius: 18px; padding: 28px 34px; color: #fff; margin-bottom: 8px}}
.hero h1 {{color: #fff; font-size: 2.1rem; margin: 0 0 6px 0; padding: 0}}
.hero p {{color: #E3EEFA; font-size: 1.05rem; margin: 0}}
.pasos {{display: flex; gap: 10px; margin-top: 16px; flex-wrap: wrap}}
.paso {{background: rgba(255,255,255,.14); border: 1px solid rgba(255,255,255,.25); border-radius: 999px; padding: 6px 14px; font-size: .95rem; color: #fff}}
.paso b {{background: #fff; color: {AZUL_OSC}; border-radius: 999px; padding: 0 8px; margin-right: 6px}}
.semaforo {{border-radius: 14px; padding: 14px 18px; color: #fff}}
.semaforo .n {{font-size: 2.2rem; font-weight: 800; line-height: 1}}
.semaforo .t {{font-size: 1rem; font-weight: 700; margin-top: 4px}}
.semaforo .s {{font-size: .85rem; opacity: .9}}
</style>''', unsafe_allow_html=True)


@st.cache_resource
def redes():
    return rs.cargar_redes()


def clasificar(flota: pd.DataFrame, umbral: float) -> pd.Series:
    """Estado de cada motor con el umbral actual (la predicción no cambia; solo la clasificación)."""
    return pd.Series(np.select(
        [flota['problemas'] != '', flota['rul_predicho'].isna(), flota['rul_predicho'] <= umbral],
        ['revisar', 'corto', 'alarma'], default='normal'), index=flota.index)


def cargar_ejemplo(clave: str):
    e = EJEMPLOS[clave]
    datos = rs.leer_archivo((RAIZ / 'datos_ejemplo' / e['archivo']).read_bytes())
    rul = rs.leer_rul_real((RAIZ / 'datos_ejemplo' / e['rul']).read_bytes()) if e['rul'] else None
    correr(datos, rul, e['hasta_falla'], f"{e['icono']} {e['titulo']}")


def correr(datos, rul_real, hasta_falla, nombre):
    with st.spinner('Validando los datos y pasando los últimos 30 ciclos de cada motor por las 3 redes…'):
        flota = rs.predecir_flota(redes(), datos, 35)
    n = datos['unit'].nunique()
    if rul_real is not None and len(rul_real) != len(flota):
        st.toast(f'El RUL real tiene {len(rul_real)} valores y hay {len(flota)} motores: no lo uso.', icon='⚠️')
        rul_real = None
    if rul_real is not None:
        flota['rul_real'] = rul_real
    st.session_state.update(datos=datos, flota=flota, hasta_falla=hasta_falla, nombre=nombre, tiene_real=rul_real is not None)
    st.toast(f'Listo: {n} motores evaluados.', icon='✅')


def rul_real_por_ciclo(m: pd.DataFrame, motor: int):
    """RUL real en cada ciclo, si se conoce: hasta la falla, o con el RUL real del último ciclo (prueba oficial)."""
    ultimo = int(m['cycle'].max())
    if st.session_state['hasta_falla']:
        return ultimo - m['cycle']
    if st.session_state['tiene_real']:
        return st.session_state['flota'].loc[motor, 'rul_real'] + ultimo - m['cycle']
    return None


# ------------------------------------------------------------------ barra lateral
with st.sidebar:
    st.header('⚙️ Ajustes')
    umbral = st.slider('Umbral de alarma (ciclos)', 10, 80, 35, 5,
                       help='Se programa mantenimiento si el RUL predicho es igual o menor. 35 es el valor elegido en validación.')
    st.caption('Mueve el umbral y la clasificación se actualiza al instante, sin volver a correr el modelo.')
    st.divider()
    st.subheader('🧠 El modelo')
    st.markdown('Red convolucional **DCNN**, réplica de Li, Ding y Sun (2018), entrenada con C-MAPSS **FD001** de la NASA.')
    c1, c2 = st.columns(2)
    c1.metric('RMSE prueba', '12.27')
    c2.metric('Avisados', '25/25')
    st.caption('3 redes promediadas · ventana de 30 ciclos × 14 sensores · RUL con tope en 125.')
    st.divider()
    st.markdown(f'[📦 Código en GitHub]({REPO})  \n[📁 Proyecto completo en Drive]({DRIVE})')
    st.caption('Kevin Y. Rivera S. · Electiva de Machine Learning · Universidad del Cauca')

# ------------------------------------------------------------------ encabezado
st.markdown('''<div class="hero">
<h1>✈️ Predictor de vida útil remanente de motores turbofán</h1>
<p>Estima cuántos ciclos de vuelo le quedan a cada motor antes de fallar y avisa cuándo programar el mantenimiento.</p>
<div class="pasos"><span class="paso"><b>1</b>Elige un ejemplo o sube tu archivo</span><span class="paso"><b>2</b>El modelo predice el RUL</span>
<span class="paso"><b>3</b>Revisa la flota y cada motor</span></div></div>''', unsafe_allow_html=True)

# ------------------------------------------------------------------ paso 1: datos
st.subheader('1 · Elige los datos')
cols = st.columns(4)
for col, (clave, e) in zip(cols, EJEMPLOS.items()):
    with col.container(border=True, height=250):
        st.markdown(f"#### {e['icono']} {e['titulo']}")
        st.caption(e['texto'])
        if st.button('Probar este ejemplo', key=f'ej_{clave}', type='primary', width='stretch'):
            cargar_ejemplo(clave)
with cols[3].container(border=True):
    st.markdown('#### 📂 Tu archivo')
    subido = st.file_uploader('Ciclos de los motores', type=['txt', 'csv'], label_visibility='collapsed',
                              help='Formato de la NASA (26 columnas separadas por espacios) o CSV con columnas unit, cycle, s_2 … s_21.')
    if subido is not None:
        with st.popover('Opciones', width='stretch'):
            subido_rul = st.file_uploader('RUL real por motor (opcional)', type=['txt', 'csv'])
            hasta = st.checkbox('Estos motores llegaron hasta la falla')
        if st.button('🔮 Predecir', type='primary', width='stretch'):
            try:
                datos = rs.leer_archivo(subido.getvalue())
                rul = rs.leer_rul_real(subido_rul.getvalue()) if subido_rul is not None else None
                correr(datos, rul, hasta, f'📂 {subido.name}')
            except Exception as error:
                st.error(f'No pude leer el archivo: {error}')

with st.expander('¿Qué formato debe tener mi archivo?'):
    st.markdown(
        '- **Formato de la NASA:** 26 columnas separadas por espacios y sin encabezado (motor, ciclo, 3 ajustes de operación y 21 sensores), como `test_FD001.txt`.\n'
        '- **O un CSV con encabezado** con las columnas `unit`, `cycle` y los sensores `s_2`, `s_3`, …, `s_21`.\n'
        '- Cada motor necesita **al menos 30 ciclos** para tener predicción.\n'
        '- En *Opciones* puedes subir el **RUL real** de cada motor (como `RUL_FD001.txt`) para medir el error.')
    st.download_button('⬇️ Descargar un archivo de ejemplo', (RAIZ / 'datos_ejemplo' / 'test_FD001.txt').read_bytes(), 'test_FD001.txt')

if 'flota' not in st.session_state:
    st.info('👆 Pulsa **Probar este ejemplo** en cualquiera de las tarjetas para ver el modelo en acción.')
    st.stop()

# ------------------------------------------------------------------ paso 2 y 3: resultados
flota = st.session_state['flota'].copy()
datos = st.session_state['datos']
flota['clave'] = clasificar(flota, umbral)
flota['Estado'] = flota['clave'].map(lambda k: ESTADOS[k][0])
st.subheader(f"2 · Resultados · {st.session_state['nombre']}")

conteo = flota['clave'].value_counts()
for col, clave in zip(st.columns(4), ['alarma', 'normal', 'revisar', 'corto']):
    etiqueta, color, sub = ESTADOS[clave]
    col.markdown(f'<div class="semaforo" style="background:{color}"><div class="n">{int(conteo.get(clave, 0))}</div>'
                 f'<div class="t">{etiqueta[2:]}</div><div class="s">{sub}</div></div>', unsafe_allow_html=True)
if conteo.get('alarma', 0):
    st.error(f"🔧 **{int(conteo['alarma'])} motor(es) en alarma** con el umbral de {umbral} ciclos: hay que programar su mantenimiento.")
elif flota['rul_predicho'].notna().any():
    st.success(f'✅ Ningún motor está por debajo del umbral de {umbral} ciclos.')
if conteo.get('revisar', 0):
    st.warning('⚠️ Algunos motores tienen problemas en los datos. Su predicción no se usa: mira la columna *Problemas*.')
if st.session_state['hasta_falla'] and conteo.get('alarma', 0):
    st.caption('Estos motores llegaron hasta la falla, así que en su último ciclo todos están en alarma. '
               'En la pestaña **Un motor** se ve cuándo se encendió la alarma en cada uno.')

pestanas = ['🛩️ Flota', '🔍 Un motor'] + (['📈 Desempeño'] if st.session_state['tiene_real'] else []) + ['ℹ️ Cómo funciona']
tabs = dict(zip(pestanas, st.tabs(pestanas)))

# ---------------- flota
with tabs['🛩️ Flota']:
    cola = flota.sort_values('rul_predicho', na_position='last').reset_index()
    cola['dispersion'] = cola['dispersion'].map(lambda v: f'± {v:.1f}' if pd.notna(v) else '—')
    columnas = ['motor', 'Estado', 'rul_predicho', 'dispersion', 'ciclos_observados'] + (['rul_real'] if 'rul_real' in cola else []) + ['problemas']
    st.markdown('**Cola de mantenimiento** · ordenada de menor a mayor RUL predicho')
    st.dataframe(cola[columnas], hide_index=True, width='stretch', height=360, column_config={
        'motor': st.column_config.NumberColumn('Motor', format='%d'),
        'rul_predicho': st.column_config.ProgressColumn('RUL predicho', min_value=0, max_value=125, format='%.0f ciclos'),
        'dispersion': st.column_config.TextColumn('Diferencia entre redes'),
        'ciclos_observados': st.column_config.NumberColumn('Ciclos observados', format='%d'),
        'rul_real': st.column_config.NumberColumn('RUL real', format='%d'),
        'problemas': st.column_config.TextColumn('Problemas'),
    })
    st.download_button('⬇️ Descargar la cola (CSV)', cola[columnas].to_csv(index=False).encode('utf-8'), 'cola_mantenimiento.csv', 'text/csv')

    g = cola[cola['rul_predicho'].notna()].copy()
    if len(g):
        st.markdown('**RUL predicho por motor**')
        g['Motor'] = g['motor'].astype(str)
        g['Grupo'] = np.where(g['clave'] == 'alarma', 'Alarma', 'Normal')
        barras = alt.Chart(g).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
            x=alt.X('Motor:N', sort=None, title='Motor (de menor a mayor RUL)', axis=alt.Axis(labelAngle=0, labelOverlap=True)),
            y=alt.Y('rul_predicho:Q', title='RUL predicho (ciclos)', scale=alt.Scale(domain=[0, 130])),
            color=alt.Color('Grupo:N', scale=alt.Scale(domain=['Alarma', 'Normal'], range=[ROJO, AZUL]), legend=alt.Legend(orient='top', title=None)),
            tooltip=[alt.Tooltip('Motor:N'), alt.Tooltip('rul_predicho:Q', title='RUL predicho', format='.1f'), alt.Tooltip('Estado:N')])
        regla = alt.Chart(pd.DataFrame({'u': [umbral], 't': [f'umbral: {umbral}']}))
        st.altair_chart((barras + regla.mark_rule(color=ROJO, strokeDash=[6, 4], size=2).encode(y='u:Q')
                         + regla.mark_text(align='left', dx=4, dy=-8, color=ROJO).encode(y='u:Q', x=alt.value(0), text='t:N')).properties(height=300),
                        width='stretch')

# ---------------- un motor
with tabs['🔍 Un motor']:
    opciones = [int(u) for u in flota.sort_values('rul_predicho').index[flota.sort_values('rul_predicho')['rul_predicho'].notna()]]
    if not opciones:
        st.info('No hay motores con predicción para mirar en detalle.')
    else:
        motor = st.selectbox('Motor', opciones, format_func=lambda u: f"Motor {u} · {flota.loc[u, 'Estado']} · {flota.loc[u, 'rul_predicho']:.0f} ciclos",
                             help='Ordenados de menor a mayor RUL: el primero es el más urgente.')
        fila = flota.loc[motor]
        m = datos[datos['unit'] == motor].sort_values('cycle')
        izq, der = st.columns([1, 2])
        with izq:
            fig = go.Figure(go.Indicator(
                mode='gauge+number', value=float(fila['rul_predicho']), number={'suffix': ' ciclos', 'font': {'size': 34}},
                title={'text': 'RUL predicho hoy', 'font': {'size': 16}},
                gauge={'axis': {'range': [0, 125]}, 'bar': {'color': AZUL_OSC, 'thickness': 0.3},
                       'steps': [{'range': [0, umbral], 'color': '#F6C9C9'}, {'range': [umbral, min(125, umbral + 25)], 'color': '#FBE6B0'},
                                 {'range': [min(125, umbral + 25), 125], 'color': '#CDEBDB'}],
                       'threshold': {'line': {'color': ROJO, 'width': 4}, 'thickness': 0.9, 'value': umbral}}))
            fig.update_layout(height=260, margin=dict(l=20, r=20, t=50, b=10))
            st.plotly_chart(fig, width='stretch', config={'displayModeBar': False})
            if fila['clave'] == 'alarma':
                st.error(f"🔧 Programar mantenimiento: le quedan unos **{fila['rul_predicho']:.0f} ciclos**.")
            else:
                st.success(f"🟢 Sigue operando: le quedan unos **{fila['rul_predicho']:.0f} ciclos**.")
            st.caption(f"{int(fila['ciclos_observados'])} ciclos observados · las 3 redes difieren en ±{fila['dispersion']:.1f} ciclos.")
        with der:
            hist = rs.historia_motor(redes(), m)
            serie = hist.rename(columns={'rul_predicho': 'RUL'}).assign(Serie='Predicho por el modelo')
            real = rul_real_por_ciclo(m, motor)
            if real is not None:
                rr = pd.DataFrame({'ciclo': m['cycle'].to_numpy(), 'RUL': np.minimum(real.to_numpy(), rs.R_EARLY)})
                serie = pd.concat([serie, rr[rr['ciclo'] >= rs.W].assign(Serie='Real (tope 125)')])
            lineas = alt.Chart(serie).mark_line(strokeWidth=3).encode(
                x=alt.X('ciclo:Q', title='Ciclo'), y=alt.Y('RUL:Q', title='RUL (ciclos)', scale=alt.Scale(domain=[0, 130])),
                color=alt.Color('Serie:N', scale=alt.Scale(domain=['Predicho por el modelo', 'Real (tope 125)'], range=[AZUL, GRIS]),
                                legend=alt.Legend(orient='top', title=None)),
                strokeDash=alt.StrokeDash('Serie:N', scale=alt.Scale(domain=['Predicho por el modelo', 'Real (tope 125)'], range=[[1, 0], [6, 4]]), legend=None),
                tooltip=[alt.Tooltip('ciclo:Q', title='Ciclo'), alt.Tooltip('RUL:Q', format='.1f'), 'Serie:N'])
            regla = alt.Chart(pd.DataFrame({'u': [umbral]})).mark_rule(color=ROJO, strokeDash=[6, 4], size=2).encode(y='u:Q')
            st.markdown('**Lo que el modelo habría dicho en cada ciclo** (usando solo los 30 ciclos anteriores)')
            st.altair_chart((lineas + regla).properties(height=270), width='stretch')
            primera = hist.loc[hist['rul_predicho'] <= umbral, 'ciclo']
            if st.session_state['hasta_falla'] and len(primera):
                antes = int(m['cycle'].max()) - int(primera.iloc[0])
                st.info(f'⏱️ La alarma se habría encendido en el ciclo {int(primera.iloc[0])}, **{antes} ciclos antes de la falla**.')
        sens = st.multiselect('Sensores para comparar', rs.SENSORES, default=['s_11', 's_14'], format_func=lambda s: f'{s} · {rs.NOMBRE_SENSOR[s]}')
        if sens:
            norm = pd.DataFrame(rs.normalizar(m), columns=rs.SENSORES)[sens].assign(ciclo=m['cycle'].to_numpy())
            st.altair_chart(alt.Chart(norm.melt('ciclo', var_name='Sensor', value_name='Valor')).mark_line().encode(
                x=alt.X('ciclo:Q', title='Ciclo'), y=alt.Y('Valor:Q', title='Valor normalizado (−1 a 1)'),
                color=alt.Color('Sensor:N', legend=alt.Legend(orient='top')),
                tooltip=['ciclo', 'Sensor', alt.Tooltip('Valor:Q', format='.2f')]).properties(height=240), width='stretch')
            st.caption('Los sensores casi no cambian mientras el motor está sano y se mueven cuando se acerca la falla.')

# ---------------- desempeño
if '📈 Desempeño' in tabs:
    with tabs['📈 Desempeño']:
        r = flota[flota['rul_predicho'].notna()]
        err = r['rul_predicho'] - np.minimum(r['rul_real'], rs.R_EARLY)
        rmse = float(np.sqrt(np.mean(err ** 2)))
        score = float(np.sum(np.where(err < 0, np.exp(-err / 13) - 1, np.exp(err / 10) - 1)))
        cerca, aviso = r['rul_real'] <= 30, r['rul_predicho'] <= umbral
        vp, fn, fp, vn = int((cerca & aviso).sum()), int((cerca & ~aviso).sum()), int((~cerca & aviso).sum()), int((~cerca & ~aviso).sum())
        m1, m2, m3, m4 = st.columns(4)
        m1.metric('RMSE', f'{rmse:.2f} ciclos', help='Error típico contra el RUL real con tope en 125, como en el paper. Meta: ≤ 14.5.')
        m2.metric('Score PHM08', f'{score:.0f}', help='Castiga más las predicciones tardías. Menor es mejor. Meta: ≤ 350.')
        m3.metric('Cerca de la falla avisados', f'{vp} de {vp + fn}', help='Motores con RUL real ≤ 30 que reciben la alarma. Meta: ≥ 90 %.')
        m4.metric('Falsas alarmas', f'{fp} de {fp + vn}', help='Motores sanos que reciben la alarma.')
        izq, der = st.columns([1, 2])
        with izq:
            st.markdown(f'**Matriz de la alarma** (umbral {umbral})')
            st.dataframe(pd.DataFrame({'Con aviso': [f'✅ {vp}', f'⚠️ {fp}'], 'Sin aviso': [f'❌ {fn}', f'✅ {vn}']},
                                      index=['Cerca de la falla', 'Sano']), width='stretch')
            st.caption('✅ acierto · ⚠️ falsa alarma · ❌ motor que se escapa. Baja el umbral a 30 y mira qué pasa.')
        with der:
            d = pd.DataFrame({'RUL real': r['rul_real'], 'RUL predicho': r['rul_predicho'], 'Motor': r.index,
                              'Grupo': np.where(cerca, 'Cerca de la falla (≤ 30)', 'Sano')})
            puntos = alt.Chart(d).mark_circle(size=80, opacity=.85).encode(
                x=alt.X('RUL real:Q', title='RUL real (ciclos)'), y=alt.Y('RUL predicho:Q', title='RUL predicho (ciclos)'),
                color=alt.Color('Grupo:N', scale=alt.Scale(domain=['Cerca de la falla (≤ 30)', 'Sano'], range=['#B5481A', GRIS]), legend=alt.Legend(orient='top', title=None)),
                tooltip=['Motor', 'RUL real', alt.Tooltip('RUL predicho:Q', format='.1f')])
            diag = alt.Chart(pd.DataFrame({'a': [0, 125]})).mark_line(color=AZUL, strokeDash=[4, 4]).encode(x='a:Q', y='a:Q')
            st.altair_chart((puntos + diag).properties(height=300), width='stretch')
            st.caption('Sobre la diagonal la predicción es exacta. Por encima, el modelo cree que al motor le queda más vida de la real.')

# ---------------- cómo funciona
with tabs['ℹ️ Cómo funciona']:
    pasos = [('1', 'Validar', 'columnas, vacíos, ciclos seguidos y rangos'), ('2', 'Normalizar', 'los 14 sensores a [−1, 1] con los parámetros de entrenamiento'),
             ('3', 'Ventana', 'los últimos 30 ciclos de cada motor'), ('4', '3 redes', 'DCNN, se promedian y se recorta a [0, 125]'),
             ('5', 'Alarma', 'si el RUL predicho ≤ umbral')]
    for col, (n, t, s) in zip(st.columns(5), pasos):
        with col.container(border=True, height=150):
            st.markdown(f'**{n} · {t}**')
            st.caption(s)
    st.markdown(
        '**La red** (réplica de Li, Ding y Sun, 2018): 4 capas convolucionales de 10 filtros de 10 × 1 que recorren la ventana en el tiempo, '
        'una de 3 × 1, dropout y una capa densa de 100 neuronas que entrega un número: el RUL. Se entrenó 250 épocas con 3 semillas.\n\n'
        '**Por qué un tope de 125:** mientras el motor está sano los sensores casi no cambian, así que no se puede distinguir si le faltan 300 o 200 ciclos.\n\n'
        '**Detalle técnico:** para que la página sea liviana, la red se calcula con NumPy a partir de los pesos entrenados; da las mismas predicciones que Keras '
        '(diferencia menor a 0.0001 ciclos).')
    st.markdown(f'[📦 Código en GitHub]({REPO}) · [📁 Notebooks, informe y datos en Drive]({DRIVE})')
