"""App de despliegue (Fase 6): predicción de la vida útil remanente (RUL) de motores turbofán C-MAPSS FD001.

Correr en local:  streamlit run app.py
"""
import base64
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import rul_servicio as rs
from motor_svg import esquema_motor

RAIZ = Path(__file__).parent
LOGO = RAIZ / 'logo_unicauca.png'
REPO = 'https://github.com/606kevinrivera/rul-turbofan-streamlit'
DRIVE = 'https://drive.google.com/drive/folders/1OgG3Jtiu_U2Azp7vz9iaod53rdtb_0q6'

# Paleta (la misma de las diapositivas): azules de marca para todo lo normal;
# rojo solo para la alarma, ámbar solo para datos con errores y gris para lo neutro.
MARINO, AZUL, AZUL_CLARO = '#042C92', '#0268B2', '#DCE8F6'
TINTA, PIZARRA, BORDE, FONDO = '#0B1220', '#5B6478', '#E1E6EF', '#F4F7FB'
ROJO, ROJO_CLARO = '#C62828', '#F7DADA'
AMBAR, GRIS = '#B7791F', '#8A93A6'

EJEMPLOS = {
    'prueba': dict(icono=':material/flight:', titulo='Prueba oficial', pregunta='¿Qué tan preciso es?', archivo='test_FD001.txt',
                   rul='RUL_FD001.txt', hasta_falla=False,
                   texto='100 motores de prueba de la NASA, cortados antes de fallar. Se compara lo que predice el modelo con el RUL real.'),
    'falla': dict(icono=':material/timer:', titulo='Hasta la falla', pregunta='¿Con cuánta anticipación avisa?',
                  archivo='validacion_hasta_la_falla_FD001.txt', rul=None, hasta_falla=True,
                  texto='20 motores que ya fallaron. Se repite su historia ciclo a ciclo para ver cuándo se habría encendido la alarma.'),
    'danados': dict(icono=':material/rule:', titulo='Con errores', pregunta='¿Qué pasa con datos malos?',
                    archivo='motores_con_problemas.txt', rul=None, hasta_falla=False,
                    texto='4 motores: 3 con errores puestos a propósito y 1 sano. Se ve si la página los detecta antes de predecir.'),
}
# Errores puestos a propósito en motores_con_problemas.txt (motores 1 a 4 de la prueba oficial)
ERRORES_PUESTOS = {1: 'Se borró el ciclo 10', 2: 'Se borró un valor de s_4 y el sensor s_7 se descalibró (+5 %)',
                   3: 'Se dejaron solo 20 ciclos (la red necesita 30)', 4: 'Ninguno: es el motor de control'}
# estado: (etiqueta, color, descripción)
ESTADOS = {'alarma': ('Alarma', ROJO, 'Programar mantenimiento'), 'normal': ('Normal', AZUL, 'Sigue operando'),
           'revisar': ('Revisar datos', AMBAR, 'No se usa la predicción'), 'corto': ('Historia corta', GRIS, 'Menos de 30 ciclos')}
COLOR_ETIQUETA = {v[0]: v[1] for v in ESTADOS.values()}

# Íconos de línea (SVG) para los avisos hechos en HTML
_TRAZOS = {
    'alarma': '<circle cx="12" cy="12" r="9"/><path d="M12 7.5v5.5"/><path d="M12 16.5h.01"/>',
    'ok': '<circle cx="12" cy="12" r="9"/><path d="m8 12.5 2.7 2.7L16 9.5"/>',
    'revisar': '<path d="M10.3 4.3 2.6 18a2 2 0 0 0 1.7 3h15.4a2 2 0 0 0 1.7-3L13.7 4.3a2 2 0 0 0-3.4 0z"/><path d="M12 9.5v4"/><path d="M12 17h.01"/>',
    'info': '<circle cx="12" cy="12" r="9"/><path d="M12 11v5.5"/><path d="M12 7.5h.01"/>',
    'reloj': '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>',
}
_COLOR_AVISO = {'alarma': ROJO, 'ok': AZUL, 'revisar': AMBAR, 'info': AZUL, 'reloj': AZUL}

st.set_page_config(page_title='Predictor de RUL · Turbofanes', page_icon=':material/flight:', layout='wide')
st.markdown(f'''<style>
.hero {{background: linear-gradient(110deg, {AZUL} 0%, {MARINO} 100%); border-radius: 16px; padding: 28px 34px; color: #fff; margin-bottom: 14px}}
.hero .eyebrow, .cabeza .eyebrow {{font-size: .78rem; letter-spacing: .18em; text-transform: uppercase; font-weight: 700; margin-bottom: 6px}}
.hero .eyebrow {{color: #BFD6F2}}
.hero h1 {{color: #fff; font-size: 2.1rem; margin: 0 0 8px 0; padding: 0; font-weight: 700}}
.hero p {{color: #E3EEFA; font-size: 1.08rem; margin: 0; max-width: 60rem}}
.pasos {{display: flex; gap: 10px; margin-top: 18px; flex-wrap: wrap}}
.paso {{background: rgba(255,255,255,.12); border: 1px solid rgba(255,255,255,.28); border-radius: 999px; padding: 6px 14px; font-size: .95rem; color: #fff}}
.paso b {{background: #fff; color: {MARINO}; border-radius: 999px; padding: 0 8px; margin-right: 6px}}
.cabeza {{margin: 4px 0 18px 0; padding-bottom: 14px; border-bottom: 1px solid {BORDE}}}
.cabeza .eyebrow {{color: {AZUL}}}
.cabeza h2 {{font-size: 1.9rem; margin: 0; padding: 0; color: {TINTA}}}
.cabeza p {{color: {PIZARRA}; margin: 6px 0 0 0; font-size: 1.02rem}}
.kpi {{background: #fff; border: 1px solid {BORDE}; border-left: 5px solid {AZUL}; border-radius: 12px; padding: 16px 20px; height: 100%}}
.kpi .n {{font-size: 2rem; font-weight: 800; color: {MARINO}; line-height: 1.1}}
.kpi .t {{font-weight: 700; color: {TINTA}; margin-top: 4px}}
.kpi .s {{font-size: .88rem; color: {PIZARRA}; margin-top: 2px}}
.semaforo {{background: #fff; border: 1px solid {BORDE}; border-left: 5px solid; border-radius: 12px; padding: 14px 18px}}
.semaforo .n {{font-size: 2.2rem; font-weight: 800; line-height: 1}}
.semaforo .t {{font-size: 1rem; font-weight: 700; margin-top: 6px; color: {TINTA}}}
.semaforo .s {{font-size: .85rem; color: {PIZARRA}}}
.aviso {{display: flex; gap: 12px; align-items: flex-start; background: {FONDO}; border: 1px solid {BORDE}; border-left: 4px solid;
         border-radius: 10px; padding: 12px 16px; color: {TINTA}; margin: 10px 0 6px 0; font-size: 1rem}}
.aviso svg {{flex: none; width: 21px; height: 21px; margin-top: 1px}}
.matriz {{display: grid; grid-template-columns: auto 1fr 1fr; gap: 6px; font-size: .95rem}}
.matriz .h {{color: {PIZARRA}; font-size: .85rem; padding: 4px 6px; align-self: end}}
.matriz .r {{color: {PIZARRA}; font-size: .85rem; padding-right: 8px; align-self: center}}
.matriz .c {{border-radius: 10px; padding: 10px 12px}}
.matriz .c b {{font-size: 1.5rem; display: block; line-height: 1.1}}
.matriz .ok {{background: {AZUL_CLARO}; color: {MARINO}}}
.matriz .mal {{background: {ROJO_CLARO}; color: #8E1B1B}}
.pregunta {{color: {AZUL}; font-weight: 700; font-size: .98rem; margin: -6px 0 2px 0}}
.tabla {{width: 100%; border-collapse: collapse; font-size: .95rem; margin: 6px 0 4px 0}}
.tabla th {{text-align: left; color: {PIZARRA}; font-weight: 600; font-size: .85rem; border-bottom: 1px solid {BORDE}; padding: 8px 10px}}
.tabla td {{border-bottom: 1px solid {BORDE}; padding: 9px 10px; vertical-align: top; color: {TINTA}}}
.fase {{font-size: .78rem; letter-spacing: .12em; text-transform: uppercase; color: {AZUL}; font-weight: 700}}
.escudo {{background: #fff; border-radius: 14px; padding: 14px; text-align: center; margin: 4px 0 10px 0}}
.escudo img {{max-width: 100%; max-height: 215px}}
h4 [data-testid="stIconMaterial"] {{color: {AZUL}}}
[data-testid="stSidebarNavLink"] {{padding-top: .3rem; padding-bottom: .3rem}}
[data-testid="stSidebarNavLink"] span {{font-size: 1.04rem}}
</style>''', unsafe_allow_html=True)


# ------------------------------------------------------------------ utilidades
def aviso(tipo: str, texto: str):
    """Mensaje con el mismo estilo en toda la página: fondo neutro, borde e ícono del color del estado."""
    color = _COLOR_AVISO[tipo]
    st.markdown(f'<div class="aviso" style="border-left-color:{color}">'
                f'<svg viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" '
                f'stroke-linejoin="round">{_TRAZOS[tipo]}</svg><div>{texto}</div></div>', unsafe_allow_html=True)


def encabezado(eyebrow: str, titulo: str, texto: str):
    st.markdown(f'<div class="cabeza"><div class="eyebrow">{eyebrow}</div><h2>{titulo}</h2><p>{texto}</p></div>', unsafe_allow_html=True)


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
    correr(datos, rul, e['hasta_falla'], e['titulo'], clave)


def correr(datos, rul_real, hasta_falla, nombre, tipo='archivo'):
    with st.spinner('Validando los datos y pasando los últimos 30 ciclos de cada motor por las 3 redes…'):
        flota = rs.predecir_flota(redes(), datos, 35)
    historias = {}
    if hasta_falla:
        with st.spinner('Repitiendo la historia de cada motor ciclo a ciclo…'):
            for u, m in datos.groupby('unit'):
                if u in flota.index and flota.loc[u, 'problemas'] == '':
                    historias[int(u)] = (int(m['cycle'].max()), rs.historia_motor(redes(), m))
    n = datos['unit'].nunique()
    if rul_real is not None and len(rul_real) != len(flota):
        st.toast(f'El RUL real tiene {len(rul_real)} valores y hay {len(flota)} motores: no lo uso.', icon=':material/warning:')
        rul_real = None
    if rul_real is not None:
        flota['rul_real'] = rul_real
    st.session_state.update(datos=datos, flota=flota, hasta_falla=hasta_falla, nombre=nombre, tiene_real=rul_real is not None,
                            tipo=tipo, historias=historias)
    st.toast(f'Listo: {n} motores evaluados.', icon=':material/check_circle:')


def flota_actual() -> pd.DataFrame:
    flota = st.session_state['flota'].copy()
    flota['clave'] = clasificar(flota, umbral)
    flota['Estado'] = flota['clave'].map(lambda k: ESTADOS[k][0])
    return flota


def pedir_datos(con_rul_real: bool = False) -> bool:
    """En las páginas de análisis: si no hay datos (o falta el RUL real), ofrece cargar la prueba oficial con un clic."""
    if 'flota' in st.session_state and (st.session_state['tiene_real'] or not con_rul_real):
        return True
    if 'flota' in st.session_state:
        aviso('info', f"Los datos cargados (<b>{st.session_state['nombre']}</b>) no traen el RUL real, así que no se puede medir el error.")
    else:
        aviso('info', 'Todavía no hay motores evaluados.')
    c1, c2, _ = st.columns([1, 1, 2])
    if c1.button('Cargar la prueba oficial', type='primary', icon=':material/flight:', width='stretch'):
        cargar_ejemplo('prueba')
        st.rerun()
    c2.page_link(P_PREDICCION, label='Elegir otros datos', icon=':material/arrow_forward:')
    return False


def rul_real_por_ciclo(m: pd.DataFrame, motor: int):
    """RUL real en cada ciclo, si se conoce: hasta la falla, o con el RUL real del último ciclo (prueba oficial)."""
    ultimo = int(m['cycle'].max())
    if st.session_state['hasta_falla']:
        return ultimo - m['cycle']
    if st.session_state['tiene_real']:
        return st.session_state['flota'].loc[motor, 'rul_real'] + ultimo - m['cycle']
    return None


# ------------------------------------------------------------------ página: inicio
def pagina_inicio():
    st.markdown('''<div class="hero">
<div class="eyebrow">Mantenimiento predictivo · NASA C-MAPSS FD001</div>
<h1>Predictor de vida útil remanente de motores turbofán</h1>
<p>Estima cuántos ciclos de vuelo le quedan a cada motor antes de fallar y avisa cuándo programar el mantenimiento,
con una red convolucional entrenada con datos simulados de la NASA.</p>
<div class="pasos"><span class="paso"><b>1</b>Elige un ejemplo o sube tu archivo</span><span class="paso"><b>2</b>El modelo predice el RUL</span>
<span class="paso"><b>3</b>Revisa la flota y cada motor</span></div></div>''', unsafe_allow_html=True)

    kpis = [('12.27 ciclos', 'Error (RMSE) en la prueba oficial', 'El paper guía reporta 12.61 con la misma red'),
            ('25 de 25', 'Motores cerca de la falla avisados', 'Con alarma en 35 ciclos y solo 2 falsas alarmas de 75'),
            ('37 ciclos', 'De anticipación promedio', 'Primera alarma en 20 motores seguidos hasta la falla')]
    for col, (n, t, s) in zip(st.columns(3), kpis):
        col.markdown(f'<div class="kpi"><div class="n">{n}</div><div class="t">{t}</div><div class="s">{s}</div></div>', unsafe_allow_html=True)

    st.write('')
    with st.container(border=True):
        st.markdown('#### :material/mode_fan: Cómo es el motor y dónde mide')
        st.markdown(esquema_motor(), unsafe_allow_html=True)
        st.caption('Esquema simplificado del turbofán que simula C-MAPSS. El aire entra por el ventilador; una parte rodea el núcleo y otra pasa por '
                   'los compresores, la cámara de combustión y las turbinas. El modelo usa 14 sensores de temperatura, presión y velocidad; '
                   'los de presión a la salida del compresor de alta y los de velocidad del núcleo son los que más pesan en sus predicciones.')

    st.markdown('#### ¿Qué quieres hacer?')
    destinos = [(P_PREDICCION, 'Predecir una flota', 'Carga un ejemplo o tu propio archivo y obtén la cola de mantenimiento.'),
                (P_MOTOR, 'Analizar un motor', 'Mira el RUL de un motor y lo que el modelo habría dicho en cada ciclo.'),
                (P_DESEMPENO, 'Ver el desempeño', 'Compara las predicciones con el RUL real y mira la matriz de la alarma.')]
    for col, (pagina, titulo, texto) in zip(st.columns(3), destinos):
        with col.container(border=True):
            st.markdown(f'**{titulo}**')
            st.caption(texto)
            st.page_link(pagina, label=f'Ir a {pagina.title.lower()}', icon=':material/arrow_forward:')


def semaforo(flota: pd.DataFrame, con_avisos: bool = True):
    """Cuatro tarjetas con cuántos motores hay en cada estado y, si aplica, el aviso de qué hacer."""
    conteo = flota['clave'].value_counts()
    for col, clave in zip(st.columns(4), ['alarma', 'normal', 'revisar', 'corto']):
        etiqueta, color, sub = ESTADOS[clave]
        n = int(conteo.get(clave, 0))
        col.markdown(f'<div class="semaforo" style="border-left-color:{color}"><div class="n" style="color:{color if n else GRIS}">{n}</div>'
                     f'<div class="t">{etiqueta}</div><div class="s">{sub}</div></div>', unsafe_allow_html=True)
    if not con_avisos:
        return
    if conteo.get('alarma', 0):
        aviso('alarma', f"<b>{int(conteo['alarma'])} motor(es) en alarma</b> con el umbral de {umbral} ciclos: hay que programar su mantenimiento.")
    elif flota['rul_predicho'].notna().any():
        aviso('ok', f'Ningún motor está por debajo del umbral de {umbral} ciclos.')
    if conteo.get('revisar', 0):
        aviso('revisar', 'Algunos motores tienen problemas en los datos. Su predicción no se usa: mira la columna <i>Problemas</i>.')


def contexto_prueba(flota: pd.DataFrame):
    """Qué significa la prueba oficial y qué tan bien le fue al modelo, con el umbral actual."""
    r = flota[flota['rul_predicho'].notna()]
    rmse = float(np.sqrt(np.mean((r['rul_predicho'] - np.minimum(r['rul_real'], rs.R_EARLY)) ** 2)))
    cerca, alerta = r['rul_real'] <= 30, r['rul_predicho'] <= umbral
    vp, fp = int((cerca & alerta).sum()), int((~cerca & alerta).sum())
    aviso('info', '<b>Qué estás viendo:</b> cada uno de estos 100 motores se cortó en un momento cualquiera de su vida. El modelo predice cuántos ciclos '
          'le quedan y, como la NASA publica el valor real (columna <i>RUL real</i>), se puede medir qué tan preciso es.<br>'
          f'<b>Resultado:</b> su error típico es de {rmse:.2f} ciclos (RMSE) y, con el umbral de {umbral}, avisa a <b>{vp} de los {int(cerca.sum())}</b> '
          f'motores a los que les quedaban 30 ciclos o menos, con {fp} falsas alarmas.')


def vista_anticipacion():
    """Para motores que llegaron hasta la falla: cuántos ciclos antes de fallar se habría encendido la alarma en cada uno."""
    filas = []
    for u, (ultimo, h) in st.session_state['historias'].items():
        p = h.loc[h['rul_predicho'] <= umbral, 'ciclo']
        filas.append(dict(motor=u, vida=ultimo, alarma=int(p.iloc[0]) if len(p) else None,
                          anticipacion=ultimo - int(p.iloc[0]) if len(p) else None))
    a = pd.DataFrame(filas)
    n, avisados = len(a), int(a['anticipacion'].notna().sum())
    aviso('info', '<b>Qué estás viendo:</b> estos motores se siguieron hasta que fallaron, así que en su último ciclo todos están, con razón, en alarma. '
          'La pregunta útil es otra: si el modelo los hubiera vigilado desde el principio, ¿cuándo habría avisado? Para responderla, la página repite '
          'la historia de cada motor ciclo a ciclo, usando en cada momento solo los 30 ciclos anteriores, como lo haría en operación.')
    ant = a['anticipacion'].dropna()
    kpis = [(f'{avisados} de {n}', 'Avisados antes de fallar', f'Con el umbral de {umbral} ciclos'),
            (f'{ant.mean():.0f} ciclos' if len(ant) else '—', 'Anticipación promedio', 'Desde la alarma hasta la falla'),
            (f'{ant.min():.0f} ciclos' if len(ant) else '—', 'La más corta', 'El caso con menos margen'),
            (f'{ant.max():.0f} ciclos' if len(ant) else '—', 'La más larga', 'El caso con más margen')]
    for col, (v, t, sub) in zip(st.columns(4), kpis):
        col.markdown(f'<div class="kpi"><div class="n">{v}</div><div class="t">{t}</div><div class="s">{sub}</div></div>', unsafe_allow_html=True)
    if avisados == n:
        aviso('ok', f'<b>Ningún motor falló sin aviso.</b> Con el umbral de {umbral} ciclos, la alarma se encendió en promedio {ant.mean():.0f} ciclos '
              f'antes de la falla y, en el peor caso, {ant.min():.0f} ciclos antes: hay tiempo para programar el mantenimiento.')
    else:
        aviso('alarma', f'<b>{n - avisados} motor(es) fallaron sin aviso</b> con el umbral de {umbral} ciclos. Sube el umbral en el menú.')
    if len(ant):
        st.markdown('**Ciclos de anticipación por motor** · de menor a mayor margen')
        g = a.dropna(subset=['anticipacion']).sort_values('anticipacion').assign(Motor=lambda d: d['motor'].astype(str))
        barras = alt.Chart(g).mark_bar(color=AZUL, cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
            x=alt.X('Motor:N', sort=None, title='Motor', axis=alt.Axis(labelAngle=0)),
            y=alt.Y('anticipacion:Q', title='Ciclos entre la alarma y la falla'),
            tooltip=[alt.Tooltip('Motor:N'), alt.Tooltip('vida:Q', title='Ciclo de la falla'), alt.Tooltip('alarma:Q', title='Ciclo de la alarma'),
                     alt.Tooltip('anticipacion:Q', title='Anticipación (ciclos)')])
        media = alt.Chart(pd.DataFrame({'m': [ant.mean()], 't': [f'promedio: {ant.mean():.0f}']}))
        st.altair_chart((barras + media.mark_rule(color=TINTA, strokeDash=[6, 4], size=1.5).encode(y='m:Q')
                         + media.mark_text(align='left', dx=4, dy=-8, color=TINTA).encode(y='m:Q', x=alt.value(0), text='t:N')).properties(height=280),
                        width='stretch')
        st.caption('Se cuenta desde la primera vez que se enciende la alarma. Con un umbral más alto se avisa antes, pero los motores se revisan '
                   'antes de lo necesario; con uno más bajo, el margen se reduce.')
    st.page_link(P_MOTOR, label='Ver la historia de un motor, ciclo a ciclo', icon=':material/arrow_forward:')


def vista_errores(flota: pd.DataFrame):
    """Para el ejemplo con errores: qué se dañó a propósito en cada motor y qué detectó la página."""
    filas = []
    for u, r in flota.iterrows():
        if r['clave'] == 'revisar':
            detectado, decision = r['problemas'][0].upper() + r['problemas'][1:], 'No se predice: revisar los datos'
        elif r['clave'] == 'corto':
            detectado, decision = f"Historia corta: {int(r['ciclos_observados'])} ciclos", 'No se predice: esperar a tener 30 ciclos'
        else:
            detectado, decision = 'Sin problemas', f"Se predice: {r['rul_predicho']:.0f} ciclos"
        filas.append({'Motor': int(u), 'Error puesto a propósito': ERRORES_PUESTOS.get(int(u), '—'), 'Lo que detectó la página': detectado,
                      'Decisión': decision})
    st.markdown('**Errores puestos frente a lo que detectó la página**')
    celdas = ''.join(f"<tr><td><b>{f['Motor']}</b></td><td>{f['Error puesto a propósito']}</td><td>{f['Lo que detectó la página']}</td>"
                     f"<td style='color:{AZUL if f['Decisión'].startswith('Se predice') else AMBAR};font-weight:600'>{f['Decisión']}</td></tr>" for f in filas)
    st.markdown(f"<table class='tabla'><tr><th>Motor</th><th>Error puesto a propósito</th><th>Lo que detectó la página</th><th>Decisión</th></tr>"
                f"{celdas}</table>", unsafe_allow_html=True)
    con_error = [u for u in (1, 2, 3) if u in flota.index]
    detectados = sum(flota.loc[u, 'clave'] in ('revisar', 'corto') for u in con_error)
    control_ok = 4 in flota.index and flota.loc[4, 'clave'] in ('normal', 'alarma')
    if detectados == len(con_error) and control_ok:
        aviso('ok', f'<b>La página detectó los {len(con_error)} motores con errores</b> y no usó sus predicciones; el motor sano se predijo con normalidad. '
              'Así un dato malo no termina en una decisión de mantenimiento equivocada.')
    else:
        aviso('revisar', f'La página detectó {detectados} de {len(con_error)} motores con errores.')


# ------------------------------------------------------------------ página: predicción de la flota
def pagina_prediccion():
    encabezado('Predicción', 'Predicción de la flota', 'Elige un ejemplo o sube tu archivo: la página valida los datos, predice el RUL de cada motor '
               'y arma la cola de mantenimiento.')
    st.subheader('1 · Elige los datos')
    cols = st.columns(4)
    for col, (clave, e) in zip(cols, EJEMPLOS.items()):
        with col.container(border=True, height=300):
            st.markdown(f"#### {e['icono']} {e['titulo']}")
            st.markdown(f"<div class='pregunta'>{e['pregunta']}</div>", unsafe_allow_html=True)
            st.caption(e['texto'])
            if st.button('Probar este ejemplo', key=f'ej_{clave}', type='primary', width='stretch'):
                cargar_ejemplo(clave)
    with cols[3].container(border=True):
        st.markdown('#### :material/upload_file: Tu archivo')
        subido = st.file_uploader('Ciclos de los motores', type=['txt', 'csv'], label_visibility='collapsed',
                                  help='Formato de la NASA (26 columnas separadas por espacios) o CSV con columnas unit, cycle, s_2 … s_21.')
        if subido is not None:
            with st.popover('Opciones', width='stretch'):
                subido_rul = st.file_uploader('RUL real por motor (opcional)', type=['txt', 'csv'])
                hasta = st.checkbox('Estos motores llegaron hasta la falla')
            if st.button('Predecir', type='primary', icon=':material/play_arrow:', width='stretch'):
                try:
                    datos = rs.leer_archivo(subido.getvalue())
                    rul = rs.leer_rul_real(subido_rul.getvalue()) if subido_rul is not None else None
                    correr(datos, rul, hasta, subido.name, 'archivo')
                except Exception as error:
                    aviso('revisar', f'No pude leer el archivo: {error}')

    with st.expander('¿Qué formato debe tener mi archivo?'):
        st.markdown(
            '- **Formato de la NASA:** 26 columnas separadas por espacios y sin encabezado (motor, ciclo, 3 ajustes de operación y 21 sensores), como `test_FD001.txt`.\n'
            '- **O un CSV con encabezado** con las columnas `unit`, `cycle` y los sensores `s_2`, `s_3`, …, `s_21`.\n'
            '- Cada motor necesita **al menos 30 ciclos** para tener predicción.\n'
            '- En *Opciones* puedes subir el **RUL real** de cada motor (como `RUL_FD001.txt`) para medir el error.')
        st.download_button('Descargar un archivo de ejemplo', (RAIZ / 'datos_ejemplo' / 'test_FD001.txt').read_bytes(), 'test_FD001.txt',
                           icon=':material/download:')

    if 'flota' not in st.session_state:
        aviso('info', 'Pulsa <b>Probar este ejemplo</b> en cualquiera de las tarjetas para ver el modelo en acción.')
        return

    flota = flota_actual()
    tipo = st.session_state.get('tipo', 'archivo')
    st.subheader(f"2 · Resultados · {st.session_state['nombre']}")
    if st.session_state['hasta_falla'] and st.session_state.get('historias'):
        vista_anticipacion()
        return
    if tipo == 'prueba':
        contexto_prueba(flota)
    elif tipo == 'danados':
        aviso('info', '<b>Qué estás viendo:</b> en operación pueden llegar archivos con errores: una fila perdida, un sensor descalibrado o un motor '
              'recién instalado con pocos ciclos. Antes de predecir, la página revisa cada motor y, si algo está mal, no usa la predicción y explica por qué. '
              'Aquí 3 motores traen errores puestos a propósito y el motor 4 está sano, como control.')
    semaforo(flota, con_avisos=tipo != 'danados')
    if tipo == 'danados':
        vista_errores(flota)
        return

    st.subheader('3 · Cola de mantenimiento')
    cola = flota.sort_values('rul_predicho', na_position='last').reset_index()
    cola['dispersion'] = cola['dispersion'].map(lambda v: f'± {v:.1f}' if pd.notna(v) else '—')
    columnas = ['motor', 'Estado', 'rul_predicho', 'dispersion', 'ciclos_observados'] + (['rul_real'] if 'rul_real' in cola else []) + ['problemas']
    st.caption('Ordenada de menor a mayor RUL predicho: arriba están los motores más urgentes.')
    tabla = cola[columnas].style.map(lambda v: f'color: {COLOR_ETIQUETA.get(v, TINTA)}; font-weight: 600', subset=['Estado'])
    st.dataframe(tabla, hide_index=True, width='stretch', height=360, column_config={
        'motor': st.column_config.NumberColumn('Motor', format='%d'),
        'rul_predicho': st.column_config.ProgressColumn('RUL predicho', min_value=0, max_value=125, format='%.0f ciclos', color=AZUL),
        'dispersion': st.column_config.TextColumn('Diferencia entre redes'),
        'ciclos_observados': st.column_config.NumberColumn('Ciclos observados', format='%d'),
        'rul_real': st.column_config.NumberColumn('RUL real', format='%d'),
        'problemas': st.column_config.TextColumn('Problemas'),
    })
    st.download_button('Descargar la cola (CSV)', cola[columnas].to_csv(index=False).encode('utf-8'), 'cola_mantenimiento.csv', 'text/csv',
                       icon=':material/download:')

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
        st.altair_chart((barras + regla.mark_rule(color=TINTA, strokeDash=[6, 4], size=1.5).encode(y='u:Q')
                         + regla.mark_text(align='left', dx=4, dy=-8, color=TINTA).encode(y='u:Q', x=alt.value(0), text='t:N')).properties(height=300),
                        width='stretch')

    c1, c2, _ = st.columns([1, 1, 2])
    c1.page_link(P_MOTOR, label='Analizar un motor', icon=':material/arrow_forward:')
    if st.session_state['tiene_real']:
        c2.page_link(P_DESEMPENO, label='Ver el desempeño', icon=':material/arrow_forward:')


# ------------------------------------------------------------------ página: un motor
def pagina_motor():
    encabezado('Análisis', 'Análisis de un motor', 'El RUL que predice el modelo hoy y lo que habría dicho en cada ciclo, usando solo los 30 ciclos anteriores.')
    if not pedir_datos():
        return
    flota, datos = flota_actual(), st.session_state['datos']
    con_pred = flota[flota['rul_predicho'].notna()].sort_values('rul_predicho')
    if con_pred.empty:
        aviso('info', 'No hay motores con predicción para mirar en detalle.')
        return
    motor = st.selectbox('Motor', [int(u) for u in con_pred.index],
                         format_func=lambda u: f"Motor {u} · {flota.loc[u, 'Estado']} · {flota.loc[u, 'rul_predicho']:.0f} ciclos",
                         help='Ordenados de menor a mayor RUL: el primero es el más urgente.')
    fila = flota.loc[motor]
    m = datos[datos['unit'] == motor].sort_values('cycle')
    izq, der = st.columns([1, 2])
    with izq:
        fig = go.Figure(go.Indicator(
            mode='gauge+number', value=float(fila['rul_predicho']),
            number={'suffix': ' ciclos', 'font': {'size': 34, 'color': ROJO if fila['clave'] == 'alarma' else MARINO}},
            title={'text': 'RUL predicho hoy', 'font': {'size': 16, 'color': TINTA}},
            gauge={'axis': {'range': [0, 125], 'tickcolor': GRIS, 'tickfont': {'color': PIZARRA}},
                   'bar': {'color': MARINO, 'thickness': 0.3}, 'bgcolor': '#fff', 'borderwidth': 0,
                   'steps': [{'range': [0, umbral], 'color': ROJO_CLARO}, {'range': [umbral, 125], 'color': AZUL_CLARO}],
                   'threshold': {'line': {'color': ROJO, 'width': 4}, 'thickness': 0.9, 'value': umbral}}))
        fig.update_layout(height=260, margin=dict(l=20, r=20, t=50, b=10))
        st.plotly_chart(fig, width='stretch', config={'displayModeBar': False})
        if fila['clave'] == 'alarma':
            aviso('alarma', f"<b>Programar mantenimiento:</b> le quedan unos {fila['rul_predicho']:.0f} ciclos.")
        else:
            aviso('ok', f"<b>Sigue operando:</b> le quedan unos {fila['rul_predicho']:.0f} ciclos.")
        st.caption(f"{int(fila['ciclos_observados'])} ciclos observados · las 3 redes difieren en ±{fila['dispersion']:.1f} ciclos.")
    with der:
        hist = rs.historia_motor(redes(), m)
        serie = hist.rename(columns={'rul_predicho': 'RUL'}).assign(Serie='Predicho por el modelo')
        real = rul_real_por_ciclo(m, motor)
        if real is not None:
            rr = pd.DataFrame({'ciclo': m['cycle'].to_numpy(), 'RUL': np.minimum(real.to_numpy(), rs.R_EARLY)})
            serie = pd.concat([serie, rr[rr['ciclo'] >= rs.W].assign(Serie='Real (tope 125)')])
        lineas = alt.Chart(serie).mark_line(strokeWidth=2.5).encode(
            x=alt.X('ciclo:Q', title='Ciclo'), y=alt.Y('RUL:Q', title='RUL (ciclos)', scale=alt.Scale(domain=[0, 130])),
            color=alt.Color('Serie:N', scale=alt.Scale(domain=['Predicho por el modelo', 'Real (tope 125)'], range=[AZUL, GRIS]),
                            legend=alt.Legend(orient='top', title=None)),
            strokeDash=alt.StrokeDash('Serie:N', scale=alt.Scale(domain=['Predicho por el modelo', 'Real (tope 125)'], range=[[1, 0], [6, 4]]), legend=None),
            tooltip=[alt.Tooltip('ciclo:Q', title='Ciclo'), alt.Tooltip('RUL:Q', format='.1f'), 'Serie:N'])
        regla = alt.Chart(pd.DataFrame({'u': [umbral]})).mark_rule(color=ROJO, strokeDash=[6, 4], size=1.5).encode(y='u:Q')
        st.markdown('**Lo que el modelo habría dicho en cada ciclo**')
        st.altair_chart((lineas + regla).properties(height=270), width='stretch')
        primera = hist.loc[hist['rul_predicho'] <= umbral, 'ciclo']
        if st.session_state['hasta_falla'] and len(primera):
            antes = int(m['cycle'].max()) - int(primera.iloc[0])
            aviso('reloj', f'La alarma se habría encendido en el ciclo {int(primera.iloc[0])}, <b>{antes} ciclos antes de la falla</b>.')
    sens = st.multiselect('Sensores para comparar', rs.SENSORES, default=['s_11', 's_14'], format_func=lambda s: f'{s} · {rs.NOMBRE_SENSOR[s]}')
    if sens:
        norm = pd.DataFrame(rs.normalizar(m), columns=rs.SENSORES)[sens].assign(ciclo=m['cycle'].to_numpy())
        st.altair_chart(alt.Chart(norm.melt('ciclo', var_name='Sensor', value_name='Valor')).mark_line(strokeWidth=2).encode(
            x=alt.X('ciclo:Q', title='Ciclo'), y=alt.Y('Valor:Q', title='Valor normalizado (−1 a 1)'),
            color=alt.Color('Sensor:N', scale=alt.Scale(range=[AZUL, '#0B8A94', MARINO, '#7FA7D9', PIZARRA, '#6CC3C9', '#A9B4C8']),
                            legend=alt.Legend(orient='top')),
            tooltip=['ciclo', 'Sensor', alt.Tooltip('Valor:Q', format='.2f')]).properties(height=240), width='stretch')
        st.caption('Los sensores casi no cambian mientras el motor está sano y se mueven cuando se acerca la falla.')


# ------------------------------------------------------------------ página: desempeño
def pagina_desempeno():
    encabezado('Evaluación', 'Desempeño del modelo', 'Las predicciones frente al RUL real: el error, el Score de la competencia PHM08 y qué tan bien funciona la alarma.')
    if not pedir_datos(con_rul_real=True):
        return
    flota = flota_actual()
    r = flota[flota['rul_predicho'].notna()]
    err = r['rul_predicho'] - np.minimum(r['rul_real'], rs.R_EARLY)
    rmse = float(np.sqrt(np.mean(err ** 2)))
    score = float(np.sum(np.where(err < 0, np.exp(-err / 13) - 1, np.exp(err / 10) - 1)))
    cerca, alerta = r['rul_real'] <= 30, r['rul_predicho'] <= umbral
    vp, fn, fp, vn = int((cerca & alerta).sum()), int((cerca & ~alerta).sum()), int((~cerca & alerta).sum()), int((~cerca & ~alerta).sum())
    m1, m2, m3, m4 = st.columns(4)
    m1.metric('RMSE', f'{rmse:.2f} ciclos', help='Error típico contra el RUL real con tope en 125, como en el paper. Meta: ≤ 14.5.')
    m2.metric('Score PHM08', f'{score:.0f}', help='Castiga más las predicciones tardías. Menor es mejor. Meta: ≤ 350.')
    m3.metric('Cerca de la falla avisados', f'{vp} de {vp + fn}', help='Motores con RUL real ≤ 30 que reciben la alarma. Meta: ≥ 90 %.')
    m4.metric('Falsas alarmas', f'{fp} de {fp + vn}', help='Motores sanos que reciben la alarma.')
    izq, der = st.columns([1, 2])
    with izq:
        st.markdown(f'**Matriz de la alarma** (umbral {umbral})')
        st.markdown(f'''<div class="matriz">
<div></div><div class="h">Con aviso</div><div class="h">Sin aviso</div>
<div class="r">Cerca de la falla</div><div class="c ok"><b>{vp}</b>avisados</div><div class="c {'mal' if fn else 'ok'}"><b>{fn}</b>se escapan</div>
<div class="r">Sano</div><div class="c {'mal' if fp else 'ok'}"><b>{fp}</b>falsas alarmas</div><div class="c ok"><b>{vn}</b>sanos sin aviso</div>
</div>''', unsafe_allow_html=True)
        st.caption('Azul: acierto. Rojo: error. Baja el umbral a 30 en el menú y mira qué pasa.')
    with der:
        d = pd.DataFrame({'RUL real': r['rul_real'], 'RUL predicho': r['rul_predicho'], 'Motor': r.index,
                          'Grupo': np.where(cerca, 'Cerca de la falla (≤ 30)', 'Sano')})
        puntos = alt.Chart(d).mark_circle(size=70, opacity=.85, stroke='#fff', strokeWidth=1).encode(
            x=alt.X('RUL real:Q', title='RUL real (ciclos)'), y=alt.Y('RUL predicho:Q', title='RUL predicho (ciclos)'),
            color=alt.Color('Grupo:N', scale=alt.Scale(domain=['Cerca de la falla (≤ 30)', 'Sano'], range=[ROJO, AZUL]),
                            legend=alt.Legend(orient='top', title=None)),
            tooltip=['Motor', 'RUL real', alt.Tooltip('RUL predicho:Q', format='.1f')])
        diag = alt.Chart(pd.DataFrame({'a': [0, 125]})).mark_line(color=GRIS, strokeDash=[4, 4]).encode(x='a:Q', y='a:Q')
        st.altair_chart((puntos + diag).properties(height=300), width='stretch')
        st.caption('Sobre la diagonal la predicción es exacta. Por encima, el modelo cree que al motor le queda más vida de la real.')


# ------------------------------------------------------------------ página: acerca del proyecto
def pagina_acerca():
    encabezado('Acerca', 'Acerca del proyecto', 'Proyecto final de la electiva de Machine Learning, desarrollado con la metodología CRISP-DM.')
    st.markdown('#### :material/route: Las 6 fases de CRISP-DM')
    fases = [('Fase 1', 'Negocio', 'Avisar antes de la falla para programar el mantenimiento a tiempo.'),
             ('Fase 2', 'Datos', 'C-MAPSS de la NASA: motores simulados que operan hasta fallar.'),
             ('Fase 3', 'Preparación', '14 sensores, normalización a [−1, 1], ventanas de 30 ciclos y RUL con tope en 125.'),
             ('Fase 4', 'Modelado', 'Réplica de la red DCNN del paper guía y variantes para mejorarla.'),
             ('Fase 5', 'Evaluación', 'RMSE 12.27 en FD001 y elección del umbral de alarma en 35 ciclos.'),
             ('Fase 6', 'Despliegue', 'Servicio de predicción, modo sombra, monitoreo y esta página.')]
    for col, (f, t, s) in zip(st.columns(6), fases):
        with col.container(border=True, height=215):
            st.markdown(f'<div class="fase">{f}</div>', unsafe_allow_html=True)
            st.markdown(f'**{t}**')
            st.caption(s)

    izq, der = st.columns(2)
    with izq:
        st.markdown('#### :material/hub: La red')
        st.markdown(
            'Réplica de la red convolucional profunda (DCNN) de **Li, Ding y Sun (2018)**, *Remaining useful life estimation in prognostics '
            'using deep convolution neural networks*: 4 capas convolucionales de 10 filtros de 10 × 1 que recorren la ventana en el tiempo, '
            'una de 3 × 1, dropout y una capa densa de 100 neuronas que entrega un número: el RUL. Se entrenaron 3 redes con semillas distintas '
            'y la página promedia sus predicciones.')
        st.markdown('**Por qué un tope de 125:** mientras el motor está sano los sensores casi no cambian, así que no se puede distinguir si le faltan 300 o 200 ciclos.')
        st.caption('Para que la página sea liviana, la red se calcula con NumPy a partir de los pesos entrenados; da las mismas predicciones que Keras '
                   '(diferencia menor a 0.0001 ciclos).')
    with der:
        st.markdown('#### :material/database: Los datos')
        st.markdown(
            '**C-MAPSS**, del Prognostics Center of Excellence de la **NASA** (Saxena y otros, 2008). Simula motores turbofán que empiezan sanos '
            'y se degradan hasta fallar. El subconjunto **FD001** tiene 100 motores de entrenamiento y 100 de prueba, una sola condición de operación '
            'y un modo de falla (degradación del compresor de alta).')
        st.markdown('El proyecto también modeló y evaluó **FD004** (6 condiciones de operación y 2 modos de falla). Ahí la normalización por régimen '
                    'bajó el error de 25.59 a 18.49 ciclos, mejor que los 23.31 del paper. Pero en la evaluación no cumplió el criterio de aviso a tiempo: '
                    'detecta el 80.6 % de los motores cerca de la falla, frente al 90 % exigido. Por eso, como indica CRISP-DM, la página despliega '
                    'solo FD001 y FD004 vuelve a la fase de modelado.')

    st.markdown('#### :material/school: Autor')
    st.markdown('**Kevin Y. Rivera S.** · Electiva de Machine Learning · Universidad del Cauca · Profesor: Nestor Milciades Diaz Marino · 2026')
    st.markdown(f':material/code: [Código de esta página en GitHub]({REPO}) · :material/folder_open: [Notebooks, informe y datos en Drive]({DRIVE})')


# ------------------------------------------------------------------ navegación y barra lateral
P_INICIO = st.Page(pagina_inicio, title='Inicio', icon=':material/home:', default=True)
P_PREDICCION = st.Page(pagina_prediccion, title='Predicción de la flota', icon=':material/flight:', url_path='prediccion')
P_MOTOR = st.Page(pagina_motor, title='Análisis de un motor', icon=':material/search:', url_path='motor')
P_DESEMPENO = st.Page(pagina_desempeno, title='Desempeño del modelo', icon=':material/monitoring:', url_path='desempeno')
P_ACERCA = st.Page(pagina_acerca, title='Acerca del proyecto', icon=':material/info:', url_path='acerca')
navegacion = st.navigation([P_INICIO, P_PREDICCION, P_MOTOR, P_DESEMPENO, P_ACERCA])

with st.sidebar:
    umbral = st.slider('Umbral de alarma (ciclos)', 10, 80, 35, 5, key='umbral',
                       help='Se programa mantenimiento si el RUL predicho es igual o menor. 35 es el valor elegido en validación.')
    st.caption('Cambia la clasificación al instante, sin volver a correr el modelo.')
    st.divider()
    if LOGO.exists():
        st.markdown(f'<div class="escudo"><img src="data:image/png;base64,{base64.b64encode(LOGO.read_bytes()).decode()}" '
                    f'alt="Universidad del Cauca"></div>', unsafe_allow_html=True)
    st.caption('Predicción de la vida útil remanente de motores turbofán')
    st.caption('Kevin Y. Rivera S. · Electiva de Machine Learning · Universidad del Cauca')

navegacion.run()
