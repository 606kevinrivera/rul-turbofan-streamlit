"""Servicio de predicción de RUL (Fase 6), sin TensorFlow.

Es el mismo pipeline del notebook de la Fase 6:
  leer los datos crudos -> validar -> normalizar con los parámetros de la Fase 3 -> ventana de 30 ciclos
  -> 3 redes DCNN (réplica de Li, Ding y Sun, 2018) -> promedio, recorte a [0, 125] y alarma.
La red se calcula con NumPy a partir de los pesos entrenados (carpeta modelos/), para que la app sea liviana.
herramientas/exportar_pesos.py comprueba que da las mismas predicciones que Keras.
"""
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).parent
COLS = ['unit', 'cycle', 'setting_1', 'setting_2', 'setting_3'] + [f's_{i}' for i in range(1, 22)]
PARAMS = json.loads((RAIZ / 'modelos' / 'parametros_FD001.json').read_text())
SENSORES = PARAMS['sensores']
W = PARAMS['ventana']                       # 30 ciclos
R_EARLY = PARAMS['r_early']                 # tope del RUL: 125
MIN = pd.Series(PARAMS['min_por_regimen']['0/0.00/100'])[SENSORES]
MAX = pd.Series(PARAMS['max_por_regimen']['0/0.00/100'])[SENSORES]
TOLERANCIA = 0.5                            # se acepta hasta ±1.5 en la escala normalizada
NOMBRE_SENSOR = {'s_2': 'T24 · temp. salida LPC', 's_3': 'T30 · temp. salida HPC', 's_4': 'T50 · temp. salida LPT',
                 's_7': 'P30 · presión salida HPC', 's_8': 'Nf · vel. física ventilador', 's_9': 'Nc · vel. física núcleo',
                 's_11': 'Ps30 · presión estática HPC', 's_12': 'phi · combustible / Ps30', 's_13': 'NRf · vel. corregida ventilador',
                 's_14': 'NRc · vel. corregida núcleo', 's_15': 'BPR · relación de derivación', 's_17': 'htBleed · entalpía de sangrado',
                 's_20': 'W31 · sangrado refrigerante HPT', 's_21': 'W32 · sangrado refrigerante LPT'}


# ------------------------------------------------------------------ la red, con NumPy
def cargar_redes():
    """Lee los pesos de las 3 redes (semillas 0, 1 y 2)."""
    return [dict(np.load(RAIZ / 'modelos' / f'FD001_replica_s{s}.npz')) for s in range(3)]


def _conv_tiempo(x, k, b):
    """Conv2D de Keras con núcleo (k, 1) y padding 'same' sobre el eje del tiempo. x: (n, t, sensores, canales)."""
    kh = k.shape[0]
    arriba = (kh - 1) // 2
    xp = np.pad(x, ((0, 0), (arriba, kh - 1 - arriba), (0, 0), (0, 0)))
    t = x.shape[1]
    salida = sum(np.einsum('ntsc,cd->ntsd', xp[:, i:i + t], k[i, 0]) for i in range(kh))
    return np.tanh(salida + b)


def red_predice(red, X):
    """Predicción de una red para ventanas X de forma (n, 30, 14). El dropout no actúa al predecir."""
    h = X[..., None].astype(np.float32)
    for i in range(1, 6):
        h = _conv_tiempo(h, red[f'conv{i}_k'], red[f'conv{i}_b'])
    h = h.reshape(len(h), -1)                                   # aplanar (mismo orden que Keras)
    h = np.tanh(h @ red['densa_w'] + red['densa_b'])
    return (h @ red['salida_w'] + red['salida_b']).ravel()


def predecir_ventanas(redes, X):
    """Promedio de las 3 redes, recortado a [0, 125], y su dispersión."""
    P = np.array([red_predice(r, X) for r in redes])
    return np.clip(P.mean(axis=0), 0, R_EARLY), P.std(axis=0)


# ------------------------------------------------------------------ datos
def leer_archivo(contenido: bytes) -> pd.DataFrame:
    """Lee el formato crudo de la NASA (26 columnas separadas por espacios, sin encabezado) o un CSV con encabezado."""
    texto = contenido.decode('utf-8', errors='replace')
    primera = texto.strip().splitlines()[0] if texto.strip() else ''
    if 'unit' in primera.lower() or 'cycle' in primera.lower():
        sep = ',' if primera.count(',') >= primera.count(';') else ';'
        df = pd.read_csv(io.StringIO(texto), sep=sep)
        df.columns = [c.strip() for c in df.columns]
        return df
    df = pd.read_csv(io.StringIO(texto), sep=r'\s+', header=None)
    if df.shape[1] != 26:
        raise ValueError(f'El archivo tiene {df.shape[1]} columnas; el formato C-MAPSS tiene 26 '
                         '(motor, ciclo, 3 ajustes y 21 sensores).')
    df.columns = COLS
    return df


def leer_rul_real(contenido: bytes) -> np.ndarray:
    """Lee un archivo como RUL_FD001.txt: un RUL real por motor, en el orden de los motores."""
    return pd.read_csv(io.BytesIO(contenido), sep=r'\s+', header=None)[0].to_numpy()


def validar_motor(m: pd.DataFrame) -> list:
    """Revisa columnas, vacíos, ciclos consecutivos y rango frente al entrenamiento."""
    faltan = [c for c in ['unit', 'cycle'] + SENSORES if c not in m.columns]
    if faltan:
        return [f'faltan columnas: {", ".join(faltan)}']
    problemas = []
    vacios = [s for s in SENSORES if m[s].isna().any()]
    if vacios:
        problemas.append(f'valores vacíos en {", ".join(vacios)}')
    if (m['cycle'].sort_values().diff().dropna() != 1).any():
        problemas.append('ciclos no consecutivos')
    escala = -1 + 2 * (m[SENSORES] - MIN) / (MAX - MIN)
    fuera = [s for s in SENSORES if (escala[s].abs() > 1 + TOLERANCIA).any()]
    if fuera:
        problemas.append(f'fuera del rango de entrenamiento: {", ".join(fuera)}')
    return problemas


def normalizar(m: pd.DataFrame) -> np.ndarray:
    return (-1 + 2 * (m[SENSORES] - MIN) / (MAX - MIN)).to_numpy(np.float32)


def predecir_flota(redes, df: pd.DataFrame, umbral: float) -> pd.DataFrame:
    """Una fila por motor: ciclos observados, problemas, RUL predicho con los últimos 30 ciclos, dispersión y estado."""
    filas, ventanas, motores = [], [], []
    for u, m in df.groupby('unit'):
        m = m.sort_values('cycle')
        problemas = validar_motor(m)
        filas.append({'motor': int(u), 'ciclos_observados': len(m), 'problemas': '; '.join(problemas)})
        if not problemas and len(m) >= W:
            ventanas.append(normalizar(m)[-W:])
            motores.append(int(u))
    res = pd.DataFrame(filas).set_index('motor')
    res['rul_predicho'] = np.nan
    res['dispersion'] = np.nan
    if ventanas:
        p, d = predecir_ventanas(redes, np.stack(ventanas))
        res.loc[motores, 'rul_predicho'] = p
        res.loc[motores, 'dispersion'] = d
    res['estado'] = np.select(
        [res['problemas'] != '', res['rul_predicho'].isna(), res['rul_predicho'] <= umbral],
        ['Revisar datos', 'Historia insuficiente (< 30 ciclos)', 'ALARMA: programar mantenimiento'], default='Normal')
    return res


def historia_motor(redes, m: pd.DataFrame) -> pd.DataFrame:
    """RUL predicho en cada ciclo del motor (desde el ciclo 30), como lo vería el servicio ciclo a ciclo."""
    m = m.sort_values('cycle')
    x = normalizar(m)
    if len(x) < W:
        return pd.DataFrame(columns=['ciclo', 'rul_predicho'])
    X = np.lib.stride_tricks.sliding_window_view(x, (W, x.shape[1]))[:, 0]
    p, _ = predecir_ventanas(redes, X)
    return pd.DataFrame({'ciclo': m['cycle'].to_numpy()[W - 1:], 'rul_predicho': p})
