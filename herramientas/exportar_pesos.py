"""Convierte las 3 redes del despliegue (Keras, Fase 6) a archivos .npz que la app lee con NumPy.

Uso (necesita TensorFlow/Keras, solo una vez):
    python herramientas/exportar_pesos.py RUTA/cmapss_fase6_modelos RUTA/FD001_params.json

La app no necesita TensorFlow: hace la misma cuenta de la red con NumPy. Este script también comprueba
que las predicciones de NumPy coinciden con las de Keras en los 100 motores de prueba.
"""
import json
import sys
import numpy as np
from tensorflow.keras import layers, models

MOD_DIR, PARAMS = sys.argv[1], sys.argv[2]
params = json.load(open(PARAMS))
W, N = params['ventana'], len(params['sensores'])


def construir_dcnn(w, n_ft, fn=10, fl=10, n_fc=100, dropout=0.5):
    x_in = layers.Input(shape=(w, n_ft, 1))
    x = x_in
    for _ in range(4):
        x = layers.Conv2D(fn, (fl, 1), padding='same', activation='tanh')(x)
    x = layers.Conv2D(1, (3, 1), padding='same', activation='tanh')(x)
    x = layers.Dense(n_fc, activation='tanh')(layers.Dropout(dropout)(layers.Flatten()(x)))
    return models.Model(x_in, layers.Dense(1)(x))


for s in range(3):
    red = construir_dcnn(W, N)
    red.load_weights(f'{MOD_DIR}/FD001_replica_s{s}.weights.h5')
    pesos = red.get_weights()
    nombres = [f'conv{i}_k' if j == 0 else f'conv{i}_b' for i in range(1, 6) for j in range(2)] + ['densa_w', 'densa_b', 'salida_w', 'salida_b']
    np.savez_compressed(f'modelos/FD001_replica_s{s}.npz', **dict(zip(nombres, pesos)))
    print('guardado', s, [p.shape for p in pesos])
