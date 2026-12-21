# Vida útil remanente de motores turbofán · App de despliegue (C-MAPSS FD001)

App web en Streamlit de la Fase 6 (despliegue) de mi proyecto CRISP-DM de la electiva de Machine Learning (Universidad del Cauca). Recibe los ciclos registrados de uno o varios motores y estima **cuántos ciclos de vuelo le quedan a cada uno antes de fallar (RUL)**. Si el RUL baja del umbral, levanta la alarma de mantenimiento.

## Qué hace la app
La página tiene 5 secciones en el menú de la izquierda:

1. **Inicio:** qué hace la página, los resultados clave y un esquema del motor turbofán con los sensores que más pesan en el modelo.
2. **Predicción de la flota:** se elige un ejemplo o se sube un archivo propio (formato de la NASA, 26 columnas separadas por espacios, o un CSV con encabezado). La página valida cada motor, normaliza los 14 sensores con los parámetros de la Fase 3, pasa los últimos 30 ciclos por las 3 redes y muestra el semáforo de la flota y la cola de mantenimiento. Cada ejemplo responde una pregunta:
   - **Prueba oficial** (¿qué tan preciso es?): 100 motores de la NASA con su RUL real.
   - **Hasta la falla** (¿con cuánta anticipación avisa?): 20 motores que ya fallaron; se repite su historia ciclo a ciclo y se mide cuántos ciclos antes de la falla se habría encendido la alarma.
   - **Con errores** (¿qué pasa con datos malos?): 3 motores con errores puestos a propósito y 1 sano; se compara el error puesto con lo que detectó la página.
3. **Análisis de un motor:** lo que el modelo habría predicho en cada ciclo, el RUL real si se conoce y los sensores que se elijan.
4. **Desempeño del modelo:** RMSE, Score PHM08, matriz de la alarma y gráfica de RUL real frente a predicho.
5. **Acerca del proyecto:** las fases de CRISP-DM, la red, los datos y el autor.

El umbral de alarma se cambia en el menú y actualiza todo al instante. Por defecto es 35 ciclos, el valor elegido en validación.

## El modelo
- Es una réplica de la DCNN de Li, Ding y Sun (2018): 4 convoluciones de 10 filtros de 10 × 1, una de 3 × 1, dropout y una capa densa de 100.
- Se entrenó con el inicializador corregido de la Fase 5, con 3 semillas, y la app promedia las 3 redes.
- En la prueba oficial de FD001 da un RMSE de 12.27 ciclos. Con la alarma en 35 avisa a los 25 motores que están cerca de la falla, con 2 falsas alarmas entre 75.
- Los pesos entrenados están en `modelos/` como `.npz`. La red se calcula con NumPy para que la app sea liviana y no necesite TensorFlow. `herramientas/exportar_pesos.py` los sacó de los modelos de Keras y comprobé que las predicciones coinciden con las de Keras: la diferencia es menor a 0.0001 ciclos.

## Archivos
| Archivo | Qué es |
|---|---|
| `app.py` | La página (5 secciones con menú lateral) |
| `motor_svg.py` | Esquema del motor turbofán (dibujo propio en SVG) |
| `logo_unicauca.png` | Logo de la Universidad del Cauca |
| `.streamlit/config.toml` | Colores de la página y del menú |
| `rul_servicio.py` | El servicio: lectura, validación, normalización, ventana y red |
| `modelos/` | Pesos de las 3 redes y parámetros del normalizador |
| `datos_ejemplo/` | Prueba oficial FD001 con su RUL real, 20 motores de validación seguidos hasta la falla y 4 motores con datos dañados |
| `herramientas/exportar_pesos.py` | Conversión de Keras a NumPy (no lo usa la app) |

## Correrla en local
```
pip install -r requirements.txt
streamlit run app.py
```

## Proyecto completo
Los notebooks de las Fases 2 a 6, el informe final y los datos están en la carpeta de entrega de Drive: https://drive.google.com/drive/folders/1OgG3Jtiu_U2Azp7vz9iaod53rdtb_0q6

Datos: *Turbofan Engine Degradation Simulation Data Set* (C-MAPSS), NASA Prognostics Center of Excellence (Saxena et al., 2008).
