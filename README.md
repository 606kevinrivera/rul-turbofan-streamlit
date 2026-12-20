# Vida útil remanente de motores turbofán · App de despliegue (C-MAPSS FD001)

App web en Streamlit de la Fase 6 (despliegue) de mi proyecto CRISP-DM de la electiva de Machine Learning (Universidad del Cauca). Recibe los ciclos registrados de uno o varios motores y estima **cuántos ciclos de vuelo le quedan a cada uno antes de fallar (RUL)**. Si el RUL baja del umbral, levanta la alarma de mantenimiento.

## Qué hace la app
1. **Cargar los datos:** se puede usar un archivo de ejemplo o subir un archivo propio. El formato es el de la NASA (26 columnas separadas por espacios) o un CSV con encabezado. También se puede subir el RUL real, para medir el error.
2. **Predecir:** valida cada motor y normaliza los 14 sensores con los parámetros de la Fase 3. Luego pasa los últimos 30 ciclos por las 3 redes entrenadas y muestra:
   - la cola de mantenimiento;
   - una gráfica del RUL de la flota;
   - si se subió el RUL real, el RMSE, el Score, la detección y las falsas alarmas.
3. **Mirar un motor ciclo a ciclo:** muestra lo que el servicio habría predicho en cada ciclo, el RUL real si el motor llegó hasta la falla y los sensores que se elijan.

El umbral de alarma se cambia en la barra lateral. Por defecto es 35 ciclos, el valor elegido en validación.

## El modelo
- Es una réplica de la DCNN de Li, Ding y Sun (2018): 4 convoluciones de 10 filtros de 10 × 1, una de 3 × 1, dropout y una capa densa de 100.
- Se entrenó con el inicializador corregido de la Fase 5, con 3 semillas, y la app promedia las 3 redes.
- En la prueba oficial de FD001 da un RMSE de 12.27 ciclos. Con la alarma en 35 avisa a los 25 motores que están cerca de la falla, con 2 falsas alarmas entre 75.
- Los pesos entrenados están en `modelos/` como `.npz`. La red se calcula con NumPy para que la app sea liviana y no necesite TensorFlow. `herramientas/exportar_pesos.py` los sacó de los modelos de Keras y comprobé que las predicciones coinciden con las de Keras: la diferencia es menor a 0.0001 ciclos.

## Archivos
| Archivo | Qué es |
|---|---|
| `app.py` | La página |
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
