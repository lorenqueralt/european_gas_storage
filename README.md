# Almacenamiento de gas en Europa: predicción de la extracción diaria

Proyecto final de Data Science II (Coderhouse).

Los almacenamientos subterráneos de gas se usan para cubrir la demanda de invierno: en los meses fríos se extrae gas y en verano se vuelve a inyectar. El objetivo del proyecto es predecir la extracción neta diaria de gas (GWh/d) de los almacenamientos de cinco países europeos, a partir del clima, el calendario y el estado de los almacenamientos.

El repositorio contiene el pipeline completo: ingesta desde APIs, transformación con Polars y DuckDB, persistencia en SQLite con SQLAlchemy y entrenamiento del modelo con Scikit-Learn.

## Datos

| Fuente | Datos | Acceso |
|---|---|---|
| [GIE AGSI+](https://agsi.gie.eu/) | Gas almacenado, inyección, extracción y capacidad, por país y por día | API REST con API key gratuita |
| [Open-Meteo](https://open-meteo.com/) | Temperatura diaria (media, mínima y máxima) | API REST, sin key |

- Países: Alemania (DE), Italia (IT), Francia (FR), Países Bajos (NL) y Austria (AT).
- Período: 01/01/2012 a 30/11/2026.
- Para el clima se toma una ciudad por país: Berlín, Milán, París, Ámsterdam y Viena.

Fuente de los datos de almacenamiento: GIE (Gas Infrastructure Europe), plataforma AGSI+. Datos de clima: Open-Meteo, bajo licencia CC BY 4.0.

## Pipeline

```
AGSI+ API ──┐
            ├─> ingest.py ──> data/raw (JSON)
Open-Meteo ─┘                    │
                                 v
                  transform.py (Polars + DuckDB) ──> data/processed (Parquet)
                                 │
                                 v
                  load.py (SQLAlchemy) ──> db/gas_storage.sqlite
                                 │
                                 v
                  train.py (Scikit-Learn) ──> reports/
```

1. Ingesta (`src/ingest.py`): descarga los datos de las dos APIs, con paginación, reintentos y manejo de errores. La API key se lee desde `.env`. Si los archivos ya existen no se vuelven a descargar.
2. Transformación (`src/transform.py`): Polars limpia los datos crudos (tipos, nulos, duplicados y huecos de fechas) y DuckDB une ambas fuentes y genera las features con funciones de ventana.
3. Persistencia (`src/load.py`): carga las tablas en SQLite usando modelos ORM de SQLAlchemy 2.0. La carga es idempotente y se hace en una sola transacción.
4. Modelado (`src/train.py`): lee los datos desde la base, entrena los modelos con `Pipeline` y `GridSearchCV` y exporta las métricas.

## Estructura del repositorio

```
├── config/
│   └── settings.py          # rutas y variables de entorno
├── src/
│   ├── ingest.py
│   ├── transform.py
│   ├── models.py            # esquema de la base (ORM)
│   ├── load.py
│   └── train.py
├── reports/                 # métricas, predicciones y gráfico
├── Trabajo_final_DSII_European_Gas_Storage.ipynb   # ejecución en Google Colab
├── run_pipeline.py          # ejecuta todo el pipeline
├── requirements.txt
└── .env.example
```

Las carpetas `data/` y `db/` se generan al ejecutar el pipeline y no se suben al repositorio.

## Instalación

Requiere Python 3.12 o superior (desarrollado y probado en Python 3.13, en Google Colab).

```bash
git clone https://github.com/lorenqueralt/european_gas_storage.git
cd european_gas_storage

python -m venv .venv
source .venv/bin/activate        # en Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

Configuración de la API key:

1. Registrarse en [agsi.gie.eu](https://agsi.gie.eu/) y generar una API key desde el perfil.
2. Copiar `.env.example` como `.env` y reemplazar `tu_api_key_aca` por la key.

## Uso

Pipeline completo:

```bash
python run_pipeline.py
```

O cada etapa por separado:

```bash
python -m src.ingest       # agregar --forzar para volver a descargar los datos
python -m src.transform
python -m src.load
python -m src.train
```

La ejecución completa tarda entre 10 y 15 minutos, la mayor parte en el entrenamiento.

También se puede correr en Google Colab con el notebook `Trabajo_final_DSII_European_Gas_Storage.ipynb`, guardando la API key en los Secrets de Colab con el nombre `AGSI_KEY`.

## Modelado

- Target: extracción neta diaria (GWh/d). Valores positivos son extracción y negativos, inyección.
- Split temporal: entrenamiento 2012-2024 y test 2025-2026. Validación cruzada con `TimeSeriesSplit`.
- Para evitar data leakage, el estado del almacenamiento (nivel de llenado, gas almacenado) se toma siempre del día anterior.
- Se comparan dos baselines (persistencia: hoy igual que ayer; estacional: promedio del mes) contra Ridge y Random Forest, en dos variantes: sin memoria (clima, calendario y estado del almacenamiento) y con memoria (agregando la extracción de días previos).
- El modelo final se elige por el MAE en validación cruzada.

## Resultados

Métricas en el período de test (MAE y RMSE en GWh/d):

| Modelo | MAE | RMSE | R² |
|---|---|---|---|
| Ridge con memoria (modelo final) | 104.0 | 172.3 | 0.933 |
| Random Forest con memoria | 99.5 | 163.7 | 0.940 |
| Baseline persistencia | 126.2 | 209.3 | 0.902 |
| Random Forest sin memoria | 195.1 | 273.4 | 0.832 |
| Baseline estacional | 234.7 | 355.1 | 0.717 |
| Ridge sin memoria | 236.9 | 338.6 | 0.743 |

El detalle completo (incluyendo métricas por país y de entrenamiento) está en `reports/metrics.json`.

![Real vs predicho en el período de test](reports/pred_vs_real.png)

Principales observaciones:

- El modelo final mejora alrededor de un 18% respecto de la persistencia. El Random Forest con memoria dio un poco mejor en test, pero se mantuvo el criterio de selección por validación cruzada.
- La extracción del día anterior es la variable más importante. Sin ella, ningún modelo supera a la persistencia, lo que indica que la extracción depende también de factores operativos y de mercado que no están en los datos.
- Sin memoria, la temperatura y los grados-día de calefacción son las variables con más peso.
- La mejora sobre la persistencia se da principalmente en Alemania, Francia e Italia. En Austria y Países Bajos el modelo casi no mejora.
- En Italia, los días con datos estimados por AGSI (estado E) tienen el doble de error que los confirmados. Entre enero y marzo de 2025 todos los datos son estimados y la serie tiene un comportamiento poco realista, por lo que parte del error proviene de la calidad del dato. Considerando solo los días con datos confirmados, el MAE del modelo final baja a 97.9 GWh/d.

## Limitaciones y mejoras futuras

- Se usa la temperatura observada del día en lugar de un pronóstico meteorológico.
- Se toma una sola ciudad por país para el clima.
- No se incluyen precios del gas ni otras variables de mercado.
- Al depender mucho del día anterior, el modelo no anticipa los cambios bruscos.
- La cobertura de los datos de AGSI varía levemente en el tiempo, porque algunos operadores no reportaban en ciertos períodos.

Como mejoras se podría usar un promedio de varias ciudades ponderado por consumo, incorporar precios de mercado y probar el modelo con pronósticos meteorológicos reales.
