"""Modelado: entrena y evalúa modelos de la extracción neta diaria de gas.

Uso:  python -m src.train
Entrada:  tabla 'features' de la base SQLite (generada por src.load)
Salida:   reports/metrics.json          métricas de todos los modelos
          reports/predicciones_test.csv  predicciones sobre el período de test
          reports/pred_vs_real.png       real vs predicho del modelo final, por país
"""
import json
import logging
import sys

import matplotlib
matplotlib.use("Agg")                      # genera imágenes sin pantalla (scripts, Colab)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sqlalchemy import create_engine, select

from config import settings
from src.models import Feature

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("train")

# ---------------------------------------------------------------- Features
CATEGORICAS = ["pais", "mes", "dia_semana"]
NUM_CLIMA_ESTADO = [
    "temp_media", "temp_min", "temp_max", "hdd", "hdd_lag1", "hdd_media_3d_previos",
    "llenado_pct_lag1", "gas_almacenado_lag1", "capacidad_lag1",
]
NUM_MEMORIA = ["target_lag1", "target_lag7", "target_media_7d_previos"]

VARIANTES = {
    "A_sin_memoria": NUM_CLIMA_ESTADO,                # ¿cuánto explican clima, calendario y estado?
    "B_con_memoria": NUM_CLIMA_ESTADO + NUM_MEMORIA,  # mejor pronóstico posible
}

# ---------------------------------------------------------------- Modelos y grillas
ESTIMADORES = {
    "ridge": (Ridge(), {"modelo__alpha": [0.1, 1, 10, 100]}),
    "random_forest": (
        RandomForestRegressor(n_estimators=100, random_state=settings.RANDOM_STATE, n_jobs=-1),
        {"modelo__max_depth": [8, 16, None], "modelo__min_samples_leaf": [10, 50]},
    ),
}


def leer_features() -> pd.DataFrame:
    """Lee la tabla de features desde la base SQLite (no desde archivos)."""
    if not settings.DB_PATH.exists():
        raise FileNotFoundError("No existe la base. Correr primero: python -m src.load")
    engine = create_engine(f"sqlite:///{settings.DB_PATH.as_posix()}")
    with engine.connect() as con:
        df = pd.read_sql(select(Feature), con)
    df["fecha"] = pd.to_datetime(df["fecha"])
    return df.sort_values(["fecha", "pais"]).reset_index(drop=True)   # orden temporal para TimeSeriesSplit


def metricas(y_real, y_pred) -> dict:
    return {
        "MAE": round(float(mean_absolute_error(y_real, y_pred)), 2),
        "RMSE": round(float(np.sqrt(mean_squared_error(y_real, y_pred))), 2),
        "R2": round(float(r2_score(y_real, y_pred)), 3),
    }


def metricas_por_pais(df: pd.DataFrame, col_pred: str) -> dict:
    return {pais: metricas(g["target"], g[col_pred]) for pais, g in df.groupby("pais")}


def crear_pipeline(numericas: list, estimador) -> Pipeline:
    """Preprocesamiento + modelo en un único objeto: se ajusta solo con train (sin leakage)."""
    preprocesamiento = ColumnTransformer([
        ("num", Pipeline([("imputar", SimpleImputer(strategy="median")),
                          ("escalar", StandardScaler())]), numericas),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAS),
    ])
    return Pipeline([("prepro", preprocesamiento), ("modelo", clone(estimador))])


def importancias(pipeline: Pipeline, top: int = 10) -> dict:
    """Importancia de variables (solo para modelos de árboles)."""
    modelo = pipeline.named_steps["modelo"]
    if not hasattr(modelo, "feature_importances_"):
        return {}
    nombres = pipeline.named_steps["prepro"].get_feature_names_out()
    serie = pd.Series(modelo.feature_importances_, index=nombres).sort_values(ascending=False)
    return {k: round(float(v), 4) for k, v in serie.head(top).items()}


def graficar(test: pd.DataFrame, col_pred: str, nombre: str, ruta) -> None:
    paises = sorted(test["pais"].unique())
    fig, ejes = plt.subplots(len(paises), 1, figsize=(12, 2.6 * len(paises)), sharex=True)
    for eje, pais in zip(ejes, paises):
        g = test[test["pais"] == pais]
        eje.plot(g["fecha"], g["target"], label="Real", linewidth=1)
        eje.plot(g["fecha"], g[col_pred], label="Predicho", linewidth=1, alpha=0.8)
        eje.axhline(0, color="grey", linewidth=0.5)
        eje.set_title(pais, loc="left")
        eje.set_ylabel("GWh/d")
    ejes[0].legend(loc="upper right")
    fig.suptitle(f"Extracción neta diaria – período de test – {nombre}\n(positivo: extracción, negativo: inyección)")
    fig.tight_layout()
    fig.savefig(ruta, dpi=120)
    plt.close(fig)


def main() -> None:
    try:
        df = leer_features()
    except FileNotFoundError as e:
        log.error(str(e))
        sys.exit(1)

    corte = pd.Timestamp(settings.TEST_DESDE)
    train = df[df["fecha"] < corte].reset_index(drop=True)
    test = df[df["fecha"] >= corte].reset_index(drop=True)
    log.info("Train: %d filas (%s a %s) | Test: %d filas (%s a %s)",
             len(train), train["fecha"].min().date(), train["fecha"].max().date(),
             len(test), test["fecha"].min().date(), test["fecha"].max().date())
    confirmados = test["estado"] == "C"     # para medir el error solo con datos confirmados

    resultados = {
        "configuracion": {
            "test_desde": settings.TEST_DESDE, "filas_train": len(train), "filas_test": len(test),
            "paises": sorted(df["pais"].unique().tolist()), "validacion": "TimeSeriesSplit(n_splits=5)",
            "metrica_seleccion": "MAE en validación cruzada", "filas_test_confirmadas": int(confirmados.sum()),
        },
        "modelos": {},
    }

    # ------------------------------------------------ Baselines
    test["pred_baseline_persistencia"] = test["target_lag1"]
    medias_train = train.groupby(["pais", "mes"])["target"].mean().rename("pred_baseline_estacional")
    test = test.join(medias_train, on=["pais", "mes"])
    for nombre in ["baseline_persistencia", "baseline_estacional"]:
        col = f"pred_{nombre}"
        resultados["modelos"][nombre] = {"test": metricas(test["target"], test[col]),
                "test_solo_confirmados": metricas(test.loc[confirmados, "target"], test.loc[confirmados, col]),
                "test_por_pais": metricas_por_pais(test, col)}
        log.info("%-28s | test MAE %8.1f", nombre, resultados["modelos"][nombre]["test"]["MAE"])

    # ------------------------------------------------ Modelos con GridSearchCV
    cv = TimeSeriesSplit(n_splits=5)
    entrenados = {}
    for variante, numericas in VARIANTES.items():
        columnas = numericas + CATEGORICAS
        for nombre_est, (estimador, grilla) in ESTIMADORES.items():
            nombre = f"{variante}__{nombre_est}"
            log.info("Entrenando %s ...", nombre)
            busqueda = GridSearchCV(crear_pipeline(numericas, estimador), grilla, cv=cv,
                                    scoring="neg_mean_absolute_error", n_jobs=1)
            busqueda.fit(train[columnas], train["target"])
            mejor = busqueda.best_estimator_
            entrenados[nombre] = mejor

            col = f"pred_{nombre}"
            test[col] = mejor.predict(test[columnas])
            resultados["modelos"][nombre] = {
                "mejores_parametros": busqueda.best_params_,
                "cv_MAE": round(float(-busqueda.best_score_), 2),
                "train": metricas(train["target"], mejor.predict(train[columnas])),
                "test": metricas(test["target"], test[col]),
                "test_solo_confirmados": metricas(test.loc[confirmados, "target"], test.loc[confirmados, col]),
                "test_por_pais": metricas_por_pais(test, col),
                "importancia_variables": importancias(mejor),
            }
            r = resultados["modelos"][nombre]
            log.info("%-28s | CV MAE %8.1f | train MAE %8.1f | test MAE %8.1f | test R2 %.3f",
                     nombre, r["cv_MAE"], r["train"]["MAE"], r["test"]["MAE"], r["test"]["R2"])

    # ------------------------------------------------ Modelo final: menor MAE en CV (no en test)
    final = min(entrenados, key=lambda n: resultados["modelos"][n]["cv_MAE"])
    resultados["modelo_final"] = final
    log.info("Modelo final (elegido por CV): %s", final)

    # ------------------------------------------------ Exportación
    settings.REPORTS.mkdir(parents=True, exist_ok=True)
    with open(settings.REPORTS / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(resultados, f, ensure_ascii=False, indent=2, default=str)
    columnas_pred = [c for c in test.columns if c.startswith("pred_")]
    test[["fecha", "pais", "target", *columnas_pred]].to_csv(
        settings.REPORTS / "predicciones_test.csv", index=False)
    graficar(test, f"pred_{final}", final, settings.REPORTS / "pred_vs_real.png")
    log.info("Reportes guardados en %s", settings.REPORTS.relative_to(settings.ROOT))


if __name__ == "__main__":
    main()
