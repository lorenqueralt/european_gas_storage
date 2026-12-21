"""Transformacion: limpia los datos crudos con Polars y construye la tabla de
features con DuckDB.

Uso:  python -m src.transform
Entrada:  data/raw/agsi/*.json, data/raw/clima/*.json
Salida:   data/processed/almacenamiento.parquet
          data/processed/clima.parquet
          data/processed/features.parquet
"""
import json
import logging
import sys

import duckdb
import polars as pl

from config import settings

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("transform")

# Columnas de AGSI que se conservan: nombre original -> nombre en el proyecto
COLUMNAS_AGSI = {
    "gasInStorage": "gas_almacenado_twh",
    "workingGasVolume": "capacidad_twh",
    "full": "llenado_pct",
    "injection": "inyeccion_gwh",
    "withdrawal": "extraccion_gwh",
    "netWithdrawal": "extraccion_neta_gwh",
}
TEMP_BASE_HDD = 18.0  # °C, temperatura base para grados-día de calefacción


def reportar_calidad(df: pl.DataFrame, nombre: str) -> None:
    """Loguea filas, rango de fechas, nulos, duplicados y huecos de fechas."""
    for pais in df["pais"].unique().sort():
        sub = df.filter(pl.col("pais") == pais)
        desde, hasta = sub["fecha"].min(), sub["fecha"].max()
        esperados = (hasta - desde).days + 1
        duplicados = sub.height - sub.unique(subset=["fecha"]).height
        log.info("%s %s: %d filas | %s a %s | días faltantes: %d | duplicados: %d",
                 nombre, pais, sub.height, desde, hasta,
                 esperados - sub["fecha"].n_unique(), duplicados)
    nulos = {k: v for k, v in df.null_count().row(0, named=True).items() if v > 0}
    log.info("%s - nulos por columna: %s", nombre, nulos or "ninguno")


def limpiar_agsi(pais: str) -> pl.DataFrame:
    ruta = settings.DATA_RAW / "agsi" / f"{pais}.json"
    registros = json.loads(ruta.read_text(encoding="utf-8"))

    # Solo los campos necesarios; todo entra como texto y se castea después
    campos = ["gasDayStart", "status", *COLUMNAS_AGSI]
    filas = [{c: r.get(c) for c in campos} for r in registros]
    df = pl.DataFrame(filas, schema={c: pl.Utf8 for c in campos})

    return (
        df.rename({**COLUMNAS_AGSI, "gasDayStart": "fecha", "status": "estado"})
        .with_columns(
            pl.col("fecha").str.to_date("%Y-%m-%d"),
            # strict=False: lo que no es número ('-', vacío) pasa a null
            *[pl.col(c).cast(pl.Float64, strict=False) for c in COLUMNAS_AGSI.values()],
            pl.lit(pais).alias("pais"),
        )
        .unique(subset=["fecha"], keep="last")
        .sort("fecha")
    )


def limpiar_clima(pais: str) -> pl.DataFrame:
    ruta = settings.DATA_RAW / "clima" / f"{pais}.json"
    diario = json.loads(ruta.read_text(encoding="utf-8"))
    return pl.DataFrame({
        "fecha": diario["time"],
        "temp_media": diario["temperature_2m_mean"],
        "temp_min": diario["temperature_2m_min"],
        "temp_max": diario["temperature_2m_max"],
    }).with_columns(
        pl.col("fecha").str.to_date("%Y-%m-%d"),
        pl.col("temp_media", "temp_min", "temp_max").cast(pl.Float64),
        pl.lit(pais).alias("pais"),
    )


SQL_FEATURES = """
COPY (
    WITH base AS (
        SELECT a.pais, a.fecha, a.estado,
               a.extraccion_neta_gwh, a.llenado_pct, a.gas_almacenado_twh, a.capacidad_twh,
               c.temp_media, c.temp_min, c.temp_max,
               GREATEST({base_hdd} - c.temp_media, 0) AS hdd
        FROM read_parquet('{almacenamiento}') a
        LEFT JOIN read_parquet('{clima}') c USING (pais, fecha)
    ),
    features AS (
        SELECT
            pais, fecha, estado,
            extraccion_neta_gwh AS target,

            -- Clima del día (aproximación del pronóstico) y de los días previos
            temp_media, temp_min, temp_max, hdd,
            LAG(hdd, 1) OVER (PARTITION BY pais ORDER BY fecha) AS hdd_lag1,
            AVG(hdd) OVER (PARTITION BY pais ORDER BY fecha
                           ROWS BETWEEN 3 PRECEDING AND 1 PRECEDING) AS hdd_media_3d_previos,

            -- Calendario
            EXTRACT(month FROM fecha) AS mes,
            EXTRACT(isodow FROM fecha) AS dia_semana,           -- 1 = lunes ... 7 = domingo
            CASE WHEN EXTRACT(isodow FROM fecha) >= 6 THEN 1 ELSE 0 END AS fin_de_semana,

            -- Estado del almacenamiento al cierre del día anterior (evita leakage)
            LAG(llenado_pct, 1) OVER (PARTITION BY pais ORDER BY fecha) AS llenado_pct_lag1,
            LAG(gas_almacenado_twh, 1) OVER (PARTITION BY pais ORDER BY fecha) AS gas_almacenado_lag1,
            LAG(capacidad_twh, 1) OVER (PARTITION BY pais ORDER BY fecha) AS capacidad_lag1,

            -- Rezagos del target (solo para el modelo "con memoria")
            LAG(extraccion_neta_gwh, 1) OVER (PARTITION BY pais ORDER BY fecha) AS target_lag1,
            LAG(extraccion_neta_gwh, 7) OVER (PARTITION BY pais ORDER BY fecha) AS target_lag7,
            AVG(extraccion_neta_gwh) OVER (PARTITION BY pais ORDER BY fecha
                           ROWS BETWEEN 7 PRECEDING AND 1 PRECEDING) AS target_media_7d_previos
        FROM base
    )
    SELECT * FROM features
    WHERE target IS NOT NULL
      AND temp_media IS NOT NULL
      AND target_lag7 IS NOT NULL      -- descarta los primeros días de cada país
    ORDER BY pais, fecha
) TO '{salida}' (FORMAT parquet)
"""


def main() -> None:
    settings.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    ruta_alm = settings.DATA_PROCESSED / "almacenamiento.parquet"
    ruta_clima = settings.DATA_PROCESSED / "clima.parquet"
    ruta_feat = settings.DATA_PROCESSED / "features.parquet"

    try:
        almacenamiento = pl.concat([limpiar_agsi(p) for p in settings.COUNTRIES])
        clima = pl.concat([limpiar_clima(p) for p in settings.COUNTRIES])
    except FileNotFoundError as e:
        log.error("No se encontró %s. Correr primero: python -m src.ingest", e.filename)
        sys.exit(1)

    reportar_calidad(almacenamiento, "AGSI")
    reportar_calidad(clima, "Clima")
    estados = dict(almacenamiento["estado"].value_counts().iter_rows())
    log.info("AGSI - valores de 'estado': %s", estados)

    almacenamiento.write_parquet(ruta_alm)
    clima.write_parquet(ruta_clima)
    log.info("Parquet limpios guardados en %s", settings.DATA_PROCESSED.relative_to(settings.ROOT))

    sql = SQL_FEATURES.format(base_hdd=TEMP_BASE_HDD, almacenamiento=ruta_alm.as_posix(),
                              clima=ruta_clima.as_posix(), salida=ruta_feat.as_posix())
    with duckdb.connect() as con:
        con.execute(sql)
        n, desde, hasta = con.execute(
            f"SELECT COUNT(*), MIN(fecha), MAX(fecha) FROM read_parquet('{ruta_feat.as_posix()}')"
        ).fetchone()
    log.info("Tabla de features: %d filas (%s a %s) -> %s", n, desde, hasta,
             ruta_feat.relative_to(settings.ROOT))


if __name__ == "__main__":
    main()