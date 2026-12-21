"""Persistencia: carga los Parquet procesados en SQLite usando SQLAlchemy 2.0.

Uso:  python -m src.load
Entrada:  data/processed/*.parquet
Salida:   base SQLite definida en DB_PATH (.env)
"""
import logging
import sys

import polars as pl
from sqlalchemy import create_engine, delete, func, insert, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from config import settings
from src.models import Almacenamiento, Base, Clima, Feature

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("load")

# Archivo de origen -> modelo ORM de destino
TABLAS = [
    ("almacenamiento.parquet", Almacenamiento),
    ("clima.parquet", Clima),
    ("features.parquet", Feature),
]


def cargar_tabla(session: Session, archivo: str, modelo) -> int:
    ruta = settings.DATA_PROCESSED / archivo
    if not ruta.exists():
        raise FileNotFoundError(f"No existe {ruta.relative_to(settings.ROOT)}. Correr primero: python -m src.transform")

    df = pl.read_parquet(ruta)
    columnas = list(modelo.__table__.columns.keys())
    faltantes = set(columnas) - set(df.columns)
    if faltantes:                                   # el Parquet no coincide con el esquema
        raise ValueError(f"{archivo}: faltan columnas {faltantes}")

    filas = df.select(columnas).to_dicts()
    session.execute(delete(modelo))                 # recarga completa: idempotente
    session.execute(insert(modelo), filas)
    return len(filas)


def main() -> None:
    settings.DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(f"sqlite:///{settings.DB_PATH.as_posix()}")
    Base.metadata.create_all(engine)                # crea las tablas si no existen

    try:
        # Una sola transacción: o se cargan las tres tablas, o ninguna
        with Session(engine) as session, session.begin():
            for archivo, modelo in TABLAS:
                n = cargar_tabla(session, archivo, modelo)
                log.info("Cargadas %d filas en '%s'", n, modelo.__tablename__)
    except (FileNotFoundError, ValueError, SQLAlchemyError) as e:
        log.error("Carga abortada (no se modificó la base): %s", e)
        sys.exit(1)

    # Verificación: contar lo que quedó efectivamente en la base
    with engine.connect() as con:
        for _, modelo in TABLAS:
            n = con.execute(select(func.count()).select_from(modelo)).scalar_one()
            log.info("Verificación '%s': %d filas en la base", modelo.__tablename__, n)
    log.info("Base lista en %s", settings.DB_PATH.relative_to(settings.ROOT))


if __name__ == "__main__":
    main()