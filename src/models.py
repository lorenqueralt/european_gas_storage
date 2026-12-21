"""Modelos ORM (SQLAlchemy 2.0): definen el esquema de la base SQLite."""
from datetime import date

from sqlalchemy import Date, String
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class Almacenamiento(Base):
    """Almacenamiento diario de gas por país (AGSI+), ya limpio."""
    __tablename__ = "almacenamiento_diario"

    pais: Mapped[str] = mapped_column(String(2), primary_key=True)
    fecha: Mapped[date] = mapped_column(Date, primary_key=True)
    estado: Mapped[str | None] = mapped_column(String(1))
    gas_almacenado_twh: Mapped[float | None]
    capacidad_twh: Mapped[float | None]
    llenado_pct: Mapped[float | None]
    inyeccion_gwh: Mapped[float | None]
    extraccion_gwh: Mapped[float | None]
    extraccion_neta_gwh: Mapped[float | None]


class Clima(Base):
    """Temperatura diaria de la ciudad representativa de cada país (Open-Meteo)."""
    __tablename__ = "clima_diario"

    pais: Mapped[str] = mapped_column(String(2), primary_key=True)
    fecha: Mapped[date] = mapped_column(Date, primary_key=True)
    temp_media: Mapped[float | None]
    temp_min: Mapped[float | None]
    temp_max: Mapped[float | None]


class Feature(Base):
    """Tabla analítica para el modelo: una fila por país y día."""
    __tablename__ = "features"

    pais: Mapped[str] = mapped_column(String(2), primary_key=True)
    fecha: Mapped[date] = mapped_column(Date, primary_key=True)
    estado: Mapped[str | None] = mapped_column(String(1))
    target: Mapped[float]                         # extracción neta del día (GWh/d)
    temp_media: Mapped[float | None]
    temp_min: Mapped[float | None]
    temp_max: Mapped[float | None]
    hdd: Mapped[float | None]
    hdd_lag1: Mapped[float | None]
    hdd_media_3d_previos: Mapped[float | None]
    mes: Mapped[int]
    dia_semana: Mapped[int]
    fin_de_semana: Mapped[int]
    llenado_pct_lag1: Mapped[float | None]
    gas_almacenado_lag1: Mapped[float | None]
    capacidad_lag1: Mapped[float | None]
    target_lag1: Mapped[float | None]
    target_lag7: Mapped[float | None]
    target_media_7d_previos: Mapped[float | None]