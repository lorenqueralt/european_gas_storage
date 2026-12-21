"""Configuración central del proyecto: rutas y variables de entorno."""
import os
from pathlib import Path

from dotenv import load_dotenv

# Raíz del repo calculada desde la ubicación de este archivo:
# funciona igual en Colab, en Linux o en Windows (sin rutas absolutas).
ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

AGSI_API_KEY = os.getenv("AGSI_API_KEY")
AGSI_BASE_URL = os.getenv("AGSI_BASE_URL", "https://agsi.gie.eu/api")
OPENMETEO_BASE_URL = os.getenv("OPENMETEO_BASE_URL", "https://archive-api.open-meteo.com/v1/archive")

COUNTRIES = [c.strip() for c in os.getenv("COUNTRIES", "DE,IT,FR,NL,AT").split(",")]
DATE_FROM = os.getenv("DATE_FROM", "2012-01-01")
DATE_TO = os.getenv("DATE_TO", "2026-11-30")

DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
DB_PATH = ROOT / os.getenv("DB_PATH", "db/gas_storage.sqlite")
REPORTS = ROOT / "reports"

# Ciudad representativa por país para el clima: (nombre, latitud, longitud).
# Simplificación documentada en el README: una ciudad no representa todo un país.
CIUDADES = {
    "DE": ("Berlín", 52.52, 13.41),
    "IT": ("Milán", 45.46, 9.19),
    "FR": ("París", 48.86, 2.35),
    "NL": ("Ámsterdam", 52.37, 4.90),
    "AT": ("Viena", 48.21, 16.37),
}

# Modelado
TEST_DESDE = os.getenv("TEST_DESDE", "2025-01-01")   # train: antes de esta fecha; test: desde esta fecha
RANDOM_STATE = 42