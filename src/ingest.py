"""Ingesta: descarga datos crudos de AGSI+ (almacenamiento de gas) y de
Open-Meteo (clima) y los guarda sin modificar en data/raw/.

Uso:  python -m src.ingest            (omite lo ya descargado)
      python -m src.ingest --forzar   (vuelve a descargar todo)
"""
import json
import logging
import sys
import time

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from config import settings

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("ingest")

TIMEOUT = 30                 # segundos por request
TAMANO_PAGINA = 300          # registros por página en AGSI
PAUSA_ENTRE_PAGINAS = 1.0    # cortesía con la API (segundos)


def crear_sesion() -> requests.Session:
    """Sesión HTTP con reintentos automáticos ante errores transitorios."""
    reintentos = Retry(
        total=5,
        backoff_factor=2,                          # espera 2, 4, 8, 16... segundos
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
    )
    sesion = requests.Session()
    sesion.mount("https://", HTTPAdapter(max_retries=reintentos))
    return sesion


def guardar_json(datos, ruta) -> None:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    with open(ruta, "w", encoding="utf-8") as f:
        json.dump(datos, f, ensure_ascii=False)
      n = len(datos["time"]) if isinstance(datos, dict) else len(datos)
    log.info("Guardado %s (%d registros)", ruta.relative_to(settings.ROOT), n)


def descargar_agsi(sesion, pais: str) -> list:
    """Descarga todas las páginas de AGSI+ para un país."""
    registros, pagina = [], 1
    while True:
        resp = sesion.get(
            settings.AGSI_BASE_URL,
            headers={"x-key": settings.AGSI_API_KEY},   # la key va en el header, nunca en la URL
            params={"country": pais, "from": settings.DATE_FROM, "to": settings.DATE_TO,
                    "page": pagina, "size": TAMANO_PAGINA},
            timeout=TIMEOUT,
        )
        if not resp.ok:
            raise ValueError(f"AGSI {pais} página {pagina}: HTTP {resp.status_code} - {resp.text[:200]}")
        cuerpo = resp.json()
        if "data" not in cuerpo:                         # validar la estructura, no solo el HTTP
            raise ValueError(f"AGSI {pais}: respuesta sin 'data': {str(cuerpo)[:200]}")

        registros.extend(cuerpo["data"])
        ultima = int(cuerpo.get("last_page") or 1)
        log.info("AGSI %s: página %d/%d", pais, pagina, ultima)
        if pagina >= ultima:
            return registros
        pagina += 1
        time.sleep(PAUSA_ENTRE_PAGINAS)


def descargar_clima(sesion, pais: str) -> dict:
    """Descarga la serie diaria de temperatura de la ciudad representativa del país."""
    ciudad, lat, lon = settings.CIUDADES[pais]
    resp = sesion.get(
        settings.OPENMETEO_BASE_URL,
        params={"latitude": lat, "longitude": lon,
                "start_date": settings.DATE_FROM, "end_date": settings.DATE_TO,
                "daily": "temperature_2m_mean,temperature_2m_min,temperature_2m_max",
                "timezone": "auto"},
        timeout=TIMEOUT,
    )
    if not resp.ok:
        raise ValueError(f"Open-Meteo {pais} ({ciudad}): HTTP {resp.status_code} - {resp.text[:200]}")
    cuerpo = resp.json()
    if "daily" not in cuerpo:
        raise ValueError(f"Open-Meteo {pais}: respuesta sin 'daily': {str(cuerpo)[:200]}")
    log.info("Clima %s (%s): %d días", pais, ciudad, len(cuerpo["daily"]["time"]))
    return cuerpo["daily"]


def main(forzar: bool = False) -> None:
    if not settings.AGSI_API_KEY:
        log.error("Falta AGSI_API_KEY en el archivo .env (ver .env.example).")
        sys.exit(1)

    sesion = crear_sesion()
    fallidos = []
    for pais in settings.COUNTRIES:
        tareas = [
            (settings.DATA_RAW / "agsi" / f"{pais}.json", descargar_agsi),
            (settings.DATA_RAW / "clima" / f"{pais}.json", descargar_clima),
        ]
        for ruta, descargar in tareas:
            if ruta.exists() and not forzar:
                log.info("Ya existe %s, se omite (usar --forzar para rehacer)", ruta.name)
                continue
            try:
                guardar_json(descargar(sesion, pais), ruta)
            except (requests.RequestException, ValueError) as e:
                log.error("Falló %s: %s", ruta.relative_to(settings.ROOT), e)
                fallidos.append(str(ruta.relative_to(settings.ROOT)))

    if fallidos:
        log.error("Ingesta incompleta. Fallaron: %s", ", ".join(fallidos))
        sys.exit(1)
    log.info("Ingesta completa.")


if __name__ == "__main__":
    main(forzar="--forzar" in sys.argv)
