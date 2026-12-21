"""Ejecuta el pipeline completo de punta a punta:
ingesta -> transformación -> persistencia -> modelado.

Uso:  python run_pipeline.py            (reutiliza los datos ya descargados)
      python run_pipeline.py --forzar   (vuelve a descargar los datos de las APIs)
"""
import logging
import sys
import time

from src import ingest, load, train, transform

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("pipeline")


def main() -> None:
    forzar = "--forzar" in sys.argv
    etapas = [
        ("Ingesta", lambda: ingest.main(forzar=forzar)),
        ("Transformación", transform.main),
        ("Persistencia", load.main),
        ("Modelado", train.main),
    ]
    inicio = time.time()
    for nombre, etapa in etapas:
        log.info("========== %s ==========", nombre)
        etapa()          # si una etapa falla, corta con sys.exit(1) y no corren las siguientes
    log.info("Pipeline completo en %.1f minutos", (time.time() - inicio) / 60)


if __name__ == "__main__":
    main()