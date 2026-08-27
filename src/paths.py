"""
Resolución de directorios de datos.

Sin dependencias de otros módulos del proyecto, para que lo pueda importar
cualquiera (config, datasets, API) sin riesgo de ciclo de imports.
"""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PROCESSED_DIR_ENV = "IBERFIRE_PROCESSED_DIR"


def processed_dir() -> Path:
    """Directorio de datos derivados: parches .pt, estadísticas, parquets.

    Por defecto `data/processed` dentro del repo. Los parches de ignición ocupan
    decenas de GB (1,77 MB cada uno, decenas de miles), así que puede dirigirse a
    otro volumen con IBERFIRE_PROCESSED_DIR.

    Si la variable apunta a un volumen que no está montado se lanza excepción en
    vez de crear el directorio en el disco equivocado: escribir 40 GB en el sitio
    equivocado se descubre cuando ya es tarde.
    """
    raw = os.getenv(PROCESSED_DIR_ENV)
    if not raw:
        path = PROJECT_ROOT / "data" / "processed"
        path.mkdir(parents=True, exist_ok=True)
        return path

    path = Path(raw)
    if not path.parent.exists():
        raise RuntimeError(
            f"{PROCESSED_DIR_ENV} apunta a {path}, pero su directorio padre "
            f"{path.parent} no existe. Si es un disco externo, comprueba que "
            "está montado antes de lanzar el pipeline."
        )
    path.mkdir(parents=True, exist_ok=True)
    return path
