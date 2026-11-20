"""
Resolución de directorios de datos.

Sin dependencias de otros módulos del proyecto, para que lo pueda importar
cualquiera (config, datasets, API) sin riesgo de ciclo de imports.
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PROCESSED_DIR_ENV = "IBERFIRE_PROCESSED_DIR"

# Carga .env aqui y no solo en config.py. Un proceso lanzado en background que no
# heredara la variable exportada resolvia al disco interno, que tiene 2,6 GB libres
# frente a los 35-90 GB que ocupan los parches. Paso de verdad: una ejecucion de
# compute_ignition_stats escribio en el disco equivocado. dotenv es una dependencia
# externa, no un modulo del proyecto, asi que no rompe la regla de cero imports
# internos de este archivo. [R26]
_ENV_FILE = PROJECT_ROOT / ".env"
try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - depende del entorno
    if _ENV_FILE.exists():
        # Arreglar un fallo silencioso con otro fallo silencioso no vale. Si hay un
        # .env que declara donde viven 40 GB de datos y no se puede leer, el proceso
        # tiene que pararse, no seguir con el destino equivocado. [R28]
        raise RuntimeError(
            f"Existe {_ENV_FILE} pero python-dotenv no esta instalado, asi que su "
            "configuracion no se esta aplicando. Instala python-dotenv o exporta "
            f"{PROCESSED_DIR_ENV} y DATACUBE_PATH a mano."
        )
else:
    load_dotenv(_ENV_FILE)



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


LOCAL_DIR_ENV = "IBERFIRE_LOCAL_DIR"


def local_dir() -> Path:
    """Datos pequenyos que la API necesita SIN el disco externo. Siempre interno.

    Es lo contrario de `processed_dir()`: aquel puede irse a otro volumen
    porque guarda decenas de GB; este guarda megas y existe justo para no
    depender de ese volumen. Aqui viven la copia de `ignition_stats.json` y
    el recorte diario de satelite y FWI (ver src/ingesta/recorte.py).

    Por defecto `data/local` dentro del repo, que esta en .gitignore. Se puede
    mover con IBERFIRE_LOCAL_DIR, por ejemplo para que un worktree y el arbol
    principal compartan el mismo recorte.
    """
    raw = os.getenv(LOCAL_DIR_ENV)
    path = Path(raw) if raw else PROJECT_ROOT / "data" / "local"
    path.mkdir(parents=True, exist_ok=True)
    return path


def require_free_space(gb: float, path: Path | None = None) -> None:
    """Falla si el volumen de `path` no tiene al menos `gb` gigabytes libres.

    La llaman los scripts que escriben mucho, antes de empezar. Descubrir que no
    cabe a las diez horas de precomputar parches es la peor forma de descubrirlo,
    y la variable de entorno se puede no heredar sin que nadie se de cuenta. [R26]
    """
    target = path if path is not None else processed_dir()
    free_gb = shutil.disk_usage(target).free / 1e9
    if free_gb < gb:
        raise RuntimeError(
            f"Se necesitan {gb:.0f} GB libres en {target} y solo hay {free_gb:.1f} GB. "
            f"Define {PROCESSED_DIR_ENV} apuntando a un volumen con espacio "
            "(o comprueba que el disco externo esta montado)."
        )
