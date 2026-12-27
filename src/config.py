from pathlib import Path
import os

from src.paths import processed_dir

try:
    from loguru import logger
except ImportError:
    import logging
    logger = logging.getLogger(__name__)
    logger.setLevel(logging.INFO)
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s'))
    logger.addHandler(handler)

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# === RUTAS DE ARCHIVOS ===
PROJECT_ROOT = Path(__file__).resolve().parents[1]  # src/config.py -> src/ -> PROJECT_ROOT

# Folder paths
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# Crear directorios si no existen
for directory in [DATA_DIR, MODELS_DIR, OUTPUTS_DIR, REPORTS_DIR, FIGURES_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# Rutas específicas
DATACUBE_PATH = os.getenv("DATACUBE_PATH", str(DATA_DIR / "IberFire.nc"))
# El modelo que sirve la API: la ConvLSTM entrenada con los datos corregidos (v3).
# `models/ignition_convlstm_v2.pth` es el de septiembre, anterior a corregir las fugas.
MODEL_SAVE_PATH = Path(os.getenv("IGNITION_MODEL_PATH",
                                 MODELS_DIR / "negv3" / "ignition_convlstm_v2_negv3.pth"))


def __getattr__(nombre):
    """`PROCESSED_DIR` y `STATS_PATH`, resueltos al USARLOS y no al importar.

    Eran dos constantes de modulo: `PROCESSED_DIR = processed_dir()`. Como
    `src/__init__.py` importa este fichero, y `processed_dir()` lanza si
    IBERFIRE_PROCESSED_DIR apunta a un volumen sin montar, con el disco
    externo desconectado no se podia importar NADA de `src` -- tampoco la
    API, que para las fechas posteriores al cubo no necesita ese disco.

    Con `__getattr__` de modulo (PEP 562) los dos nombres siguen existiendo
    para quien los pide (`config.PROCESSED_DIR`, `from src.config import
    STATS_PATH`) y siguen fallando igual de alto si el disco no esta, pero
    solo le fallan a quien de verdad los usa.
    """
    if nombre == "PROCESSED_DIR":
        return processed_dir()
    if nombre == "STATS_PATH":
        return processed_dir() / 'iberfire_normalization_stats.pkl'
    raise AttributeError(f"module {__name__!r} has no attribute {nombre!r}")

# API KEYS
ERA5_API_KEY = os.getenv("ERA5_API_KEY")

# Configurar tqdm con loguru si está instalado
try:
    from tqdm import tqdm
    if hasattr(logger, "remove"):
        logger.remove(0)
        logger.add(lambda msg: tqdm.write(msg, end=""), colorize=True)
except (ModuleNotFoundError, AttributeError):
    pass

# === PARÁMETROS DEL MODELO ===
MODEL_CONFIG = {
    'window_size': 64,
    'temporal_context': 3,
    'hidden_dim': 256,
    'spatial_features_dim': 512
}

# === PARÁMETROS DE ENTRENAMIENTO ===
TRAINING_CONFIG = {
    'batch_size': 4,
    'epochs': 30,
    'learning_rate': 0.001,
    'weight_decay': 0.01,
    'device': 'mps',  # 'mps', 'cuda', o 'cpu'
    'num_workers': 4,
    'pin_memory': True,
    'persistent_workers': True
}

# === PARÁMETROS DEL DATASET ===
DATASET_CONFIG = {
    'start_year': 2020,
    'end_year': 2024,
    'window_size': MODEL_CONFIG['window_size'],
    'temporal_context': MODEL_CONFIG['temporal_context'],
    'normalize': True,
    'test_size': 0.2,
    'random_state': 42
}

# === CONFIGURACIÓN DE VISUALIZACIÓN ===
VIZ_CONFIG = {
    'figure_size': (12, 10),
    'dpi': 300,
    'show_plots': True,
    'save_plots': True
}

# === CONFIGURACIÓN DE LOGGING ===
LOGGING_CONFIG = {
    'level': 'INFO',
    'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
}

# === MENSAJES Y EMOJIS ===
MESSAGES = {
    'loading_data': "🔥 Cargando datos...",
    'training_start': "🚀 Iniciando entrenamiento...",
    'training_complete': "✅ Entrenamiento completado",
    'model_saved': "💾 Modelo guardado",
    'prediction_start': "🎯 Haciendo predicción...",
    'map_generated': "🗺️ Mapa generado"
}