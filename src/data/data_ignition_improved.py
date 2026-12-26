import json
import os
import torch
from torch.utils.data import Dataset, get_worker_info
import sys
import time
import json
import numpy as np
import pandas as pd
from scipy.ndimage import binary_dilation
from tqdm import tqdm
from pathlib import Path

from src.features import (
    IGNITION_FEATURES as DEFAULT_FEATURE_VARS,
    CALENDAR_FEATURES as VIRTUAL_TIME_VARS,
    CLC_ACTUAL,
    IGNITION_CHANNELS,
    RELLENO_ACTUAL,
    RETARDO_VEGETACION,
    REGISTRY,
    Transform,
    apply_transform,
    nan_fill_values,
    channel_names,
    retardo_dias,
    variable_clc,
)
from src.data.parche_comprimido import comprimir, descomprimir
from src.paths import esperar_soporte, processed_dir


class SoporteDegradado(RuntimeError):
    """El medio de almacenamiento falla mas de lo tolerable.

    Tiene clase propia porque el bucle mensual de scripts/precompute_data.py
    envuelve todo el mes en un `except Exception` que imprime y continua. Un
    RuntimeError generico se perdia ahi: el mes se saltaba en silencio y la
    generacion seguia como si nada. Con un tipo propio, el handler puede
    re-lanzarlo explicitamente.
    """


def contrato_actual() -> dict:
    """Con que relleno, inventario CLC, retardo de vegetacion y exclusion de
    fuego activo genera parches el codigo de hoy."""
    return {"relleno": RELLENO_ACTUAL, "clc": CLC_ACTUAL,
            "retardo_vegetacion": RETARDO_VEGETACION,
            "radio_fuego_activo": IgnitionDataset.RADIO_FUEGO_ACTIVO}


def contrato_de_parches(patches_dir) -> dict:
    """Con que relleno, inventario CLC y retardo de vegetacion se generaron los
    parches de `patches_dir`.

    Lo escribe scripts/precompute_data.py en estado.json. Un estado.json sin las
    claves es anterior a ellas (FULL, el v2): relleno "cero", CLC_2018 fijo,
    vegetacion del mismo dia y sin excluir las celdas junto a un fuego activo. Sin estado.json (directorios de prueba) se asume
    el codigo de hoy.
    """
    estado = Path(patches_dir) / "estado.json"
    if not estado.exists():
        return contrato_actual()
    est = json.loads(estado.read_text())
    return {"relleno": est.get("relleno", "cero"), "clc": est.get("clc", "2018"),
            "retardo_vegetacion": int(est.get("retardo_vegetacion", 0)),
            "radio_fuego_activo": int(est.get("radio_fuego_activo", 0))}


# Ruta canónica de las estadísticas pre-computadas (mean/std por canal).
# Se generan con scripts/compute_ignition_stats.py a partir del datacube.
DEFAULT_STATS_PATH = processed_dir() / "ignition_stats.json"


def load_default_stats(stats_path=None):
    """
    Carga el dict {var: {mean, std}} desde JSON.
    Si no existe, devuelve dict vacío (el caller decide el fallback).
    Genera con: python scripts/compute_ignition_stats.py
    """
    path = Path(stats_path) if stats_path is not None else DEFAULT_STATS_PATH
    if not path.exists():
        return {}
    with open(path, "r") as f:
        return json.load(f)


IGNITION_STATS_HINT = "python scripts/compute_ignition_stats.py --end-year 2020"


def channel_stats_lists(feature_vars, stats, regen_hint=IGNITION_STATS_HINT):
    """Listas (means, stds) por CANAL, en el orden de channel_names().

    Antes se iteraba sobre feature_vars (34 nombres) para construir un tensor de
    36 canales: las dos direcciones de viento se expanden a (sin, cos) y se
    quedaban sin estadisticas propias, desalineando todos los canales
    posteriores. Y las variables sin stats se rellenaban con mean=0, std=1
    avisando solo por print: con popdens (hasta 29768) eso mete un canal tres
    ordenes de magnitud por encima del resto, que domina la primera convolucion
    sin que nada falle. Ahora falla ruidosamente. [F-08, V-08]
    """
    names = channel_names(feature_vars)
    missing = [n for n in names if n not in stats]
    if missing:
        raise KeyError(
            f"Faltan estadisticas de normalizacion para {len(missing)} canales: "
            f"{missing}. Regenera con: {regen_hint}"
        )

    means, stds = [], []
    for n in names:
        s = stats[n]
        std_val = float(s["std"])
        if std_val <= 0.0:
            raise ValueError(f"std no positiva para el canal {n}: {std_val}")
        means.append(float(s["mean"]))
        stds.append(std_val)
    return means, stds


def build_normalization_tensors(feature_vars, stats, include_fire_state=False, device=None):
    """
    Construye tensores (1, 1, C, 1, 1) de mean/std listos para normalizar un batch
    (B, T, C, H, W). C cuenta canales, no variables. Para ignicion
    include_fire_state=False por defecto (no se anade canal extra).
    Lanza KeyError si falta la estadistica de algun canal.
    """
    means, stds = channel_stats_lists(feature_vars, stats)
    if include_fire_state:
        means.append(0.0)   # el canal de fire_state no se normaliza
        stds.append(1.0)
    mean_t = torch.tensor(means, dtype=torch.float32).view(1, 1, -1, 1, 1)
    std_t = torch.tensor(stds, dtype=torch.float32).view(1, 1, -1, 1, 1)
    if device is not None:
        mean_t = mean_t.to(device)
        std_t = std_t.to(device)
    return mean_t, std_t


def build_channel_stats_arrays(feature_vars, stats):
    """Arrays (C,) de mean, std y relleno por canal.

    Conversor unico entre el JSON por canal (`{canal: {mean, std}}`, que es como
    lo guarda compute_ignition_stats.py) y el formato que consumen los datasets.
    Todos los scripts pasan por aqui, asi que anyadir el vector de relleno en
    este punto lo hace llegar a todos sin que ninguno tenga que saber como se
    calcula.

    `fill` sale de nan_fill_values: 0.0 para casi todo, y la media del canal
    para los marcados nan_neutral. Sin el, PrecomputedIgnitionDataset rellenaba
    los huecos de LAI con 0.0 crudo, que significa 'suelo sin una hoja'. [R59]
    """
    means, stds = channel_stats_lists(feature_vars, stats)
    return {
        'mean': torch.tensor(means, dtype=torch.float32),
        'std': torch.tensor(stds, dtype=torch.float32),
        'fill': torch.tensor(nan_fill_values(channel_names(feature_vars), stats),
                             dtype=torch.float32),
    }


DEFAULT_FIRE_VAR = "is_fire_firms"
"""Etiqueta de ignicion por defecto: anomalias termicas FIRMS.

Sustituye a `is_fire` del datacubo, que no es la misma variable a lo largo del
periodo: cambia de fuente en 2015 (la persistencia salta de ~0% a 31-71%) y en
2020 (el marcado por hectarea quemada se triplica). Medido contra las hectareas
de EFFIS, la misma celda quemada permanece marcada 2-3 dias antes de 2015 y
8-9,5 dias despues de 2020. Con FIRMS el 87% de los positivos son arranques
reales, frente al 40% de is_fire. [R49]
"""

def ventana_del_parche(c: int, n: int, patch: int = 64) -> int:
    """Indice de inicio de la ventana que IgnitionDataset recorta alrededor de `c`.

    Reproduce exactamente el desplazamiento de `__getitem__`: cuando el centro
    esta a menos de patch/2 de un borde, la ventana se mueve para seguir midiendo
    `patch` pixeles, y el pixel etiquetado deja de estar en el centro. Se necesita
    fuera del dataset para que la cabeza del modelo sepa donde mirar.
    """
    s, e = max(0, c - patch // 2), min(n, c + patch // 2)
    if e - s < patch:
        if s == 0:
            e = min(n, patch)
        if e == n:
            s = max(0, n - patch)
    return s


def offset_en_parche(cy: int, cx: int, alto: int, ancho: int,
                     patch: int = 64) -> tuple[int, int]:
    """Posicion (fila, columna) del pixel etiquetado DENTRO del parche."""
    return (cy - ventana_del_parche(cy, alto, patch),
            cx - ventana_del_parche(cx, ancho, patch))


class IgnitionDataset(Dataset):
    """
    Dataset para predicción de ignición (clasificación binaria) basado en PARCHES.
    Extrae recortes espaciales (ej. 128x128) alrededor de puntos de interés.
    
    Entrada:
      - x_seq: [T, C, H_patch, W_patch]
    Salida:
      - y: [1] (0=no fuego, 1=fuego en el centro del parche en t+1)
    """
    # Umbrales de física de ignición. Se aplican POR IGUAL a positivos y
    # negativos: filtrar solo los positivos introducía un sesgo de selección
    # condicionado a la etiqueta (la clase positiva vivía dentro de la región
    # del filtro y la negativa no), lo que hacía trivialmente separables
    # ambas clases con las mismas variables de entrada. [F-02]
    PHYSICS_RULES = (("FWI", "ge", 1.0), ("SWI_001", "le", 80.0), ("RH_min", "le", 90.0))

    # Ignicion es un fuego que EMPIEZA lejos de cualquier fuego activo. Una
    # celda que arde en t+1 a menos de RADIO_FUEGO_ACTIVO celdas (~2 km) de una
    # que ya ardia en t es el incendio de al lado que avanza: propagacion. Con
    # FIRMS era el 24 % de los "fuegos nuevos" (14 % en 2013, 36 % en 2022, 26 %
    # en 2023), y la LST de t ya enseñaba el fuego vecino. Se excluyen de los
    # positivos Y de los negativos, para que las dos clases vivan en el mismo
    # dominio (celdas sin fuego activo cerca). Decidido por Erick el 03-12.
    RADIO_FUEGO_ACTIVO = 2

    def __init__(self, datacube, time_indices, temporal_context=3, mode="convlstm",
                 feature_vars=None, patch_size=64, samples_per_epoch=1000,
                 balance_ratio=2.0, spatial_mask=None, max_fires_per_day=10,
                 apply_physics_filter=True, fire_var=DEFAULT_FIRE_VAR, clc=CLC_ACTUAL,
                 retardo_vegetacion=RETARDO_VEGETACION):
        self.datacube = datacube
        # Que inventario CORINE alimenta los canales CLC_2018_* (ver
        # src.features.CLC_ACTUAL): con "por_anyo", el anterior a los fuegos del
        # anyo de la muestra. El CLC_2018 fijo delataba los fuegos de train (A3).
        variable_clc("", 2020, clc)   # valida el valor
        self.clc = clc
        # NDVI y LAI se leen con retardo: el cubo les asigna compuestos con
        # imagenes posteriores (src.features.RETARDO_VEGETACION).
        self.retardo_vegetacion = int(retardo_vegetacion)
        # Variable de PRESENCIA de fuego. El fuego nuevo se deriva de ella
        # restando el dia anterior (ver mas abajo), no se lee de otra variable:
        # una sola implementacion de la definicion de arranque. [R46]
        if fire_var not in datacube:
            raise KeyError(
                f"'{fire_var}' no esta en el datacubo. La etiqueta de FIRMS se genera "
                f"con scripts/build_firms_label.py y se incorpora con "
                f"src.firms.abrir_con_etiqueta(). Variables de fuego disponibles: "
                f"{[v for v in datacube.data_vars if 'fire' in v.lower()]}"
            )
        self.fire_var = fire_var
        self.__stats_cache = None
        self.valid_time_indices = [t['time_index'] for t in time_indices] # Lista plana de tiempos válidos
        self.temporal_context = temporal_context
        self.mode = mode
        self.feature_vars = feature_vars if feature_vars is not None else DEFAULT_FEATURE_VARS
        self.patch_size = patch_size
        self.samples_per_epoch = samples_per_epoch
        self.balance_ratio = balance_ratio # Ratio neg/pos

        if spatial_mask is None:
            raise ValueError(
                "spatial_mask es obligatorio. Sin él, los negativos se muestrean sobre "
                "toda la rejilla y el 54 % cae en mar o fuera de España, lo que hace "
                "la clase negativa trivialmente separable. [F-01] "
                "Usa: ds['is_spain'].values > 0.5"
            )
        expected = (datacube.sizes["y"], datacube.sizes["x"])
        if spatial_mask.shape != expected:
            raise ValueError(f"spatial_mask debe tener forma {expected}, no {spatial_mask.shape}")
        self.spatial_mask = spatial_mask  # Máscara 2D (True=Valid, False=Invalid)
        self.apply_physics_filter = apply_physics_filter
        self.max_fires_per_day = max_fires_per_day

        # Pre-calcular variables virtuales de calendario (is_weekend, doy_sin, doy_cos)
        self._precompute_virtual_vars()

        # Validar variables
        self._validate_feature_vars()
        
        # Generar muestras espaciales (t, y, x)
        if not self.valid_time_indices:
            self.samples = []
        else:
            self.samples = self._generate_spatial_samples()
        
        print(f"🔥 IgnitionDataset (Patch-based) inicializado:")
        print(f"   Variables: {len(self.feature_vars)}")
        print(f"   Contexto temporal: {temporal_context} días")
        print(f"   Tamaño de parche: {patch_size}x{patch_size}")
        print(f"   Muestras totales: {len(self.samples)}")

    def _validate_feature_vars(self):
        missing = [v for v in self.feature_vars
                   if v not in self.datacube.data_vars and v not in VIRTUAL_TIME_VARS]
        # Y los inventarios CLC que tocan a los anyos de las muestras: sin esto,
        # un cubo sin CLC_2006 fallaria a mitad de la generacion.
        anyos = {int(self._anyos[t]) for t in self.valid_time_indices}
        missing += sorted({variable_clc(v, a, self.clc) for v in self.feature_vars
                           for a in anyos} - set(self.datacube.data_vars)
                          - set(VIRTUAL_TIME_VARS) - set(missing))
        if missing:
            raise ValueError(f"Variables faltantes: {missing}")

    def _precompute_virtual_vars(self):
        """Series 1D (len=T_total) de variables derivadas del calendario."""
        times = pd.to_datetime(self.datacube.time.values)
        doy = times.dayofyear.values.astype(np.float32)
        two_pi = 2.0 * np.pi
        self._anyos = times.year.values
        self._virtual_cache = {
            'is_weekend': (times.dayofweek.values >= 5).astype(np.float32),
            'day_of_year_sin': np.sin(two_pi * doy / 365.25).astype(np.float32),
            'day_of_year_cos': np.cos(two_pi * doy / 365.25).astype(np.float32),
        }

    def _stats_para_fill(self):
        """Estadisticas para rellenar los canales marcados nan_neutral.

        Se cargan una vez y se cachean. Si faltan, nan_fill_values lanza en vez
        de caer en un 0.0 silencioso, que para LAI significaria 'suelo pelado'.
        """
        if self.__stats_cache is None:
            with open(DEFAULT_STATS_PATH) as f:
                self.__stats_cache = json.load(f)
        return self.__stats_cache

    def _physics_mask(self, chunks: dict, local_idx: int, shape) -> np.ndarray:
        """Máscara booleana vectorizada de píxeles físicamente compatibles con ignición.

        Se aplica por igual a positivos y negativos: ver PHYSICS_RULES. [F-02]
        """
        if not self.apply_physics_filter:
            return np.ones(shape, dtype=bool)

        mask = np.ones(shape, dtype=bool)
        for var, op, threshold in self.PHYSICS_RULES:
            arr = chunks.get(var)
            if arr is None:
                continue
            frame = arr[local_idx]
            mask &= (frame >= threshold) if op == "ge" else (frame <= threshold)
        return mask

    def _point_passes_physics(self, t: int, y: int, x: int) -> bool:
        """Versión puntual (escalar) de `_physics_mask`, para el bucle de rechazo
        de negativos. Debe coincidir exactamente con `_physics_mask`: mismas
        variables, mismo sentido de comparación, mismos umbrales (PHYSICS_RULES
        es la fuente única de verdad para ambas). [F-02]
        """
        if not self.apply_physics_filter:
            return True
        for var, op, threshold in self.PHYSICS_RULES:
            if var not in self.datacube:
                continue
            v = float(self.datacube[var].isel(time=t, y=y, x=x).values)
            if np.isnan(v):
                return False
            if op == "ge" and v < threshold:
                return False
            if op == "le" and v > threshold:
                return False
        return True

    def _generate_spatial_samples(self):
        """
        Genera una lista de muestras (t, y, x) balanceadas.
        Estrategia:
        1. Identificar píxeles con fuego en los tiempos válidos.
        2. Muestrear aleatoriamente píxeles sin fuego.
        """
        print("📍 Generando muestras espaciales...")
        # Único generador semillado para todo el muestreo (positivos, negativos
        # y shuffle final): reproducibilidad — regenerar el dataset debe dar el
        # mismo resultado. Prohibido usar la API global np.random.*.
        #
        # La semilla depende de la FECHA del primer día válido. Era
        # default_rng(42) a secas, y como precompute_data.py crea un dataset
        # por mes, cada mes reiniciaba la misma secuencia: los negativos salían
        # de 5.507 píxeles fijos, compartidos por train, val y test, y las
        # variables estáticas bastaban para reconocerlos
        # (docs/diagnostico_negativos_ignicion.md). Con la fecha, cada mes
        # sortea por su cuenta y regenerar el mismo mes da lo mismo, venga
        # troceado como venga.
        dia0 = self.datacube.time.values[min(self.valid_time_indices)]
        dias_epoch = int(np.datetime64(dia0, "D").astype(np.int64))
        rng = np.random.default_rng([42, dias_epoch])
        fire_samples = []
        # t -> (ys, xs) de las celdas que ardian en t, para rechazar negativos
        # cerca de un fuego activo como se rechazan los positivos.
        activos_en_t = {}
        # Set de (t_target, y, x) con fuego REAL (sin filtro físico) para rechazar negativos.
        # Clave: spec "no-fire instances que no interfieran con fire instances".
        raw_fire_coords = set()

        # 1. Encontrar fuegos (esto puede ser lento si se hace naive, optimizamos)
        # Iteramos por los tiempos válidos y buscamos dónde hay fuego
        # Para no tardar una eternidad, hacemos un muestreo inteligente o usamos pre-conocimiento
        # Aquí iteraremos buscando máscaras de fuego no vacías
        
        # Optimizacion: Leer 'is_fire' solo para los tiempos necesarios en chunks
        # Pero para simplificar y asegurar que encontramos fuegos, usaremos un enfoque heurístico
        # o iteraremos rápido si el dataset cabe en memoria (no cabe).
        
        # Optimizacion: Leer en chunks para reducir I/O
        chunk_size = 100
        valid_indices_sorted = sorted(self.valid_time_indices)
        
        print(f"   🔍 Buscando puntos de ignición activos (Chunked scan)...")
        
        for i in tqdm(range(0, len(valid_indices_sorted), chunk_size), desc="Scanning chunks"):
            chunk_indices = valid_indices_sorted[i:i+chunk_size]
            if not chunk_indices:
                continue
                
            t_min = min(chunk_indices)
            t_max = max(chunk_indices)
            
            # Leer rango [t_min, t_max+2): un dia MAS al principio de lo que
            # necesitan los objetivos, porque un positivo ahora exige conocer el
            # estado de fuego del dia anterior (t_target-1). [R46]
            t_start_read = max(0, t_min)
            t_end_read = min(t_max + 2, len(self.datacube.time))
            
            if t_start_read >= len(self.datacube.time):
                continue
                
            # Cargar chunk de datos (FUEGO + FILTROS FÍSICOS)
            # OPTIMIZACIÓN: Cargar todo de golpe para evitar lecturas lentas en bucle
            fire_data_chunk = self.datacube[self.fire_var].isel(time=slice(t_start_read, t_end_read)).values
            
            # Cargar variables de filtro si existen (evita lazy loading repetido)
            fwi_chunk = None
            if 'FWI' in self.datacube:
                 fwi_chunk = self.datacube["FWI"].isel(time=slice(t_start_read, t_end_read)).values
                 
            swi_chunk = None
            if 'SWI_001' in self.datacube:
                 swi_chunk = self.datacube["SWI_001"].isel(time=slice(t_start_read, t_end_read)).values
                 
            rh_chunk = None
            if 'RH_min' in self.datacube:
                 rh_chunk = self.datacube["RH_min"].isel(time=slice(t_start_read, t_end_read)).values

            chunks = {"FWI": fwi_chunk, "SWI_001": swi_chunk, "RH_min": rh_chunk}

            for t in chunk_indices:
                t_target = t + 1
                if t_target >= len(self.datacube.time):
                    continue
                
                # Índice relativo en el chunk
                local_idx = t_target - t_start_read
                if 0 <= local_idx < fire_data_chunk.shape[0]:
                    
                    # 1. Máscara de Fuego Crudo
                    fire_mask = fire_data_chunk[local_idx] > 0

                    # 1b. Fuego NUEVO: arde en t+1 y no ardia en t.
                    #
                    # is_fire marca "hay fuego en la celda", no "empieza fuego en
                    # la celda". Medido sobre 2009-2024: el 60% de los pixeles-dia
                    # con fuego ya ardian el dia anterior, y la proporcion salta
                    # de ~0% (2009-2014) a 31-71% (2015-2024) porque la fuente de
                    # datos cambia en 2015. Entrenar sobre eso es predecir que un
                    # incendio activo sigue activo -- persistencia, no ignicion --
                    # y ademas con una etiqueta que no significa lo mismo en los
                    # primeros anyos de train que en val/test.
                    #
                    # OJO: raw_fire_coords (abajo) sigue usando fire_mask ENTERA.
                    # Un negativo no puede caer en una celda que arde, sea el
                    # fuego nuevo o una continuacion. [R46]
                    if local_idx - 1 >= 0:
                        prev_fire = fire_data_chunk[local_idx - 1] > 0
                    else:
                        # Sin dia anterior en el chunk no se puede distinguir
                        # arranque de continuacion: se descarta en vez de asumir.
                        prev_fire = np.ones_like(fire_mask)
                    new_fire_mask = fire_mask & ~prev_fire

                    # Lejos de fuego activo: ni la celda ni sus vecinas a
                    # RADIO_FUEGO_ACTIVO celdas ardian en t. Se guardan las
                    # celdas que ardian en t para rechazar negativos igual.
                    if prev_fire.all():
                        lejos = np.zeros_like(fire_mask)
                    elif prev_fire.any():
                        lado = 2 * self.RADIO_FUEGO_ACTIVO + 1
                        lejos = ~binary_dilation(prev_fire, np.ones((lado, lado), bool))
                        activos_en_t[t] = np.nonzero(prev_fire)
                    else:
                        lejos = np.ones_like(fire_mask)
                    new_fire_mask &= lejos

                    # Registrar TODAS las coordenadas con fuego real (sin filtro físico)
                    # para rechazar negativos que solapen con cualquier fuego.
                    ys_raw, xs_raw = np.where(fire_mask)
                    for yy, xx in zip(ys_raw, xs_raw):
                        raw_fire_coords.add((t_target, int(yy), int(xx)))

                    # 2. Aplicar Filtros Físicos Vectorizados (misma regla que los
                    # negativos: PHYSICS_RULES via self._physics_mask). [F-02]
                    # Y restringir a territorio español (self.spatial_mask). [F-01]
                    if np.sum(new_fire_mask) > 0:
                        physics_ok = self._physics_mask(
                            chunks, local_idx, fire_mask.shape
                        )
                        valid_fire_mask = new_fire_mask & physics_ok & self.spatial_mask

                        # Extraer coordenadas válidas
                        ys, xs = np.where(valid_fire_mask)
                        n_fires = len(ys)

                        if n_fires > 0:
                            # Submuestreo (Max fires per day)
                            limit = self.max_fires_per_day
                            if limit is None:
                                n_sample = n_fires
                            else:
                                n_sample = min(n_fires, limit)

                            indices = rng.choice(n_fires, size=n_sample, replace=False)
                            for idx in indices:
                                fire_samples.append({
                                    "time_index": t,
                                    "y": ys[idx],
                                    "x": xs[idx],
                                    "label": 1.0
                                })

        
        n_fire = len(fire_samples)
        print(f"   🔥 Encontrados {n_fire} puntos de ignición (fuego nuevo).")
        
        if n_fire == 0:
            # Sin positivos no se generan negativos. El fallback anterior inventaba
            # 100 "fuegos" y pedia 200 negativos, que en la practica son meses de
            # invierno sin contrapartida positiva: desequilibra el ratio que alimenta
            # pos_weight y sesga la composicion de la clase negativa por estacion,
            # que es F-02 reintroducido por otra puerta. [R43]
            print("   Sin puntos de ignicion en este chunk: 0 muestras.")
            return []
        
        # 2. Generar muestras negativas (No fuego)
        # Muestreamos aleatoriamente del espacio-tiempo válido, restringido al
        # territorio español (self.spatial_mask, obligatorio) [F-01] y sometido
        # al MISMO filtro físico que los positivos (_point_passes_physics). [F-02]
        n_neg = int(n_fire * self.balance_ratio)

        H, W = self.datacube.sizes['y'], self.datacube.sizes['x']
        valid_y, valid_x = np.where(self.spatial_mask)
        n_valid = len(valid_y)

        no_fire_samples = []
        attempts = 0
        max_attempts = n_neg * 50

        if n_valid == 0:
            print("   ⚠️ spatial_mask no tiene celdas válidas: no se pueden generar negativos.")
        else:
            while len(no_fire_samples) < n_neg and attempts < max_attempts:
                attempts += 1
                t = int(rng.choice(self.valid_time_indices))
                t_target = t + 1
                if t_target >= len(self.datacube.time):
                    continue

                idx_pixel = int(rng.integers(0, n_valid))
                y, x = int(valid_y[idx_pixel]), int(valid_x[idx_pixel])

                if (t_target, y, x) in raw_fire_coords:
                    continue
                if t in activos_en_t:
                    ys_a, xs_a = activos_en_t[t]
                    r = self.RADIO_FUEGO_ACTIVO
                    if np.any((np.abs(ys_a - y) <= r) & (np.abs(xs_a - x) <= r)):
                        continue
                if not self._point_passes_physics(t_target, y, x):
                    continue

                no_fire_samples.append(
                    {"time_index": t, "y": y, "x": x, "label": 0.0}
                )

        if len(no_fire_samples) < n_neg:
            print(f"   ⚠️ Solo {len(no_fire_samples)}/{n_neg} negativos tras {attempts} intentos")

        self.n_positive = len(fire_samples)
        self.n_negative = len(no_fire_samples)
        # Ratio realmente conseguido, que puede quedar por debajo del configurado si
        # el rechazo agota max_attempts. Aguas abajo alimenta pos_weight, asi que un
        # desajuste invisible acabaria en las metricas del TFG. [R22]
        self.realized_ratio = (
            self.n_negative / self.n_positive if self.n_positive else 0.0
        )

        # Combinar
        all_samples = fire_samples + no_fire_samples
        rng.shuffle(all_samples)

        # Recortar al límite solicitado si es necesario. samples_per_epoch=0
        # (o None) significa "sin límite": no truncar a una lista vacía.
        if self.samples_per_epoch and len(all_samples) > self.samples_per_epoch:
            all_samples = all_samples[:self.samples_per_epoch]

        return all_samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        t0 = sample["time_index"]
        cy, cx = sample["y"], sample["x"] # Centro del parche
        
        # Ventana centrada SIEMPRE en el pixel etiquetado. Antes, junto al borde
        # del cubo, la ventana se desplazaba para seguir midiendo patch_size y la
        # etiqueta quedaba fuera de (32,32), que es donde lee la cabeza
        # (pool_centrado) y lo que conserva el aumento centrado: ruido de
        # etiqueta en el ~0,7 % de los parches (A2 de la auditoria del 21-11).
        # Ahora se lee la parte que cae dentro del cubo y lo que queda fuera se
        # completa con NaN, que luego rellena nan_fill_values como cualquier
        # hueco. La API hace lo mismo (data_fetcher.get_ignition_tensor).
        half_size = self.patch_size // 2
        H_cubo, W_cubo = self.datacube.sizes['y'], self.datacube.sizes['x']
        y_start, y_end = max(0, cy - half_size), min(H_cubo, cy + half_size)
        x_start, x_end = max(0, cx - half_size), min(W_cubo, cx + half_size)
        pad_y = (y_start - (cy - half_size), (cy + half_size) - y_end)
        pad_x = (x_start - (cx - half_size), (cx + half_size) - x_end)

        def completar(a):
            """(T, h, w) recortado al cubo -> (T, patch, patch) con NaN fuera."""
            if pad_y == (0, 0) and pad_x == (0, 0):
                return a
            return np.pad(a, ((0, 0), pad_y, pad_x), constant_values=np.nan)

        # Rango temporal
        t_start = t0 - (self.temporal_context - 1)
        t_end = t0 + 1
        
        # Padding temporal si es necesario
        pad_time_left = 0
        if t_start < 0:
            pad_time_left = abs(t_start)
            t_start = 0

        # Leer datos
        H_patch = y_end - y_start
        W_patch = x_end - x_start
        x_seq = []
        for var in self.feature_vars:
            if var in VIRTUAL_TIME_VARS:
                # Serie escalar por time → broadcast espacial a (T_read, H, W)
                # El calendario vale lo mismo en todo el parche, tambien fuera
                # del cubo: se difunde al parche entero, sin NaN.
                vals = self._virtual_cache[var][t_start:t_end]
                arr = np.broadcast_to(
                    vals[:, None, None], (len(vals), self.patch_size, self.patch_size)
                ).astype(np.float32).copy()
                if pad_time_left > 0:
                    first_frame = arr[0:1]
                    padding = np.repeat(first_frame, pad_time_left, axis=0)
                    arr = np.concatenate([padding, arr], axis=0)
            elif "time" in self.datacube[var].dims:
                # Los T dias que terminan en t0, menos el retardo de la
                # variable (NDVI y LAI). Antes del principio del cubo se repite
                # el primer dia, como hacia el padding temporal (la API hace lo
                # mismo). OJO: si el cubo es un TROZO, su dia 0 no es el
                # principio de nada; quien trocea tiene que dejar margen para el
                # retardo (precompute_data.py lo comprueba por mes).
                r = retardo_dias(var, self.retardo_vegetacion)
                dias = np.arange(t0 - self.temporal_context + 1, t0 + 1) - r
                dias = np.clip(dias, 0, None)
                arr = self.datacube[var].isel(
                    time=slice(int(dias[0]), int(dias[-1]) + 1),
                    y=slice(y_start, y_end),
                    x=slice(x_start, x_end)
                ).values.astype(np.float32)[dias - dias[0]]
                arr = completar(arr)
            else:
                # Estático: (H_patch, W_patch). Los CLC salen del inventario
                # del anyo de t0 (A3); el canal conserva su nombre.
                fuente = variable_clc(var, int(self._anyos[t0]), self.clc)
                arr_static = self.datacube[fuente].isel(
                    y=slice(y_start, y_end),
                    x=slice(x_start, x_end)
                ).values.astype(np.float32)
                # Repetir temporalmente
                arr = np.repeat(arr_static[np.newaxis, ...], self.temporal_context, axis=0)
                arr = completar(arr)

            # Aplicar la transformación del registro. CIRCULAR_DEG devuelve
            # (sin, cos): ambos se añaden como canales separados, sin primero.
            transformed = apply_transform(var, arr)
            if REGISTRY[var].transform is Transform.CIRCULAR_DEG:
                sin_arr, cos_arr = transformed
                x_seq.append(sin_arr)
                x_seq.append(cos_arr)
            else:
                x_seq.append(transformed)

        # Stack: (T, C, H, W). El orden de canales coincide con
        # channel_names(self.feature_vars) posición a posición.
        x_seq = np.stack(x_seq, axis=1)
        
        # Limpiar NaNs en la entrada, POR CANAL y en unidades crudas.
        #
        # Este es el segundo sitio donde se rellenan huecos: el otro esta en
        # PrecomputedIgnitionDataset. Cambiar solo uno hace que el dataset en
        # vivo y el de parches discrepen, y el test de paridad lo detecto al
        # instante (LAI: API 0.1501 frente a train 0.1366). Los dos y la API
        # construyen el vector desde el mismo registro. [R56]
        if np.isnan(x_seq).any():
            fill = np.array(
                nan_fill_values(channel_names(self.feature_vars), self._stats_para_fill()),
                dtype=np.float32,
            ).reshape(1, -1, 1, 1)
            x_seq = np.where(np.isnan(x_seq), fill, x_seq)
        
        # Etiqueta
        y_label = torch.tensor([sample["label"]], dtype=torch.float32)
        
        # Ajustar formato
        if self.mode == "cnn":
            T, C, H, W = x_seq.shape
            x_out = x_seq.reshape(T*C, H, W)
        else:
            x_out = x_seq

        return torch.FloatTensor(x_out), y_label

    def get_feature_info(self):
        """Información sobre las variables de entrada"""
        print("🔍 INFORMACIÓN DE VARIABLES:")
        for i, var in enumerate(self.feature_vars):
            print(f"   Canal {i:2d}: {var}")
        
        return self.feature_vars

    def get_class_distribution(self, n_samples=None):
        """Analiza la distribución de clases en el dataset"""
        if n_samples is None:
            n_samples = len(self.samples)
        else:
            n_samples = min(n_samples, len(self.samples))
        
        fire_count = 0
        no_fire_count = 0
        
        print(f"📊 Analizando distribución de clases en {n_samples} muestras...")
        
        for i in range(n_samples):
            _, y = self[i]
            if y.item() > 0.5:
                fire_count += 1
            else:
                no_fire_count += 1
        
        total = fire_count + no_fire_count
        fire_pct = (fire_count / total) * 100 if total > 0 else 0
        no_fire_pct = (no_fire_count / total) * 100 if total > 0 else 0
        
        print(f"   🔥 Con fuego: {fire_count} ({fire_pct:.1f}%)")
        print(f"   💧 Sin fuego: {no_fire_count} ({no_fire_pct:.1f}%)")
        
        if abs(fire_pct - 50) > 20:  # Si está muy desbalanceado
            print(f"   ⚠️ Dataset desbalanceado. Considera usar balance_classes=True")
        
        return {
            'fire_samples': fire_count,
            'no_fire_samples': no_fire_count,
            'fire_percentage': fire_pct,
            'balance_ratio': min(fire_count, no_fire_count) / max(fire_count, no_fire_count)
        }

    def get_sample_stats(self, n_samples=100):
        """Estadísticas generales del dataset"""
        n_samples = min(n_samples, len(self.samples))

        shapes = []
        fire_areas = []

        print(f"📊 Analizando {n_samples} muestras...")

        for i in range(n_samples):
            x, y = self[i]
            shapes.append(x.shape)

            # Para ignición, y es escalar, pero podemos obtener el área del mapa original
            sample_info = self.samples[i]
            t_next = sample_info["time_index"] + 1
            if t_next < len(self.datacube.time):
                y_map = self.datacube[self.fire_var].isel(time=t_next).values
                fire_areas.append(np.sum(y_map))
        
        print(f"   📐 Shape de entrada: {shapes[0]}")
        print(f"   🔥 Área promedio de fuego: {np.mean(fire_areas):.1f} píxeles")
        print(f"   🔥 Área máxima de fuego: {np.max(fire_areas):.0f} píxeles")
        
        return {
            'input_shape': shapes[0],
            'avg_fire_area': np.mean(fire_areas),
            'max_fire_area': np.max(fire_areas)
        }


# Índices de los pares (sin, cos) que hay que transformar junto con el parche.
_ANGLE_PAIRS = tuple(
    (IGNITION_CHANNELS.index(f"{name}_sin"), IGNITION_CHANNELS.index(f"{name}_cos"))
    for name, feat in REGISTRY.items()
    if feat.transform is Transform.CIRCULAR_DEG
    and f"{name}_sin" in IGNITION_CHANNELS
)


def _destino_del_centro(h: int, w: int, flip_x: bool, flip_y: bool, k_rot: int):
    """Donde acaba el pixel (h//2, w//2) tras los mismos flip y rot90."""
    marca = torch.zeros(h, w)
    marca[h // 2, w // 2] = 1.0
    if flip_x:
        marca = torch.flip(marca, dims=[-1])
    if flip_y:
        marca = torch.flip(marca, dims=[-2])
    if k_rot:
        marca = torch.rot90(marca, k_rot, dims=[-2, -1])
    i = int(torch.argmax(marca))
    return i // marca.shape[-1], i % marca.shape[-1]


def augment_patch(x: torch.Tensor, flip_x: bool, flip_y: bool, k_rot: int,
                  centrar: bool = False) -> torch.Tensor:
    """Flip y rotación del parche, transformando también los canales direccionales.

    Girar la geometría sin girar el ángulo del viento produce muestras físicamente
    imposibles. El pipeline de propagación ya lo hacía bien; el de ignición no. [F-09]

    Convención de canales: sin -> componente x (este), cos -> componente y (norte).

    `centrar`: el parche es 64x64, par, y `torch.flip` manda el índice 32 al 31,
    así que 12 de las 16 combinaciones sacaban la etiqueta del píxel que lee
    `pool_centrado` (ignition_pendiente.md). Con `centrar=True` se desplaza el
    resultado (como mucho una celda por eje, con `torch.roll`) para que el píxel
    (H//2, W//2) vuelva a su sitio. La fila o columna que da la vuelta queda en el
    borde opuesto, lejos de la cabeza. Por defecto es False para que las corridas
    ya entregadas se reproduzcan igual.
    """
    if not flip_x and not flip_y and not k_rot:
        return x

    out = x
    if flip_x:
        out = torch.flip(out, dims=[-1])
    if flip_y:
        out = torch.flip(out, dims=[-2])
    if k_rot:
        out = torch.rot90(out, k_rot, dims=[-2, -1])
    if centrar:
        h, w = out.shape[-2], out.shape[-1]
        dy, dx = _destino_del_centro(x.shape[-2], x.shape[-1], flip_x, flip_y, k_rot)
        out = torch.roll(out, (h // 2 - dy, w // 2 - dx), dims=(-2, -1))

    if not _ANGLE_PAIRS:
        return out

    out = out.clone()
    for i_sin, i_cos in _ANGLE_PAIRS:
        s = out[:, i_sin].clone()
        c = out[:, i_cos].clone()

        if flip_x:
            s = -s
        if flip_y:
            c = -c
        for _ in range(k_rot % 4):
            # rot90 en (y, x) con y hacia abajo: (s, c) -> (-c, s)
            s, c = -c, s

        out[:, i_sin] = s
        out[:, i_cos] = c

    return out


def semilla_de_worker(base: int = 42) -> int:
    """Semilla distinta por proceso lector, derivada de la base.

    `np.random.default_rng(42)` en el constructor se copia al hacer fork, asi
    que los cuatro workers producian la MISMA secuencia de augmentaciones. La
    semilla se resuelve dentro del worker, no antes.
    """
    info = torch.utils.data.get_worker_info()
    return base if info is None else base + info.id


class PrecomputedIgnitionDataset(Dataset):
    """
    Dataset optimizado que lee parches pre-calculados desde disco (.pt).
    Evita la lectura lenta del NetCDF durante el entrenamiento.
    """
    def __init__(self, patches_dir, indices, mode="convlstm", stats=None, augment=False,
                 return_meta=False, aumento_centrado=False, sustituir=True):
        self.patches_dir = Path(patches_dir)
        self.indices = indices
        self.mode = mode
        self.stats = stats
        self.augment = augment
        self.aumento_centrado = aumento_centrado
        self.return_meta = return_meta
        # Se resuelve en el primer uso, ya dentro del worker. Ver semilla_de_worker.
        self._rng = None

        # Vector de relleno de huecos, por canal y en unidades crudas. Viene ya
        # calculado en `stats`, junto a mean y std, porque los tres salen del
        # mismo registro y separarlos fue lo que rompio el entrenamiento: el
        # constructor esperaba el JSON por canal y __getitem__ los arrays. [R59]
        n_ch = len(channel_names(DEFAULT_FEATURE_VARS))
        if stats is not None and 'fill' in stats:
            fill = torch.as_tensor(stats['fill'], dtype=torch.float32)
        else:
            fill = torch.zeros(n_ch, dtype=torch.float32)
        if fill.numel() != n_ch:
            raise ValueError(
                f"El vector de relleno trae {fill.numel()} canales y el registro "
                f"declara {n_ch}. Reconstruye con build_channel_stats_arrays()."
            )
        self._nan_fill = fill.view(1, -1, 1, 1)
        self._sustituidos = set()
        # False en evaluacion: un parche ilegible para en vez de sustituirse,
        # porque un duplicado en el sitio de una muestra perdida cambia la cifra
        # de test sin que `n` lo refleje (M5 del informe del 22-09).
        self.sustituir = sustituir

        # Verificar que existen los archivos
        if not self.patches_dir.exists():
            raise FileNotFoundError(f"No se encontró el directorio de parches: {patches_dir}")

    def __len__(self):
        return len(self.indices)

    # Tope de sustituciones antes de dar el dataset por inservible. 1 de cada
    # 100 es mucho mas de lo que el disco ha perdido hasta ahora (381 de 90.788
    # = 0,4%), asi que si se alcanza es que ha empeorado de golpe y hay que
    # enterarse, no seguir entrenando sobre un dataset que se deshace.
    MAX_FRACCION_SUSTITUIDA = 0.01

    # Saltos consecutivos permitidos. Eran 50 y se agotaron: el disco pierde
    # zonas CONTIGUAS, no ficheros sueltos, y una franja muerta mas larga que
    # el tope aborta el entrenamiento aunque el dataset siga siendo utilizable.
    # El limite que de verdad importa es MAX_FRACCION_SUSTITUIDA, que mira el
    # total; este solo debe ser lo bastante grande para cruzar un agujero. [R61]
    MAX_SALTOS = 2000
    # Argumentos de src.paths.esperar_soporte; los tests los acortan.
    ESPERA_SOPORTE = {}
    # Reintentos sobre el MISMO fichero antes de darlo por ilegible, como
    # baselines_ignicion._cargar: el 25-09 hubo tormentas transitorias de 5.187
    # y 7.433 fallos de 13.059 que se leian bien al reintentar.
    ESPERAS_REINTENTO = (0.0, 0.5, 2.0, 5.0)

    def _cargar_mismo(self, real_idx):
        """torch.load del parche, reintentando el mismo fichero con espera."""
        ruta = self.patches_dir / f"patch_{real_idx}.pt"
        ultimo = None
        for espera in self.ESPERAS_REINTENTO:
            try:
                datos = torch.load(ruta)
                if "x_zip" in datos:   # precompute_patches(comprimir_x=True)
                    datos["x"] = descomprimir(datos.pop("x_zip"), datos.pop("x_forma"))
                return datos
            except Exception as e:  # ver el comentario del try de abajo
                ultimo = e
                time.sleep(espera)
        raise ultimo

    def _cargar_con_reintento(self, idx, max_saltos=None):
        """Carga un parche; si el disco no lo entrega, usa el siguiente.

        El soporte externo pierde bloques de forma progresiva: 263 parches
        ilegibles al verificar, 349 tras un entrenamiento y 381 unas horas
        despues sin actividad. Los que ya se sabian estan excluidos de
        `indices`, pero aparecen nuevos DURANTE la epoca, y un OSError en un
        lector paralelo mata el proceso entero: asi se perdieron dos horas de
        computo en la epoca 3.

        La sustitucion se CUENTA y se avisa. Saltarla en silencio dejaria un
        dataset de tamanyo efectivo desconocido, que es justo lo que este
        proyecto lleva corrigiendo. [R60]
        """
        n = len(self.indices)
        max_saltos = max_saltos or self.MAX_SALTOS
        salto = 0
        while salto < max_saltos:
            real_idx = self.indices[(idx + salto) % n]
            try:
                # El try envuelve SOLO la carga. Un fichero que no se puede
                # convertir en tensor falla de muchas formas segun donde este
                # el danyo -- OSError si el disco no entrega el bloque,
                # IndexError o UnpicklingError si los bytes llegan alterados --
                # y enumerarlas seria frágil. Como aqui dentro no hay codigo
                # propio, cualquier excepcion significa "este fichero no sirve"
                # y no puede enmascarar un fallo mio.
                datos = self._cargar_mismo(real_idx)
            except Exception as e:
                # Sin la carpeta, el que falla es el volumen (el disco externo
                # se desmonta y vuelve), no el fichero: se espera y se reintenta
                # el MISMO parche, sin contarlo como sustituido.
                if esperar_soporte(self.patches_dir, **self.ESPERA_SOPORTE):
                    continue
                if not self.sustituir:
                    raise RuntimeError(
                        f"patch_{real_idx}.pt de {self.patches_dir} no se puede leer "
                        f"tras {len(self.ESPERAS_REINTENTO)} intentos, y este "
                        f"conjunto se evalua sin sustituir.") from e
                self._sustituidos.add(real_idx)
                # El conjunto vive en cada worker, asi que el tope tambien: con
                # 4 workers y el tope sobre el split entero se toleraba el 4 %.
                info = get_worker_info()
                trabajadores = info.num_workers if info is not None else 1
                print(f"⚠️  patch_{real_idx}.pt ilegible en {self.patches_dir.name}: "
                      f"sustituido por el siguiente ({len(self._sustituidos)} en este "
                      f"lector). {e!r}", file=sys.stderr, flush=True)
                if len(self._sustituidos) > max(
                        1, int(n * self.MAX_FRACCION_SUSTITUIDA / trabajadores)):
                    raise RuntimeError(
                        f"{len(self._sustituidos)} parches ilegibles de {n} en "
                        f"{self.patches_dir.name}: mas del "
                        f"{100*self.MAX_FRACCION_SUSTITUIDA:.0f}% del conjunto. "
                        f"El soporte se esta degradando demasiado deprisa para "
                        f"que el entrenamiento sea reproducible."
                    ) from e
                salto += 1
                continue
            return datos, real_idx
        raise RuntimeError(
            f"{max_saltos} parches ilegibles consecutivos desde el indice {idx}."
        )

    def __getitem__(self, idx):
        # Usar el índice mapeado real en lugar del índice 0..N
        data, real_idx = self._cargar_con_reintento(idx)
        x = data['x']  # (T, C, H, W)
        y = data['y']

        # 1. Manejo de NaNs (Crítico)
        # El relleno es POR CANAL y en unidades crudas: a LAI le falta el 15% de
        # los valores dentro de España y un 0.0 crudo significaria 'suelo sin una
        # hoja', no 'no lo se'. La API rellena con el mismo vector. [R56]
        if torch.isnan(x).any():
            x = torch.where(torch.isnan(x), self._nan_fill, x)

        # 2. Data Augmentation
        # La augmentacion va ANTES de normalizar: niega valores (s=-s, c=-c,
        # (s,c)->(-c,s)) y eso solo es correcto sobre sin/cos reales en [-1,1].
        # Sobre (v-mean)/std no equivale: con mean=-0.1585 y std=0.7228, un rumbo
        # de 90 grados da -1.1642 por el camino correcto y -1.6029 negando el valor
        # ya normalizado. El resto de canales conmuta, porque flip y rot no mezclan
        # canales y la normalizacion es por canal. [R32]
        if self.augment:
            if self._rng is None:
                self._rng = np.random.default_rng(semilla_de_worker())
            rng = self._rng
            x = augment_patch(
                x,
                flip_x=bool(rng.random() > 0.5),
                flip_y=bool(rng.random() > 0.5),
                k_rot=int(rng.integers(0, 4)),
                centrar=self.aumento_centrado,
            )

        # 3. Normalización
        if self.stats is not None:
            # stats['mean'] es (C,) -> expandir a (1, C, 1, 1)
            mean = torch.as_tensor(self.stats['mean'], dtype=x.dtype, device=x.device).view(1, -1, 1, 1)
            std = torch.as_tensor(self.stats['std'], dtype=x.dtype, device=x.device).view(1, -1, 1, 1)
            x = (x - mean) / std

        # Ajustar dimensiones según modo
        if self.mode == "cnn":
            T, C, H, W = x.shape
            x = x.reshape(T * C, H, W)

        if self.return_meta:
            meta = {
                'time_index': int(data.get('time_index', -1)),
                'cy': int(data.get('cy', -1)),
                'cx': int(data.get('cx', -1)),
            }
            return x, y, meta

        return x, y

def precompute_patches(dataset, output_dir, start_index=0, comprimir_x=False):
    """
    Genera y guarda los parches en disco para entrenamiento rápido.

    Cada .pt contiene:
        {'x': features, 'y': label, 'time_index': int, 'cy': int, 'cx': int}
    La metadata (time_index, cy, cx) permite proyectar predicciones en el mapa
    durante evaluación.

    Args:
        dataset (IgnitionDataset): Dataset original (lento)
        output_dir (str): Directorio donde guardar los .pt
        start_index (int): Índice inicial para nombrar los archivos (utile para chunking)
        comprimir_x (bool): guarda `x` comprimido sin perdida (x_zip y x_forma);
            PrecomputedIgnitionDataset lo lee igual. Ver src/data/parche_comprimido.py

    Returns:
        dict: Con claves 'guardados' (parches guardados exitosamente),
              'consumidos' (total de indices procesados, incluyendo fallidos),
              'fallidos' (lista de dict con 'indice' y 'error' de los que no se guardaron)
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    print(f"🚀 Pre-computando {len(dataset)} parches en {output_dir} (Start ID: {start_index})...")

    saved_count = 0
    fallidos = []

    for i in tqdm(range(len(dataset))):
        global_idx = start_index + i
        save_path = output_path / f"patch_{global_idx}.pt"

        if save_path.exists():
            saved_count += 1
            continue

        # Se escribe a un temporal y se renombra. Si el disco se corta a mitad
        # de torch.save (el externo se desconecta), lo que queda es el .tmp, que
        # no casa con patch_*.pt; un patch_k.pt truncado, en cambio, el guardia
        # de arriba lo daria por bueno al reanudar.
        tmp_path = output_path / f"{save_path.name}.tmp"
        try:
            x, y = dataset[i]
            meta = dataset.samples[i]
            torch.save({
                **({'x_zip': comprimir(x), 'x_forma': list(x.shape)} if comprimir_x
                   else {'x': x.clone()}),
                'y': y.clone(),
                'time_index': int(meta['time_index']),
                'cy': int(meta['y']),
                'cx': int(meta['x']),
            }, tmp_path)
            os.replace(tmp_path, save_path)
            saved_count += 1
        except OSError as e:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            # Solo se capturan fallos de E/S (lectura de dataset o escritura a disco).
            # El codigo propio (lectura de metadata, clonacion de tensores) debe
            # fallar ruidosamente. Contraste: PrecomputedIgnitionDataset._cargar_con_reintento
            # captura Exception desnuda porque envuelve SOLO lectura de fichero; aqui hay
            # codigo del proyecto entre el intento de lectura y el de escritura. [H9, R18]
            # Se registra y se sigue, pero el indice `i` queda CONSUMIDO: el
            # llamante debe avanzar por `consumidos`, no por `guardados`. Si
            # avanzara por `guardados`, el siguiente bloque empezaria en un
            # indice ya ocupado y lo saltaria en silencio. [H9]
            fallidos.append({"indice": global_idx, "error": repr(e)})

    if fallidos:
        print(f"⚠️  {len(fallidos)} parches no se pudieron guardar. "
              f"Primeros: {[f['indice'] for f in fallidos[:5]]}")
        tope = max(1, int(0.01 * len(dataset)))
        if len(fallidos) > tope:
            raise SoporteDegradado(
                f"{len(fallidos)} fallos de {len(dataset)} en {output_dir}: mas "
                f"del 1%. El soporte se esta degradando demasiado deprisa para "
                f"que la generacion sea reproducible."
            )

    print("✅ Pre-computación completada.")
    return {"guardados": saved_count,
            "consumidos": len(dataset),
            "fallidos": fallidos}


# Ratios por defecto: 2:1 neg/pos en train/val/test (benchmark-style).
# Para test "deployment" (distribución cercana a la real), pasar un ratio alto
# (ej. {'test_deployment': 100.0}) como split adicional.
DEFAULT_BALANCE_RATIOS = {'train': 2.0, 'val': 2.0, 'test': 2.0}


def create_ignition_datasets(datacube, splits, temporal_context=3,
                             patch_size=64, samples_train=2000, samples_val=500,
                             samples_test=None, balance_ratios=None,
                             spatial_masks=None, max_fires_per_day=10):
    """
    Crea datasets de ignición basados en parches.

    Args:
        splits (dict): {'train': [...], 'val': [...], 'test': [...], ...}
            Puede incluir claves extra como 'test_deployment' para un test con
            distribución cercana a la real.
        balance_ratios (dict): ratio neg/pos por split. Default: 2.0 para
            train/val/test. Pasar ratio alto (p.ej. 100.0) para el split
            'test_deployment' si se quiere evaluar en distribución realista.
        samples_test (int|None): cap de muestras para el split 'test'. Si es
            None, usa `samples_val`.
    """
    print("🔥 CREANDO DATASETS DE IGNICIÓN (PATCH-BASED)...")

    if balance_ratios is None:
        balance_ratios = dict(DEFAULT_BALANCE_RATIOS)
    spatial_masks = spatial_masks or {}

    samples_per_split = {
        'train': samples_train,
        'val': samples_val,
        'test': samples_test if samples_test is not None else samples_val,
    }

    datasets = {}
    for split_name, indices in splits.items():
        if not indices:
            continue
        ratio = balance_ratios.get(split_name, 2.0)
        n_samples = samples_per_split.get(split_name, samples_val)
        print(f"   📦 Split '{split_name}': ratio neg/pos={ratio}, samples={n_samples}")
        datasets[split_name] = IgnitionDataset(
            datacube, indices,
            temporal_context=temporal_context,
            patch_size=patch_size,
            samples_per_epoch=n_samples,
            balance_ratio=ratio,
            spatial_mask=spatial_masks.get(split_name),
            max_fires_per_day=max_fires_per_day,
        )

    return datasets

def create_precomputed_ignition_datasets(datacube, splits, output_dir="data/processed/patches",
                                         temporal_context=3, patch_size=64,
                                         samples_train=2000, samples_val=500,
                                         samples_test=None, balance_ratios=None,
                                         spatial_masks=None, start_indices=None):
    """
    Versión optimizada que pre-calcula parches antes de entrenar.
    Args:
        start_indices (dict): {'train': 0, 'val': 0, ...} para continuar numeración.
    """
    # 1. Crear datasets originales (lentos)
    datasets = create_ignition_datasets(
        datacube, splits, temporal_context,
        patch_size=patch_size,
        samples_train=samples_train,
        samples_val=samples_val,
        samples_test=samples_test,
        balance_ratios=balance_ratios,
        spatial_masks=spatial_masks,
    )

    if start_indices is None:
        start_indices = {k: 0 for k in datasets.keys()}
    
    # 2. Pre-calcular y guardar
    precomputed_datasets = {}
    
    for split_name, dataset in datasets.items():
        split_dir = Path(output_dir) / split_name
        
        # Si ya existen, saltar o continuar
        output_path = Path(split_dir)
        output_path.mkdir(parents=True, exist_ok=True)
              
        current_start_idx = start_indices.get(split_name, 0)
        precompute_patches(dataset, split_dir, start_index=current_start_idx)
            
        # 3. Crear datasets rápidos (esto solo referencia lo que hay en disco)
        # OJO: Si estamos en chunking loop, esto retornará un dataset parcial o incoherente
        # hasta que termine todo. Pero es útil para testear.
        # Asumimos que PrecomputedIgnitionDataset escaneará todo el dir.
        
        # Contamos cuántos archivos hay realmente
        files = list(output_path.glob("patch_*.pt"))
        precomputed_datasets[split_name] = PrecomputedIgnitionDataset( # Asumiendo que existe o es dummy
            split_dir, 
            indices=list(range(len(files)))
        )
        
    return precomputed_datasets
