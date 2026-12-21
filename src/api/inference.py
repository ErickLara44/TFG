import torch
import numpy as np
from pathlib import Path
import sys
import os

sys.path.append(str(Path(__file__).resolve().parents[2]))
from src.config import MODEL_SAVE_PATH
from src.features import SPREAD_CHANNELS, N_IGNITION_CHANNELS

# Try to load models lazily to avoid delay at startup if not used
_ignition_model = None
_ignition_meta = None
__spread_model = None

# El numero de canales, el contexto temporal y el umbral los declara el propio
# checkpoint (ver src/train.py::guardar_checkpoint). Antes vivian aqui como
# constantes: IGNITION_NUM_CHANNELS = 18 mientras el fetcher construia 37, y el
# forward reventaba. Una constante que hay que mantener sincronizada con otro
# fichero es una constante que se desincroniza.

# Horizonte de la prediccion de propagacion, EN DIAS.
#
# El modelo se entrena contra is_fire(t+1): un dia. El T=3 que aparece por todo
# el pipeline es el contexto de ENTRADA (tres dias de historia meteorologica),
# y se confundio con el horizonte de SALIDA en dos sitios de este fichero: la
# etiqueta "3-Day Cumulative" del log y el divisor del ROS, que repartia el
# avance del frente entre 4320 minutos en vez de 1440 y devolvia al usuario una
# velocidad tres veces menor que la que el modelo predice.
#
# Si se entrena un modelo con horizonte mayor, este es el unico numero a tocar.
SPREAD_HORIZON_DAYS = 1


def get_ignition_model():
    """Carga el modelo con la arquitectura y las dimensiones que declara el checkpoint."""
    global _ignition_model, _ignition_meta
    if _ignition_model is not None:
        return _ignition_model

    if not MODEL_SAVE_PATH.exists():
        raise RuntimeError(
            f"No se encuentra el checkpoint de ignición en {MODEL_SAVE_PATH}. "
            "Genéralo con: python -m src.train, o apunta la variable de entorno "
            "IGNITION_MODEL_PATH al fichero si está en otro sitio."
        )

    from src.models.ignition import construir_modelo_ignicion

    try:
        ck = torch.load(MODEL_SAVE_PATH, map_location="cpu", weights_only=False)
    except Exception as exc:  # noqa: BLE001 -- torch lanza de todo segun como este roto
        raise RuntimeError(
            f"No se puede leer el checkpoint de ignición {MODEL_SAVE_PATH} "
            f"({type(exc).__name__}). Está dañado o no es un checkpoint."
        ) from exc
    if not isinstance(ck, dict):
        raise RuntimeError(f"{MODEL_SAVE_PATH} no es un checkpoint de src/train.py.")
    # `hidden_dims` entra en la lista de obligatorias: leerlo con
    # `ck.get("hidden_dims", [64, 128])` seria un valor por defecto plausible --
    # justo la arquitectura por defecto del entrenador -- y un checkpoint de otra
    # version reconstruiria el modelo equivocado sin que nada fallase. [R15]
    faltan = [k for k in ("model_state_dict", "umbral", "n_channels",
                          "temporal_context", "hidden_dims") if k not in ck]
    if faltan:
        raise RuntimeError(
            f"{MODEL_SAVE_PATH} no trae {faltan}. Es un checkpoint anterior al "
            f"contrato de src/train.py. Servirlo exigiría inventarse el umbral "
            f"y el número de canales, que es justo el defecto que esto corrige."
        )
    if ck["n_channels"] != N_IGNITION_CHANNELS:
        raise RuntimeError(
            f"El checkpoint declara {ck['n_channels']} canales y el registro "
            f"{N_IGNITION_CHANNELS}. El fetcher construye {N_IGNITION_CHANNELS}: "
            f"el forward fallaría. Reentrena."
        )

    # La arquitectura la declara el checkpoint. Aqui se construia siempre una
    # ConvLSTM: una CNN o una LSTM de las ablaciones no cargaban. Sin la clave,
    # el checkpoint es anterior a las ablaciones y es una ConvLSTM, igual que
    # en `src.train.cargar_checkpoint`.
    #
    # No se importa `cargar_checkpoint` aunque sea el lector de referencia:
    # `src.train` resuelve el directorio de parches al importarse, y la API
    # tiene que servir fechas en vivo con el disco externo desconectado.
    arquitectura = ck.get("arquitectura", "convlstm")
    try:
        model = construir_modelo_ignicion(
            arquitectura, ck["n_channels"], ck["temporal_context"], ck["hidden_dims"])
    except ValueError as exc:
        raise RuntimeError(f"{MODEL_SAVE_PATH}: {exc}") from exc
    try:
        model.load_state_dict(ck["model_state_dict"])
    except RuntimeError as exc:
        raise RuntimeError(
            f"{MODEL_SAVE_PATH} declara la arquitectura '{arquitectura}' pero sus "
            f"pesos no casan con ella (fichero renombrado o parcial de otra corrida)."
        ) from exc
    model.eval()

    _ignition_model = model
    _ignition_meta = {"umbral": float(ck["umbral"]),
                      "cuantiles": dict(ck.get("cuantiles", {})),
                      # Sin la clave, el checkpoint es anterior a 6c75ef5 y se
                      # entreno con el relleno a cero: servirle el de la media
                      # cambiaria sus entradas en mar, borde y dias sin dato.
                      "relleno": ck.get("relleno", "cero"),
                      # Lo mismo con las dos correcciones del 03-12-2026: sin
                      # las claves, el modelo se entreno con CLC_2018 para todos
                      # los anyos y con NDVI y LAI del propio dia.
                      "clc": ck.get("clc", "2018"),
                      "retardo_vegetacion": int(ck.get("retardo_vegetacion", 0))}
    return _ignition_model


def relleno_del_modelo() -> str:
    """Politica de relleno con la que se entreno el modelo servido."""
    get_ignition_model()
    return _ignition_meta["relleno"]


def clc_del_modelo() -> str:
    """Que CORINE leyo el modelo servido: "por_anyo" o "2018"."""
    get_ignition_model()
    return _ignition_meta["clc"]


def retardo_del_modelo() -> int:
    """Con cuantos dias de retardo leyo NDVI y LAI el modelo servido."""
    get_ignition_model()
    return _ignition_meta["retardo_vegetacion"]


def contrato_del_modelo() -> dict:
    """Como hay que leer los datos para el modelo servido.

    Son los argumentos de `get_ignition_tensor`: quien sirve se los pasa tal
    cual, y asi cada modelo recibe sus entradas como las vio al entrenar.
    """
    return {"relleno": relleno_del_modelo(), "clc": clc_del_modelo(),
            "retardo_vegetacion": retardo_del_modelo()}


def nivel_de_riesgo(prob: float, meta: dict) -> str:
    """Bandas derivadas de validación, no de 0,25/0,50/0,75 inventados.

    `umbral` es el punto de operación que maximiza el F1 en validación; por
    debajo, el modelo dice que no. Los cuantiles q90 y q99 son los de la
    distribución de probabilidad sobre validación, así que "Extremo" significa
    "entre el 1% más alto que el modelo ha visto", no un número redondo.
    """
    umbral = float(meta["umbral"])
    q = meta.get("cuantiles", {})
    q90, q99 = q.get("q90"), q.get("q99")

    if prob < umbral:
        return "Bajo"
    if q90 is not None and prob < q90:
        return "Moderado"
    if q99 is not None and prob < q99:
        return "Alto"
    return "Extremo"


def cortes_de(meta: dict) -> dict:
    """Donde empieza cada nivel, en probabilidad. Salen del checkpoint.

    Es lo que la interfaz dibuja: `lib/riesgo.ts` no tiene numeros propios.
    El 16-11-2026 una consulta real dio 0,67; esta API dijo "Moderado" y el
    frontend, con sus 0,25 / 0,50 / 0,75 escritos a mano, habria pintado
    "alto". Dos opiniones sobre donde empieza un nivel son una de mas.

    Sin los dos cuantiles no hay escala que servir, y con cortes que no
    crecen la escala saldria con una banda de ancho negativo: en los dos
    casos se para, en vez de dibujar algo que parece una escala.
    """
    cuantiles = meta.get("cuantiles") or {}
    faltan = [k for k in ("q90", "q99") if cuantiles.get(k) is None]
    if faltan:
        raise RuntimeError(
            f"El checkpoint no trae los cuantiles {faltan} de validación, y sin "
            "ellos no se sabe dónde empiezan «alto» y «extremo». Vuelve a "
            "guardarlo con src/train.py, que los calcula."
        )
    cortes = {"moderado": float(meta["umbral"]),
              "alto": float(cuantiles["q90"]),
              "extremo": float(cuantiles["q99"])}
    if not (0.0 < cortes["moderado"] < cortes["alto"] < cortes["extremo"] < 1.0):
        raise RuntimeError(
            f"Los cortes del checkpoint no crecen entre 0 y 1: {cortes}. La "
            "escala de riesgo no se puede dibujar con ellos."
        )
    return cortes


async def predict_ignition(tensor_np: np.ndarray, features: dict) -> dict:
    """Ejecuta el modelo de ignición sobre el tensor del fetcher."""
    if "error" in features:
        return {"error": features["error"]}

    # Por la misma funcion que las celdas del cuadrado de alrededor, con un
    # lote de 1: asi la central del cuadrado y esta cifra son el mismo numero.
    prob = float(probabilidades_en_lote(tensor_np)[0])

    return {
        "probabilidad": prob,
        "nivel": nivel_servido(prob),
        "cortes": cortes_de(_ignition_meta),
    }


def cortes_servidos() -> dict:
    """Los cortes del modelo servido; lo carga si aun no lo esta.

    `RuntimeError` con su mensaje si el checkpoint no trae los cuantiles (ver
    `cortes_de`). El cuadrado de alrededor lo pregunta ANTES de calcular, para
    no gastar segundos de CPU en algo que no se va a poder servir.
    """
    get_ignition_model()
    return cortes_de(_ignition_meta)


def probabilidades_en_lote(parches: np.ndarray) -> np.ndarray:
    """`(N, T, C, 64, 64)` -> `(N,)` probabilidades del modelo servido.

    En el dispositivo donde este cargado (hoy, CPU). Lo usan la consulta de
    celda, con N = 1, y el cuadrado de alrededor.
    """
    model = get_ignition_model()
    device = next(model.parameters()).device
    entrada = torch.from_numpy(np.ascontiguousarray(parches)).to(device)
    with torch.no_grad():
        logits = model(entrada)["ignition"]
    return torch.sigmoid(logits).cpu().numpy().astype(np.float64)


def nivel_servido(prob: float) -> str:
    """El nivel de `prob` con los cortes del modelo servido, en minuscula.

    En minuscula: es el nombre que la interfaz usa tal cual, como rotulo y
    como nombre del color (`--bajo`, `--moderado`...).
    """
    get_ignition_model()
    return nivel_de_riesgo(prob, _ignition_meta).lower()

def get_spread_model():
    """RETIRADO. Ver docs/auditoria_propagacion.md (auditoria del 23/09/2026).

    Antes cargaba models/best_convlstm_v4_spread.pth dentro de un
    `except Exception` que asignaba `__spread_model = "DUMMY"`, de modo que un
    fallo de carga se convertia en un modelo falso que seguia respondiendo.
    """
    raise RuntimeError(
        "El endpoint de propagacion esta retirado. El checkpoint que servia, "
        "best_convlstm_v4_spread.pth, pierde contra copiar el fuego del dia "
        "anterior: IoU 0,2695 frente a 0,5523 de la persistencia sobre el "
        "dominio que documenta resultados_spread_v1.md. Ademas recibia el "
        "vector viento girado 180 grados, una normalizacion que no coincide en "
        "ninguna variable con la medida del proyecto, y un fire_state "
        "fabricado. Vuelve a habilitarse cuando un modelo bata a su linea base "
        "(AUPRC 0,1616 en test -- xgboost_rico, la mas fuerte de las cinco "
        "en outputs/baselines_spread.json). "
        "El detalle esta en docs/auditoria_propagacion.md."
    )


async def predict_spread(tensor_np: np.ndarray, features: dict) -> dict:
    """
    Runs the spread model inference on the provided features.
    Converts the output mask into a GeoJSON Polygon.
    """
    if "error" in features:
        return {"error": features["error"]}

    # get_spread_model lanza: la propagacion esta retirada y el error debe
    # llegar al llamante, no convertirse en un dict indistinguible de un fallo
    # de red.
    model = get_spread_model()
        
    try:
        device = next(model.parameters()).device
        input_tensor = torch.from_numpy(tensor_np).to(device)
        
        with torch.no_grad():
            channel_maxes = input_tensor.max(dim=0)[0].max(dim=0)[0].max(dim=1)[0].max(dim=1)[0]
            max_idx = torch.argmax(channel_maxes).item()
            
            max_var = SPREAD_CHANNELS[max_idx] if max_idx < len(SPREAD_CHANNELS) else f"Unknown ({max_idx})"
            fwi_norm = input_tensor[0, 2, 8, 32, 32].item() # FWI is channel 8 in Spread
            fire_state_norm = input_tensor[0, 2, 11, 32, 32].item() # Fire state is channel 11

            print("\n[SPREAD DEBUG] --- Datos de Entrada al Modelo (ConvLSTM) ---")
            print(f"  Shape del Tensor    : {input_tensor.shape}")
            print(f"  Rango [Min, Max]    : [{input_tensor.min().item():.4f}, {input_tensor.max().item():.4f}]")
            print(f"  Variable Dominante  : {max_var} (Idx: {max_idx})")
            print(f"  [CANARIO NORM] FWI Norm: {fwi_norm:.4f} | Fire State Norm: {fire_state_norm:.4f}")
            
            # Sum of fire mask across all timesteps and pixels
            fire_sum = input_tensor[:, 2, 11, :, :].sum().item() if input_tensor.shape[1] == 3 else input_tensor[:, 11, :, :].sum().item()
            print(f"  [INTEGRITY] Total Fire Signal (Pixels): {fire_sum:.1f}")
            print("----------------------------------------------------------\n")

            out = model(input_tensor)
            
            if isinstance(out, dict):
                spread_prob = out['spread_probability']
            else:
                spread_prob = out

            # HORIZONTE: UN DIA. El modelo se entrena contra is_fire(t+1) y
            # devuelve (B, 1, H, W) -- sin eje temporal de salida.
            #
            # Aqui habia una rama `if logits.dim() == 5` que tomaba el maximo
            # sobre el tiempo y llamaba al resultado "3-Day Cumulative". Nunca
            # se ejecutaba, porque el modelo devuelve 4 dimensiones, y la
            # etiqueta llegaba igualmente al log y al usuario: el T=3 es el
            # contexto de ENTRADA (tres dias de historia), no tres dias de
            # prediccion. Se retira la rama muerta y se corrige el horizonte.
            # tests/test_spread_outputs.py fija la forma de salida para que, si
            # algun dia el modelo emite una serie temporal, este supuesto salte.
            if spread_prob.dim() != 4:
                raise ValueError(
                    f"spread_probability deberia ser (B, 1, H, W) y llego con "
                    f"{spread_prob.dim()} dimensiones. Si el modelo pasa a emitir "
                    f"un eje temporal, hay que decidir como se acumula y cambiar "
                    f"SPREAD_HORIZON_DAYS: servir esto como un dia seria mentir."
                )

            # Squeeze to get a 2D map (H, W)
            spread_prob_2d = spread_prob.squeeze().cpu().numpy()

            print(f"[SPREAD DEBUG] Prediction Stats (horizonte {SPREAD_HORIZON_DAYS} dia): min={spread_prob_2d.min():.4f}, max={spread_prob_2d.max():.4f}, mean={spread_prob_2d.mean():.4f}")
                
            # Binarize for the area calculation
            mask = (spread_prob_2d > 0.5).astype(np.uint8)
            
        # Convert map to GeoJSON drawing exact model pixels (1x1 km squares)
        geojson_polygon = []
        cell_bounds = features.get("cell_bounds", [])
        
        if len(cell_bounds) == 5:
            lats = [c[0] for c in cell_bounds[:-1]]
            lons = [c[1] for c in cell_bounds[:-1]]
            min_lat, max_lat = min(lats), max(lats)
            min_lon, max_lon = min(lons), max(lons)
            
            lat_step = (max_lat - min_lat) / 64.0
            lon_step = (max_lon - min_lon) / 64.0
            
            for y_idx in range(64):
                for x_idx in range(64):
                    if mask[y_idx, x_idx] == 1:
                        # y_idx=0 is top (max_lat). y_idx increases downwards.
                        pixel_max_lat = max_lat - (y_idx * lat_step)
                        pixel_min_lat = pixel_max_lat - lat_step
                        pixel_min_lon = min_lon + (x_idx * lon_step)
                        pixel_max_lon = pixel_min_lon + lon_step
                        
                        poly = [
                            [float(pixel_min_lon), float(pixel_max_lat)], # top left
                            [float(pixel_max_lon), float(pixel_max_lat)], # top right
                            [float(pixel_max_lon), float(pixel_min_lat)], # bottom right
                            [float(pixel_min_lon), float(pixel_min_lat)], # bottom left
                            [float(pixel_min_lon), float(pixel_max_lat)]  # close loop
                        ]
                        geojson_polygon.append(poly)
                        
        # CALCULATE AREA: Only count each pixel once
        pixels_burned = int(mask.sum())
        # 1 pixel = 1km x 1km = 1,000,000 m2 = 100 hectares
        area_hectares = pixels_burned * 100
        
        # --- Cálculo del Rate of Spread (ROS) ---
        # Area en metros cuadrados: Ha * 10000
        area_m2 = area_hectares * 10000
        # Asumiendo propagación cuasi-circular: Área = PI * R^2 -> R = sqrt(Area / PI)
        radio_final_m = (area_m2 / 3.14159) ** 0.5

        # El área de ignición inicial era un cuadrado de 5x5 píxeles = 25 píxeles = 2500 Ha = 25000000 m2
        radio_inicial_m = (25 * 1000000 / 3.14159) ** 0.5

        # Distancia de avance del frente de llamas
        avance_frente_m = max(0, radio_final_m - radio_inicial_m)

        # El horizonte es de UN dia, no de tres. Ver SPREAD_HORIZON_DAYS.
        duracion_minutos = SPREAD_HORIZON_DAYS * 24 * 60
        ros_m_min = avance_frente_m / duracion_minutos if duracion_minutos > 0 else 0

        return {
            "geojson_polygon": geojson_polygon,
            "area_hectares": round(area_hectares, 2),
            "ros_m_min": round(ros_m_min, 2),
            # El frontend necesita saber a cuantos dias corresponde el poligono
            # para no volver a etiquetarlo por su cuenta.
            "horizon_days": SPREAD_HORIZON_DAYS,
            "raw_mask_pixels": pixels_burned,
            "debug_max_prob": float(spread_prob.max().item())
        }
            
    except Exception as e:
        print(f"Error executing spread model: {e}")
        return {"error": str(e)}
