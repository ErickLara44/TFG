import logging
import traceback

import httpx
from fastapi import FastAPI
import os

from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from . import alrededor
from . import consulta
from . import firms_live
from .data_fetcher import get_spread_tensor_for_point
from .inference import get_spread_model, predict_spread

app = FastAPI(title="IberFire API", description="API para predicción de ignición y propagación de incendios en España.")

# Los dos nombres del mismo servidor de Next.js: quien abre 127.0.0.1:3000 en
# vez de localhost:3000 tiene otro origen, y sin el segundo el navegador
# bloquea la respuesta y la web dice que la API no responde.
ORIGENES_POR_DEFECTO = ["http://localhost:3000", "http://127.0.0.1:3000"]


def origenes_permitidos(valor: str | None) -> list[str]:
    """Los origenes desde los que la web puede llamar a la API.

    Por defecto, el puerto 3000. Si ese puerto lo ocupa otra cosa y la web se
    sirve en otro, se dan en IBERFIRE_WEB_ORIGINS separados por comas
    (`http://localhost:3100,http://127.0.0.1:3100`). Una variable vacia no
    deja la API sin origenes: vale lo de por defecto.
    """
    dados = [o.strip().rstrip("/") for o in (valor or "").split(",")]
    dados = [o for o in dados if o]
    return dados or list(ORIGENES_POR_DEFECTO)


# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=origenes_permitidos(os.environ.get("IBERFIRE_WEB_ORIGINS")),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_registro = logging.getLogger("iberfire.api")

# Lo que ve el usuario ante un fallo que nadie esperaba. Sin el texto de la
# excepcion: puede llevar cualquier cosa, incluida la URL de FIRMS con su clave.
FALLO_IMPREVISTO = (
    "La API ha tenido un fallo imprevisto con esta consulta (queda anotado en "
    "su consola). Repite la consulta; si sigue fallando, mira ese registro."
)


def _registrar_imprevisto(endpoint: str, exc: Exception) -> None:
    """Anota el tipo de la excepcion y los marcos de la traza, SIN su mensaje.

    El mensaje de una excepcion de red lleva la URL de la peticion, y la de
    FIRMS lleva FIRMS_MAP_KEY. Los marcos solo traen fichero, linea, funcion y
    el texto de esa linea de codigo: ningun valor.
    """
    marcos = "".join(traceback.format_list(traceback.extract_tb(exc.__traceback__)))
    _registro.error("Fallo imprevisto en %s: %s (mensaje omitido)\n%s",
                    endpoint, type(exc).__name__, marcos)


class IgnitionRequest(BaseModel):
    lat: float
    lon: float
    date: str

class AlrededorRequest(IgnitionRequest):
    # La pestaña que pide, para que un cuadrado nuevo deje a medias solo el
    # anterior de esa misma pestaña. Opcional: una web anterior no lo manda.
    cliente: str = Field(default="", max_length=64)

class SpreadRequest(BaseModel):
    lat: float
    lon: float
    date: str

@app.get("/")
def read_root():
    return {"message": "Welcome to IberFire API"}

@app.post("/predict/ignition")
async def ignition(req: IgnitionRequest):
    """`date` es el dia PARA EL QUE se predice. Ver src/api/consulta.py."""
    print(f"\n[API REQUEST] Modelo Ignición -> Fecha: {req.date} | Lat: {req.lat:.4f} | Lon: {req.lon:.4f}")
    try:
        respuesta = await consulta.responder_ignicion(req.lat, req.lon, req.date)
    except Exception as exc:  # noqa: BLE001 -- la frontera: un 500 llega sin CORS
        # Starlette emite el 500 sin cabeceras CORS: el navegador lo ve como
        # un fallo de red y la web diria que la API no responde.
        _registrar_imprevisto("/predict/ignition", exc)
        return {"error": FALLO_IMPREVISTO}
    if "error" in respuesta:
        print(f"[API RESPONSE] aviso: {respuesta['error']}")
    else:
        print(f"[API RESPONSE] p={respuesta['probabilidad']:.4f} ({respuesta['nivel']}) | "
              f"ruta: {respuesta['ruta']} | ventana hasta {respuesta['ultimo_dia_ventana']} | "
              f"celda ({respuesta['celda']['fil']}, {respuesta['celda']['col']})")
    return respuesta

@app.post("/predict/ignition/alrededor")
async def ignition_alrededor(req: AlrededorRequest):
    """El cuadrado de 11 x 11 km alrededor del punto. Ver src/api/alrededor.py."""
    print(f"\n[API REQUEST] Alrededor -> Fecha: {req.date} | Lat: {req.lat:.4f} | Lon: {req.lon:.4f}")
    try:
        respuesta = await alrededor.responder_alrededor(req.lat, req.lon, req.date,
                                                        cliente=req.cliente)
    except Exception as exc:  # noqa: BLE001 -- la frontera, como en /predict/ignition
        _registrar_imprevisto("/predict/ignition/alrededor", exc)
        return {"error": FALLO_IMPREVISTO}
    if "error" in respuesta:
        print(f"[API RESPONSE] alrededor, aviso: {respuesta['error']}")
    else:
        evaluadas = sum(c["probabilidad"] is not None for c in respuesta["celdas"])
        print(f"[API RESPONSE] alrededor: {evaluadas} de {len(respuesta['celdas'])} celdas "
              f"evaluadas | ruta: {respuesta['ruta']} | centro "
              f"({respuesta['centro']['fil']}, {respuesta['centro']['col']})")
    return respuesta

@app.post("/predict/spread")
async def spread(req: SpreadRequest):
    print(f"\n[API REQUEST] Modelo Propagación -> Fecha: {req.date} | Lat: {req.lat:.4f} | Lon: {req.lon:.4f}")

    # El modelo de propagación está retirado: se contesta eso antes de pedir
    # nada (ni meteorología ni datos), con el mismo texto de get_spread_model.
    try:
        get_spread_model()
    except RuntimeError as exc:
        return {"error": str(exc)}

    # Validation 1: Geographical Box (Iberian Peninsula)
    if not (35.0 <= req.lat <= 44.0) or not (-10.0 <= req.lon <= 5.0):
        return {"error": "Las coordenadas ingresadas están fuera de la Península Ibérica."}
        
    # 1. Fetch features and build tensor
    try:
        tensor_np, features = await get_spread_tensor_for_point(req.lat, req.lon, req.date)
    except httpx.HTTPError as exc:
        print(f"[API ERROR] Open-Meteo no respondió (propagación): {exc}")
        return {"error": consulta.SIN_METEO}
    if "error" in features:
        return features
        
    # 2. Predict spread polygon
    result = await predict_spread(tensor_np, features)
    
    final_response = {
        **result,
        "cell_bounds": features.get("cell_bounds", []),
        "features": features.get("features", {}),
        "x_3035": features.get("x_3035"),
        "y_3035": features.get("y_3035"),
    }

    import json
    print("\n[API RESPONSE] --- Datos Enviados al Frontend (Propagación) ---")
    print(json.dumps({k:v for k,v in final_response.items() if k != "geojson_polygon"}, indent=2))
    print("-------------------------------------------------------------\n")

    return final_response


@app.get("/fires/active")
async def fires_active():
    """Anomalias termicas de las ultimas 24 h. Capa de contexto, no prediccion.

    La clave de FIRMS no puede viajar al navegador, asi que la llamada sale de
    aqui. El rotulo tambien: lo que se sirve son anomalias termicas, no
    incendios -- el filtro de fuego de vegetacion no existe en el NRT.
    """
    try:
        focos = await firms_live.focos_activos()
    except RuntimeError as exc:
        return {"error": str(exc)}
    except httpx.HTTPError as exc:
        # Solo el tipo: el texto de un httpx.HTTPStatusError lleva la URL de la
        # peticion, y la URL lleva FIRMS_MAP_KEY.
        print(f"[API ERROR] FIRMS no respondio: {type(exc).__name__}")
        return {"error": "El servicio de detecciones (NASA FIRMS) no está disponible ahora mismo."}
    except Exception as exc:  # noqa: BLE001 -- la frontera: un 500 llega sin CORS
        _registrar_imprevisto("/fires/active", exc)
        return {"error": FALLO_IMPREVISTO}

    return {
        "focos": focos,
        "sensor": firms_live.SENSOR,
        "ventana_horas": firms_live.DIAS * 24,
        "rotulo": firms_live.ROTULO,
    }
