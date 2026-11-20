import httpx
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from . import consulta
from . import firms_live
from .data_fetcher import get_spread_tensor_for_point
from .inference import predict_spread

# Mensaje devuelto cuando Open-Meteo falla (timeout, caído, error HTTP).
# fetch_climate_window ya no absorbe estos fallos en un registro plausible
# (eso era el propio patrón que este proyecto está eliminando); el punto
# donde SÍ deben convertirse en algo legible para el frontend es aquí, en
# el borde de la API -- no antes. [F-07]
_WEATHER_UNAVAILABLE = "El servicio meteorológico (Open-Meteo) no está disponible ahora mismo. Inténtalo de nuevo en unos minutos."

app = FastAPI(title="IberFire API", description="API para predicción de ignición y propagación de incendios en España.")

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    # Los dos nombres del mismo servidor de desarrollo de Next.js: quien abre
    # 127.0.0.1:3000 en vez de localhost:3000 tiene otro origen, y sin el
    # segundo el navegador bloquea la respuesta y la web dice que la API no
    # responde.
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class IgnitionRequest(BaseModel):
    lat: float
    lon: float
    date: str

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
    respuesta = await consulta.responder_ignicion(req.lat, req.lon, req.date)
    if "error" in respuesta:
        print(f"[API RESPONSE] aviso: {respuesta['error']}")
    else:
        print(f"[API RESPONSE] p={respuesta['probabilidad']:.4f} ({respuesta['nivel']}) | "
              f"ruta: {respuesta['ruta']} | ventana hasta {respuesta['ultimo_dia_ventana']} | "
              f"celda ({respuesta['celda']['fil']}, {respuesta['celda']['col']})")
    return respuesta

@app.post("/predict/spread")
async def spread(req: SpreadRequest):
    print(f"\n[API REQUEST] Modelo Propagación -> Fecha: {req.date} | Lat: {req.lat:.4f} | Lon: {req.lon:.4f}")
    
    # Validation 1: Geographical Box (Iberian Peninsula)
    if not (35.0 <= req.lat <= 44.0) or not (-10.0 <= req.lon <= 5.0):
        return {"error": "Las coordenadas ingresadas están fuera de la Península Ibérica."}
        
    # 1. Fetch features and build tensor
    try:
        tensor_np, features = await get_spread_tensor_for_point(req.lat, req.lon, req.date)
    except httpx.HTTPError as exc:
        print(f"[API ERROR] Open-Meteo no respondió (propagación): {exc}")
        return {"error": _WEATHER_UNAVAILABLE}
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

    return {
        "focos": focos,
        "sensor": firms_live.SENSOR,
        "ventana_horas": firms_live.DIAS * 24,
        "rotulo": firms_live.ROTULO,
    }
