import torch
import numpy as np
import asyncio
import sys
from pathlib import Path

# Añadir raíz al path
ROOT = Path(__file__).resolve().parent
sys.path.append(str(ROOT))

from src.api.data_fetcher import get_spread_tensor_for_point
from src.api.inference import predict_spread

async def test_spread():
    # Coordenadas: Incendio de Sierra de la Culebra, Zamora (2022)
    # Condiciones extremas: Ola de calor, viento fuerte.
    lat, lon = 41.9, -6.2 
    date = "2022-06-15" 
    
    print(f"\n--- DEBUG PROPAGATION ---")
    print(f"📍 Lat: {lat}, Lon: {lon}, Date: {date}")
    
    try:
        tensor, features = await get_spread_tensor_for_point(lat, lon, date)
        if tensor is None:
            print(f"❌ Error en data fetching: {features}")
            return

        print(f"✅ Tensor construido: {tensor.shape}")
        print(f"🔭 Características detectadas: {features['features']}")

        result = await predict_spread(tensor, features)
        
        if "error" in result:
            print(f"❌ ERROR EN INFERENCIA: {result['error']}")
        else:
            print(f"\n✅ PREDICCIÓN EXITOSA")
            print(f"📈 Probabilidad Máxima en el mapa: {result.get('debug_max_prob'):.4f}")
            print(f"🔥 Píxeles detectados como fuego (>0.5): {result.get('raw_mask_pixels')}")
            print(f"📏 Área estimada: {result.get('area_hectares')} Ha")
            print(f"💨 Rate of Spread (ROS): {result.get('ros_m_min')} m/min")
            
            if result.get('raw_mask_pixels') == 0:
                print("\n⚠️ ALERTA: No se detectó propagación. Posibles causas:")
                print("   1. El umbral (0.6) es demasiado exigente.")
                print("   2. El modelo no detecta condiciones de propagación en esta zona/fecha.")
                print(f"   3. Stats de entrada - Max Tensor Val: {tensor.max()}")

    except Exception as e:
        print(f"💥 ERROR CRÍTICO: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    asyncio.run(test_spread())
