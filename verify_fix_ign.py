import asyncio
import numpy as np
import torch
import sys
from pathlib import Path

# Add the project root to sys.path
sys.path.append(str(Path.cwd()))

from src.api.data_fetcher import get_tensor_for_point
from src.api.inference import predict_ignition

async def test_point(lat, lon, label):
    date = "2026-04-06"
    print(f"\n--- Probando punto: {label} ({lat}, {lon}) ---")
    
    try:
        tensor_np, features = await get_tensor_for_point(lat, lon, date)
        result = await predict_ignition(tensor_np, features)
        
        prob = result.get('probability', 0.0)
        risk = result.get('risk_level', 'Unknown')
        
        print(f"Probabilidad: {prob*100:.2f}%")
        print(f"Nivel de Riesgo: {risk}")
        
        # Check tensor range
        print(f"Rango Tensor entrada: Min={tensor_np.min():.4f}, Max={tensor_np.max():.4f}")
        
    except Exception as e:
        print(f"Error en {label}: {e}")

async def main():
    # Mountain point (Picos de Europa area)
    await test_point(43.2381, -5.4388, "MONTAÑA (Picos)")
    # Coast point (Gijón)
    await test_point(43.5247, -5.6813, "COSTA (Gijón)")

if __name__ == "__main__":
    asyncio.run(main())
