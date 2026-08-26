import asyncio
import numpy as np
import torch
import sys
from pathlib import Path

sys.path.append(str(Path.cwd()))
from src.api.data_fetcher import get_tensor_for_point
from src.api.inference import predict_ignition

async def test():
    # Mountain point where it was Extreme
    lat, lon = 43.2381, -5.4388
    date = "2026-04-06"
    
    print(f"Testing Point: {lat}, {lon} (Mountain)")
    tensor_np, features = await get_tensor_for_point(lat, lon, date)
    result = await predict_ignition(tensor_np, features)
    
    print(f"\nRESULTADO FINAL:")
    print(f"Probabilidad: {result.get('probability', 0)*100:.2f}%")
    print(f"Riesgo: {result.get('risk_level', 'Unknown')}")

if __name__ == "__main__":
    asyncio.run(test())
