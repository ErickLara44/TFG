import asyncio
import numpy as np
import torch
import sys
from pathlib import Path

# Add the project root to sys.path
sys.path.append(str(Path.cwd()))

from src.api.data_fetcher import get_tensor_for_point
from src.api.inference import predict_ignition

async def test_align():
    # Mountain point where it was Extreme
    lat, lon = 43.2381, -5.4388
    date = "2026-04-06"
    
    print(f"--- VERIFICACIÓN FINAL: Alineación y Normalización Robusta ---")
    tensor_np, features = await get_tensor_for_point(lat, lon, date)
    
    # Check key channels
    # Order: [elev, slope, forest, scrub, agri, roads, popdens, water, t2m, RH, w_spd, precip, NDVI, SWI, FWI, LST, w_dir, holiday]
    # Indices in vars_order (canonical):
    # 0: elev, 9: RH, 14: FWI, 16: w_dir, 17: holiday
    
    print(f"Valores Normalizados (Centro):")
    def p_var(idx, name):
        val = tensor_np[0, 2, idx, 32, 32]
        print(f"  [{idx:2d}] {name:15s}: {val:8.3f}")

    p_var(0, "Elevación")
    p_var(1, "Pendiente")
    p_var(9, "Humedad (RH)")
    p_var(14, "FWI")
    p_var(16, "Viento Dir")
    p_var(17, "Festivo")

    print(f"\nEjecutando Inferencia...")
    result = await predict_ignition(tensor_np, features)
    print(f"Resultado: {result.get('risk_level')} ({result.get('probability')*100:.2f}%)")

if __name__ == "__main__":
    asyncio.run(test_align())
