import asyncio
import numpy as np
import torch
import sys
from pathlib import Path
import shap

# Add the project root to sys.path
sys.path.append(str(Path.cwd()))

from src.api.data_fetcher import get_tensor_for_point
from src.api.inference import get_ignition_model

async def test_shap():
    # Mountain point where it was Extreme
    lat, lon = 43.2381, -5.4388
    date = "2026-04-06"
    
    print(f"Analyzing SHAP for Point: {lat}, {lon} (Mountain)")
    tensor_np, _ = await get_tensor_for_point(lat, lon, date)
    model = get_ignition_model()
    
    # model input shape: (B, T, C, H, W) -> (1, 3, 18, 64, 64)
    input_tensor = torch.from_numpy(tensor_np).to("cpu")
    
    # We need a background dataset for SHAP or use GradientExplainer
    # For now, let's just see the logit value and look at raw features
    model.eval()
    with torch.no_grad():
        out = model(input_tensor)
        if isinstance(out, dict):
            logit = out['ignition'].item()
        else:
            logit = out.item()
    
    print(f"Logit: {logit:.4f} -> Prob: {torch.sigmoid(torch.tensor(logit)).item()*100:.2f}%")
    
    vars_order = [
         'elevation', 'slope', 'forest', 'scrub', 'agri', 
         'roads', 'popdens', 'water', 't2m', 'RH', 
         'wind_spd', 'precip', 'NDVI', 'SWI', 'FWI', 'LST', 'is_holiday', 'wind_dir'
    ]
    
    # Let's check the center pixel values
    center_vals = tensor_np[0, :, 18, 32, 32] # Wait, shape is (1, 3, 18, 64, 64) - NO.
    # tensor_np from get_tensor_for_point is (T, C, 64, 64) -> (3, 18, 64, 64)
    # The predict_ignition function expects (1, 3, 18, 64, 64).
    
    print("\nNormalized Center Features (T=2):")
    for i, var in enumerate(vars_order):
        val = tensor_np[2, i, 32, 32]
        print(f"{i:2d} | {var:15s} | {val:8.3f}")

if __name__ == "__main__":
    asyncio.run(test_shap())
