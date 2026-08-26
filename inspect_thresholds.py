import torch
import numpy as np
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent))
from src.api.data_fetcher import get_spread_tensor_for_point
from src.models.prop import RobustFireSpreadModel
import asyncio

async def inspect():
    tensor_np, features = await get_spread_tensor_for_point(41.9, -6.2, "2022-06-15")
    # NOTE: 12 ch para modelo v4 legacy. Actualizar a len(DEFAULT_FEATURE_VARS)+1 tras retrenear.
    model = RobustFireSpreadModel(input_channels=12, hidden_dims=[64, 128])
    model.load_state_dict(torch.load("models/best_convlstm_v4_spread.pth", map_location="cpu", weights_only=True))
    model.eval()
    
    with torch.no_grad():
        out = model(torch.from_numpy(tensor_np))
        if isinstance(out, dict):
            out = out['spread_probability']
        prob = torch.sigmoid(out).squeeze().numpy()
        
    for thresh in [0.8, 0.5, 0.3, 0.1, 0.05, 0.01, 0.001]:
        pixels = (prob > thresh).sum()
        print(f"Umbral {thresh}: {pixels} píxeles ({pixels*0.024:.2f} Ha)")

if __name__ == "__main__":
    asyncio.run(inspect())
