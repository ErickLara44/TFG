import torch
import numpy as np
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.data.dataset_patch import PatchDataset
from src.models.prop import RobustFireSpreadModel

# Variables
CHANNELS = [
    'elevation_mean', 'slope_mean',
    'wind_u', 'wind_v',
    'hydric_stress',
    'solar_risk',
    'CLC_current_forest_proportion', 
    'CLC_current_scrub_proportion',
    'FWI', 'NDVI',
    'dist_to_roads_mean'
]

STATS = {
    'elevation_mean': {'mean': 554.24, 'std': 418.34},
    'slope_mean': {'mean': 8.31, 'std': 6.72},
    'wind_u': {'mean': 0.0, 'std': 5.0}, 
    'wind_v': {'mean': 0.0, 'std': 5.0},
    'hydric_stress': {'mean': 0.0, 'std': 10.0},
    'solar_risk': {'mean': 15.0, 'std': 10.0},
    'CLC_current_forest_proportion': {'mean': 0.24, 'std': 0.32},
    'CLC_current_scrub_proportion': {'mean': 0.23, 'std': 0.31},
    'FWI': {'mean': 14.09, 'std': 16.41},
    'NDVI': {'mean': 0.47, 'std': 0.18},
    'dist_to_roads_mean': {'mean': 1.22, 'std': 1.28}
}

def normalize_batch(x):
    device = x.device
    means = []
    stds = []
    
    for ch_name in CHANNELS:
        s = STATS.get(ch_name, {'mean': 0.0, 'std': 1.0})
        means.append(s['mean'])
        stds.append(s['std'])
            
    means.append(0.0)
    stds.append(1.0)
    
    mean_tensor = torch.tensor(means, device=device).view(1, 1, -1, 1, 1)
    std_tensor = torch.tensor(stds, device=device).view(1, 1, -1, 1, 1)
    std_tensor = torch.where(std_tensor == 0, torch.ones_like(std_tensor), std_tensor)
    
    return (x - mean_tensor) / std_tensor

device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
ds = PatchDataset("data/processed/patches/spread_224/test")
in_channels = len(CHANNELS) + 1
model = RobustFireSpreadModel(input_channels=in_channels, hidden_dims=[64, 128]).to(device)
model.load_state_dict(torch.load("models/best_spread_model.pth", map_location=device))
model.eval()

# Let's test on sample 120 and 122
for idx in [120, 122, 123]:
    x, y = ds[idx]
    x_tensor = x.unsqueeze(0).to(device)
    x_tensor = normalize_batch(x_tensor)
    
    with torch.no_grad():
        outputs = model(x_tensor)
        pred = outputs['spread_probability'] if isinstance(outputs, dict) else outputs
        
    p = pred.squeeze().cpu().numpy()
    target_sum = y.sum().item()
    print(f"Sample {idx}: Target fire pixels: {target_sum}")
    print(f"  Max prob: {p.max():.4f}, Min: {p.min():.4f}, Mean: {p.mean():.4f}")
    print(f"  Pixels > 0.1: {(p > 0.1).sum()}")
    print(f"  Pixels > 0.3: {(p > 0.3).sum()}")
    print(f"  Pixels > 0.5: {(p > 0.5).sum()}")
    print("-" * 30)

