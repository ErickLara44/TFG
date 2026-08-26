import asyncio
import numpy as np
import torch
from src.api.data_fetcher import get_tensor_for_point
import nest_asyncio
import pickle
from pathlib import Path

nest_asyncio.apply()

async def debug():
    # Path coordinates from user log (Léon/Asturias area)
    lat, lon = 43.2381, -5.4388
    date = "2026-04-06"
    
    print(f"Debugging Ignition Tensor for Lat: {lat}, Lon: {lon}, Date: {date}")
    
    # Replication of main.py call
    tensor, features = await get_tensor_for_point(lat, lon, date)
    
    vars_order = [
         'elevation_mean', 'slope_mean', 'CLC_2018_forest_proportion', 
         'CLC_2018_scrub_proportion', 'CLC_2018_agricultural_proportion', 
         'dist_to_roads_mean', 'popdens_2018', 'is_waterbody', 
         't2m_mean', 'RH_min', 'wind_speed_mean', 'total_precipitation_mean', 
         'NDVI', 'SWI_010', 'FWI', 'LST', 'is_holiday', 'wind_direction_mean'
    ]
    
    print(f"Tensor Shape: {tensor.shape}")
    # tensor shape is (T, C, H, W) -> (3, 18, 64, 64)
    # Let's check variables at center pixel (32, 32)
    center_vals = tensor[2, :, 32, 32]
    
    print("\nChannel-wise values at center pixel:")
    for i, var in enumerate(vars_order):
        val = center_vals[i]
        print(f"Ch {i:02d} | {var:35s} | Normalized: {val:8.4f}")
        
    print(f"\nGlobal Max in tensor: {tensor.max():.4f}")
    print(f"Global Min in tensor: {tensor.min():.4f}")
    
    # Identify which channel has the max
    # tensor is (3, 18, 64, 64)
    max_val = tensor.max()
    indices = np.where(tensor == max_val)
    if len(indices[1]) > 0:
        max_ch_idx = indices[1][0]
        print(f"\nMax value {max_val:.4f} found in Channel {max_ch_idx}: {vars_order[max_ch_idx]}")

if __name__ == "__main__":
    asyncio.run(debug())
