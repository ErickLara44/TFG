import asyncio
import numpy as np
import sys
from pathlib import Path

# Add project root to path
sys.path.append(str(Path.cwd()))

from src.api.data_fetcher import get_tensor_for_point
import nest_asyncio

nest_asyncio.apply()

async def debug():
    lat, lon = 43.2381, -5.4388  # Mountain point (Extreme)
    date = "2026-04-06"
    
    print(f"--- Debugging Ignition Tensor ---")
    print(f"Target: Lat={lat}, Lon={lon}, Date={date}")
    
    try:
        tensor, features = await get_tensor_for_point(lat, lon, date)
        
        vars_order = [
             'elevation_mean', 'slope_mean', 'CLC_2018_forest_proportion', 
             'CLC_2018_scrub_proportion', 'CLC_2018_agricultural_proportion', 
             'dist_to_roads_mean', 'popdens_2018', 'is_waterbody', 
             't2m_mean', 'RH_min', 'wind_speed_mean', 'total_precipitation_mean', 
             'NDVI', 'SWI_010', 'FWI', 'LST', 'is_holiday', 'wind_direction_mean'
        ]
        
        print(f"Tensor Shape: {tensor.shape}")
        
        # Check center pixel
        center_vals = tensor[2, :, 32, 32]
        
        max_val = -1e9
        max_idx = -1
        
        print("\nChannel values at T=2, center(32,32):")
        for i, var in enumerate(vars_order):
            val = center_vals[i]
            print(f"{i:2d} | {var:32s} | {val:8.4f}")
            if abs(val) > abs(max_val):
                max_val = val
                max_idx = i
        
        real_max = tensor.max()
        real_min = tensor.min()
        print(f"\nFull Tensor Max: {real_max:.4f}")
        print(f"Full Tensor Min: {real_min:.4f}")
        
        max_indices = np.where(tensor == real_max)
        if len(max_indices[1]) > 0:
            ch = max_indices[1][0]
            print(f"Global MAX found in Channel {ch} ({vars_order[ch]})")

    except Exception as e:
        print(f"Error during execution: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    asyncio.run(debug())
