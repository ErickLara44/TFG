import asyncio
from src.api.data_fetcher import get_ignition_tensor_for_point, IGNITION_CHANNELS, IGNITION_STATS
import nest_asyncio
nest_asyncio.apply()

async def run():
    lat = 43.2381
    lon = -5.4388
    date = "2026-04-06"
    print(f"Testing {lat}, {lon}...")
    tensor, features = await get_ignition_tensor_for_point(lat, lon, date)
    
    means = [IGNITION_STATS.get(ch, {'mean':0})['mean'] for ch in IGNITION_CHANNELS]
    stds = [IGNITION_STATS.get(ch, {'std':1})['std'] for ch in IGNITION_CHANNELS]
    
    # Let's see the scaled value in the center pixel for each channel
    for i, ch in enumerate(IGNITION_CHANNELS):
        # ignition tensor shape is (1, 3, 12, 64, 64) OR wait, SwinV2 expects (1, 3, 18? No, Ignition has 12 channels per time step)
        # Wait, the log says: Tensor Shape: [1, 3, 18, 64, 64]!
        print(f"Ch {i:02d} ({ch}): Center Scaled Val: {tensor[0, 2, i, 32, 32]:.4f}")

if __name__ == "__main__":
    asyncio.run(run())
