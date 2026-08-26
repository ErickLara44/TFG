import asyncio
import numpy as np
from src.api.inference import predict_spread
from src.api.data_fetcher import get_spread_tensor_for_point
import nest_asyncio
nest_asyncio.apply()

async def run():
    print("Fetching data...")
    tensor, features = await get_spread_tensor_for_point(42.9749, -5.7219, "2026-04-06")
    print(f"Tensor shape: {tensor.shape}, sum: {tensor.sum()}")
    print("Running inference...")
    result = await predict_spread(tensor, features)
    print("Result:", result)

if __name__ == "__main__":
    asyncio.run(run())
