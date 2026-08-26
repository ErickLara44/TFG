import torch
import numpy as np
import sys
import os

# Añadir el root al path
sys.path.append(os.getcwd())

from src.api.data_fetcher import get_spread_tensor_for_point

async def benchmark():
    lat, lon = 41.9, -6.2 # Zamora 2022
    date_str = "2022-06-15"
    
    print(f"📊 Ejecutando benchmark histórico para Zamora ({date_str})...")
    
    # 1. Obtener tensor (12 canales por defecto actualmente en tu fetcher)
    tensor_np, features = await get_spread_tensor_for_point(lat, lon, date_str)
    
    print("\n🔍 Probando con ConvLSTM (v4) original...")
    from src.models.prop import RobustFireSpreadModel

    # NOTE: 12 ch para modelo v4 legacy. Actualizar a len(DEFAULT_FEATURE_VARS)+1 tras retrenear.
    model_conv = RobustFireSpreadModel(input_channels=12, hidden_dims=[64, 128])
    try:
        sd = torch.load("models/best_convlstm_v4_spread.pth", map_location="cpu", weights_only=True)
        # If the state dict is nested under 'model_state_dict', extract it
        if 'model_state_dict' in sd:
            state_dict = sd['model_state_dict']
        else:
            state_dict = sd
            
        model_conv.load_state_dict(state_dict)
        model_conv.eval()
        print("   Pesos de ConvLSTM cargados correctamente.")
        
        with torch.no_grad():
            x = torch.from_numpy(tensor_np)
            print(f"   Tensor input shape: {x.shape}")
            out = model_conv(x)
            if isinstance(out, dict): 
                out = out['spread_probability']
            else:
                out = torch.sigmoid(out) # Aplicar sigmoide si devuelve logits
                
            prob_conv = out.max().item()
            print(f"   🔥 Max Prob ConvLSTM: {prob_conv:.4f}")
            print(f"   Media Prob ConvLSTM: {out.mean().item():.4f}")
            
    except Exception as e:
        print(f"   Error cargando/ejecutando ConvLSTM: {e}")

if __name__ == "__main__":
    import asyncio
    asyncio.run(benchmark())
