import torch
import numpy as np
from pathlib import Path
import sys
import os

sys.path.append(str(Path(__file__).resolve().parents[2]))
from src.config import MODEL_SAVE_PATH

# Try to load models lazily to avoid delay at startup if not used
__ignition_model = None

def get_ignition_model():
    global __ignition_model
    if __ignition_model is None:
        try:
            if MODEL_SAVE_PATH.exists():
                print(f"Loading Ignition model from {MODEL_SAVE_PATH}")
                from src.models.ignition import RobustFireIgnitionModel
                
                # Instantiate model (using the known parameters from training)
                model = RobustFireIgnitionModel(
                    num_input_channels=18, 
                    temporal_context=3, 
                    hidden_dims=[64, 128], 
                    dropout=0.2
                )
                
                checkpoint = torch.load(MODEL_SAVE_PATH, map_location="cpu", weights_only=False)
                if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                    model.load_state_dict(checkpoint['model_state_dict'])
                elif isinstance(checkpoint, dict) and not any(k.startswith('multi_scale_lstm') for k in checkpoint.keys()):
                    # Could be a different format, but let's assume it has layers if it has 'multi_scale_lstm'
                    pass
                else:
                    # Direct state dict
                    model.load_state_dict(checkpoint)
                
                model.eval()
                __ignition_model = model
            else:
                print(f"Warning: Model not found at {MODEL_SAVE_PATH}. Using dummy model.")
                __ignition_model = "DUMMY"
        except Exception as e:
            print(f"Error loading model: {e}")
            __ignition_model = "DUMMY"
    return __ignition_model

async def predict_ignition(tensor_np: np.ndarray, features: dict) -> dict:
    """
    Runs the ignition model inference on the provided features and spatial tensor.
    """
    if "error" in features:
        return {"error": features["error"]}

    model = get_ignition_model()
    
    prob = 0.0
    risk = "Unknown"
    
    if hasattr(model, "forward"):
        try:
            device = next(model.parameters()).device
            input_tensor = torch.from_numpy(tensor_np).to(device)
            
            # --- DEBUG LOGGING ---
            print("\n[INFERENCE DEBUG] --- Datos de Entrada al Modelo ---")
            print(f"  Shape del Tensor    : {input_tensor.shape}")
            print(f"  Rango de Valores    : Min: {input_tensor.min():.4f} | Max: {input_tensor.max():.4f}")
            print(f"  Media Global        : {input_tensor.mean():.4f}")
            print(f"  Variables Extraídas : {list(features.get('features', {}).keys())}")
            # print(f"  Coord X/Y (3035)    : {features.get('x_3035')}, {features.get('y_3035')}")
            print("----------------------------------------------------\n")
            # ---------------------
            
            # The model is ConvLSTM (or similar). It takes (1, 3, 18, 64, 64).
            
            with torch.no_grad():
                out = model(input_tensor)
                
                # The robust model returns a dict with 'ignition' logits
                if isinstance(out, dict) and 'ignition' in out:
                    val = out['ignition'].item()
                elif isinstance(out, tuple) or isinstance(out, list):
                    val = out[0].item()
                else:
                    val = out.item()
                
                # Output logits need sigmoid to become probability [0, 1]
                prob = float(torch.sigmoid(torch.tensor(val)).item())
                
            if prob < 0.2:
                risk = "Low"
            elif prob < 0.5:
                risk = "Moderate"
            elif prob < 0.8:
                risk = "High"
            else:
                risk = "Extreme"
                
            print(f"[INFERENCE DEBUG] Logit en Bruto: {val:.4f} -> Probabilidad: {prob*100:.2f}% ({risk})")
                
        except Exception as e:
            print(f"Error executing model pass: {e}")
            return {"error": str(e)}
            
    return {
        "probability": float(prob),
        "risk_level": risk,
    }

async def predict_spread(features: dict, duration_hours: int) -> dict:
    """
    Runs the spread model inference on the provided features.
    TODO: Load actual PyTorch model and generate spread mask.
    """
    # Mock inference response
    return {
        "geojson_polygon": [],  # Will contain GeoJSON coordinates
        "area_hectares": 15.4
    }
