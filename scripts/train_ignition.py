import sys
import os
import torch
from torch.utils.data import DataLoader
import argparse
from pathlib import Path

# Agregar raíz del proyecto al path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.models.ignition import RobustFireIgnitionModel, train_robust_ignition_model, analyze_ignition_shap
from src.data.data_ignition_improved import DEFAULT_FEATURE_VARS, PrecomputedIgnitionDataset

def main():
    parser = argparse.ArgumentParser(description="Entrenar modelo de ignición (ConvLSTM)")
    parser.add_argument("--data_dir", type=str, default="data/processed/patches_temporal_strict", help="Directorio con parches pre-calculados")
    parser.add_argument("--epochs", type=int, default=30, help="Número de épocas")
    parser.add_argument("--batch_size", type=int, default=16, help="Tamaño de batch")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--convlstm_hidden", nargs='+', type=int, default=[64, 128], help="Dimensiones ocultas de ConvLSTM")
    parser.add_argument("--device", type=str, default="auto", help="Dispositivo (cpu, cuda, mps, auto)")
    parser.add_argument("--dropout", type=float, default=0.2, help="Dropout rate (default: 0.2)")
    parser.add_argument("--pos_weight", type=float, default=None, help="Peso manual para clase positiva (default: Auto)")
    parser.add_argument("--num_workers", type=int, default=2, help="Número de workers para DataLoader")
    parser.add_argument("--analyze_shap", action="store_true", help="Realizar análisis SHAP al finalizar")
    parser.add_argument("--augment", action="store_true", help="Aplicar Data Augmentation")
    parser.add_argument("--hnm", action="store_true", help="Aplicar Hard Negative Mining (OHEM)")
    
    args = parser.parse_args()
    
    # 1. Cargar Datasets Pre-calculados
    # PrecomputedIgnitionDataset escanea los archivos .pt en el directorio
    
    train_dir = Path(args.data_dir) / 'train'
    val_dir = Path(args.data_dir) / 'val'
    test_dir = Path(args.data_dir) / 'test' # Opcional si existe
    
    if not train_dir.exists() or not val_dir.exists():
        print(f"❌ Error: No se encontraron los directorios de datos en {args.data_dir}")
        print("   Asegúrate de haber ejecutado 'scripts/precompute_data.py'")
        sys.exit(1)
        
    print(f"📂 Cargando datos desde: {args.data_dir}")
    
    # Listar archivos para crear índices
    train_files = sorted(list(train_dir.glob("patch_*.pt")))
    val_files = sorted(list(val_dir.glob("patch_*.pt")))
    
    # Extraer índices reales de los nombres de archivo (patch_123.pt -> 123)
    def get_indices(files):
        indices = []
        for f in files:
            try:
                idx = int(f.stem.split('_')[1])
                indices.append(idx)
            except (IndexError, ValueError):
                continue
        return sorted(indices)

    train_indices = get_indices(train_files)
    val_indices = get_indices(val_files)
    
    if len(train_files) == 0:
        print("❌ Error: No hay parches de entrenamiento.")
        sys.exit(1)
        
    # Calcular estadísticas (mean, std) para normalización
    # Esto es costoso si leemos todos, así que leemos una muestra
    print("📊 Calculando estadísticas de normalización (muestreo rápido)...")
    sample_stats = {'mean': None, 'std': None}
    
    # Dataset temporal para stats
    temp_ds = PrecomputedIgnitionDataset(train_dir, indices=list(range(min(100, len(train_files)))))
    temp_loader = DataLoader(temp_ds, batch_size=10, shuffle=False)
    
    # Calcular media y std por canal
    # x shape: (B, T, C, H, W) -> (B*T*H*W, C)
    pixel_sum = 0
    pixel_sq_sum = 0
    num_pixels = 0
    
    for x, _ in temp_loader:
        # x: (B, T, C, H, W)
        B, T, C, H, W = x.shape
        x_permuted = x.permute(0, 1, 3, 4, 2).reshape(-1, C) # (N, C)
        
        pixel_sum += x_permuted.sum(dim=0)
        pixel_sq_sum += (x_permuted ** 2).sum(dim=0)
        num_pixels += x_permuted.shape[0]
        
    mean = pixel_sum / num_pixels
    std = torch.sqrt(pixel_sq_sum / num_pixels - mean ** 2)
    
    stats = {'mean': mean, 'std': std}
    print(f"   Mean: {mean[:3]}...")
    print(f"   Std:  {std[:3]}...")

    # 2. Crear Datasets Reales con Normalización
    train_ds = PrecomputedIgnitionDataset(train_dir, indices=train_indices, stats=stats, augment=args.augment)
    val_ds = PrecomputedIgnitionDataset(val_dir, indices=val_indices, stats=stats, augment=False)
    
    print(f"   Train samples: {len(train_ds)}")
    print(f"   Val samples:   {len(val_ds)}")

    # 3. DataLoaders
    # Num workers bajo para evitar problemas de multiprocessing con archivos pequeños si el disco es lento
    # Pin memory para velocidad GPU
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)
    
    # 4. Inicializar Modelo
    # Determinar canales de entrada desde el dataset
    sample_x, _ = train_ds[0] # (T, C, H, W)
    T, C, H, W = sample_x.shape
    
    print(f"🏗️ Inicializando Modelo ConvLSTM...")
    print(f"   Input shape: (T={T}, C={C}, H={H}, W={W})")
    print(f"   Hidden dims: {args.convlstm_hidden}")
    
    model = RobustFireIgnitionModel(
        num_input_channels=C,
        temporal_context=T,
        hidden_dims=args.convlstm_hidden,
        dropout=args.dropout
    )
    
    # 5. Entrenar
    print("\n🚀 Iniciando entrenamiento...")
    history = train_robust_ignition_model(
        model, train_loader, val_loader,
        epochs=args.epochs,
        lr=args.lr,
        device=args.device,
        save_metrics_path="ignition_training_metrics.json",
        pos_weight=args.pos_weight,
        hard_negative_mining=args.hnm
    )
    
    # 6. Análisis opcional (SHAP)
    if args.analyze_shap:
        print("\n🔬 Ejecutando análisis SHAP...")
        # Usar un subset de test o validaicón para SHAP
        analyze_ignition_shap(model, train_loader, val_loader, device='cpu')

if __name__ == "__main__":
    main()
