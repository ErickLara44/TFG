import argparse
import json
import sys
from pathlib import Path
import torch
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import numpy as np

# Add src to path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from src import config
from src.data.data_ignition_improved import (DEFAULT_STATS_PATH,
                                             PrecomputedIgnitionDataset,
                                             build_channel_stats_arrays)
from src.features import (IGNITION_CHANNELS, IGNITION_FEATURES,
                          N_IGNITION_CHANNELS)
from src.models.ignition import RobustFireIgnitionModel


FICHERO_EXCLUSIONES = "parches_ilegibles.json"


def indices_existentes(split_dir, verbose=True):
    """Numeros de los parches utilizables. Ni supuestos, ni danyados.

    Dos correcciones sobre el codigo anterior:

    1. Hacia `range(len(ficheros))` dando por hecho numeracion contigua. No lo
       es: la generacion deja huecos (medido, 3.577 de 94.365 en train), asi que
       pedia ficheros inexistentes y dejaba fuera los de indice alto. [R57]

    2. El disco externo tiene bloques danyados. Se descartan los parches que no
       se pueden leer, en dos capas porque una sola no basta:
         - `stat()` falla en 262 de los 263 danyados y cuesta 6 segundos
         - el que queda pasa el stat y revienta al cargarlo, ya en mitad del
           entrenamiento, asi que se lee de una lista de exclusiones que escribe
           scripts/verify_patches.py
       Se descarta explicitamente y se informa del recuento: saltarlos en
       silencio dejaria un dataset de tamanyo desconocido. [R58]
    """
    excl = set()
    f_excl = split_dir.parent / FICHERO_EXCLUSIONES
    if f_excl.exists():
        excl = set(json.loads(f_excl.read_text()).get(split_dir.name, []))

    idx, ilegibles = [], 0
    for f in split_dir.glob("patch_*.pt"):
        try:
            n = int(f.stem.split("_")[1])
        except (IndexError, ValueError):
            continue
        if n in excl:
            ilegibles += 1
            continue
        try:
            f.stat()
        except OSError:
            ilegibles += 1
            continue
        idx.append(n)

    if ilegibles and verbose:
        print(f"   ⚠️  {split_dir.name}: {ilegibles} parches ilegibles descartados "
              f"(disco danyado)")
    return sorted(idx)


def cargar_stats():
    """Estadisticas por canal. Falla si faltan, en vez de seguir sin normalizar.

    Antes buscaba un .pkl de otro modelo y, si no estaba, avisaba y continuaba
    con stats=None. Eso tiene dos consecuencias silenciosas: el tensor entra sin
    normalizar, y PrecomputedIgnitionDataset pierde las medias con las que
    rellena los huecos de LAI, cayendo al 0.0 generico que significa 'suelo sin
    una hoja'. [R57]
    """
    if not DEFAULT_STATS_PATH.exists():
        raise SystemExit(
            f"No estan las estadisticas en {DEFAULT_STATS_PATH}.\n"
            f"Generalas con: python scripts/compute_ignition_stats.py"
        )
    with open(DEFAULT_STATS_PATH) as f:
        stats = json.load(f)
    faltan = sorted(set(IGNITION_CHANNELS) - set(stats))
    if faltan:
        raise SystemExit(
            f"Las estadisticas no cubren {len(faltan)} canales: {faltan[:5]}...\n"
            f"Recalculalas: python scripts/compute_ignition_stats.py"
        )
    return stats

def train_one_epoch(model, loader, criterion, optimizer, device, T=None):
    model.train()
    total_loss = 0
    
    pbar = tqdm(loader, desc="Training")
    for x, y in pbar:
        x, y = x.to(device), y.to(device)
        if T is not None:
            x = x[:, -T:]      # ablacion del contexto temporal
        
        if torch.isnan(x).any():
            print("❌ Error: NaN detectado en input X")
            continue
        if torch.isnan(y).any():
            print("❌ Error: NaN detectado en target Y")
            continue
        
        optimizer.zero_grad()
        
        # Forward
        # Model returns: ignition_prob, confidence, risk_dist
        # We only care about ignition_prob for basic training for now
        outputs = model(x)
        pred_ignition = outputs['ignition']
        
        # Loss
        loss = criterion(pred_ignition, y.squeeze())
        
        # Backward
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        
        total_loss += loss.item()
        pbar.set_postfix({'loss': f"{loss.item():.4f}"})
        
    return total_loss / len(loader)

def validate(model, loader, criterion, device, T=None):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for x, y in tqdm(loader, desc="Validation"):
            x, y = x.to(device), y.to(device)
            if T is not None:
                x = x[:, -T:]
            
            outputs = model(x)
            pred_ignition = outputs['ignition']
            
            loss = criterion(pred_ignition, y.squeeze())
            total_loss += loss.item()
            
            # Accuracy
            predicted = (torch.sigmoid(pred_ignition) > 0.5).float()
            correct += (predicted == y.squeeze()).sum().item()
            total += y.size(0)
            
    return total_loss / len(loader), correct / total

def main():
    ap = argparse.ArgumentParser(description="Entrena el modelo de ignición.")
    ap.add_argument("--patches",
                    default=str(config.PROCESSED_DIR / "patches_temporal_strict_FULL"),
                    help="directorio con train/ y val/")
    ap.add_argument("--temporal-context", type=int, default=None,
                    help="dias de contexto a usar (ablacion). Por defecto, los "
                         "que traiga el parche")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None,
                    help="por defecto el de config, que se fijo cuando el "
                         "dataset tenia ~430 parches y ahora tiene 90.000")
    ap.add_argument("--workers", type=int, default=None,
                    help="lectores en paralelo; el cuello de botella es el disco")
    ap.add_argument("--etiqueta", default="",
                    help="sufijo para el fichero del modelo, util en ablaciones")
    args = ap.parse_args()

    print("🚀 Iniciando configuración de entrenamiento...")
    
    # Config
    DEVICE = torch.device(config.TRAINING_CONFIG['device'] if torch.cuda.is_available() or torch.backends.mps.is_available() else 'cpu')
    print(f"   Device: {DEVICE}")
    
    # Data Paths
    PATCHES_DIR = Path(args.patches)
    if not PATCHES_DIR.exists():
        raise SystemExit(
            f"No se encontraron parches en {PATCHES_DIR}\n"
            f"Generalos con: python scripts/precompute_data.py "
            f"--split temporal_strict --all_fires"
        )
    print(f"📂 Parches: {PATCHES_DIR}")

    stats_json = cargar_stats()
    # mean, std y relleno salen del mismo conversor: es lo que evita
    # que constructor y __getitem__ esperen formatos distintos. [R59]
    stats = build_channel_stats_arrays(IGNITION_FEATURES, stats_json)
    print(f"📊 Estadísticas: {DEFAULT_STATS_PATH} ({len(stats_json)} canales)")

    datasets = {}
    for split in ['train', 'val']:
        split_dir = PATCHES_DIR / split
        if not split_dir.is_dir():
            print(f"⚠️ No existe {split_dir}")
            continue
        idx = indices_existentes(split_dir)
        if not idx:
            print(f"⚠️ No hay datos para {split}")
            continue

        datasets[split] = PrecomputedIgnitionDataset(
            patches_dir=split_dir,
            indices=idx,
            mode="convlstm",
            stats=stats,
            augment=(split == 'train'),
        )
        print(f"   {split}: {len(idx):,} muestras "
              f"(ids {idx[0]}..{idx[-1]}, {idx[-1] + 1 - len(idx)} huecos)")
        
    if 'train' not in datasets:
        print("❌ No hay dataset de entrenamiento!")
        sys.exit(1)

    # Dataloaders
    bs = args.batch_size or config.TRAINING_CONFIG['batch_size']
    nw = args.workers if args.workers is not None else config.TRAINING_CONFIG['num_workers']
    print(f"📦 batch_size={bs}, workers={nw}")
    train_loader = DataLoader(datasets['train'], batch_size=bs, shuffle=True,
                              num_workers=nw, persistent_workers=nw > 0)
    
    val_loader = None
    if 'val' in datasets:
        val_loader = DataLoader(datasets['val'], batch_size=bs, shuffle=False,
                                num_workers=nw, persistent_workers=nw > 0)
    else:
        print("⚠️ Advertencia: No hay dataset de validación. Se saltará la validación.")
    
    # El tensor real manda sobre cualquier constante: se comprueba un parche
    # antes de construir el modelo. `len(DEFAULT_FEATURE_VARS)` daba 35 porque
    # cuenta VARIABLES, y las dos direcciones de viento se expanden a seno y
    # coseno: el tensor trae 37 canales. El modelo se habria construido con dos
    # entradas de menos. [R57]
    x0, _ = datasets['train'][0]
    c_real, t_real = x0.shape[1], x0.shape[0]
    if c_real != N_IGNITION_CHANNELS:
        raise SystemExit(
            f"El parche trae {c_real} canales y el registro declara "
            f"{N_IGNITION_CHANNELS}. Los parches son de otra version: regenera."
        )

    T = args.temporal_context or t_real
    if T > t_real:
        raise SystemExit(f"Se piden {T} dias de contexto y el parche solo trae {t_real}.")
    if T != t_real:
        # Ablacion T=1 frente a T=3: un parche de 3 dias CONTIENE el de 1, asi
        # que se recorta al vuelo y no hace falta regenerar nada.
        print(f"🔬 Ablación: usando los últimos {T} de {t_real} días")

    print(f"🧠 Modelo: {c_real} canales, {T} días de contexto")
    model = RobustFireIgnitionModel(
        num_input_channels=c_real,
        temporal_context=T,
        hidden_dims=[64, 128]
    ).to(DEVICE)

    # pos_weight medido sobre las etiquetas reales, no supuesto. El muestreo
    # pide 2 negativos por positivo, pero si el ratio real se desvia (ya paso:
    # salio 2,37 por un tope oculto) la perdida quedaria mal ponderada. [R57]
    ys = np.array([float(datasets['train'][i][1]) for i in
                   np.linspace(0, len(datasets['train']) - 1,
                               min(4000, len(datasets['train']))).astype(int)])
    n_pos = max(1, int(ys.sum()))
    pos_weight = float((len(ys) - n_pos) / n_pos)
    print(f"⚖️  Ratio neg/pos medido: {pos_weight:.2f} -> pos_weight")

    optimizer = optim.AdamW(model.parameters(), lr=config.TRAINING_CONFIG['learning_rate'])
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([pos_weight], device=DEVICE))
    
    # Loop
    epochs = args.epochs or config.TRAINING_CONFIG['epochs']
    best_val_loss = float('inf')
    
    print(f"\n🔥 Comenzando entrenamiento por {epochs} épocas...")
    for epoch in range(epochs):
        print(f"\nEpoch {epoch+1}/{epochs}")
        
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, DEVICE, T)
        print(f"   Train Loss: {train_loss:.4f}")
        
        if val_loader:
            val_loss, val_acc = validate(model, val_loader, criterion, DEVICE, T)
            print(f"   Val Loss:   {val_loss:.4f} | Val Acc: {val_acc:.2%}")
            
            # Save best (only if validating)
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                save_path = config.MODELS_DIR / f"best_ignition_model{args.etiqueta}.pth"
                torch.save(model.state_dict(), save_path)
                print(f"   💾 Modelo guardado en {save_path}")
        else:
            # Save every epoch if no validation
            save_path = config.MODELS_DIR / f"last_ignition_model{args.etiqueta}.pth"
            torch.save(model.state_dict(), save_path)
            print(f"   💾 Modelo guardado en {save_path}")

if __name__ == "__main__":
    main()
