import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import json
from sklearn.metrics import roc_auc_score, precision_recall_curve, f1_score
import shap
import matplotlib.pyplot as plt
import shap
import matplotlib.pyplot as plt
import os
from tqdm import tqdm

# ========================================
# COMPONENTES ARQUITECTÓNICOS ROBUSTOS
# ========================================

class ConvLSTMCell(nn.Module):
    """
    ConvLSTM Cell mejorada con normalización y regularización
    """
    def __init__(self, input_dim, hidden_dim, kernel_size=3, dropout=0.1):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        
        pad = kernel_size // 2
        self.conv = nn.Conv2d(
            input_dim + hidden_dim, 4 * hidden_dim, 
            kernel_size, padding=pad, bias=False
        )
        
        # Normalización y regularización
        self.layer_norm = nn.GroupNorm(4, 4 * hidden_dim)
        self.dropout = nn.Dropout2d(dropout)
        
    def forward(self, x, h, c):
        combined = torch.cat([x, h], dim=1)
        gates = self.conv(combined)
        gates = self.layer_norm(gates)
        gates = self.dropout(gates)
        
        i, f, o, g = torch.chunk(gates, 4, dim=1)
        i = torch.sigmoid(i)
        f = torch.sigmoid(f)
        o = torch.sigmoid(o)
        g = torch.tanh(g)
        
        c = f * c + i * g
        h = o * torch.tanh(c)
        
        return h, c


class MultiScaleConvLSTM(nn.Module):
    """
    ConvLSTM multi-escala para capturar patrones a diferentes resoluciones
    """
    def __init__(self, input_channels, hidden_dims=[64, 128], dropout=0.1):
        super().__init__()
        self.layers = nn.ModuleList()
        
        # Primera capa
        self.layers.append(ConvLSTMCell(input_channels, hidden_dims[0], dropout=dropout))
        
        # Capas adicionales con downsampling
        for i in range(1, len(hidden_dims)):
            self.layers.append(ConvLSTMCell(hidden_dims[i-1], hidden_dims[i], dropout=dropout))
        
        self.downsample = nn.AvgPool2d(kernel_size=2, stride=2)
        self.hidden_dims = hidden_dims
        
    def forward(self, x):
        # x: (B, T, C, H, W)
        B, T, C, H, W = x.size()
        
        # Estados iniciales para cada escala
        h_states = []
        c_states = []
        for hidden_dim in self.hidden_dims:
            current_h, current_w = H, W
            if len(h_states) > 0:  # Downsampling para escalas superiores
                current_h, current_w = current_h // (2 ** len(h_states)), current_w // (2 ** len(h_states))
            
            h_states.append(torch.zeros(B, hidden_dim, current_h, current_w, device=x.device))
            c_states.append(torch.zeros(B, hidden_dim, current_h, current_w, device=x.device))
        
        # Procesar secuencia temporal
        outputs = []
        for t in range(T):
            current_input = x[:, t]  # (B, C, H, W)
            
            # Procesar cada escala
            for layer_idx, layer in enumerate(self.layers):
                if layer_idx > 0:
                    current_input = self.downsample(current_input)
                
                h_states[layer_idx], c_states[layer_idx] = layer(
                    current_input, h_states[layer_idx], c_states[layer_idx]
                )
                current_input = h_states[layer_idx]
            
            outputs.append(h_states[-1])  # Usar la última escala
        
        return torch.stack(outputs, dim=1)  # (B, T, hidden_dim, H_final, W_final)


class SpatialAttention(nn.Module):
    """
    Módulo de atención espacial para enfocarse en regiones críticas
    """
    def __init__(self, channels):
        super().__init__()
        self.conv_attention = nn.Sequential(
            nn.Conv2d(channels, channels // 4, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 4, 1, kernel_size=1),
            nn.Sigmoid()
        )
        
    def forward(self, x):
        attention_map = self.conv_attention(x)
        return x * attention_map, attention_map


class TemporalAttention(nn.Module):
    """Pondera los timesteps y devuelve su media ponderada.

    El softmax va sobre el eje T, que es donde estan los dias a comparar. Antes
    se aplicaba dentro del Sequential, sobre un tensor (B*T, 1) cuya dimension 1
    tiene tamanyo 1: devolvia 1.0 siempre. Se saca del Sequential y se aplica
    despues de reconstruir la forma (B, T, 1).

    El nombre `self.attention` se conserva a proposito: quitar la capa Softmax
    (que no tiene parametros) no cambia las claves del state_dict.
    """
    def __init__(self, input_dim):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(input_dim, input_dim // 2),
            nn.ReLU(),
            nn.Linear(input_dim // 2, 1),
        )

    def forward(self, x):
        # x: (B, T, features)
        B, T, features = x.size()
        scores = self.attention(x.reshape(B * T, features)).view(B, T, 1)
        attention_weights = torch.softmax(scores, dim=1)
        attended = (x * attention_weights).sum(dim=1)
        return attended, attention_weights


# ========================================
# MODELO PRINCIPAL ROBUSTO
# ========================================

class RobustFireIgnitionModel(nn.Module):
    """
    Modelo robusto para predicción de ignición con múltiples componentes avanzados:
    - ConvLSTM multi-escala
    - Atención espacial y temporal  
    - Regularización avanzada
    - Múltiples cabezas de predicción
    """
    def __init__(self, num_input_channels, temporal_context, hidden_dims=[64, 128], dropout=0.2):
        super().__init__()
        self.temporal_context = temporal_context
        self.num_input_channels = num_input_channels
        
        # 1. ConvLSTM multi-escala
        self.multi_scale_lstm = MultiScaleConvLSTM(
            num_input_channels, hidden_dims, dropout=dropout
        )
        
        # 2. Atención espacial
        self.spatial_attention = SpatialAttention(hidden_dims[-1])
        
        # 3. Pooling adaptativo multi-escala
        self.adaptive_pools = nn.ModuleList([
            nn.AdaptiveAvgPool2d((1, 1)),    # Global
            nn.AdaptiveAvgPool2d((2, 2)),    # Regional  
            nn.AdaptiveAvgPool2d((4, 4))     # Local
        ])
        
        # 4. Dimensiones de características combinadas
        total_pool_features = hidden_dims[-1] * (1 + 4 + 16)  # 1x1 + 2x2 + 4x4
        
        # 5. Atención temporal
        self.temporal_attention = TemporalAttention(total_pool_features)
        
        # 6. Extractor de características robustas
        self.feature_extractor = nn.Sequential(
            nn.Linear(total_pool_features, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout/2),
        )
        
        # 7. Cabezas de predicción múltiple
        self.ignition_head = nn.Linear(256, 1)      # Probabilidad principal
        self.confidence_head = nn.Linear(256, 1)    # Confianza de la predicción
        self.risk_head = nn.Linear(256, 3)          # Riesgo: bajo, medio, alto
        
        # 8. Inicialización de pesos
        self._initialize_weights()
        
    def _initialize_weights(self):
        """Inicialización mejorada de pesos"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x, return_attention=False):
        # x: (B, T, C, H, W)
        B, T, C, H, W = x.size()
        
        # 1. ConvLSTM multi-escala
        lstm_output = self.multi_scale_lstm(x)  # (B, T, hidden_dim, H', W')
        
        # 2. Procesar cada timestep con atención espacial
        attended_features = []
        attention_maps = []
        
        for t in range(T):
            timestep_features = lstm_output[:, t]  # (B, hidden_dim, H', W')
            
            # Atención espacial
            attended_feat, att_map = self.spatial_attention(timestep_features)
            attention_maps.append(att_map)
            
            # Pooling multi-escala
            pooled_features = []
            for pool in self.adaptive_pools:
                pooled = pool(attended_feat)
                pooled_features.append(pooled.flatten(1))
            
            # Concatenar características de diferentes escalas
            combined_features = torch.cat(pooled_features, dim=1)
            attended_features.append(combined_features)
        
        # 3. Atención temporal
        temporal_features = torch.stack(attended_features, dim=1)  # (B, T, features)
        final_features, temporal_weights = self.temporal_attention(temporal_features)
        
        # 4. Extracción final de características
        robust_features = self.feature_extractor(final_features)
        
        # 5. Predicciones múltiples
        ignition_logit = self.ignition_head(robust_features)
        confidence_logit = self.confidence_head(robust_features)
        risk_logits = self.risk_head(robust_features)
        
        outputs = {
            'ignition': ignition_logit.squeeze(1),
            'confidence': torch.sigmoid(confidence_logit.squeeze(1)),
            'risk_distribution': F.softmax(risk_logits, dim=1)
        }
        
        if return_attention:
            outputs['spatial_attention'] = torch.stack(attention_maps, dim=1)
            outputs['temporal_attention'] = temporal_weights
        
        return outputs

    def predict_proba(self, x):
        """
        Devuelve la probabilidad de ignición (0-1).
        """
        self.eval()
        with torch.no_grad():
            outputs = self.forward(x)
            return torch.sigmoid(outputs['ignition'])


# ========================================
# FUNCIÓN DE ENTRENAMIENTO AVANZADA
# ========================================

def train_robust_ignition_model(
    model, train_loader, val_loader,
    epochs=50, lr=0.001, device='auto',
    save_metrics_path="robust_ignition_metrics.json",
    use_mixed_precision=True,
    early_stopping_patience=10,
    pos_weight=None,
    hard_negative_mining=False,
    ohem_ratio=3.0
):
    """
    Entrenamiento robusto con múltiples mejoras:
    - Mixed precision training
    - Early stopping  
    - Múltiples pérdidas
    - Schedulers adaptativos
    """
    
    # Selección automática de dispositivo
    if device == 'auto':
        if torch.backends.mps.is_available():
            device = torch.device("mps")
        elif torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            device = torch.device("cpu")
    elif isinstance(device, str):
        device = torch.device(device)
    
    print(f"Usando dispositivo: {device}")
    model = model.to(device)
    
    # Configuración de entrenamiento
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=0.01, eps=1e-8
    )
    
    # Schedulers combinados
    scheduler_cosine = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=10, T_mult=2
    )
    scheduler_plateau = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=7
    )
    
    # Mixed precision
    scaler = torch.cuda.amp.GradScaler() if use_mixed_precision and device.type == 'cuda' else None
    
    # Pesos para clases desbalanceadas
    if pos_weight is None:
        fire_count = sum(1 for _, label in train_loader.dataset if label.item() > 0.5)
        total_count = len(train_loader.dataset)
        pos_weight_val = (total_count - fire_count) / max(fire_count, 1)
        print(f"⚖️  Peso calculado automáticamente: {pos_weight_val:.2f}")
    else:
        pos_weight_val = pos_weight
        print(f"⚖️  Peso manual aplicado: {pos_weight_val:.2f}")

    pos_weight_tensor = torch.tensor([pos_weight_val]).to(device)
    
    # Funciones de pérdida
    bce_loss = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)
    bce_loss_none = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor, reduction='none')
    mse_loss = nn.MSELoss()
    ce_loss = nn.CrossEntropyLoss()
    
    # Tracking
    best_f1 = 0
    patience_counter = 0
    history = {
        "train_loss": [], "val_loss": [], "f1": [], "auroc": [], 
        "precision": [], "recall": [], "lr": []
    }
    
    for epoch in range(epochs):
        # ENTRENAMIENTO
        model.train()
        train_losses = []
        
        
        progress_bar = tqdm(train_loader, desc=f"[ROBUST] Epoch {epoch+1:03d}/{epochs}")
        for data, target in progress_bar:
            data, target = data.to(device), target.to(device, dtype=torch.float32)
            
            optimizer.zero_grad()
            
            def compute_loss(outputs, target):
                if hard_negative_mining:
                    loss_raw = bce_loss_none(outputs['ignition'], target.squeeze())
                    pos_mask = (target.squeeze() > 0.5)
                    neg_mask = ~pos_mask
                    
                    pos_loss = loss_raw[pos_mask]
                    neg_loss = loss_raw[neg_mask]
                    
                    num_pos = pos_loss.numel()
                    num_neg = neg_loss.numel()
                    num_hard_neg = min(int(max(num_pos * ohem_ratio, 1)), num_neg)
                    
                    if num_hard_neg > 0 and num_neg > 0:
                        hard_neg_loss, _ = torch.topk(neg_loss, num_hard_neg)
                    else:
                        hard_neg_loss = torch.tensor([], device=device)
                        
                    if pos_loss.numel() + hard_neg_loss.numel() > 0:
                        loss_ignition = torch.cat([pos_loss, hard_neg_loss]).mean()
                    else:
                        loss_ignition = loss_raw.mean()
                else:
                    loss_ignition = bce_loss(outputs['ignition'], target.squeeze())
                
                loss_confidence = mse_loss(outputs['confidence'], torch.ones_like(outputs['confidence']))
                return loss_ignition + 0.1 * loss_confidence

            if scaler is not None:
                with torch.cuda.amp.autocast():
                    outputs = model(data)
                    total_loss = compute_loss(outputs, target)
                
                scaler.scale(total_loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                outputs = model(data)
                total_loss = compute_loss(outputs, target)
                
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
            
            
            current_loss = total_loss.item()
            train_losses.append(current_loss)
            progress_bar.set_postfix(loss=f"{current_loss:.4f}")
        
        avg_train_loss = np.mean(train_losses)
        
        # VALIDACIÓN
        model.eval()
        val_losses = []
        all_targets, all_probs = [], []
        
        with torch.no_grad():
            for data, target in val_loader:
                data, target = data.to(device), target.to(device, dtype=torch.float32)
                
                outputs = model(data)
                loss = bce_loss(outputs['ignition'], target.squeeze())
                val_losses.append(loss.item())
                
                probs = torch.sigmoid(outputs['ignition'])
                all_targets.extend(target.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())
        
        avg_val_loss = np.mean(val_losses)
        
        # MÉTRICAS
        all_targets = np.array(all_targets).flatten()
        all_probs = np.array(all_probs)
        
        # F1 optimizado
        # Limpiar NaNs por seguridad
        if np.isnan(all_probs).any():
            print(f"⚠️ Alerta: {np.isnan(all_probs).sum()} NaNs detectados en predicciones. Reemplazando por 0.")
            all_probs = np.nan_to_num(all_probs, nan=0.0)

        precision, recall, thresholds = precision_recall_curve(all_targets, all_probs)
        f1_scores = 2 * (precision * recall) / (precision + recall + 1e-8)
        best_threshold_idx = np.argmax(f1_scores)
        best_f1_current = f1_scores[best_threshold_idx]
        best_threshold = thresholds[best_threshold_idx]
        
        # Otras métricas
        pred_binary = (all_probs > best_threshold).astype(int)
        precision_final = precision[best_threshold_idx]
        recall_final = recall[best_threshold_idx]
        
        try:
            auroc = roc_auc_score(all_targets, all_probs)
        except:
            auroc = 0.0
        
        # Actualizar schedulers
        scheduler_plateau.step(avg_val_loss)
        scheduler_cosine.step()
        
        current_lr = optimizer.param_groups[0]['lr']
        
        # Guardar métricas
        history["train_loss"].append(avg_train_loss)
        history["val_loss"].append(avg_val_loss)
        history["f1"].append(best_f1_current)
        history["auroc"].append(auroc)
        history["precision"].append(precision_final)
        history["recall"].append(recall_final)
        history["lr"].append(current_lr)
        
        print(f"[ROBUST] Epoch {epoch+1:03d}/{epochs} | "
              f"TrLoss: {avg_train_loss:.4f} | ValLoss: {avg_val_loss:.4f} | "
              f"F1: {best_f1_current:.3f} | AUROC: {auroc:.3f} | "
              f"Thr: {best_threshold:.3f} | LR: {current_lr:.2e}")
        
        # Early stopping y mejor modelo
        if best_f1_current > best_f1:
            best_f1 = best_f1_current
            patience_counter = 0
            torch.save({
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'f1_score': best_f1,
                'threshold': best_threshold,
                'epoch': epoch
            }, 'best_robust_ignition_model.pth')
            print(f"✅ Mejor modelo guardado (F1: {best_f1:.3f})")
        else:
            patience_counter += 1
            
        if patience_counter >= early_stopping_patience:
            print(f"🛑 Early stopping en epoch {epoch+1}")
            break
    
    # Guardar historial
    with open(save_metrics_path, "w") as f:
        json.dump(history, f, indent=4)
    
    print(f"📊 Entrenamiento completado. Mejor F1: {best_f1:.3f}")
    return history


def analyze_ignition_shap(model, train_loader, test_loader, device='cpu', output_dir='outputs'):
    """
    Analiza la importancia de las características usando SHAP (GradientExplainer).
    """
    print("\n🧐 Iniciando análisis SHAP de Ignición...")
    os.makedirs(output_dir, exist_ok=True)
    
    model.eval()
    # Forzar CPU para SHAP para evitar problemas de memoria/MPS
    device_shap = torch.device('cpu') # 'cpu' es más seguro para SHAP deep/gradient
    print(f"   Usando dispositivo para SHAP: {device_shap}")
    
    model.eval()
    model.to(device_shap)
    
    # 1. Preparar datos de fondo (background) y de test
    # Usamos un subconjunto MUY pequeño para evitar reinicios/OOM
    background_batch = next(iter(train_loader))[0].to(device_shap)
    background = background_batch[:20]  # Reducido de 100 a 20 para estabilidad
    
    test_batch, test_labels = next(iter(test_loader))
    test_images = test_batch.to(device_shap)[:5]  # Reducido de 20 a 5 para estabilidad
    
    print(f"   Background shape: {background.shape}")
    print(f"   Test images shape: {test_images.shape}")
    
    # 2. Wrapper para el modelo (SHAP necesita una salida directa, no un dict)
    class ModelWrapper(nn.Module):
        def __init__(self, original_model):
            super().__init__()
            self.model = original_model
            
        def forward(self, x):
            outputs = self.model(x)
            # SHAP prefiere logits para linealidad, pero el usuario pidió probabilidades.
            # Sin embargo, GradientExplainer funciona mejor con logits. 
            # Si usamos probabilidades, la suma de SHAP values no será igual al output (por la no-linealidad de sigmoid).
            # MANTENEMOS LOGITS para el cálculo y explicamos que son "contribución al logit de riesgo".
            output = outputs['ignition']
            if len(output.shape) == 1:
                output = output.unsqueeze(1)
            return output
            
    wrapped_model = ModelWrapper(model)
    
    # 3. Inicializar Explainer (GradientExplainer es robusto para PyTorch)
    # DeepExplainer a veces falla con capas complejas como ConvLSTM
    e = shap.GradientExplainer(wrapped_model, background)
    
    # 4. Calcular SHAP values
    print("   Calculando valores SHAP (esto puede tardar un poco)...")
    shap_values = e.shap_values(test_images)
    
    # shap_values es una lista para clasificación, o array para regresión/salida única.
    # Como ignition es salida única (logit), debería ser un array o tensor.
    # Si es lista (por ser output dim 1 de una lista de outputs?), tomamos el elemento 0.
    if isinstance(shap_values, list):
        shap_values = shap_values[0]
        
    print(f"   SHAP values shape: {shap_values.shape}")
    # (B, T, C, H, W) -> Promediar en T, H, W para ver importancia por canal
    
    # 5. Agregar importancia por canal (Global Feature Importance)
    # Promedio absoluto de SHAP values a través de todas las dimensiones excepto canales
    # shap_values: (Batch, Time, Channels, Height, Width)
    # Queremos: (Channels,)
    
    # Asumiendo formato (B, T, C, H, W) o (B, C, H, W) dependiendo del modelo
    # El modelo de ignición usa (B, T, C, H, W)
    
    if len(shap_values.shape) == 5:
        # Sumar/Promediar sobre B, T, H, W
        importances = np.mean(np.abs(shap_values), axis=(0, 1, 3, 4))
    else:
        # Fallback si las dimensiones son diferentes
        importances = np.mean(np.abs(shap_values), axis=0) # Promedio por batch
        while len(importances.shape) > 1:
            importances = np.mean(importances, axis=-1) # Reducir dimensiones espaciales/temporales
            
    # Obtener nombres de características del dataset
    feature_names = train_loader.dataset.feature_vars
    
    # 6. Graficar Importancia Global
    plt.figure(figsize=(10, 6))
    indices = np.argsort(importances)
    plt.title("Importancia de Características (SHAP) - Ignición")
    plt.barh(range(len(indices)), importances[indices], align='center')
    plt.yticks(range(len(indices)), [feature_names[i] for i in indices])
    plt.xlabel("Valor SHAP medio (absoluto)")
    plt.tight_layout()
    
    save_path = os.path.join(output_dir, 'ignition_shap_importance.png')
    plt.savefig(save_path)
    print(f"✅ Gráfico guardado en: {save_path}")
    
    # 7. Beeswarm plot (resumen más detallado)
    # Para beeswarm necesitamos una matriz (N_samples, N_features)
    # Aplanamos espacial y temporalmente: Tomamos el promedio espacial/temporal para cada muestra y canal
    
    if len(shap_values.shape) == 5:
        # (B, T, C, H, W) -> (B, C)
        shap_values_flat = np.mean(shap_values, axis=(1, 3, 4))
        data_flat = np.mean(test_images.cpu().numpy(), axis=(1, 3, 4))
    else:
        shap_values_flat = np.mean(shap_values, axis=(2, 3)) # Ajustar según dims
        data_flat = np.mean(test_images.cpu().numpy(), axis=(2, 3))

    plt.figure()
    shap.summary_plot(shap_values_flat, data_flat, feature_names=feature_names, show=False)
    save_path_summary = os.path.join(output_dir, 'ignition_shap_summary.png')
    plt.savefig(save_path_summary)
    print(f"✅ Summary plot guardado en: {save_path_summary}")
    
    return importances

