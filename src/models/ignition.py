import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import shap
import matplotlib.pyplot as plt
import os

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
# PIEZAS COMUNES A LA CONVLSTM Y A SUS ABLACIONES
# ========================================

def pool_centrado(feat, radio=4):
    """(B, C, H, W) -> (B, 6C): centro exacto, vecindad local y regional.

    Es funcion de modulo para que la ConvLSTM y las ablaciones (CNN, LSTM)
    compartan exactamente el mismo pooling: si cambiase en una, la comparacion
    dejaria de aislar lo que se quita.
    """
    B, C, H, W = feat.shape
    cy, cx = H // 2, W // 2

    exacto = feat[:, :, cy, cx]

    y0, y1 = max(0, cy - radio), min(H, cy + radio)
    x0, x1 = max(0, cx - radio), min(W, cx + radio)
    local = F.adaptive_avg_pool2d(feat[:, :, y0:y1, x0:x1], (2, 2)).flatten(1)

    regional = F.adaptive_avg_pool2d(feat, (1, 1)).flatten(1)

    return torch.cat([exacto, local, regional], dim=1)


def _inicializar_pesos(modulo):
    """Misma inicializacion para la ConvLSTM y sus ablaciones."""
    for m in modulo.modules():
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0, 0.01)
            nn.init.constant_(m.bias, 0)


def _extractor(entrada, dropout):
    """Extractor de caracteristicas comun: entrada -> 512 -> 256."""
    return nn.Sequential(
        nn.Linear(entrada, 512),
        nn.BatchNorm1d(512),
        nn.ReLU(inplace=True),
        nn.Dropout(dropout),

        nn.Linear(512, 256),
        nn.BatchNorm1d(256),
        nn.ReLU(inplace=True),
        nn.Dropout(dropout/2),
    )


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
        self.arquitectura = "convlstm"
        self.hidden_dims = list(hidden_dims)
        self.temporal_context = temporal_context
        self.num_input_channels = num_input_channels
        
        # 1. ConvLSTM multi-escala
        self.multi_scale_lstm = MultiScaleConvLSTM(
            num_input_channels, hidden_dims, dropout=dropout
        )
        
        # 2. Atención espacial
        self.spatial_attention = SpatialAttention(hidden_dims[-1])
        
        # 3. Pooling CENTRADO en el pixel etiquetado.
        #
        # Antes eran tres AdaptiveAvgPool globales sobre el parche entero. La
        # etiqueta, sin embargo, es "fuego en el pixel CENTRAL en t+1": con
        # promedio global el modelo no puede localizarlo, y un negativo puede
        # contener un incendio a 30 km del centro sin que nada lo distinga.
        #
        # Tres bloques, de lo exacto a lo regional:
        #   - el valor del pixel central                     -> C
        #   - su vecindad local (ventana 2*radio), a 2x2     -> 4C
        #   - el contexto regional del parche, a 1x1         -> C
        # El contexto regional se conserva porque la meteorologia de incendio
        # es regional: quitarlo perderia senyal legitima.
        self.radio_local = 4
        total_pool_features = hidden_dims[-1] * 6
        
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
        
        # 7. Cabeza de prediccion. Habia tres; dos no se entrenaban:
        #    `confidence` contra torch.ones_like (una constante) y `risk_head`
        #    sin ninguna perdida. Ver tests/test_ignition_outputs.py.
        self.ignition_head = nn.Linear(256, 1)
        
        # 8. Inicialización de pesos
        self._initialize_weights()
        
    def _initialize_weights(self):
        """Inicialización mejorada de pesos"""
        _inicializar_pesos(self)

    def pool_centrado(self, feat):
        """(B, C, H, W) -> (B, 6C): delega en la funcion de modulo."""
        return pool_centrado(feat, self.radio_local)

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
            
            # Pooling centrado en el pixel etiquetado
            combined_features = self.pool_centrado(attended_feat)
            attended_features.append(combined_features)
        
        # 3. Atención temporal
        temporal_features = torch.stack(attended_features, dim=1)  # (B, T, features)
        final_features, temporal_weights = self.temporal_attention(temporal_features)
        
        # 4. Extracción final de características
        robust_features = self.feature_extractor(final_features)
        
        # 5. Prediccion
        ignition_logit = self.ignition_head(robust_features)

        outputs = {'ignition': ignition_logit.squeeze(1)}
        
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
# ABLACIONES: CNN Y LSTM
# ========================================

class IgnitionCNN(nn.Module):
    """La ConvLSTM sin recurrencia: solo ve el ultimo dia.

    Un bloque conv por ancho, con AvgPool antes de cada uno salvo el primero,
    como MultiScaleConvLSTM. Desde la atencion espacial todo es identico a la
    ConvLSTM. No hay atencion temporal porque no hay eje temporal.
    """
    def __init__(self, num_input_channels, temporal_context, hidden_dims=[64, 128], dropout=0.2):
        super().__init__()
        self.arquitectura = "cnn"
        self.hidden_dims = list(hidden_dims)
        self.temporal_context = temporal_context
        self.num_input_channels = num_input_channels
        self.radio_local = 4

        bloques = []
        entrada = num_input_channels
        for i, h in enumerate(hidden_dims):
            if i > 0:
                bloques.append(nn.AvgPool2d(kernel_size=2, stride=2))
            bloques += [
                nn.Conv2d(entrada, h, 3, padding=1, bias=False),
                nn.GroupNorm(4, h),
                nn.ReLU(inplace=True),
                nn.Dropout2d(dropout),
            ]
            entrada = h
        self.conv = nn.Sequential(*bloques)

        self.spatial_attention = SpatialAttention(hidden_dims[-1])
        self.feature_extractor = _extractor(hidden_dims[-1] * 6, dropout)
        self.ignition_head = nn.Linear(256, 1)
        _inicializar_pesos(self)

    def forward(self, x):
        # x: (B, T, C, H, W); solo el ultimo dia
        feat = self.conv(x[:, -1])
        attended, _ = self.spatial_attention(feat)
        robustos = self.feature_extractor(pool_centrado(attended, self.radio_local))
        return {'ignition': self.ignition_head(robustos).squeeze(1)}


class IgnitionLSTM(nn.Module):
    """La ConvLSTM con nucleo 1x1: solo ve el pixel etiquetado, dia a dia.

    Toma la serie del pixel central (B, T, C) y la pasa por dos LSTM. Despues,
    atencion temporal, extractor y cabeza como la ConvLSTM.
    """
    def __init__(self, num_input_channels, temporal_context, hidden_dims=[64, 128], dropout=0.2):
        super().__init__()
        self.arquitectura = "lstm"
        self.hidden_dims = list(hidden_dims)
        self.temporal_context = temporal_context
        self.num_input_channels = num_input_channels

        self.lstm1 = nn.LSTM(num_input_channels, hidden_dims[0], batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.lstm2 = nn.LSTM(hidden_dims[0], hidden_dims[1], batch_first=True)
        self.temporal_attention = TemporalAttention(hidden_dims[-1])
        self.feature_extractor = _extractor(hidden_dims[-1], dropout)
        self.ignition_head = nn.Linear(256, 1)
        _inicializar_pesos(self)

    def forward(self, x):
        # x: (B, T, C, H, W) -> serie del pixel central (B, T, C)
        H, W = x.shape[-2:]
        serie = x[:, :, :, H // 2, W // 2]
        salida, _ = self.lstm1(serie)
        salida, _ = self.lstm2(self.dropout(salida))
        final, _ = self.temporal_attention(salida)
        robustos = self.feature_extractor(final)
        return {'ignition': self.ignition_head(robustos).squeeze(1)}


ARQUITECTURAS_IGNICION = ("convlstm", "cnn", "lstm")


def construir_modelo_ignicion(arquitectura, num_input_channels, temporal_context,
                              hidden_dims, dropout=0.2):
    """Fabrica: una arquitectura por nombre, con la misma firma para las tres."""
    clases = {"convlstm": RobustFireIgnitionModel, "cnn": IgnitionCNN, "lstm": IgnitionLSTM}
    if arquitectura not in ARQUITECTURAS_IGNICION:
        raise ValueError(f"arquitectura desconocida: {arquitectura!r}; "
                         f"las validas son {ARQUITECTURAS_IGNICION}")
    return clases[arquitectura](num_input_channels, temporal_context,
                                hidden_dims=hidden_dims, dropout=dropout)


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

