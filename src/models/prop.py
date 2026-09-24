import torch
import torch.nn as nn

# ========================================
# COMPONENTES ARQUITECTÓNICOS AVANZADOS
# ========================================

class EnhancedConvLSTMCell(nn.Module):
    """
    ConvLSTM Cell mejorada con normalización, regularización y conexiones residuales
    """
    def __init__(self, input_dim, hidden_dim, kernel_size=3, dropout=0.1):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        
        pad = kernel_size // 2
        # Gates principales
        self.conv_gates = nn.Conv2d(
            input_dim + hidden_dim, 4 * hidden_dim, 
            kernel_size, padding=pad, bias=False
        )
        
        # Normalización y regularización
        self.layer_norm = nn.GroupNorm(4, 4 * hidden_dim, eps=1e-6)
        self.dropout = nn.Dropout2d(dropout)
        
        # Conexión residual si las dimensiones coinciden
        self.use_residual = (input_dim == hidden_dim)
        if not self.use_residual:
            self.residual_proj = nn.Conv2d(input_dim, hidden_dim, 1, bias=False)
        
    def forward(self, x, h, c):
        combined = torch.cat([x, h], dim=1)
        gates = self.conv_gates(combined)
        gates = self.layer_norm(gates)
        gates = self.dropout(gates)
        
        i, f, o, g = torch.chunk(gates, 4, dim=1)
        i = torch.sigmoid(i)
        f = torch.sigmoid(f)  
        o = torch.sigmoid(o)
        g = torch.tanh(g)
        
        c_new = f * c + i * g
        
        # Conexión residual en el estado cell
        if self.use_residual:
            c_new = c_new + x
        else:
            c_new = c_new + self.residual_proj(x)
            
        h_new = o * torch.tanh(c_new)
        
        return h_new, c_new


class MultiScaleFireConvLSTM(nn.Module):
    """
    ConvLSTM multi-escala específico para propagación de fuego
    Captura patrones de propagación a diferentes resoluciones espaciales
    """
    def __init__(self, input_channels, hidden_dims=[32, 64, 128], dropout=0.1):
        super().__init__()
        self.hidden_dims = hidden_dims
        self.num_scales = len(hidden_dims)
        
        # Capas ConvLSTM para cada escala
        self.lstm_cells = nn.ModuleList()
        current_input_dim = input_channels
        
        for i, hidden_dim in enumerate(hidden_dims):
            self.lstm_cells.append(
                EnhancedConvLSTMCell(current_input_dim, hidden_dim, dropout=dropout)
            )
            current_input_dim = hidden_dim
        
        # Pooling y upsampling para escalas múltiples
        self.downsample = nn.MaxPool2d(2, stride=2)  # MaxPool mejor para fuego (mantiene edges)
        self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        
    def forward(self, x):
        # x: (B, T, C, H, W)
        B, T, C, H, W = x.size()
        
        # Estados iniciales multi-escala
        h_states = []
        c_states = []
        
        current_h, current_w = H, W
        for i, hidden_dim in enumerate(self.hidden_dims):
            if i > 0:
                current_h, current_w = current_h // 2, current_w // 2
                
            h_states.append(torch.zeros(B, hidden_dim, current_h, current_w, device=x.device))
            c_states.append(torch.zeros(B, hidden_dim, current_h, current_w, device=x.device))
        
        # Secuencias de salida para cada escala
        outputs_multiscale = []
        
        for t in range(T):
            current_input = x[:, t]  # (B, C, H, W)
            scale_outputs = []
            
            for scale_idx, lstm_cell in enumerate(self.lstm_cells):
                # Downsample para escalas superiores
                if scale_idx > 0:
                    current_input = self.downsample(current_input)
                
                # Procesar con ConvLSTM
                h_states[scale_idx], c_states[scale_idx] = lstm_cell(
                    current_input, h_states[scale_idx], c_states[scale_idx]
                )
                
                scale_outputs.append(h_states[scale_idx])
                current_input = h_states[scale_idx]
            
            outputs_multiscale.append(scale_outputs)
        
        return outputs_multiscale  # Lista de [timesteps][escalas]


class FirePropagationAttention(nn.Module):
    """
    Módulo de atención específico para propagación de fuego
    Se enfoca en bordes de fuego y direcciones de viento
    """
    def __init__(self, channels, reduction=4):
        super().__init__()
        
        # Atención espacial para bordes de fuego
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels // reduction, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, 1, 1),
            nn.Sigmoid()
        )
        
        # Atención de canal (qué tipo de información es más importante)
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // reduction, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1),
            nn.Sigmoid()
        )
        
    def forward(self, x):
        # Atención espacial
        spatial_att = self.spatial_attention(x)
        
        # Atención de canal
        channel_att = self.channel_attention(x)
        
        # Combinar ambas atenciones
        attended = x * spatial_att * channel_att
        
        return attended, spatial_att


class DirectionalConvBlock(nn.Module):
    """
    Bloque convolucional que captura direccionalidad en la propagación
    """
    def __init__(self, in_channels, out_channels):
        super().__init__()
        
        # Convoluciones direccionales (horizontal, vertical, diagonales)
        self.conv_horizontal = nn.Conv2d(in_channels, out_channels//4, (1,3), padding=(0,1))
        self.conv_vertical = nn.Conv2d(in_channels, out_channels//4, (3,1), padding=(1,0))
        self.conv_diag1 = nn.Conv2d(in_channels, out_channels//4, 3, padding=1)  # Normal 3x3
        self.conv_diag2 = nn.Conv2d(in_channels, out_channels//4, 3, padding=2, dilation=2)  # Dilated -> Padding 2 for Same size
        
        self.norm = nn.BatchNorm2d(out_channels)
        self.activation = nn.ReLU(inplace=True)
        
    def forward(self, x):
        # Procesar diferentes direcciones
        h_feat = self.conv_horizontal(x)
        v_feat = self.conv_vertical(x)
        d1_feat = self.conv_diag1(x)
        d2_feat = self.conv_diag2(x)
        
        # Concatenar características direccionales
        combined = torch.cat([h_feat, v_feat, d1_feat, d2_feat], dim=1)
        
        return self.activation(self.norm(combined))


# ========================================
# MODELO PRINCIPAL ROBUSTO DE PROPAGACIÓN
# ========================================

class RobustFireSpreadModel(nn.Module):
    """
    Modelo robusto para predicción de propagación con:
    - ConvLSTM multi-escala
    - Atención específica para fuego
    - Análisis direccional
    - Múltiples cabezas de predicción
    """
    def __init__(self, input_channels, hidden_dims=[32, 64, 128], dropout=0.15):
        super().__init__()
        self.input_channels = input_channels
        self.hidden_dims = hidden_dims
        
        # 1. Encoder multi-escala
        self.multiscale_lstm = MultiScaleFireConvLSTM(
            input_channels, hidden_dims, dropout=dropout
        )
        
        # 2. Procesamiento direccional
        self.directional_block = DirectionalConvBlock(
            hidden_dims[-1], hidden_dims[-1]
        )
        
        # 3. Módulo de atención
        self.fire_attention = FirePropagationAttention(hidden_dims[-1])
        
        # 4. Decoder multi-escala (para reconstruir resolución original)
        self.decoder = nn.ModuleList()
        for i in range(len(hidden_dims)-1, 0, -1):
            self.decoder.append(nn.Sequential(
                nn.ConvTranspose2d(hidden_dims[i], hidden_dims[i-1], 3, 
                                 stride=2, padding=1, output_padding=1),
                nn.BatchNorm2d(hidden_dims[i-1]),
                nn.ReLU(inplace=True),
                nn.Dropout2d(dropout)
            ))
        
        # 5. Cabezas de predicción múltiple
        final_channels = hidden_dims[0]
        
        # Cabeza principal: LOGIT de propagacion, no probabilidad.
        #
        # Termino en Sigmoid hasta la auditoria del 24/09/2026. El sexto
        # entrenador le aplicaba nn.BCELoss encima, que es inestable y no admite
        # pos_weight; con la prevalencia medida (0,227 %) una BCE sin pesos
        # colapsa a predecir cero. Devolviendo logits se puede usar
        # BCEWithLogitsLoss(pos_weight=...), y la sigmoide se aplica al evaluar
        # y al servir, junto con la calibracion.
        #
        # Sigmoid no tiene parametros, asi que los checkpoints heredados siguen
        # cargando con strict=True. Lo que ya NO vale es umbralizar esta salida
        # a 0,5: antes hay que pasarla por la sigmoide.
        self.spread_head = nn.Sequential(
            nn.Conv2d(final_channels, final_channels//2, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(final_channels//2, 1, 1),
        )
        
        # Cabeza de intensidad: NO SE ENTRENA EN NINGUN SITIO.
        # Ningun script del repositorio le calcula perdida, asi que sus pesos se
        # quedan en la inicializacion de Kaiming y su salida es ruido. Se conserva
        # el modulo porque sus pesos estan dentro de los checkpoints ya guardados
        # (best_convlstm_v4_spread.pth entre ellos) y una carga estricta fallaria
        # sin el, pero NO se devuelve en forward(): anunciar una salida que nadie
        # entrena es como se acaba sirviendo ruido en el mapa.
        # Si algun dia se entrena, darle perdida y volver a incluirla en el dict.
        self.intensity_head = nn.Sequential(
            nn.Conv2d(final_channels, final_channels//2, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(final_channels//2, 1, 1),
            nn.Sigmoid()
        )
        
        # Cabeza direccional: vector de propagación dominante
        self.direction_head = nn.Sequential(
            nn.Conv2d(final_channels, final_channels//2, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(final_channels//2, 2, 1),  # dx, dy
            nn.Tanh()  # Valores entre -1 y 1
        )
        
        # Inicialización de pesos
        self._initialize_weights()
        
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x, return_attention=False):
        # x: (B, T, C, H, W)
        B, T, C, H, W = x.size()
        
        # 1. Encoder multi-escala ConvLSTM
        multiscale_outputs = self.multiscale_lstm(x)  # [timesteps][escalas]
        
        # Usar la última timestep de la escala más alta
        final_features = multiscale_outputs[-1][-1]  # Última timestep, última escala
        
        # 2. Procesamiento direccional
        directional_features = self.directional_block(final_features)
        
        # 3. Atención específica para fuego
        attended_features, attention_map = self.fire_attention(directional_features)
        
        # 4. Decoder para reconstruir resolución original
        decoded = attended_features
        for decoder_layer in self.decoder:
            decoded = decoder_layer(decoded)
        
        # 5. Predicciones múltiples
        # intensity_head no se invoca: no tiene pérdida en ningún script, así que
        # solo devolvería el ruido de su inicialización. Ver el comentario de su
        # definición en __init__.
        spread_prob = self.spread_head(decoded)
        direction_vec = self.direction_head(decoded)

        outputs = {
            'spread_probability': spread_prob,
            'propagation_direction': direction_vec
        }
        
        if return_attention:
            outputs['attention_map'] = attention_map
            outputs['multiscale_features'] = multiscale_outputs
        
        return outputs
