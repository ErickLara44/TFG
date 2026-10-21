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
        # Atributo plano (no parametro): el state_dict del modelo entregado no cambia.
        self.arquitectura = "convlstm"
        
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
    
    def _decodificar(self, attended_features, multiscale_outputs):
        """Tramo decodificador, factorizado para que una subclase lo amplie.

        Es exactamente el bucle que antes vivia en forward: no cambia ni el
        calculo ni el state_dict. multiscale_outputs llega por si una subclase
        necesita rasgos de escalas intermedias (convlstm_saltos).
        """
        decoded = attended_features
        for decoder_layer in self.decoder:
            decoded = decoder_layer(decoded)
        return decoded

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
        decoded = self._decodificar(attended_features, multiscale_outputs)
        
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


# ========================================
# ABLACIONES: CNN (sin recurrencia) y LSTM (sin espacio)
# ========================================

ARQUITECTURAS_PROPAGACION = ("convlstm", "cnn", "lstm", "convlstm_saltos", "cnn_temprana")


class CodificadorConvMultiescala(nn.Module):
    """Sustituto convolucional de MultiScaleFireConvLSTM: sin recurrencia.

    Solo mira el ultimo dia, asi que la unica diferencia con la ConvLSTM es la
    memoria de los dias anteriores. Cada escala copia lo que tiene la celda
    (conv 3x3 sin sesgo, GroupNorm(4), Dropout2d, atajo residual con proyeccion
    1x1 si cambia el ancho) y el MaxPool2d entre escalas, para que el resto del
    modelo reciba tensores de la misma forma.
    Devuelve [[h_0, ..., h_k]]: una sola lista de escalas, que es el formato
    [timesteps][escalas] que el padre indexa con multiscale_outputs[-1][-1].
    """
    def __init__(self, input_channels, hidden_dims=[32, 64, 128], dropout=0.1):
        super().__init__()
        self.hidden_dims = hidden_dims
        self.num_scales = len(hidden_dims)
        self.convs = nn.ModuleList()
        self.normas = nn.ModuleList()
        self.dropouts = nn.ModuleList()
        self.proyecciones = nn.ModuleList()
        c_in = input_channels
        for h in hidden_dims:
            self.convs.append(nn.Conv2d(c_in, h, 3, padding=1, bias=False))
            self.normas.append(nn.GroupNorm(4, h, eps=1e-6))
            self.dropouts.append(nn.Dropout2d(dropout))
            self.proyecciones.append(
                nn.Identity() if c_in == h else nn.Conv2d(c_in, h, 1, bias=False))
            c_in = h
        self.downsample = nn.MaxPool2d(2, stride=2)

    def forward(self, x):
        # x: (B, T, C, H, W); solo cuenta el ultimo dia
        actual = x[:, -1]
        escalas = []
        for i, conv in enumerate(self.convs):
            if i > 0:
                actual = self.downsample(actual)
            h = self.dropouts[i](self.normas[i](conv(actual)))
            actual = torch.relu(h + self.proyecciones[i](actual))
            escalas.append(actual)
        return [escalas]


class SpreadCNN(RobustFireSpreadModel):
    """La ConvLSTM de propagacion sin recurrencia: solo cambia el codificador."""
    def __init__(self, input_channels, hidden_dims=[32, 64, 128], dropout=0.15):
        super().__init__(input_channels, hidden_dims, dropout)
        self.arquitectura = "cnn"
        # El nombre multiscale_lstm se hereda a proposito: asi el resto del
        # state_dict coincide clave a clave con el de la ConvLSTM, y solo el
        # prefijo del codificador difiere.
        self.multiscale_lstm = CodificadorConvMultiescala(
            input_channels, hidden_dims, dropout)
        # Los modulos nuevos nacen con la inicializacion por defecto de torch;
        # se repite la de Kaiming para que se entrenen en igualdad con el resto.
        self._initialize_weights()


class SpreadConvLSTMSaltos(RobustFireSpreadModel):
    """La ConvLSTM de propagacion con una conexion de salto tipo U-Net (H2b).

    El decodificador de la ConvLSTM solo parte de los rasgos de la escala mas
    gruesa (16x16): para acertar a una celda de 32x32 tiene que reconstruir la
    posicion exacta desde un mapa con la mitad de resolucion. Aqui se
    concatenan los rasgos de la escala 0 del ultimo dia (32x32, hidden_dims[0]
    canales) con la salida del decodificador (misma forma) y una conv 1x1 +
    ReLU los devuelve a hidden_dims[0] canales; las cabezas no cambian. Con una
    sola escala no hay nada que saltar, de ahi el ValueError.
    """
    def __init__(self, input_channels, hidden_dims=[32, 64, 128], dropout=0.15):
        if len(hidden_dims) < 2:
            raise ValueError(
                "convlstm_saltos necesita al menos 2 escalas en hidden_dims "
                f"(con una sola no hay salto que hacer); recibido {list(hidden_dims)}")
        super().__init__(input_channels, hidden_dims, dropout)
        self.arquitectura = "convlstm_saltos"
        h0 = hidden_dims[0]
        self.fusion_salto = nn.Sequential(nn.Conv2d(2 * h0, h0, 1), nn.ReLU(inplace=True))
        # Modulo nuevo: se repite la inicializacion de Kaiming del resto.
        self._initialize_weights()

    def _decodificar(self, attended_features, multiscale_outputs):
        decoded = super()._decodificar(attended_features, multiscale_outputs)
        salto = multiscale_outputs[-1][0]       # ultimo dia, escala 0
        return self.fusion_salto(torch.cat([decoded, salto], dim=1))


class CodificadorConvTemprano(CodificadorConvMultiescala):
    """CodificadorConvMultiescala que ve los T dias apilados como canales (H6).

    Separa «ver tres dias» de «la recurrencia»: la CNN de siempre solo mira el
    ultimo dia, la ConvLSTM mira tres con memoria, y esta mira tres sin ella.
    (B, T, C, H, W) pasa a (B, 1, T*C, H, W), con los dias en orden t0-2, t0-1,
    t0 a lo largo del eje de canales, y el resto es el codificador de la CNN.
    """
    def __init__(self, input_channels, hidden_dims=[32, 64, 128], dropout=0.1,
                 temporal_context=3):
        super().__init__(temporal_context * input_channels, hidden_dims, dropout)
        self.temporal_context = temporal_context

    def forward(self, x):
        B, T, C, H, W = x.shape
        if T != self.temporal_context:
            raise ValueError(f"cnn_temprana espera {self.temporal_context} dias y "
                             f"recibe {T}")
        return super().forward(x.reshape(B, 1, T * C, H, W))


class SpreadCNNTemprana(SpreadCNN):
    """SpreadCNN con fusion temprana: solo cambia el codificador (H6)."""
    def __init__(self, input_channels, hidden_dims=[32, 64, 128], dropout=0.15,
                 temporal_context=3):
        super().__init__(input_channels, hidden_dims, dropout)
        self.arquitectura = "cnn_temprana"
        self.multiscale_lstm = CodificadorConvTemprano(
            input_channels, hidden_dims, dropout, temporal_context)
        self._initialize_weights()


class SpreadLSTM(nn.Module):
    """La ConvLSTM de propagacion con nucleo 1x1: estrictamente por pixel.

    Una nn.LSTM lee la serie de 3 dias de cada pixel y una cabeza por pixel
    junta su ultimo estado con los rasgos de geometria del frente del ultimo
    dia. No hay ninguna convolucion espacial ni normalizacion entre pixeles,
    de modo que la salida de un pixel solo depende de sus propias entradas.
    forward devuelve solo spread_probability (un logit): es lo unico que leen
    el entrenador y el evaluador.
    """
    def __init__(self, input_channels, hidden_dims=[32, 64], dropout=0.15, n_rasgos=5):
        super().__init__()
        self.arquitectura = "lstm"
        self.input_channels = input_channels
        self.hidden_dims = hidden_dims
        self.n_rasgos = n_rasgos
        self.lstm1 = nn.LSTM(input_channels, hidden_dims[0], batch_first=True)
        self.dropout_lstm = nn.Dropout(dropout)
        self.lstm2 = nn.LSTM(hidden_dims[0], hidden_dims[1], batch_first=True)
        self.cabeza = nn.Sequential(
            nn.Linear(hidden_dims[-1] + n_rasgos, hidden_dims[0]),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dims[0], 1),
        )

    def forward(self, x):
        # x: (B, T, input_channels + n_rasgos, H, W)
        B, T, _, H, W = x.shape
        C = self.input_channels
        # (B, T, C, H, W) -> (B, H, W, T, C) -> (B*H*W, T, C): el pixel pasa a
        # ser el elemento del lote y el tiempo el eje de la secuencia.
        serie = x[:, :, :C].permute(0, 3, 4, 1, 2).reshape(B * H * W, T, C)
        salida, _ = self.lstm1(serie)
        salida, _ = self.lstm2(self.dropout_lstm(salida))
        ultimo = salida[:, -1]
        # Los rasgos del frente se calculan sobre el ultimo dia (t0), asi que
        # la cabeza solo lee ese instante.
        rasgos = x[:, -1, C:].permute(0, 2, 3, 1).reshape(B * H * W, self.n_rasgos)
        logit = self.cabeza(torch.cat([ultimo, rasgos], dim=1))
        return {"spread_probability": logit.reshape(B, H, W, 1).permute(0, 3, 1, 2)}


def construir_modelo_propagacion(arquitectura, input_channels, hidden_dims,
                                 dropout=0.15, n_rasgos=5):
    """Fabrica de los modelos de propagacion. n_rasgos solo lo usa la LSTM."""
    if arquitectura == "convlstm":
        return RobustFireSpreadModel(input_channels, hidden_dims, dropout)
    if arquitectura == "cnn":
        return SpreadCNN(input_channels, hidden_dims, dropout)
    if arquitectura == "lstm":
        return SpreadLSTM(input_channels, hidden_dims, dropout, n_rasgos)
    if arquitectura == "convlstm_saltos":
        return SpreadConvLSTMSaltos(input_channels, hidden_dims, dropout)
    if arquitectura == "cnn_temprana":
        return SpreadCNNTemprana(input_channels, hidden_dims, dropout)
    raise ValueError(f"arquitectura de propagacion desconocida: {arquitectura!r}; "
                     f"validas: {ARQUITECTURAS_PROPAGACION}")
