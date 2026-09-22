import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, List

# ==========================================
# 1. PÉRDIDAS (LOSS FUNCTIONS)
# ==========================================

class DiceLoss(nn.Module):
    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits, targets):
        # logits: (B, T, 1, H, W) o (B, 1, H, W)
        probs = torch.sigmoid(logits)
        
        # Flatten
        probs = probs.view(-1)
        targets = targets.contiguous().view(-1)
        
        intersection = (probs * targets).sum()
        dice = (2. * intersection + self.smooth) / (probs.sum() + targets.sum() + self.smooth)
        
        return 1.0 - dice

class FocalLoss(nn.Module):
    def __init__(self, alpha: float = 0.25, gamma: float = 2.0, reduction: str = 'mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits, targets):
        bce_loss = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        probs = torch.sigmoid(logits)
        p_t = probs * targets + (1 - probs) * (1 - targets)
        
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        focal_loss = alpha_t * (1 - p_t) ** self.gamma * bce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


# ==========================================
# 2. COMPONENTES SWIN V2 3D
# ==========================================

class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, in_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x

def window_partition_3d(x, window_size):
    """
    Args:
        x: (B, D, H, W, C)
        window_size: (W_d, W_h, W_w)
    Returns:
        windows: (num_windows*B, W_d, W_h, W_w, C)
    """
    B, D, H, W, C = x.shape
    x = x.view(B, D // window_size[0], window_size[0], 
                  H // window_size[1], window_size[1], 
                  W // window_size[2], window_size[2], C)
    windows = x.permute(0, 1, 3, 5, 2, 4, 6, 7).contiguous()
    windows = windows.view(-1, window_size[0], window_size[1], window_size[2], C)
    return windows

def window_reverse_3d(windows, window_size, B, D, H, W):
    """
    Args:
        windows: (num_windows*B, W_d, W_h, W_w, C)
        window_size: (W_d, W_h, W_w)
    Returns:
        x: (B, D, H, W, C)
    """
    C = windows.shape[-1]
    x = windows.view(B, D // window_size[0], H // window_size[1], W // window_size[2], 
                     window_size[0], window_size[1], window_size[2], C)
    x = x.permute(0, 1, 4, 2, 5, 3, 6, 7).contiguous().view(B, D, H, W, C)
    return x

class WindowAttention3D_v2(nn.Module):
    """ Window based multi-head self attention (W-MSA) with relative position bias (V2).
    Swin V2 usa cosine attention en lugar de dot product, y un pequeño MLP para el bias relacional.
    """
    def __init__(self, dim, window_size, num_heads, qkv_bias=True, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.dim = dim
        self.window_size = window_size  # Wd, Wh, Ww
        self.num_heads = num_heads
        
        # Scaling parameters like Swin V2 (Log-spaced tau)
        self.logit_scale = nn.Parameter(torch.log(10 * torch.ones((num_heads, 1, 1))), requires_grad=True)

        # Pequeño MLP para aprender el relative position bias (Swin V2 CPB - Continuous Position Bias)
        self.cpb_mlp = nn.Sequential(
            nn.Linear(3, 512, bias=True),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_heads, bias=False)
        )

        relative_coords = self._get_relative_coords(self.window_size)
        self.register_buffer("relative_coords", relative_coords)

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def _get_relative_coords(self, window_size):
        # Generate coordinates for 3D window
        coords_d = torch.arange(window_size[0])
        coords_h = torch.arange(window_size[1])
        coords_w = torch.arange(window_size[2])
        coords = torch.stack(torch.meshgrid([coords_d, coords_h, coords_w], indexing='ij'))  # 3, Wd, Wh, Ww
        coords_flatten = torch.flatten(coords, 1)  # 3, Wd*Wh*Ww
        
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]  # 3, N, N
        relative_coords = relative_coords.permute(1, 2, 0).float()  # N, N, 3
        
        # Normalize to [-1, 1] range for Continuous Position Bias as in SwinV2
        relative_coords[:, :, 0] /= (window_size[0] - 1 + 1e-6)
        relative_coords[:, :, 1] /= (window_size[1] - 1 + 1e-6)
        relative_coords[:, :, 2] /= (window_size[2] - 1 + 1e-6)
        # Sign-aware log scale could be added here for larger windows, but linear is fine for small windows
        relative_coords = torch.sign(relative_coords) * torch.log(1.0 + relative_coords.abs())
        
        return relative_coords

    def forward(self, x, mask=None):
        B_, N, C = x.shape  # B_: Batch * num_windows, N: Wd*Wh*Ww
        
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # B_, num_heads, N, c_per_head

        # Cosine attention as in Swin V2
        # Normalize q and k along channel dimension
        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)
        
        attn = (q @ k.transpose(-2, -1))
        
        # Scale with logit_scale
        max_val = torch.log(torch.tensor(100.0, device=self.logit_scale.device))
        logit_scale = torch.clamp(self.logit_scale, max=max_val).exp()
        attn = attn * logit_scale

        # Continuous Relative Position Bias (Swin V2)
        relative_position_bias = self.cpb_mlp(self.relative_coords)  # N, N, num_heads
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()  # num_heads, N, N
        attn = attn + relative_position_bias.unsqueeze(0)

        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)
            attn = F.softmax(attn, dim=-1)
        else:
            attn = F.softmax(attn, dim=-1)

        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x

class SwinTransformerBlock3D_v2(nn.Module):
    """ Swin V2 Block (Post-Norm) """
    def __init__(self, dim, num_heads, window_size=(2, 4, 4), shift_size=(0, 0, 0),
                 mlp_ratio=4., qkv_bias=True, drop=0., attn_drop=0.):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio

        self.attn = WindowAttention3D_v2(
            dim, window_size=self.window_size, num_heads=num_heads,
            qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop)

        self.norm1 = nn.LayerNorm(dim)  # Post-norm en V2
        
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, drop=drop)
        self.norm2 = nn.LayerNorm(dim)  # Post-norm en V2

    def forward(self, x, mask_matrix):
        """
        x: (B, D, H, W, C)
        mask_matrix: (num_windows, Wd*Wh*Ww, Wd*Wh*Ww)
        """
        B, D, H, W, C = x.shape
        shortcut = x

        # Shift
        if any(i > 0 for i in self.shift_size):
            shifted_x = torch.roll(x, shifts=(-self.shift_size[0], -self.shift_size[1], -self.shift_size[2]), dims=(1, 2, 3))
        else:
            shifted_x = x

        # Partition windows
        x_windows = window_partition_3d(shifted_x, self.window_size)  # nW*B, Wd, Wh, Ww, C
        x_windows = x_windows.view(-1, self.window_size[0]*self.window_size[1]*self.window_size[2], C)

        # W-MSA
        attn_windows = self.attn(x_windows, mask=mask_matrix)

        # Merge windows
        attn_windows = attn_windows.view(-1, self.window_size[0], self.window_size[1], self.window_size[2], C)
        shifted_x = window_reverse_3d(attn_windows, self.window_size, B, D, H, W)

        # Reverse shift
        if any(i > 0 for i in self.shift_size):
            x = torch.roll(shifted_x, shifts=(self.shift_size[0], self.shift_size[1], self.shift_size[2]), dims=(1, 2, 3))
        else:
            x = shifted_x

        # Swin V2 Post-Norm + Residual
        x = shortcut + self.norm1(x)

        # FFN
        x = x + self.norm2(self.mlp(x))

        return x

class BasicLayer3D(nn.Module):
    """ A basic Swin Transformer V2 layer for one stage """
    def __init__(self, dim, depth, num_heads, window_size=(2, 4, 4),
                 mlp_ratio=4., qkv_bias=True, drop=0., attn_drop=0., downsample=None):
        super().__init__()
        self.depth = depth
        
        # Build blocks
        self.blocks = nn.ModuleList([
            SwinTransformerBlock3D_v2(
                dim=dim,
                num_heads=num_heads,
                window_size=window_size,
                shift_size=(0, 0, 0) if (i % 2 == 0) else (window_size[0] // 2, window_size[1] // 2, window_size[2] // 2),
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                drop=drop,
                attn_drop=attn_drop)
            for i in range(depth)])

        # Downsample layer
        if downsample is not None:
            self.downsample = downsample(dim=dim)
        else:
            self.downsample = None

    def forward(self, x):
        """ x: B, D, H, W, C """
        B, D, H, W, C = x.shape
        
        # Calculate attention mask for shifted windows
        window_size = self.blocks[0].window_size
        shift_size = self.blocks[1].shift_size if len(self.blocks) > 1 else (0,0,0)
        
        # Calculate padding needed
        pad_d = (window_size[0] - D % window_size[0]) % window_size[0]
        pad_h = (window_size[1] - H % window_size[1]) % window_size[1]
        pad_w = (window_size[2] - W % window_size[2]) % window_size[2]
        
        if pad_d > 0 or pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, 0, 0, pad_w, 0, pad_h, 0, pad_d))
            
        _, Dp, Hp, Wp, _ = x.shape

        if any(i > 0 for i in shift_size):
            # Complex mask building for 3D
            img_mask = torch.zeros((1, Dp, Hp, Wp, 1), device=x.device)
            d_slices = (slice(0, -window_size[0]), slice(-window_size[0], -shift_size[0]), slice(-shift_size[0], None))
            h_slices = (slice(0, -window_size[1]), slice(-window_size[1], -shift_size[1]), slice(-shift_size[1], None))
            w_slices = (slice(0, -window_size[2]), slice(-window_size[2], -shift_size[2]), slice(-shift_size[2], None))
            
            cnt = 0
            for d in d_slices:
                for h in h_slices:
                    for w in w_slices:
                        img_mask[:, d, h, w, :] = cnt
                        cnt += 1
                        
            mask_windows = window_partition_3d(img_mask, window_size)
            mask_windows = mask_windows.view(-1, window_size[0] * window_size[1] * window_size[2])
            attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
            attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(attn_mask == 0, float(0.0))
        else:
            attn_mask = None

        for blk in self.blocks:
            x = blk(x, attn_mask)

        # Remove padding
        if pad_d > 0 or pad_h > 0 or pad_w > 0:
            x = x[:, :D, :H, :W, :].contiguous()

        if self.downsample is not None:
            x_down = self.downsample(x)
            return x, x_down
        return x, x

class PatchEmbed3D(nn.Module):
    """ 3D Spatial-Temporal Patch Embedding """
    def __init__(self, patch_size=(2, 4, 4), in_chans=3, embed_dim=96):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv3d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        """ x: B, C, D, H, W """
        x = self.proj(x) # B, C, D', H', W'
        x = x.permute(0, 2, 3, 4, 1) # B, D', H', W', C
        x = self.norm(x)
        return x

class PatchMerging3D(nn.Module):
    """ Spatial (H, W) or Spatiotemporal Merging """
    def __init__(self, dim, merge_d=True):
        super().__init__()
        self.dim = dim
        self.merge_d = merge_d
        
        if merge_d:
            self.reduction = nn.Linear(8 * dim, 2 * dim, bias=False)
        else:
            self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
        self.norm = nn.LayerNorm(self.reduction.in_features)

    def forward(self, x):
        B, D, H, W, C = x.shape
        
        """
        Pad si las dimensiones no son pares
        """
        assert H % 2 == 0 and W % 2 == 0, f"H={H} W={W} must be even"
        
        if self.merge_d:
            assert D % 2 == 0, f"D={D} must be even for 3D merging"
            x0 = x[:, 0::2, 0::2, 0::2, :]
            x1 = x[:, 1::2, 0::2, 0::2, :]
            x2 = x[:, 0::2, 1::2, 0::2, :]
            x3 = x[:, 1::2, 1::2, 0::2, :]
            x4 = x[:, 0::2, 0::2, 1::2, :]
            x5 = x[:, 1::2, 0::2, 1::2, :]
            x6 = x[:, 0::2, 1::2, 1::2, :]
            x7 = x[:, 1::2, 1::2, 1::2, :]
            x = torch.cat([x0, x1, x2, x3, x4, x5, x6, x7], -1)
        else:
            x0 = x[:, :, 0::2, 0::2, :]
            x1 = x[:, :, 1::2, 0::2, :]
            x2 = x[:, :, 0::2, 1::2, :]
            x3 = x[:, :, 1::2, 1::2, :]
            x = torch.cat([x0, x1, x2, x3], -1)

        x = self.norm(x)
        x = self.reduction(x)
        return x

class PatchExpanding3D(nn.Module):
    """ Upsampling en H y W (y también en tiempo si es necesario) para el Decoder """
    def __init__(self, dim, dim_scale=2, expand_d=False):
        super().__init__()
        self.dim = dim
        self.dim_scale = dim_scale
        self.expand_d = expand_d
        
        factor = 4 if not expand_d else 8
        self.expand = nn.Linear(dim, factor * dim // dim_scale, bias=False)
        self.norm = nn.LayerNorm(dim // dim_scale)

    def forward(self, x):
        B, D, H, W, C = x.shape
        x = self.expand(x)
        
        C_out = C // self.dim_scale
        if self.expand_d:
            x = x.view(B, D, H, W, 2, 2, 2, C_out).permute(0, 1, 4, 2, 5, 3, 6, 7)
            x = x.reshape(B, D*2, H*2, W*2, C_out)
        else:
            x = x.view(B, D, H, W, 2, 2, C_out).permute(0, 1, 2, 4, 3, 5, 6)
            x = x.reshape(B, D, H*2, W*2, C_out)

        x = self.norm(x)
        return x


# ==========================================
# 3. INTERACCIÓN TOPOGRÁFICA / FUEGO (CROSS-ATTENTION)
# ==========================================

class FireMaskEncoder3D(nn.Module):
    """
    Codificador ligero para aislar la máscara de fuego y mapearla
    a la misma dimensionalidad de los features ocultos (embed_dim * 8) del cuello de botella.
    """
    def __init__(self, in_chans=1, embed_dim=96, max_dim_multiplier=8):
        super().__init__()
        # Para llegar al cuello de botella (etapa 4), el Swin divide el espacio 
        # progresivamente: patch_embed (/4), stage1, stage2 (/2), stage3 (/2) 
        # Total Reducción Espacial: H/16, W/16.
        # Temporalmente, el PatchEmbed restaura T/2.
        
        target_dim = embed_dim * max_dim_multiplier
        
        self.encoder = nn.Sequential(
            # Patch Embed equivalente (Temporal: /2, Espacial: /4)
            nn.Conv3d(in_chans, embed_dim, kernel_size=(2, 4, 4), stride=(2, 4, 4)),
            nn.LayerNorm([embed_dim, 12, 32, 32]), # Dimensión estática para parches 224 o similar
            nn.GELU(),
            
            # Merging 1 (Espacial: /2)
            nn.Conv3d(embed_dim, embed_dim*2, kernel_size=(1, 2, 2), stride=(1, 2, 2)),
            nn.GELU(),
            
            # Merging 2 (Espacial: /2)
            nn.Conv3d(embed_dim*2, embed_dim*4, kernel_size=(1, 2, 2), stride=(1, 2, 2)),
            nn.GELU(),
            
            # Merging 3 (Espacial: /2) -> Resolución total H/32 (o adaptativa según entrada)
            # Para mayor flexibilidad lo haremos con proyecciones dinámicas simples.
            nn.AdaptiveAvgPool3d((12, 2, 2)), # T=24//2=12, H=32//16=2, W=2 (Ejemplo para inputs 224 recortados a 32 en entrenamiento)
        )
        # Adaptativa final para machear exactamente la forma del tensor en runtime
        self.proj = nn.Conv3d(embed_dim*4, target_dim, kernel_size=1)
        
    def forward(self, x, target_shape):
        """
        x: (B, C, T, H, W) máscara de fuego
        target_shape: (B, C_target, T_target, H_target, W_target) para el pooling adaptativo final
        """
        # Extraemos las dimensiones requeridas para coincidir con `x_env` en el cuello de botella
        B, C_tgt, D_tgt, H_tgt, W_tgt = target_shape
        
        # Como hacer convoluciones directas a tamaños variables es frágil,
        # usamos un encoder de canal y un pool adaptativo global-local.
        x = nn.functional.adaptive_avg_pool3d(x, (D_tgt, H_tgt, W_tgt))
        
        # Proyectar el canal (1 -> Target_Dim)
        x = self.proj(nn.Conv3d(1, C_tgt, kernel_size=1, device=x.device)(x))
        return x

class CrossAttention3D(nn.Module):
    """
    Módulo de Atención Cruzada 3D para fusionar Topografía (Keys/Values) 
    con la Máscara de Fuego (Query).
    """
    def __init__(self, dim, num_heads=8, qkv_bias=False, attn_drop=0., proj_drop=0.):
        super().__init__()
        assert dim % num_heads == 0, f"dim {dim} must be divisible by num_heads {num_heads}"
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        # Query viene del Fuego, Key/Value vienen del Entorno (Orografía/Clima)
        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.k = nn.Linear(dim, dim, bias=qkv_bias)
        self.v = nn.Linear(dim, dim, bias=qkv_bias)

        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x_fire, x_env):
        """
        x_fire: (B, L, C) -> Query (Fuego)
        x_env: (B, L, C)  -> Key/Value (Topografía)
        """
        B, L, C = x_env.shape
        
        q = self.q(x_fire).reshape(B, L, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)
        k = self.k(x_env).reshape(B, L, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)
        v = self.v(x_env).reshape(B, L, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, L, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        
        # Suma residual (Entorno Topográfico + Interacción Fuego/Topografía)
        return x_env + x

# ==========================================
# 4. CONSTRUCTOR DEL MODELO PRINCIPAL
# ==========================================

class SwinV2_3D_FirePrediction(nn.Module):
    """
    Modelo de predicción de propagación usando Swin Transformer V2 3D.
    Integra Cross-Attention paramétrica para aislar la Orografía de la Máscara de Fuego.
    """
    def __init__(self, in_chans=12, embed_dim=96, depths=[2, 2, 6, 2], num_heads=[3, 6, 12, 24],
                 window_size=(2, 4, 4), patch_size=(2, 4, 4), mlp_ratio=4., qkv_bias=True,
                 drop_rate=0., attn_drop_rate=0.):
        
        super().__init__()
        self.num_layers = len(depths)
        self.embed_dim = embed_dim
        
        # El entorno tiene in_chans - 1 (Topografía y Clima, aislando la Máscara)
        env_chans = in_chans - 1 
        
        # Patch Embed (Downsample initial: time x 2, height x 4, width x 4)
        self.patch_embed = PatchEmbed3D(patch_size=patch_size, in_chans=env_chans, embed_dim=embed_dim)
        
        # Módulos para la Inyección de la Máscara de Fuego
        bottleneck_dim = int(embed_dim * 2 ** (self.num_layers - 1))
        
        # En vez de un conv complejo 3D manual que rompe con tamaños dinámicos (224 vs 32),
        # usamos el encoder paramétrico y un Cross-Attention en el valle.
        self.fire_proj = nn.Conv3d(1, bottleneck_dim, kernel_size=1)
        self.cross_attn = CrossAttention3D(dim=bottleneck_dim, num_heads=num_heads[-1], attn_drop=attn_drop_rate)
        
        # Build Encoder Stages
        self.layers = nn.ModuleList()
        # Stage 1 to 4
        for i_layer in range(self.num_layers):
            dim = int(embed_dim * 2 ** i_layer)
            # Spatial merging, excepto en etapas tardías si el tiempo es corto
            merge_d = False # Lo dejaremos en False para que no comprima demasiado el tiempo
            downsample = PatchMerging3D if (i_layer < self.num_layers - 1) else None
            
            layer = BasicLayer3D(
                dim=dim,
                depth=depths[i_layer],
                num_heads=num_heads[i_layer],
                window_size=window_size,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                downsample=lambda dim: downsample(dim, merge_d=merge_d) if downsample else None)
            
            self.layers.append(layer)

        # Build Decoder Stages (U-Net path)
        self.concat_backs = nn.ModuleList()
        self.up_layers = nn.ModuleList()
        
        for i_layer in range(self.num_layers - 1):
            dim = int(embed_dim * 2 ** (self.num_layers - 1 - i_layer))
            self.up_layers.append(PatchExpanding3D(dim, dim_scale=2, expand_d=False))
            self.concat_backs.append(nn.Linear(dim, dim // 2))

        # Final head to project directly to original spatial coords and next 24 frames
        # Initially, time was reduced by patch_size[0] (e.g. 2). 
        # If input T=48, and patch_size=2, T_embedded = 24.
        # This matches the desired 24 output frames exactly. Perfect.
        # Now we just need to upsample spatially.
        # After up_layers, spatial dimension is H/(patch_size[1]*...), we need to reverse patch_size
        self.final_up = PatchExpanding3D(embed_dim, dim_scale=1, expand_d=False) # H*2, W*2
        self.final_up2 = PatchExpanding3D(embed_dim, dim_scale=1, expand_d=False) # H*2, W*2 (4x total)
        
        self.output_conv = nn.Conv3d(embed_dim, 1, kernel_size=3, padding=1)

    def forward(self, x):
        """
        x: (B, T, C, H, W) donde C=12 (11 env + 1 fire_mask al final)
        Retorna: (B, 24, 1, H, W)
        """
        # 1. Separar Entorno y Máscara de Fuego
        x_env = x[:, :, :-1, :, :]   # (B, T, 11, H, W)
        x_fire = x[:, :, -1:, :, :]  # (B, T, 1, H, W)
        
        # Acomodar formato Conv3D -> (B, C, T, H, W)
        B, T, C_env, H, W = x_env.shape
        x_env = x_env.permute(0, 2, 1, 3, 4).contiguous()
        x_fire = x_fire.permute(0, 2, 1, 3, 4).contiguous()
        
        # 2. Patch Embed del Entorno
        x_env = self.patch_embed(x_env) # (B, 24, H//4, W//4, C)
        
        # 3. Encoder (Topografía)
        skips = []
        for i, layer in enumerate(self.layers):
            x_out, x_down = layer(x_env)
            skips.append(x_out)
            x_env = x_down if x_down is not None else x_out
            
        # 4. CUELLO DE BOTELLA: Cross-Attention Fuego / Topografía
        bottleneck = skips.pop() # (B, D, H_btn, W_btn, C_btn)
        B_b, D_b, H_b, W_b, C_b = bottleneck.shape
        
        # Codificar Máscara de fuego a la resolución exacta del bottleneck
        # Hacemos Pool adaptativo directamente en vez de convs frágiles
        x_f = nn.functional.adaptive_avg_pool3d(x_fire, (D_b, H_b, W_b))
        x_f = self.fire_proj(x_f) # (B, C_btn, D_b, H_b, W_b)
        x_f = x_f.permute(0, 2, 3, 4, 1).contiguous() # (B, D_b, H_b, W_b, C_btn)
        
        # Flatten para Attention (B, L, C)
        bottleneck_flat = bottleneck.view(B_b, D_b * H_b * W_b, C_b)
        x_f_flat = x_f.view(B_b, D_b * H_b * W_b, C_b)
        
        # Fusionar Fuego (Query) con Entorno (Key/Value)
        fused_flat = self.cross_attn(x_fire=x_f_flat, x_env=bottleneck_flat)
        fused = fused_flat.view(B_b, D_b, H_b, W_b, C_b)
        
        # 5. Decoder (U-Net) partiendo del mix fusionado
        x_dec = fused
        for i in range(self.num_layers - 1):
            x_dec = self.up_layers[i](x_dec) 
            skip = skips.pop() 
            
            x_dec = torch.cat([x_dec, skip], dim=-1)
            x_dec = self.concat_backs[i](x_dec)

        # 6. Salida
        x_dec = self.final_up(x_dec)
        x_dec = self.final_up2(x_dec)
        x_dec = x_dec.permute(0, 4, 1, 2, 3).contiguous()
        out = self.output_conv(x_dec) # (B, 1, 24, H, W)
        out = out.permute(0, 2, 1, 3, 4).contiguous()
        return out

if __name__ == '__main__':
    # Tests rápidos
    model = SwinV2_3D_FirePrediction(
        in_chans=15, 
        embed_dim=48, 
        depths=[2, 2, 2, 2], 
        num_heads=[3, 6, 12, 24],
        patch_size=(2, 4, 4), # Time=2, H=4, W=4
        window_size=(4, 4, 4) # Ventana atencional en el transformer
    )
    
    # Simular un tensor de entrada (Batch, Time, Channels, Height, Width)
    inputs = torch.randn(2, 48, 15, 64, 64)
    print(f"Input shape: {inputs.shape}")
    
    # Computar modelo
    outputs = model(inputs)
    print(f"Output shape: {outputs.shape}") # Debería ser (2, 24, 1, 64, 64)
    
    # Probar losses
    targets = torch.randint(0, 2, (2, 24, 1, 64, 64)).float()
    dice_loss_fn = DiceLoss()
    focal_loss_fn = FocalLoss()
    
    loss1 = dice_loss_fn(outputs, targets)
    loss2 = focal_loss_fn(outputs, targets)
    print(f"Dice Loss: {loss1.item():.4f}, Focal Loss: {loss2.item():.4f}")
