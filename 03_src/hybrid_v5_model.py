import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class PerPixelTempEncoder(nn.Module):
    """Conv1D temporal por píxel que extrae morfología V/U y eclipses secundarios."""
    def __init__(self, out_ch=16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 12, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(12, out_ch, kernel_size=5, padding=2),
            nn.GELU(),
        )

    def forward(self, cube):
        # cube: (B, T, H, W) -> (B*H*W, 1, T)
        B, T, H, W = cube.shape
        x = cube.permute(0, 2, 3, 1).reshape(B * H * W, 1, T)
        h = self.net(x)  # (B*H*W, C, T)
        # Pooling combinado (media + max + min) captura tanto caídas como asimetrías
        p_mean = h.mean(dim=-1)
        p_max  = h.amax(dim=-1)
        out = torch.cat([p_mean, p_max], dim=-1)  # (B*H*W, 2*C)
        return out.view(B, H, W, -1).permute(0, 3, 1, 2).contiguous()  # (B, 2*C, H, W)


class ResBlock2D(nn.Module):
    def __init__(self, ch, dropout=0.1):
        super().__init__()
        self.conv1 = nn.Conv2d(ch, ch, kernel_size=3, padding=1)
        self.gn1   = nn.GroupNorm(8, ch)
        self.conv2 = nn.Conv2d(ch, ch, kernel_size=3, padding=1)
        self.gn2   = nn.GroupNorm(8, ch)
        self.drop  = nn.Dropout2d(dropout)

    def forward(self, x):
        h = F.gelu(self.gn1(self.conv1(x)))
        h = self.drop(h)
        h = self.gn2(self.conv2(h))
        return F.gelu(x + h)


class HybridEphemerisGaiaAttr(nn.Module):
    """
    Modelo Híbrido Neuro-Físico v5 para validación de TOIs condicionada en Gaia DR4.
    - use_physics=True:  Híbrido completo (Rama A + Rama B con R_0 + Rama C dilución continua).
    - use_physics=False: Ablación Neural-only (solo snr/oot/transit/orbit + geom/dilución, sin R_0 ni Rama A).
    """
    def __init__(self, use_physics=True, d_model=64, dropout=0.15):
        super().__init__()
        self.use_physics = use_physics
        self.d_model = d_model

        # Ramas temporales por píxel (transit_cube y full_orbit_cube)
        self.tr_enc  = PerPixelTempEncoder(out_ch=12)   # -> 24 ch
        self.orb_enc = PerPixelTempEncoder(out_ch=8)    # -> 16 ch

        # Canales 2D: 5 si híbrido ([snr_n, snr_a, r0_n, r0_a, oot_log]), 3 si neural-only ([snr_n, snr_a, oot_log])
        n_2d_in = 5 if use_physics else 3
        in_ch = n_2d_in + 24 + 16

        self.spatial_stem = nn.Sequential(
            nn.Conv2d(in_ch, d_model, kernel_size=3, padding=1),
            nn.GroupNorm(8, d_model),
            nn.GELU(),
            ResBlock2D(d_model, dropout=dropout),
            ResBlock2D(d_model, dropout=dropout),
        )

        # Muestreo multi-escala en coordenadas Gaia DR4 (punto exacto + contexto 3x3 suavizado)
        self.ctx_pool = nn.AvgPool2d(kernel_size=3, stride=1, padding=1)

        # Dimensión por estrella: grid_sample exacto (d) + contexto local (d) + geom/dilución (9) + phys_star (6 si híbrido)
        star_in_dim = 2 * d_model + 9 + (6 if use_physics else 0)
        self.star_mlp = nn.Sequential(
            nn.Linear(star_in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

        # Puntuación por estrella (para atribución exacta Top-1 sobre Gaia DR4)
        self.star_logit_head = nn.Linear(d_model, 1)
        # Pesos de atención para resumir el conjunto de vecinas sin sesgo 1/K
        self.nb_attn_head = nn.Linear(d_model, 1)

        # Cabeza binaria On-Target vs Off-Target (invariante al número de estrellas K)
        # Entrada: [h_target (d), h_nb_attn (d), h_target - h_nb_best (d),
        #           z_0, max_nb_z, z_0 - max_nb_z, lse_mean_nb_z,
        #           global_spatial (d), glob_phys (6 si híbrido)]
        bin_in_dim = 4 * d_model + 4 + (6 if use_physics else 0)
        self.on_target_head = nn.Sequential(
            nn.Linear(bin_in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )

        # Cabeza auxiliar de multiplicidad C2 (segunda variable en el cubo)
        c2_in_dim = d_model + 16 + (6 if use_physics else 0)
        self.c2_head = nn.Sequential(
            nn.Linear(c2_in_dim, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1),
        )

        # Temperatura escalable post-hoc (fija en 1.0 durante entrenamiento, optimizada en val)
        self.register_buffer("temperature", torch.tensor(1.0))

    def _sample_at_stars(self, feat_map, coords):
        # feat_map: (B, C, H, W), coords: (B, K, 2) en píxeles [0..W-1]
        B, C, H, W = feat_map.shape
        x_norm = 2.0 * (coords[..., 0] / (W - 1.0)) - 1.0
        y_norm = 2.0 * (coords[..., 1] / (H - 1.0)) - 1.0
        grid = torch.stack([x_norm, y_norm], dim=-1).unsqueeze(2)  # (B, K, 1, 2)
        sampled = F.grid_sample(
            feat_map, grid, mode="bilinear", padding_mode="border", align_corners=True
        )  # (B, C, K, 1)
        return sampled.squeeze(-1).permute(0, 2, 1).contiguous()  # (B, K, C)

    def forward(self, maps_2d, tr_norm, orb_norm, coords, star_mask, phys_star, geom_star, glob_phys):
        if self.use_physics:
            m2d = maps_2d  # (B, 5, 11, 11)
        else:
            # Excluir canales r0_norm (idx 2) y r0_asinh (idx 3) en la ablación Neural-only
            m2d = maps_2d[:, [0, 1, 4], :, :]

        f_tr  = self.tr_enc(tr_norm)     # (B, 24, 11, 11)
        f_orb = self.orb_enc(orb_norm)   # (B, 16, 11, 11)

        f_spatial = self.spatial_stem(torch.cat([m2d, f_tr, f_orb], dim=1))  # (B, d, 11, 11)
        f_ctx     = self.ctx_pool(f_spatial)

        # Proyección diferenciable exacta en posiciones subpíxel de Gaia DR4
        s_pt  = self._sample_at_stars(f_spatial, coords)  # (B, K, d)
        s_ctx = self._sample_at_stars(f_ctx, coords)      # (B, K, d)

        if self.use_physics:
            star_in = torch.cat([s_pt, s_ctx, geom_star, phys_star], dim=-1)
        else:
            star_in = torch.cat([s_pt, s_ctx, geom_star], dim=-1)

        h_star = self.star_mlp(star_in)                          # (B, K, d)
        star_logits = self.star_logit_head(h_star).squeeze(-1)   # (B, K)
        star_logits_masked = star_logits.masked_fill(~star_mask, -1e4)

        # --- Agregación invariante a K: objetivo (idx 0) vs competidoras (idx >= 1) ---
        B, K, D = h_star.shape
        nb_mask = star_mask.clone()
        nb_mask[:, 0] = False
        has_nb = nb_mask.any(dim=1)  # (B,)

        h_target = h_star[:, 0, :]       # (B, d)
        z_target = star_logits[:, 0]     # (B,)

        # Mejor vecina por logit + resumen ponderado por atención
        nb_logits = star_logits.masked_fill(~nb_mask, -1e4)
        max_nb_z, best_nb_idx = nb_logits.max(dim=1)             # (B,)
        max_nb_z = torch.where(has_nb, max_nb_z, torch.zeros_like(max_nb_z))
        h_nb_best = h_star[torch.arange(B, device=h_star.device), best_nb_idx]
        h_nb_best = torch.where(has_nb.unsqueeze(-1), h_nb_best, torch.zeros_like(h_nb_best))

        # LogSumExp normalizado por log(N_nb) -> invariante al conteo K de vecinas
        n_nb = nb_mask.float().sum(dim=1).clamp(min=1.0)
        lse_mean_nb_z = torch.logsumexp(nb_logits, dim=1) - torch.log(n_nb)
        lse_mean_nb_z = torch.where(has_nb, lse_mean_nb_z, torch.zeros_like(lse_mean_nb_z))

        # Pooling por atención sobre las vecinas
        attn_raw = self.nb_attn_head(h_star).squeeze(-1).masked_fill(~nb_mask, -1e4)
        attn_w = torch.softmax(attn_raw, dim=1)
        attn_w = torch.where(has_nb.unsqueeze(-1), attn_w, torch.zeros_like(attn_w))
        h_nb_attn = torch.sum(h_star * attn_w.unsqueeze(-1), dim=1)  # (B, d)

        # Resumen espacial global
        g_spatial = f_spatial.mean(dim=(2, 3))  # (B, d)
        g_orb     = f_orb.amax(dim=(2, 3))      # (B, 16)

        margin_scalars = torch.stack([
            z_target,
            max_nb_z,
            z_target - max_nb_z,
            z_target - lse_mean_nb_z,
        ], dim=-1)  # (B, 4)

        bin_parts = [h_target, h_nb_attn, h_target - h_nb_best, g_spatial, margin_scalars]
        if self.use_physics:
            bin_parts.append(glob_phys)
        logit_on = self.on_target_head(torch.cat(bin_parts, dim=-1)).squeeze(-1)  # (B,)

        c2_parts = [g_spatial, g_orb]
        if self.use_physics:
            c2_parts.append(glob_phys)
        logit_c2 = self.c2_head(torch.cat(c2_parts, dim=-1)).squeeze(-1)  # (B,)

        return {
            "logit_on": logit_on,
            "prob_on": torch.sigmoid(logit_on / self.temperature.clamp(min=0.2)),
            "star_logits": star_logits_masked,
            "logit_c2": logit_c2,
        }


def apply_d4_augment(maps_2d, tr_norm, orb_norm, coords, star_mask, k_rot, do_flip, size=11):
    """
    Transformación exacta del grupo diédrico D4 sobre mapas, cubos y coordenadas subpíxel.
    Garantiza equivariancia exacta de grid_sample.
    """
    m = maps_2d
    tr = tr_norm
    ob = orb_norm
    c = coords.clone()

    if k_rot > 0:
        m  = torch.rot90(m,  k=k_rot, dims=(-2, -1))
        tr = torch.rot90(tr, k=k_rot, dims=(-2, -1))
        ob = torch.rot90(ob, k=k_rot, dims=(-2, -1))
        for _ in range(k_rot):
            x_old = c[:, 0].clone()
            y_old = c[:, 1].clone()
            c[:, 0] = y_old
            c[:, 1] = (size - 1.0) - x_old

    if do_flip:
        m  = torch.flip(m,  dims=(-1,))
        tr = torch.flip(tr, dims=(-1,))
        ob = torch.flip(ob, dims=(-1,))
        c[:, 0] = (size - 1.0) - c[:, 0]

    # Mantener en cero las posiciones de padding
    c = c * star_mask.unsqueeze(-1).float()
    return m.contiguous(), tr.contiguous(), ob.contiguous(), c
