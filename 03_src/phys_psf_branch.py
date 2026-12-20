import numpy as np
from scipy.optimize import least_squares

# Sub-grilla 3x3 por píxel para integración exacta de PSF submuestreada de TESS
_SUB_OFFSETS = np.array([-1.0 / 3.0, 0.0, 1.0 / 3.0], dtype=np.float64)
_OY, _OX = np.meshgrid(_SUB_OFFSETS, _SUB_OFFSETS, indexing="ij")
_OX = _OX.ravel()  # (9,)
_OY = _OY.ravel()  # (9,)


def eval_elliptical_psf_batch(xs, ys, sx, sy, rho, size=11):
    """
    Evalúa la PSF gaussiana elíptica integrada en píxeles para K estrellas simultáneamente.
    Devuelve tensor (K, size, size) normalizado por la integral analítica 2D.
    """
    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)
    K = len(xs)

    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64)  # (11, 11)
    # Coordenadas de los 9 sub-píxeles: (9, 11, 11)
    sub_x = xx[None, :, :] + _OX[:, None, None]
    sub_y = yy[None, :, :] + _OY[:, None, None]

    # Diferencias: (K, 9, 11, 11)
    dx = sub_x[None, :, :, :] - xs[:, None, None, None]
    dy = sub_y[None, :, :, :] - ys[:, None, None, None]

    one_m_r2 = max(1.0 - rho * rho, 1e-4)
    inv_sx = 1.0 / max(sx, 1e-3)
    inv_sy = 1.0 / max(sy, 1e-3)

    u = dx * inv_sx
    v = dy * inv_sy
    q = (u * u - 2.0 * rho * u * v + v * v) / one_m_r2
    # Promedio en la sub-grilla 3x3 y normalización analítica (conserva flujo en bordes)
    norm = 2.0 * np.pi * sx * sy * np.sqrt(one_m_r2)
    psf = np.exp(-0.5 * np.clip(q, 0.0, 80.0)).mean(axis=1) / max(norm, 1e-6)
    return psf  # (K, 11, 11)


def fit_local_psf_on_oot(oot_image, star_x, star_y, star_delta_t):
    """
    Calibra (sx, sy, rho, wcs_dx, wcs_dy) sobre oot_image usando las posiciones
    y flujos relativos conocidos de Gaia DR4 (proyección variable lineal para escala y fondo).
    """
    size = oot_image.shape[0]
    valid = np.isfinite(oot_image)
    if valid.sum() < 25 or len(star_x) == 0:
        return dict(sx=0.80, sy=0.80, rho=0.0, wcs_dx=0.0, wcs_dy=0.0, oot_r2=np.nan)

    oot = oot_image.astype(np.float64)
    bg_est = float(np.nanpercentile(oot[valid], 15))
    # Peso tipo Poisson + piso de ruido para equilibrar núcleo y alas
    sigma_w = np.sqrt(np.maximum(oot - bg_est, 0.0) + max(abs(bg_est) * 0.05, 25.0))
    inv_w = np.where(valid, 1.0 / np.maximum(sigma_w, 1.0), 0.0)

    # Usar hasta las 16 estrellas más brillantes dentro del recorte para el modelo estático
    rel_flux = np.power(10.0, -0.4 * np.clip(star_delta_t.astype(np.float64), -8.0, 12.0))
    keep = np.argsort(rel_flux)[::-1][:16]
    kx = star_x[keep].astype(np.float64)
    ky = star_y[keep].astype(np.float64)
    kf = rel_flux[keep]

    y_vec = oot[valid]
    w_vec = inv_w[valid]

    def residuals(params):
        sx, sy, rho, dx, dy = params
        psfs = eval_elliptical_psf_batch(kx + dx, ky + dy, sx, sy, rho, size=size)
        model_raw = np.tensordot(kf, psfs, axes=(0, 0))[valid]
        # Ajuste lineal ponderado rápido: y ~ scale * model_raw + bg
        A = np.column_stack([model_raw * w_vec, w_vec])
        b = y_vec * w_vec
        coef, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
        scale = max(coef[0], 0.0)
        bg = coef[1]
        pred = scale * model_raw + bg
        return (y_vec - pred) * w_vec

    p0 = np.array([0.80, 0.80, 0.0, 0.0, 0.0], dtype=np.float64)
    lb = np.array([0.50, 0.50, -0.45, -0.40, -0.40], dtype=np.float64)
    ub = np.array([1.45, 1.45,  0.45,  0.40,  0.40], dtype=np.float64)

    try:
        res = least_squares(residuals, p0, bounds=(lb, ub), loss="soft_l1", f_scale=2.0, max_nfev=35)
        sx, sy, rho, dx, dy = res.x
        # Calcular R^2 ponderado como métrica de calidad del ajuste PSF
        psfs = eval_elliptical_psf_batch(kx + dx, ky + dy, sx, sy, rho, size=size)
        m = np.tensordot(kf, psfs, axes=(0, 0))[valid]
        A = np.column_stack([m * w_vec, w_vec])
        coef, _, _, _ = np.linalg.lstsq(A, y_vec * w_vec, rcond=None)
        pred = max(coef[0], 0.0) * m + coef[1]
        ss_res = np.sum(((y_vec - pred) * w_vec) ** 2)
        y_bar = np.average(y_vec, weights=w_vec ** 2)
        ss_tot = np.sum(((y_vec - y_bar) * w_vec) ** 2)
        r2 = float(1.0 - ss_res / max(ss_tot, 1e-12))
        return dict(sx=float(sx), sy=float(sy), rho=float(rho), wcs_dx=float(dx), wcs_dy=float(dy), oot_r2=r2)
    except Exception:
        return dict(sx=0.80, sy=0.80, rho=0.0, wcs_dx=0.0, wcs_dy=0.0, oot_r2=np.nan)


def fit_free_eclipse_position(diff_image, diff_err, psf_params, init_x, init_y):
    """
    Ajuste libre de posición (x_fit, y_fit) de la imagen diferencial (estilo TESS-Localize)
    manteniendo fija la PSF local calibrada en OOT.
    """
    size = diff_image.shape[0]
    valid = np.isfinite(diff_image) & np.isfinite(diff_err) & (diff_err > 0)
    if valid.sum() < 15:
        return dict(free_x=np.nan, free_y=np.nan, free_dchi2=0.0, free_pos_err_px=np.nan)

    d_vec = diff_image[valid].astype(np.float64)
    w_vec = 1.0 / diff_err[valid].astype(np.float64)
    w2 = w_vec * w_vec
    chi2_null = float(np.sum((d_vec * w_vec) ** 2))

    # Inicializar en el píxel de mayor SNR si supera SNR > 3, si no en init_x/init_y
    snr_map = np.where(valid, diff_image / np.maximum(diff_err, 1e-6), -np.inf)
    py, px = np.unravel_index(int(np.argmax(snr_map)), snr_map.shape)
    if snr_map[py, px] > 3.0:
        x0, y0 = float(px), float(py)
    else:
        x0, y0 = float(np.clip(init_x, 0.5, size - 1.5)), float(np.clip(init_y, 0.5, size - 1.5))

    sx, sy, rho = psf_params["sx"], psf_params["sy"], psf_params["rho"]

    def res_fn(xy):
        p = eval_elliptical_psf_batch([xy[0]], [xy[1]], sx, sy, rho, size=size)[0][valid]
        denom = np.sum(w2 * p * p)
        amp = max(0.0, np.sum(w2 * d_vec * p) / max(denom, 1e-12))
        return (d_vec - amp * p) * w_vec

    try:
        res = least_squares(res_fn, [x0, y0], bounds=([-0.5, -0.5], [size - 0.5, size - 0.5]), max_nfev=30)
        fx, fy = float(res.x[0]), float(res.x[1])
        chi2_fit = float(np.sum(res.fun ** 2))
        free_dchi2 = max(0.0, chi2_null - chi2_fit)
        # Incertidumbre posicional aproximada desde la matriz Jacobiana (J^T J)^-1
        J = res.jac
        jtj = J.T @ J
        try:
            cov = np.linalg.inv(jtj)
            pos_err = float(np.sqrt(max(cov[0, 0] + cov[1, 1], 1e-8)))
        except np.linalg.LinAlgError:
            pos_err = np.nan
        return dict(free_x=fx, free_y=fy, free_dchi2=free_dchi2, free_pos_err_px=pos_err)
    except Exception:
        return dict(free_x=np.nan, free_y=np.nan, free_dchi2=0.0, free_pos_err_px=np.nan)


def evaluate_cutout_rama_a(npz_dict, max_req_depth=1.50, fit_free_pos=True):
    """
    Ejecuta toda la Rama A física sobre un diccionario cargado desde un .npz del caché.
    Devuelve:
      - star_metrics: métricas vectorizadas por estrella Gaia DR4 (índice 0 = objetivo)
      - residual_r0: mapa 2D blanqueado (11x11) tras restar la hipótesis on-target (para Rama B)
      - summary: resumen escalar del sector (PSF, chi2, centroid offset, probabilidades)
    """
    oot_image  = npz_dict["oot_image"]
    diff_image = npz_dict["diff_image"]
    diff_err   = npz_dict["diff_err"]
    star_x     = npz_dict["star_x"].astype(np.float64)
    star_y     = npz_dict["star_y"].astype(np.float64)
    star_dt    = npz_dict["star_delta_t"].astype(np.float64)
    star_req   = npz_dict["star_required_depth_42"].astype(np.float64)
    star_is_t  = npz_dict["star_is_target"].astype(bool)
    star_sid   = npz_dict["star_source_id"].astype(np.int64)
    star_sep   = npz_dict["star_sep_arcsec"].astype(np.float64)
    size       = diff_image.shape[0]

    # 1. Calibración local de PSF y micro-WCS sobre OOT
    psf_params = fit_local_psf_on_oot(oot_image, star_x, star_y, star_dt)
    cx = star_x + psf_params["wcs_dx"]
    cy = star_y + psf_params["wcs_dy"]

    # 2. Ajuste WLS en forma cerrada por cada estrella candidata i
    psfs = eval_elliptical_psf_batch(cx, cy, psf_params["sx"], psf_params["sy"], psf_params["rho"], size=size)

    valid = np.isfinite(diff_image) & np.isfinite(diff_err) & (diff_err > 0)
    W = np.where(valid, 1.0 / np.maximum(diff_err.astype(np.float64), 1e-6) ** 2, 0.0)
    D = np.where(valid, diff_image.astype(np.float64), 0.0)

    # Sumas vectorizadas sobre (H, W) para las K estrellas
    num = np.sum(W[None, :, :] * D[None, :, :] * psfs, axis=(1, 2))      # (K,)
    den = np.sum(W[None, :, :] * psfs * psfs, axis=(1, 2))               # (K,)

    amp = np.where(den > 1e-12, np.maximum(0.0, num / np.maximum(den, 1e-12)), 0.0)
    amp_err = np.where(den > 1e-12, 1.0 / np.sqrt(np.maximum(den, 1e-12)), np.inf)
    snr_star = np.where(np.isfinite(amp_err) & (amp_err > 0), amp / amp_err, 0.0)
    dchi2 = snr_star ** 2  # Identidad exacta para WLS 1-parámetro con amp >= 0

    # Mapa de residuales blanqueados R_0 tras restar la hipótesis on-target (estrella 0)
    t_idx = int(np.argmax(star_is_t)) if np.any(star_is_t) else 0
    model_0 = amp[t_idx] * psfs[t_idx]
    residual_r0 = np.where(valid, (D - model_0) / np.maximum(diff_err.astype(np.float64), 1e-6), 0.0).astype(np.float32)

    # 3. Compuerta física de dilución (objetivo siempre viable; vecinas si req_depth <= max_req_depth)
    viable = star_is_t | (star_req <= max_req_depth)

    def log_softmax_prob(scores, mask=None):
        s = scores.copy()
        if mask is not None:
            s = np.where(mask, s, -1e9)
        m = np.max(s)
        ex = np.exp(np.clip(s - m, -60.0, 0.0))
        if mask is not None:
            ex = np.where(mask, ex, 0.0)
        tot = np.sum(ex)
        return ex / tot if tot > 0 else np.zeros_like(ex)

    # Probabilidades bayesianas crudas (0.5 * dchi2 = log-likelihood ratio)
    prob_raw   = log_softmax_prob(0.5 * dchi2, mask=None)
    prob_gated = log_softmax_prob(0.5 * dchi2, mask=viable)

    # Margen de dchi2: objetivo menos mejor vecina (sin y con compuerta de dilución)
    nb_mask_all = ~star_is_t
    nb_mask_via = (~star_is_t) & viable
    best_nb_dchi2_all = float(np.max(dchi2[nb_mask_all])) if np.any(nb_mask_all) else 0.0
    best_nb_dchi2_via = float(np.max(dchi2[nb_mask_via])) if np.any(nb_mask_via) else 0.0

    # 4. Ajuste de centroide libre (estilo TESS-Localize)
    if fit_free_pos:
        free_res = fit_free_eclipse_position(diff_image, diff_err, psf_params, cx[t_idx], cy[t_idx])
        offset_px = float(np.hypot(free_res["free_x"] - cx[t_idx], free_res["free_y"] - cy[t_idx]))
        offset_arcsec = offset_px * 21.0
        offset_sigma = float(offset_px / max(free_res["free_pos_err_px"], 1e-3)) if np.isfinite(free_res["free_pos_err_px"]) else np.nan
    else:
        free_res = dict(free_x=np.nan, free_y=np.nan, free_dchi2=0.0, free_pos_err_px=np.nan)
        offset_px, offset_arcsec, offset_sigma = np.nan, np.nan, np.nan

    star_metrics = {
        "source_id": star_sid,
        "is_target": star_is_t,
        "sep_arcsec": star_sep,
        "delta_t": star_dt,
        "required_depth_42": star_req,
        "viable": viable,
        "amp": amp.astype(np.float32),
        "snr_fit": snr_star.astype(np.float32),
        "dchi2": dchi2.astype(np.float32),
        "prob_raw": prob_raw.astype(np.float32),
        "prob_gated": prob_gated.astype(np.float32),
    }

    summary = {
        "toi": float(npz_dict["toi"]),
        "tic_id": int(npz_dict["tic_id"]),
        "role": str(npz_dict["role"]),
        "sector": int(npz_dict["sector"]),
        "camera": int(npz_dict["camera"]),
        "n_stars": int(len(star_sid)),
        "n_viable_stars": int(np.sum(viable)),
        "n_valid_transits": int(npz_dict["n_valid_transits"]),
        "depth_frac": float(npz_dict["depth_frac"]),
        "max_snr_pixel": float(np.nanmax(npz_dict["snr_image"])),
        "psf_sx": psf_params["sx"],
        "psf_sy": psf_params["sy"],
        "psf_rho": psf_params["rho"],
        "wcs_dx": psf_params["wcs_dx"],
        "wcs_dy": psf_params["wcs_dy"],
        "oot_r2": psf_params["oot_r2"],
        "target_snr_fit": float(snr_star[t_idx]),
        "target_dchi2": float(dchi2[t_idx]),
        "best_nb_dchi2_all": best_nb_dchi2_all,
        "best_nb_dchi2_via": best_nb_dchi2_via,
        "margin_dchi2_all": float(dchi2[t_idx] - best_nb_dchi2_all),
        "margin_dchi2_via": float(dchi2[t_idx] - best_nb_dchi2_via),
        "prob_on_raw": float(prob_raw[t_idx]),
        "prob_on_gated": float(prob_gated[t_idx]),
        "free_dchi2": float(free_res["free_dchi2"]),
        "free_offset_px": offset_px,
        "free_offset_arcsec": offset_arcsec,
        "free_offset_sigma": offset_sigma,
    }
    return star_metrics, residual_r0, summary
