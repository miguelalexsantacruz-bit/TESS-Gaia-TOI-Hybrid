import time
import shutil
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS
from astropy.coordinates import SkyCoord
import astropy.units as u
from astroquery.mast import Tesscut

import cutout_preprocessor as cp
import phys_psf_branch as ppb

_SUB_OFF = np.array([-1.0 / 3.0, 0.0, 1.0 / 3.0], dtype=np.float64)
_OY, _OX = np.meshgrid(_SUB_OFF, _SUB_OFF, indexing="ij")
_OX = _OX.ravel()
_OY = _OY.ravel()


def eval_asymmetric_moffat_psf(x0, y0, ax, ay, rho, beta, lobe_frac=0.0, lobe_dx=0.0, lobe_dy=0.0, size=11):
    """
    PSF de Moffat elíptica integrada (3x3 subpíxeles) + lóbulo asimétrico de alas.
    Normalizada a suma unitaria (flujo total = 1.0) para inyección fotométrica exacta.
    """
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64)
    sx = xx[None, :, :] + _OX[:, None, None]
    sy = yy[None, :, :] + _OY[:, None, None]

    one_m_r2 = max(1.0 - rho * rho, 1e-4)

    def moffat_core(cx, cy, a_x, a_y):
        u_ = (sx - cx) / max(a_x, 1e-3)
        v_ = (sy - cy) / max(a_y, 1e-3)
        r2 = (u_ * u_ - 2.0 * rho * u_ * v_ + v_ * v_) / one_m_r2
        return np.power(1.0 + np.clip(r2, 0.0, 1e4), -beta).mean(axis=0)

    core = moffat_core(x0, y0, ax, ay)
    if lobe_frac > 0.0:
        lobe = moffat_core(x0 + lobe_dx, y0 + lobe_dy, ax * 1.35, ay * 1.35)
        psf = (1.0 - lobe_frac) * core + lobe_frac * lobe
    else:
        psf = core

    # Normalización analítica aproximada + recorte de borde seguro
    total = float(np.sum(psf))
    if total > 1e-9:
        psf = psf / total
    return psf


def make_transit_dip_curve(t, period, t0, dur_d, shape="U", ingress_frac=0.18,
                           sec_depth_ratio=0.0, sec_phase=0.5, ellip_amp=0.0):
    """
    Devuelve curva normalizada de pérdida de flujo L(t) >= 0 (máximo ~1.0 en tránsito primario).
    Incluye forma U (planeta con oscurecimiento al limbo) o V (EB rasante),
    eclipse secundario opcional y modulación elipsoidal fuera de tránsito.
    """
    phase = ((t - t0 + 0.5 * period) % period) / period - 0.5  # [-0.5, +0.5)
    dt = np.abs(phase * period)
    half_d = 0.5 * dur_d

    # 1. Tránsito / eclipse primario en fase 0
    dip = np.zeros_like(t, dtype=np.float64)
    in_tr = dt < half_d
    if np.any(in_tr):
        x = dt[in_tr] / half_d  # [0, 1)
        if shape == "V":
            # Perfil triangular / rasante suave
            dip[in_tr] = np.power(np.clip(1.0 - x, 0.0, 1.0), 1.15)
        else:
            # Perfil U con ingreso/egreso y curvatura suave de limb-darkening
            tau = np.clip(ingress_frac, 0.08, 0.42)
            flat_end = 1.0 - 2.0 * tau
            if flat_end <= 0.05:
                dip[in_tr] = np.sqrt(np.clip(1.0 - x * x, 0.0, 1.0))
            else:
                val = np.ones_like(x)
                # Suave curvatura limb-darkening en la base plana
                in_flat = x <= flat_end
                val[in_flat] = 0.92 + 0.08 * np.sqrt(np.clip(1.0 - (x[in_flat] / max(flat_end, 1e-3)) ** 2, 0.0, 1.0))
                # Rampa suave en ingreso/egreso
                in_ramp = x > flat_end
                r = (x[in_ramp] - flat_end) / max(1.0 - flat_end, 1e-3)
                val[in_ramp] = 0.92 * 0.5 * (1.0 + np.cos(np.pi * np.clip(r, 0.0, 1.0)))
                dip[in_tr] = val

    # 2. Eclipse secundario opcional (típico de BEBs)
    if sec_depth_ratio > 0.0:
        phase_sec = ((t - t0 - sec_phase * period + 0.5 * period) % period) / period - 0.5
        dt_sec = np.abs(phase_sec * period)
        in_sec = dt_sec < half_d
        if np.any(in_sec):
            xs = dt_sec[in_sec] / half_d
            dip[in_sec] += sec_depth_ratio * np.power(np.clip(1.0 - xs, 0.0, 1.0), 1.2)

    # 3. Modulación elipsoidal fuera de tránsito (cos(4*pi*phase))
    if ellip_amp > 0.0:
        dip += ellip_amp * (0.5 * (1.0 + np.cos(4.0 * np.pi * phase)))

    return dip


def make_c2_contaminant_curve(t, rng):
    """Genera una segunda señal variable no sincronizada (contacto sinusoidal o EB independiente)."""
    p2 = float(np.exp(rng.uniform(np.log(0.28), np.log(5.5))))
    phi0 = float(rng.uniform(0.0, 2.0 * np.pi))
    if rng.random() < 0.65:
        # Binaria de contacto / pulsador sinusoidal
        w = 2.0 * np.pi * t / p2 + phi0
        return 0.5 * (1.0 - np.cos(w)) + 0.15 * (1.0 - np.cos(2.0 * w))
    else:
        # Segunda EB separada con época y periodo aleatorios
        t0_2 = float(t.min() + rng.uniform(0.0, p2))
        d2 = float(rng.uniform(0.04, 0.16))
        return make_transit_dip_curve(t, p2, t0_2, d2, shape="V")


def inject_signal_into_cube(flux_base, t_btjd, host_x, host_y, dip_curve, total_amp_e_s,
                            psf_base, rng):
    """
    Inyecta -total_amp_e_s * dip_curve(t) * PSF_moffat(t) en el cubo 3D (T, 11, 11)
    con micro-jitter de apuntado por cadencia y distorsión asimétrica de alas.
    """
    T, H, W = flux_base.shape
    # Perturbar ligeramente el ancho respecto al ajuste gaussiano OOT + parámetros Moffat
    ax = float(np.clip(psf_base["sx"] * rng.uniform(0.88, 1.18), 0.55, 1.45))
    ay = float(np.clip(psf_base["sy"] * rng.uniform(0.88, 1.18), 0.55, 1.45))
    rho = float(np.clip(psf_base["rho"] + rng.uniform(-0.15, 0.15), -0.45, 0.45))
    beta = float(rng.uniform(2.2, 3.8))

    # Lóbulo asimétrico de alas (5%-16% de flujo desplazado 0.35-0.85 px)
    lobe_frac = float(rng.uniform(0.04, 0.16))
    ang = float(rng.uniform(0.0, 2.0 * np.pi))
    rad = float(rng.uniform(0.35, 0.85))
    lobe_dx, lobe_dy = rad * np.cos(ang), rad * np.sin(ang)

    # Pequeño error sistemático de WCS realista (~0.02-0.06 px)
    cx = float(host_x + psf_base["wcs_dx"] + rng.normal(0.0, 0.035))
    cy = float(host_y + psf_base["wcs_dy"] + rng.normal(0.0, 0.035))

    # PSF nominal y derivadas espaciales para aproximar jitter rápido por cadencia (O(T))
    psf0 = eval_asymmetric_moffat_psf(cx, cy, ax, ay, rho, beta, lobe_frac, lobe_dx, lobe_dy, size=H)
    eps = 0.05
    dpsf_dx = (eval_asymmetric_moffat_psf(cx + eps, cy, ax, ay, rho, beta, lobe_frac, lobe_dx, lobe_dy, size=H) - psf0) / eps
    dpsf_dy = (eval_asymmetric_moffat_psf(cx, cy + eps, ax, ay, rho, beta, lobe_frac, lobe_dx, lobe_dy, size=H) - psf0) / eps

    # Jitter realista por cadencia (~0.025 px RMS)
    jx = rng.normal(0.0, 0.025, size=T).astype(np.float32)
    jy = rng.normal(0.0, 0.025, size=T).astype(np.float32)

    amp_t = (total_amp_e_s * dip_curve).astype(np.float32)  # (T,)
    delta_cube = (
        amp_t[:, None, None] * psf0[None, :, :].astype(np.float32)
        + (amp_t * jx)[:, None, None] * dpsf_dx[None, :, :].astype(np.float32)
        + (amp_t * jy)[:, None, None] * dpsf_dy[None, :, :].astype(np.float32)
    )
    return flux_base - delta_cube, psf0


def extract_phase_tensors_in_memory(
    t, f, nb_proj, meta_info, period, t0, dur_d, depth_frac, role_label, field_id
):
    """
    Espejo exacto en memoria de cutout_preprocessor.process_tesscut_fits para cubos inyectados.
    """
    H = cp.CUTOUT_SIZE
    t_min, t_max = float(t.min()), float(t.max())

    k_min = int(np.floor((t_min - t0) / period))
    k_max = int(np.ceil((t_max - t0) / period))
    transit_centers = [t0 + k * period for k in range(k_min, k_max + 1)]
    transit_centers = [tc for tc in transit_centers if (t_min - 0.5 * dur_d) <= tc <= (t_max + 0.5 * dur_d)]

    half_win  = min(2.0 * dur_d, 0.45 * period)
    oot_inner = min(0.65 * dur_d, 0.30 * period)
    in_half   = min(0.45 * dur_d, 0.25 * period)

    in_resids, oot_resids, oot_frames = [], [], []
    win_dt_list, win_dflux_list = [], []
    n_valid = 0

    for tc in transit_centers:
        dt = t - tc
        in_mask = np.abs(dt) <= in_half
        if in_mask.sum() < 1:
            in_mask = np.abs(dt) <= (0.55 * dur_d)
        left_mask  = (dt >= -half_win) & (dt <= -oot_inner)
        right_mask = (dt >= oot_inner) & (dt <= half_win)
        oot_mask   = left_mask | right_mask
        if in_mask.sum() < 1 or oot_mask.sum() < 2:
            continue

        if left_mask.sum() >= 2 and right_mask.sum() >= 2:
            t_l = float(np.median(t[left_mask]))
            t_r = float(np.median(t[right_mask]))
            f_l = np.nanmedian(f[left_mask], axis=0)
            f_r = np.nanmedian(f[right_mask], axis=0)
            slope = (f_r - f_l) / max(t_r - t_l, 1e-6)
            base_in  = f_l[None, :, :] + slope[None, :, :] * (t[in_mask, None, None] - t_l)
            base_oot = f_l[None, :, :] + slope[None, :, :] * (t[oot_mask, None, None] - t_l)
            win_mask = np.abs(dt) <= half_win
            base_win = f_l[None, :, :] + slope[None, :, :] * (t[win_mask, None, None] - t_l)
        else:
            f_med = np.nanmedian(f[oot_mask], axis=0)
            base_in  = np.broadcast_to(f_med[None, :, :], (int(in_mask.sum()), H, H))
            base_oot = np.broadcast_to(f_med[None, :, :], (int(oot_mask.sum()), H, H))
            win_mask = np.abs(dt) <= half_win
            base_win = np.broadcast_to(f_med[None, :, :], (int(win_mask.sum()), H, H))

        in_resids.append(base_in - f[in_mask])
        oot_resids.append(f[oot_mask] - base_oot)
        oot_frames.append(f[oot_mask])
        if win_mask.sum() > 0:
            win_dt_list.append(dt[win_mask])
            win_dflux_list.append(f[win_mask] - base_win)
        n_valid += 1

    if n_valid == 0:
        return None

    in_stack  = np.concatenate(in_resids, axis=0)
    oot_stack = np.concatenate(oot_resids, axis=0)
    oot_raw   = np.concatenate(oot_frames, axis=0)
    n_in, n_oot = int(in_stack.shape[0]), int(oot_stack.shape[0])

    oot_image  = np.nanmedian(oot_raw, axis=0).astype(np.float32)
    diff_image = np.nanmedian(in_stack, axis=0).astype(np.float32)
    oot_rms    = cp.robust_mad_std(oot_stack, axis=0).astype(np.float32)
    med_rms    = float(np.nanmedian(oot_rms[oot_rms > 0])) if np.any(oot_rms > 0) else 1.0
    oot_rms    = np.where(np.isfinite(oot_rms) & (oot_rms > 1e-6), oot_rms, med_rms)

    diff_err  = (1.2533 * oot_rms * np.sqrt(1.0 / max(n_in, 1) + 1.0 / max(n_oot, 1))).astype(np.float32)
    snr_image = (diff_image / np.maximum(diff_err, 1e-6)).astype(np.float32)

    # Cubo fase-doblado (25 x 11 x 11)
    win_dt    = np.concatenate(win_dt_list, axis=0)
    win_dflux = np.concatenate(win_dflux_list, axis=0)
    edges = np.linspace(-half_win, half_win, cp.N_TRANSIT_BINS + 1)
    transit_cube = np.zeros((cp.N_TRANSIT_BINS, H, H), dtype=np.float32)
    transit_bin_counts = np.zeros(cp.N_TRANSIT_BINS, dtype=np.int32)
    for b in range(cp.N_TRANSIT_BINS):
        m = (win_dt >= edges[b]) & (win_dt < edges[b + 1]) if b < cp.N_TRANSIT_BINS - 1 else (win_dt >= edges[b]) & (win_dt <= edges[b + 1])
        transit_bin_counts[b] = int(m.sum())
        if m.sum() > 0:
            transit_cube[b] = np.nanmedian(win_dflux[m], axis=0)

    # Cubo de órbita completa (16 x 11 x 11)
    phase = ((t - t0 + 0.5 * period) % period) / period - 0.5
    f_zero = f - np.nanmedian(f, axis=0, keepdims=True)
    orb_edges = np.linspace(-0.5, 0.5, cp.N_ORBIT_BINS + 1)
    full_orbit_cube = np.zeros((cp.N_ORBIT_BINS, H, H), dtype=np.float32)
    full_orbit_counts = np.zeros(cp.N_ORBIT_BINS, dtype=np.int32)
    for b in range(cp.N_ORBIT_BINS):
        m = (phase >= orb_edges[b]) & (phase < orb_edges[b + 1])
        full_orbit_counts[b] = int(m.sum())
        if m.sum() > 0:
            full_orbit_cube[b] = np.nanmedian(f_zero[m], axis=0)

    flux_frac_42 = nb_proj["flux_frac_42"].fillna(0.0).values.astype(np.float32)
    req_depth = np.where(flux_frac_42 > 1e-6, depth_frac / flux_frac_42, 999.0).astype(np.float32)
    pvf = nb_proj["phot_variable_flag"].astype(str).str.upper().values if "phot_variable_flag" in nb_proj.columns else np.array(["NOT_AVAILABLE"] * len(nb_proj))
    var_flag_int = np.where(pvf == "VARIABLE", 1, 0).astype(np.int8)

    return {
        "toi": np.float64(-float(field_id)),
        "tic_id": np.int64(field_id),
        "role": np.str_(role_label),
        "sector": np.int32(meta_info["sector"]),
        "camera": np.int32(meta_info["camera"]),
        "ccd": np.int32(meta_info["ccd"]),
        "cadence_min": np.float32(meta_info["cadence_min"]),
        "obs_bjd_mid": np.float64(meta_info["obs_bjd_mid"]),
        "period_d": np.float64(period),
        "t0_btjd": np.float64(t0),
        "duration_d": np.float64(dur_d),
        "depth_frac": np.float32(depth_frac),
        "n_valid_transits": np.int32(n_valid),
        "n_in_cadences": np.int32(n_in),
        "n_oot_cadences": np.int32(n_oot),
        "half_win_d": np.float32(half_win),
        "oot_image": oot_image,
        "diff_image": diff_image,
        "diff_err": diff_err,
        "snr_image": snr_image,
        "oot_rms_image": oot_rms,
        "transit_cube": transit_cube,
        "transit_bin_counts": transit_bin_counts,
        "full_orbit_cube": full_orbit_cube,
        "full_orbit_counts": full_orbit_counts,
        "star_source_id": nb_proj["source_id"].values.astype(np.int64),
        "star_is_target": nb_proj["is_target"].values.astype(np.bool_),
        "star_x": nb_proj["x_px"].values.astype(np.float32),
        "star_y": nb_proj["y_px"].values.astype(np.float32),
        "star_sep_arcsec": nb_proj["sep_arcsec"].values.astype(np.float32),
        "star_tmag": nb_proj["tmag_gaia"].values.astype(np.float32),
        "star_delta_t": nb_proj["delta_t"].fillna(0.0).values.astype(np.float32),
        "star_flux_frac_21": nb_proj["flux_frac_21"].fillna(0.0).values.astype(np.float32),
        "star_flux_frac_42": flux_frac_42,
        "star_required_depth_42": req_depth,
        "star_ruwe": nb_proj["ruwe"].fillna(-1.0).values.astype(np.float32) if "ruwe" in nb_proj.columns else np.full(len(nb_proj), -1.0, dtype=np.float32),
        "star_ipd_multi_peak": nb_proj["ipd_frac_multi_peak"].fillna(-1.0).values.astype(np.float32) if "ipd_frac_multi_peak" in nb_proj.columns else np.full(len(nb_proj), -1.0, dtype=np.float32),
        "star_gaia_phot_scatter": nb_proj["gaia_phot_scatter"].fillna(-1.0).values.astype(np.float32) if "gaia_phot_scatter" in nb_proj.columns else np.full(len(nb_proj), -1.0, dtype=np.float32),
        "star_phot_var_flag": var_flag_int,
    }


def generate_field_injections(field_row, neighbors_df, cache_dir, seed_offset=0, retries=3):
    """
    Descarga 1 cubo FFI real de 11x11 para `field_row`, inyecta hasta 4 escenarios
    emparejados (ON_TARGET, OFF_TARGET_SUB10, OFF_TARGET_10_35, C2_DUAL), corre Rama A
    sobre cada escenario y guarda .npz compactos en `cache_dir`. Reanudable.
    """
    cache_dir = Path(cache_dir)
    fid = int(field_row["field_id"])
    split = str(field_row["split"])
    prefix = f"F{fid}"

    # Reanudación rápida: si ya existen >= 3 escenarios guardados para este campo, leer índice
    existing = sorted(cache_dir.glob(f"{prefix}_*.npz"))
    if len(existing) >= 3:
        recs = []
        for p in existing:
            with np.load(p, allow_pickle=False) as d:
                recs.append({
                    "field_id": fid, "split": split, "scenario": str(d["gt_scenario"]),
                    "sector": int(d["sector"]), "camera": int(d["camera"]),
                    "gt_is_on_target": int(d["gt_is_on_target"]),
                    "gt_host_star_idx": int(d["gt_host_star_idx"]),
                    "gt_has_c2": int(d["gt_has_c2"]),
                    "gt_host_sep_arcsec": float(d["gt_host_sep_arcsec"]),
                    "gt_host_delta_t": float(d["gt_host_delta_t"]),
                    "depth_ppm": float(d["depth_frac"]) * 1e6,
                    "max_snr": float(np.nanmax(d["snr_image"])),
                    "ra_prob_on_gated": float(d["ra_prob_on_gated"]),
                    "ra_margin_dchi2_via": float(d["ra_margin_dchi2_via"]),
                    "n_stars": int(len(d["star_x"])),
                    "npz_path": p.name, "status": "cached"
                })
        return recs, None

    rng = np.random.default_rng(fid * 31 + seed_offset)
    coord = SkyCoord(ra=float(field_row["ra_deg"]) * u.deg, dec=float(field_row["dec_deg"]) * u.deg, frame="icrs")

    # 1. Elegir un sector FFI prioritario (10-min primero)
    sectors = []
    last_err = None
    for att in range(retries):
        try:
            stbl = Tesscut.get_sectors(coordinates=coord)
            if stbl is not None and len(stbl) > 0:
                sectors = sorted({int(s) for s in stbl["sector"]}, key=cp.rank_sector_priority)
            break
        except Exception as e:
            last_err = f"get_sectors: {str(e)[:100]}"
            time.sleep(2 * (att + 1))

    if not sectors:
        return [], last_err or "Sin sectores FFI"

    # 2. Descargar FITS en /tmp y cargar cubo en memoria
    tmp_dir = Path(tempfile.mkdtemp(prefix=f"inj_{fid}_"))
    fits_file, sec_used = None, None
    try:
        for sec in sectors[:2]:
            for att in range(retries):
                try:
                    man = Tesscut.download_cutouts(coordinates=coord, size=cp.CUTOUT_SIZE, sector=sec, path=str(tmp_dir))
                    if man is not None and len(man) > 0:
                        fits_file = Path(man["Local Path"][0])
                        sec_used = sec
                        break
                except Exception as e:
                    last_err = f"S{sec} dl: {str(e)[:100]}"
                    time.sleep(2 * (att + 1))
            if fits_file is not None and fits_file.exists():
                break

        if fits_file is None or not fits_file.exists():
            return [], last_err or "Fallo descarga TESScut"

        with fits.open(fits_file) as hdul:
            data = hdul[1].data
            h1, h2 = hdul[1].header, hdul[2].header
            time_btjd = np.asarray(data["TIME"], dtype=np.float64)
            flux_raw  = np.asarray(data["FLUX"], dtype=np.float32)
            quality   = np.asarray(data["QUALITY"], dtype=np.int32)
            bjdref    = float(h1.get("BJDREFI", 2457000)) + float(h1.get("BJDREFF", 0.0))
            camera    = int(h1.get("CAMERA", -1))
            ccd       = int(h1.get("CCD", -1))
            wcs       = WCS(h2)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    if flux_raw.ndim != 3 or flux_raw.shape[1] != cp.CUTOUT_SIZE or flux_raw.shape[2] != cp.CUTOUT_SIZE:
        return [], f"Shape inválida: {flux_raw.shape}"

    good = np.isfinite(time_btjd) & np.isfinite(flux_raw[:, 5, 5]) & (quality == 0)
    if good.sum() < 80:
        good = np.isfinite(time_btjd) & np.isfinite(flux_raw[:, 5, 5]) & ((quality & 175) == 0)
    if good.sum() < 60:
        return [], f"Muy pocas cadencias ({good.sum()})"

    t = time_btjd[good]
    f_clean = flux_raw[good]
    cadence_min = float(np.nanmedian(np.diff(t)) * 1440.0)
    obs_bjd_mid = float(np.nanmedian(t) + bjdref)
    meta_info = dict(sector=sec_used, camera=camera, ccd=ccd, cadence_min=cadence_min, obs_bjd_mid=obs_bjd_mid)

    # 3. Proyectar vecinos Gaia DR4 a píxeles de este sector
    nb = neighbors_df.copy()
    nb["is_target"] = nb["is_target"].astype(bool)
    nb = nb.sort_values(by=["is_target", "sep_arcsec"], ascending=[False, True]).reset_index(drop=True)
    ra_o, dec_o = cp.propagate_gaia_to_epoch(
        nb["gaia_ra"].values.astype(np.float64),
        nb["gaia_dec"].values.astype(np.float64),
        nb["pmra"].values.astype(np.float64) if "pmra" in nb.columns else np.zeros(len(nb)),
        nb["pmdec"].values.astype(np.float64) if "pmdec" in nb.columns else np.zeros(len(nb)),
        obs_bjd_mid,
    )
    x_px, y_px = wcs.world_to_pixel_values(ra_o, dec_o)
    nb["x_px"], nb["y_px"] = x_px, y_px
    in_b = nb["is_target"] | ((nb["x_px"] >= -0.5) & (nb["x_px"] <= cp.CUTOUT_SIZE - 0.5) & (nb["y_px"] >= -0.5) & (nb["y_px"] <= cp.CUTOUT_SIZE - 0.5))
    nb = nb[in_b].head(cp.MAX_STARS).reset_index(drop=True)
    if len(nb) < 2 or not bool(nb["is_target"].iloc[0]):
        return [], "Objetivo o vecinos insuficientes dentro del recorte"

    # 4. Calibrar PSF base y flujo de apertura 3x3 sobre la imagen OOT real
    oot_base = np.nanmedian(f_clean, axis=0).astype(np.float32)
    psf_base = ppb.fit_local_psf_on_oot(oot_base, nb["x_px"].values, nb["y_px"].values, nb["delta_t"].values)

    bg_sky = float(np.nanpercentile(oot_base, 15))
    tx = int(np.clip(round(float(nb["x_px"].iloc[0])), 1, cp.CUTOUT_SIZE - 2))
    ty = int(np.clip(round(float(nb["y_px"].iloc[0])), 1, cp.CUTOUT_SIZE - 2))
    ap_slice = (slice(ty - 1, ty + 2), slice(tx - 1, tx + 2))
    f_tot_ap = float(np.sum(np.maximum(oot_base[ap_slice] - bg_sky, 0.0)))
    if f_tot_ap < 50.0:
        return [], f"Flujo de apertura demasiado bajo ({f_tot_ap:.1f})"

    # Estimar fracción de flujo real en apertura por cada estrella (para física de dilución exacta)
    psfs_oot = ppb.eval_elliptical_psf_batch(
        nb["x_px"].values + psf_base["wcs_dx"], nb["y_px"].values + psf_base["wcs_dy"],
        psf_base["sx"], psf_base["sy"], psf_base["rho"], size=cp.CUTOUT_SIZE
    )
    c_ap_all = np.array([float(np.sum(psfs_oot[i][ap_slice])) for i in range(len(nb))])
    rel_f = np.power(10.0, -0.4 * np.clip(nb["delta_t"].values.astype(np.float64), -8.0, 12.0))
    ap_contrib = rel_f * c_ap_all
    star_ap_frac = ap_contrib / max(float(np.sum(ap_contrib)), 1e-9)

    # 5. Seleccionar estrellas candidatas para cada escenario
    nb_idx_sub10_faint = [i for i in range(1, len(nb)) if nb["sep_arcsec"].iloc[i] <= 10.0 and 1.5 <= nb["delta_t"].iloc[i] <= 6.5 and star_ap_frac[i] >= 0.0005]
    nb_idx_sub10_any   = [i for i in range(1, len(nb)) if nb["sep_arcsec"].iloc[i] <= 10.0 and nb["delta_t"].iloc[i] <= 6.5 and star_ap_frac[i] >= 0.0005]
    nb_idx_10_35       = [i for i in range(1, len(nb)) if 10.0 < nb["sep_arcsec"].iloc[i] <= 35.0 and nb["delta_t"].iloc[i] <= 6.5 and (nb["flux_frac_42"].iloc[i] >= 0.0005)]

    host_sub10 = int(rng.choice(nb_idx_sub10_faint)) if nb_idx_sub10_faint else (int(rng.choice(nb_idx_sub10_any)) if nb_idx_sub10_any else None)
    host_10_35 = int(rng.choice(nb_idx_10_35)) if nb_idx_10_35 else None

    # Determinar profundidad compartida para emparejar ON_TARGET y OFF_TARGET_SUB10 (cero atajos)
    if host_sub10 is not None:
        dmax_sub10 = min(0.025, 0.85 * max(float(star_ap_frac[host_sub10]), float(nb["flux_frac_42"].iloc[host_sub10])))
        dmin_sub10 = min(0.00035, dmax_sub10 * 0.5)
        shared_depth = float(np.exp(rng.uniform(np.log(max(dmin_sub10, 0.00025)), np.log(max(dmax_sub10, 0.0004)))))
    else:
        shared_depth = float(np.exp(rng.uniform(np.log(0.0004), np.log(0.02))))

    # Lista de escenarios a construir: (nombre, host_idx, depth_target, add_c2)
    scenarios = []
    # Escenario 1: ON_TARGET (planeta limpio con la misma profundidad emparejada)
    scenarios.append(("ON_TARGET", 0, float(np.clip(shared_depth * rng.uniform(0.85, 1.15), 0.0003, 0.03)), False))

    # Escenario 2: OFF_TARGET_SUB10 (el régimen más difícil <10'')
    if host_sub10 is not None:
        scenarios.append(("OFF_TARGET_SUB10", host_sub10, shared_depth, False))

    # Escenario 3: OFF_TARGET_10_35 (blends medios y alas)
    if host_10_35 is not None:
        dmax_w = min(0.025, 0.85 * float(nb["flux_frac_42"].iloc[host_10_35]))
        d_w = float(np.exp(rng.uniform(np.log(min(0.00035, dmax_w * 0.5 + 1e-5)), np.log(max(dmax_w, 0.0004)))))
        scenarios.append(("OFF_TARGET_10_35", host_10_35, d_w, False))

    # Escenario 4: C2_DUAL (50% on-target + contaminante, 50% off-target + contaminante)
    if rng.random() < 0.5 or (host_sub10 is None and host_10_35 is None):
        scenarios.append(("C2_DUAL_ON", 0, float(np.exp(rng.uniform(np.log(0.0005), np.log(0.015)))), True))
    else:
        h_c2 = host_sub10 if host_sub10 is not None else host_10_35
        dmax_c2 = min(0.02, 0.85 * max(float(star_ap_frac[h_c2]), float(nb["flux_frac_42"].iloc[h_c2])))
        d_c2 = float(np.exp(rng.uniform(np.log(min(0.0004, dmax_c2 * 0.5 + 1e-5)), np.log(max(dmax_c2, 0.0005)))))
        scenarios.append(("C2_DUAL_OFF", h_c2, d_c2, True))

    t_span = float(t.max() - t.min())
    records = []

    for sc_name, host_idx, obs_depth, add_c2 in scenarios:
        # Periodo que asegure entre 2 y 20 tránsitos dentro del sector
        period = float(np.exp(rng.uniform(np.log(0.85), np.log(min(11.5, max(t_span * 0.45, 2.0))))))
        t0 = float(t.min() + rng.uniform(0.15 * period, 0.85 * period))
        dur_hr = float(np.clip(rng.uniform(1.0, 5.5), 0.8, 0.14 * period * 24.0))
        dur_d = dur_hr / 24.0

        is_on = (host_idx == 0)
        if is_on:
            shape = "U" if rng.random() < 0.85 else "V"
            sec_ratio = 0.0
            ellip_amp = 0.0
        else:
            shape = "V" if rng.random() < 0.72 else "U"
            sec_ratio = float(rng.uniform(0.15, 0.75)) if rng.random() < 0.45 else 0.0
            ellip_amp = float(rng.uniform(0.04, 0.18)) if rng.random() < 0.35 else 0.0

        dip = make_transit_dip_curve(
            t, period, t0, dur_d, shape=shape,
            ingress_frac=float(rng.uniform(0.10, 0.25)),
            sec_depth_ratio=sec_ratio,
            sec_phase=float(rng.uniform(0.45, 0.55)),
            ellip_amp=ellip_amp,
        )

        # Amplitud total en e-/s necesaria para producir `obs_depth` en la apertura objetivo
        c_ap_host = max(float(c_ap_all[host_idx]), 0.08)
        total_amp_e_s = obs_depth * f_tot_ap / c_ap_host
        # Cota física de seguridad respecto al flujo intrínseco de la estrella anfitriona
        host_flux_est = f_tot_ap * (rel_f[host_idx] / max(float(np.sum(ap_contrib)), 1e-9))
        intr_depth = float(total_amp_e_s / max(host_flux_est, 1.0))
        if intr_depth > 0.95:
            scale_down = 0.90 / intr_depth
            total_amp_e_s *= scale_down
            obs_depth *= scale_down
            intr_depth = 0.90

        f_inj, _ = inject_signal_into_cube(
            f_clean, t, float(nb["x_px"].iloc[host_idx]), float(nb["y_px"].iloc[host_idx]),
            dip, total_amp_e_s, psf_base, rng
        )

        # Inyección opcional de segunda variable no sincronizada (C2) en otra estrella
        c2_idx = -1
        if add_c2 and len(nb) >= 2:
            other_stars = [j for j in range(len(nb)) if j != host_idx and nb["delta_t"].iloc[j] <= 5.5]
            if other_stars:
                c2_idx = int(rng.choice(other_stars))
                c2_curve = make_c2_contaminant_curve(t, rng)
                c2_amp = float(rng.uniform(0.002, 0.025)) * f_tot_ap
                f_inj, _ = inject_signal_into_cube(
                    f_inj, t, float(nb["x_px"].iloc[c2_idx]), float(nb["y_px"].iloc[c2_idx]),
                    c2_curve, c2_amp, psf_base, rng
                )

        # Extracción fase-alineada idéntica a TOIs reales
        payload = extract_phase_tensors_in_memory(
            t, f_inj, nb, meta_info, period, t0, dur_d, obs_depth, sc_name, fid
        )
        if payload is None:
            continue

        # Ejecutar Rama A física directamente y almacenar resultados junto a los tensores
        sm, r0, summ = ppb.evaluate_cutout_rama_a(payload, max_req_depth=1.50, fit_free_pos=True)

        payload.update({
            # Salidas precalculadas de Rama A (para entrenamiento instantáneo en GPU)
            "ra_residual_r0": r0.astype(np.float32),
            "ra_amp": sm["amp"].astype(np.float32),
            "ra_snr_fit": sm["snr_fit"].astype(np.float32),
            "ra_dchi2": sm["dchi2"].astype(np.float32),
            "ra_prob_raw": sm["prob_raw"].astype(np.float32),
            "ra_prob_gated": sm["prob_gated"].astype(np.float32),
            "ra_psf_params": np.array([summ["psf_sx"], summ["psf_sy"], summ["psf_rho"], summ["wcs_dx"], summ["wcs_dy"]], dtype=np.float32),
            "ra_oot_r2": np.float32(summ["oot_r2"]),
            "ra_prob_on_raw": np.float32(summ["prob_on_raw"]),
            "ra_prob_on_gated": np.float32(summ["prob_on_gated"]),
            "ra_margin_dchi2_all": np.float32(summ["margin_dchi2_all"]),
            "ra_margin_dchi2_via": np.float32(summ["margin_dchi2_via"]),
            "ra_free_offset_px": np.float32(summ["free_offset_px"]),
            "ra_free_offset_sigma": np.float32(summ["free_offset_sigma"]),
            "ra_free_dchi2": np.float32(summ["free_dchi2"]),
            # Etiquetas exactas Ground Truth de la inyección
            "split": np.str_(split),
            "gt_scenario": np.str_(sc_name),
            "gt_is_on_target": np.int8(1 if is_on else 0),
            "gt_host_star_idx": np.int32(host_idx),
            "gt_host_source_id": np.int64(nb["source_id"].iloc[host_idx]),
            "gt_host_sep_arcsec": np.float32(nb["sep_arcsec"].iloc[host_idx]),
            "gt_host_delta_t": np.float32(nb["delta_t"].iloc[host_idx]),
            "gt_inj_obs_depth_frac": np.float32(obs_depth),
            "gt_inj_intrinsic_depth": np.float32(intr_depth),
            "gt_inj_shape": np.str_(shape),
            "gt_has_c2": np.int8(1 if c2_idx >= 0 else 0),
            "gt_c2_star_idx": np.int32(c2_idx),
        })

        out_path = cache_dir / f"{prefix}_{sc_name}.npz"
        np.savez_compressed(out_path, **payload)
        records.append({
            "field_id": fid, "split": split, "scenario": sc_name,
            "sector": int(sec_used), "camera": int(camera),
            "gt_is_on_target": int(1 if is_on else 0),
            "gt_host_star_idx": int(host_idx),
            "gt_has_c2": int(1 if c2_idx >= 0 else 0),
            "gt_host_sep_arcsec": float(nb["sep_arcsec"].iloc[host_idx]),
            "gt_host_delta_t": float(nb["delta_t"].iloc[host_idx]),
            "depth_ppm": float(obs_depth) * 1e6,
            "max_snr": float(np.nanmax(payload["snr_image"])),
            "ra_prob_on_gated": float(summ["prob_on_gated"]),
            "ra_margin_dchi2_via": float(summ["margin_dchi2_via"]),
            "n_stars": int(len(nb)),
            "npz_path": out_path.name, "status": "ok"
        })

    return records, (None if records else "Ningún escenario válido generado")
