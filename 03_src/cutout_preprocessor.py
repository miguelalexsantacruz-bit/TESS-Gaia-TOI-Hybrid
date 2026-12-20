import re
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

GAIA_DR4_REF_EPOCH = 2017.5
CUTOUT_SIZE = 11
N_TRANSIT_BINS = 25
N_ORBIT_BINS = 16
MAX_STARS = 24


def parse_exofop_sectors(sec_str):
    """Extrae lista ordenada de enteros de la columna Sectors de ExoFOP."""
    if sec_str is None or (isinstance(sec_str, float) and np.isnan(sec_str)):
        return []
    return sorted({int(x) for x in re.findall(r"\d+", str(sec_str))})


def rank_sector_priority(sector_id):
    """
    Prioriza sectores de 10-min (S27-S55: buen muestreo + descarga rápida),
    luego 200-seg (S56+: mayor resolución temporal), luego 30-min (S1-S26).
    """
    if 27 <= sector_id <= 55:
        return (0, -sector_id)
    if sector_id >= 56:
        return (1, -sector_id)
    return (2, -sector_id)


def select_sectors_for_toi(ra_deg, dec_deg, exofop_sectors_str, max_sectors=2):
    """Consulta sectores FFI disponibles en MAST y prioriza los reportados por ExoFOP."""
    coord = SkyCoord(ra=ra_deg * u.deg, dec=dec_deg * u.deg, frame="icrs")
    sec_tbl = Tesscut.get_sectors(coordinates=coord)
    if sec_tbl is None or len(sec_tbl) == 0:
        return []
    avail = sorted({int(s) for s in sec_tbl["sector"]})
    reported = parse_exofop_sectors(exofop_sectors_str)

    # Priorizar intersección con sectores donde se detectó el TOI
    preferred = [s for s in avail if s in reported]
    others    = [s for s in avail if s not in reported]
    preferred.sort(key=rank_sector_priority)
    others.sort(key=rank_sector_priority)
    ordered = preferred + others
    return ordered[:max_sectors]


def propagate_gaia_to_epoch(ra_deg, dec_deg, pmra_masyr, pmdec_masyr, obs_bjd, ref_epoch=GAIA_DR4_REF_EPOCH):
    """Propaga coordenadas Gaia (ra, dec) por movimiento propio a la época media del sector TESS."""
    obs_year = 2000.0 + (obs_bjd - 2451545.0) / 365.25
    dt_yr = obs_year - ref_epoch
    pmra = np.where(np.isfinite(pmra_masyr), pmra_masyr, 0.0)
    pmdec = np.where(np.isfinite(pmdec_masyr), pmdec_masyr, 0.0)
    cos_dec = np.clip(np.cos(np.deg2rad(dec_deg)), 1e-4, 1.0)
    ra_obs  = ra_deg + (pmra * dt_yr / 3.6e6) / cos_dec
    dec_obs = dec_deg + (pmdec * dt_yr / 3.6e6)
    return ra_obs, dec_obs


def robust_mad_std(arr, axis=0):
    """Desviación estándar robusta basada en MAD."""
    med = np.nanmedian(arr, axis=axis, keepdims=True)
    mad = np.nanmedian(np.abs(arr - med), axis=axis)
    return 1.4826 * mad


def process_tesscut_fits(
    fits_path,
    toi_row,
    neighbors_df,
    sector_id,
    n_transit_bins=N_TRANSIT_BINS,
    n_orbit_bins=N_ORBIT_BINS,
    max_stars=MAX_STARS,
):
    """
    Procesa un FITS de TESScut 11x11 y devuelve un diccionario listo para np.savez_compressed.
    """
    with fits.open(fits_path) as hdul:
        data = hdul[1].data
        h1 = hdul[1].header
        h2 = hdul[2].header

        time_btjd = np.asarray(data["TIME"], dtype=np.float64)
        flux = np.asarray(data["FLUX"], dtype=np.float32)
        quality = np.asarray(data["QUALITY"], dtype=np.int32)

        bjdref = float(h1.get("BJDREFI", 2457000)) + float(h1.get("BJDREFF", 0.0))
        camera = int(h1.get("CAMERA", -1))
        ccd    = int(h1.get("CCD", -1))
        wcs = WCS(h2)
        wcs_header_str = h2.tostring(sep="\n", endcard=True, padding=False)

    if flux.ndim != 3 or flux.shape[1] != CUTOUT_SIZE or flux.shape[2] != CUTOUT_SIZE:
        raise ValueError(f"Forma inesperada del cubo: {flux.shape}")

    # 1. Filtrado de cadencias válidas
    finite_time = np.isfinite(time_btjd)
    finite_center = np.isfinite(flux[:, CUTOUT_SIZE // 2, CUTOUT_SIZE // 2])
    good = finite_time & finite_center & (quality == 0)
    if good.sum() < 50:
        # Respaldo relajado si el sector tiene banderas suaves
        good = finite_time & finite_center & ((quality & 175) == 0)
    if good.sum() < 30:
        raise ValueError(f"Muy pocas cadencias válidas ({good.sum()})")

    t = time_btjd[good]
    f = flux[good]  # (T, 11, 11)
    cadence_min = float(np.nanmedian(np.diff(t)) * 1440.0) if len(t) > 2 else np.nan
    obs_bjd_mid = float(np.nanmedian(t) + bjdref)

    # 2. Efemérides en BTJD
    epoch_raw = float(toi_row["epoch_bjd"])
    t0 = epoch_raw - bjdref if epoch_raw > 2400000.0 else epoch_raw
    period = float(toi_row["period_d"]) if np.isfinite(toi_row["period_d"]) else np.nan
    dur_hr = float(toi_row["duration_hr"]) if np.isfinite(toi_row["duration_hr"]) and toi_row["duration_hr"] > 0 else 2.5
    dur_d = np.clip(dur_hr / 24.0, 0.015, 0.75)

    t_min, t_max = float(t.min()), float(t.max())
    if np.isfinite(period) and period > 0.05:
        k_min = int(np.floor((t_min - t0) / period))
        k_max = int(np.ceil((t_max - t0) / period))
        transit_centers = [t0 + k * period for k in range(k_min, k_max + 1)]
        transit_centers = [tc for tc in transit_centers if (t_min - 0.5 * dur_d) <= tc <= (t_max + 0.5 * dur_d)]
        half_win = min(2.0 * dur_d, 0.45 * period)
        oot_inner = min(0.65 * dur_d, 0.30 * period)
        in_half   = min(0.45 * dur_d, 0.25 * period)
    else:
        # Tránsito único
        transit_centers = [t0] if (t_min - 0.5 * dur_d) <= t0 <= (t_max + 0.5 * dur_d) else []
        half_win  = 2.0 * dur_d
        oot_inner = 0.65 * dur_d
        in_half   = 0.45 * dur_d

    if len(transit_centers) == 0:
        raise ValueError("Ningún tránsito cae dentro de este sector")

    # 3. Extracción local por tránsito (cancela luz dispersa y rotación estelar por píxel)
    in_resids_list = []     # oot_baseline - flux_in  (> 0 cuando hay caída)
    oot_resids_list = []    # flux_oot - oot_baseline (~ 0 fuera de tránsito)
    win_dt_list = []        # tiempo relativo dt en [-half_win, +half_win]
    win_dflux_list = []     # flux - oot_baseline (< 0 durante tránsito)
    oot_frames_list = []
    n_valid_transits = 0

    for tc in transit_centers:
        dt = t - tc
        in_mask = np.abs(dt) <= in_half
        if in_mask.sum() < 1:
            # Ampliar ligeramente a 0.55*D si el tránsito es muy corto respecto a la cadencia
            in_mask = np.abs(dt) <= (0.55 * dur_d)
        left_mask  = (dt >= -half_win) & (dt <= -oot_inner)
        right_mask = (dt >= oot_inner) & (dt <= half_win)
        oot_mask   = left_mask | right_mask

        if in_mask.sum() < 1 or oot_mask.sum() < 2:
            continue

        # Línea base local lineal entre flanco izquierdo y derecho si ambos existen
        if left_mask.sum() >= 2 and right_mask.sum() >= 2:
            t_l = float(np.median(t[left_mask]))
            t_r = float(np.median(t[right_mask]))
            f_l = np.nanmedian(f[left_mask], axis=0)
            f_r = np.nanmedian(f[right_mask], axis=0)
            slope = (f_r - f_l) / max(t_r - t_l, 1e-6)
            def eval_base(t_arr):
                return f_l[None, :, :] + slope[None, :, :] * (t_arr[:, None, None] - t_l)
        else:
            f_med = np.nanmedian(f[oot_mask], axis=0)
            def eval_base(t_arr):
                return np.broadcast_to(f_med[None, :, :], (len(t_arr), CUTOUT_SIZE, CUTOUT_SIZE))

        base_in = eval_base(t[in_mask])
        base_oot = eval_base(t[oot_mask])
        in_resids_list.append(base_in - f[in_mask])
        oot_resids_list.append(f[oot_mask] - base_oot)
        oot_frames_list.append(f[oot_mask])

        win_mask = np.abs(dt) <= half_win
        if win_mask.sum() > 0:
            base_win = eval_base(t[win_mask])
            win_dt_list.append(dt[win_mask])
            win_dflux_list.append(f[win_mask] - base_win)

        n_valid_transits += 1

    if n_valid_transits == 0:
        raise ValueError("Sin tránsitos con cobertura OOT/In válida en este sector")

    in_stack  = np.concatenate(in_resids_list, axis=0)   # (N_in, 11, 11)
    oot_stack = np.concatenate(oot_resids_list, axis=0)  # (N_oot, 11, 11)
    oot_raw   = np.concatenate(oot_frames_list, axis=0)

    n_in  = int(in_stack.shape[0])
    n_oot = int(oot_stack.shape[0])

    # Imagen media fuera de tránsito, imagen diferencial, error y SNR
    oot_image  = np.nanmedian(oot_raw, axis=0).astype(np.float32)
    diff_image = np.nanmedian(in_stack, axis=0).astype(np.float32)
    oot_rms    = robust_mad_std(oot_stack, axis=0).astype(np.float32)
    oot_rms    = np.where(np.isfinite(oot_rms) & (oot_rms > 1e-6), oot_rms, np.nanmedian(oot_rms[oot_rms > 0]) if np.any(oot_rms > 0) else 1.0)

    # Error estándar robusto de la mediana (factor sqrt(pi/2) ~ 1.2533)
    diff_err  = (1.2533 * oot_rms * np.sqrt(1.0 / max(n_in, 1) + 1.0 / max(n_oot, 1))).astype(np.float32)
    snr_image = (diff_image / np.maximum(diff_err, 1e-6)).astype(np.float32)

    # 4. Cubo fase-doblado de alta resolución centrado en el tránsito (25 x 11 x 11)
    win_dt    = np.concatenate(win_dt_list, axis=0)
    win_dflux = np.concatenate(win_dflux_list, axis=0)
    edges = np.linspace(-half_win, half_win, n_transit_bins + 1)
    transit_cube = np.zeros((n_transit_bins, CUTOUT_SIZE, CUTOUT_SIZE), dtype=np.float32)
    transit_bin_counts = np.zeros(n_transit_bins, dtype=np.int32)
    for b in range(n_transit_bins):
        m = (win_dt >= edges[b]) & (win_dt < edges[b + 1]) if b < n_transit_bins - 1 else (win_dt >= edges[b]) & (win_dt <= edges[b + 1])
        transit_bin_counts[b] = int(m.sum())
        if m.sum() > 0:
            transit_cube[b] = np.nanmedian(win_dflux[m], axis=0)

    # 5. Cubo de órbita completa (16 x 11 x 11) para detectar eclipses secundarios y C2
    full_orbit_cube = np.zeros((n_orbit_bins, CUTOUT_SIZE, CUTOUT_SIZE), dtype=np.float32)
    full_orbit_counts = np.zeros(n_orbit_bins, dtype=np.int32)
    if np.isfinite(period) and period > 0.05:
        phase = ((t - t0 + 0.5 * period) % period) / period - 0.5  # [-0.5, +0.5), tránsito en 0.0
        f_global_med = np.nanmedian(f, axis=0, keepdims=True)
        f_zero = f - f_global_med
        orb_edges = np.linspace(-0.5, 0.5, n_orbit_bins + 1)
        for b in range(n_orbit_bins):
            m = (phase >= orb_edges[b]) & (phase < orb_edges[b + 1])
            full_orbit_counts[b] = int(m.sum())
            if m.sum() > 0:
                full_orbit_cube[b] = np.nanmedian(f_zero[m], axis=0)

    # 6. Proyección subpíxel de estrellas Gaia DR4 (objetivo fijo en índice 0)
    nb = neighbors_df.copy()
    nb["is_target"] = nb["is_target"].astype(bool)
    nb = nb.sort_values(by=["is_target", "sep_arcsec"], ascending=[False, True]).reset_index(drop=True)

    ra_obs, dec_obs = propagate_gaia_to_epoch(
        nb["gaia_ra"].values.astype(np.float64),
        nb["gaia_dec"].values.astype(np.float64),
        nb["pmra"].values.astype(np.float64) if "pmra" in nb.columns else np.zeros(len(nb)),
        nb["pmdec"].values.astype(np.float64) if "pmdec" in nb.columns else np.zeros(len(nb)),
        obs_bjd_mid,
    )
    x_px, y_px = wcs.world_to_pixel_values(ra_obs, dec_obs)
    nb["x_px"] = x_px
    nb["y_px"] = y_px

    # Mantener estrellas dentro (o muy cerca del borde) del cubo 11x11, garantizando siempre el objetivo
    in_bounds = (
        nb["is_target"]
        | ((nb["x_px"] >= -0.75) & (nb["x_px"] <= CUTOUT_SIZE - 0.25)
           & (nb["y_px"] >= -0.75) & (nb["y_px"] <= CUTOUT_SIZE - 0.25))
    )
    nb = nb[in_bounds].head(max_stars).reset_index(drop=True)

    # Profundidad intrínseca requerida por estrella
    depth_frac = float(toi_row["depth_frac"])
    flux_frac_42 = nb["flux_frac_42"].fillna(0.0).values.astype(np.float32)
    req_depth = np.where(flux_frac_42 > 1e-6, depth_frac / flux_frac_42, 999.0).astype(np.float32)

    pvf = nb["phot_variable_flag"].astype(str).str.upper().values if "phot_variable_flag" in nb.columns else np.array(["NOT_AVAILABLE"] * len(nb))
    var_flag_int = np.where(pvf == "VARIABLE", 1, 0).astype(np.int8)

    payload = {
        # Identidad y metadatos
        "toi": np.float64(toi_row["toi"]),
        "tic_id": np.int64(toi_row["tic_id"]),
        "role": np.str_(toi_row["role"]),
        "disp": np.str_(toi_row["disp"]),
        "sector": np.int32(sector_id),
        "camera": np.int32(camera),
        "ccd": np.int32(ccd),
        "cadence_min": np.float32(cadence_min),
        "obs_bjd_mid": np.float64(obs_bjd_mid),
        "bjdref": np.float64(bjdref),
        "period_d": np.float64(period),
        "t0_btjd": np.float64(t0),
        "duration_d": np.float64(dur_d),
        "depth_frac": np.float32(depth_frac),
        "n_valid_transits": np.int32(n_valid_transits),
        "n_in_cadences": np.int32(n_in),
        "n_oot_cadences": np.int32(n_oot),
        "half_win_d": np.float32(half_win),
        "wcs_header_str": np.str_(wcs_header_str),
        # Tensores 2D / 3D
        "oot_image": oot_image,
        "diff_image": diff_image,
        "diff_err": diff_err,
        "snr_image": snr_image,
        "oot_rms_image": oot_rms,
        "transit_cube": transit_cube,
        "transit_bin_counts": transit_bin_counts,
        "full_orbit_cube": full_orbit_cube,
        "full_orbit_counts": full_orbit_counts,
        # Estrellas Gaia DR4 (índice 0 = objetivo)
        "star_source_id": nb["source_id"].values.astype(np.int64),
        "star_is_target": nb["is_target"].values.astype(np.bool_),
        "star_x": nb["x_px"].values.astype(np.float32),
        "star_y": nb["y_px"].values.astype(np.float32),
        "star_sep_arcsec": nb["sep_arcsec"].values.astype(np.float32),
        "star_tmag": nb["tmag_gaia"].values.astype(np.float32),
        "star_delta_t": nb["delta_t"].fillna(0.0).values.astype(np.float32),
        "star_flux_frac_21": nb["flux_frac_21"].fillna(0.0).values.astype(np.float32),
        "star_flux_frac_42": flux_frac_42,
        "star_required_depth_42": req_depth,
        "star_ruwe": nb["ruwe"].fillna(-1.0).values.astype(np.float32) if "ruwe" in nb.columns else np.full(len(nb), -1.0, dtype=np.float32),
        "star_ipd_multi_peak": nb["ipd_frac_multi_peak"].fillna(-1.0).values.astype(np.float32) if "ipd_frac_multi_peak" in nb.columns else np.full(len(nb), -1.0, dtype=np.float32),
        "star_gaia_phot_scatter": nb["gaia_phot_scatter"].fillna(-1.0).values.astype(np.float32) if "gaia_phot_scatter" in nb.columns else np.full(len(nb), -1.0, dtype=np.float32),
        "star_phot_var_flag": var_flag_int,
    }
    return payload


def download_and_cache_toi(toi_row, neighbors_df, cache_dir, max_sectors=2, retries=3):
    """
    Descarga hasta `max_sectors` cutouts 11x11 vía TESScut, los procesa y guarda .npz.
    Salta automáticamente sectores ya guardados en disco (100% reanudable).
    """
    cache_dir = Path(cache_dir)
    toi_id = float(toi_row["toi"])
    tic_id = int(toi_row["tic_id"])
    ra_deg = float(toi_row["ra_deg"])
    dec_deg = float(toi_row["dec_deg"])
    toi_tag = f"TOI_{toi_id:08.2f}".replace(".", "p")

    # 1. Comprobar si ya existen archivos cacheados para este TOI
    existing = sorted(cache_dir.glob(f"{toi_tag}_S*.npz"))
    if len(existing) >= max_sectors:
        records = []
        for p in existing[:max_sectors]:
            with np.load(p, allow_pickle=False) as d:
                records.append({
                    "toi": toi_id, "tic_id": tic_id, "role": str(toi_row["role"]),
                    "sector": int(d["sector"]), "camera": int(d["camera"]), "ccd": int(d["ccd"]),
                    "n_valid_transits": int(d["n_valid_transits"]),
                    "max_snr": float(np.nanmax(d["snr_image"])),
                    "target_snr": float(d["snr_image"][int(np.clip(round(float(d["star_y"][0])), 0, 10)),
                                                       int(np.clip(round(float(d["star_x"][0])), 0, 10))]),
                    "n_stars": int(len(d["star_x"])),
                    "npz_path": p.name, "status": "cached"
                })
        return records, None

    # 2. Consultar sectores disponibles en MAST
    sectors = []
    last_err = None
    for att in range(retries):
        try:
            sectors = select_sectors_for_toi(ra_deg, dec_deg, toi_row.get("sectors", ""), max_sectors=max_sectors + 2)
            break
        except Exception as e:
            last_err = f"get_sectors: {str(e)[:120]}"
            time.sleep(2 * (att + 1))

    if not sectors:
        return [], last_err or "Sin sectores FFI disponibles"

    coord = SkyCoord(ra=ra_deg * u.deg, dec=dec_deg * u.deg, frame="icrs")
    records = []

    for sec in sectors:
        if len(records) >= max_sectors:
            break
        out_path = cache_dir / f"{toi_tag}_S{sec:03d}.npz"
        if out_path.exists():
            with np.load(out_path, allow_pickle=False) as d:
                records.append({
                    "toi": toi_id, "tic_id": tic_id, "role": str(toi_row["role"]),
                    "sector": int(d["sector"]), "camera": int(d["camera"]), "ccd": int(d["ccd"]),
                    "n_valid_transits": int(d["n_valid_transits"]),
                    "max_snr": float(np.nanmax(d["snr_image"])),
                    "target_snr": float(d["snr_image"][int(np.clip(round(float(d["star_y"][0])), 0, 10)),
                                                       int(np.clip(round(float(d["star_x"][0])), 0, 10))]),
                    "n_stars": int(len(d["star_x"])),
                    "npz_path": out_path.name, "status": "cached"
                })
            continue

        tmp_dir = Path(tempfile.mkdtemp(prefix=f"tc_{tic_id}_s{sec}_"))
        try:
            fits_file = None
            for att in range(retries):
                try:
                    manifest = Tesscut.download_cutouts(
                        coordinates=coord,
                        size=CUTOUT_SIZE,
                        sector=sec,
                        path=str(tmp_dir),
                    )
                    if manifest is not None and len(manifest) > 0:
                        fits_file = Path(manifest["Local Path"][0])
                        break
                except Exception as e:
                    last_err = f"S{sec} download: {str(e)[:120]}"
                    time.sleep(2.5 * (att + 1))

            if fits_file is None or not fits_file.exists():
                continue

            payload = process_tesscut_fits(fits_file, toi_row, neighbors_df, sector_id=sec)
            np.savez_compressed(out_path, **payload)

            tx = int(np.clip(round(float(payload["star_x"][0])), 0, CUTOUT_SIZE - 1))
            ty = int(np.clip(round(float(payload["star_y"][0])), 0, CUTOUT_SIZE - 1))
            records.append({
                "toi": toi_id, "tic_id": tic_id, "role": str(toi_row["role"]),
                "sector": int(sec), "camera": int(payload["camera"]), "ccd": int(payload["ccd"]),
                "n_valid_transits": int(payload["n_valid_transits"]),
                "max_snr": float(np.nanmax(payload["snr_image"])),
                "target_snr": float(payload["snr_image"][ty, tx]),
                "n_stars": int(len(payload["star_x"])),
                "npz_path": out_path.name, "status": "ok"
            })
        except Exception as e:
            last_err = f"S{sec} process: {str(e)[:120]}"
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    return records, (None if records else last_err)
