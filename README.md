# TESS-Gaia-TOI-Hybrid

**Ephemeris-conditioned sub-pixel spatial attribution of crowded TESS Planetary Candidates using phase-folded FFI difference imaging and *Gaia* DR4 astrometry & variability.**

> **Re-evaluating Crowded TESS Planetary Candidates with Ephemeris-Conditioned Sub-Pixel Attribution and Gaia DR4 Variability**  
> Miguel Alexander Santa Cruz Carrión (Universidad Nacional Mayor de San Marcos, Lima, Peru)  
> *Submitted to The Astronomical Journal* | Companion to Paper I (`AAS85463`, Zenodo DOI: `10.5281/zenodo.25367270`)

## Key Results (v4)

* **Crowding Audit (8,183 ExoFOP-TESS TOIs, `2026-12-19`):** Under strict dilution ($\delta_{\rm req} \le 1.00$), **85.7%** (415/484) of confirmed off-target FPs and **61.0%** (3,220/5,283) of active PCs/APCs host a viable *Gaia* DR4 neighbor within $21''$, with $\sim 90\%$ fainter by $\Delta T \ge 1.5\,$mag.
* **Retrospective Zero-Shot Benchmark ($N = 991$; 940 unique TICs):** Five-seed `Hybrid-v5` ($\tau_{\rm cal} = 1.2247$) achieves $\mathrm{AUC} = 0.924$ ($\mathrm{ECE} = 0.053$), beating Gaussian ($0.883$--$0.894$) and Moffat ($\beta = 3.0$; $0.874$--$0.889$) PSF baselines ($p_{\rm MC} \le 0.0012$). `Hybrid-Softmax` ($\tau_{\rm cal} = 1.1426$) reaches $\mathrm{AUC} = 0.936$ ($\mathrm{ECE} = 0.064$, $p_{\rm MC} < 2\times 10^{-4}$ vs. `Hybrid-v5`).
* **Active Crowded PC Catalog ($N = 3{,}342$):** Releases both `Hybrid-v5` and `Hybrid-Softmax` calibrated scores, identifying **690 Tier-1A** follow-up priorities and **127 Tier-3A** candidates ($\mathrm{OR}_{\rm adj} = 1.85$, $p = 4.43\times 10^{-5}$), including **9** corroborated by period-consistent matches in `gaiadr4.vari_eclipsing_binary` ($p_{\rm perm} \le 10^{-4}$).

## Archival Links & License

* **Zenodo Archive (Paper, Checkpoints, Catalog & `2026-12-19` ExoFOP Snapshot):** https://doi.org/10.5281/zenodo.25434933
* **Paper I Archive (`AAS85463`):** https://doi.org/10.5281/zenodo.25367270
* **License:** Source code under MIT License; checkpoints, catalog, and manuscript under CC-BY 4.0 International.
