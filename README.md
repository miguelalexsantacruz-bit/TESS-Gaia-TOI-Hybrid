# TESS-Gaia-TOI-Hybrid

**Ephemeris-conditioned sub-pixel spatial attribution and prioritization of crowded TESS Planetary Candidates using phase-folded FFI difference imaging and *Gaia* DR4 astrometry & variability.**

> **Prioritizing Crowded TESS Planetary Candidates with Ephemeris-Conditioned Sub-Pixel Attribution and Gaia DR4 Variability**  
> Miguel Alexander Santa Cruz Carrión (Universidad Nacional Mayor de San Marcos, Lima, Peru)  
> *Submitted to The Astronomical Journal* | Companion to Paper I (`AAS85463`, Zenodo DOI: `10.5281/zenodo.25367270`)

## Key Results (v5 / Release `v1.1.0`)

* **Crowding Audit (8,183 ExoFOP-TESS TOIs, `2026-12-19`):** Under strict dilution ($\delta_{\rm req} \le 1.00$), **85.7%** (415/484) of confirmed off-target FPs and **61.0%** (3,220/5,283; 3,356 under $\delta_{\rm req} \le 1.25$) of active PCs/APCs host a viable *Gaia* DR4 neighbor within $21''$, with $\sim 90\%$ fainter by $\Delta T \ge 1.5\,$mag.
* **Retrospective Benchmark ($N = 991$; 940 unique TICs):** Five-seed `Hybrid-v5` ($\tau_{\rm cal} = 1.2247$) reaches $\mathrm{AUC} = 0.924$ ($\mathrm{ECE} = 0.053$), outperforming difference-image centroid offsets ($0.728$; $p_{\rm MC} < 2\times 10^{-4}$) and Gaussian/Moffat analytical PSF baselines ($0.874$--$0.894$; $p_{\rm MC} \le 0.0012$), while retaining $\mathrm{AUC} = 0.917$ on strictly non-circular ground-based/SG1 FPs ($N = 99$). `Hybrid-Softmax` ($\tau_{\rm cal} = 1.1426$) achieves $\mathrm{AUC} = 0.936$ ($p_{\rm MC} < 2\times 10^{-4}$ vs. `Hybrid-v5`).
* **End-to-End Sub-Pixel Verification:** Recomputing Branches A+B+C under astrometric jitter remains flat at `0.01 px`, degrades at `0.10-0.25 px` (`0.911 -> 0.861`), and collapses at `1.00 px` (`0.597`) and under Full-Field Swap (`0.546`). Crowded on-target EBs classify on-target in **81.6%** (31/38; 78/86 overall), with **75.3%** (61/81) Top-1 culprit accuracy.
* **Active Crowded PC Catalog ($N = 3{,}342$):** Releases both `Hybrid-v5` and `Hybrid-Softmax` scores (`P_cal` and `P_rank`), identifying **690 Tier-1A** follow-up priorities and **127 Tier-3A** candidates ($\mathrm{OR}_{\rm adj} = 1.85$, $p = 4.43\times 10^{-5}$ across 448 Tier-3 TOIs), highlighted by **9 active PCs** corroborated by *Gaia* DR4 eclipsing binaries matching in period within `0.26%` ($p_{\rm perm} \le 10^{-4}$ at $\le 0.3\%$; $p_{\rm conc} = 1.2\times 10^{-8}$) and in catalog-diluted eclipse depth (**8/9 within a factor of 2**).

## Archival Links & License

* **Zenodo Archive (Paper v5, Checkpoints, MRT Catalog & `2026-12-19` ExoFOP Snapshot):** https://doi.org/10.5281/zenodo.25446210
* **Paper I Archive (`AAS85463`):** https://doi.org/10.5281/zenodo.25367270
* **License:** Source code under MIT License; checkpoints, catalog, and manuscript under CC-BY 4.0 International.
