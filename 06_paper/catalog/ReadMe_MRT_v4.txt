Title: Re-evaluating Crowded TESS Planetary Candidates with Ephemeris-Conditioned Neuro-Physical Attribution and Gaia DR4 Variability
Authors: Santa Cruz Carrion, M. A.
Table: Quality-Controlled (v4) Hybrid-v5, Hybrid-Softmax, and Gaia DR4 Catalog of Active Crowded TESS Planetary Candidates
================================================================================
Byte-by-byte Description of file: toi_hybrid_v5_gaia_dr4_catalog_v4.mrt
--------------------------------------------------------------------------------
   Bytes Format   Units     Label       Explanations
--------------------------------------------------------------------------------
   1-   8  F8.2f    ---       TOI         TESS Object of Interest identifier
  10-  20  I11      ---       TIC         TESS Input Catalog identifier
  22-  25  A4       ---       Disp        ExoFOP TFOPWG disposition (PC or APC)
  27-  36  F10.5f   deg       RAdeg       Right ascension (ICRS)
  38-  47  F10.5f   deg       DEdeg       Declination (ICRS)
  49-  54  F6.2f    mag       Tmag        TESS apparent magnitude of nominal target
  56-  65  F10.4f   d         Per         Orbital period from ExoFOP-TESS (-99.0 if unavailable)
  67-  72  F6.2f    h         Dur         Transit duration from ExoFOP-TESS
  74-  82  F9.1f    ppm       Depth       Observed transit depth from ExoFOP-TESS
  84-  85  I2       ---       Nsec        Number of TESS FFI sectors evaluated
  87-  92  F6.2f    ---       FFISNR      Peak differential pixel S/N in best evaluated sector
  94-  95  I2       ---       Nvia21      Number of flux-viable Gaia DR4 neighbors within 21 arcsec
  97- 101  F5.2f    arcsec    MinSep      Minimum separation of a flux-viable neighbor within 21 arcsec
 103- 108  F6.4f    ---       PonCalV5    Calibrated Hybrid-v5 P(on-target) (w-avg)
 110- 115  F6.4f    ---       PonRnkV5    Ranking Hybrid-v5 score (w-sqrt; used for QC tiers)
 117- 122  F6.3f    ---       LStdV5      5-seed epistemic logit std of Hybrid-v5
 124- 129  F6.4f    ---       PonCalSM    Calibrated Hybrid-Softmax P(on-target) (w-avg, exploratory)
 131- 136  F6.4f    ---       PonRnkSM    Ranking Hybrid-Softmax score (w-sqrt, exploratory)
 138- 143  F6.3f    ---       LStdSM      5-seed epistemic logit std of Hybrid-Softmax
 145- 153  F9.2f    ---       dChi2Mar    Multi-sector Branch-A Phys-PSF delta chi-squared margin
 155- 173  I19      ---       GaiaTarg    Gaia DR4 source_id of nominal target
 175- 193  I19      ---       GaiaTopNb   Gaia DR4 source_id of top-ranked competing neighbor
 195- 199  F5.2f    arcsec    NbSep       Angular separation of top-ranked neighbor
 201- 206  F6.2f    mag       NbdT        Magnitude contrast T_neighbor - T_target
 208- 214  F7.3f    ---       NbReqDep    Required intrinsic eclipse depth on top-ranked neighbor
 216- 221  F6.4f    ---       NbProbV5    Multi-sector Hybrid-v5 star attribution probability for top neighbor
 223- 234  A12      ---       NbVarSt     Gaia DR4 phot_variable_flag state (VARIABLE/POSSIBLE/NON_VARIABLE/NULL)
 236- 242  F7.2f    ---       NbScatZ     Magnitude-detrended Gaia DR4 G-band scatter excess (MAD; -99.99 if null)
 244- 244  I1       ---       NbEBPmat    1 if top neighbor is in gaiadr4.vari_eclipsing_binary matching P, 2P, or P/2 within 2%
 246- 251  F6.2f    ---       NbRUWE      Gaia DR4 RUWE of top-ranked neighbor (-1.00 if null)
 253- 253  I1       ---       AnyGVar42   1 if any flux-viable neighbor within 42 arcsec is Gaia DR4 variable
 255- 289  A35      ---       TierQCv3    Operational QC v3 classification tier
--------------------------------------------------------------------------------
