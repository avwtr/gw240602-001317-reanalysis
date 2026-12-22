# Evidence for a Possible Intermediate-Mass Black Hole–Forming Merger in LIGO O4b Data: An Independent Bayesian Reanalysis of `GW240602_001317`

**Alexander Vawter** — *Heterodox Research Society*  
*With computational research assistance from Venice-powered AI agents*

[![Paper PDF](https://img.shields.io/badge/Preprint_v2-PDF-181818)](paper/PREPRINT_v2_GW240602_001317.pdf)
[![Data Release](https://img.shields.io/badge/GWOSC-O4b_(GWTC--5.0)-333333)](https://gwosc.org/)
[![License: MIT / CC-BY-4.0](https://img.shields.io/badge/License-MIT_%2F_CC--BY--4.0-555555)](LICENSE)

![GW240602_001317 Observatory Telescope Plate](visuals/GW240602_TELESCOPE_PORTRAIT.png)

---

## Summary of `v2` Results (`GW240602_001317` / `S240602d`)

Public LIGO O4b subthreshold candidate `GW240602_001317` (GPS `1401322415.1771`, H1+L1, originally assigned `p_astro = 29.1%` by cWB/LVK in Malz et al. [`arXiv:2607.07272`](https://arxiv.org/abs/2607.07272)) independently calibrated against **300 strictly disjoint real O4b time-slide noise controls** and **100 real-strain cosmological BBH injections** drawn from LVK's GWTC-3 Power-Law + Peak mass distribution:

| Metric | Value | Notes / Uncertainty |
| :--- | ---: | :--- |
| **Standalone local differential `p_astro(x*)`** *(primary)* | **`58.4%`** | `u_0 = 7.0` (`50.7%–64.0%` across `u_0 ∈ [6, 8]`; `41.0%–77.0%` 5,000-resample bootstrap CI; `46.3%–69.0%` LVK `R_0` CI; `56.7%` on `270` `v2`-only controls; `57.8%` direct `±2` bin count) |
| **Alternative naive 2D Scott-KDE `p_astro(x*)`** | `34.5%` | Bootstrap 90% CI `[23.4%, 57.1%]` — crossing 50% is plausible under our preferred estimator, not yet definitive |
| **Cumulative Balanced-Joint threshold purity** *(separate)* | **`90.9%`** | `3/300` noise beats (weighted `FPR = 0.75%`, `FAR_PE = 8.37 yr⁻¹`, Kish `ESS = 248.1`) vs. `56/100` pop BBHs (`r_astro = 83.5 yr⁻¹`, `K = 75.0×`, joint-90% floor `72.1%`) |
| **Four-waveform BBH vs. blip-glitch verification** | `2,300×–63,000×` | `IMRPhenomXAS` (`+10.67`), `IMRPhenomTPHM` (`+10.98`), `NRSur7dq4` (`+11.49`), `IMRPhenomXPHM` (`+13.29`, diag.) vs. single-component sine-Gaussian glitch (`+0.44 ± 0.18`) |
| **Conditional IMBH remnant (`M_f,src > 100 M_☉`)** | **`99.6%–100.0%`** | `153–176 M_☉` across model medians (`NRSur7dq4`/`TPHM` `152.7 M_☉`; `XPHM`/`XAS` wide250 `174.5–176.2 M_☉`) at `z ≈ 0.90` (~7.5 Gyr ago), strictly conditional on an astrophysical BBH origin |

---

## One-Command Offline Reproduction (< 3 seconds)

Reproduce every single headline calibration number (`58.4%`, `41.0%–77.0%`, `34.5%`, `90.9%`, `ESS = 248.1`, `FAR_PE = 8.37 yr⁻¹`) directly from the 300 archived control JSONs and 100 population-injection JSONs with zero network access:

```bash
git clone https://github.com/avwtr/gw240602-001317-reanalysis.git
cd gw240602-001317-reanalysis
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
bash reproduce.sh
```

To also reproduce the numerical-relativity remnant mass & final spin distributions (`V3_1_IMBH_REMNANT_SUMMARY.json`) from all 5 archived full Bilby `H1+L1` posteriors (requires `lalsuite` and `astropy`):

```bash
pip install lalsuite astropy
python3 scripts/v3_imbh_remnant_analysis.py
```

To regenerate upstream Stage-1 livetime, cosmological Power-Law + Peak draws (`35,179` draws across 11 O4b epochs), and Stage-2 Bilby/dynesty parameter estimation from public GWOSC strain:

```bash
pip install bilby dynesty gwpy lalsuite astropy
python3 scripts/build_pop_vt_bank.py
python3 scripts/gwpe_step2_orchestrator.py --help
```

---

## Repository Structure

```text
├── paper/
│   ├── PREPRINT_v2_GW240602_001317.pdf              # Full 6-page archival preprint PDF
│   ├── PREPRINT_v2_GW240602_001317.md               # Markdown source
│   ├── FIGURE_V2_GW240602_CALIBRATION.png           # Figure 1 (300 DPI)
│   └── FIGURE_V2_GW240602_WAVEFORMS_AND_MASS.png    # Figure 2 (300 DPI)
├── visuals/
│   ├── GW240602_OBSERVATORY_ANIMATION.mp4           # 1080p 21x slow-mo LIGO data + GR reconstruction
│   ├── GW240602_TELESCOPE_PORTRAIT.png              # Full observatory plate (300 DPI)
│   ├── GW240602_SQUARE_CARD.png                     # Phase-aligned H1+L1 card (300 DPI)
│   └── GW240602_CHIRP_AUDIO.wav                     # Sonified chirp track
├── scripts/
│   ├── analyze_v2_astra_locked.py                   # Offline empirical Bayesian calibration & bootstrap
│   ├── v3_imbh_remnant_analysis.py                  # NR remnant mass/spin fits on Bilby posteriors
│   ├── build_pop_vt_bank.py                         # 11-epoch Stage-1 livetime & cosmological VT draws
│   ├── gwpe_step2_orchestrator.py                   # Stage-2 Bilby/dynesty orchestrator
│   ├── gwpe_pe.py                                   # Core Bilby/LALSuite PE likelihood & waveform engine
│   └── render_gw240602_visuals.py                   # Reproduces observatory plates & 1080p animation
├── data/
│   ├── GW240602_V2_ASTRA_LOCKED_CALIBRATION.json    # Locked calibration output
│   ├── POP_VT_MANIFEST.json                         # 11-epoch Stage-1 & VT manifest
│   ├── V3_1_IMBH_REMNANT_SUMMARY.json               # Locked NR remnant summary
│   ├── gw240602_visual_bundle.npz                   # Real whitened strain, Q-scans & waveform draws
│   ├── controls_300/                                # All 300 real O4b time-slide Bayes factor JSONs
│   ├── pop_injections_100/                          # All 100 cosmological BBH injection JSONs
│   ├── verification/                                # 4 waveform families + sine-Gaussian glitch summaries
│   └── posteriors/                                  # All 5 full Bilby H1+L1 *_result.json posteriors
└── reproduce.sh                                     # End-to-end offline verification script
```

---

## Citation & License

If you use this code, data, or reanalysis, please cite:
> Vawter, A. (2026). *Evidence for a Possible Intermediate-Mass Black Hole–Forming Merger in LIGO O4b Data: An Independent Bayesian Reanalysis of GW240602_001317* (`v2`). Heterodox Research Society.

Raw gravitational-wave strain data are public from the [Gravitational Wave Open Science Center (GWOSC)](https://gwosc.org/) (`O4b_4KHZ_R1`, `GWTC-5.0`). Code is released under the **MIT License**; figures, preprint, and derived JSON catalogs are released under **CC-BY-4.0**.
