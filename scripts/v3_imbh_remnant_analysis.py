import os
#!/usr/bin/env python3
"""
GW240602_001317 v3.1: Intermediate-Mass Black Hole (IMBH) Remnant Mass & Final Spin Analysis
Uses exact full Bilby H1+L1 posterior samples across all completed waveform models:
  - NRSur7dq4 (m1 <= 180)
  - IMRPhenomTPHM (m1 <= 180)
  - IMRPhenomXPHM_wide250 (m1 <= 250, Mc <= 200)
  - IMRPhenomXAS_wide250 (m1 <= 250, Mc <= 200)
  - IMRPhenomXAS (m1 <= 180, calibration baseline if result.json present)
Computes NR-calibrated final remnant mass M_f (detector & source frame), final spin a_f,
and exact posterior probabilities:
  - P(M_f,src > 100 M_sun)  [IMBH remnant threshold]
  - P(M_f,src > 150 M_sun)  [heavy IMBH remnant]
  - P(m1_src > 65 M_sun)    [upper pair-instability mass gap]
  - P(m1_src > 100 M_sun)   [IMBH primary progenitor]
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import lal
import lalsimulation as lalsim

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("GWPE_DATA_DIR", REPO_ROOT / "data"))
VERIFY_DIR = DATA_DIR / "verification"
XAS_M180_RESULT = DATA_DIR / "posteriors" / "GW240602_001317_IMRPhenomXAS_coherent_result.json"
OUT_DIR = DATA_DIR


def resolve_models() -> tuple[list[tuple[str, Path, bool]], Path]:
    here = Path(__file__).resolve().parent
    local_post = here / "posteriors"
    if local_post.is_dir():
        models = [
            ("IMRPhenomXAS_m180", local_post / "GW240602_001317_IMRPhenomXAS_coherent_result.json", False),
            ("NRSur7dq4_m180", local_post / "GW240602_001317_NRSur7dq4_H1L1_result.json", True),
            ("IMRPhenomTPHM_m180", local_post / "GW240602_001317_IMRPhenomTPHM_H1L1_result.json", True),
            ("IMRPhenomXPHM_wide250", local_post / "GW240602_001317_IMRPhenomXPHM_wide250_H1L1_result.json", True),
            ("IMRPhenomXAS_wide250", local_post / "GW240602_001317_IMRPhenomXAS_wide250_H1L1_result.json", False),
        ]
        return models, here / "V3_1_IMBH_REMNANT_REPRODUCED.json"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    models = [
        ("IMRPhenomXAS_m180", XAS_M180_RESULT, False),
        ("NRSur7dq4_m180", VERIFY_DIR / "NRSur7dq4/H1L1/GW240602_001317_NRSur7dq4_H1L1_result.json", True),
        ("IMRPhenomTPHM_m180", VERIFY_DIR / "IMRPhenomTPHM/H1L1/GW240602_001317_IMRPhenomTPHM_H1L1_result.json", True),
        ("IMRPhenomXPHM_wide250", VERIFY_DIR / "IMRPhenomXPHM_wide250/H1L1/GW240602_001317_IMRPhenomXPHM_wide250_H1L1_result.json", True),
        ("IMRPhenomXAS_wide250", VERIFY_DIR / "IMRPhenomXAS_wide250/H1L1/GW240602_001317_IMRPhenomXAS_wide250_H1L1_result.json", False),
    ]
    return models, OUT_DIR / "V3_1_IMBH_REMNANT_SUMMARY.json"


def q_summary(arr: np.ndarray) -> dict:
    p05, p16, p50, p84, p95 = np.percentile(arr, [5, 16, 50, 84, 95])
    return {
        "median": float(p50),
        "p05": float(p05),
        "p16": float(p16),
        "p84": float(p84),
        "p95": float(p95),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
    }


def compute_remnant(path: Path, precessing: bool) -> dict:
    d = json.loads(path.read_text())
    post = d["posterior"]["content"]
    m1 = np.asarray(post["mass_1"], dtype=float)
    m2 = np.asarray(post["mass_2"], dtype=float)
    z = np.asarray(post["redshift"], dtype=float)
    m1_src = np.asarray(post["mass_1_source"], dtype=float)
    m2_src = np.asarray(post["mass_2_source"], dtype=float)
    n = len(m1)

    if precessing and "spin_1x" in post:
        s1x = np.asarray(post["spin_1x"], dtype=float)
        s1y = np.asarray(post["spin_1y"], dtype=float)
        s1z = np.asarray(post["spin_1z"], dtype=float)
        s2x = np.asarray(post["spin_2x"], dtype=float)
        s2y = np.asarray(post["spin_2y"], dtype=float)
        s2z = np.asarray(post["spin_2z"], dtype=float)
    else:
        s1x = np.zeros(n)
        s1y = np.zeros(n)
        s1z = np.asarray(post.get("chi_1", post.get("spin_1z", np.zeros(n))), dtype=float)
        s2x = np.zeros(n)
        s2y = np.zeros(n)
        s2z = np.asarray(post.get("chi_2", post.get("spin_2z", np.zeros(n))), dtype=float)

    mf_det_x = np.empty(n)
    af_x = np.empty(n)
    mf_det_eob = np.empty(n)
    af_eob = np.empty(n)

    for i in range(n):
        mtot_i = m1[i] + m2[i]
        eta_i = (m1[i] * m2[i]) / (mtot_i * mtot_i)
        # 1. IMRPhenomX (Jimenez-Forteza et al. 2017) aligned-spin NR fit -> M_f / M_tot
        mf_frac_x = lalsim.SimIMRPhenomXFinalMass2017(eta_i, s1z[i], s2z[i])
        mf_det_x[i] = mf_frac_x * mtot_i
        af_x[i] = abs(lalsim.SimIMRPhenomXFinalSpin2017(eta_i, s1z[i], s2z[i]))

        # 2. Precessing EOB/NR fit (Hofmann-Barausse-Rezzolla / SEOBNRv4P) -> [status, M_f / M_tot, a_f]
        res = lalsim.SimIMREOBFinalMassSpinPrec(
            m1[i] * lal.MSUN_SI, m2[i] * lal.MSUN_SI,
            [float(s1x[i]), float(s1y[i]), float(s1z[i])],
            [float(s2x[i]), float(s2y[i]), float(s2z[i])],
            lalsim.SEOBNRv4P,
        )
        mf_det_eob[i] = res[1] * mtot_i
        af_eob[i] = abs(res[2])

    mf_src_x = mf_det_x / (1.0 + z)
    mf_src_eob = mf_det_eob / (1.0 + z)
    er_frac_eob = 1.0 - mf_det_eob / (m1 + m2)

    return {
        "n_samples": int(n),
        "m1_src": q_summary(m1_src),
        "m2_src": q_summary(m2_src),
        "mtot_src": q_summary(m1_src + m2_src),
        "redshift": q_summary(z),
        "Mf_src_EOBPrec": q_summary(mf_src_eob),
        "Mf_det_EOBPrec": q_summary(mf_det_eob),
        "af_EOBPrec": q_summary(af_eob),
        "E_rad_frac_EOBPrec": q_summary(er_frac_eob),
        "Mf_src_PhenomX2017": q_summary(mf_src_x),
        "af_PhenomX2017": q_summary(af_x),
        "P_Mf_src_gt_100_EOBPrec": float(np.mean(mf_src_eob > 100.0)),
        "P_Mf_src_gt_130_EOBPrec": float(np.mean(mf_src_eob > 130.0)),
        "P_Mf_src_gt_150_EOBPrec": float(np.mean(mf_src_eob > 150.0)),
        "P_Mf_src_gt_100_PhenomX": float(np.mean(mf_src_x > 100.0)),
        "P_m1_src_gt_65": float(np.mean(m1_src > 65.0)),
        "P_m1_src_gt_100": float(np.mean(m1_src > 100.0)),
        "P_m2_src_gt_65": float(np.mean(m2_src > 65.0)),
    }


def main() -> None:
    models, out_path = resolve_models()
    out = {}
    print("=" * 96)
    print("GW240602_001317 v3.1 — IMBH REMNANT MASS & MASS-GAP PROBABILITY (NR REMNANT FITS)")
    print("=" * 96)
    for name, path, prec in models:
        if not path.exists():
            print(f"MISSING: {path}")
            continue
        r = compute_remnant(path, prec)
        out[name] = r
        mf = r["Mf_src_EOBPrec"]
        af = r["af_EOBPrec"]
        print(
            f"{name:22s} | M_f,src = {mf['median']:5.1f} [{mf['p05']:5.1f}, {mf['p95']:5.1f}] M_sun | "
            f"a_f = {af['median']:.2f} [{af['p05']:.2f}, {af['p95']:.2f}] | "
            f"P(M_f>100) = {100*r['P_Mf_src_gt_100_EOBPrec']:5.1f}% | "
            f"P(M_f>150) = {100*r['P_Mf_src_gt_150_EOBPrec']:5.1f}% | "
            f"P(m1>65) = {100*r['P_m1_src_gt_65']:5.1f}% | P(m1>100) = {100*r['P_m1_src_gt_100']:5.1f}%"
        )
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
