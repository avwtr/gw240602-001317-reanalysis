#!/usr/bin/env python3
"""
GWPE v2 Final Astra-Locked Calibration & Standalone p_astro Analyzer.
Implements all 5 locked peer-review corrections from V2_METHODOLOGY_LOCK.md:
  1. Matched units: r_astro = R0 * <V> (yr^-1) vs FAR_PE (yr^-1), plus dimensionless N over T_obs.
  2. Exact Stage-1 / Control selection consistency + importance weighting for uniform control SNR stratification.
  3. Exact full-precision thresholds (x* = 4.607720324385335, SN* = 10.67131919405851) under identical m1 <= 180 prior.
  4. Both Cumulative Threshold Purity AND Differential Local p_astro(x*) (KDE + exponential tail fit with bootstrap CI).
  5. Updated break-even prior sensitivity using the 100 population-drawn O4b injections (replacing 9/16).
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from scipy.stats import beta as beta_dist, gaussian_kde

# Exact full-precision GW240602_001317 IMRPhenomXAS (m1 <= 180 Msun) scores
T_COH = 4.607720324385335
T_SN = 10.67131919405851
T_H1 = 1.0
T_L1 = 1.0

# LVK GWTC-3 Power-Law + Peak local volumetric rate R0 (z=0) [Gpc^-3 yr^-1]
R0_MED = 17.9
R0_LO = 11.0
R0_HI = 28.4

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("GWPE_DATA_DIR", REPO_ROOT / "data"))
DEFAULT_V1_TS_GLOB = str(DATA_DIR / "controls_300" / "TS_[0-9][0-9]_IMRPhenomXAS_BAYES_FACTORS.json")
DEFAULT_V2_TS_GLOB = str(DATA_DIR / "controls_300" / "TS_[0-9][0-9][0-9]_IMRPhenomXAS_BAYES_FACTORS.json")
DEFAULT_POP_MANIFEST = DATA_DIR / "POP_VT_MANIFEST.json"
DEFAULT_POP_PE_GLOB = str(DATA_DIR / "pop_injections_100" / "POP_*_IMRPhenomXAS_BAYES_FACTORS.json")
DEFAULT_OUT_JSON = DATA_DIR / "GW240602_V2_ASTRA_LOCKED_CALIBRATION.json"


def resolve_paths(archive_dir: Path | None, out_json: Path | None) -> tuple[list[str], list[str], Path, Path]:
    """Auto-detect portable archive layout relative to this script or --archive-dir, falling back to server paths."""
    cand_dir = archive_dir if archive_dir is not None else Path(__file__).resolve().parent
    if (cand_dir / "controls_300").is_dir() and (cand_dir / "pop_injections_100").is_dir() and (cand_dir / "POP_VT_MANIFEST.json").exists():
        ts_files = sorted(str(p) for p in (cand_dir / "controls_300").glob("*BAYES_FACTORS.json"))
        inj_files = sorted(str(p) for p in (cand_dir / "pop_injections_100").glob("*BAYES_FACTORS.json"))
        manifest = cand_dir / "POP_VT_MANIFEST.json"
        out = out_json if out_json is not None else (cand_dir / "GW240602_V2_ASTRA_LOCKED_CALIBRATION_REPRODUCED.json")
        return ts_files, inj_files, manifest, out
    ts_files = sorted(glob.glob(DEFAULT_V1_TS_GLOB)) + sorted(glob.glob(DEFAULT_V2_TS_GLOB))
    inj_files = sorted(glob.glob(DEFAULT_POP_PE_GLOB))
    out = out_json if out_json is not None else DEFAULT_OUT_JSON
    return ts_files, inj_files, DEFAULT_POP_MANIFEST, out


def load_controls(ts_files: list[str]) -> list[dict]:
    seen = {}
    for f in ts_files:
        d = json.load(open(f))
        cid = d["case_id"]
        seen[cid] = d
    return [seen[k] for k in sorted(seen.keys())]


def load_pop_injections(inj_files: list[str]) -> list[dict]:
    return [json.load(open(f)) for f in inj_files]


def compute_importance_weights(controls: list[dict], rho_bins: list[float], nat_counts: list[int]) -> tuple[np.ndarray, float]:
    """Compute importance weights w_i = p_nat(rho_i) / p_ctrl(rho_i) normalized so sum(w) = N."""
    bins = np.asarray(rho_bins, dtype=float)
    nat = np.asarray(nat_counts, dtype=float)
    # Coarsen to 6 smooth bins across [7.3, 9.6] so every bin has plenty of controls (~50/bin)
    coarse_edges = np.array([7.3, 7.6, 7.9, 8.3, 8.7, 9.1, 9.61])
    # Rebin fine natural counts into coarse edges using bin centers
    fine_centers = 0.5 * (bins[:-1] + bins[1:])
    nat_c, _ = np.histogram(fine_centers, bins=coarse_edges, weights=nat)
    p_nat = nat_c / np.sum(nat_c)

    ctrl_rhos = np.array([float(c["meta"].get("mf_rho_net", 8.0)) for c in controls], dtype=float)
    ctrl_rhos_clipped = np.clip(ctrl_rhos, coarse_edges[0] + 1e-6, coarse_edges[-1] - 1e-6)
    ctrl_c, _ = np.histogram(ctrl_rhos_clipped, bins=coarse_edges)
    p_ctrl = np.maximum(ctrl_c / np.sum(ctrl_c), 1e-6)

    bin_idx = np.clip(np.digitize(ctrl_rhos_clipped, coarse_edges) - 1, 0, len(p_nat) - 1)
    raw_w = p_nat[bin_idx] / p_ctrl[bin_idx]
    w = raw_w * (len(controls) / np.sum(raw_w))
    ess = float((np.sum(w) ** 2) / np.sum(w ** 2))
    return w, ess


def cp_upper_95(k: float, n: float) -> float:
    if k >= n:
        return 1.0
    return float(beta_dist.ppf(0.95, k + 1.0, max(n - k, 1e-6)))


def cp_lower_95(k: float, n: float) -> float:
    if k <= 0:
        return 0.0
    return float(beta_dist.ppf(0.05, k, max(n - k + 1.0, 1e-6)))


def main() -> None:
    parser = argparse.ArgumentParser(description="Portable GW240602_001317 v2 Astra-locked calibration analyzer")
    parser.add_argument("--archive-dir", type=Path, default=None, help="Path to unpacked v2 archive directory")
    parser.add_argument("--out-json", type=Path, default=None, help="Output JSON path")
    args = parser.parse_args()

    ts_files, inj_files, manifest_path, out_json_path = resolve_paths(args.archive_dir, args.out_json)
    controls = load_controls(ts_files)
    injs = load_pop_injections(inj_files)
    manifest = json.loads(manifest_path.read_text())

    n_ts = len(controls)
    n_inj = len(injs)
    print(f"Loaded {n_ts} O4b noise controls and {n_inj} population-drawn O4b BBH injections.")

    # Stage-1 rates
    R_bg_W = float(manifest["stage1_bg_pooled"]["mean_R_bg_W_per_yr"])
    R_bg_W_emp = float(manifest["stage1_bg_pooled"]["mean_R_bg_W_emp_per_yr"])
    V_W_strict = float(manifest["pop_vt_pooled"]["V_W_strict_Gpc3"])
    V_loud = float(manifest["pop_vt_pooled"]["V_loud_cat_Gpc3"])

    # Importance weights for 300 controls
    w_ctrl, ess_ctrl = compute_importance_weights(
        controls,
        manifest["stage1_bg_pooled"]["rho_bins"],
        manifest["stage1_bg_pooled"]["rho_hist_counts"],
    )

    # Evaluate 3 calibrated decision criteria
    def eval_cut(name: str, pred_fn):
        ts_pass = np.array([1.0 if pred_fn(c) else 0.0 for c in controls])
        inj_pass = np.array([1.0 if pred_fn(x) else 0.0 for x in injs])

        k_ts = int(np.sum(ts_pass))
        fpr_unw = k_ts / n_ts
        fpr_w = float(np.sum(w_ctrl * ts_pass) / np.sum(w_ctrl))
        k_ts_eff = fpr_w * ess_ctrl
        fpr_w_u95 = cp_upper_95(k_ts_eff, ess_ctrl)

        k_inj = int(np.sum(inj_pass))
        tpr = k_inj / n_inj
        tpr_l95 = cp_lower_95(k_inj, n_inj)

        far_unw = R_bg_W * fpr_unw
        far_w = R_bg_W * fpr_w
        far_w_u95 = R_bg_W * fpr_w_u95

        r_astro_med = R0_MED * V_W_strict * tpr
        r_astro_lo = R0_LO * V_W_strict * tpr
        r_astro_hi = R0_HI * V_W_strict * tpr
        r_astro_cons = R0_MED * V_W_strict * tpr_l95

        p_cum_med = r_astro_med / (r_astro_med + far_w) if (r_astro_med + far_w) > 0 else 0.0
        p_cum_lo = r_astro_lo / (r_astro_lo + far_w) if (r_astro_lo + far_w) > 0 else 0.0
        p_cum_hi = r_astro_hi / (r_astro_hi + far_w) if (r_astro_hi + far_w) > 0 else 0.0
        p_cum_floor = r_astro_cons / (r_astro_cons + far_w_u95) if (r_astro_cons + far_w_u95) > 0 else 0.0

        # Bayes factor K = TPR / FPR and break-even prior p0 for p_astro >= 0.50 and >= 0.90
        K_point = tpr / max(fpr_w, 1e-9)
        K_j90 = tpr_l95 / max(fpr_w_u95, 1e-9)
        p0_be50 = 1.0 / (1.0 + K_point)
        p0_be90 = 9.0 / (9.0 + K_point)
        p0_be50_j90 = 1.0 / (1.0 + K_j90)

        return {
            "cut": name,
            "k_ts_unweighted": k_ts, "n_ts": n_ts, "fpr_unweighted": fpr_unw,
            "fpr_importance_weighted": fpr_w, "ess_controls": ess_ctrl,
            "fpr_weighted_u95": fpr_w_u95,
            "k_inj": k_inj, "n_inj": n_inj, "tpr": tpr, "tpr_l95": tpr_l95,
            "FAR_PE_unweighted_yr": far_unw,
            "FAR_PE_weighted_yr": far_w,
            "FAR_PE_weighted_u95_yr": far_w_u95,
            "r_astro_med_yr": r_astro_med,
            "r_astro_R0_lo_yr": r_astro_lo,
            "r_astro_R0_hi_yr": r_astro_hi,
            "r_astro_tpr_l95_yr": r_astro_cons,
            "cumulative_purity_med": p_cum_med,
            "cumulative_purity_R0_90ci": [p_cum_lo, p_cum_hi],
            "cumulative_purity_joint90_floor": p_cum_floor,
            "K_point_weighted": K_point,
            "K_joint90_floor": K_j90,
            "breakeven_p0_for_50pct": p0_be50,
            "breakeven_p0_for_90pct": p0_be90,
            "breakeven_p0_for_50pct_j90": p0_be50_j90,
            # Dimensionless expected counts over T_obs = 0.5 yr (Rule 1)
            "expected_counts_T0p5yr": {
                "N_astro_med": r_astro_med * 0.5,
                "N_bg_weighted": far_w * 0.5,
            },
        }

    cuts = {
        "1D_coh": eval_cut(
            "1D_coh (lnB_coh >= 4.607720324385335)",
            lambda d: d["ln_B_coh_over_incoh"] >= T_COH,
        ),
        "2D_SN_coh": eval_cut(
            "2D_SN_coh (lnB_SN >= 10.6713 & lnB_coh >= 4.6077)",
            lambda d: (d["ln_B_coh_over_incoh"] >= T_COH) and (d["ln_B_S_over_N"] >= T_SN),
        ),
        "Joint_balanced": eval_cut(
            "Joint_balanced (2D + H1 >= 1.0 & L1 >= 1.0)",
            lambda d: (
                d["ln_B_coh_over_incoh"] >= T_COH
                and d["ln_B_S_over_N"] >= T_SN
                and d["ln_B_H1"] >= T_H1
                and d["ln_B_L1"] >= T_L1
            ),
        ),
    }

    # --- RULE 4: Differential Local p_astro(x*) ---
    # 1) 1D Coherence KDE + Exponential Tail Fit (importance-weighted controls vs pop injections)
    ts_coh = np.array([c["ln_B_coh_over_incoh"] for c in controls])
    ts_sn = np.array([c["ln_B_S_over_N"] for c in controls])
    inj_coh = np.array([x["ln_B_coh_over_incoh"] for x in injs])
    inj_sn = np.array([x["ln_B_S_over_N"] for x in injs])

    kde_bg_1d = gaussian_kde(ts_coh, weights=w_ctrl)
    kde_sig_1d = gaussian_kde(inj_coh)
    f_bg_1d = float(kde_bg_1d([T_COH])[0])
    f_sig_1d = float(kde_sig_1d([T_COH])[0])
    dFAR_1d = R_bg_W * f_bg_1d
    drAstro_1d = (R0_MED * V_W_strict) * f_sig_1d
    p_local_1d_kde = drAstro_1d / (drAstro_1d + dFAR_1d)

    # Exponential tail fit to background coh above u0 = 2.5 (weighted MLE: lambda = 1 / mean_w(x - u0))
    u0 = 2.5
    tail_mask = ts_coh >= u0
    p_tail_bg = float(np.sum(w_ctrl[tail_mask]) / np.sum(w_ctrl))
    exc = ts_coh[tail_mask] - u0
    w_t = w_ctrl[tail_mask]
    lam_mle = float(np.sum(w_t) / np.sum(w_t * exc))
    f_bg_exp = p_tail_bg * lam_mle * math.exp(-lam_mle * (T_COH - u0))
    dFAR_exp = R_bg_W * f_bg_exp
    p_local_1d_exp = drAstro_1d / (drAstro_1d + dFAR_exp)

    # 2) 2D Differential Local p_astro(SN*, coh*) for balanced detections (H1>=1 & L1>=1)
    bal_ts = np.array([(c["ln_B_H1"] >= 1.0 and c["ln_B_L1"] >= 1.0) for c in controls])
    bal_inj = np.array([(x["ln_B_H1"] >= 1.0 and x["ln_B_L1"] >= 1.0) for x in injs])
    p_bal_bg = float(np.sum(w_ctrl[bal_ts]) / np.sum(w_ctrl))
    p_bal_sig = float(np.mean(bal_inj))

    kde_bg_2d = gaussian_kde(np.vstack([ts_sn[bal_ts], ts_coh[bal_ts]]), weights=w_ctrl[bal_ts])
    kde_sig_2d = gaussian_kde(np.vstack([inj_sn[bal_inj], inj_coh[bal_inj]]))
    f_bg_2d = p_bal_bg * float(kde_bg_2d([[T_SN], [T_COH]])[0])
    f_sig_2d = p_bal_sig * float(kde_sig_2d([[T_SN], [T_COH]])[0])
    dFAR_2d = R_bg_W * f_bg_2d
    drAstro_2d = (R0_MED * V_W_strict) * f_sig_2d
    p_local_2d_kde = drAstro_2d / (drAstro_2d + dFAR_2d)

    # Bootstrap 90% CI on 2D local p_astro(SN*, coh*)
    rng = np.random.default_rng(20261221)
    boot_2d = []
    for _ in range(400):
        ib = rng.integers(0, n_ts, n_ts)
        isig = rng.integers(0, n_inj, n_inj)
        b_bal = bal_ts[ib]
        s_bal = bal_inj[isig]
        if np.sum(b_bal) < 10 or np.sum(s_bal) < 10:
            continue
        wb = w_ctrl[ib]
        pb = float(np.sum(wb[b_bal]) / np.sum(wb))
        ps = float(np.mean(s_bal))
        try:
            kb = gaussian_kde(np.vstack([ts_sn[ib][b_bal], ts_coh[ib][b_bal]]), weights=wb[b_bal])
            ks = gaussian_kde(np.vstack([inj_sn[isig][s_bal], inj_coh[isig][s_bal]]))
            fb = pb * float(kb([[T_SN], [T_COH]])[0])
            fs = ps * float(ks([[T_SN], [T_COH]])[0])
            boot_2d.append((R0_MED * V_W_strict * fs) / (R0_MED * V_W_strict * fs + R_bg_W * fb))
        except Exception:
            continue

    # 3) Astra #3: Parametric weighted exponential tail fit on balanced coherent SN (no KDE core-to-tail smearing)
    # Use textbook Silverman (1986) robust IQR bandwidth h = 0.9 * min(std, IQR/1.34) * n^(-1/5)
    # so a single loud SNR=23 astrophysical outlier (POP_01_03 at ln B_SN = +222.8) cannot inflate std by 4.6x.
    gate_b = bal_ts & (ts_coh >= 4.0)
    gate_s = bal_inj & (inj_coh >= 4.0)
    sn_s = inj_sn[gate_s]
    std_s = float(np.std(sn_s, ddof=1))
    iqr_s = float((np.percentile(sn_s, 75) - np.percentile(sn_s, 25)) / 1.34)
    h_silv = 0.9 * min(std_s, iqr_s) * (len(sn_s) ** (-0.2))
    ks_sn = gaussian_kde(sn_s, bw_method=h_silv / std_s)
    f_sig_sn = float(gate_s.mean() * ks_sn([T_SN])[0])
    drAstro_sn = (R0_MED * V_W_strict) * f_sig_sn
    # Unsmoothed empirical bin sanity check in [T_SN - 2, T_SN + 2]
    cnt_bin2 = int(np.sum((sn_s >= T_SN - 2.0) & (sn_s <= T_SN + 2.0)))
    drAstro_bin2 = (R0_MED * V_W_strict) * float(gate_s.mean()) * (cnt_bin2 / len(sn_s)) / 4.0
    exp_sn_fits = {}
    for u_sn in (6.0, 7.0, 8.0):
        tm = gate_b & (ts_sn >= u_sn)
        if int(np.sum(tm)) >= 3:
            lam_sn = float(np.sum(w_ctrl[tm]) / np.sum(w_ctrl[tm] * (ts_sn[tm] - u_sn)))
            p_t_sn = float(np.sum(w_ctrl[tm]) / np.sum(w_ctrl))
            f_bg_sn = p_t_sn * lam_sn * math.exp(-lam_sn * (T_SN - u_sn))
            dFAR_sn = R_bg_W * f_bg_sn
            p_loc_sn = drAstro_sn / (drAstro_sn + dFAR_sn)
            p_loc_sn_lo = (R0_LO * V_W_strict * f_sig_sn) / (R0_LO * V_W_strict * f_sig_sn + dFAR_sn)
            p_loc_sn_hi = (R0_HI * V_W_strict * f_sig_sn) / (R0_HI * V_W_strict * f_sig_sn + dFAR_sn)
            exp_sn_fits[f"u0_{u_sn:.1f}"] = {
                "n_tail_controls": int(np.sum(tm)),
                "lambda_mle": lam_sn,
                "dR_astro_dSN_yr": drAstro_sn,
                "dR_astro_dSN_direct_bin_pm2_yr": drAstro_bin2,
                "direct_bin_pm2_count": cnt_bin2,
                "local_p_astro_direct_bin_pm2": drAstro_bin2 / (drAstro_bin2 + dFAR_sn),
                "dFAR_dSN_yr": dFAR_sn,
                "local_p_astro_med": p_loc_sn,
                "local_p_astro_R0_90ci": [p_loc_sn_lo, p_loc_sn_hi],
            }

    # Sensitivity A: 270 matched-epoch v2 controls only (excluding 30 v1 controls from E1..E3)
    v2_only_ctrl = [c for c in controls if str(c.get("meta", {}).get("epoch", "")).startswith("V2E")]
    v2_only_p_u7 = None
    if len(v2_only_ctrl) >= 50:
        w270, ess270 = compute_importance_weights(
            v2_only_ctrl,
            manifest["stage1_bg_pooled"]["rho_bins"],
            manifest["stage1_bg_pooled"]["rho_hist_counts"],
        )
        sn270 = np.array([c["ln_B_S_over_N"] for c in v2_only_ctrl])
        coh270 = np.array([c["ln_B_coh_over_incoh"] for c in v2_only_ctrl])
        bal270 = np.array([(c["ln_B_H1"] >= 1.0 and c["ln_B_L1"] >= 1.0) for c in v2_only_ctrl])
        tm270 = bal270 & (coh270 >= 4.0) & (sn270 >= 7.0)
        lam270 = float(np.sum(w270[tm270]) / np.sum(w270[tm270] * (sn270[tm270] - 7.0)))
        pt270 = float(np.sum(w270[tm270]) / np.sum(w270))
        dFAR270 = R_bg_W * pt270 * lam270 * math.exp(-lam270 * (T_SN - 7.0))
        v2_only_p_u7 = {
            "n_controls_v2_only": len(v2_only_ctrl),
            "ess_v2_only": ess270,
            "n_tail_controls": int(np.sum(tm270)),
            "dFAR_dSN_yr": dFAR270,
            "local_p_astro_med_u0_7": float(drAstro_sn / (drAstro_sn + dFAR270)),
        }

    # Sensitivity B: 5,000-resample fixed-R0 bootstrap on primary u0 = 7.0 exponential tail estimator
    rng_boot = np.random.default_rng(20261221)
    boot_u7 = []
    boot_excluded = 0
    for _ in range(5000):
        ib = rng_boot.integers(0, n_ts, n_ts)
        isig = rng_boot.integers(0, n_inj, n_inj)
        wb = w_ctrl[ib]
        gb = gate_b[ib]
        snb = ts_sn[ib]
        tmb = gb & (snb >= 7.0)
        if int(np.sum(tmb)) < 3:
            boot_excluded += 1
            continue
        exc_b = snb[tmb] - 7.0
        denom = float(np.sum(wb[tmb] * exc_b))
        if denom <= 0:
            boot_excluded += 1
            continue
        lam_b = float(np.sum(wb[tmb]) / denom)
        pt_b = float(np.sum(wb[tmb]) / np.sum(wb))
        dFAR_b = R_bg_W * pt_b * lam_b * math.exp(-lam_b * (T_SN - 7.0))
        gs = gate_s[isig]
        sns = inj_sn[isig][gs]
        if len(sns) < 10:
            boot_excluded += 1
            continue
        std_b = float(np.std(sns, ddof=1))
        iqr_b = float((np.percentile(sns, 75) - np.percentile(sns, 25)) / 1.34)
        hb = 0.9 * min(std_b, iqr_b) * (len(sns) ** (-0.2))
        if std_b <= 0 or hb <= 0:
            boot_excluded += 1
            continue
        ks_b = gaussian_kde(sns, bw_method=hb / std_b)
        dR_b = (R0_MED * V_W_strict) * float(gs.mean()) * float(ks_b([T_SN])[0])
        boot_u7.append(float(dR_b / (dR_b + dFAR_b)))

    local_diff = {
        "balanced_coherent_SN_ExpTail_primary": exp_sn_fits,
        "bootstrap_5000_fixed_R0_u0_7": {
            "n_resamples": 5000,
            "n_excluded_lt3_tail": boot_excluded,
            "median": float(np.median(boot_u7)),
            "p05": float(np.percentile(boot_u7, 5)),
            "p95": float(np.percentile(boot_u7, 95)),
        },
        "v2_only_270_matched_epoch_check": v2_only_p_u7,
        "1D_coh_KDE": {
            "dR_astro_dx_yr": drAstro_1d, "dFAR_dx_yr": dFAR_1d,
            "local_p_astro_med": p_local_1d_kde,
        },
        "1D_coh_ExpTail": {
            "u0": u0, "p_tail_bg": p_tail_bg, "lambda_mle": lam_mle,
            "dR_astro_dx_yr": drAstro_1d, "dFAR_dx_yr": dFAR_exp,
            "local_p_astro_med": p_local_1d_exp,
        },
        "2D_balanced_SN_coh_KDE": {
            "dR_astro_dxdy_yr": drAstro_2d, "dFAR_dxdy_yr": dFAR_2d,
            "local_p_astro_med": p_local_2d_kde,
            "bootstrap_90ci": [float(np.percentile(boot_2d, 5)), float(np.percentile(boot_2d, 95))] if boot_2d else None,
        },
    }

    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "candidate": "GW240602_001317",
        "thresholds_exact": {"lnB_coh": T_COH, "lnB_SN": T_SN, "lnB_H1": T_H1, "lnB_L1": T_L1},
        "stage1_rates": {
            "R_bg_W_yr": R_bg_W,
            "R_bg_W_emp_4000slide_yr": R_bg_W_emp,
            "V_W_strict_Gpc3": V_W_strict,
            "r_astro_W_med_yr": R0_MED * V_W_strict,
            "V_loud_cat_Gpc3": V_loud,
            "r_astro_loud_cat_med_yr": R0_MED * V_loud,
            "R0_fiducial_and_90ci_Gpc3_yr": [R0_MED, R0_LO, R0_HI],
        },
        "control_importance_weighting": {
            "n_controls": n_ts, "ess_controls": ess_ctrl,
            "w_min": float(np.min(w_ctrl)), "w_max": float(np.max(w_ctrl)),
        },
        "cumulative_purity_and_FAR": cuts,
        "differential_local_p_astro": local_diff,
    }
    out_json_path.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
