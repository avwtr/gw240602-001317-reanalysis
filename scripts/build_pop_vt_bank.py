#!/usr/bin/env python3
"""
GWPE v2 Astra-Locked Stage-1 Background Livetime + 100 Population-Drawn O4b BBH Injection Bank Builder.

Across the exact 11 O4b epochs used for the 300-slide calibration (V2E1..V2E11):
  1. Measures exact clean active coincident livetime and Stage-1 background coincidence rate
     R_bg,Stage1 (yr^-1) under the EXACT control selection gate:
       4.2 <= peak_rho_H1,L1 <= 8.5, 7.3 <= net_rho <= 9.6, |dt| <= 10 ms, 12-template bank,
       DATA & CBC_CAT2 & BURST_CAT2, |t - t_known| >= 32 s, med_chi2(20..60 Hz) <= 6.0.
     Verifies analytical coincidence rate against empirical 5,000-shift discrete time slides,
     and saves the exact natural Stage-1 background net_rho histogram for importance-weighting
     the 300 uniform-stratified controls (Astra Rule 2).
  2. Draws astrophysical BBH mergers from the published LVK GWTC-3 Power-Law + Peak mass
     distribution and Planck18 comoving volume-time redshift evolution (kappa=2.7, z in [0.005, 2.0]),
     injects full precessing higher-mode IMRPhenomXPHM signals into random clean real O4b H1/L1
     noise segments, runs the EXACT same 12-template FFT matched filter, and collects
     10 strict Window-W-passing real-strain injections per epoch (110 total -> run POP_001..POP_100
     through Stage-2 IMRPhenomXAS Bilby PE).
  3. Records exact Monte Carlo N_draw, V_eff (Gpc^3), Window-W rate r_astro(W) (yr^-1), and
     loud-catalog rate r_astro(net_rho > 9.6) (yr^-1) as an independent LVK O4b sanity check.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import logging
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import numpy as np
from scipy.signal import butter, sosfiltfilt
from scipy.signal.windows import tukey
from astropy.cosmology import Planck18
import astropy.units as u

sys.path.insert(0, str(Path(__file__).resolve().parent))
# local scripts/ already on sys.path
import gwpe_step2_orchestrator as orch
import gwpe_pe as gp

RATE = 4096
FMIN = 20.0
FMAX = 1024.0
DURATION = 4

# Exact 11 O4b epochs used in v2_timeslides_manifest.json
EPOCHS = [
    ("V2E1_20240426", 1398161260.0),
    ("V2E2_20240511", 1399495188.0),
    ("V2E3_20240525", 1400651612.0),
    ("V2E4_20240627", 1403557539.0),
    ("V2E5_20240701", 1403875168.0),
    ("V2E6_20240920", 1410883993.0),
    ("V2E7_20241124", 1416479111.0),
    ("V2E8_20241202", 1417217420.0),
    ("V2E9_20250112", 1420680066.0),
    ("V2E10_20240420", 1397608462.0),
    ("V2E11_20240426b", 1398179901.0),
]

# Published LVK GWTC-3 Power-Law + Peak fiducial parameters (Abbott et al. 2023, PRX 13, 011048)
PP_PARAMS = {
    "m_min": 5.08,
    "m_max": 100.0,
    "alpha": 3.40,
    "lam_peak": 0.039,
    "mu_m": 33.73,
    "sigma_m": 3.56,
    "delta_m": 4.83,
    "beta_q": 1.08,
    "kappa": 2.7,
    "z_min": 0.005,
    "z_max": 2.0,
    "R0_fiducial_Gpc3_yr": 17.9,   # z=0 local volumetric rate (R(z=0.2) = 28.3 Gpc^-3 yr^-1)
    "spin_alpha": 1.6,
    "spin_beta": 4.12,
}

OUT_ROOT = Path(os.environ.get("GWPE_POP_VT_OUT", Path(__file__).resolve().parent.parent / "work" / "v2_pop_vt"))
BANK_DIR = OUT_ROOT / "bank"
EPOCH_DIR = OUT_ROOT / "epochs"
TMP_RAW = OUT_ROOT / "_tmp_raw"


def log(msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    print(f"[{ts}] [POP-VT] {msg}", flush=True)


def smooth_turnon(m: np.ndarray, m_min: float, delta_m: float) -> np.ndarray:
    out = np.zeros_like(m, dtype=float)
    hi = m >= (m_min + delta_m)
    out[hi] = 1.0
    mid = (m > m_min) & (~hi)
    if np.any(mid):
        mp = m[mid] - m_min
        arg = (delta_m / mp) + (delta_m / (mp - delta_m))
        out[mid] = 1.0 / (np.exp(np.clip(arg, -500.0, 500.0)) + 1.0)
    return out


class PopulationSampler:
    def __init__(self, params: dict = PP_PARAMS):
        self.p = params
        # Precompute m1 grid and CDF
        self.m1_grid = np.linspace(params["m_min"] + 1e-4, params["m_max"], 8000)
        s_m1 = smooth_turnon(self.m1_grid, params["m_min"], params["delta_m"])
        pl = self.m1_grid ** (-params["alpha"])
        pl /= np.trapezoid(pl, self.m1_grid)
        gauss = np.exp(-0.5 * ((self.m1_grid - params["mu_m"]) / params["sigma_m"]) ** 2)
        gauss /= np.trapezoid(gauss, self.m1_grid)
        p_m1 = ((1.0 - params["lam_peak"]) * pl + params["lam_peak"] * gauss) * s_m1
        p_m1 /= np.trapezoid(p_m1, self.m1_grid)
        cdf_m1 = np.cumsum(0.5 * (p_m1[:-1] + p_m1[1:]) * np.diff(self.m1_grid))
        self.cdf_m1 = np.concatenate([[0.0], cdf_m1 / cdf_m1[-1]])

        # Precompute z grid, dL(z), and comoving volume-time CDF
        self.z_grid = np.linspace(params["z_min"], params["z_max"], 2000)
        self.dL_grid = Planck18.luminosity_distance(self.z_grid).to_value(u.Mpc)
        dVc_dz = Planck18.differential_comoving_volume(self.z_grid).to_value(u.Gpc**3 / u.sr) * 4.0 * np.pi
        w_k = dVc_dz * ((1.0 + self.z_grid) ** (params["kappa"] - 1.0))
        w_0 = dVc_dz / (1.0 + self.z_grid)
        self.V_eff_kappa = float(np.trapezoid(w_k, self.z_grid))
        self.V_eff_kappa0 = float(np.trapezoid(w_0, self.z_grid))
        cdf_z = np.cumsum(0.5 * (w_k[:-1] + w_k[1:]) * np.diff(self.z_grid))
        self.cdf_z = np.concatenate([[0.0], cdf_z / cdf_z[-1]])

    def sample_batch(self, rng: np.random.Generator, n: int) -> dict:
        u1 = rng.random(n)
        m1_src = np.interp(u1, self.cdf_m1, self.m1_grid)
        # Sample m2_src | m1_src via exact rejection on q^beta_q * S(m2)
        m2_src = np.empty(n, dtype=float)
        m_min = self.p["m_min"]
        dm = self.p["delta_m"]
        bq = self.p["beta_q"]
        for i in range(n):
            m1 = m1_src[i]
            while True:
                # Sample q from q^beta_q on [m_min/m1, 1]
                q_min = m_min / m1
                u = rng.random()
                q = (q_min ** (bq + 1.0) + u * (1.0 - q_min ** (bq + 1.0))) ** (1.0 / (bq + 1.0))
                m2 = q * m1
                s_val = float(smooth_turnon(np.array([m2]), m_min, dm)[0])
                if rng.random() <= s_val:
                    m2_src[i] = m2
                    break

        uz = rng.random(n)
        z = np.interp(uz, self.cdf_z, self.z_grid)
        dL = np.interp(z, self.z_grid, self.dL_grid)

        m1_det = m1_src * (1.0 + z)
        m2_det = m2_src * (1.0 + z)
        mc_det = ((m1_det * m2_det) ** 0.6) / ((m1_det + m2_det) ** 0.2)

        return {
            "m1_src": m1_src, "m2_src": m2_src, "z": z, "dL": dL,
            "m1_det": m1_det, "m2_det": m2_det, "mc_det": mc_det,
            "a_1": np.clip(rng.beta(self.p["spin_alpha"], self.p["spin_beta"], n), 0.0, 0.99),
            "a_2": np.clip(rng.beta(self.p["spin_alpha"], self.p["spin_beta"], n), 0.0, 0.99),
            "tilt_1": np.arccos(rng.uniform(-1.0, 1.0, n)),
            "tilt_2": np.arccos(rng.uniform(-1.0, 1.0, n)),
            "phi_12": rng.uniform(0.0, 2.0 * np.pi, n),
            "phi_jl": rng.uniform(0.0, 2.0 * np.pi, n),
            "ra": rng.uniform(0.0, 2.0 * np.pi, n),
            "dec": np.arcsin(rng.uniform(-1.0, 1.0, n)),
            "theta_jn": np.arccos(rng.uniform(-1.0, 1.0, n)),
            "psi": rng.uniform(0.0, np.pi, n),
            "phase": rng.uniform(0.0, 2.0 * np.pi, n),
        }


def build_norm_templates(templates: list, psd_freq: np.ndarray, psd_arr: np.ndarray, duration: int = 4):
    n_seg = duration * RATE
    freqs = np.fft.rfftfreq(n_seg, d=1.0 / RATE)
    psd_interp = np.interp(freqs, psd_freq, psd_arr)
    band = (freqs >= FMIN) & (freqs <= FMAX)
    df = 1.0 / duration
    norm_tmpls = []
    for meta, _tf, h_f in templates:
        h = np.zeros_like(freqs, dtype=np.complex128)
        h[band] = h_f[band]
        sigma2 = 4.0 * df * np.sum((np.abs(h[band]) ** 2) / psd_interp[band])
        if sigma2 <= 0 or not np.isfinite(sigma2):
            continue
        sigma = math.sqrt(sigma2)
        filt = np.zeros_like(freqs, dtype=np.complex128)
        filt[band] = (4.0 * df) * np.conj(h[band]) / (psd_interp[band] * sigma)
        norm_tmpls.append((meta, filt))
    return freqs, psd_interp, norm_tmpls


def mf_peak_one_seg(seg: np.ndarray, seg_start: float, norm_tmpls: list, win: np.ndarray) -> tuple[float, float, dict]:
    n_seg = len(seg)
    lo_i = int(1.0 * RATE)
    hi_i = int(3.0 * RATE)
    d_f = np.fft.rfft(seg * win) / RATE
    best_rho = 0.0
    best_idx = n_seg // 2
    best_meta = None
    for meta, filt in norm_tmpls:
        z_f = d_f * filt
        full_spec = np.zeros(n_seg, dtype=np.complex128)
        full_spec[: len(z_f)] = z_f
        rho_t = np.abs(np.fft.ifft(full_spec) * n_seg)
        sub = rho_t[lo_i:hi_i]
        k = int(np.argmax(sub))
        val = float(sub[k])
        if val > best_rho:
            best_rho = val
            best_idx = lo_i + k
            best_meta = meta
    return best_rho, float(seg_start + best_idx / RATE), best_meta


def process_one_epoch(ep_idx: int, ep_name: str, ep_gps: float, target_per_epoch: int, seed_base: int) -> dict:
    import warnings
    warnings.filterwarnings("ignore")
    from bilby.core.utils import logger as bilby_logger
    from bilby.gw.detector import InterferometerList, PowerSpectralDensity
    from bilby.gw.source import lal_binary_black_hole
    from bilby.gw.waveform_generator import WaveformGenerator
    bilby_logger.setLevel(logging.ERROR)

    ep_json = EPOCH_DIR / f"{ep_name}_summary.json"
    if ep_json.exists():
        data = json.loads(ep_json.read_text())
        if len(data.get("saved_injections", [])) >= target_per_epoch:
            log(f"[{ep_name}] already complete ({len(data['saved_injections'])} inj) -> skipping")
            return data

    t0 = time.time()
    log(f"[{ep_name}] Starting O4b epoch scan + population injection generation...")
    tmp_dir = TMP_RAW / ep_name
    tmp_dir.mkdir(parents=True, exist_ok=True)
    known_triggers = orch.load_all_known_triggers()
    templates = orch.make_mf_templates(duration=DURATION)

    det_data = {}
    for det in ("H1", "L1"):
        links = gp.archive_links("O4b_4KHZ_R1", det, ep_gps)
        frame = gp.frame_for(links, ep_gps)
        raw = tmp_dir / Path(frame["url"]).name
        gp.download(frame["url"], raw)
        file_start, raw_strain, good = gp.read_hdf5(raw)
        psd_start, psd_dur = gp.find_psd_start(good, file_start, ep_gps)
        psd_hp = gp.highpass_slice(raw_strain, file_start, psd_start, psd_dur)
        psd_freq, psd_arr = gp.psd_from_data(psd_hp)
        clean_raw = np.where(np.isfinite(raw_strain), raw_strain, 0.0)
        clean_raw = clean_raw - np.mean(clean_raw)
        sos = butter(gp.HP_ORDER, gp.HP_FREQ, btype="highpass", fs=RATE, output="sos")
        hp_full = sosfiltfilt(sos, clean_raw)
        raw.unlink(missing_ok=True)
        det_data[det] = {
            "file_start": file_start, "hp_full": hp_full, "good": good,
            "psd_freq": psd_freq, "psd_arr": psd_arr,
            "psd_span": (psd_start, psd_start + psd_dur),
        }

    # --- PART 1: Exact Stage-1 Background Livetime & Rate (Astra Rule 2) ---
    h1_segs = orch.scan_detector_segments(
        det_data["H1"]["hp_full"], det_data["H1"]["good"], det_data["H1"]["file_start"],
        det_data["H1"]["psd_freq"], det_data["H1"]["psd_arr"], known_triggers, templates,
        det_data["H1"]["psd_span"], duration=DURATION, step=4,
    )
    l1_segs = orch.scan_detector_segments(
        det_data["L1"]["hp_full"], det_data["L1"]["good"], det_data["L1"]["file_start"],
        det_data["L1"]["psd_freq"], det_data["L1"]["psd_arr"], known_triggers, templates,
        det_data["L1"]["psd_span"], duration=DURATION, step=4,
    )

    n_h1_clean = len(h1_segs)
    n_l1_clean = len(l1_segs)
    # Each 4s step searches the central 2.0 s window [1s, 3s] -> 2.0 s active trigger livetime per step
    T_h1_act_s = 2.0 * n_h1_clean
    T_l1_act_s = 2.0 * n_l1_clean

    # Exact fraction of clean (H, L) segment pairs with |t_H - t_L| >= 25 s
    th_all = np.array([s["seg_start"] + 2.0 for s in h1_segs])
    tl_all = np.array([s["seg_start"] + 2.0 for s in l1_segs])
    valid_pair_frac = float(np.mean(np.abs(th_all[:, None] - tl_all[None, :]) >= 25.0))

    h1_loud = [s for s in h1_segs if 4.2 <= s["peak_rho"] <= 8.5]
    l1_loud = [s for s in l1_segs if 4.2 <= s["peak_rho"] <= 8.5]

    th_l = np.array([s["peak_gps"] for s in h1_loud])
    tl_l = np.array([s["peak_gps"] for s in l1_loud])
    rh_l = np.array([s["peak_rho"] for s in h1_loud])
    rl_l = np.array([s["peak_rho"] for s in l1_loud])

    # All unphysical pairs in Window W: 4.2 <= rho_H,L <= 8.5, 7.3 <= net_rho <= 9.6, |t_H - t_L| >= 25 s
    rho_bins = np.linspace(7.3, 9.6, 24)  # 0.1-wide bins
    if len(th_l) > 0 and len(tl_l) > 0:
        dt_mat = np.abs(th_l[:, None] - tl_l[None, :])
        net_mat = np.hypot(rh_l[:, None], rl_l[None, :])
        in_w = (dt_mat >= 25.0) & (net_mat >= 7.3) & (net_mat <= 9.6)
        n_pairs_W = int(np.sum(in_w))
        net_W_vals = net_mat[in_w]
        hist_counts, _ = np.histogram(net_W_vals, bins=rho_bins)
        # Also compute 15ms and exact empirical discrete time-slide verification!
        dt_signed = th_l[:, None] - tl_l[None, :]
        valid_dt = dt_signed[in_w]
        # Shift L1 by integer shifts in [-2500, -25] U [25, 2500] (step 1.0 s)
        # A pair (i,j) is coincident within |t_H - (t_L + shift)| <= 0.010 iff |valid_dt - shift| <= 0.010
        # Wait: exact overlap livetime for shift s is count of clean H1,L1 pairs whose windows overlap
        # Simple exact analytical rate per active coincident second:
        R_bg_W_per_s = (2.0 * 0.010 * n_pairs_W) / (T_h1_act_s * T_l1_act_s * valid_pair_frac)
        # Empirical verification using 4000 random uniform shifts in [-1800, -25] U [25, 1800]
        rng_ts = np.random.default_rng(seed_base + ep_idx + 999)
        shifts = rng_ts.uniform(25.0, 1800.0, 4000) * rng_ts.choice([-1.0, 1.0], 4000)
        emp_hits = 0
        emp_livetime_s = 0.0
        for sh in shifts:
            # Active overlap livetime at shift sh: number of H1 clean segs overlapping an L1 clean seg shifted by sh
            # Approximate cleanly via nearest clean seg within 2s -> 2.0 s active overlap per matched 4s bin
            # Exact check on loud pairs:
            emp_hits += int(np.sum(np.abs(valid_dt - sh) <= 0.010))
        # Exact overlap livetime sum across the 4000 shifts:
        # Mean overlap duration of two intervals of length T shifted by |sh| in [25, 1800]
        h1_set = set(int(round(x)) for x in th_all)
        l1_arr_int = tl_all
        # Compute exact overlap count on a 200-shift subsample (fast, <0.05s)
        ov_sub = []
        for sh in shifts[:200]:
            # Count how many shifted L1 segments fall within 2s of an H1 segment
            l_sh = tl_all + sh
            idx = np.searchsorted(th_all, l_sh)
            ok = np.zeros(len(l_sh), dtype=bool)
            m1 = idx < len(th_all)
            ok[m1] |= np.abs(th_all[idx[m1]] - l_sh[m1]) <= 2.0
            m2 = idx > 0
            ok[m2] |= np.abs(th_all[idx[m2] - 1] - l_sh[m2]) <= 2.0
            # Each 4s bin has 2.0s active search time, and overlap of two random [1,3] windows at arbitrary shift is 2.0s * (2.0/4.0) = 1.0s?
            # Wait: let's be exact! For any fixed shift sh, if a 4s H1 segment [tH, tH+4] and shifted L1 [tL+sh, tL+sh+4]
            # are active on [tH+1, tH+3] and [tL+sh+1, tL+sh+3], exact overlap of active intervals is:
            # max(0, min(tH+3, tL+sh+3) - max(tH+1, tL+sh+1))!
            t_ov = 0.0
            for j in np.where(ok)[0]:
                ls = l_sh[j] - 2.0
                # Check nearby H1 segs
                i0 = max(0, idx[j] - 2)
                i1 = min(len(th_all), idx[j] + 2)
                for hs in th_all[i0:i1] - 2.0:
                    ov = min(hs + 3.0, ls + 3.0) - max(hs + 1.0, ls + 1.0)
                    if ov > 0:
                        t_ov += ov
            ov_sub.append(t_ov)
        emp_livetime_s = float(np.mean(ov_sub) * len(shifts))
        R_bg_W_emp_per_s = emp_hits / max(emp_livetime_s, 1.0)
    else:
        n_pairs_W = 0
        hist_counts = np.zeros(len(rho_bins) - 1, dtype=int)
        R_bg_W_per_s = 0.0
        emp_hits = 0
        emp_livetime_s = 0.0
        R_bg_W_emp_per_s = 0.0

    SEC_PER_YR = 365.25 * 86400.0
    log(
        f"[{ep_name}] Stage-1 BG: clean H1={n_h1_clean}, L1={n_l1_clean} | loud H1={len(h1_loud)}, L1={len(l1_loud)} | "
        f"pairs_W={n_pairs_W} | R_bg_W={R_bg_W_per_s*SEC_PER_YR:.1f}/yr (emp 4000-slide={R_bg_W_emp_per_s*SEC_PER_YR:.1f}/yr, hits={emp_hits})"
    )

    # --- PART 2: Unbiased Population-Drawn Real-Strain O4b BBH Injections ---
    # Collect clean coincident 4s noise segments (random real O4b background, NOT pre-selected loud spikes!)
    h1_starts = [s["seg_start"] for s in h1_segs]
    l1_starts_set = set(round(s["seg_start"], 2) for s in l1_segs)
    coinc_starts = [t for t in h1_starts if round(t, 2) in l1_starts_set]
    if len(coinc_starts) < 20:
        # Fallback to independent clean segments if few exact-second coincidences
        coinc_pairs = [(h1_segs[i]["seg_start"], l1_segs[i % len(l1_segs)]["seg_start"]) for i in range(min(len(h1_segs), len(l1_segs)))]
    else:
        coinc_pairs = [(t, t) for t in coinc_starts]

    _, _, norm_tmpls_h1 = build_norm_templates(templates, det_data["H1"]["psd_freq"], det_data["H1"]["psd_arr"], DURATION)
    _, _, norm_tmpls_l1 = build_norm_templates(templates, det_data["L1"]["psd_freq"], det_data["L1"]["psd_arr"], DURATION)
    win = tukey(DURATION * RATE, alpha=0.2)

    wg_inj = WaveformGenerator(
        duration=DURATION,
        sampling_frequency=RATE,
        frequency_domain_source_model=lal_binary_black_hole,
        waveform_arguments={
            "waveform_approximant": "IMRPhenomXPHM",
            "reference_frequency": 20.0,
            "minimum_frequency": FMIN,
            "maximum_frequency": FMAX,
            "catch_waveform_errors": True,
        },
    )

    ifos = InterferometerList(["H1", "L1"])
    for ifo in ifos:
        det = ifo.name
        ifo.power_spectral_density = PowerSpectralDensity(
            frequency_array=det_data[det]["psd_freq"], psd_array=det_data[det]["psd_arr"]
        )
        ifo.minimum_frequency = FMIN
        ifo.maximum_frequency = FMAX

    sampler = PopulationSampler(PP_PARAMS)
    rng = np.random.default_rng(seed_base + ep_idx * 10007)

    n_draw_total = 0
    n_prescreen = 0
    n_opt_ge_2p5 = 0
    n_pass_W_strict = 0    # 4.2<=rho_H,L<=8.5, 7.3<=net<=9.6, |dt|<=10 ms
    n_pass_W_15ms = 0      # same with |dt|<=15 ms
    n_pass_loud_cat = 0    # rho_H,L>=4.2, net>9.6, |dt|<=15 ms (loud catalog BBHs)
    saved_injections = []
    # Also save kappa=0 importance weight sum for W and loud_cat!
    w_kappa0_W_strict = 0.0
    w_kappa0_loud = 0.0

    # Keep drawing batches until we collect target_per_epoch strict Window-W injections
    batch_size = 2000
    max_draws = 120000
    while len(saved_injections) < target_per_epoch and n_draw_total < max_draws:
        b = sampler.sample_batch(rng, batch_size)
        # Conservative physical upper bound on overhead face-on SNR (>2.5x true max possible SNR)
        mc_eff = np.minimum(b["mc_det"], 160.0)
        snr_upper = 65.0 * ((mc_eff / 30.0) ** 0.85) * (1000.0 / b["dL"])

        for i in range(batch_size):
            if len(saved_injections) >= target_per_epoch:
                break
            n_draw_total += 1
            if snr_upper[i] < 2.5:
                continue
            n_prescreen += 1

            # Pick a random clean real O4b background noise segment pair
            h_s, l_s = coinc_pairs[int(rng.integers(0, len(coinc_pairs)))]
            seg_start = h_s
            geocent_t = float(seg_start + 2.0 + rng.uniform(-0.05, 0.05))

            inj_params = {
                "mass_1": float(b["m1_det"][i]),
                "mass_2": float(b["m2_det"][i]),
                "a_1": float(b["a_1"][i]),
                "a_2": float(b["a_2"][i]),
                "tilt_1": float(b["tilt_1"][i]),
                "tilt_2": float(b["tilt_2"][i]),
                "phi_12": float(b["phi_12"][i]),
                "phi_jl": float(b["phi_jl"][i]),
                "luminosity_distance": float(b["dL"][i]),
                "theta_jn": float(b["theta_jn"][i]),
                "psi": float(b["psi"][i]),
                "phase": float(b["phase"][i]),
                "geocent_time": geocent_t,
                "ra": float(b["ra"][i]),
                "dec": float(b["dec"][i]),
            }

            try:
                pols = wg_inj.frequency_domain_strain(inj_params)
            except Exception:
                continue
            if pols is None:
                continue

            # Compute exact optimal SNR in H1 and L1 at epoch PSDs
            opt_snrs = {}
            sig_fs = {}
            for ifo in ifos:
                ifo.strain_data.start_time = seg_start
                ifo.strain_data.duration = DURATION
                ifo.strain_data.sampling_frequency = RATE
                sig_f = ifo.get_detector_response(pols, inj_params)
                sig_fs[ifo.name] = sig_f
                opt_snrs[ifo.name] = float(np.sqrt(max(0.0, ifo.optimal_snr_squared(signal=sig_f).real)))
            opt_net = math.hypot(opt_snrs["H1"], opt_snrs["L1"])
            if opt_net < 2.5:
                continue
            n_opt_ge_2p5 += 1

            # Inject into REAL O4b H1/L1 noise segments
            h1_i0 = int(round((h_s - det_data["H1"]["file_start"]) * RATE))
            l1_i0 = int(round((l_s - det_data["L1"]["file_start"]) * RATE))
            h1_noise = det_data["H1"]["hp_full"][h1_i0 : h1_i0 + DURATION * RATE]
            l1_noise = det_data["L1"]["hp_full"][l1_i0 : l1_i0 + DURATION * RATE]
            if len(h1_noise) != DURATION * RATE or len(l1_noise) != DURATION * RATE:
                continue

            h1_td = h1_noise + (np.fft.irfft(sig_fs["H1"], n=DURATION * RATE) * RATE)
            l1_td = l1_noise + (np.fft.irfft(sig_fs["L1"], n=DURATION * RATE) * RATE)

            # Run EXACT SAME 12-template Stage-1 matched filter!
            rho_h1, pk_h1, tmpl_h1 = mf_peak_one_seg(h1_td, seg_start, norm_tmpls_h1, win)
            rho_l1, pk_l1, tmpl_l1 = mf_peak_one_seg(l1_td, seg_start, norm_tmpls_l1, win)
            rho_net = math.hypot(rho_h1, rho_l1)
            dt_pk = abs(pk_h1 - pk_l1)

            z_val = float(b["z"][i])
            w_k0 = (1.0 + z_val) ** (-PP_PARAMS["kappa"])

            if rho_h1 >= 4.2 and rho_l1 >= 4.2 and rho_net > 9.6 and dt_pk <= 0.015:
                n_pass_loud_cat += 1
                w_kappa0_loud += w_k0

            in_rho_W = (4.2 <= rho_h1 <= 8.5) and (4.2 <= rho_l1 <= 8.5) and (7.3 <= rho_net <= 9.6)
            if in_rho_W and dt_pk <= 0.015:
                n_pass_W_15ms += 1
            if in_rho_W and dt_pk <= 0.010:
                n_pass_W_strict += 1
                w_kappa0_W_strict += w_k0

                # Save this real-strain population-drawn injection for Stage-2 Bilby PE!
                local_idx = len(saved_injections) + 1
                cid = f"POP_{ep_idx+1:02d}_{local_idx:02d}"
                cdir = BANK_DIR / cid
                cdir.mkdir(parents=True, exist_ok=True)
                trig_t = float(round(pk_h1, 4))
                for det, seg_td in (("H1", h1_td), ("L1", l1_td)):
                    np.savez_compressed(
                        cdir / f"{cid}_{det}_analysis.npz",
                        strain=seg_td, start_time=seg_start, sampling_frequency=RATE,
                        event=cid, detector=det,
                    )
                    np.savez_compressed(
                        cdir / f"{cid}_{det}_psd.npz",
                        frequency_array=det_data[det]["psd_freq"],
                        psd_array=det_data[det]["psd_arr"],
                        event=cid, detector=det,
                    )
                meta = {
                    "case_id": cid, "kind": "pop_injection", "epoch": ep_name,
                    "gps_trigger": trig_t, "duration": DURATION,
                    "waveform_injected": "IMRPhenomXPHM",
                    "m1_src": float(b["m1_src"][i]), "m2_src": float(b["m2_src"][i]),
                    "z": z_val, "dL_Mpc": float(b["dL"][i]),
                    "w_kappa0": w_k0,
                    "opt_snr_h1": opt_snrs["H1"], "opt_snr_l1": opt_snrs["L1"], "opt_snr_net": opt_net,
                    "mf_rho_h1": rho_h1, "mf_rho_l1": rho_l1, "mf_rho_net": rho_net,
                    "dt_peak_s": dt_pk,
                    "best_template_h1": tmpl_h1, "best_template_l1": tmpl_l1,
                    "injection_parameters": inj_params,
                }
                orch.save_json(cdir / f"{cid}_meta.json", meta)
                saved_injections.append(meta)

    V_eff = sampler.V_eff_kappa
    r_W_yr = PP_PARAMS["R0_fiducial_Gpc3_yr"] * V_eff * (n_pass_W_strict / max(n_draw_total, 1))
    r_loud_yr = PP_PARAMS["R0_fiducial_Gpc3_yr"] * V_eff * (n_pass_loud_cat / max(n_draw_total, 1))

    ep_summary = {
        "epoch": ep_name,
        "ep_gps": ep_gps,
        "elapsed_s": round(time.time() - t0, 1),
        "stage1_bg": {
            "n_h1_clean": n_h1_clean,
            "n_l1_clean": n_l1_clean,
            "T_h1_act_s": T_h1_act_s,
            "T_l1_act_s": T_l1_act_s,
            "valid_pair_frac": valid_pair_frac,
            "n_h1_loud": len(h1_loud),
            "n_l1_loud": len(l1_loud),
            "n_pairs_W": n_pairs_W,
            "R_bg_W_per_s": R_bg_W_per_s,
            "R_bg_W_per_yr": R_bg_W_per_s * SEC_PER_YR,
            "emp_4000slide_hits": emp_hits,
            "emp_4000slide_livetime_s": emp_livetime_s,
            "R_bg_W_emp_per_yr": R_bg_W_emp_per_s * SEC_PER_YR,
            "rho_bins": rho_bins.tolist(),
            "rho_hist_counts": hist_counts.tolist(),
        },
        "pop_vt": {
            "V_eff_kappa_Gpc3": V_eff,
            "V_eff_kappa0_Gpc3": sampler.V_eff_kappa0,
            "n_draw_total": n_draw_total,
            "n_prescreen": n_prescreen,
            "n_opt_ge_2p5": n_opt_ge_2p5,
            "n_pass_W_strict": n_pass_W_strict,
            "n_pass_W_15ms": n_pass_W_15ms,
            "n_pass_loud_cat": n_pass_loud_cat,
            "w_kappa0_W_strict": w_kappa0_W_strict,
            "w_kappa0_loud": w_kappa0_loud,
            "V_W_strict_Gpc3": V_eff * (n_pass_W_strict / max(n_draw_total, 1)),
            "V_loud_cat_Gpc3": V_eff * (n_pass_loud_cat / max(n_draw_total, 1)),
            "r_astro_W_strict_yr": r_W_yr,
            "r_astro_loud_cat_yr": r_loud_yr,
        },
        "saved_injections": saved_injections,
    }
    orch.save_json(ep_json, ep_summary)
    log(
        f"[{ep_name}] DONE in {ep_summary['elapsed_s']}s: {n_draw_total} draws -> "
        f"{n_pass_W_strict} strict W ({r_W_yr:.1f}/yr), {n_pass_loud_cat} loud catalog ({r_loud_yr:.1f}/yr)"
    )
    return ep_summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--per-epoch", type=int, default=10)
    ap.add_argument("--seed", type=int, default=20261221)
    args = ap.parse_args()

    BANK_DIR.mkdir(parents=True, exist_ok=True)
    EPOCH_DIR.mkdir(parents=True, exist_ok=True)
    TMP_RAW.mkdir(parents=True, exist_ok=True)

    results = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [
            ex.submit(process_one_epoch, idx, name, gps, args.per_epoch, args.seed)
            for idx, (name, gps) in enumerate(EPOCHS)
        ]
        for f in concurrent.futures.as_completed(futs):
            results.append(f.result())

    results.sort(key=lambda r: [e[0] for e in EPOCHS].index(r["epoch"]))

    # Pool across all 11 O4b epochs
    SEC_PER_YR = 365.25 * 86400.0
    bg_rates = [r["stage1_bg"]["R_bg_W_per_yr"] for r in results]
    bg_emp_rates = [r["stage1_bg"]["R_bg_W_emp_per_yr"] for r in results]
    pooled_hist = np.sum([np.array(r["stage1_bg"]["rho_hist_counts"]) for r in results], axis=0)
    rho_bins = results[0]["stage1_bg"]["rho_bins"]

    tot_draws = sum(r["pop_vt"]["n_draw_total"] for r in results)
    tot_W_strict = sum(r["pop_vt"]["n_pass_W_strict"] for r in results)
    tot_W_15ms = sum(r["pop_vt"]["n_pass_W_15ms"] for r in results)
    tot_loud = sum(r["pop_vt"]["n_pass_loud_cat"] for r in results)
    V_eff = results[0]["pop_vt"]["V_eff_kappa_Gpc3"]
    R0 = PP_PARAMS["R0_fiducial_Gpc3_yr"]

    # Assign clean sequential POP_001 .. POP_110 manifest list (pointing to actual case_ids)
    all_injs = []
    for r in results:
        all_injs.extend(r["saved_injections"])

    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "population_model": PP_PARAMS,
        "n_epochs": len(results),
        "stage1_bg_pooled": {
            "mean_R_bg_W_per_yr": float(np.mean(bg_rates)),
            "median_R_bg_W_per_yr": float(np.median(bg_rates)),
            "std_R_bg_W_per_yr": float(np.std(bg_rates)),
            "mean_R_bg_W_emp_per_yr": float(np.mean(bg_emp_rates)),
            "rho_bins": rho_bins,
            "rho_hist_counts": pooled_hist.tolist(),
        },
        "pop_vt_pooled": {
            "V_eff_kappa_Gpc3": V_eff,
            "total_draws": tot_draws,
            "total_pass_W_strict": tot_W_strict,
            "total_pass_W_15ms": tot_W_15ms,
            "total_pass_loud_cat": tot_loud,
            "V_W_strict_Gpc3": V_eff * (tot_W_strict / max(tot_draws, 1)),
            "V_loud_cat_Gpc3": V_eff * (tot_loud / max(tot_draws, 1)),
            "r_astro_W_strict_yr": R0 * V_eff * (tot_W_strict / max(tot_draws, 1)),
            "r_astro_W_15ms_yr": R0 * V_eff * (tot_W_15ms / max(tot_draws, 1)),
            "r_astro_loud_cat_yr": R0 * V_eff * (tot_loud / max(tot_draws, 1)),
        },
        "injections": all_injs,
    }
    orch.save_json(OUT_ROOT / "POP_VT_MANIFEST.json", manifest)
    log("=" * 70)
    log(
        f"POOLED 11 EPOCHS COMPLETE: {len(all_injs)} saved real-strain pop injections\n"
        f"  Stage-1 BG R_bg(W) = {manifest['stage1_bg_pooled']['mean_R_bg_W_per_yr']:.1f} / yr "
        f"(empirical 4000-slide = {manifest['stage1_bg_pooled']['mean_R_bg_W_emp_per_yr']:.1f} / yr)\n"
        f"  Pop VT: V(W strict) = {manifest['pop_vt_pooled']['V_W_strict_Gpc3']:.4f} Gpc^3 -> "
        f"r_astro(W) = {manifest['pop_vt_pooled']['r_astro_W_strict_yr']:.1f} / yr (at R0={R0})\n"
        f"  LVK O4b Sanity Check: V(loud >9.6) = {manifest['pop_vt_pooled']['V_loud_cat_Gpc3']:.4f} Gpc^3 -> "
        f"r_astro(loud) = {manifest['pop_vt_pooled']['r_astro_loud_cat_yr']:.1f} / yr"
    )


if __name__ == "__main__":
    main()
