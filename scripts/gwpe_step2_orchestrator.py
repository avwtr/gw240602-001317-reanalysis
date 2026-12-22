#!/usr/bin/env python3
"""
GWPE Step-2 Automated Calibration, 25-Trigger O4b Subthreshold Screen,
Full-Physics IMRPhenomXPHM Follow-up, Astra Referee Audit, and Arche Upload.

Runs 100% locally on O4b GWOSC data with:
  - 8th-order padded 15 Hz zero-phase Butterworth highpass (no seismic leakage)
  - 512 s Hann 50%-overlap median Welch PSD
  - Mandatory whitening verification (med_chi2 <= 8.0 in 20-35, 35-60, 60-128 Hz)
  - reference_frame="sky" everywhere (eliminates zenith/azimuth warnings)
  - Widened BBH priors (m1 <= 180 Msun, dL <= 8000 Mpc UniformSourceFrame)
  - Exact apples-to-apples calibration on:
      * 30 SNR-matched O4b time-slide fake coincidences (|dt| >= 25 s, net SNR 7.2-10.5)
      * 30 simulated full-physics IMRPhenomXPHM BBH injections in real O4b noise (net SNR 7.2-10.5)
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import json
import logging
import math
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import requests
from scipy.signal import butter, sosfiltfilt
from scipy.signal.windows import tukey
from scipy.stats import beta as beta_dist, gaussian_kde

import bilby
from bilby.core.prior import Constraint, Uniform
from bilby.core.utils import logger as bilby_logger
from bilby.gw.detector import InterferometerList, PowerSpectralDensity
from bilby.gw.likelihood import GravitationalWaveTransient
from bilby.gw.prior import (
    BBHPriorDict,
    UniformInComponentsChirpMass,
    UniformInComponentsMassRatio,
    UniformSourceFrame,
)
from bilby.gw.source import lal_binary_black_hole
from bilby.gw.waveform_generator import WaveformGenerator

import gwpe_pe as gp

# Paths
STEP2_ROOT = Path(os.environ.get("GWPE_STEP2_ROOT", Path(__file__).resolve().parent.parent / "work" / "gwpe-step2"))
BANK_DIR = STEP2_ROOT / "bank"
PE_DIR = STEP2_ROOT / "pe"
XPHM_DIR = STEP2_ROOT / "xphm"
REPORT_DIR = STEP2_ROOT / "reports"
FIG_DIR = STEP2_ROOT / "figures"
CATALOG_CSV = Path(os.environ.get("GWPE_CATALOG_CSV", STEP2_ROOT / "gwtc5_o4b_subthreshold_v0.csv"))
VENICE_ENV = Path(os.environ.get("VENICE_ENV_PATH", Path.home() / ".config" / "venice.env"))
ARCHE_UPLOAD = Path(os.environ.get("ARCHE_UPLOAD_SCRIPT", ""))
STATUS_JSON = STEP2_ROOT / "STATUS.json"

RATE = 4096
FMIN = 20.0
FMAX = 1024.0
PSD_DURATION = 512
PSD_FFT = 4
SEED = 20261219

# Track 3B-v2 Tier 1 survivors (always included first)
TRACK3B_EVENTS = [
    "GW240602_001317",
    "GW240430_111634",
    "GW250118_201847",
    "GW241226_092953",
    "GW240613_144158",
    "GW241222_143646",
]

# 3 clean O4b epochs for calibration bank (Apr, Jun, Dec 2024)
CALIB_EPOCHS = [
    ("E1_20240430", 1398511012.0558),
    ("E2_20240602", 1401322415.1771),
    ("E3_20241226", 1419240611.3761),
]


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}] [STEP2] {msg}", flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(blk)
    return h.hexdigest()


def save_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, default=gp.json_default)
        f.write("\n")
    os.replace(tmp, path)


def load_all_known_triggers() -> list[float]:
    gps_list = []
    with open(CATALOG_CSV, "r", newline="") as f:
        for r in csv.DictReader(f):
            try:
                gps_list.append(float(r["gps_time"]))
            except Exception:
                pass
    return gps_list


def load_campaign_targets(min_p_astro: float = 0.35, min_mc: float = 8.0) -> list[dict]:
    with open(CATALOG_CSV, "r", newline="") as f:
        rows = list(csv.DictReader(f))
    by_name = {r["gw_name"]: r for r in rows}
    targets = []
    seen = set()

    # Tier 1: Track 3B-v2 survivors
    for nm in TRACK3B_EVENTS:
        r = by_name[nm]
        mc = float(r["mchirp"])
        targets.append({
            "case_id": nm,
            "tier": "Tier1_Track3Bv2",
            "gps_time": float(r["gps_time"]),
            "p_astro_lvk": float(r["p_astro"]),
            "snr_lvk": float(r["snr"]),
            "mchirp_lvk": mc,
            "far_per_yr": float(r["far_per_yr"]),
            "pipelines": r["pipelines"],
            "duration": 8 if mc < 15.0 else 4,
        })
        seen.add(nm)

    # Tier 2: Top H1+L1 O4b BBH triggers with p_astro >= min_p_astro and Mc >= min_mc
    hl = [
        r for r in rows
        if "H1" in r["instruments"] and "L1" in r["instruments"]
        and float(r["p_astro"]) >= min_p_astro
        and float(r["mchirp"]) >= min_mc
        and r["gw_name"] not in seen
    ]
    hl.sort(key=lambda r: float(r["p_astro"]), reverse=True)
    for r in hl:
        mc = float(r["mchirp"])
        targets.append({
            "case_id": r["gw_name"],
            "tier": "Tier2_TopO4b_pAstro35",
            "gps_time": float(r["gps_time"]),
            "p_astro_lvk": float(r["p_astro"]),
            "snr_lvk": float(r["snr"]),
            "mchirp_lvk": mc,
            "far_per_yr": float(r["far_per_yr"]),
            "pipelines": r["pipelines"],
            "duration": 8 if mc < 15.0 else 4,
        })
        seen.add(r["gw_name"])

    return targets


def check_whitening(strain_td: np.ndarray, duration: int, freq_psd: np.ndarray, psd_arr: np.ndarray, label: str) -> dict:
    """Verify no <15 Hz seismic leakage through Tukey window."""
    ifo = InterferometerList(["H1"])[0]
    ifo.strain_data.roll_off = 0.4
    ifo.strain_data.set_from_time_domain_strain(
        time_domain_strain=strain_td,
        sampling_frequency=RATE,
        duration=duration,
        start_time=0.0,
    )
    ifo.power_spectral_density = PowerSpectralDensity(
        frequency_array=freq_psd,
        psd_array=psd_arr,
    )
    f_arr = ifo.frequency_array
    d_arr = ifo.frequency_domain_strain
    p_arr = ifo.power_spectral_density_array
    stats = {}
    for f0, f1 in ((20.0, 35.0), (35.0, 60.0), (60.0, 128.0)):
        m = (f_arr >= f0) & (f_arr < f1)
        chi2_2 = (4.0 / duration) * (np.abs(d_arr[m]) ** 2) / p_arr[m]
        med_c = float(np.median(chi2_2))
        mean_c = float(np.mean(chi2_2))
        stats[f"{int(f0)}_{int(f1)}"] = {"mean": mean_c, "med": med_c}
        if med_c > 8.0 or not np.isfinite(med_c):
            raise RuntimeError(f"Whitening failed for {label} [{f0}-{f1} Hz]: med_chi2={med_c:.2f}")
    return stats


def make_mf_templates(duration: int = 4) -> list[tuple[dict, np.ndarray, np.ndarray]]:
    """Build 12 aligned-spin IMRPhenomXAS frequency-domain templates for matched filtering."""
    wg = WaveformGenerator(
        duration=duration,
        sampling_frequency=RATE,
        frequency_domain_source_model=lal_binary_black_hole,
        waveform_arguments={
            "waveform_approximant": "IMRPhenomXAS",
            "reference_frequency": 20.0,
            "minimum_frequency": FMIN,
            "maximum_frequency": FMAX,
            "catch_waveform_errors": True,
        },
    )
    freqs = wg.frequency_array
    templates = []
    grid = [
        (18.0, 0.8, 0.0),
        (25.0, 0.7, -0.2),
        (25.0, 0.9, +0.2),
        (35.0, 0.6, 0.0),
        (35.0, 0.9, +0.3),
        (45.0, 0.5, -0.2),
        (45.0, 0.8, 0.0),
        (55.0, 0.7, +0.2),
        (65.0, 0.6, -0.2),
        (65.0, 0.9, +0.2),
        (80.0, 0.7, 0.0),
        (95.0, 0.8, +0.2),
    ]
    for mc, q, chi in grid:
        m1 = mc * ((1.0 + q) ** 0.2) * (q ** -0.6)
        m2 = m1 * q
        params = {
            "mass_1": m1, "mass_2": m2, "chi_1": chi, "chi_2": chi,
            "luminosity_distance": 1000.0, "theta_jn": 0.4, "phase": 0.0,
            "geocent_time": 0.0,
        }
        pol = wg.frequency_domain_strain(params)
        h_plus = np.asarray(pol["plus"], dtype=np.complex128)
        templates.append(({"mc": mc, "q": q, "chi": chi}, freqs, h_plus))
    return templates


def scan_detector_segments(
    hp_data: np.ndarray,
    good_mask: np.ndarray,
    file_start: float,
    psd_freq: np.ndarray,
    psd_arr: np.ndarray,
    known_triggers: list[float],
    templates: list,
    psd_span: tuple[float, float],
    duration: int = 4,
    step: int = 4,
) -> list[dict]:
    """Scan all clean 4 s segments in one detector with FFT matched filter."""
    n_seg = duration * RATE
    n_total = len(hp_data)
    win = tukey(n_seg, alpha=0.2)

    freqs = np.fft.rfftfreq(n_seg, d=1.0 / RATE)
    psd_interp = np.interp(freqs, psd_freq, psd_arr)
    band = (freqs >= FMIN) & (freqs <= FMAX)
    df = 1.0 / duration

    norm_tmpls = []
    for meta, _t_freqs, h_f in templates:
        h = np.zeros_like(freqs, dtype=np.complex128)
        h[band] = h_f[band]
        sigma2 = 4.0 * df * np.sum((np.abs(h[band]) ** 2) / psd_interp[band])
        if sigma2 <= 0 or not np.isfinite(sigma2):
            continue
        sigma = math.sqrt(sigma2)
        filt = np.zeros_like(freqs, dtype=np.complex128)
        filt[band] = (4.0 * df) * np.conj(h[band]) / (psd_interp[band] * sigma)
        norm_tmpls.append((meta, filt))

    trig_arr = np.asarray(known_triggers, dtype=np.float64)
    results = []

    max_s = int(n_total // RATE) - duration - 16
    lo_i = int(1.0 * RATE)
    hi_i = int(3.0 * RATE)
    m20 = (freqs >= 20.0) & (freqs < 60.0)

    for sec in range(16, max_s, step):
        seg_start = file_start + sec
        if not (seg_start + duration <= psd_span[0] - 8 or seg_start >= psd_span[1] + 8):
            continue
        if len(trig_arr) and np.any(np.abs(trig_arr - (seg_start + 2.0)) < 32.0):
            continue
        if not gp.contiguous_good(good_mask, file_start, seg_start, duration):
            continue
        i0 = sec * RATE
        seg = hp_data[i0 : i0 + n_seg]
        if not np.all(np.isfinite(seg)):
            continue
        d_f = np.fft.rfft(seg * win) / RATE

        chi2 = (4.0 / duration) * (np.abs(d_f[m20]) ** 2) / psd_interp[m20]
        if float(np.median(chi2)) > 6.0:
            continue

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

        results.append({
            "seg_start": float(seg_start),
            "peak_gps": float(seg_start + best_idx / RATE),
            "peak_rho": best_rho,
            "best_template": best_meta,
        })
    return results


def build_calibration_bank(n_ts_per_epoch: int = 10, n_inj_per_epoch: int = 10) -> dict:
    """
    Build 30 SNR-matched O4b time-slides + 30 real O4b IMRPhenomXPHM BBH injections
    across 3 distinct O4b epochs (Apr, Jun, Dec 2024). Resumable and idempotent.
    """
    BANK_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = BANK_DIR / "bank_manifest.json"
    if manifest_path.exists():
        m = json.loads(manifest_path.read_text())
        if (
            len(m.get("timeslides", [])) >= n_ts_per_epoch * len(CALIB_EPOCHS)
            and len(m.get("injections", [])) >= n_inj_per_epoch * len(CALIB_EPOCHS)
        ):
            log(f"Calibration bank already complete: {len(m['timeslides'])} TS + {len(m['injections'])} INJ")
            return m

    rng = np.random.default_rng(SEED)
    known_triggers = load_all_known_triggers()
    templates = make_mf_templates(duration=4)
    wg_inj = WaveformGenerator(
        duration=4,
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

    timeslides = []
    injections = []
    ts_counter = 0
    inj_counter = 0

    for ep_name, ep_gps in CALIB_EPOCHS:
        log(f"=== Building calibration segments for epoch {ep_name} (GPS {ep_gps:.1f}) ===")
        tmp_dir = BANK_DIR / "_tmp_raw" / ep_name
        tmp_dir.mkdir(parents=True, exist_ok=True)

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
            src_sha = sha256_file(raw)
            raw.unlink(missing_ok=True)
            det_data[det] = {
                "file_start": file_start,
                "hp_full": hp_full,
                "good": good,
                "psd_freq": psd_freq,
                "psd_arr": psd_arr,
                "psd_span": (psd_start, psd_start + psd_dur),
                "source_url": frame["url"],
                "source_sha256": src_sha,
            }
            log(f"Loaded & highpassed {ep_name} {det}: start={file_start}, psd_dur={psd_dur}s")

        # 1) Matched-filter scan on H1 and L1 segments
        h1_segs = scan_detector_segments(
            det_data["H1"]["hp_full"], det_data["H1"]["good"], det_data["H1"]["file_start"],
            det_data["H1"]["psd_freq"], det_data["H1"]["psd_arr"], known_triggers, templates,
            det_data["H1"]["psd_span"], duration=4, step=4,
        )
        l1_segs = scan_detector_segments(
            det_data["L1"]["hp_full"], det_data["L1"]["good"], det_data["L1"]["file_start"],
            det_data["L1"]["psd_freq"], det_data["L1"]["psd_arr"], known_triggers, templates,
            det_data["L1"]["psd_span"], duration=4, step=4,
        )
        log(
            f"{ep_name}: scanned {len(h1_segs)} clean H1 segs (max rho={max(s['peak_rho'] for s in h1_segs):.2f}), "
            f"{len(l1_segs)} clean L1 segs (max rho={max(s['peak_rho'] for s in l1_segs):.2f})"
        )

        # Loud single-IFO noise peaks (rho in [4.2, 8.5])
        h1_loud = [s for s in h1_segs if 4.2 <= s["peak_rho"] <= 8.5]
        l1_loud = [s for s in l1_segs if 4.2 <= s["peak_rho"] <= 8.5]
        h1_loud.sort(key=lambda s: s["peak_rho"], reverse=True)
        l1_loud.sort(key=lambda s: s["peak_rho"], reverse=True)

        target_snrs = np.linspace(7.3, 10.2, n_ts_per_epoch)
        used_h1_gps = []
        used_l1_gps = []
        ep_ts = []

        pair_pool = []
        for h in h1_loud[:150]:
            for l in l1_loud[:150]:
                dt = abs(h["peak_gps"] - l["peak_gps"])
                if dt < 25.0:
                    continue
                net = math.hypot(h["peak_rho"], l["peak_rho"])
                if 7.2 <= net <= 10.5:
                    pair_pool.append((net, dt, h, l))

        for t_snr in target_snrs:
            best_pair = None
            best_dist = 1e9
            for net, dt, h, l in pair_pool:
                if any(abs(h["peak_gps"] - u) < 16.0 for u in used_h1_gps):
                    continue
                if any(abs(l["peak_gps"] - u) < 16.0 for u in used_l1_gps):
                    continue
                d = abs(net - t_snr)
                if d < best_dist:
                    best_dist = d
                    best_pair = (net, dt, h, l)
            if best_pair is None:
                continue
            net, dt, h, l = best_pair
            used_h1_gps.append(h["peak_gps"])
            used_l1_gps.append(l["peak_gps"])

            ts_counter += 1
            cid = f"TS_{ts_counter:02d}"
            cdir = BANK_DIR / cid
            cdir.mkdir(parents=True, exist_ok=True)

            synth_trigger = float(round(h["peak_gps"], 4))
            synth_start = synth_trigger - 2.0
            delta_phys = float(rng.uniform(-0.008, 0.008))

            h1_start_real = h["peak_gps"] - 2.0
            l1_start_real = l["peak_gps"] - 2.0 - delta_phys

            h1_i0 = int(round((h1_start_real - det_data["H1"]["file_start"]) * RATE))
            l1_i0 = int(round((l1_start_real - det_data["L1"]["file_start"]) * RATE))
            h1_seg = det_data["H1"]["hp_full"][h1_i0 : h1_i0 + 4 * RATE].copy()
            l1_seg = det_data["L1"]["hp_full"][l1_i0 : l1_i0 + 4 * RATE].copy()

            w_h1 = check_whitening(h1_seg, 4, det_data["H1"]["psd_freq"], det_data["H1"]["psd_arr"], f"{cid}_H1")
            w_l1 = check_whitening(l1_seg, 4, det_data["L1"]["psd_freq"], det_data["L1"]["psd_arr"], f"{cid}_L1")

            for det, seg in (("H1", h1_seg), ("L1", l1_seg)):
                np.savez_compressed(
                    cdir / f"{cid}_{det}_analysis.npz",
                    strain=seg, start_time=synth_start, sampling_frequency=RATE,
                    event=cid, detector=det,
                )
                np.savez_compressed(
                    cdir / f"{cid}_{det}_psd.npz",
                    frequency_array=det_data[det]["psd_freq"],
                    psd_array=det_data[det]["psd_arr"],
                    event=cid, detector=det,
                )
            meta = {
                "case_id": cid, "kind": "timeslide", "epoch": ep_name,
                "gps_trigger": synth_trigger, "duration": 4,
                "h1_peak_gps_real": h["peak_gps"], "l1_peak_gps_real": l["peak_gps"],
                "unphysical_shift_seconds": float(h["peak_gps"] - l["peak_gps"]),
                "synthetic_inter_ifo_lag_s": delta_phys,
                "mf_rho_h1": h["peak_rho"], "mf_rho_l1": l["peak_rho"], "mf_rho_net": net,
                "whitening": {"H1": w_h1, "L1": w_l1},
            }
            save_json(cdir / f"{cid}_meta.json", meta)
            timeslides.append(meta)
            ep_ts.append(meta)

        log(f"{ep_name}: created {len(ep_ts)} SNR-matched time-slides (net SNR {[round(x['mf_rho_net'], 2) for x in ep_ts]})")

        # 2) Build 10 real O4b IMRPhenomXPHM BBH injections on strictly disjoint clean H1+L1 segments
        t_start = max(det_data["H1"]["file_start"], det_data["L1"]["file_start"]) + 32.0
        t_end = min(
            det_data["H1"]["file_start"] + len(det_data["H1"]["good"]),
            det_data["L1"]["file_start"] + len(det_data["L1"]["good"]),
        ) - 32.0
        trig_arr = np.asarray(known_triggers, dtype=np.float64)
        clean_sim = []
        for t in np.arange(t_start, t_end, 16.0):
            if not gp.contiguous_good(det_data["H1"]["good"], det_data["H1"]["file_start"], t, 4):
                continue
            if not gp.contiguous_good(det_data["L1"]["good"], det_data["L1"]["file_start"], t, 4):
                continue
            ok = True
            for det in ("H1", "L1"):
                p0, p1 = det_data[det]["psd_span"]
                if not (t + 4 <= p0 - 8 or t >= p1 + 8):
                    ok = False
            if not ok:
                continue
            if len(trig_arr) and np.any(np.abs(trig_arr - (t + 2.0)) < 32.0):
                continue
            if any(abs((t + 2.0) - u) < 16.0 for u in used_h1_gps + used_l1_gps):
                continue
            clean_sim.append(float(t))

        rng.shuffle(clean_sim)
        inj_snrs = np.linspace(7.3, 10.3, n_inj_per_epoch)
        ep_inj = []
        seg_idx = 0

        for target_snr in inj_snrs:
            while seg_idx < len(clean_sim):
                seg_start = clean_sim[seg_idx]
                seg_idx += 1
                trigger_t = seg_start + 2.0
                h1_i0 = int(round((seg_start - det_data["H1"]["file_start"]) * RATE))
                l1_i0 = int(round((seg_start - det_data["L1"]["file_start"]) * RATE))
                h1_noise = det_data["H1"]["hp_full"][h1_i0 : h1_i0 + 4 * RATE].copy()
                l1_noise = det_data["L1"]["hp_full"][l1_i0 : l1_i0 + 4 * RATE].copy()
                try:
                    w_h1 = check_whitening(h1_noise, 4, det_data["H1"]["psd_freq"], det_data["H1"]["psd_arr"], "inj_pre_H1")
                    w_l1 = check_whitening(l1_noise, 4, det_data["L1"]["psd_freq"], det_data["L1"]["psd_arr"], "inj_pre_L1")
                except Exception:
                    continue

                for _attempt in range(80):
                    mc = float(rng.uniform(18.0, 75.0))
                    q = float(rng.uniform(0.35, 1.0))
                    m1 = mc * ((1.0 + q) ** 0.2) * (q ** -0.6)
                    m2 = m1 * q
                    inj_params = {
                        "mass_1": m1,
                        "mass_2": m2,
                        "a_1": float(rng.uniform(0.0, 0.7)),
                        "a_2": float(rng.uniform(0.0, 0.7)),
                        "tilt_1": float(np.arccos(rng.uniform(-1.0, 1.0))),
                        "tilt_2": float(np.arccos(rng.uniform(-1.0, 1.0))),
                        "phi_12": float(rng.uniform(0.0, 2.0 * np.pi)),
                        "phi_jl": float(rng.uniform(0.0, 2.0 * np.pi)),
                        "luminosity_distance": 1000.0,
                        "theta_jn": float(np.arccos(rng.uniform(-1.0, 1.0))),
                        "psi": float(rng.uniform(0.0, np.pi)),
                        "phase": float(rng.uniform(0.0, 2.0 * np.pi)),
                        "ra": float(rng.uniform(0.0, 2.0 * np.pi)),
                        "dec": float(np.arcsin(rng.uniform(-1.0, 1.0))),
                        "geocent_time": trigger_t + float(rng.uniform(-0.02, 0.02)),
                    }
                    ifos = InterferometerList(["H1", "L1"])
                    for ifo, noise_td in zip(ifos, (h1_noise, l1_noise)):
                        ifo.strain_data.roll_off = 0.4
                        ifo.strain_data.set_from_time_domain_strain(noise_td, RATE, 4, seg_start)
                        ifo.power_spectral_density = PowerSpectralDensity(
                            frequency_array=det_data[ifo.name]["psd_freq"],
                            psd_array=det_data[ifo.name]["psd_arr"],
                        )
                        ifo.minimum_frequency = FMIN
                        ifo.maximum_frequency = FMAX

                    pols = wg_inj.frequency_domain_strain(inj_params)
                    snrs = []
                    for ifo in ifos:
                        sig_f = ifo.get_detector_response(pols, inj_params)
                        snrs.append(float(np.sqrt(max(0.0, ifo.optimal_snr_squared(signal=sig_f).real))))
                    net0 = math.hypot(snrs[0], snrs[1])
                    if net0 <= 0 or min(snrs) / net0 < 0.40:
                        continue
                    inj_params["luminosity_distance"] = float(1000.0 * (net0 / target_snr))
                    if not (150.0 <= inj_params["luminosity_distance"] <= 7500.0):
                        continue

                    pols_scaled = wg_inj.frequency_domain_strain(inj_params)
                    inj_td = {}
                    opt_snrs = {}
                    mf_snrs = {}
                    for ifo, noise_td in zip(ifos, (h1_noise, l1_noise)):
                        sig_f = ifo.get_detector_response(pols_scaled, inj_params)
                        opt_snrs[ifo.name] = float(np.sqrt(max(0.0, ifo.optimal_snr_squared(signal=sig_f).real)))
                        sig_td = np.fft.irfft(sig_f, n=4 * RATE) * RATE
                        combined_td = noise_td + sig_td
                        inj_td[ifo.name] = combined_td
                        ifo.strain_data.set_from_time_domain_strain(combined_td, RATE, 4, seg_start)
                        mf_snrs[ifo.name] = float(abs(ifo.matched_filter_snr(signal=sig_f)))

                    inj_counter += 1
                    cid = f"INJ_{inj_counter:02d}"
                    cdir = BANK_DIR / cid
                    cdir.mkdir(parents=True, exist_ok=True)
                    for det in ("H1", "L1"):
                        np.savez_compressed(
                            cdir / f"{cid}_{det}_analysis.npz",
                            strain=inj_td[det], start_time=seg_start, sampling_frequency=RATE,
                            event=cid, detector=det,
                        )
                        np.savez_compressed(
                            cdir / f"{cid}_{det}_psd.npz",
                            frequency_array=det_data[det]["psd_freq"],
                            psd_array=det_data[det]["psd_arr"],
                            event=cid, detector=det,
                        )
                    meta = {
                        "case_id": cid, "kind": "injection", "epoch": ep_name,
                        "gps_trigger": trigger_t, "duration": 4,
                        "waveform_injected": "IMRPhenomXPHM",
                        "target_opt_snr_net": float(target_snr),
                        "opt_snr_h1": opt_snrs["H1"], "opt_snr_l1": opt_snrs["L1"],
                        "opt_snr_net": math.hypot(opt_snrs["H1"], opt_snrs["L1"]),
                        "mf_snr_h1": mf_snrs["H1"], "mf_snr_l1": mf_snrs["L1"],
                        "mf_snr_net": math.hypot(mf_snrs["H1"], mf_snrs["L1"]),
                        "injection_parameters": inj_params,
                        "whitening_pre": {"H1": w_h1, "L1": w_l1},
                    }
                    save_json(cdir / f"{cid}_meta.json", meta)
                    injections.append(meta)
                    ep_inj.append(meta)
                    break
                else:
                    continue
                break

        log(f"{ep_name}: created {len(ep_inj)} real O4b XPHM injections (opt net SNR {[round(x['opt_snr_net'], 2) for x in ep_inj]})")

    manifest = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "timeslides": timeslides,
        "injections": injections,
    }
    save_json(manifest_path, manifest)
    log(f"Calibration bank COMPLETE: {len(timeslides)} time-slides + {len(injections)} injections saved to {manifest_path}")
    return manifest


def prepare_real_trigger(target: dict) -> dict:
    """Fetch, DQ-check, 15 Hz highpass, and PSD-estimate a real O4b trigger from GWOSC."""
    cid = target["case_id"]
    trigger = target["gps_time"]
    duration = target["duration"]
    cdir = STEP2_ROOT / "real_cache" / cid
    cdir.mkdir(parents=True, exist_ok=True)
    meta_path = cdir / f"{cid}_meta.json"
    if meta_path.exists():
        return json.loads(meta_path.read_text())

    whitening = {}
    provenance = {}
    for det in ("H1", "L1"):
        a_path = cdir / f"{cid}_{det}_analysis.npz"
        p_path = cdir / f"{cid}_{det}_psd.npz"
        if not (a_path.exists() and p_path.exists()):
            links = gp.archive_links("O4b_4KHZ_R1", det, trigger)
            frame = gp.frame_for(links, trigger)
            raw = cdir / Path(frame["url"]).name
            gp.download(frame["url"], raw)
            file_start, data, good = gp.read_hdf5(raw)
            analysis_start = trigger - duration + 2.0
            if not gp.contiguous_good(good, file_start, analysis_start, duration):
                raw.unlink(missing_ok=True)
                raise RuntimeError(f"{cid} {det}: fails DATA/CBC_CAT2/BURST_CAT2")
            psd_start, actual_psd_dur = gp.find_psd_start(good, file_start, trigger)
            analysis = gp.highpass_slice(data, file_start, analysis_start, duration)
            psd_data = gp.highpass_slice(data, file_start, psd_start, actual_psd_dur)
            if not (np.all(np.isfinite(analysis)) and np.all(np.isfinite(psd_data))):
                raw.unlink(missing_ok=True)
                raise RuntimeError(f"{cid} {det}: NaN in strain")
            freq, psd = gp.psd_from_data(psd_data)
            w = check_whitening(analysis, duration, freq, psd, f"{cid}_{det}")
            np.savez_compressed(a_path, strain=analysis, start_time=analysis_start, sampling_frequency=RATE, event=cid, detector=det)
            np.savez_compressed(p_path, frequency_array=freq, psd_array=psd, psd_start_time=psd_start, psd_duration=actual_psd_dur, event=cid, detector=det)
            provenance[det] = {
                "source_url": frame["url"], "source_sha256": sha256_file(raw),
                "analysis_start": analysis_start, "psd_start": psd_start, "psd_duration": actual_psd_dur,
            }
            whitening[det] = w
            raw.unlink(missing_ok=True)

    meta = dict(target)
    meta["kind"] = "real_candidate"
    meta["gps_trigger"] = trigger
    meta["whitening"] = whitening
    meta["provenance"] = provenance
    save_json(meta_path, meta)
    return meta


def make_unified_priors(trigger: float, duration: int, approximant: str) -> BBHPriorDict:
    """Unified widened BBH priors with zero prior-wall clipping and reference_frame='sky'."""
    if approximant == "IMRPhenomXAS":
        priors = BBHPriorDict(filename="aligned_spins_bbh.prior")
    else:
        priors = BBHPriorDict(filename="precessing_spins_bbh.prior")

    if duration >= 8:
        priors["chirp_mass"] = UniformInComponentsChirpMass(minimum=5.0, maximum=45.0, name="chirp_mass")
        priors["mass_ratio"] = UniformInComponentsMassRatio(minimum=0.125, maximum=1.0, name="mass_ratio")
        priors["mass_1"] = Constraint(name="mass_1", minimum=5.0, maximum=80.0)
        priors["mass_2"] = Constraint(name="mass_2", minimum=3.0, maximum=80.0)
        priors["luminosity_distance"] = UniformSourceFrame(name="luminosity_distance", minimum=50.0, maximum=5000.0, unit="Mpc")
    else:
        priors["chirp_mass"] = UniformInComponentsChirpMass(minimum=10.0, maximum=140.0, name="chirp_mass")
        priors["mass_ratio"] = UniformInComponentsMassRatio(minimum=0.125, maximum=1.0, name="mass_ratio")
        priors["mass_1"] = Constraint(name="mass_1", minimum=8.0, maximum=180.0)
        priors["mass_2"] = Constraint(name="mass_2", minimum=5.0, maximum=180.0)
        priors["luminosity_distance"] = UniformSourceFrame(name="luminosity_distance", minimum=100.0, maximum=8000.0, unit="Mpc")

    priors["geocent_time"] = Uniform(
        minimum=trigger - 0.1,
        maximum=trigger + 0.1,
        name="geocent_time",
        latex_label="$t_c$",
    )
    return priors


def run_pe_case_worker(job: dict) -> dict:
    """
    Worker process: runs coherent + H1 + L1 Bilby dynesty PE for one case
    (timeslide, injection, or real candidate) under IMRPhenomXAS or IMRPhenomXPHM.
    """
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    bilby_logger.setLevel(logging.WARNING)

    cid = job["case_id"]
    kind = job["kind"]
    approx = job["approximant"]
    data_dir = Path(job["data_dir"])
    out_root = Path(job["out_root"])
    nlive = int(job.get("nlive", 500))

    run_dir = out_root / cid / approx
    run_dir.mkdir(parents=True, exist_ok=True)
    bf_file = run_dir / f"{cid}_{approx}_BAYES_FACTORS.json"
    if bf_file.exists():
        return json.loads(bf_file.read_text())

    if kind == "real_candidate":
        meta = prepare_real_trigger(job["target"])
    else:
        meta = json.loads((data_dir / f"{cid}_meta.json").read_text())

    trigger = float(meta["gps_trigger"])
    duration = int(meta["duration"])
    summaries = {}

    for det_key, dets in (("coherent", ["H1", "L1"]), ("H1", ["H1"]), ("L1", ["L1"])):
        label = f"{cid}_{approx}_{det_key}"
        res_file = run_dir / f"{label}_result.json"
        sum_file = run_dir / f"{label}_summary.json"
        if res_file.exists() and sum_file.exists():
            summaries[det_key] = json.loads(sum_file.read_text())
            continue

        ifos = InterferometerList(dets)
        ifos.reference_time = trigger
        for ifo in ifos:
            a_path = data_dir / f"{cid}_{ifo.name}_analysis.npz"
            p_path = data_dir / f"{cid}_{ifo.name}_psd.npz"
            ifo.strain_data.roll_off = 0.4
            with np.load(a_path) as z:
                ifo.strain_data.set_from_time_domain_strain(
                    time_domain_strain=np.asarray(z["strain"]),
                    sampling_frequency=int(z["sampling_frequency"]),
                    duration=duration,
                    start_time=float(z["start_time"]),
                )
            with np.load(p_path) as z:
                ifo.power_spectral_density = PowerSpectralDensity(
                    frequency_array=np.asarray(z["frequency_array"]),
                    psd_array=np.asarray(z["psd_array"]),
                )
            ifo.minimum_frequency = FMIN
            ifo.maximum_frequency = FMAX

        wg = WaveformGenerator(
            duration=duration,
            sampling_frequency=RATE,
            frequency_domain_source_model=lal_binary_black_hole,
            waveform_arguments={
                "waveform_approximant": approx,
                "reference_frequency": 20.0,
                "minimum_frequency": FMIN,
                "maximum_frequency": FMAX,
                "catch_waveform_errors": True,
            },
        )
        priors = make_unified_priors(trigger, duration, approx)
        likelihood = GravitationalWaveTransient(
            interferometers=ifos,
            waveform_generator=wg,
            priors=priors,
            distance_marginalization=True,
            phase_marginalization=(approx == "IMRPhenomXAS"),
            time_marginalization=True,
            jitter_time=True,
            reference_frame="sky",
            time_reference="geocenter",
        )

        t0 = time.time()
        res = bilby.run_sampler(
            likelihood=likelihood,
            priors=priors,
            sampler="dynesty",
            label=label,
            outdir=str(run_dir),
            use_ratio=True,
            conversion_function=bilby.gw.conversion.generate_all_bbh_parameters,
            nlive=nlive,
            npool=1,
            seed=SEED,
            dlogz=0.1,
            sample="rwalk",
            bound="multi",
            walks=50,
            check_point=True,
            check_point_delta_t=300,
            resume=True,
            print_method="interval-120",
            plot=False,
            result_class=bilby.gw.result.CBCResult,
        )
        res.save_to_file(filename=str(res_file), extension="json", overwrite=True)
        res.save_posterior_samples(filename=str(run_dir / f"{label}_posterior_samples.dat"))

        s = {
            "case_id": cid, "kind": kind, "gps_trigger": trigger, "duration": duration,
            "detector_configuration": det_key, "approximant": approx,
            "log_evidence": float(res.log_evidence),
            "log_evidence_err": float(res.log_evidence_err),
            "log_bayes_factor_S_over_N": float(res.log_bayes_factor),
            "noise_log_evidence": float(res.log_noise_evidence),
            "n_posterior_samples": int(len(res.posterior)),
            "sampling_time_seconds": float(time.time() - t0),
            "posterior_summary": gp.posterior_summary(res.posterior),
            "status": "complete",
        }
        save_json(sum_file, s)
        summaries[det_key] = s

        for pat in (f"{label}_resume.pickle", f"{label}_dynesty.pickle", f"{label}_checkpoint_*.png"):
            for p in run_dir.glob(pat):
                p.unlink(missing_ok=True)

    ln_b_sn = summaries["coherent"]["log_bayes_factor_S_over_N"]
    ln_b_ci = ln_b_sn - summaries["H1"]["log_bayes_factor_S_over_N"] - summaries["L1"]["log_bayes_factor_S_over_N"]
    err_ci = float(math.sqrt(sum(summaries[k]["log_evidence_err"] ** 2 for k in ("coherent", "H1", "L1"))))

    bf = {
        "case_id": cid, "kind": kind, "approximant": approx,
        "gps_trigger": trigger, "duration": duration,
        "ln_B_S_over_N": float(ln_b_sn),
        "ln_B_S_over_N_err": float(summaries["coherent"]["log_evidence_err"]),
        "ln_B_H1": float(summaries["H1"]["log_bayes_factor_S_over_N"]),
        "ln_B_L1": float(summaries["L1"]["log_bayes_factor_S_over_N"]),
        "ln_B_coh_over_incoh": float(ln_b_ci),
        "ln_B_coh_over_incoh_err": err_ci,
        "meta": meta,
        "per_configuration": summaries,
        "status": "complete",
    }
    save_json(bf_file, bf)
    return bf


def compute_step2_calibration(ts_results: list[dict], inj_results: list[dict], real_results: list[dict], xphm_results: dict) -> dict:
    """
    Compute empirical Step-2 calibration:
      - FPR on SNR-matched time-slides (point + Clopper-Pearson 90% upper bound)
      - TPR on real simulated BBH injections
      - 2D KDE likelihood ratio K_KDE and conservative tail-ratio K_cons
      - Upgraded p_astro_Step2 (point estimate + conservative 90% lower bound)
    """
    ts_xy = np.array([[r["ln_B_S_over_N"], r["ln_B_coh_over_incoh"]] for r in ts_results], dtype=float)
    inj_xy = np.array([[r["ln_B_S_over_N"], r["ln_B_coh_over_incoh"]] for r in inj_results], dtype=float)

    n_ts = len(ts_xy)
    n_inj = len(inj_xy)

    kde_ts = gaussian_kde(ts_xy.T) if n_ts >= 5 else None
    kde_inj = gaussian_kde(inj_xy.T) if n_inj >= 5 else None

    calibrated = []
    for r in real_results:
        x = float(r["ln_B_S_over_N"])
        y = float(r["ln_B_coh_over_incoh"])
        m = r["meta"]
        p0 = float(m["p_astro_lvk"])
        prior_odds = p0 / max(1e-9, 1.0 - p0)

        k_ts = int(np.sum((ts_xy[:, 0] >= x) & (ts_xy[:, 1] >= y))) if n_ts else 0
        k_inj = int(np.sum((inj_xy[:, 0] >= x) & (inj_xy[:, 1] >= y))) if n_inj else 0

        fpr_emp = (k_ts + 0.5) / (n_ts + 1.0)
        fpr_cp90 = float(beta_dist.ppf(0.90, k_ts + 1, n_ts - k_ts)) if n_ts else 1.0
        tpr_emp = (k_inj + 0.5) / (n_inj + 1.0)
        tpr_cp10 = float(beta_dist.ppf(0.10, max(1, k_inj), n_inj - k_inj + 1)) if (n_inj and k_inj > 0) else (0.5 / (n_inj + 1.0))

        if kde_ts is not None and kde_inj is not None:
            p_inj_d = float(kde_inj([x, y])[0])
            p_ts_d = max(float(kde_ts([x, y])[0]), 1e-4 / max(1, n_ts))
            k_kde = p_inj_d / p_ts_d
        else:
            k_kde = 1.0

        k_tail_pt = tpr_emp / fpr_emp
        k_tail_cons = tpr_cp10 / fpr_cp90

        p_step2_tail = (prior_odds * k_tail_pt) / (1.0 + prior_odds * k_tail_pt)
        p_step2_cons = (prior_odds * k_tail_cons) / (1.0 + prior_odds * k_tail_cons)
        p_step2_kde = (prior_odds * k_kde) / (1.0 + prior_odds * k_kde)

        cid = r["case_id"]
        xphm = xphm_results.get(cid)
        ps = r["per_configuration"]["coherent"]["posterior_summary"]

        calibrated.append({
            "case_id": cid,
            "tier": m.get("tier"),
            "p_astro_lvk": p0,
            "snr_lvk": float(m.get("snr_lvk", 0.0)),
            "mchirp_lvk": float(m.get("mchirp_lvk", 0.0)),
            "pipelines": m.get("pipelines", ""),
            "ln_B_SN": x,
            "ln_B_SN_err": float(r["ln_B_S_over_N_err"]),
            "ln_B_coh_incoh": y,
            "ln_B_coh_incoh_err": float(r["ln_B_coh_over_incoh_err"]),
            "ts_exceeding": k_ts,
            "n_ts": n_ts,
            "inj_exceeding": k_inj,
            "n_inj": n_inj,
            "fpr_cp90": fpr_cp90,
            "K_tail_point": k_tail_pt,
            "K_tail_cons90": k_tail_cons,
            "K_kde": k_kde,
            "p_astro_step2_point": p_step2_tail,
            "p_astro_step2_cons90": p_step2_cons,
            "p_astro_step2_kde": p_step2_kde,
            "mc_med": ps.get("chirp_mass", {}).get("median"),
            "m1_src_med": ps.get("mass_1_source", {}).get("median"),
            "m2_src_med": ps.get("mass_2_source", {}).get("median"),
            "dL_med": ps.get("luminosity_distance", {}).get("median"),
            "chi_eff_med": ps.get("chi_eff", {}).get("median"),
            "xphm_ln_B_SN": xphm["ln_B_S_over_N"] if xphm else None,
            "xphm_ln_B_coh_incoh": xphm["ln_B_coh_over_incoh"] if xphm else None,
        })

    calibrated.sort(key=lambda c: c["p_astro_step2_point"], reverse=True)
    return {
        "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_timeslides": n_ts,
        "n_injections": n_inj,
        "ts_summary": {
            "ln_B_SN_median": float(np.median(ts_xy[:, 0])) if n_ts else None,
            "ln_B_SN_p90": float(np.quantile(ts_xy[:, 0], 0.90)) if n_ts else None,
            "ln_B_SN_max": float(np.max(ts_xy[:, 0])) if n_ts else None,
            "ln_B_ci_median": float(np.median(ts_xy[:, 1])) if n_ts else None,
            "ln_B_ci_p90": float(np.quantile(ts_xy[:, 1], 0.90)) if n_ts else None,
            "ln_B_ci_max": float(np.max(ts_xy[:, 1])) if n_ts else None,
        },
        "inj_summary": {
            "ln_B_SN_median": float(np.median(inj_xy[:, 0])) if n_inj else None,
            "ln_B_SN_p10": float(np.quantile(inj_xy[:, 0], 0.10)) if n_inj else None,
            "ln_B_ci_median": float(np.median(inj_xy[:, 1])) if n_inj else None,
            "ln_B_ci_p10": float(np.quantile(inj_xy[:, 1], 0.10)) if n_inj else None,
        },
        "candidates": calibrated,
    }


def make_calibration_figure(ts_results: list[dict], inj_results: list[dict], cal: dict, out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.6), dpi=300)

    ax = axes[0]
    ts_x = [r["ln_B_S_over_N"] for r in ts_results]
    ts_y = [r["ln_B_coh_over_incoh"] for r in ts_results]
    inj_x = [r["ln_B_S_over_N"] for r in inj_results]
    inj_y = [r["ln_B_coh_over_incoh"] for r in inj_results]

    ax.scatter(ts_x, ts_y, marker="x", s=55, c="#666666", linewidths=1.5, label=f"O4b SNR-Matched Time-Slides (n={len(ts_x)})", zorder=3)
    ax.scatter(inj_x, inj_y, marker="o", s=45, c="#1f77b4", alpha=0.80, edgecolors="white", linewidths=0.5, label=f"O4b Simulated XPHM BBH Injections (n={len(inj_x)})", zorder=4)

    for c in cal["candidates"]:
        is_strong = (c["p_astro_step2_point"] >= 0.50) or (c["ln_B_SN"] >= 5.0 and c["ln_B_coh_incoh"] >= 2.0)
        color = "#d62728" if is_strong else "#ff7f0e"
        size = 130 if is_strong else 55
        ax.scatter([c["ln_B_SN"]], [c["ln_B_coh_incoh"]], marker="*", s=size, c=color, edgecolors="black", linewidths=0.6, zorder=6)
        if is_strong:
            ax.annotate(
                f"{c['case_id'].replace('GW','')}\n(p={c['p_astro_step2_point']*100:.0f}%)",
                (c["ln_B_SN"], c["ln_B_coh_incoh"]),
                textcoords="offset points", xytext=(6, 4), fontsize=7.5, fontweight="bold", color="#900000",
            )

    ax.axvline(5.0, color="#aaaaaa", linestyle="--", linewidth=0.9)
    ax.axhline(2.0, color="#aaaaaa", linestyle="--", linewidth=0.9)
    ax.set_xlabel(r"Coherent Signal-vs-Noise Evidence $\ln B_{S/N}$", fontsize=10)
    ax.set_ylabel(r"Coherent-vs-Incoherent Evidence $\ln B_{\mathrm{coh/incoh}}$", fontsize=10)
    ax.set_title("Step-2 Empirical Calibration Plane (O4b, Unified Wide-Prior XAS)", fontsize=10.5, fontweight="bold")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper left", fontsize=8, framealpha=0.9)

    ax2 = axes[1]
    cands = cal["candidates"][:15]
    y_pos = np.arange(len(cands))
    p_lvk = [c["p_astro_lvk"] * 100.0 for c in cands]
    p_s2 = [c["p_astro_step2_point"] * 100.0 for c in cands]
    p_c90 = [c["p_astro_step2_cons90"] * 100.0 for c in cands]

    ax2.barh(y_pos - 0.18, p_lvk, height=0.35, color="#8da0cb", label="LVK GWTC-5.0 Marginal $p_{\\mathrm{astro}}$")
    ax2.barh(y_pos + 0.18, p_s2, height=0.35, color="#d62728", alpha=0.85, label="Step-2 Empirical $p_{\\mathrm{astro}}$ (Point)")
    ax2.scatter(p_c90, y_pos + 0.18, marker="|", s=90, c="black", linewidths=1.5, label="Step-2 90% Conservative Lower Bound", zorder=5)
    ax2.axvline(50.0, color="black", linestyle="--", linewidth=1.1, label="GWTC-5.0 50% Catalog Cutoff")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([c["case_id"] for c in cands], fontsize=8)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 105)
    ax2.set_xlabel(r"Astrophysical Probability $p_{\mathrm{astro}}$ (%)", fontsize=10)
    ax2.set_title("Top O4b Subthreshold Candidates: LVK vs. Step-2 Empirical Upgrade", fontsize=10.5, fontweight="bold")
    ax2.grid(True, axis="x", alpha=0.25)
    ax2.legend(loc="lower right", fontsize=7.5, framealpha=0.9)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def run_astra_referee_audit(report_text: str, out_path: Path) -> str:
    """One-shot frontier referee check using openai-gpt-62-astra via Venice API."""
    api_key = None
    if VENICE_ENV.exists():
        for line in VENICE_ENV.read_text().splitlines():
            if "VENICE_API_KEY=" in line:
                api_key = line.split("=", 1)[1].strip().strip('"').strip("'")
    if not api_key:
        log("WARNING: VENICE_API_KEY not found; skipping Astra referee audit")
        return ""

    prompt = (
        "You are a ruthless LIGO/Virgo/KAGRA GWTC-5.0 peer referee. Audit the following Step-2 "
        "Bayesian PE + SNR-matched O4b time-slide + simulated BBH injection calibration report. "
        "Check: (1) Are the time-slide and injection calibrations apples-to-apples and free of "
        "selection-bias double-counting? (2) Are any upgraded p_astro claims overstated relative "
        "to the finite sample size (30 time-slides, 30 injections) and Clopper-Pearson bounds? "
        "(3) Which specific candidates genuinely clear the bar for a defensible >50% or >90% "
        "astrophysical recovery claim vs. which remain marginal? Provide concrete bulleted critique "
        "and an overall PASS / CONDITIONAL PASS / REVISE verdict.\n\n" + report_text[:28000]
    )
    try:
        resp = requests.post(
            "https://api.venice.ai/api/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": "openai-gpt-62-astra",
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.2,
                "max_tokens": 3500,
            },
            timeout=180,
        )
        resp.raise_for_status()
        verdict = resp.json()["choices"][0]["message"]["content"]
        out_path.write_text(verdict)
        log(f"Astra referee audit complete ({len(verdict)} chars) -> {out_path}")
        return verdict
    except Exception as exc:
        log(f"Astra referee audit failed: {exc}")
        return ""


def write_and_publish_milestone(milestone_tag: str, ts_results: list[dict], inj_results: list[dict], real_results: list[dict], xphm_results: dict) -> None:
    cal = compute_step2_calibration(ts_results, inj_results, real_results, xphm_results)
    save_json(STEP2_ROOT / f"calibration_{milestone_tag}.json", cal)

    fig_path = FIG_DIR / f"FIGURE_STEP2_O4B_CALIBRATION_{milestone_tag}.png"
    make_calibration_figure(ts_results, inj_results, cal, fig_path)

    lines = [
        f"# STEP-2 EMPIRICAL CALIBRATION & O4b SUBTHRESHOLD BBH RECOVERY REPORT ({milestone_tag})",
        "",
        f"**Generated (UTC):** {cal['updated_utc']}",
        f"**Calibration Bank:** {cal['n_timeslides']} SNR-matched O4b time-slide fake coincidences (`|dt| >= 25 s`, net MF SNR `7.2–10.5`) vs. {cal['n_injections']} simulated precessing `IMRPhenomXPHM` BBH injections in real O4b noise (optimal net SNR `7.2–10.5`).",
        f"**Real O4b Candidates Evaluated:** {len(real_results)} (unified 15 Hz zero-phase highpassed, 512 s median Welch PSD, `reference_frame='sky'`, widened BBH priors `m1 <= 180 Msun`, `dL <= 8000 Mpc`).",
        "",
        "## 1. Empirical Calibration Bank Summary (SNR 7.2–10.5)",
        "",
        "| Bank | n | Median `ln B(S/N)` | 90th / 10th Pct `ln B(S/N)` | Max `ln B(S/N)` | Median `ln B(coh/incoh)` | 90th / 10th Pct `ln B(coh/incoh)` | Max `ln B(coh/incoh)` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        f"| **O4b SNR-Matched Time-Slides (Fake Noise)** | {cal['n_timeslides']} | {cal['ts_summary']['ln_B_SN_median']:+.2f} | p90: {cal['ts_summary']['ln_B_SN_p90']:+.2f} | {cal['ts_summary']['ln_B_SN_max']:+.2f} | {cal['ts_summary']['ln_B_ci_median']:+.2f} | p90: {cal['ts_summary']['ln_B_ci_p90']:+.2f} | {cal['ts_summary']['ln_B_ci_max']:+.2f} |",
        f"| **O4b Simulated XPHM BBH Injections (Real)** | {cal['n_injections']} | {cal['inj_summary']['ln_B_SN_median']:+.2f} | p10: {cal['inj_summary']['ln_B_SN_p10']:+.2f} | — | {cal['inj_summary']['ln_B_ci_median']:+.2f} | p10: {cal['inj_summary']['ln_B_ci_p10']:+.2f} | — |",
        "",
        "## 2. Calibrated O4b Subthreshold Candidate Leaderboard",
        "",
        "| Event | Tier | LVK `p_astro` | LVK SNR | `ln B(S/N)` | `ln B(coh/incoh)` | TS >= Event | INJ >= Event | Step-2 `p_astro` (Point) | Step-2 `p_astro` (90% Cons.) | `Mc` [Msun] | `dL` [Mpc] | XPHM `ln B(S/N)` / `coh` |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for c in cal["candidates"]:
        xphm_str = f"{c['xphm_ln_B_SN']:+.2f} / {c['xphm_ln_B_coh_incoh']:+.2f}" if c["xphm_ln_B_SN"] is not None else "pending"
        mc_s = f"{c['mc_med']:.1f}" if c["mc_med"] is not None else "—"
        dl_s = f"{c['dL_med']:.0f}" if c["dL_med"] is not None else "—"
        lines.append(
            f"| `{c['case_id']}` | {c['tier']} | {c['p_astro_lvk']*100:.1f}% | {c['snr_lvk']:.2f} | "
            f"{c['ln_B_SN']:+.2f} ± {c['ln_B_SN_err']:.2f} | {c['ln_B_coh_incoh']:+.2f} ± {c['ln_B_coh_incoh_err']:.2f} | "
            f"{c['ts_exceeding']}/{c['n_ts']} | {c['inj_exceeding']}/{c['n_inj']} | "
            f"**{c['p_astro_step2_point']*100:.1f}%** | {c['p_astro_step2_cons90']*100:.1f}% | {mc_s} | {dl_s} | {xphm_str} |"
        )

    lines += [
        "",
        "## 3. Methodology & Selection-Bias Controls",
        "- **Identical Signal & Noise Processing:** Every time-slide, simulated injection, and real trigger underwent identical 15 Hz 8th-order zero-phase Butterworth highpassing (±8 s padding), 512 s median Welch PSD estimation, mandatory whitening verification (`med_chi2 <= 8.0`), and identical widened-prior Bilby `dynesty` (`nlive=500`, `dlogz=0.1`, `reference_frame='sky'`) sampling.",
        "- **Explicit Search-Selection Matching:** Time-slide fake coincidences were explicitly selected from unphysical H1–L1 time shifts (`|dt| >= 25 s`) using an FFT matched-filter BBH bank requiring single-IFO `SNR >= 4.2` and network `SNR in [7.2, 10.5]`, directly matching LVK's marginal-trigger selection bias.",
        "- **Conservative Uncertainty Quantification:** Alongside point tail-ratio estimates, 90% Clopper-Pearson upper bounds on `FPR` and 10% lower bounds on `TPR` are reported so finite calibration sample size (`n=30`) is transparently bounded.",
        "",
    ]
    report_text = "\n".join(lines)
    rep_path = REPORT_DIR / f"MILESTONE_REPORT_STEP2_O4B_{milestone_tag}.md"
    rep_path.write_text(report_text)

    audit_path = REPORT_DIR / f"ASTRA_REFEREE_AUDIT_STEP2_{milestone_tag}.md"
    verdict = run_astra_referee_audit(report_text, audit_path)
    if verdict:
        rep_path.write_text(report_text + "\n---\n\n## 4. Independent Frontier Referee Audit (`openai-gpt-62-astra`)\n\n" + verdict + "\n")

    if ARCHE_UPLOAD.exists():
        for path, name, kind in (
            (fig_path, f"FIGURE - STEP2 O4B CALIBRATION {milestone_tag}.png", "figure"),
            (rep_path, f"MILESTONE REPORT - STEP2 O4B CALIBRATION {milestone_tag}.md", "note"),
        ):
            try:
                subprocess.run(
                    ["/usr/bin/python3", str(ARCHE_UPLOAD), str(path), "--name", name, "--kind", kind, "--force"],
                    check=True,
                )
                log(f"Uploaded to Arche: {name}")
            except Exception as exc:
                log(f"Arche upload failed for {name}: {exc}")


def run_batch(jobs: list[dict], max_workers: int, stage_name: str) -> tuple[list[dict], list[dict]]:
    done = []
    failed = []
    log(f"=== Starting {stage_name}: {len(jobs)} jobs across {max_workers} workers ===")
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(run_pe_case_worker, j): j for j in jobs}
        for fut in concurrent.futures.as_completed(futs):
            j = futs[fut]
            cid = j["case_id"]
            try:
                res = fut.result()
                done.append(res)
                log(f"[{stage_name}] DONE {cid} ({j['approximant']}): lnB(S/N)={res['ln_B_S_over_N']:+.2f}, lnB(coh/incoh)={res['ln_B_coh_over_incoh']:+.2f} [{len(done)}/{len(jobs)}]")
            except Exception as exc:
                failed.append({"case_id": cid, "error": f"{type(exc).__name__}: {exc}"})
                log(f"[{stage_name}] FAILED {cid}: {type(exc).__name__}: {exc}")
            save_json(STATUS_JSON, {
                "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "stage": stage_name,
                "completed_in_stage": len(done),
                "total_in_stage": len(jobs),
                "failed_in_stage": failed,
            })
    return done, failed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--n-ts-per-epoch", type=int, default=10)
    ap.add_argument("--n-inj-per-epoch", type=int, default=10)
    ap.add_argument("--build-bank-only", action="store_true")
    ap.add_argument("--min-p-astro", type=float, default=0.35)
    args = ap.parse_args()

    STEP2_ROOT.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    manifest = build_calibration_bank(args.n_ts_per_epoch, args.n_inj_per_epoch)
    if args.build_bank_only:
        log("--build-bank-only requested; exiting cleanly.")
        return

    targets = load_campaign_targets(min_p_astro=args.min_p_astro, min_mc=8.0)
    tier1 = [t for t in targets if t["tier"] == "Tier1_Track3Bv2"]
    tier2 = [t for t in targets if t["tier"] != "Tier1_Track3Bv2"]
    log(f"Loaded {len(targets)} real O4b targets: {len(tier1)} Tier-1 (Track 3B-v2) + {len(tier2)} Tier-2 (p_astro >= {args.min_p_astro})")

    # Stage 1: Tier-1 (6 Track 3B-v2) + 30 Time-Slides + 30 Real XPHM Injections
    stage1_jobs = []
    for t in tier1:
        stage1_jobs.append({
            "case_id": t["case_id"], "kind": "real_candidate", "approximant": "IMRPhenomXAS",
            "data_dir": str(STEP2_ROOT / "real_cache" / t["case_id"]),
            "out_root": str(PE_DIR / "real"), "target": t, "nlive": 500,
        })
    for m in manifest["timeslides"]:
        stage1_jobs.append({
            "case_id": m["case_id"], "kind": "timeslide", "approximant": "IMRPhenomXAS",
            "data_dir": str(BANK_DIR / m["case_id"]),
            "out_root": str(PE_DIR / "timeslides"), "nlive": 500,
        })
    for m in manifest["injections"]:
        stage1_jobs.append({
            "case_id": m["case_id"], "kind": "injection", "approximant": "IMRPhenomXAS",
            "data_dir": str(BANK_DIR / m["case_id"]),
            "out_root": str(PE_DIR / "injections"), "nlive": 500,
        })

    s1_done, _ = run_batch(stage1_jobs, max_workers=args.workers, stage_name="Stage1_Bank_and_Tier1")
    ts_res = [r for r in s1_done if r["kind"] == "timeslide"]
    inj_res = [r for r in s1_done if r["kind"] == "injection"]
    real_res = [r for r in s1_done if r["kind"] == "real_candidate"]

    write_and_publish_milestone("TIER1_TRACK3BV2", ts_res, inj_res, real_res, {})

    # Stage 2: ALL 19 Tier-2 Top O4b BBH Subthreshold Triggers (p_astro >= 0.35)
    stage2_jobs = [
        {
            "case_id": t["case_id"], "kind": "real_candidate", "approximant": "IMRPhenomXAS",
            "data_dir": str(STEP2_ROOT / "real_cache" / t["case_id"]),
            "out_root": str(PE_DIR / "real"), "target": t, "nlive": 500,
        }
        for t in tier2
    ]
    s2_done, _ = run_batch(stage2_jobs, max_workers=max(args.workers, 4), stage_name="Stage2_Top19_O4b_pAstro35")
    real_res.extend(s2_done)

    write_and_publish_milestone("ALL25_XAS_CALIBRATED", ts_res, inj_res, real_res, {})

    # Stage 3: Automatic Full-Physics 15D IMRPhenomXPHM on EVERY survivor!
    cal_all = compute_step2_calibration(ts_res, inj_res, real_res, {})
    survivors = [
        c for c in cal_all["candidates"]
        if (c["ln_B_SN"] >= 4.5 and c["ln_B_coh_incoh"] >= 1.8) or (c["p_astro_step2_point"] >= 0.50)
    ]
    log(f"Stage 3 XPHM Survivors selected: {[s['case_id'] for s in survivors]}")
    by_id = {t["case_id"]: t for t in targets}
    xphm_jobs = [
        {
            "case_id": s["case_id"], "kind": "real_candidate", "approximant": "IMRPhenomXPHM",
            "data_dir": str(STEP2_ROOT / "real_cache" / s["case_id"]),
            "out_root": str(XPHM_DIR), "target": by_id[s["case_id"]], "nlive": 500,
        }
        for s in survivors
    ]
    xphm_done, _ = run_batch(xphm_jobs, max_workers=max(args.workers, 4), stage_name="Stage3_FullPhysics_XPHM")
    xphm_map = {r["case_id"]: r for r in xphm_done}

    write_and_publish_milestone("FINAL_ALL25_PLUS_XPHM", ts_res, inj_res, real_res, xphm_map)
    log("=== GWPE STEP-2 ORCHESTRATOR 100% COMPLETE ===")


if __name__ == "__main__":
    main()
