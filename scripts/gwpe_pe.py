#!/usr/bin/env python3
"""Real-GWOSC Bilby PE with coherent and single-detector evidence.

The raw GWOSC HDF5 is read once, sliced into a 4 s analysis window and a
separate 512 s PSD window, and deleted. Only compressed NPZ windows remain.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import logging
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import h5py
import numpy as np
import requests
from scipy.signal import butter, sosfiltfilt, welch

import bilby
from bilby.core.prior import Constraint, DeltaFunction, Uniform
from bilby.core.utils import logger
from bilby.gw.detector import InterferometerList, PowerSpectralDensity
from bilby.gw.likelihood import GravitationalWaveTransient
from bilby.gw.prior import BBHPriorDict, UniformInComponentsChirpMass, UniformInComponentsMassRatio
from bilby.gw.source import lal_binary_black_hole
from bilby.gw.waveform_generator import WaveformGenerator

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"
CACHE = Path(os.environ.get("GWPE_CACHE_DIR", Path(__file__).resolve().parent.parent / "work" / "gwpe-cache"))
GWOSC = "https://gwosc.org"
RATE = 4096
PSD_DURATION = 512
PSD_FFT = 4
FMIN = 20.0
FMAX = 1024.0
NLIVE = 500
NPOOL = 2
SEED = 314159
DQ_REQUIRED = (1 << 0) | (1 << 2) | (1 << 5)  # DATA, CBC_CAT2, BURST_CAT2
EVENTS = {
    "GW150914": (1126259462.391, "O1"),
    "GW250118_201847": (1421266745.457539, "O4b_4KHZ_R1"),
    "GW240430_111634": (1398511012.0558, "O4b_4KHZ_R1"),
    "GW241222_143646": (1418913424.1288, "O4b_4KHZ_R1"),
    "GW241226_092953": (1419240611.3761, "O4b_4KHZ_R1"),
    "GW240602_001317": (1401322415.1771, "O4b_4KHZ_R1"),
    "GW240613_144158": (1402324936.0275, "O4b_4KHZ_R1"),
}

# Stage 1 blank-noise controls use the positive control's frame, priors, and
# analysis duration, as directed by the research director. Keeping the parent
# fixed isolates the noise realization and calibrates the identical XAS model.
TARGET_EVENTS = dict(EVENTS)
BLANK_CONTROLS = {
    f"GW150914_BLANK_{label}": ("GW150914", offset)
    for label, offset in (("P45", 45), ("M90", -90), ("P180", 180))
}
BLANK_CONTROLS["GW240602_BLANK_P60"] = ("GW240602_001317", 60)
EVENTS.update({
    control: (EVENTS[parent][0] + offset, EVENTS[parent][1])
    for control, (parent, offset) in BLANK_CONTROLS.items()
})


def control_parent(event):
    return BLANK_CONTROLS.get(event, (event, 0))


def analysis_duration(event):
    """Protocol v1.1: retain the longer inspiral for the low-chirp-mass trigger."""
    parent, _ = control_parent(event)
    return 8 if parent == "GW250118_201847" else 4


def log(msg):
    print(f"[{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}] {msg}", flush=True)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def sidecar(path):
    path = Path(path)
    with open(str(path) + ".sha256", "w") as f:
        f.write(f"{sha256(path)}  {path.name}\n")


def json_default(x):
    if isinstance(x, (np.integer, np.floating)):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, Path):
        return str(x)
    if isinstance(x, bytes):
        return x.decode()
    return str(x)


def save_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, default=json_default)
        f.write("\n")
    os.replace(tmp, path)
    sidecar(path)


def update_state(now, completed, running, next_step):
    text = f"# STATE\n\n**Now:** {now}\n\n**Completed:** {completed}\n\n**Running:** {running}\n\n**Next:** {next_step}\n"
    tmp = ROOT / "STATE.md.tmp"
    tmp.write_text(text)
    os.replace(tmp, ROOT / "STATE.md")


def archive_links(dataset, det, gps):
    url = f"{GWOSC}/archive/links/{dataset}/{det}/{int(gps)-2048}/{int(gps)+2048}/json/"
    r = requests.get(url, timeout=(20, 90))
    r.raise_for_status()
    return r.json()["strain"]


def frame_for(links, gps):
    matches = [x for x in links if x["format"] == "hdf5" and x["sampling_rate"] == RATE
               and x["GPSstart"] <= gps < x["GPSstart"] + x["duration"]]
    if len(matches) != 1:
        raise RuntimeError(f"No unique 4096 Hz HDF5 at GPS {gps}: {matches}")
    return matches[0]


def download(url, path):
    path = Path(path)
    if path.exists() and path.stat().st_size > 1000000:
        return
    tmp = path.with_suffix(".part")
    for attempt in range(4):
        try:
            with requests.get(url, stream=True, timeout=(20, 120)) as r:
                r.raise_for_status()
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(1024 * 1024):
                        if chunk:
                            f.write(chunk)
            os.replace(tmp, path)
            return
        except Exception:
            tmp.unlink(missing_ok=True)
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def read_hdf5(path):
    with h5py.File(path, "r") as f:
        strain = f["strain/Strain"]
        start = float(strain.attrs["Xstart"])
        spacing = float(strain.attrs["Xspacing"])
        if abs(spacing * RATE - 1) > 1e-9:
            raise RuntimeError(f"Unexpected sampling interval {spacing}")
        names = [x.decode() if isinstance(x, bytes) else str(x)
                 for x in f["quality/simple/DQShortnames"][:]]
        required_idx = [names.index(n) for n in ("DATA", "CBC_CAT2", "BURST_CAT2")]
        dq = f["quality/simple/DQmask"][:]
        good = np.ones(len(dq), dtype=bool)
        for bit in required_idx:
            good &= (dq & (1 << bit)) != 0
        data = np.asarray(strain[:], dtype=np.float64)
    return start, data, good


def exact_slice(data, file_start, start, duration):
    i0 = int(round((start - file_start) * RATE))
    n = int(round(duration * RATE))
    if i0 < 0 or i0 + n > len(data):
        raise RuntimeError("Requested slice outside HDF5")
    return data[i0:i0+n]


def contiguous_good(good, file_start, start, duration):
    # DQ masks have integer GPS timestamps. The supplied trigger can be
    # fractional, so check every mask second intersecting the sample interval.
    a = int(np.floor(start - file_start + 1e-8))
    b = int(np.ceil(start + duration - file_start - 1e-8))
    if a < 0 or b > len(good):
        return False
    return bool(np.all(good[a:b]))


def find_psd_start(good, file_start, trigger):
    # Use only data-quality-clean off-source data. Prefer immediately preceding
    # the on-source segment, then later data; never mix a gap into the PSD.
    candidates = list(range(int(trigger - PSD_DURATION - 16), int(file_start), -16))
    candidates += list(range(int(trigger + 16), int(file_start + len(good) - PSD_DURATION + 1), 16))
    for s in candidates:
        if s + PSD_DURATION <= trigger - 16 or s >= trigger + 16:
            if contiguous_good(good, file_start, s, PSD_DURATION):
                return float(s), PSD_DURATION
    # A full 512 s window is preferred, but allow a shorter clean fallback.
    for duration in (256, 128, 64, 32):
        for s in range(int(trigger - duration - 16), int(file_start), -4):
            if contiguous_good(good, file_start, s, duration):
                return float(s), duration
        for s in range(int(trigger + 16), int(file_start + len(good) - duration + 1), 4):
            if contiguous_good(good, file_start, s, duration):
                return float(s), duration
    raise RuntimeError("No DQ-clean off-source PSD interval")


HP_FREQ = 15.0
HP_ORDER = 8
HP_PAD = 8.0


def highpass_slice(data, file_start, start, duration, pad=HP_PAD):
    # Apply zero-phase Butterworth highpass on a padded slice before trimming so
    # O4b <15 Hz seismic noise cannot leak across 20-60 Hz through the Tukey window.
    i0 = int(round((start - file_start) * RATE))
    n = int(round(duration * RATE))
    if i0 < 0 or i0 + n > len(data):
        raise RuntimeError("Requested slice outside HDF5")
    pad_n = min(int(round(pad * RATE)), i0, len(data) - (i0 + n))
    seg = np.asarray(data[i0 - pad_n : i0 + n + pad_n], dtype=np.float64)
    seg = seg - np.mean(seg)
    sos = butter(HP_ORDER, HP_FREQ, btype="highpass", fs=RATE, output="sos")
    hp = sosfiltfilt(sos, seg)
    return hp[pad_n : pad_n + n]


def psd_from_data(data):
    # 50%-overlapped Hann median Welch segments on highpassed off-source data.
    # scipy median Welch includes the exact 1/ln(2) bias correction factor.
    freq, psd = welch(data, fs=RATE, window="hann", nperseg=PSD_FFT * RATE,
                      noverlap=PSD_FFT * RATE // 2, detrend="constant",
                      return_onesided=True, scaling="density", average="median")
    valid = np.isfinite(psd) & (psd > 0)
    if not np.all(valid[(freq >= FMIN) & (freq <= FMAX)]):
        raise RuntimeError("Nonpositive/nonfinite PSD in analysis band")
    return freq, psd


def prepare_event(event):
    trigger, dataset = EVENTS[event]
    duration = analysis_duration(event)
    event_dir = CACHE / event
    event_dir.mkdir(parents=True, exist_ok=True)
    prepared = {}
    for det in ("H1", "L1"):
        stem = event_dir / f"{event}_{det}"
        analysis_path = Path(str(stem) + "_analysis.npz")
        psd_path = Path(str(stem) + "_psd.npz")
        meta_path = Path(str(stem) + "_data.json")
        if analysis_path.exists() and psd_path.exists() and meta_path.exists():
            with np.load(analysis_path) as z:
                if float(z["start_time"]) == trigger - duration + 2:
                    prepared[det] = (analysis_path, psd_path, meta_path)
                    continue
        log(f"Fetching {event} {det} from {dataset}")
        links = archive_links(dataset, det, trigger)
        frame = frame_for(links, trigger)
        raw = event_dir / Path(frame["url"]).name
        download(frame["url"], raw)
        file_start, data, good = read_hdf5(raw)
        analysis_start = trigger - duration + 2
        if not contiguous_good(good, file_start, analysis_start, duration):
            raise RuntimeError(f"{event} {det}: analysis segment fails DATA/CBC_CAT2/BURST_CAT2")
        psd_start, actual_psd_duration = find_psd_start(good, file_start, trigger)
        analysis = highpass_slice(data, file_start, analysis_start, duration)
        psd_data = highpass_slice(data, file_start, psd_start, actual_psd_duration)
        if not np.all(np.isfinite(analysis)) or not np.all(np.isfinite(psd_data)):
            raise RuntimeError(f"{event} {det}: NaN in selected data")
        freq, psd = psd_from_data(psd_data)
        np.savez_compressed(analysis_path, strain=analysis, start_time=analysis_start,
                            sampling_frequency=RATE, event=event, detector=det)
        np.savez_compressed(psd_path, frequency_array=freq, psd_array=psd,
                            psd_start_time=psd_start, psd_duration=actual_psd_duration,
                            event=event, detector=det)
        meta = {
            "event": event, "detector": det, "gps_trigger": trigger,
            "control_parent": control_parent(event)[0],
            "control_offset_seconds": control_parent(event)[1],
            "dataset": dataset, "source_url": frame["url"],
            "source_sha256": sha256(raw), "source_bytes": raw.stat().st_size,
            "source_duty_cycle": frame.get("duty_cycle"),
            "dq_requirements": ["DATA", "CBC_CAT2", "BURST_CAT2"],
            "analysis_start": analysis_start, "analysis_duration": duration,
            "psd_start_time": psd_start, "psd_duration": actual_psd_duration,
            "psd_method": "scipy.signal.welch Hann 4 s 50% overlap median density (15 Hz zero-phase highpass)",
            "highpass_hz": HP_FREQ, "highpass_order": HP_ORDER, "highpass_pad_s": HP_PAD,
            "sample_rate": RATE, "f_min": FMIN, "f_max": FMAX,
            "analysis_npz_sha256": sha256(analysis_path), "psd_npz_sha256": sha256(psd_path),
        }
        save_json(meta_path, meta)
        sidecar(analysis_path)
        sidecar(psd_path)
        raw.unlink()
        log(f"Prepared {event} {det}: analysis={analysis_start}, PSD={psd_start}+{actual_psd_duration}s")
        prepared[det] = (analysis_path, psd_path, meta_path)
    return prepared


def make_priors(event, approximant):
    trigger, _ = EVENTS[event]
    parent, _ = control_parent(event)
    if approximant == "IMRPhenomXAS":
        priors = BBHPriorDict(filename="aligned_spins_bbh.prior")
    else:
        priors = BBHPriorDict(filename="precessing_spins_bbh.prior")
    chirp_mass_minimum = 4 if parent == "GW250118_201847" else 8
    chirp_mass_maximum = 40 if parent == "GW250118_201847" else 100
    priors["chirp_mass"] = UniformInComponentsChirpMass(
        minimum=chirp_mass_minimum, maximum=chirp_mass_maximum, name="chirp_mass"
    )
    priors["mass_ratio"] = UniformInComponentsMassRatio(minimum=0.125, maximum=1, name="mass_ratio")
    priors["geocent_time"] = Uniform(
        minimum=trigger - 0.1, maximum=trigger + 0.1,
        name="geocent_time", latex_label="$t_c$",
    )
    return priors


def make_likelihood(event, detectors, prepared, approximant):
    duration = analysis_duration(event)
    ifos = InterferometerList(detectors)
    ifos.reference_time = EVENTS[event][0]
    for ifo in ifos:
        _, psd_path, _ = prepared[ifo.name]
        analysis_path = prepared[ifo.name][0]
        ifo.strain_data.roll_off = 0.4
        with np.load(analysis_path) as z:
            ifo.strain_data.set_from_time_domain_strain(
                time_domain_strain=np.asarray(z["strain"]),
                sampling_frequency=int(z["sampling_frequency"]),
                duration=duration,
                start_time=float(z["start_time"]),
            )
        with np.load(psd_path) as z:
            ifo.power_spectral_density = PowerSpectralDensity(
                frequency_array=np.asarray(z["frequency_array"]),
                psd_array=np.asarray(z["psd_array"]),
            )
        ifo.minimum_frequency = FMIN
        ifo.maximum_frequency = FMAX
        # Mandatory whitening sanity check: prevent <15 Hz seismic spectral leakage!
        f_arr = ifo.frequency_array
        d_arr = ifo.frequency_domain_strain
        p_arr = ifo.power_spectral_density_array
        for f0, f1 in ((20.0, 35.0), (35.0, 60.0), (60.0, 128.0)):
            m = (f_arr >= f0) & (f_arr < f1)
            chi2_2 = (4.0 / duration) * (np.abs(d_arr[m]) ** 2) / p_arr[m]
            med_c = float(np.median(chi2_2))
            mean_c = float(np.mean(chi2_2))
            log(f"Whitening check {event} {ifo.name} [{int(f0)}-{int(f1)} Hz]: mean_chi2={mean_c:.2f} med_chi2={med_c:.2f} (expect ~2.0/1.39)")
            if med_c > 8.0:
                raise RuntimeError(f"Spectral leakage / whitening failure in {event} {ifo.name} [{f0}-{f1} Hz]: med_chi2={med_c:.2f}")
    wg = WaveformGenerator(
        duration=duration, sampling_frequency=RATE,
        frequency_domain_source_model=lal_binary_black_hole,
        waveform_arguments={
            "waveform_approximant": approximant,
            "reference_frequency": 20.0,
            "minimum_frequency": FMIN,
            "maximum_frequency": FMAX,
            "catch_waveform_errors": True,
        },
    )
    priors = make_priors(event, approximant)
    likelihood = GravitationalWaveTransient(
        interferometers=ifos, waveform_generator=wg,
        priors=priors, distance_marginalization=True,
        phase_marginalization=(approximant == "IMRPhenomXAS"),
        time_marginalization=True, jitter_time=True,
        reference_frame="H1L1" if len(detectors) == 2 else "sky",
        time_reference="geocenter",
    )
    return likelihood, priors


def posterior_summary(posterior):
    keys = ["mass_1", "mass_2", "chirp_mass", "mass_ratio", "luminosity_distance",
            "mass_1_source", "mass_2_source", "chirp_mass_source", "chi_eff",
            "theta_jn", "ra", "dec", "a_1", "a_2", "optimal_snr", "snr"]
    out = {}
    for key in keys:
        if key in posterior:
            vals = np.asarray(posterior[key], dtype=float)
            vals = vals[np.isfinite(vals)]
            if len(vals):
                out[key] = {"median": float(np.median(vals)),
                            "lower_90": float(np.quantile(vals, 0.05)),
                            "upper_90": float(np.quantile(vals, 0.95)),
                            "n": int(len(vals))}
    return out


def run_one(event, det_key, prepared, approximant, nlive=NLIVE):
    detectors = {"coherent": ["H1", "L1"], "H1": ["H1"], "L1": ["L1"]}[det_key]
    run_dir = OUT / event / approximant
    run_dir.mkdir(parents=True, exist_ok=True)
    label = f"{event}_{approximant}_{det_key}"
    result_file = run_dir / f"{label}_result.json"
    summary_file = run_dir / f"{label}_summary.json"
    if result_file.exists() and summary_file.exists():
        log(f"Already complete: {label}")
        return json.loads(summary_file.read_text())
    log(f"Starting {label}, nlive={nlive}, npool={NPOOL}")
    likelihood, priors = make_likelihood(event, detectors, prepared, approximant)
    # Explicitly test a prior draw before handing work to dynesty.
    test = priors.sample()
    test_ll = likelihood.log_likelihood_ratio(test)
    if not np.isfinite(test_ll):
        raise RuntimeError(f"Initial likelihood not finite for {label}: {test_ll}")
    meta = {
        "event": event, "gps_trigger": EVENTS[event][0], "detectors": detectors,
        "approximant": approximant, "f_min": FMIN, "f_max": FMAX,
        "duration": analysis_duration(event), "sampling_frequency": RATE,
        "nlive": nlive, "npool": NPOOL, "seed": SEED,
        "marginalization": ["luminosity_distance", "time"] + (
            ["phase"] if approximant == "IMRPhenomXAS" else []
        ),
        "time_model": "geocent_time Uniform(trigger-0.1, trigger+0.1) with analytic time marginalization and jitter",
        "psd_fft_seconds": PSD_FFT,
        "data_provenance": {d: json.loads(prepared[d][2].read_text()) for d in detectors},
    }
    result = bilby.run_sampler(
        likelihood=likelihood, priors=priors, sampler="dynesty",
        label=label, outdir=str(run_dir), use_ratio=True,
        conversion_function=bilby.gw.conversion.generate_all_bbh_parameters,
        nlive=nlive, npool=NPOOL, seed=SEED, dlogz=0.1,
        sample="rwalk", bound="multi", walks=50,
        check_point=True, check_point_delta_t=300, resume=True,
        print_method="interval-60", plot=False, meta_data=meta,
        result_class=bilby.gw.result.CBCResult,
    )
    result.save_to_file(filename=str(result_file), extension="json", overwrite=True)
    result.save_posterior_samples(filename=str(run_dir / f"{label}_posterior_samples.dat"))
    summary = {
        "event": event, "gps_trigger": EVENTS[event][0], "detector_configuration": det_key,
        "detectors": detectors, "approximant": approximant,
        "log_evidence": float(result.log_evidence),
        "log_evidence_err": float(result.log_evidence_err),
        "log_bayes_factor_S_over_N": float(result.log_bayes_factor),
        "noise_log_evidence": float(result.log_noise_evidence),
        "n_posterior_samples": int(len(result.posterior)),
        "num_likelihood_evaluations": int(result.num_likelihood_evaluations),
        "sampling_time_seconds": float(result.sampling_time),
        "nlive": nlive, "npool": NPOOL, "seed": SEED,
        "posterior_summary": posterior_summary(result.posterior),
        "result_file": str(result_file.relative_to(ROOT)),
        "posterior_file": str((run_dir / f"{label}_posterior_samples.dat").relative_to(ROOT)),
        "status": "complete",
    }
    save_json(summary_file, summary)
    for p in run_dir.glob(f"{label}*"):
        if p.is_file() and not str(p).endswith(".sha256"):
            sidecar(p)
    log(f"Completed {label}: ln B(S/N)={result.log_bayes_factor:.3f} +/- {result.log_evidence_err:.3f}")
    return summary


def combine(event, approximant):
    run_dir = OUT / event / approximant
    summaries = {}
    for det_key in ("coherent", "H1", "L1"):
        p = run_dir / f"{event}_{approximant}_{det_key}_summary.json"
        if not p.exists():
            return None
        summaries[det_key] = json.loads(p.read_text())
    coherent = summaries["coherent"]
    incoh = coherent["log_bayes_factor_S_over_N"] - summaries["H1"]["log_bayes_factor_S_over_N"] - summaries["L1"]["log_bayes_factor_S_over_N"]
    incoh_err = np.sqrt(sum(summaries[k]["log_evidence_err"] ** 2 for k in summaries))
    combined = {
        "event": event, "gps_trigger": EVENTS[event][0], "approximant": approximant,
        "ln_B_S_over_N_H1L1": coherent["log_bayes_factor_S_over_N"],
        "ln_B_S_over_N_H1L1_err": coherent["log_evidence_err"],
        "ln_B_coh_over_incoh": float(incoh),
        "ln_B_coh_over_incoh_err_independent_approx": float(incoh_err),
        "per_configuration": summaries,
        "status": "complete",
    }
    save_json(run_dir / f"{event}_{approximant}_BAYES_FACTORS.json", combined)
    log(f"BAYES FACTORS {event} {approximant}: lnB(S/N)={coherent['log_bayes_factor_S_over_N']:.3f}; lnB(coh/incoh)={incoh:.3f}")
    return combined


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--event", choices=list(EVENTS) + ["all"], default="GW150914")
    ap.add_argument("--prepare-only", action="store_true")
    ap.add_argument("--approximant", choices=["IMRPhenomXPHM", "IMRPhenomXAS"], default="IMRPhenomXPHM")
    ap.add_argument("--detectors", choices=["coherent", "H1", "L1", "all"], default="all")
    ap.add_argument("--nlive", type=int, default=NLIVE)
    args = ap.parse_args()
    logger.setLevel(logging.INFO)
    CACHE.mkdir(parents=True, exist_ok=True)
    events = list(TARGET_EVENTS) if args.event == "all" else [args.event]
    update_state(f"Preparing/validating {', '.join(events)}", "GWOSC H1/L1 coverage verified for six targets and GW150914", f"{args.event} {args.approximant}", "Run coherent and single-detector evidence analyses")
    completed_events = []
    for event in events:
        prepared = prepare_event(event)
        if args.prepare_only:
            update_state(
                f"Data preparation complete for {event}",
                f"Prepared DQ-clean analysis/PSD data for {event}; no sampling performed",
                "none",
                "Run coherent and single-detector evidence analyses",
            )
            continue
        keys = ["coherent", "H1", "L1"] if args.detectors == "all" else [args.detectors]
        for det_key in keys:
            update_state(f"Sampling {event} {det_key}", f"Prepared DQ-clean analysis/PSD data for {event}", f"gwpe-bilby {event} {det_key} {args.approximant}", "Complete remaining detector configurations and combine Bayes factors")
            run_one(event, det_key, prepared, args.approximant, args.nlive)
        combined = combine(event, args.approximant)
        if combined is not None:
            completed_events.append(event)
        else:
            update_state(
                f"Partial evidence runs complete for {event}",
                "Saved available posterior/evidence summaries; required detector configurations remain",
                "none",
                "Resume missing coherent/H1-only/L1-only runs and combine Bayes factors",
            )
    if completed_events:
        update_state("Requested evidence analyses finished", f"Completed coherent/incoherent Bayes factors for {', '.join(completed_events)}", "none", "Verify parameter recovery and proceed to next queued target/control")
    shutil.disk_usage(CACHE)
    log(f"Cache size: {sum(p.stat().st_size for p in CACHE.rglob('*') if p.is_file()) / 1024**2:.1f} MiB")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        update_state("Run failed", "See out/gwosc_coverage.json and run log", "none", f"Fix {type(exc).__name__}: {exc}")
        log(f"FATAL {type(exc).__name__}: {exc}\n{traceback.format_exc()}")
        raise
