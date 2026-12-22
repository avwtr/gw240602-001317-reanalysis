#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_VERIFY="/tmp/gw240602_reproduce_verify.json"

echo "=== Reproducing GW240602_001317 v2 Locked Calibration (300 controls + 100 pop BBHs) ==="
python3 "$ROOT/scripts/analyze_v2_astra_locked.py" --out "$OUT_VERIFY" > /dev/null

python3 - "$ROOT/data/GW240602_V2_ASTRA_LOCKED_CALIBRATION.json" "$OUT_VERIFY" <<'PYEOF'
import json, sys
ref = json.load(open(sys.argv[1]))
got = json.load(open(sys.argv[2]))

checks = [
    ("n_controls", ref["control_importance_weighting"]["n_controls"], got["control_importance_weighting"]["n_controls"]),
    ("n_pop_injections", ref["cumulative_purity_and_FAR"]["Joint_balanced"]["n_inj"], got["cumulative_purity_and_FAR"]["Joint_balanced"]["n_inj"]),
    ("kish_ess", round(ref["control_importance_weighting"]["ess_controls"], 6), round(got["control_importance_weighting"]["ess_controls"], 6)),
    ("local_p_astro_u7_primary", round(ref["differential_local_p_astro"]["balanced_coherent_SN_ExpTail_primary"]["u0_7.0"]["local_p_astro_med"], 6), round(got["differential_local_p_astro"]["balanced_coherent_SN_ExpTail_primary"]["u0_7.0"]["local_p_astro_med"], 6)),
    ("local_p_astro_v2_270_only", round(ref["differential_local_p_astro"]["v2_only_270_matched_epoch_check"]["local_p_astro_med_u0_7"], 6), round(got["differential_local_p_astro"]["v2_only_270_matched_epoch_check"]["local_p_astro_med_u0_7"], 6)),
    ("local_p_astro_2d_kde", round(ref["differential_local_p_astro"]["2D_balanced_SN_coh_KDE"]["local_p_astro_med"], 6), round(got["differential_local_p_astro"]["2D_balanced_SN_coh_KDE"]["local_p_astro_med"], 6)),
    ("cumul_balanced_joint_purity", round(ref["cumulative_purity_and_FAR"]["Joint_balanced"]["cumulative_purity_med"], 6), round(got["cumulative_purity_and_FAR"]["Joint_balanced"]["cumulative_purity_med"], 6)),
    ("FAR_PE_weighted_yr", round(ref["cumulative_purity_and_FAR"]["Joint_balanced"]["FAR_PE_weighted_yr"], 6), round(got["cumulative_purity_and_FAR"]["Joint_balanced"]["FAR_PE_weighted_yr"], 6)),
]
print("\n=== Bit-for-Bit Verification Against Locked v2 Reference ===")
for name, a, b in checks:
    status = "PASS" if a == b else "MISMATCH"
    print(f"  [{status}] {name:30s}: ref={a} | reproduced={b}")
    assert a == b, f"Mismatch on {name}: {a} != {b}"
print("\nALL 8 LOCKED v2 NUMBERS REPRODUCED EXACTLY!")
PYEOF
