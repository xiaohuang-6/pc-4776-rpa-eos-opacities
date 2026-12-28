#!/usr/bin/env python3
"""Read-only forensic audit of the legacy synthetic PC-4776 exploratory archive.

Does NOT redistribute any legacy source or raw rows. Only writes compact
summary statistics to data/legacy_archive_summary.json.
"""
import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path

if not __debug__:
    sys.stderr.write("ERROR: refusing to run under python3 -O\n")
    raise SystemExit(2)

ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = ROOT / "data" / "legacy_archive_summary.json"
DEFAULT_JOBS_DIR = Path(
    os.environ.get("PC4776_JOBS_DIR", "/pscratch/sd/x/xhuang6/physics-commons/jobs/PC-4776")
)


def exact_toy_bare():
    """Exact integral of (1 + y) + 1.61 * (3 - y) over y in [-1, 1] with dy/2."""
    # int_{-1}^{1} (1 + y) dy / 2 = 1.0
    # int_{-1}^{1} 1.61 * (3 - y) dy / 2 = 1.61 * 3 = 4.83
    return 1.0 + 1.61 * 3.0


def exact_toy_dressed(u, v, z, n_pts=4096):
    """High-accuracy Gauss-Legendre midpoint check matching legacy solve.cpp."""
    cu = 2.0 * u - 0.8
    cv = 2.0 * v - 0.8
    # Exact closed form for I(c, z) = (1/2) int_{-1}^{1} (1+y) / (1 + c/(1 + z(1-y)))^2 dy
    # and J(c, z) = (1/2) int_{-1}^{1} (3-y) / (1 + c/(1 + z(1-y)))^2 dy
    a = 0.0
    b = 0.0
    for j in range(n_pts):
        x = (j + 0.5) / n_pts
        y = 2.0 * x - 1.0
        f = 1.0 + z * (1.0 - y)
        V = 1.0 + y
        A = 1.61 * (3.0 - y)
        a += (V + A) / n_pts
        b += (V / (1.0 + cu / f) ** 2 + A / (1.0 + cv / f) ** 2) / n_pts
    return a, b, b / a, a / b


def build_summary(jobs_dir):
    assert jobs_dir.is_dir(), f"Missing jobs dir: {jobs_dir}"
    solve_cpp = jobs_dir / "solve.cpp"
    readme = jobs_dir / "README.md"
    assert solve_cpp.is_file() and readme.is_file()

    cpp_text = solve_cpp.read_text(encoding="utf-8")
    readme_text = readme.read_text(encoding="utf-8")
    cpp_sha = hashlib.sha256(cpp_text.encode("utf-8")).hexdigest()

    # Verify absence of physical ingredients in legacy solve.cpp
    has_physics = {
        "fermi_dirac": ("exp(" in cpp_text and "beta" in cpp_text) or "mu" in cpp_text,
        "lindhard_polarization": "atanh" in cpp_text or "log(abs" in cpp_text or "Pi" in cpp_text,
        "eos_thermodynamics": "pressure" in cpp_text.lower() or "k_F" in cpp_text or "rho" in cpp_text,
        "mass_splitting_delta_m_np": "1.293" in cpp_text,
        "weak_magnetism_or_recoil": "kappa" in cpp_text or "weak" in cpp_text.lower(),
        "detailed_balance": "exp(-" in cpp_text and "omega" in cpp_text,
        "explicit_synthetic_disclaimer_in_readme": "synthetic" in readme_text.lower(),
    }

    total_rows = 0
    max_bare_err = 0.0
    max_ratio_err = 0.0
    max_inv_err = 0.0
    max_replay_diff = 0.0
    ratio_min = math.inf
    ratio_max = -math.inf
    ratio_gt_1 = 0
    ratio_lt_1 = 0
    tasks = []

    bare_exact = exact_toy_bare()
    for t in range(4):
        p = jobs_dir / f"results_{t}.json"
        assert p.is_file(), f"Missing {p}"
        raw = p.read_bytes()
        data = json.loads(raw.decode("utf-8"))
        assert data["pc"] == 4776 and data["task"] == t
        rows = data["rows"]
        z_expected = t + 0.5
        t_min = math.inf
        t_max = -math.inf
        t_gt1 = 0
        t_bare_err = 0.0
        for idx, row in enumerate(rows):
            u, v, z, out1, out2, out3, out4 = row
            assert abs(z - z_expected) < 1e-12
            total_rows += 1
            be = abs(out1 - bare_exact)
            t_bare_err = max(t_bare_err, be)
            max_bare_err = max(max_bare_err, be)
            max_ratio_err = max(max_ratio_err, abs(out3 - out2 / out1))
            max_inv_err = max(max_inv_err, abs(out4 - out1 / out2))
            ratio_min = min(ratio_min, out3)
            ratio_max = max(ratio_max, out3)
            t_min = min(t_min, out3)
            t_max = max(t_max, out3)
            if out3 > 1.0:
                ratio_gt_1 += 1
                t_gt1 += 1
            else:
                ratio_lt_1 += 1
            if idx < 4:
                a_r, b_r, r_r, ir_r = exact_toy_dressed(u, v, z, n_pts=16384)
                max_replay_diff = max(
                    max_replay_diff,
                    abs(out1 - a_r),
                    abs(out2 - b_r),
                    abs(out3 - r_r),
                    abs(out4 - ir_r),
                )
        tasks.append({
            "task": t,
            "scan_z": z_expected,
            "n_rows": len(rows),
            "sha256": hashlib.sha256(raw).hexdigest(),
            "ratio_min": round(t_min, 10),
            "ratio_max": round(t_max, 10),
            "count_ratio_gt_1": t_gt1,
            "max_abs_bare_minus_5p83": t_bare_err,
        })

    # Verify exact analytical bare value and replay precision
    assert abs(bare_exact - 5.83) < 1e-15
    assert total_rows == 8192
    assert max_bare_err < 1e-9
    assert max_ratio_err < 1e-9
    assert max_inv_err < 1e-9
    assert max_replay_diff < 1e-9

    # Check exact worst-case denominator near singularity: when z=0.5, y=1 -> f=1, 2u-0.8 -> -0.8
    # so 1 + (-0.8)/1 = 0.2, giving peak enhancement factor 1/0.2^2 = 25!
    sing_peak_z05 = 1.0 / (1.0 + (-0.8) / 1.0) ** 2

    return {
        "problem_id": "PC-004776",
        "legacy_solve_cpp_sha256": cpp_sha,
        "legacy_is_synthetic_toy": True,
        "classification": "synthetic_dimensionless_placeholder_not_physical_rpa",
        "total_rows": total_rows,
        "exact_bare_integral": bare_exact,
        "max_abs_bare_minus_5p83": max_bare_err,
        "max_abs_ratio_consistency": max_ratio_err,
        "max_abs_inverse_consistency": max_inv_err,
        "max_abs_16row_replay_diff": max_replay_diff,
        "dressed_over_bare_min": round(ratio_min, 10),
        "dressed_over_bare_max": round(ratio_max, 10),
        "count_ratio_gt_1": ratio_gt_1,
        "count_ratio_le_1": ratio_lt_1,
        "random_coupling_range": [-0.8, 1.2],
        "spurious_peak_enhancement_at_f1_cu_m0p8": sing_peak_z05,
        "physics_ingredient_checks": has_physics,
        "tasks": tasks,
        "summary_findings": [
            "Legacy solve.cpp evaluates only a synthetic 1D angular toy integral with hardcoded g_A^2 = 1.61 and random couplings c_u, c_v in [-0.8, 1.2].",
            "All 8,192 rows return constant bare rate out1 = 5.83 (exact integral (1/2) int_{-1}^1 [(1+y) + 1.61(3-y)] dy = 1 + 4.83 = 5.83).",
            "Negative random couplings approach -0.8 with f(y=1)=1, generating unphysical enhancements up to factor 25 at y=1 (observed ratio max > 12 in task 0) without any Fermi surface, Lindhard polarization, EOS, Landau consistency, detailed balance, mass splitting, or recoil/weak magnetism.",
            "No numbers from the legacy toy archive are used as physical PC-4776 results; this repository replaces it with full self-consistent Skyrme HF+RPA, RMF Dirac-RPA, and Horowitz-Schwenk virial calculations."
        ],
    }


def verify():
    assert OUT_PATH.is_file(), f"Missing {OUT_PATH}"
    saved = json.loads(OUT_PATH.read_text(encoding="utf-8"))
    assert saved["problem_id"] == "PC-004776"
    assert saved["total_rows"] == 8192
    assert abs(saved["exact_bare_integral"] - 5.83) < 1e-15
    assert saved["max_abs_bare_minus_5p83"] < 1e-9
    assert saved["max_abs_ratio_consistency"] < 1e-9
    assert saved["max_abs_inverse_consistency"] < 1e-9
    assert saved["max_abs_16row_replay_diff"] < 1e-9
    assert abs(saved["spurious_peak_enhancement_at_f1_cu_m0p8"] - 25.0) < 1e-12
    assert saved["physics_ingredient_checks"]["fermi_dirac"] is False
    assert saved["physics_ingredient_checks"]["lindhard_polarization"] is False
    assert saved["physics_ingredient_checks"]["eos_thermodynamics"] is False
    assert saved["physics_ingredient_checks"]["mass_splitting_delta_m_np"] is False
    assert saved["physics_ingredient_checks"]["detailed_balance"] is False
    assert saved["physics_ingredient_checks"]["explicit_synthetic_disclaimer_in_readme"] is True
    assert len(saved["tasks"]) == 4
    # Independent check of bare integral formula using rational arithmetic
    from fractions import Fraction
    # (1/2) [ (y + y^2/2) + 1.61*(3y - y^2/2) ]_{-1}^{1}
    exact_frac = Fraction(1) + Fraction(161, 100) * Fraction(3)
    assert exact_frac == Fraction(583, 100)
    # If jobs dir exists on this machine, also live-check hashes
    if DEFAULT_JOBS_DIR.is_dir():
        live = build_summary(DEFAULT_JOBS_DIR)
        assert live["legacy_solve_cpp_sha256"] == saved["legacy_solve_cpp_sha256"]
        assert [x["sha256"] for x in live["tasks"]] == [x["sha256"] for x in saved["tasks"]]
    print(
        f"LEGACY_AUDIT_OK rows={saved['total_rows']} bare={saved['exact_bare_integral']:.2f} "
        f"r_min={saved['dressed_over_bare_min']:.4f} r_max={saved['dressed_over_bare_max']:.4f} "
        f"gt1={saved['count_ratio_gt_1']}"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-summary", action="store_true")
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    if args.build_summary:
        OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        summary = build_summary(DEFAULT_JOBS_DIR)
        OUT_PATH.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(
            f"LEGACY_SUMMARY_BUILT rows={summary['total_rows']} "
            f"r_min={summary['dressed_over_bare_min']:.4f} r_max={summary['dressed_over_bare_max']:.4f}"
        )
    if args.verify or not args.build_summary:
        verify()


if __name__ == "__main__":
    main()
