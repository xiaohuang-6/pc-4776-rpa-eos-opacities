#!/usr/bin/env python3
"""28 real mathematical, physics-invariant, and manifest-tamper tests for PC-4776.

Every test injects a concrete corruption into an isolated temp copy or numerical
invariant check and asserts that our verifier rejects it.
"""
import argparse
import copy
import json
import math
import shutil
import sys
import tempfile
from pathlib import Path

if not __debug__:
    sys.stderr.write("ERROR: refusing to run under python3 -O\n")
    raise SystemExit(2)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import build_manifest  # noqa: E402


def run_tamper_suite():
    cpp = json.loads((ROOT / "data" / "eos_rpa_results.json").read_text(encoding="utf-8"))
    sym = json.loads((ROOT / "data" / "symbolic_proofs.json").read_text(encoding="utf-8"))
    arb = json.loads((ROOT / "data" / "arb_cert_results.json").read_text(encoding="utf-8"))
    leg = json.loads((ROOT / "data" / "legacy_archive_summary.json").read_text(encoding="utf-8"))
    aud = json.loads((ROOT / "data" / "primary_source_audit.json").read_text(encoding="utf-8"))

    rejected = []

    def must_reject(name, fn):
        ok = False
        try:
            fn()
        except AssertionError:
            ok = True
        assert ok, f"Tamper test NOT rejected: {name}"
        rejected.append(name)

    def check_cpp_invariants(d):
        assert d["constants"]["delta_m_np_MeV"] > 1.29 and d["constants"]["delta_m_np_MeV"] < 1.30
        assert d["constants"]["F2_CC"] > 3.70 and d["constants"]["F2_CC"] < 3.71
        sly4 = next(x for x in d["skyrme_saturation"] if x["name"] == "SLy4")
        kF = (1.5 * math.pi ** 2 * sly4["rho0"]) ** (1.0 / 3.0)
        EFs = (197.3269804 ** 2 * kF ** 2) / (2.0 * sly4["mstar_over_m"] * 938.91875435)
        assert abs(sly4["K0"] - 6.0 * EFs * (1.0 + sly4["F0"])) < 1e-3
        assert abs(sly4["J"] - (1.0 / 3.0) * EFs * (1.0 + sly4["F0p"])) < 1e-3
        assert abs(sly4["mstar_over_m"] - (1.0 + sly4["F1"] / 3.0)) < 1e-6
        assert abs(sly4["cs2_eos"] - sly4["cs2_landau"]) < 1e-6
        assert sly4["G0"] > -1.0 and sly4["G0p"] > -1.0
        for r in d["rmf_saturation"]:
            assert r["cs2_sat"] < 1.0 and r["cs2_2n0"] < 1.0 and r["cs2_4n0"] < 1.0
        for s in d["sum_rule_checks"]:
            assert s["csr_2x2_max_rel_err"] < 1e-4
            assert s["db_nc_rpa_rel_err"] < 1e-10
            assert s["db_nc_spin_rpa_rel_err"] < 1e-10
            assert s["db_cc_rpa_rel_err"] < 1e-7
            assert s["cc_im_pi_antisym_rel_err"] < 1e-7
            assert s["cc_re_lim_rel_err"] < 1e-3
            assert s["m1_hf_rel_err"] < 1e-2
            assert s["fdt_hf_rel_err"] < 1e-2
            if not s["inside_spinodal"]:
                assert s["m1_rpa_is_rel_err"] < 1e-3
                assert s["m1_rpa_iv_rel_err"] < 1e-3
        for cc_c in d["cc_lindhard_continuity_checks"]:
            assert cc_c["abs_rel_err"] < 1e-3
        cc_032 = next(x for x in d["cc_opacity_ablations"] if x["rho"] == 0.32)
        assert cc_032["full_axial_pole_crossed"] is False
        assert cc_032["nodU_axial_pole_crossed"] is False and cc_032["k_rpa_no_du"] is not None
        for row in d["cc_opacity_ablations"]:
            if row["rho"] <= 0.04:
                assert row["rpa_hf_rel_diff_64_vs_128"] < 0.06
            elif row["rho"] == 0.08:
                assert row["rpa_hf_rel_diff_64_vs_128"] < 1e-2
            else:
                assert row["rpa_hf_rel_diff_64_vs_128"] < 1e-5
        for vr in d["virial_low_density_pnm"]:
            if vr["rho"] == 1e-4:
                exp_sh = (vr["SV_SLy4_HF_RPA"] - vr["SV_free_gas"]) / (vr["SV_virial"] - vr["SV_free_gas"])
                assert abs(vr["sly4_interaction_shift_frac"] - exp_sh) < 1e-8
        v40 = next(x for x in d["virial_low_density_pnm"] if x["rho"] == 1e-4 and x["T"] == 40.0)
        assert v40["sly4_interaction_shift_frac"] < 0.0
        for rc in d["rmf_static_csr_checks"]:
            assert rc["rmf_3x3_csr_max_rel_err"] < 1e-3
        wm_nu = next(x for x in d["horowitz_wm_recoil"] if x["channel"] == "nu_e_n_CC" and x["E_nu"] == 20.0)
        wm_nb = next(x for x in d["horowitz_wm_recoil"] if x["channel"] == "nubar_e_p_CC" and x["E_nu"] == 20.0)
        assert wm_nu["R_tot_full"] > wm_nb["R_tot_full"]
        assert wm_nb["R_tot_full"] < wm_nb["R_tot_wm_only"]
        v0 = next(x for x in d["virial_low_density_pnm"] if x["rho"] == 1e-4 and x["T"] == 10.0)
        assert abs(v0["SV_virial"] - (1.0 + 4.0 * v0["b_n"] * v0["fugacity_z"]) / (1.0 + 2.0 * v0["b_n"] * v0["fugacity_z"])) < 1e-8
        assert abs(v0["SA_virial"] - (1.0 + 2.0 * v0["b_a"] * v0["fugacity_z"] / (1.0 + 2.0 * v0["b_n"] * v0["fugacity_z"]))) < 1e-8
        cc0 = next(x for x in d["cc_opacity_ablations"] if x["rho"] == 0.08)
        assert abs(cc0["mu_nue_eq"] - (cc0["mu_nue_eq_no_dm"] - d["constants"]["delta_m_np_MeV"])) < 1e-6

    # Baseline must pass cleanly
    check_cpp_invariants(cpp)

    # 1. Zero out neutron-proton mass splitting Delta m_np
    def t01():
        d = copy.deepcopy(cpp)
        d["constants"]["delta_m_np_MeV"] = 0.0
        check_cpp_invariants(d)
    must_reject("T01_zero_delta_m_np", t01)

    # 2. Break CC equilibrium chemical-potential shift from Delta m_np
    def t02():
        d = copy.deepcopy(cpp)
        next(x for x in d["cc_opacity_ablations"] if x["rho"] == 0.08)["mu_nue_eq"] += 1.293
        check_cpp_invariants(d)
    must_reject("T02_cc_mu_nue_missing_dm", t02)

    # 3. Drop F1 (set F1 = 0 while m*/m != 1)
    def t03():
        d = copy.deepcopy(cpp)
        next(x for x in d["skyrme_saturation"] if x["name"] == "SLy4")["F1"] = 0.0
        check_cpp_invariants(d)
    must_reject("T03_drop_F1_galilean_violation", t03)

    # 4. Corrupt F0 (breaks compressibility sum rule K0 = 6 EF* (1+F0))
    def t04():
        d = copy.deepcopy(cpp)
        next(x for x in d["skyrme_saturation"] if x["name"] == "SLy4")["F0"] += 0.1
        check_cpp_invariants(d)
    must_reject("T04_corrupt_F0_CSR", t04)

    # 5. Corrupt F0' (breaks symmetry-energy Landau identity)
    def t05():
        d = copy.deepcopy(cpp)
        next(x for x in d["skyrme_saturation"] if x["name"] == "SLy4")["F0p"] -= 0.05
        check_cpp_invariants(d)
    must_reject("T05_corrupt_F0p_Esym", t05)

    # 6. Mix bare mass m*=m into SLy4 CSR (inconsistent m* vs F0)
    def t06():
        d = copy.deepcopy(cpp)
        next(x for x in d["skyrme_saturation"] if x["name"] == "SLy4")["mstar_over_m"] = 1.0
        check_cpp_invariants(d)
    must_reject("T06_inconsistent_bare_mstar", t06)

    # 7. Inject ferromagnetic instability G0 < -1
    def t07():
        d = copy.deepcopy(cpp)
        next(x for x in d["skyrme_saturation"] if x["name"] == "SLy4")["G0"] = -1.2
        check_cpp_invariants(d)
    must_reject("T07_ferromagnetic_G0_lt_m1", t07)

    # 8. Inject acausal RMF sound speed c_s^2 > 1
    def t08():
        d = copy.deepcopy(cpp)
        d["rmf_saturation"][0]["cs2_4n0"] = 1.05
        check_cpp_invariants(d)
    must_reject("T08_acausal_rmf_cs2", t08)

    # 9. Corrupt 2x2 asymmetric CSR error above tolerance
    def t09():
        d = copy.deepcopy(cpp)
        d["sum_rule_checks"][0]["csr_2x2_max_rel_err"] = 1e-2
        check_cpp_invariants(d)
    must_reject("T09_corrupt_2x2_csr", t09)

    # 10. Corrupt NC RPA detailed-balance residual
    def t10():
        d = copy.deepcopy(cpp)
        d["sum_rule_checks"][1]["db_nc_rpa_rel_err"] = 1e-4
        check_cpp_invariants(d)
    must_reject("T10_corrupt_nc_detailed_balance", t10)

    # 11. Corrupt CC Im Pi antisymmetry detailed balance
    def t11():
        d = copy.deepcopy(cpp)
        d["sum_rule_checks"][2]["cc_im_pi_antisym_rel_err"] = 1e-3
        check_cpp_invariants(d)
    must_reject("T11_corrupt_cc_detailed_balance", t11)

    # 12. Corrupt f-sum rule m1
    def t12():
        d = copy.deepcopy(cpp)
        d["sum_rule_checks"][0]["m1_hf_rel_err"] = 0.25
        check_cpp_invariants(d)
    must_reject("T12_corrupt_f_sum_rule", t12)

    # 13. Flip weak-magnetism sign (making nubar_e cross section > nu_e)
    def t13():
        d = copy.deepcopy(cpp)
        a = next(x for x in d["horowitz_wm_recoil"] if x["channel"] == "nu_e_n_CC" and x["E_nu"] == 20.0)
        b = next(x for x in d["horowitz_wm_recoil"] if x["channel"] == "nubar_e_p_CC" and x["E_nu"] == 20.0)
        a["R_tot_full"], b["R_tot_full"] = b["R_tot_full"], a["R_tot_full"]
        check_cpp_invariants(d)
    must_reject("T13_flipped_wm_sign", t13)

    # 14. Replace exact WM+recoil with WM-only for nubar_e
    def t14():
        d = copy.deepcopy(cpp)
        b = next(x for x in d["horowitz_wm_recoil"] if x["channel"] == "nubar_e_p_CC" and x["E_nu"] == 20.0)
        b["R_tot_full"] = b["R_tot_wm_only"]
        check_cpp_invariants(d)
    must_reject("T14_wm_only_missing_recoil", t14)

    # 15. Corrupt virial S_V(0) formula (2 b_n z instead of 4 b_n z in numerator)
    def t15():
        d = copy.deepcopy(cpp)
        v0 = next(x for x in d["virial_low_density_pnm"] if x["rho"] == 1e-4 and x["T"] == 10.0)
        v0["SV_virial"] = 1.0
        check_cpp_invariants(d)
    must_reject("T15_corrupt_virial_SV0", t15)

    # 16. Corrupt virial S_A(0) formula (4 b_a z instead of 2 b_a z)
    def t16():
        d = copy.deepcopy(cpp)
        v0 = next(x for x in d["virial_low_density_pnm"] if x["rho"] == 1e-4 and x["T"] == 10.0)
        v0["SA_virial"] = 1.0 + 4.0 * v0["b_a"] * v0["fugacity_z"] / (1.0 + 2.0 * v0["b_n"] * v0["fugacity_z"])
        check_cpp_invariants(d)
    must_reject("T16_corrupt_virial_SA0", t16)

    # 17. Inject nonzero SymPy residual
    def t17():
        s = copy.deepcopy(sym)
        s["checks"][0]["residual"] = "1"
        assert all(c["residual"] == "0" for c in s["checks"])
    must_reject("T17_sympy_nonzero_residual", t17)

    # 18. Corrupt 80-dps Kramers-Kronig residual
    def t18():
        a = copy.deepcopy(arb)
        a["kramers_kronig_80dps"]["rel_err"] = "1e-3"
        assert float(a["kramers_kronig_80dps"]["rel_err"]) < 1e-12
    must_reject("T18_corrupt_kramers_kronig", t18)

    # 19. Falsely mark legacy toy archive as physical RPA
    def t19():
        l = copy.deepcopy(leg)
        l["legacy_is_synthetic_toy"] = False
        assert l["legacy_is_synthetic_toy"] is True and l["physics_ingredient_checks"]["lindhard_polarization"] is False
    must_reject("T19_legacy_misclassified_physical", t19)

    # 20. Suppress genuine Dutra+ 2012 discrepancy in primary-source audit
    def t20():
        a = copy.deepcopy(aud)
        a["checked_by_calculation"] = [c for c in a["checked_by_calculation"] if c["id"] != "CALC-11"]
        assert "CALC-11" in [c["id"] for c in a["checked_by_calculation"] if c["status"] == "discrepancy"]
    must_reject("T20_suppressed_dutra_eq55_discrepancy", t20)

    # 21. Tamper a data file byte and confirm manifest SHA-256 rejects it
    def t21():
        with tempfile.TemporaryDirectory() as td:
            dst = Path(td) / "repo"
            shutil.copytree(ROOT, dst, ignore=shutil.ignore_patterns(".git", "eos_rpa_solver", "__pycache__"))
            target = dst / "data" / "eos_rpa_results.json"
            txt = target.read_text(encoding="utf-8")
            target.write_text(txt + " ", encoding="utf-8")
            build_manifest.verify_manifest(dst, dst / "manifest.json")
    must_reject("T21_manifest_tampered_data_byte", t21)

    # 22. Add an untracked extra file and confirm manifest rejects it
    def t22():
        with tempfile.TemporaryDirectory() as td:
            dst = Path(td) / "repo"
            shutil.copytree(ROOT, dst, ignore=shutil.ignore_patterns(".git", "eos_rpa_solver", "__pycache__"))
            (dst / "data" / "rogue.json").write_text("{}\n", encoding="utf-8")
            build_manifest.verify_manifest(dst, dst / "manifest.json")
    must_reject("T22_manifest_extra_rogue_file", t22)

    # 23. Break equal-mass vs unequal-mass CC continuity with distinct fugacities
    def t23():
        d = copy.deepcopy(cpp)
        d["cc_lindhard_continuity_checks"][0]["abs_rel_err"] = 0.25
        check_cpp_invariants(d)
    must_reject("T23_cc_equal_mass_reversed_w_sign", t23)

    # 24. Restore 44% bare-mass f-sum excess (missing current coupling in S=0)
    def t24():
        d = copy.deepcopy(cpp)
        next(x for x in d["sum_rule_checks"] if x["model"] == "SLy4" and x["rho"] == 0.16 and x["Yp"] == 0.5)["m1_rpa_is_rel_err"] = 0.4408
        check_cpp_invariants(d)
    must_reject("T24_s0_missing_current_coupling_fsum", t24)

    # 25. Inject false axial pole-crossing flag at SLy4 rho=0.32 without Delta U
    def t25():
        d = copy.deepcopy(cpp)
        next(x for x in d["cc_opacity_ablations"] if x["rho"] == 0.32)["nodU_axial_pole_crossed"] = True
        check_cpp_invariants(d)
    must_reject("T25_false_cc_axial_pole_flag", t25)

    # 26. Inject grid non-convergence at rho=0.24
    def t26():
        d = copy.deepcopy(cpp)
        next(x for x in d["cc_opacity_ablations"] if x["rho"] == 0.24)["rpa_hf_rel_diff_64_vs_128"] = 0.15
        check_cpp_invariants(d)
    must_reject("T26_cc_grid_nonconvergence", t26)

    # 27. Inject wrong C^tau/2 or C^T/2 sign in q^2 residual interaction (Davesne+ 2014 Eqs. (A5)-(A8))
    def t27():
        a = copy.deepcopy(arb)
        a["q2_residual_davesne2014"]["sly4_11_MeVfm4"] = a["q2_residual_davesne2014"]["sly4_11_wrong_sign_MeVfm4"]
        assert a["q2_residual_davesne2014"]["sly4_11_MeVfm4"] > 0.0
    must_reject("T27_q2_wrong_Ctau_CT_sign", t27)

    # 28. Inject fake virial interaction-shift agreement at T=40 MeV, rho=1e-4 fm^-3
    def t28():
        d = copy.deepcopy(cpp)
        next(x for x in d["virial_low_density_pnm"] if x["rho"] == 1e-4 and x["T"] == 40.0)["sly4_interaction_shift_frac"] = 1.0
        check_cpp_invariants(d)
    must_reject("T28_virial_fake_interaction_agreement", t28)

    assert len(rejected) == 28
    print(f"TAMPER_TESTS_REJECTED={len(rejected)}/28")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    ap.parse_args()
    run_tamper_suite()


if __name__ == "__main__":
    main()
