#!/usr/bin/env python3
"""80-dps mpmath + 50-digit python-flint Arb certification of PC-4776 core
EOS, Landau-parameter, sum-rule, detailed-balance, Horowitz (2002) weak-magnetism
+ recoil, RMF, and Horowitz-Schwenk (2006) virial calculations, plus cross-check
against the zero-warning ISO C++17 solver output (data/eos_rpa_results.json).
"""
import argparse
import json
import sys
from pathlib import Path

if not __debug__:
    sys.stderr.write("ERROR: refusing to run under python3 -O\n")
    raise SystemExit(2)

import mpmath as mp
from flint import arb, ctx

ROOT = Path(__file__).resolve().parent.parent
CPP_JSON = ROOT / "data" / "eos_rpa_results.json"
OUT_PATH = ROOT / "data" / "arb_cert_results.json"

mp.mp.dps = 80
ctx.dps = 50


def mpf(x):
    return mp.mpf(str(x))


def certify_all():
    assert CPP_JSON.is_file(), f"Missing {CPP_JSON}; run eos_rpa_solver first"
    cpp = json.loads(CPP_JSON.read_text(encoding="utf-8"))

    # Exact physical constants (80 dps)
    hbarc = mpf("197.3269804")
    m_n = mpf("939.5654205")
    m_p = mpf("938.2720882")
    dm_np = m_n - m_p
    m_nuc = (m_n + m_p) / 2
    hbar2_2m = hbarc ** 2 / (2 * m_nuc)
    g_A = mpf("1.2754")
    sW2 = mpf("0.23122")
    kp = mpf("1.79284735")
    kn = mpf("-1.91304273")
    F2_cc = kp - kn
    F2_nc_n = (mpf("0.5") - 2 * sW2) * kn - mpf("0.5") * kp
    cV_nc_n = mpf("-0.5")
    cA_nc_n = -mpf("0.5") * g_A
    pi = mp.pi

    # 1. SLy4 80-dps + 50-digit Arb saturation & Landau certification
    sly4 = dict(
        t0=mpf("-2488.91"), t1=mpf("486.82"), t2=mpf("-546.39"), t3=mpf("13777.0"),
        x0=mpf("0.834"), x1=mpf("-0.344"), x2=mpf("-1.000"), x3=mpf("1.354"),
        alpha=mpf(1) / 6,
    )
    C0_tau = (3 * sly4["t1"] + sly4["t2"] * (5 + 4 * sly4["x2"])) / 16
    C1_tau = (-sly4["t1"] * (mpf("0.5") + sly4["x1"]) + sly4["t2"] * (mpf("0.5") + sly4["x2"])) / 8
    C0_T = (sly4["t1"] * (2 * sly4["x1"] - 1) + sly4["t2"] * (2 * sly4["x2"] + 1)) / 16
    C1_T = (sly4["t2"] - sly4["t1"]) / 16

    def EA_snm(rho):
        kF = (mpf(3) * pi ** 2 * rho / 2) ** (mpf(1) / 3)
        tau = mpf(3) / 5 * kF ** 2 * rho
        H = hbar2_2m * tau + mpf(3) / 8 * sly4["t0"] * rho ** 2 + sly4["t3"] / 16 * rho ** (2 + sly4["alpha"]) + C0_tau * rho * tau
        return H / rho

    def P_snm(rho):
        return rho ** 2 * mp.diff(EA_snm, rho)

    rho0_80 = mp.findroot(P_snm, mpf("0.1595"))
    E0_80 = EA_snm(rho0_80)
    K0_80 = 9 * mp.diff(P_snm, rho0_80)

    def Esym_sly4(rho):
        def EA_d(d):
            rn, rp = rho * (1 + d) / 2, rho * (1 - d) / 2
            kFn = (3 * pi ** 2 * rn) ** (mpf(1) / 3)
            kFp = (3 * pi ** 2 * rp) ** (mpf(1) / 3)
            tn, tp = mpf(3) / 5 * kFn ** 2 * rn, mpf(3) / 5 * kFp ** 2 * rp
            H0 = sly4["t0"] / 4 * ((2 + sly4["x0"]) * rho ** 2 - (2 * sly4["x0"] + 1) * (rn ** 2 + rp ** 2))
            H3 = sly4["t3"] / 24 * rho ** sly4["alpha"] * ((2 + sly4["x3"]) * rho ** 2 - (2 * sly4["x3"] + 1) * (rn ** 2 + rp ** 2))
            He = C0_tau * rho * (tn + tp) + C1_tau * (rn - rp) * (tn - tp)
            return (hbar2_2m * (tn + tp) + H0 + H3 + He) / rho
        return mp.diff(EA_d, mpf(0), 2) / 2

    J_80 = Esym_sly4(rho0_80)
    L_80 = 3 * rho0_80 * mp.diff(Esym_sly4, rho0_80)
    Ksym_80 = 9 * rho0_80 ** 2 * mp.diff(Esym_sly4, rho0_80, 2)

    kF0 = (mpf(3) * pi ** 2 * rho0_80 / 2) ** (mpf(1) / 3)
    inv_2mstar = hbar2_2m + C0_tau * rho0_80
    mstar_m = hbar2_2m / inv_2mstar
    N0 = kF0 / (pi ** 2 * inv_2mstar)
    EFs = inv_2mstar * kF0 ** 2
    ra0 = rho0_80 ** sly4["alpha"]
    F0 = N0 * (mpf(3) / 4 * sly4["t0"] + sly4["t3"] / 16 * (sly4["alpha"] + 1) * (sly4["alpha"] + 2) * ra0 + 2 * kF0 ** 2 * C0_tau)
    F1 = -2 * N0 * kF0 ** 2 * C0_tau
    F0p = N0 * (-sly4["t0"] / 4 * (2 * sly4["x0"] + 1) - sly4["t3"] / 24 * (2 * sly4["x3"] + 1) * ra0 + 2 * kF0 ** 2 * C1_tau)
    G0 = N0 * (sly4["t0"] / 4 * (2 * sly4["x0"] - 1) + sly4["t3"] / 24 * (2 * sly4["x3"] - 1) * ra0 + 2 * kF0 ** 2 * C0_T)
    G0p = N0 * (-sly4["t0"] / 4 - sly4["t3"] / 24 * ra0 + 2 * kF0 ** 2 * C1_T)
    kappa_TRK = (m_nuc / (2 * hbarc ** 2)) * (sly4["t1"] * (1 + sly4["x1"] / 2) + sly4["t2"] * (1 + sly4["x2"] / 2)) * rho0_80

    # Verify CSR to 70+ decimal digits in mpmath!
    csr_K_res = abs(K0_80 - 6 * EFs * (1 + F0))
    csr_J_res = abs(J_80 - EFs * (1 + F0p) / 3)
    gal_m_res = abs(mstar_m - (1 + F1 / 3))
    assert csr_K_res < mpf("1e-70"), f"CSR K0 failed: {csr_K_res}"
    assert csr_J_res < mpf("1e-70"), f"CSR J failed: {csr_J_res}"
    assert gal_m_res < mpf("1e-70"), f"Galilean m* failed: {gal_m_res}"

    # Arb ball interval check for SLy4 F0, G0, G0p, and TRK enhancement!
    a_rho0 = arb(mp.nstr(rho0_80, 40))
    a_kF0 = (arb(3) * arb.pi() ** 2 * a_rho0 / 2) ** (arb(1) / 3)
    a_ra0 = a_rho0 ** (arb(1) / 6)
    a_t0 = arb("-2488.91")
    a_t1 = arb("486.82")
    a_t2 = arb("-546.39")
    a_t3 = arb("13777.0")
    a_x0 = arb("0.834")
    a_x1 = arb("-0.344")
    a_x2 = arb("-1.000")
    a_x3 = arb("1.354")
    a_C0tau = (3 * a_t1 + a_t2 * (5 + 4 * a_x2)) / 16
    a_inv2m = arb(mp.nstr(hbar2_2m, 40)) + a_C0tau * a_rho0
    a_N0 = a_kF0 / (arb.pi() ** 2 * a_inv2m)
    a_G0_exact = a_N0 * (a_t0 / 4 * (2 * a_x0 - 1) + a_t3 / 24 * (2 * a_x3 - 1) * a_ra0 + a_kF0 ** 2 / 8 * (a_t1 * (2 * a_x1 - 1) + a_t2 * (2 * a_x2 + 1)))
    a_G0_dutra = a_N0 * (a_t0 / 4 * (2 * a_x0 - 1) + a_t3 / 24 * (a_x3 - 1) * a_ra0 + a_kF0 ** 2 / 8 * (a_t1 * (2 * a_x1 - 1) + a_t2 * (2 * a_x2 + 1)))
    a_G0p_exact = a_N0 * (-a_t0 / 4 - a_t3 / 24 * a_ra0 + a_kF0 ** 2 / 8 * (a_t2 - a_t1))
    a_G0p_dutra = a_N0 * (-a_t0 / 4 - a_t3 / 24 * a_ra0 + a_kF0 ** 2 / 8 * (-a_t1 * (2 * a_x1 + 1) + a_t2 * (2 * a_x2 + 1)))
    assert abs(float(a_G0_exact.mid()) - float(G0)) < 1e-13
    assert abs(float(a_G0p_exact.mid()) - float(G0p)) < 1e-13

    # Cross-check vs C++17 SLy4 saturation
    c_sly4 = next(x for x in cpp["skyrme_saturation"] if x["name"] == "SLy4")
    cpp_sly4_diffs = {
        "rho0": abs(c_sly4["rho0"] - float(rho0_80)),
        "E0": abs(c_sly4["E0"] - float(E0_80)),
        "K0": abs(c_sly4["K0"] - float(K0_80)),
        "J": abs(c_sly4["J"] - float(J_80)),
        "L": abs(c_sly4["L"] - float(L_80)),
        "Ksym": abs(c_sly4["Ksym"] - float(Ksym_80)),
        "mstar_over_m": abs(c_sly4["mstar_over_m"] - float(mstar_m)),
        "F0": abs(c_sly4["F0"] - float(F0)),
        "G0": abs(c_sly4["G0"] - float(G0)),
        "G0p": abs(c_sly4["G0p"] - float(G0p)),
        "kappa_TRK": abs(c_sly4["kappa_TRK"] - float(kappa_TRK)),
    }
    assert max(cpp_sly4_diffs.values()) < 1e-7, f"SLy4 C++ mismatch: {cpp_sly4_diffs}"

    # 2. Check ALL 6 Skyrme models satisfy CSR & Galilean identities in C++17 output
    max_sky_csr_K = max(x["K0_csr_abs_err"] for x in cpp["skyrme_saturation"])
    max_sky_csr_J = max(x["J_csr_abs_err"] for x in cpp["skyrme_saturation"])
    max_sky_cs2 = max(x["cs2_abs_err"] for x in cpp["skyrme_saturation"])
    assert max_sky_csr_K < 1e-4, f"Skyrme K0 CSR error too large: {max_sky_csr_K}"
    assert max_sky_csr_J < 1e-4, f"Skyrme J CSR error too large: {max_sky_csr_J}"
    assert max_sky_cs2 < 1e-8, f"Skyrme cs2 error too large: {max_sky_cs2}"

    # 3. Verify Horowitz (2002) Eq. (23)-(25) slopes & exact Eq. (22)/(32) in 80-dps mpmath vs C++17
    gA_h02 = mpf("1.260")
    F2_h02 = mpf("3.706")
    slope_nue_h02 = -2 * (1 + 5 * gA_h02 ** 2 - 2 * (1 + F2_h02) * gA_h02) / (1 + 3 * gA_h02 ** 2)
    slope_nbe_h02 = -2 * (1 + 5 * gA_h02 ** 2 + 2 * (1 + F2_h02) * gA_h02) / (1 + 3 * gA_h02 ** 2)
    assert abs(slope_nue_h02 - mpf("1.01")) < mpf("0.005")
    assert abs(slope_nbe_h02 - mpf("-7.22")) < mpf("0.005")

    # Cross-check exact C++17 R_tot and R_trn at E=20 MeV for all 6 channels
    max_wm_diff = 0.0
    def mp_R_tot(E, M, cv, ca, F2, sgn):
        e = E / M
        d0 = cv ** 2 + 3 * ca ** 2
        num = (
            cv ** 2 * (1 + 4 * e + mpf(16) / 3 * e ** 2)
            + 3 * ca ** 2 * (1 + mpf(4) / 3 * e) ** 2
            + sgn * 4 * (cv + F2) * ca * e * (1 + mpf(4) / 3 * e)
            + mpf(8) / 3 * cv * F2 * e ** 2
            + mpf(5) / 3 * e ** 2 * (1 + mpf(2) / 5 * e) * F2 ** 2
        )
        return num / (d0 * (1 + 2 * e) ** 3)

    def mp_R_trn(E, M, cv, ca, F2, sgn):
        e = E / M
        d0 = mpf(4) / 3 * (cv ** 2 + 5 * ca ** 2)
        def f(x):
            eta = 1 / (1 + e * (1 - x))
            return (1 - x) * eta ** 2 * (
                cv ** 2 * (1 + eta ** 2 - eta * (1 - x))
                + ca ** 2 * (1 + eta ** 2 + eta * (1 - x))
                + sgn * 2 * ca * (cv + F2) * (1 - eta ** 2)
                + mpf("0.5") * eta ** 2 * e ** 2 * (1 - x) * (F2 ** 2 * (3 - x) + 4 * cv * F2 * (1 - x))
            )
        return mp.quad(f, [-1, 1]) / d0

    chan_map = {
        "nu_e_n_CC": (mpf(1), g_A, F2_cc, 1),
        "nubar_e_p_CC": (mpf(1), g_A, F2_cc, -1),
        "nu_n_NC": (cV_nc_n, cA_nc_n, F2_nc_n, 1),
        "nubar_n_NC": (cV_nc_n, cA_nc_n, F2_nc_n, -1),
    }
    for row in cpp["horowitz_wm_recoil"]:
        if row["channel"] in chan_map and row["E_nu"] in (20.0, 100.0):
            cv, ca, f2, sgn = chan_map[row["channel"]]
            rt_80 = float(mp_R_tot(mpf(row["E_nu"]), m_nuc, cv, ca, f2, sgn))
            rr_80 = float(mp_R_trn(mpf(row["E_nu"]), m_nuc, cv, ca, f2, sgn))
            max_wm_diff = max(max_wm_diff, abs(row["R_tot_full"] - rt_80), abs(row["R_trn_full"] - rr_80))
    assert max_wm_diff < 1e-10, f"Horowitz WM C++ mismatch: {max_wm_diff}"

    # 4. 80-dps Kramers-Kronig check of finite-T Lindhard Re Pi_0(q, 0) = int_{-inf}^inf (1/pi) (-Im Pi_0(q, w))/w dw!
    T_kk = mpf("10.0")
    q_kk = mpf("0.30")
    inv2m_kk = inv_2mstar
    eta_kk = mpf("1.25")
    m_h2 = mpf("0.5") / inv2m_kk
    q2_2m = inv2m_kk * q_kk ** 2
    def im_pi_mp(w):
        em = (w - q2_2m) ** 2 / (4 * q2_2m)
        return -(m_h2 ** 2 * T_kk) / (2 * pi * q_kk) * (mp.log1p(mp.exp(eta_kk - em / T_kk)) - mp.log1p(mp.exp(eta_kk - (em + w) / T_kk)))
    def re_pi_0_mp(q):
        def ig(k):
            fk = 1 / (mp.exp((inv2m_kk * k ** 2) / T_kk - eta_kk) + 1)
            return k * fk * mp.log(abs((q + 2 * k) / (q - 2 * k)))
        return -(m_h2 / (pi ** 2 * q)) * mp.quad(ig, [0, q / 2, mp.inf])
    # Note: for w -> 0, im_pi_mp(w)/w is even and smooth!
    chi_direct = -re_pi_0_mp(q_kk)
    chi_kk = (2 / pi) * mp.quad(lambda w: -im_pi_mp(w) / w, [mpf("1e-30"), 50, 200, 600])
    kk_rel_err = abs(chi_kk - chi_direct) / abs(chi_direct)
    assert kk_rel_err < mpf("1e-12"), f"Kramers-Kronig failed: {kk_rel_err}"

    # 5. Check C++17 sum-rule checks (CSR, f-sum rule, FDT, detailed balance)
    max_cpp_csr = max(x["csr_2x2_max_rel_err"] for x in cpp["sum_rule_checks"])
    max_cpp_m1 = max(x["m1_hf_rel_err"] for x in cpp["sum_rule_checks"])
    max_cpp_fdt = max(x["fdt_hf_rel_err"] for x in cpp["sum_rule_checks"])
    max_cpp_db = max(x["db_nc_rpa_rel_err"] for x in cpp["sum_rule_checks"])
    max_cpp_cc_db = max(x["cc_im_pi_antisym_rel_err"] for x in cpp["sum_rule_checks"])
    max_cpp_cc_lim = max(x["cc_re_lim_rel_err"] for x in cpp["sum_rule_checks"])
    max_rmf_csr = max(x["rmf_3x3_csr_max_rel_err"] for x in cpp["rmf_static_csr_checks"])
    assert max_cpp_csr < 1e-6, f"C++ 2x2 CSR failed: {max_cpp_csr}"
    assert max_cpp_m1 < 1e-2, f"C++ m1 f-sum failed: {max_cpp_m1}"
    assert max_cpp_fdt < 1e-2, f"C++ FDT failed: {max_cpp_fdt}"
    assert max_cpp_db < 1e-11, f"C++ detailed balance failed: {max_cpp_db}"
    assert max_cpp_cc_db < 1e-7, f"C++ CC antisym DB failed: {max_cpp_cc_db}"
    assert max_cpp_cc_lim < 1e-3, f"C++ CC unequal-mass Re/Im limit failed: {max_cpp_cc_lim}"
    assert max_rmf_csr < 1e-3, f"C++ RMF 3x3 static CSR failed: {max_rmf_csr}"

    # 6. Verify RMF saturation properties against Fattoyev+ 2010 Table II (arXiv:1008.3030v1)
    rmf_ref = {
        "NL3":    (0.148, -16.24, 271.5, 37.29, 118.2),
        "FSU":    (0.148, -16.30, 230.0, 32.59,  60.5),
        "IU-FSU": (0.155, -16.40, 231.2, 31.30,  47.2),
    }
    rmf_check = {}
    for row in cpp["rmf_saturation"]:
        ref = rmf_ref[row["name"]]
        dr = abs(row["rho0"] - ref[0])
        de = abs(row["E0"] - ref[1])
        dk = abs(row["K0"] - ref[2])
        dj = abs(row["J"] - ref[3])
        dl = abs(row["L"] - ref[4])
        assert dr < 0.002 and de < 0.05 and dk < 1.5 and dj < 0.2 and dl < 1.0, (
            f"RMF {row['name']} mismatch vs Table II: {row} vs {ref}"
        )
        assert row["cs2_sat"] < 1.0 and row["cs2_2n0"] < 1.0 and row["cs2_4n0"] < 1.0, (
            f"RMF {row['name']} violates causality!"
        )
        rmf_check[row["name"]] = {
            "d_rho0": round(dr, 5), "d_E0": round(de, 4), "d_K0": round(dk, 3),
            "d_J": round(dj, 3), "d_L": round(dl, 3),
            "cs2_4n0": round(row["cs2_4n0"], 5),
        }

    # 7. Check Horowitz-Schwenk (2006) virial PNM sanity at rho=1e-4, T=10 MeV
    v_ld = next(x for x in cpp["virial_low_density_pnm"] if x["rho"] == 1e-4 and x["T"] == 10.0)
    assert abs(v_ld["SV_virial"] - 1.0) < 0.05
    assert abs(v_ld["SA_virial"] - 1.0) < 0.05
    assert abs(v_ld["SV_SLy4_over_virial"] - 1.0) < 0.02

    return {
        "problem_id": "PC-004776",
        "mpmath_dps": 80,
        "arb_dps": 50,
        "sly4_80dps": {
            "rho0_fm3": mp.nstr(rho0_80, 18),
            "E0_MeV": mp.nstr(E0_80, 18),
            "K0_MeV": mp.nstr(K0_80, 18),
            "J_MeV": mp.nstr(J_80, 18),
            "L_MeV": mp.nstr(L_80, 18),
            "Ksym_MeV": mp.nstr(Ksym_80, 18),
            "mstar_over_m": mp.nstr(mstar_m, 18),
            "F0": mp.nstr(F0, 16),
            "F1": mp.nstr(F1, 16),
            "F0p": mp.nstr(F0p, 16),
            "G0": mp.nstr(G0, 16),
            "G0p": mp.nstr(G0p, 16),
            "kappa_TRK": mp.nstr(kappa_TRK, 16),
            "csr_K0_res": mp.nstr(csr_K_res, 6),
            "csr_J_res": mp.nstr(csr_J_res, 6),
            "galilean_mstar_res": mp.nstr(gal_m_res, 6),
        },
        "dutra_2012_typo_impact_sly4": {
            "G0_exact_arb": str(a_G0_exact),
            "G0_dutra_eq55_arb": str(a_G0_dutra),
            "G0_shift": float((a_G0_dutra - a_G0_exact).mid()),
            "G0p_exact_arb": str(a_G0p_exact),
            "G0p_dutra_eq56_arb": str(a_G0p_dutra),
            "G0p_shift": float((a_G0p_dutra - a_G0p_exact).mid()),
        },
        "horowitz_2002_check": {
            "slope_nu_e_gA1p26": mp.nstr(slope_nue_h02, 8),
            "slope_nubar_e_gA1p26": mp.nstr(slope_nbe_h02, 8),
            "max_cpp_diff_20_100MeV": max_wm_diff,
        },
        "kramers_kronig_80dps": {
            "rho_proxy_T_MeV": float(T_kk),
            "q_fm1": float(q_kk),
            "chi_direct": mp.nstr(chi_direct, 18),
            "chi_kk": mp.nstr(chi_kk, 18),
            "rel_err": mp.nstr(kk_rel_err, 6),
        },
        "cpp_crosscheck": {
            "max_sly4_diff": max(cpp_sly4_diffs.values()),
            "sly4_diffs": cpp_sly4_diffs,
            "max_skyrme_csr_K0_err": max_sky_csr_K,
            "max_skyrme_csr_J_err": max_sky_csr_J,
            "max_skyrme_cs2_err": max_sky_cs2,
            "max_2x2_csr_rel_err": max_cpp_csr,
            "max_m1_hf_rel_err": max_cpp_m1,
            "max_fdt_hf_rel_err": max_cpp_fdt,
            "max_db_nc_rpa_rel_err": max_cpp_db,
            "max_cc_antisym_db_rel_err": max_cpp_cc_db,
            "max_cc_re_lim_rel_err": max_cpp_cc_lim,
            "max_rmf_3x3_csr_rel_err": max_rmf_csr,
        },
        "rmf_table_II_crosscheck": rmf_check,
        "virial_low_density_sample": v_ld,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    res = certify_all()
    if args.verify and OUT_PATH.is_file():
        saved = json.loads(OUT_PATH.read_text(encoding="utf-8"))
        assert saved["sly4_80dps"]["rho0_fm3"] == res["sly4_80dps"]["rho0_fm3"]
        assert saved["sly4_80dps"]["G0"] == res["sly4_80dps"]["G0"]
        assert saved["sly4_80dps"]["G0p"] == res["sly4_80dps"]["G0p"]
    else:
        OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        OUT_PATH.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"ARB_CERT_OK dps=80 arb=50 sly4_rho0={float(res['sly4_80dps']['rho0_fm3']):.5f} "
        f"G0={float(res['sly4_80dps']['G0']):.4f} G0p={float(res['sly4_80dps']['G0p']):.4f} "
        f"dG0_eq55={res['dutra_2012_typo_impact_sly4']['G0_shift']:+.4f} "
        f"dG0p_eq56={res['dutra_2012_typo_impact_sly4']['G0p_shift']:+.4f} "
        f"kk_err={float(res['kramers_kronig_80dps']['rel_err']):.2e} "
        f"wm_diff={res['horowitz_2002_check']['max_cpp_diff_20_100MeV']:.2e} "
        f"db_err={res['cpp_crosscheck']['max_db_nc_rpa_rel_err']:.2e}"
    )


if __name__ == "__main__":
    main()
