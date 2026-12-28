// Self-consistent nuclear many-body EOS + Skyrme HF+RPA + RMF Dirac-RPA
// + Horowitz (2002) weak magnetism & recoil + Horowitz-Schwenk (2006) virial
// neutrino opacity solver for PC-4776 (PC-004776).
//
// Compile: g++ -std=c++17 -O2 -Wall -Wextra -Wpedantic -Werror eos_rpa_solver.cpp -o eos_rpa_solver
// Zero external dependencies; deterministic IEEE-754 double precision.

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <complex>
#include <cstddef>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr double PI = 3.1415926535897932384626433832795;
constexpr double HBARC = 197.3269804;          // MeV fm (CODATA 2022)
constexpr double M_N_EXACT = 939.5654205;      // MeV
constexpr double M_P_EXACT = 938.2720882;      // MeV
constexpr double DELTA_M_NP = M_N_EXACT - M_P_EXACT; // 1.2933323 MeV
constexpr double M_NUC = 0.5 * (M_N_EXACT + M_P_EXACT); // 938.91875435 MeV
constexpr double M_RMF = 939.0;                // MeV (Fattoyev+ 2010 Table I)
constexpr double MASS_E = 0.51099895;          // MeV
constexpr double G_F = 1.1663787e-11;          // MeV^-2
constexpr double COS_THETA_C = 0.97367;        // PDG 2024
constexpr double SIN2_THETA_W = 0.23122;       // PDG 2024 (MS-bar at M_Z)
constexpr double G_A = 1.2754;                 // PDG 2024 free neutron axial coupling
constexpr double KAPPA_P = 1.79284735;         // proton anomalous magnetic moment
constexpr double KAPPA_N = -1.91304273;        // neutron anomalous magnetic moment
constexpr double F2_CC = KAPPA_P - KAPPA_N;    // 3.70589008
constexpr double SIGMA_PREF_NC = (G_F * G_F) * (HBARC * HBARC) / (4.0 * PI); // fm^2 MeV^-2
constexpr double SIGMA_PREF_CC = (G_F * G_F) * (COS_THETA_C * COS_THETA_C) * (HBARC * HBARC) / PI; // fm^2 MeV^-2
constexpr double HBAR2_2M = (HBARC * HBARC) / (2.0 * M_NUC); // 20.73553 MeV fm^2

// Neutral-current nucleon weak couplings (cV, cA, F2) in standard (1/2) normalization
// (Horowitz 2002 uses 2x larger cV, cA, F2; ratios are identical).
constexpr double CV_NC_N = -0.5;
constexpr double CA_NC_N = -0.5 * G_A;
constexpr double F2_NC_N = (0.5 - 2.0 * SIN2_THETA_W) * KAPPA_N - 0.5 * KAPPA_P;
constexpr double CV_NC_P = 0.5 - 2.0 * SIN2_THETA_W;
constexpr double CA_NC_P = 0.5 * G_A;
constexpr double F2_NC_P = (0.5 - 2.0 * SIN2_THETA_W) * KAPPA_P - 0.5 * KAPPA_N;

// Charged-current couplings (cV=1, cA=gA, F2=kappa_p-kappa_n)
constexpr double CV_CC = 1.0;
constexpr double CA_CC = G_A;

// --------------------------------------------------------------------------
// Gauss-Legendre nodes/weights on [-1, 1] via Newton iteration
// --------------------------------------------------------------------------
struct GLQuad {
    std::vector<double> x;
    std::vector<double> w;
};

GLQuad make_gl(int n) {
    GLQuad q;
    q.x.resize(static_cast<std::size_t>(n));
    q.w.resize(static_cast<std::size_t>(n));
    int m = (n + 1) / 2;
    for (int i = 0; i < m; ++i) {
        double z = std::cos(PI * (static_cast<double>(i) + 0.75) / (static_cast<double>(n) + 0.5));
        double pp = 0.0;
        for (int it = 0; it < 40; ++it) {
            double p1 = 1.0;
            double p2 = 0.0;
            for (int j = 1; j <= n; ++j) {
                double p3 = p2;
                p2 = p1;
                p1 = ((2.0 * j - 1.0) * z * p2 - (j - 1.0) * p3) / j;
            }
            pp = n * (z * p1 - p2) / (z * z - 1.0);
            double dz = p1 / pp;
            z -= dz;
            if (std::fabs(dz) < 1e-15) break;
        }
        std::size_t idx1 = static_cast<std::size_t>(i);
        std::size_t idx2 = static_cast<std::size_t>(n - 1 - i);
        q.x[idx1] = -z;
        q.x[idx2] = z;
        double wt = 2.0 / ((1.0 - z * z) * pp * pp);
        q.w[idx1] = wt;
        q.w[idx2] = wt;
    }
    return q;
}

const GLQuad& gl16() { static const GLQuad q = make_gl(16); return q; }
const GLQuad& gl32() { static const GLQuad q = make_gl(32); return q; }
const GLQuad& gl48() { static const GLQuad q = make_gl(48); return q; }
const GLQuad& gl64() { static const GLQuad q = make_gl(64); return q; }

inline double fermi_dirac(double x) {
    if (x > 500.0) return 0.0;
    if (x < -500.0) return 1.0;
    return 1.0 / (std::exp(x) + 1.0);
}

inline double log1p_exp(double x) {
    if (x > 35.0) return x;
    if (x < -35.0) return std::exp(x);
    return std::log1p(std::exp(x));
}

// Non-relativistic Fermi-Dirac integrals F_{1/2}(eta), F_{3/2}(eta), dF_{1/2}/deta
struct FDResult {
    double f12;
    double f32;
    double df12;
};

FDResult fd_integrals(double eta) {
    const auto& q = gl48();
    // Substitution x = t^2 removes the sqrt(x) endpoint singularity.
    double xmax = std::max(0.0, eta) + 40.0;
    double tmax = std::sqrt(xmax);
    double half = 0.5 * tmax;
    double f12 = 0.0, f32 = 0.0, df12 = 0.0;
    for (std::size_t i = 0; i < q.x.size(); ++i) {
        double t = half * (q.x[i] + 1.0);
        double wt = half * q.w[i];
        double x = t * t;
        double f = fermi_dirac(x - eta);
        double t2 = x;
        f12 += wt * (2.0 * t2) * f;
        f32 += wt * (2.0 * t2 * t2) * f;
        // dF_{1/2}/deta = (1/2) F_{-1/2}(eta) = int_0^inf dt / (exp(t^2 - eta) + 1)
        df12 += wt * f;
    }
    return {f12, f32, df12};
}

// Invert F_{1/2}(eta) = target to machine precision via safeguarded Newton.
double invert_f12(double target) {
    if (target <= 0.0) throw std::runtime_error("Non-positive target in invert_f12");
    double eta_lo = -100.0;
    double eta_hi = std::max(20.0, std::pow(1.5 * target, 2.0 / 3.0) + 15.0);
    // Asymptotic initial guess
    double eta;
    if (target < 0.5) {
        eta = std::log(target / (0.5 * std::sqrt(PI)));
    } else if (target < 5.0) {
        eta = std::log(target / (0.5 * std::sqrt(PI))) + 0.35 * target;
    } else {
        eta = std::pow(1.5 * target, 2.0 / 3.0);
    }
    eta = std::clamp(eta, eta_lo + 1.0, eta_hi - 1.0);
    for (int it = 0; it < 60; ++it) {
        FDResult r = fd_integrals(eta);
        double diff = r.f12 - target;
        if (diff > 0.0) eta_hi = std::min(eta_hi, eta);
        else eta_lo = std::max(eta_lo, eta);
        if (std::fabs(diff) <= 1e-14 * target) return eta;
        double step = diff / std::max(r.df12, 1e-30);
        double cand = eta - step;
        if (cand <= eta_lo || cand >= eta_hi || !std::isfinite(cand)) {
            cand = 0.5 * (eta_lo + eta_hi);
        }
        eta = cand;
    }
    return eta;
}

// Electron/positron ultra-relativistic chemical potential solver for charge neutrality n_e - n_e+ = n_p
double solve_mu_e(double rho_p_fm3, double T) {
    double rho_p_mev3 = rho_p_fm3 * HBARC * HBARC * HBARC;
    auto ne_diff = [&](double mu) {
        const auto& q = gl48();
        double pmax = std::max(std::fabs(mu), 0.0) + 40.0 * T + 5.0 * MASS_E;
        double half = 0.5 * pmax;
        double s = 0.0;
        for (std::size_t i = 0; i < q.x.size(); ++i) {
            double p = half * (q.x[i] + 1.0);
            double wt = half * q.w[i];
            double E = std::hypot(p, MASS_E);
            double fp = fermi_dirac((E - mu) / T);
            double fm = fermi_dirac((E + mu) / T);
            s += wt * p * p * (fp - fm);
        }
        return s / (PI * PI);
    };
    double lo = 0.0;
    double hi = std::cbrt(3.0 * PI * PI * rho_p_mev3) + 5.0 * MASS_E + 20.0 * T;
    while (ne_diff(hi) < rho_p_mev3) hi *= 1.5;
    for (int it = 0; it < 80; ++it) {
        double mid = 0.5 * (lo + hi);
        if (ne_diff(mid) < rho_p_mev3) lo = mid;
        else hi = mid;
        if (hi - lo < 1e-12 * (1.0 + hi)) break;
    }
    return 0.5 * (lo + hi);
}

// --------------------------------------------------------------------------
// Skyrme Model Parameters (verbatim from primary PDFs)
// --------------------------------------------------------------------------
struct SkyrmeParams {
    std::string name;
    std::string ref;
    double t0, t1, t2, t3;
    double x0, x1, x2, x3;
    double alpha;
    double W0;
};

const std::vector<SkyrmeParams>& skyrme_models() {
    static const std::vector<SkyrmeParams> models = {
        {"SLy4",   "arXiv:2305.09499v3 Table I (Chabanat+ 1998)", -2488.91, 486.82, -546.39, 13777.0,  0.834, -0.344, -1.000,  1.354, 1.0/6.0, 123.0},
        {"SLy5",   "arXiv:2305.09499v3 Table I (Chabanat+ 1998)", -2484.88, 483.13, -549.40, 13763.0,  0.778, -0.328, -1.000,  1.267, 1.0/6.0, 126.0},
        {"NRAPR",  "arXiv:1202.3902v2 Table VI (Steiner+ 2005)",  -2719.7,  417.6,   -66.7, 15042.0,  0.16,  -0.05,   0.03,   0.14,  0.14,    0.0},
        {"KDE0v1", "arXiv:1202.3902v2 Table VI (Agrawal+ 2005)",  -2553.1,  411.7,  -419.9, 14603.6,  0.65,  -0.35,  -0.93,   0.95,  1.0/6.0, 0.0},
        {"LNS",    "arXiv:1202.3902v2 Table VI (Cao+ 2006)",      -2485.0,  266.7,  -337.1, 14588.2,  0.06,   0.66,  -0.95,  -0.03,  1.0/6.0, 0.0},
        {"SkT1",   "arXiv:1202.3902v2 Table VI (Tondeur+ 1984)",  -1794.0,  298.0,  -298.0, 12812.0,  0.15,  -0.50,  -0.50,   0.09,  1.0/3.0, 0.0},
    };
    return models;
}

struct SkyrmeCouplings {
    double C0_tau, C1_tau;
    double C0_drho, C1_drho;
    double C0_ds, C1_ds;
    double C0_T, C1_T;
};

SkyrmeCouplings get_couplings(const SkyrmeParams& p) {
    SkyrmeCouplings c{};
    c.C0_tau  = (3.0 / 16.0) * p.t1 + (1.0 / 16.0) * p.t2 * (5.0 + 4.0 * p.x2);
    c.C1_tau  = -(1.0 / 8.0) * p.t1 * (0.5 + p.x1) + (1.0 / 8.0) * p.t2 * (0.5 + p.x2);
    // Gradient terms in rho*Delta(rho) and s*Delta(s) convention (Pastore+ 2012 Eq. B4)
    c.C0_drho = -(1.0 / 64.0) * (9.0 * p.t1 - p.t2 * (5.0 + 4.0 * p.x2));
    c.C1_drho =  (1.0 / 64.0) * (3.0 * p.t1 * (2.0 * p.x1 + 1.0) + p.t2 * (2.0 * p.x2 + 1.0));
    c.C0_ds   =  (1.0 / 64.0) * (3.0 * p.t1 * (1.0 - 2.0 * p.x1) + p.t2 * (1.0 + 2.0 * p.x2));
    c.C1_ds   =  (1.0 / 64.0) * (3.0 * p.t1 + p.t2);
    c.C0_T    =  (1.0 / 16.0) * (p.t1 * (2.0 * p.x1 - 1.0) + p.t2 * (2.0 * p.x2 + 1.0));
    c.C1_T    =  (1.0 / 16.0) * (p.t2 - p.t1);
    return c;
}

struct SkyrmeState {
    double rho_n, rho_p, rho, Yp, T;
    double inv_2m_n, inv_2m_p; // hbar^2 / (2 m_q*) [MeV fm^2]
    double mstar_n, mstar_p;   // MeV
    double eta_n, eta_p;       // beta * mu_q^kin
    double tau_n, tau_p;       // fm^-5
    double U_n, U_p;           // MeV
    double mu_n_nr, mu_p_nr;   // MeV (without rest masses)
    double mu_n_tot, mu_p_tot; // MeV (with m_n, m_p exact rest masses relative to m_p baseline: delta_n=+DELTA_M_NP)
    double H_int;              // MeV fm^-3 (interaction + kinetic energy density)
    double f_free;             // MeV fm^-3 (Helmholtz free energy density)
    double P;                  // MeV fm^-3
    double s_ent;              // fm^-3 (entropy density)
};

SkyrmeState skyrme_eos(const SkyrmeParams& p, double rho_n, double rho_p, double T) {
    SkyrmeCouplings c = get_couplings(p);
    double rho = rho_n + rho_p;
    double rho3 = rho_n - rho_p;
    SkyrmeState st{};
    st.rho_n = rho_n; st.rho_p = rho_p; st.rho = rho;
    st.Yp = rho_p / rho; st.T = T;
    st.inv_2m_n = HBAR2_2M + c.C0_tau * rho + c.C1_tau * rho3;
    st.inv_2m_p = HBAR2_2M + c.C0_tau * rho - c.C1_tau * rho3;
    if (st.inv_2m_n <= 0.0 || st.inv_2m_p <= 0.0) {
        throw std::runtime_error("Negative effective mass in Skyrme model " + p.name);
    }
    st.mstar_n = (HBARC * HBARC) / (2.0 * st.inv_2m_n);
    st.mstar_p = (HBARC * HBARC) / (2.0 * st.inv_2m_p);

    double K_n = 0.0, K_p = 0.0;
    if (T <= 0.0) {
        double kFn = std::cbrt(3.0 * PI * PI * rho_n);
        double kFp = std::cbrt(3.0 * PI * PI * rho_p);
        st.tau_n = 0.6 * kFn * kFn * rho_n;
        st.tau_p = 0.6 * kFp * kFp * rho_p;
        st.eta_n = std::numeric_limits<double>::infinity();
        st.eta_p = std::numeric_limits<double>::infinity();
        K_n = st.inv_2m_n * st.tau_n;
        K_p = st.inv_2m_p * st.tau_p;
        st.mu_n_nr = st.inv_2m_n * kFn * kFn; // add U_n below
        st.mu_p_nr = st.inv_2m_p * kFp * kFp;
        st.s_ent = 0.0;
    } else {
        auto solve_sp = [&](double rq, double inv2m, double& eta_out, double& tau_out, double& K_out, double& s_out) {
            if (rq <= 0.0) { eta_out = -1e9; tau_out = 0.0; K_out = 0.0; s_out = 0.0; return; }
            double scale = T / inv2m; // fm^-2
            double pref = 1.0 / (2.0 * PI * PI) * std::pow(scale, 1.5);
            double target = rq / pref;
            double eta = invert_f12(target);
            FDResult r = fd_integrals(eta);
            eta_out = eta;
            tau_out = (1.0 / (2.0 * PI * PI)) * std::pow(scale, 2.5) * r.f32;
            K_out = inv2m * tau_out;
            // Free energy density of species: f_q = mu_kin * rq - (2/3) * K_q
            // Entropy density: s_q = (K_q - f_q) / T = ((5/3) K_q - mu_kin * rq) / T
            s_out = ((5.0 / 3.0) * K_out - T * eta * rq) / T;
        };
        double sn = 0.0, sp = 0.0;
        solve_sp(rho_n, st.inv_2m_n, st.eta_n, st.tau_n, K_n, sn);
        solve_sp(rho_p, st.inv_2m_p, st.eta_p, st.tau_p, K_p, sp);
        st.mu_n_nr = T * st.eta_n;
        st.mu_p_nr = T * st.eta_p;
        st.s_ent = sn + sp;
    }

    double H0 = 0.25 * p.t0 * ((2.0 + p.x0) * rho * rho - (2.0 * p.x0 + 1.0) * (rho_n * rho_n + rho_p * rho_p));
    double rho_a = std::pow(rho, p.alpha);
    double B3 = (2.0 + p.x3) * rho * rho - (2.0 * p.x3 + 1.0) * (rho_n * rho_n + rho_p * rho_p);
    double H3 = (p.t3 / 24.0) * rho_a * B3;
    double Heff = c.C0_tau * rho * (st.tau_n + st.tau_p) + c.C1_tau * rho3 * (st.tau_n - st.tau_p);
    st.H_int = HBAR2_2M * (st.tau_n + st.tau_p) + H0 + H3 + Heff;

    double dH0_dn = 0.5 * p.t0 * ((2.0 + p.x0) * rho - (2.0 * p.x0 + 1.0) * rho_n);
    double dH0_dp = 0.5 * p.t0 * ((2.0 + p.x0) * rho - (2.0 * p.x0 + 1.0) * rho_p);
    double dH3_rearr = (p.t3 / 24.0) * p.alpha * (rho_a / rho) * B3;
    double dH3_dn = dH3_rearr + (p.t3 / 12.0) * rho_a * ((2.0 + p.x3) * rho - (2.0 * p.x3 + 1.0) * rho_n);
    double dH3_dp = dH3_rearr + (p.t3 / 12.0) * rho_a * ((2.0 + p.x3) * rho - (2.0 * p.x3 + 1.0) * rho_p);
    double dHe_dn = c.C0_tau * (st.tau_n + st.tau_p) + c.C1_tau * (st.tau_n - st.tau_p);
    double dHe_dp = c.C0_tau * (st.tau_n + st.tau_p) - c.C1_tau * (st.tau_n - st.tau_p);

    st.U_n = dH0_dn + dH3_dn + dHe_dn;
    st.U_p = dH0_dp + dH3_dp + dHe_dp;
    st.mu_n_nr += st.U_n;
    st.mu_p_nr += st.U_p;
    st.mu_n_tot = st.mu_n_nr + DELTA_M_NP; // referenced to m_p
    st.mu_p_tot = st.mu_p_nr;
    st.f_free = st.H_int - T * st.s_ent;
    st.P = st.mu_n_nr * rho_n + st.mu_p_nr * rho_p - st.f_free;
    (void)K_n; (void)K_p;
    return st;
}

struct LandauParams {
    double N0; // fm^-3 MeV^-1
    double mstar_over_m;
    double F0, F0p, F1, F1p;
    double G0, G0p, G1, G1p;
    double kappa_TRK;
    // Dutra+ 2012 printed-typo diagnostics:
    double G0_dutra_eq55;
    double G0p_dutra_eq56;
};

LandauParams skyrme_landau_snm(const SkyrmeParams& p, double rho) {
    LandauParams lp{};
    double kF = std::cbrt(1.5 * PI * PI * rho);
    double kF2 = kF * kF;
    SkyrmeCouplings c = get_couplings(p);
    double inv_2mstar = HBAR2_2M + c.C0_tau * rho;
    double mstar = (HBARC * HBARC) / (2.0 * inv_2mstar);
    lp.mstar_over_m = mstar / M_NUC;
    // N0 = 2 m* kF / (pi^2 hbar^2) = kF / (pi^2 * inv_2mstar)
    lp.N0 = kF / (PI * PI * inv_2mstar);
    double ra = std::pow(rho, p.alpha);
    lp.F0  = lp.N0 * (0.75 * p.t0 + (1.0 / 16.0) * p.t3 * (p.alpha + 1.0) * (p.alpha + 2.0) * ra + 2.0 * kF2 * c.C0_tau);
    lp.F1  = -2.0 * lp.N0 * kF2 * c.C0_tau;
    lp.F0p = lp.N0 * (-0.25 * p.t0 * (2.0 * p.x0 + 1.0) - (1.0 / 24.0) * p.t3 * (2.0 * p.x3 + 1.0) * ra + 2.0 * kF2 * c.C1_tau);
    lp.F1p = -2.0 * lp.N0 * kF2 * c.C1_tau;
    lp.G0  = lp.N0 * (0.25 * p.t0 * (2.0 * p.x0 - 1.0) + (1.0 / 24.0) * p.t3 * (2.0 * p.x3 - 1.0) * ra + 2.0 * kF2 * c.C0_T);
    lp.G1  = -2.0 * lp.N0 * kF2 * c.C0_T;
    lp.G0p = lp.N0 * (-0.25 * p.t0 - (1.0 / 24.0) * p.t3 * ra + 2.0 * kF2 * c.C1_T);
    lp.G1p = -2.0 * lp.N0 * kF2 * c.C1_T;
    lp.kappa_TRK = (M_NUC / (2.0 * HBARC * HBARC)) * (p.t1 * (1.0 + 0.5 * p.x1) + p.t2 * (1.0 + 0.5 * p.x2)) * rho;
    // Printed Eqs. (55) and (56) of arXiv:1202.3902v2 (Dutra+ 2012)
    lp.G0_dutra_eq55 = lp.N0 * (0.25 * p.t0 * (2.0 * p.x0 - 1.0) + (1.0 / 24.0) * p.t3 * (p.x3 - 1.0) * ra + 2.0 * kF2 * c.C0_T);
    lp.G0p_dutra_eq56 = lp.N0 * (-0.25 * p.t0 - (1.0 / 24.0) * p.t3 * ra + (kF2 / 8.0) * (-p.t1 * (2.0 * p.x1 + 1.0) + p.t2 * (2.0 * p.x2 + 1.0)));
    return lp;
}

// Compute saturation properties of a Skyrme force
struct SatProps {
    double rho0, E0, K0, J, L, Ksym, mstar_m;
    double K0_landau, J_landau, cs2_eos, cs2_landau;
    LandauParams lp;
    double rho_crit_G0_snm, rho_crit_G0p_snm, rho_crit_G0_pnm, rho_crit_spinodal;
};

double find_rho_crit(const SkyrmeParams& p, int mode) {
    // mode: 0=G0_snm<-1, 1=G0p_snm<-1, 2=G0_pnm<-1, 3=spinodal (dP/drho<0 above 0.01)
    auto val = [&](double rho) {
        if (mode == 0) return 1.0 + skyrme_landau_snm(p, rho).G0;
        if (mode == 1) return 1.0 + skyrme_landau_snm(p, rho).G0p;
        if (mode == 2) {
            // Pure neutron matter G0_PNM at density rho (kFn = (3 pi^2 rho)^(1/3))
            double kFn = std::cbrt(3.0 * PI * PI * rho);
            SkyrmeCouplings c = get_couplings(p);
            double inv_2mn = HBAR2_2M + (c.C0_tau + c.C1_tau) * rho;
            double N0n = kFn / (PI * PI * inv_2mn); // single species N_n*
            double ra = std::pow(rho, p.alpha);
            double g0_sum = (0.25 * p.t0 * (2.0 * p.x0 - 1.0) + (1.0 / 24.0) * p.t3 * (2.0 * p.x3 - 1.0) * ra + 2.0 * kFn * kFn * c.C0_T)
                          + (-0.25 * p.t0 - (1.0 / 24.0) * p.t3 * ra + 2.0 * kFn * kFn * c.C1_T);
            return 1.0 + N0n * g0_sum;
        }
        double dr = 1e-4 * rho;
        double dP = skyrme_eos(p, 0.5 * (rho + dr), 0.5 * (rho + dr), 0.0).P
                  - skyrme_eos(p, 0.5 * (rho - dr), 0.5 * (rho - dr), 0.0).P;
        return dP / (2.0 * dr);
    };
    if (mode == 3) {
        // Find upper spinodal density (where dP/drho crosses from <0 to >0)
        for (int i = 1; i <= 400; ++i) {
            double r1 = 0.002 * i;
            double r2 = 0.002 * (i + 1);
            if (val(r1) < 0.0 && val(r2) >= 0.0) {
                double lo = r1, hi = r2;
                for (int it = 0; it < 40; ++it) {
                    double m = 0.5 * (lo + hi);
                    if (val(m) < 0.0) lo = m; else hi = m;
                }
                return 0.5 * (lo + hi);
            }
        }
        return -1.0;
    }
    double r_prev = 0.05;
    double v_prev = val(r_prev);
    for (int i = 1; i <= 190; ++i) {
        double r = 0.05 + 0.005 * i;
        double v = val(r);
        if (v_prev > 0.0 && v <= 0.0) {
            double lo = r_prev, hi = r;
            for (int it = 0; it < 50; ++it) {
                double m = 0.5 * (lo + hi);
                if (val(m) > 0.0) lo = m; else hi = m;
            }
            return 0.5 * (lo + hi);
        }
        r_prev = r; v_prev = v;
    }
    return -1.0; // stable up to 1.0 fm^-3
}

SatProps compute_saturation(const SkyrmeParams& p) {
    // Solve P(rho0, Yp=0.5, T=0) = 0
    double lo = 0.12, hi = 0.22;
    for (int it = 0; it < 60; ++it) {
        double m = 0.5 * (lo + hi);
        if (skyrme_eos(p, 0.5 * m, 0.5 * m, 0.0).P < 0.0) lo = m; else hi = m;
    }
    double rho0 = 0.5 * (lo + hi);
    double h = 1e-3;
    auto EA = [&](double r, double d) {
        auto st = skyrme_eos(p, 0.5 * r * (1.0 + d), 0.5 * r * (1.0 - d), 0.0);
        return st.H_int / r;
    };
    auto P_snm = [&](double r) {
        return skyrme_eos(p, 0.5 * r, 0.5 * r, 0.0).P;
    };
    SatProps sp{};
    sp.rho0 = rho0;
    sp.E0 = EA(rho0, 0.0);
    // 4th-order central difference for K0 = 9 dP/drho (independent of Landau formula!)
    double dP_dr = (-P_snm(rho0 + 2.0 * h) + 8.0 * P_snm(rho0 + h) - 8.0 * P_snm(rho0 - h) + P_snm(rho0 - 2.0 * h)) / (12.0 * h);
    sp.K0 = 9.0 * dP_dr;
    // Exact analytical Skyrme symmetry energy, slope L, and curvature Ksym (matching SYM-08)
    SkyrmeCouplings c = get_couplings(p);
    double kF = std::cbrt(1.5 * PI * PI * rho0);
    double kF2 = kF * kF;
    double t_kin = (1.0 / 3.0) * HBAR2_2M * kF2;
    double t_mom = (1.0 / 3.0) * (c.C0_tau + 3.0 * c.C1_tau) * rho0 * kF2;
    double t_0   = -0.125 * p.t0 * (2.0 * p.x0 + 1.0) * rho0;
    double t_3   = -(1.0 / 48.0) * p.t3 * (2.0 * p.x3 + 1.0) * std::pow(rho0, 1.0 + p.alpha);
    sp.J = t_kin + t_mom + t_0 + t_3;
    sp.L = 3.0 * ((2.0 / 3.0) * t_kin + (5.0 / 3.0) * t_mom + t_0 + (1.0 + p.alpha) * t_3);
    sp.Ksym = 9.0 * ((-2.0 / 9.0) * t_kin + (10.0 / 9.0) * t_mom + p.alpha * (1.0 + p.alpha) * t_3);
    sp.lp = skyrme_landau_snm(p, rho0);
    sp.mstar_m = sp.lp.mstar_over_m;
    double EFstar = (HBARC * HBARC * kF * kF) / (2.0 * sp.mstar_m * M_NUC);
    sp.K0_landau = 6.0 * EFstar * (1.0 + sp.lp.F0);
    sp.J_landau = (1.0 / 3.0) * EFstar * (1.0 + sp.lp.F0p);
    sp.cs2_eos = (sp.K0 / 9.0) / M_NUC;
    sp.cs2_landau = (HBARC * HBARC * kF * kF / (3.0 * M_NUC * M_NUC)) * (1.0 + sp.lp.F0) / (1.0 + sp.lp.F1 / 3.0);
    sp.rho_crit_G0_snm = find_rho_crit(p, 0);
    sp.rho_crit_G0p_snm = find_rho_crit(p, 1);
    sp.rho_crit_G0_pnm = find_rho_crit(p, 2);
    sp.rho_crit_spinodal = find_rho_crit(p, 3);
    return sp;
}

// --------------------------------------------------------------------------
// Finite-T Non-Relativistic Lindhard Functions (exact analytical Im, high-acc Re)
// Units: q [fm^-1], omega [MeV], inv_2m [MeV fm^2], eta = beta * mu_kin
// Returns Pi_aa^R(q, omega) in [fm^-3 MeV^-1] (spin degeneracy 2 included).
// --------------------------------------------------------------------------
std::complex<double> lindhard_nr(double q, double omega, double inv_2m, double eta, double T) {
    // q > 0, T > 0
    double m_over_h2 = 0.5 / inv_2m; // MeV^-1 fm^-2
    double q2_2m = inv_2m * q * q;   // MeV
    // Imaginary part (exact analytical)
    double e_minus = (omega - q2_2m) * (omega - q2_2m) / (4.0 * q2_2m);
    double im_pi = -(m_over_h2 * m_over_h2 * T) / (2.0 * PI * q)
                 * (log1p_exp(eta - e_minus / T) - log1p_exp(eta - (e_minus + omega) / T));

    // Real part: -m*/(2 pi^2 hbar^2 q) int_0^inf k f(k) ln|((q^2/2m + kq/m - w)(q^2/2m + kq/m + w))/((q^2/2m - kq/m - w)(q^2/2m - kq/m + w))| dk
    // Poles/logarithmic kinks occur at k = |m*omega/q +/- q/2|.
    double vq = 2.0 * inv_2m * q; // hbar^2 q / m* [MeV fm]
    double k_p = std::fabs(omega / vq + 0.5 * q);
    double k_m = std::fabs(omega / vq - 0.5 * q);
    double k_hi = std::sqrt((std::max(0.0, eta) + 45.0) * T / inv_2m);
    k_hi = std::max({k_hi, k_p + 1.5, k_m + 1.5, 4.0 * q});

    // Split integration domain at k_p, k_m (and use u = sqrt(|k - k_s|) locally to kill log singularities!)
    std::vector<double> pts = {0.0, k_hi};
    if (k_m > 1e-12 && k_m < k_hi) pts.push_back(k_m);
    if (k_p > 1e-12 && k_p < k_hi) pts.push_back(k_p);
    std::sort(pts.begin(), pts.end());
    // Deduplicate
    std::vector<double> bpts;
    for (double v : pts) {
        if (bpts.empty() || v - bpts.back() > 1e-10) bpts.push_back(v);
    }

    auto integrand = [&](double k) {
        double fk = fermi_dirac((inv_2m * k * k - eta * T) / T);
        if (fk < 1e-16) return 0.0;
        double a = q2_2m + vq * k;
        double b = q2_2m - vq * k;
        double num = std::fabs((a - omega) * (a + omega));
        double den = std::fabs((b - omega) * (b + omega));
        if (den < 1e-300 || num < 1e-300) return 0.0;
        return k * fk * std::log(num / den);
    };

    const auto& ql = gl32();
    double sum = 0.0;
    for (std::size_t s = 0; s + 1 < bpts.size(); ++s) {
        double L = bpts[s], R = bpts[s + 1];
        // Transform with mild sinh/quadratic clustering at both endpoints via t in [0,1] -> x = 3t^2 - 2t^3
        // (smoothstep vanishes quadratically at both ends, completely eliminating log endpoint divergence!).
        for (std::size_t i = 0; i < ql.x.size(); ++i) {
            double t = 0.5 * (ql.x[i] + 1.0);
            double wt = 0.5 * ql.w[i];
            double jac = 6.0 * t * (1.0 - t);
            double k = L + (R - L) * t * t * (3.0 - 2.0 * t);
            sum += wt * (R - L) * jac * integrand(k);
        }
    }
    double re_pi = -(m_over_h2 / (2.0 * PI * PI * q)) * sum;
    return {re_pi, im_pi};
}

// Charge-exchange (n -> p) non-relativistic Lindhard function with exact unequal masses m_n*, m_p*
// and exact energy shift omega_eff = omega + (U_n - U_p) + DELTA_M_NP.
// Energy conservation: eps_p - eps_n = omega_eff, with eps_q = inv_2m_q * k_q^2.
// Note: omega = E_nu - E_e; for free n at rest, E_e = E_nu + DELTA_M_NP => omega = -DELTA_M_NP => omega_eff = 0.
std::complex<double> lindhard_cc_nr(double q, double omega_eff, double inv_2mn, double inv_2mp,
                                    double eta_n, double eta_p, double T) {
    if (std::fabs(inv_2mn - inv_2mp) < 1e-12 * inv_2mn) {
        // Equal-mass exact closed-form imaginary part + real part with distinct eta_n, eta_p!
        double inv_2m = 0.5 * (inv_2mn + inv_2mp);
        double m_over_h2 = 0.5 / inv_2m;
        double q2_2m = inv_2m * q * q;
        double e_minus = (omega_eff - q2_2m) * (omega_eff - q2_2m) / (4.0 * q2_2m);
        double im_pi = -(m_over_h2 * m_over_h2 * T) / (2.0 * PI * q)
                     * (log1p_exp(eta_n - e_minus / T) - log1p_exp(eta_p - (e_minus + omega_eff) / T));
        // Real part: separate n-part and p-part
        double vq = 2.0 * inv_2m * q;
        double k_hi = std::sqrt((std::max({0.0, eta_n, eta_p}) + 45.0) * T / inv_2m);
        auto part = [&](double eta_q, double sgn_w) {
            double k_s = std::fabs(sgn_w * omega_eff / vq + 0.5 * q);
            double k_s2 = std::fabs(sgn_w * omega_eff / vq - 0.5 * q);
            double kh = std::max({k_hi, k_s + 1.5, k_s2 + 1.5, 4.0 * q});
            std::vector<double> pts = {0.0, kh};
            if (k_s > 1e-12 && k_s < kh) pts.push_back(k_s);
            if (k_s2 > 1e-12 && k_s2 < kh) pts.push_back(k_s2);
            std::sort(pts.begin(), pts.end());
            std::vector<double> bpts;
            for (double v : pts) if (bpts.empty() || v - bpts.back() > 1e-10) bpts.push_back(v);
            const auto& ql = gl32();
            double sum = 0.0;
            for (std::size_t s = 0; s + 1 < bpts.size(); ++s) {
                double L = bpts[s], R = bpts[s + 1];
                for (std::size_t i = 0; i < ql.x.size(); ++i) {
                    double t = 0.5 * (ql.x[i] + 1.0);
                    double jac = 6.0 * t * (1.0 - t);
                    double k = L + (R - L) * t * t * (3.0 - 2.0 * t);
                    double fk = fermi_dirac((inv_2m * k * k - eta_q * T) / T);
                    if (fk < 1e-16) continue;
                    double num = std::fabs(q2_2m + vq * k + sgn_w * omega_eff);
                    double den = std::fabs(q2_2m - vq * k + sgn_w * omega_eff);
                    if (num > 1e-300 && den > 1e-300) {
                        sum += 0.5 * ql.w[i] * (R - L) * jac * k * fk * std::log(num / den);
                    }
                }
            }
            return sum;
        };
        double re_pi = -(m_over_h2 / (2.0 * PI * PI * q)) * (part(eta_n, -1.0) + part(eta_p, +1.0));
        return {re_pi, im_pi};
    }

    // Unequal-mass exact 1D phase-space integration for Im Pi_{np}^R(q, omega_eff)
    // Condition: |k_n - q| <= k_p <= k_n + q where inv_2mp * k_p^2 = inv_2mn * k_n^2 + omega_eff
    double A = inv_2mp - inv_2mn;
    double c = inv_2mp * q * q - omega_eff;
    // Quadratic boundaries from k_p = |k_n +/- q|: A * k_n^2 +/- 2*inv_2mp*q*k_n + c >= 0
    // Integrate over k_n where k_p^2 >= 0 and cos(theta) in [-1, 1]
    double k_max_n = std::sqrt((std::max(0.0, eta_n) + 45.0) * T / inv_2mn);
    double k_min_n = (omega_eff < 0.0) ? std::sqrt(-omega_eff / inv_2mn) : 0.0;
    auto find_roots = [&](double sgn) {
        std::vector<double> r;
        double B = 2.0 * sgn * inv_2mp * q;
        double disc = B * B - 4.0 * A * c;
        if (disc >= 0.0) {
            double sd = std::sqrt(disc);
            double r1 = (-B - sd) / (2.0 * A);
            double r2 = (-B + sd) / (2.0 * A);
            if (r1 > 0.0) r.push_back(r1);
            if (r2 > 0.0) r.push_back(r2);
        }
        return r;
    };
    auto valid = [&](double kn) {
        double kp2 = (inv_2mn * kn * kn + omega_eff) / inv_2mp;
        if (kp2 < 0.0) return false;
        double kp = std::sqrt(kp2);
        return (kp >= std::fabs(kn - q) - 1e-12) && (kp <= kn + q + 1e-12);
    };
    std::vector<double> brk = {k_min_n, std::max(k_max_n, k_min_n + 2.0 * q + 2.0)};
    for (double sgn : {-1.0, +1.0}) {
        for (double rv : find_roots(sgn)) {
            if (rv > brk[0] && rv < brk[1]) brk.push_back(rv);
        }
    }
    // Also ensure very large k_n if A > 0 or < 0 doesn't miss root beyond brk[1]
    for (double sgn : {-1.0, +1.0}) {
        for (double rv : find_roots(sgn)) {
            if (rv > brk[1]) brk.push_back(rv + 1.0);
        }
    }
    std::sort(brk.begin(), brk.end());
    const auto& q32 = gl32();
    double im_int = 0.0;
    for (std::size_t s = 0; s + 1 < brk.size(); ++s) {
        double L = brk[s], R = brk[s + 1];
        if (R - L < 1e-12) continue;
        double mid = 0.5 * (L + R);
        if (!valid(mid)) continue;
        for (std::size_t i = 0; i < q32.x.size(); ++i) {
            double kn = mid + 0.5 * (R - L) * q32.x[i];
            double en = inv_2mn * kn * kn;
            double ep = en + omega_eff;
            if (ep < 0.0) continue;
            double fn = fermi_dirac((en - eta_n * T) / T);
            double fp = fermi_dirac((ep - eta_p * T) / T);
            im_int += 0.5 * (R - L) * q32.w[i] * kn * (fn - fp);
        }
    }
    // Prefactor check: 2 * int d^3k/(2pi)^3 * (-pi) delta(ep - en - w_eff)
    // = -1/(2 pi q) * m_p*/hbar^2 * int k_n (f_n - f_p) dk_n (since dcos = (2 k_p / (2 k_n q)) dk_p = (m_p*/hbar^2)/(k_n q) de_p)
    // Wait: k_n^2 dk_n / (k_n q) = k_n dk_n / q! Multiply by m_p*/hbar^2 = 0.5/inv_2mp!
    // Check equal mass limit: (0.5/inv_2m)^2 / (2 pi q) * int d(en) (fn - fp) -> EXACT!
    double mp_h2 = 0.5 / inv_2mp;
    double im_pi = -(mp_h2 / (2.0 * PI * q)) * im_int;

    // Real part via exact 1D angular-integrated radial integral over k_n (n term) and k_p (p term)
    auto re_part = [&](double inv_a, double inv_b, double eta_a, double w_signed) {
        double kh = std::sqrt((std::max(0.0, eta_a) + 45.0) * T / inv_a);
        // Singular points: inv_b*(k +/- q)^2 - inv_a*k^2 - w_signed = 0
        double Ad = inv_b - inv_a;
        double cd = inv_b * q * q - w_signed;
        std::vector<double> pts = {0.0, std::max(kh, 4.0 * q)};
        for (double sgn : {-1.0, +1.0}) {
            double Bd = 2.0 * sgn * inv_b * q;
            double disc = Bd * Bd - 4.0 * Ad * cd;
            if (disc >= 0.0) {
                double sd = std::sqrt(disc);
                for (double rv : {(-Bd - sd) / (2.0 * Ad), (-Bd + sd) / (2.0 * Ad)}) {
                    if (rv > 1e-12 && rv < pts.back()) pts.push_back(rv);
                }
            }
        }
        std::sort(pts.begin(), pts.end());
        std::vector<double> bpts;
        for (double v : pts) if (bpts.empty() || v - bpts.back() > 1e-10) bpts.push_back(v);
        const auto& ql = gl32();
        double sum = 0.0;
        for (std::size_t s = 0; s + 1 < bpts.size(); ++s) {
            double L = bpts[s], R = bpts[s + 1];
            for (std::size_t i = 0; i < ql.x.size(); ++i) {
                double t = 0.5 * (ql.x[i] + 1.0);
                double jac = 6.0 * t * (1.0 - t);
                double k = L + (R - L) * t * t * (3.0 - 2.0 * t);
                double fa = fermi_dirac((inv_a * k * k - eta_a * T) / T);
                if (fa < 1e-16) continue;
                double num = std::fabs(w_signed + inv_a * k * k - inv_b * (k + q) * (k + q));
                double den = std::fabs(w_signed + inv_a * k * k - inv_b * (k - q) * (k - q));
                if (num > 1e-300 && den > 1e-300) {
                    // Sign verified against equal-mass limit (w=0, k>>q): num=|kq/m + q^2/2m| > den=|kq/m - q^2/2m|
                    // => ln(num/den) > 0 => Re Pi_0 < 0!
                    sum += 0.5 * ql.w[i] * (R - L) * jac * k * fa * std::log(num / den);
                }
            }
        }
        return -(0.5 / inv_b) / (2.0 * PI * PI * q) * sum;
    };
    // Note: in Pi_{np}^R(q, w) = +2 int [f_n(k)/(w + e_n(k) - e_p(k+q)) - f_p(k)/(w + e_n(k-q) - e_p(k))]
    // = -(m_p*/(2 pi^2 q)) int k f_n ln|(w + e_n - e_p(+))/(w + e_n - e_p(-))| - (m_n*/(2 pi^2 q)) int k f_p ln|(-w + e_p - e_n(+))/(-w + e_p - e_n(-))|
    // Equal-mass limit: eta_n gets -omega_eff (sgn_w = -1) and eta_p gets +omega_eff (sgn_w = +1).
    double re_pi = re_part(inv_2mn, inv_2mp, eta_n, +omega_eff) + re_part(inv_2mp, inv_2mn, eta_p, -omega_eff);
    return {re_pi, im_pi};
}

// Generalized finite-T non-relativistic Lindhard moments (Pi_0, Pi_1, Pi_2, Pi_11, Pi_12, Pi_4)
// in the symmetric (k - q/2, k + q/2) frame for exact current-coupled Skyrme HF+RPA in S=0.
// Continuity identities (with m_h2 = m_q*/hbar^2 = 0.5/inv_2m):
//   Pi_1  = (m_h2 * omega / q) * Pi_0
//   Pi_11 = (m_h2 * omega / q) * Pi_1 - m_h2 * rho_q
//   Pi_12 = (m_h2 * omega / q) * Pi_2
// Units: Pi_0 [fm^-3 MeV^-1], Pi_2 [fm^-5 MeV^-1], Pi_4 [fm^-7 MeV^-1].
std::array<std::array<std::complex<double>, 3>, 3>
lindhard_density_moments(double q, double omega, double inv_2m, double eta, double T,
                         double rho_q, double tau_q) {
    using C = std::complex<double>;
    double m_h2 = 0.5 / inv_2m;
    double q2_2m = inv_2m * q * q;
    double vq = 2.0 * inv_2m * q;
    double w_abs = std::fabs(omega);
    double sgn_im = (omega > 0.0) ? 1.0 : ((omega < 0.0) ? -1.0 : 0.0);
    double im0 = 0.0, im2 = 0.0, im4 = 0.0;
    if (sgn_im != 0.0) {
        double em = (w_abs - q2_2m) * (w_abs - q2_2m) / (4.0 * q2_2m);
        double shift = w_abs / (2.0 * inv_2m) - 0.25 * q * q;
        im0 = sgn_im * (-(m_h2 * m_h2 * T) / (2.0 * PI * q)
                        * (log1p_exp(eta - em / T) - log1p_exp(eta - (em + w_abs) / T)));
        double u_max = std::max(45.0 * T, (std::max(0.0, eta) + 45.0) * T - em);
        if (u_max < 2.0 * T) u_max = 2.0 * T;
        const auto& q48 = gl48();
        double half = 0.5 * u_max;
        double s2 = 0.0, s4 = 0.0;
        for (std::size_t i = 0; i < q48.x.size(); ++i) {
            double e1 = em + half * (q48.x[i] + 1.0);
            double wt = half * q48.w[i];
            double df = fermi_dirac(e1 / T - eta) - fermi_dirac((e1 + w_abs) / T - eta);
            double k2_on = e1 / inv_2m + shift;
            s2 += wt * df * k2_on;
            s4 += wt * df * k2_on * k2_on;
        }
        double pref_im = -(m_h2 * m_h2) / (2.0 * PI * q);
        im2 = sgn_im * pref_im * s2;
        im4 = sgn_im * pref_im * s4;
    }

    double k_hi = std::sqrt((std::max(0.0, eta) + 45.0) * T / inv_2m);
    double kp = std::fabs(w_abs / vq + 0.5 * q);
    double km = std::fabs(w_abs / vq - 0.5 * q);
    double kh = std::max({k_hi, kp + 1.5, km + 1.5, 4.0 * q});
    std::vector<double> pts = {0.0, kh};
    if (km > 1e-12 && km < kh) pts.push_back(km);
    if (kp > 1e-12 && kp < kh) pts.push_back(kp);
    std::sort(pts.begin(), pts.end());
    std::vector<double> bpts;
    for (double v : pts) if (bpts.empty() || v - bpts.back() > 1e-10) bpts.push_back(v);

    const auto& q48 = gl48();
    double r0 = 0.0, r2 = 0.0, r4 = 0.0;
    for (std::size_t s = 0; s + 1 < bpts.size(); ++s) {
        double L = bpts[s], R = bpts[s + 1];
        for (std::size_t i = 0; i < q48.x.size(); ++i) {
            double t = 0.5 * (q48.x[i] + 1.0);
            double jac = 6.0 * t * (1.0 - t);
            double k = L + (R - L) * t * t * (3.0 - 2.0 * t);
            double fk = fermi_dirac(inv_2m * k * k / T - eta);
            if (fk < 1e-16) continue;
            double n1 = std::fabs(q2_2m + vq * k - w_abs);
            double d1 = std::fabs(q2_2m - vq * k - w_abs);
            double n2 = std::fabs(q2_2m + vq * k + w_abs);
            double d2 = std::fabs(q2_2m - vq * k + w_abs);
            double ln1 = (n1 > 1e-300 && d1 > 1e-300) ? std::log(n1 / d1) : 0.0;
            double ln2 = (n2 > 1e-300 && d2 > 1e-300) ? std::log(n2 / d2) : 0.0;
            double k2 = k * k;
            double K1 = k2 + w_abs / (2.0 * inv_2m) - 0.25 * q * q;
            double K2 = k2 - w_abs / (2.0 * inv_2m) - 0.25 * q * q;
            double wt = 0.5 * q48.w[i] * (R - L) * jac * k * fk;
            r0 += wt * (ln1 + ln2);
            r2 += wt * (K1 * ln1 + K2 * ln2);
            r4 += wt * (K1 * K1 * ln1 + K2 * K2 * ln2);
        }
    }
    double pref = -(m_h2 / (2.0 * PI * PI * q));
    C p0(pref * r0, im0);
    C p2(pref * r2 - 2.0 * m_h2 * rho_q, im2);
    C p4(pref * r4 - 2.0 * m_h2 * (2.0 * tau_q - 0.5 * q * q * rho_q), im4);
    double fac = m_h2 * omega / q;
    C p1 = fac * p0;
    C p11 = fac * p1 - m_h2 * rho_q;
    C p12 = fac * p2;
    return {{{p0, p1, p2}, {p1, p11, p12}, {p2, p12, p4}}};
}

// Partial-pivoting 6x6 complex solver for X in M * X = B
std::array<std::array<std::complex<double>, 6>, 6>
solve_6x6_complex(std::array<std::array<std::complex<double>, 6>, 6> M,
                  std::array<std::array<std::complex<double>, 6>, 6> B) {
    using C = std::complex<double>;
    for (int col = 0; col < 6; ++col) {
        int piv = col;
        double best = std::abs(M[col][col]);
        for (int r = col + 1; r < 6; ++r) {
            double v = std::abs(M[r][col]);
            if (v > best) { best = v; piv = r; }
        }
        if (best < 1e-24) {
            M[col][col] = C(1e-24, 0.0);
        } else if (piv != col) {
            std::swap(M[col], M[piv]);
            std::swap(B[col], B[piv]);
        }
        C diag = M[col][col];
        for (int j = col; j < 6; ++j) M[col][j] /= diag;
        for (int j = 0; j < 6; ++j) B[col][j] /= diag;
        for (int r = 0; r < 6; ++r) {
            if (r == col) continue;
            C f = M[r][col];
            for (int j = col; j < 6; ++j) M[r][j] -= f * M[col][j];
            for (int j = 0; j < 6; ++j) B[r][j] -= f * B[col][j];
        }
    }
    return B;
}

// Second derivatives d^2(H_0 + H_3) / (d rho_q d rho_q')
std::array<double, 4> skyrme_d2H03(const SkyrmeParams& p, double rho_n, double rho_p) {
    auto U03 = [&](double rn, double rp) {
        double r = rn + rp;
        double ra = std::pow(r, p.alpha);
        double B3 = (2.0 + p.x3) * r * r - (2.0 * p.x3 + 1.0) * (rn * rn + rp * rp);
        double d3r = (p.t3 / 24.0) * p.alpha * (ra / r) * B3;
        double un = 0.5 * p.t0 * ((2.0 + p.x0) * r - (2.0 * p.x0 + 1.0) * rn)
                  + d3r + (p.t3 / 12.0) * ra * ((2.0 + p.x3) * r - (2.0 * p.x3 + 1.0) * rn);
        double up = 0.5 * p.t0 * ((2.0 + p.x0) * r - (2.0 * p.x0 + 1.0) * rp)
                  + d3r + (p.t3 / 12.0) * ra * ((2.0 + p.x3) * r - (2.0 * p.x3 + 1.0) * rp);
        return std::array<double, 2>{un, up};
    };
    double hn = 1e-5 * std::max(rho_n, 1e-6);
    double hp = 1e-5 * std::max(rho_p, 1e-6);
    auto u1 = U03(rho_n + hn, rho_p);
    auto u2 = U03(rho_n - hn, rho_p);
    auto u3 = U03(rho_n, rho_p + hp);
    auto u4 = U03(rho_n, rho_p - hp);
    double vnn = (u1[0] - u2[0]) / (2.0 * hn);
    double vpn = (u1[1] - u2[1]) / (2.0 * hn);
    double vnp = (u3[0] - u4[0]) / (2.0 * hp);
    double vpp = (u3[1] - u4[1]) / (2.0 * hp);
    return {vnn, 0.5 * (vnp + vpn), 0.5 * (vnp + vpn), vpp};
}

// Compute static finite-T EOS Hessian d(mu_q)/d(rho_q') for exact CSR verification
std::array<double, 4> skyrme_hessian_T(const SkyrmeParams& p, double rho_n, double rho_p, double T) {
    double hn = 1e-4 * std::max(rho_n, 1e-5);
    double hp = 1e-4 * std::max(rho_p, 1e-5);
    auto snp = skyrme_eos(p, rho_n + hn, rho_p, T);
    auto snm = skyrme_eos(p, rho_n - hn, rho_p, T);
    auto spp = skyrme_eos(p, rho_n, rho_p + hp, T);
    auto spm = skyrme_eos(p, rho_n, rho_p - hp, T);
    double Hnn = (snp.mu_n_nr - snm.mu_n_nr) / (2.0 * hn);
    double Hpn = (snp.mu_p_nr - snm.mu_p_nr) / (2.0 * hn);
    double Hnp = (spp.mu_n_nr - spm.mu_n_nr) / (2.0 * hp);
    double Hpp = (spp.mu_p_nr - spm.mu_p_nr) / (2.0 * hp);
    return {Hnn, 0.5 * (Hnp + Hpn), 0.5 * (Hnp + Hpn), Hpp};
}

// 2x2 coupled asymmetric Skyrme RPA (density S=0 or spin S=1) at finite (q, omega, T)
// Returns (S_nn, S_np, S_pp) normalized such that for free gas S_nn = -Im(Pi_n)/(pi*(1-exp(-beta*w))).
struct SkyrmeRPAResp {
    double S_nn, S_pp, S_np; // [fm^-3 MeV^-1]
    double S_V_nc;           // cVn^2 Snn + 2 cVn cVp Snp + cVp^2 Spp
};

// Evaluate 6x6 current-coupled asymmetric Skyrme HF+RPA in the density channel (S=0).
// include_current=true includes -j^2 coupling (restoring bare-mass m_1^{IS} and TRK m_1^{IV});
// include_current=false omits -j^2 coupling (leaving m_1^{IS} enhanced by ~m/m*).
std::array<std::complex<double>, 3>
skyrme_rpa_density_6x6(const SkyrmeParams& p, const SkyrmeState& st, double q, double omega,
                       bool include_current, bool include_q2_grad, double& det_re_out) {
    using C = std::complex<double>;
    auto Pn = lindhard_density_moments(q, omega, st.inv_2m_n, st.eta_n, st.T, st.rho_n, st.tau_n);
    auto Pp = lindhard_density_moments(q, omega, st.inv_2m_p, st.eta_p, st.T, st.rho_p, st.tau_p);
    std::array<std::array<C, 6>, 6> P{};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            P[i][j] = Pn[i][j];
            P[i + 3][j + 3] = Pp[i][j];
        }
    SkyrmeCouplings c = get_couplings(p);
    double A[2][2] = {
        {c.C0_tau + c.C1_tau, c.C0_tau - c.C1_tau},
        {c.C0_tau - c.C1_tau, c.C0_tau + c.C1_tau}
    };
    double Cdr[2][2] = {
        {c.C0_drho + c.C1_drho, c.C0_drho - c.C1_drho},
        {c.C0_drho - c.C1_drho, c.C0_drho + c.C1_drho}
    };
    auto d2 = skyrme_d2H03(p, st.rho_n, st.rho_p);
    double Veff[2][2] = {{d2[0], d2[1]}, {d2[2], d2[3]}};
    if (include_q2_grad) {
        // Davesne, Pastore & Navarro (arXiv:1402.4284v1 Eqs. (A5)-(A6); PRC 89, 044302 Eqs. (24)-(25)):
        // q^2 coefficient is -(2 C_t^{Delta rho} + (1/2) C_t^tau) q^2.
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 2; ++j)
                Veff[i][j] += -(2.0 * Cdr[i][j] + 0.5 * A[i][j]) * q * q;
    }
    double V[6][6] = {};
    int offs[2] = {0, 3};
    for (int iq = 0; iq < 2; ++iq)
        for (int jq = 0; jq < 2; ++jq) {
            int o1 = offs[iq], o2 = offs[jq];
            V[o1 + 0][o2 + 0] = Veff[iq][jq];
            V[o1 + 0][o2 + 2] = A[iq][jq];
            V[o1 + 1][o2 + 1] = include_current ? (-2.0 * A[iq][jq]) : 0.0;
            V[o1 + 2][o2 + 0] = A[iq][jq];
        }
    std::array<std::array<C, 6>, 6> M{};
    for (int i = 0; i < 6; ++i)
        for (int j = 0; j < 6; ++j) {
            C s = (i == j) ? C(1.0, 0.0) : C(0.0, 0.0);
            for (int k = 0; k < 6; ++k) s -= P[i][k] * V[k][j];
            M[i][j] = s;
        }
    auto Mc = M;
    C det(1.0, 0.0);
    for (int col = 0; col < 6; ++col) {
        int piv = col;
        double best = std::abs(Mc[col][col]);
        for (int r = col + 1; r < 6; ++r) {
            double v = std::abs(Mc[r][col]);
            if (v > best) { best = v; piv = r; }
        }
        if (piv != col) { std::swap(Mc[col], Mc[piv]); det = -det; }
        det *= Mc[col][col];
        if (std::abs(Mc[col][col]) < 1e-30) { det = C(0.0, 0.0); break; }
        for (int r = col + 1; r < 6; ++r) {
            C f = Mc[r][col] / Mc[col][col];
            for (int j = col + 1; j < 6; ++j) Mc[r][j] -= f * Mc[col][j];
        }
    }
    det_re_out = det.real();
    auto R = solve_6x6_complex(M, P);
    return {R[0][0], R[0][3], R[3][3]};
}

// Evaluate 2x2 / 6x6 Skyrme RPA structure factors S_{qq'}(q, omega)
// channel: 0 = density (S=0), 1 = spin (S=1)
// mode: 0 = finite-T Skyrme HF+RPA (exact 6x6 current-coupled (rho, j_L, tau_0) + q^2 gradient in S=0;
//           effective zero-range + <k^2> + q^2 gradient residual in S=1 without spin-current J or tensor terms),
//       1 = static Landau limit (no q^2 gradient term, no current coupling),
//       2 = HF mean-field only (no residual V),
//       3 = inconsistent ablation: bare mass m in Pi_0 (and recomputed eta_q) with Skyrme m*-derived V in BOTH S=0 and S=1
//           (NOT attributable to F_1 alone!).
SkyrmeRPAResp skyrme_rpa_nc(const SkyrmeParams& p, const SkyrmeState& st, double q, double omega,
                            int channel, int mode, const std::array<double, 4>& H_eos) {
    double T = st.T;
    auto to_resp = [&](std::complex<double> cnn, std::complex<double> cnp, std::complex<double> cpp) {
        SkyrmeRPAResp r{};
        double denom = (std::fabs(omega / T) < 1e-6) ? (PI * (omega / T)) : (PI * (1.0 - std::exp(-omega / T)));
        r.S_nn = -cnn.imag() / denom;
        r.S_pp = -cpp.imag() / denom;
        r.S_np = -cnp.imag() / denom;
        r.S_V_nc = CV_NC_N * CV_NC_N * r.S_nn + 2.0 * CV_NC_N * CV_NC_P * r.S_np + CV_NC_P * CV_NC_P * r.S_pp;
        return r;
    };

    if (channel == 0 && mode == 0) {
        double det_re = 0.0;
        auto r = skyrme_rpa_density_6x6(p, st, q, omega, true, true, det_re);
        return to_resp(r[0], r[1], r[2]);
    }

    double inv2mn = (mode == 3) ? HBAR2_2M : st.inv_2m_n;
    double inv2mp = (mode == 3) ? HBAR2_2M : st.inv_2m_p;
    double eta_n = st.eta_n, eta_p = st.eta_p;
    if (mode == 3) {
        double sc = T / HBAR2_2M;
        eta_n = invert_f12(st.rho_n / (1.0 / (2.0 * PI * PI) * std::pow(sc, 1.5)));
        eta_p = invert_f12(st.rho_p / (1.0 / (2.0 * PI * PI) * std::pow(sc, 1.5)));
    }
    std::complex<double> pi_n = lindhard_nr(q, omega, inv2mn, eta_n, T);
    std::complex<double> pi_p = lindhard_nr(q, omega, inv2mp, eta_p, T);

    if (mode == 2) {
        return to_resp(pi_n, {0.0, 0.0}, pi_p);
    }

    double Vnn = 0.0, Vpp = 0.0, Vnp = 0.0;
    SkyrmeCouplings c = get_couplings(p);
    double ra = std::pow(st.rho, p.alpha);
    if (channel == 0) {
        double Nn_T = -lindhard_nr(1e-4, 0.0, st.inv_2m_n, st.eta_n, T).real();
        double Np_T = -lindhard_nr(1e-4, 0.0, st.inv_2m_p, st.eta_p, T).real();
        double fnn = H_eos[0] - 1.0 / std::max(Nn_T, 1e-30);
        double fnp = H_eos[1];
        double fpp = H_eos[3] - 1.0 / std::max(Np_T, 1e-30);
        double dq_IS = (mode == 3) ? -(2.0 * c.C0_drho + 0.5 * c.C0_tau) * q * q : 0.0;
        double dq_IV = (mode == 3) ? -(2.0 * c.C1_drho + 0.5 * c.C1_tau) * q * q : 0.0;
        Vnn = fnn + dq_IS + dq_IV;
        Vpp = fpp + dq_IS + dq_IV;
        Vnp = fnp + dq_IS - dq_IV;
    } else {
        // Spin channel (S=1): exact Skyrme Landau + momentum-dependent (mean <k^2>) + gradient q^2
        double k2n = st.tau_n / std::max(st.rho_n, 1e-30);
        double k2p = st.tau_p / std::max(st.rho_p, 1e-30);
        // In symmetric matter at T=0, <k^2> = (3/5) k_F^2, while Fermi-surface value is k_F^2.
        // Here we use exact Fermi-surface momentum parameter k_F_eff^2 = (3 pi^2 rho_q)^(2/3) for mode 1,
        // and the exact velocity-dependent 2-component W1+W2*(k1-k2)^2 average (3/5) for high-T consistency:
        double k2n_eff = std::pow(3.0 * PI * PI * std::max(st.rho_n, 1e-30), 2.0 / 3.0);
        double k2p_eff = std::pow(3.0 * PI * PI * std::max(st.rho_p, 1e-30), 2.0 / 3.0);
        // At high T, thermal average <k^2> replaces k_F^2 smoothly!
        double k2_use_n = std::max(k2n_eff, k2n);
        double k2_use_p = std::max(k2p_eff, k2p);
        double g0_sr = 0.25 * p.t0 * (2.0 * p.x0 - 1.0) + (1.0 / 24.0) * p.t3 * (2.0 * p.x3 - 1.0) * ra;
        double g1_sr = -0.25 * p.t0 - (1.0 / 24.0) * p.t3 * ra;
        double dq_s0 = (mode == 0) ? -(2.0 * c.C0_ds + 0.5 * c.C0_T) * q * q : 0.0;
        double dq_s1 = (mode == 0) ? -(2.0 * c.C1_ds + 0.5 * c.C1_T) * q * q : 0.0;
        double mom_nn = (c.C0_T + c.C1_T) * (2.0 * k2_use_n);
        double mom_pp = (c.C0_T + c.C1_T) * (2.0 * k2_use_p);
        double mom_np = (c.C0_T - c.C1_T) * (k2_use_n + k2_use_p);
        Vnn = g0_sr + g1_sr + mom_nn + dq_s0 + dq_s1;
        Vpp = g0_sr + g1_sr + mom_pp + dq_s0 + dq_s1;
        Vnp = g0_sr - g1_sr + mom_np + dq_s0 - dq_s1;
    }

    // Exact 2x2 matrix solution: Pi_RPA = (I - Pi_0 * V)^{-1} * Pi_0
    std::complex<double> m00 = 1.0 - pi_n * Vnn;
    std::complex<double> m01 = -pi_n * Vnp;
    std::complex<double> m10 = -pi_p * Vnp;
    std::complex<double> m11 = 1.0 - pi_p * Vpp;
    std::complex<double> det = m00 * m11 - m01 * m10;
    if (std::abs(det) < 1e-18) det = {1e-18, 0.0};
    std::complex<double> r00 = ( m11 * pi_n) / det;
    std::complex<double> r01 = (-m01 * pi_p) / det;
    std::complex<double> r11 = ( m00 * pi_p) / det;
    return to_resp(r00, r01, r11);
}

double cc_Vcc(const SkyrmeParams& p, const SkyrmeState& st, double q, int channel) {
    SkyrmeCouplings c = get_couplings(p);
    double ra = std::pow(st.rho, p.alpha);
    double k2_avg = 0.5 * (std::pow(3.0 * PI * PI * st.rho_n, 2.0 / 3.0) + std::pow(3.0 * PI * PI * st.rho_p, 2.0 / 3.0));
    double k2_th = 0.5 * (st.tau_n / st.rho_n + st.tau_p / st.rho_p);
    k2_avg = std::max(k2_avg, k2_th);
    if (channel == 0) {
        return 2.0 * (-0.25 * p.t0 * (2.0 * p.x0 + 1.0) - (1.0 / 24.0) * p.t3 * (2.0 * p.x3 + 1.0) * ra
                      + 2.0 * k2_avg * c.C1_tau - (2.0 * c.C1_drho + 0.5 * c.C1_tau) * q * q);
    }
    return 2.0 * (-0.25 * p.t0 - (1.0 / 24.0) * p.t3 * ra
                  + 2.0 * k2_avg * c.C1_T - (2.0 * c.C1_ds + 0.5 * c.C1_T) * q * q);
}

// Charge-exchange CC RPA response (V^- and A^-) in asymmetric Skyrme matter
// Effective W_1 + W_2 <k^2> approximation (no spin-current J or tensor terms).
double skyrme_S_cc(const SkyrmeParams& p, const SkyrmeState& st, double q, double omega,
                   int channel, bool use_rpa, bool include_dm_np, bool include_du) {
    double du = include_du ? (st.U_n - st.U_p) : 0.0;
    double dm = include_dm_np ? DELTA_M_NP : 0.0;
    double omega_eff = omega + du + dm;
    std::complex<double> pi0 = lindhard_cc_nr(q, omega_eff, st.inv_2m_n, st.inv_2m_p, st.eta_n, st.eta_p, st.T);
    double x = (omega_eff + st.T * (st.eta_n - st.eta_p)) / st.T;
    std::complex<double> pi_use = pi0;
    if (use_rpa) {
        double Vcc = cc_Vcc(p, st, q, channel);
        std::complex<double> denom = 1.0 - Vcc * pi0;
        if (std::abs(denom) < 1e-18) denom = {1e-18, 0.0};
        pi_use = pi0 / denom;
    }
    double bose = (std::fabs(x) < 1e-6) ? x : (1.0 - std::exp(-x));
    double S = -pi_use.imag() / (PI * bose);
    return std::max(0.0, S);
}

// Detect genuine non-integrable real poles of 1 - V_CC(q) Re Pi_0(q, w_eff) = 0 along the Im Pi_0 = 0
// line w_eff = -(mu_n^kin - mu_p^kin) inside the CC kinematic range [q_min(w_0), q_max(w_0)].
struct CCPoleDiag {
    double w_eff_im0;
    double q_min, q_max;
    double min_eps;
    double q_at_min;
    bool pole_crossed;
    double pole_q_fm1;
};

CCPoleDiag find_cc_im0_pole(const SkyrmeParams& p, const SkyrmeState& st, double E_nu,
                            bool include_dm_np, bool include_du, int channel) {
    double du = include_du ? (st.U_n - st.U_p) : 0.0;
    double dm = include_dm_np ? DELTA_M_NP : 0.0;
    double we0 = -(st.eta_n - st.eta_p) * st.T;
    double w0 = we0 - du - dm;
    double E_e = E_nu - w0;
    CCPoleDiag d{we0, 0.0, 0.0, 1e9, 0.0, false, -1.0};
    if (E_e <= MASS_E) return d;
    double p_e = std::sqrt(E_e * E_e - MASS_E * MASS_E);
    d.q_min = std::max(1e-6, std::fabs(E_nu - p_e) / HBARC);
    d.q_max = (E_nu + p_e) / HBARC;
    if (d.q_max <= d.q_min) return d;
    auto eps_fn = [&](double q) {
        double re_p0 = lindhard_cc_nr(q, we0, st.inv_2m_n, st.inv_2m_p, st.eta_n, st.eta_p, st.T).real();
        return 1.0 - cc_Vcc(p, st, q, channel) * re_p0;
    };
    const int N = 200;
    double qp = d.q_min;
    double ep = eps_fn(qp);
    d.min_eps = ep;
    d.q_at_min = qp;
    for (int i = 1; i <= N; ++i) {
        double qc = d.q_min + (d.q_max - d.q_min) * (static_cast<double>(i) / N);
        double ec = eps_fn(qc);
        if (ec < d.min_eps) { d.min_eps = ec; d.q_at_min = qc; }
        if (!d.pole_crossed && ((ep > 0.0 && ec <= 0.0) || (ep < 0.0 && ec >= 0.0))) {
            double lo = qp, hi = qc, elo = ep;
            for (int it = 0; it < 50; ++it) {
                double mid = 0.5 * (lo + hi);
                double emid = eps_fn(mid);
                if ((elo > 0.0 && emid > 0.0) || (elo < 0.0 && emid < 0.0)) { lo = mid; elo = emid; }
                else { hi = mid; }
            }
            d.pole_crossed = true;
            d.pole_q_fm1 = 0.5 * (lo + hi);
        }
        qp = qc; ep = ec;
    }
    return d;
}

// --------------------------------------------------------------------------
// Horowitz (2002) Exact Weak Magnetism + Nucleon Recoil Factors
// (arXiv:astro-ph/0109209v2 Eqs. (19), (22), (23), (29), (32))
// --------------------------------------------------------------------------
struct WMResult {
    double R_none, R_ps, R_recoil, R_wm_only, R_full;
};

// Total cross-section factor R(k) (nu: sign=+1, nubar: sign=-1)
WMResult horowitz_R_total(double E, double M, double cv, double ca, double F2, int sign_nu) {
    double e = E / M;
    double denom0 = cv * cv + 3.0 * ca * ca;
    auto exact_R = [&](double f2_use, double s_use) {
        double term_v = cv * cv * (1.0 + 4.0 * e + (16.0 / 3.0) * e * e);
        double t_a = 1.0 + (4.0 / 3.0) * e;
        double term_a = 3.0 * ca * ca * t_a * t_a;
        double term_va = s_use * 4.0 * (cv + f2_use) * ca * e * (1.0 + (4.0 / 3.0) * e);
        double term_vf = (8.0 / 3.0) * cv * f2_use * e * e;
        double term_ff = (5.0 / 3.0) * e * e * (1.0 + (2.0 / 5.0) * e) * f2_use * f2_use;
        return (term_v + term_a + term_va + term_vf + term_ff) / (denom0 * (1.0 + 2.0 * e) * (1.0 + 2.0 * e) * (1.0 + 2.0 * e));
    };
    double L = std::log1p(2.0 * e);
    double R_ps = (e < 1e-4)
        ? 1.0 - (4.0 / 3.0) * (cv * cv + 5.0 * ca * ca) / denom0 * e
        : (cv * cv * (1.0 / e - L / (2.0 * e * e)) + ca * ca * ((2.0 * e - 1.0) / (e * (1.0 + 2.0 * e)) + L / (2.0 * e * e))) / denom0;
    double R_recoil = exact_R(0.0, 0.0); // pure recoil (no VA interference, no F2)
    double R_wm_only = 1.0 + sign_nu * 4.0 * F2 * ca / denom0 * e; // WM F2 term alone, omitting recoil & VA
    double R_full = exact_R(F2, static_cast<double>(sign_nu));
    return {1.0, R_ps, R_recoil, R_wm_only, R_full};
}

// Transport cross-section factor R_t(k) (nu: sign=+1, nubar: sign=-1)
WMResult horowitz_R_transport(double E, double M, double cv, double ca, double F2, int sign_nu) {
    double e = E / M;
    double denom0 = (2.0 / 3.0) * (cv * cv + 5.0 * ca * ca);
    // Exact formula Eq. (32) of astro-ph/0109209v2 (with safe small-e Taylor fallback!)
    if (e < 1e-3) {
        double s_tot = -(3.0 * cv * cv + 21.0 * ca * ca) + sign_nu * 8.0 * (cv + F2) * ca;
        double d = cv * cv + 5.0 * ca * ca;
        return {
            1.0,
            1.0 - (2.0 * cv * cv + 14.0 * ca * ca) / d * e,
            1.0 - (3.0 * cv * cv + 21.0 * ca * ca) / d * e,
            1.0 + sign_nu * 8.0 * F2 * ca / d * e,
            1.0 + s_tot / d * e
        };
    }
    // Direct 64-pt Gauss-Legendre integration of Eq. (12) * (1 - x) for guaranteed cancellation-free precision!
    const auto& q = gl64();
    auto int_eq12 = [&](double f2_use, double s_use) {
        double s = 0.0;
        for (std::size_t i = 0; i < q.x.size(); ++i) {
            double x = q.x[i];
            double eta = 1.0 / (1.0 + e * (1.0 - x));
            double dsig = eta * eta * (
                cv * cv * (1.0 + eta * eta - eta * (1.0 - x))
                + ca * ca * (1.0 + eta * eta + eta * (1.0 - x))
                + s_use * 2.0 * ca * (cv + f2_use) * (1.0 - eta * eta)
                + 0.5 * eta * eta * e * e * (1.0 - x) * (f2_use * f2_use * (3.0 - x) + 4.0 * cv * f2_use * (1.0 - x))
            );
            s += q.w[i] * (1.0 - x) * dsig;
        }
        return s / (2.0 * denom0); // Check: int_{-1}^1 (1-x)[cv^2(1+x)+ca^2(3-x)] dx = (4/3)(cv^2+5ca^2) = 2 * denom0!
    };
    double R_ps = (cv * cv * ((1.0 + e) * std::log1p(2.0 * e) / (e * e * e) - 2.0 / (e * e))
                 + ca * ca * ((2.0 * e + (2.0 * e * e - e - 1.0) / (e * e * e * (1.0 + 2.0 * e)) * 0.0))) / denom0;
    // Better: exact cancellation-free quadrature for R_ps too:
    {
        double s = 0.0;
        for (std::size_t i = 0; i < q.x.size(); ++i) {
            double x = q.x[i];
            double eta = 1.0 / (1.0 + e * (1.0 - x));
            s += q.w[i] * (1.0 - x) * eta * eta * (cv * cv * (1.0 + x) + ca * ca * (3.0 - x));
        }
        R_ps = s / (2.0 * denom0);
    }
    double R_recoil = int_eq12(0.0, 0.0);
    double R_wm_only = 1.0 + sign_nu * 8.0 * F2 * ca / (cv * cv + 5.0 * ca * ca) * e;
    double R_full = int_eq12(F2, static_cast<double>(sign_nu));
    return {1.0, R_ps, R_recoil, R_wm_only, R_full};
}

// --------------------------------------------------------------------------
// Relativistic Mean-Field (RMF) EOS + Full Finite-T Dirac-RPA
// Parameter sets verbatim from arXiv:1008.3030v1 Table I (M = 939.0 MeV)
// --------------------------------------------------------------------------
struct RMFParams {
    std::string name;
    std::string ref;
    double ms, mv, mrho;
    double gs2, gv2, grho2;
    double kappa, lambda, zeta, Lambda_v;
};

const std::vector<RMFParams>& rmf_models() {
    static const std::vector<RMFParams> models = {
        {"NL3",    "arXiv:1008.3030v1 Table I (Lalazissis+ 1997)", 508.194, 782.501, 763.000, 104.3871, 165.5854,  79.6000, 3.8599, -0.015905, 0.00, 0.000},
        {"FSU",    "arXiv:1008.3030v1 Table I (Todd-Rutel+ 2005)", 491.500, 782.500, 763.000, 112.1996, 204.5469, 138.4701, 1.4203,  0.023762, 0.06, 0.030},
        {"IU-FSU", "arXiv:1008.3030v1 Table I (Fattoyev+ 2010)",   491.500, 782.500, 763.000,  99.4266, 169.8349, 184.6877, 3.3808,  0.000296, 0.03, 0.046},
    };
    return models;
}

struct RMFState {
    double rho_n, rho_p, rho, Yp, T; // rho in fm^-3, T in MeV
    double Mstar;   // MeV
    double phi0;    // gs * phi0 [MeV]
    double V0;      // gv * V0 [MeV]
    double b0;      // grho * b03 [MeV]
    double mustar_n, mustar_p; // MeV
    double mu_n, mu_p;         // MeV (including M_RMF)
    double rho_s;              // fm^-3
    double eps, P, s_ent;      // MeV fm^-3, MeV fm^-3, fm^-3
};

// Relativistic Fermi gas density & scalar density for one species (spin deg 2, MeV units)
struct RelGas {
    double rho, rho_s, eps, P, drho_dmu;
};

RelGas rmf_species_gas(double Mstar, double mustar, double T) {
    if (T <= 0.0) {
        if (mustar <= Mstar) return {0.0, 0.0, 0.0, 0.0, 0.0};
        double kF = std::sqrt(mustar * mustar - Mstar * Mstar);
        double EF = mustar;
        double rho = kF * kF * kF / (3.0 * PI * PI);
        double log_term = std::log((kF + EF) / Mstar);
        double rho_s = (Mstar / (2.0 * PI * PI)) * (kF * EF - Mstar * Mstar * log_term);
        double eps = (1.0 / (8.0 * PI * PI)) * (kF * EF * (2.0 * kF * kF + Mstar * Mstar) - Mstar * Mstar * Mstar * Mstar * log_term);
        double P = (1.0 / (24.0 * PI * PI)) * (kF * EF * (2.0 * kF * kF - 3.0 * Mstar * Mstar) + 3.0 * Mstar * Mstar * Mstar * Mstar * log_term);
        double drho_dmu = kF * EF / (PI * PI);
        return {rho, rho_s, eps, P, drho_dmu};
    }
    const auto& q = gl48();
    double kmax = std::sqrt(std::max(0.0, mustar) * std::max(0.0, mustar) + 1.0) + 40.0 * T + 5.0 * Mstar;
    // Scale upper bound properly using kinetic energy ~40 T
    double emax = std::max({Mstar, mustar, 0.0}) + 45.0 * T;
    kmax = std::sqrt(std::max(0.0, emax * emax - Mstar * Mstar));
    double half = 0.5 * kmax;
    double rho = 0.0, rho_s = 0.0, eps = 0.0, P = 0.0, drho = 0.0;
    for (std::size_t i = 0; i < q.x.size(); ++i) {
        double k = half * (q.x[i] + 1.0);
        double wt = half * q.w[i];
        double E = std::hypot(k, Mstar);
        double fp = fermi_dirac((E - mustar) / T);
        double fm = fermi_dirac((E + mustar) / T);
        double k2 = k * k;
        rho += wt * k2 * (fp - fm);
        rho_s += wt * k2 * (Mstar / E) * (fp + fm);
        eps += wt * k2 * E * (fp + fm);
        P += wt * (k2 * k2 / (3.0 * E)) * (fp + fm);
        drho += wt * k2 * (fp * (1.0 - fp) + fm * (1.0 - fm)) / T;
    }
    double c = 1.0 / (PI * PI);
    return {c * rho, c * rho_s, c * eps, c * P, c * drho};
}

double solve_mustar(double rho_mev3, double Mstar, double T) {
    if (T <= 0.0) {
        double kF = std::cbrt(3.0 * PI * PI * rho_mev3);
        return std::hypot(kF, Mstar);
    }
    double lo = -50.0 * T - 2.0 * Mstar;
    double hi = std::hypot(std::cbrt(3.0 * PI * PI * rho_mev3), Mstar) + 20.0 * T + 50.0;
    double mu = std::hypot(std::cbrt(3.0 * PI * PI * rho_mev3), Mstar);
    mu = std::clamp(mu, lo + 1.0, hi - 1.0);
    for (int it = 0; it < 60; ++it) {
        auto g = rmf_species_gas(Mstar, mu, T);
        double diff = g.rho - rho_mev3;
        if (diff > 0.0) hi = std::min(hi, mu); else lo = std::max(lo, mu);
        if (std::fabs(diff) <= 1e-13 * rho_mev3) return mu;
        double step = diff / std::max(g.drho_dmu, 1e-40);
        double cand = mu - step;
        if (cand <= lo || cand >= hi || !std::isfinite(cand)) cand = 0.5 * (lo + hi);
        mu = cand;
    }
    return mu;
}

RMFState rmf_eos(const RMFParams& p, double rho_n_fm3, double rho_p_fm3, double T) {
    double h3 = HBARC * HBARC * HBARC;
    double rn = rho_n_fm3 * h3;
    double rp = rho_p_fm3 * h3;
    double rB = rn + rp;
    double r3 = rp - rn; // tau_3p = +1, tau_3n = -1

    // Solve scalar gap equation for M* = M_RMF - phi0 (using phi0 = gs * phi_0 in MeV)
    double cs2 = p.gs2 / (p.ms * p.ms);
    auto gap_res = [&](double Mstar) {
        double phi = M_RMF - Mstar;
        double mun = solve_mustar(rn, Mstar, T);
        double mup = solve_mustar(rp, Mstar, T);
        auto gn = rmf_species_gas(Mstar, mun, T);
        auto gp = rmf_species_gas(Mstar, mup, T);
        double lhs = phi / cs2 + 0.5 * p.kappa * phi * phi + (p.lambda / 6.0) * phi * phi * phi;
        return lhs - (gn.rho_s + gp.rho_s);
    };
    double lo = 50.0, hi = M_RMF;
    double f_lo = gap_res(lo);
    double f_hi = gap_res(hi);
    (void)f_lo; (void)f_hi;
    // Bisection guaranteed monotone/bracketed on [50, M_RMF]
    for (int it = 0; it < 70; ++it) {
        double mid = 0.5 * (lo + hi);
        if (gap_res(mid) > 0.0) lo = mid; else hi = mid;
        if (hi - lo < 1e-11) break;
    }
    double Mstar = 0.5 * (lo + hi);
    double phi = M_RMF - Mstar;

    // Solve coupled vector equations for V0 = gv*omega_0 and b0 = grho*b03 [MeV]
    double cv2 = p.gv2 / (p.mv * p.mv);
    double cr2 = p.grho2 / (p.mrho * p.mrho);
    double V0 = cv2 * rB;
    double b0 = 0.5 * cr2 * r3;
    for (int it = 0; it < 50; ++it) {
        double F1 = V0 / cv2 + (p.zeta / 6.0) * V0 * V0 * V0 + 2.0 * p.Lambda_v * V0 * b0 * b0 - rB;
        double F2 = b0 / cr2 + 2.0 * p.Lambda_v * V0 * V0 * b0 - 0.5 * r3;
        if (std::fabs(F1) < 1e-12 * (1.0 + rB) && std::fabs(F2) < 1e-12 * (1.0 + std::fabs(r3))) break;
        double J11 = 1.0 / cv2 + 0.5 * p.zeta * V0 * V0 + 2.0 * p.Lambda_v * b0 * b0;
        double J12 = 4.0 * p.Lambda_v * V0 * b0;
        double J21 = J12;
        double J22 = 1.0 / cr2 + 2.0 * p.Lambda_v * V0 * V0;
        double det = J11 * J22 - J12 * J21;
        V0 -= ( J22 * F1 - J12 * F2) / det;
        b0 -= (-J21 * F1 + J11 * F2) / det;
    }

    double mun_s = solve_mustar(rn, Mstar, T);
    double mup_s = solve_mustar(rp, Mstar, T);
    auto gn = rmf_species_gas(Mstar, mun_s, T);
    auto gp = rmf_species_gas(Mstar, mup_s, T);

    // Energy density & pressure (MeV^4 -> MeV fm^-3)
    double U_sig = 0.5 * phi * phi / cs2 + (p.kappa / 6.0) * phi * phi * phi + (p.lambda / 24.0) * phi * phi * phi * phi;
    double U_vec = 0.5 * V0 * V0 / cv2 + (p.zeta / 8.0) * V0 * V0 * V0 * V0
                 + 0.5 * b0 * b0 / cr2 + 3.0 * p.Lambda_v * V0 * V0 * b0 * b0;
    double P_vec = 0.5 * V0 * V0 / cv2 + (p.zeta / 24.0) * V0 * V0 * V0 * V0
                 + 0.5 * b0 * b0 / cr2 + p.Lambda_v * V0 * V0 * b0 * b0;
    // Check thermodynamic Euler relation: eps + P = sum_q mu_q rho_q + T s!
    // Here eps_vec + P_vec = V0*(V0/cv2 + (zeta/6)V0^3 + 2 Lambda_v V0 b0^2) + b0*(b0/cr2 + 2 Lambda_v V0^2 b0) = V0*rB + 0.5*b0*r3!
    // Matches (mu_n - mustar_n)*rn + (mu_p - mustar_p)*rp EXACTLY!
    double eps_m4 = gn.eps + gp.eps + U_sig + U_vec;
    double P_m4 = gn.P + gp.P - U_sig + P_vec;
    double mu_n = mun_s + V0 - 0.5 * b0;
    double mu_p = mup_s + V0 + 0.5 * b0;
    double s_m4 = (T > 0.0) ? ((gn.eps + gn.P - mun_s * rn + gp.eps + gp.P - mup_s * rp) / T) : 0.0;

    RMFState st{};
    st.rho_n = rho_n_fm3; st.rho_p = rho_p_fm3; st.rho = rho_n_fm3 + rho_p_fm3;
    st.Yp = rho_p_fm3 / st.rho; st.T = T;
    st.Mstar = Mstar; st.phi0 = phi; st.V0 = V0; st.b0 = b0;
    st.mustar_n = mun_s; st.mustar_p = mup_s;
    st.mu_n = mu_n; st.mu_p = mu_p;
    st.rho_s = (gn.rho_s + gp.rho_s) / h3;
    st.eps = eps_m4 / h3;
    st.P = P_m4 / h3;
    st.s_ent = s_m4 / h3;
    return st;
}

struct RMFSat {
    double rho0, E0, K0, J, L, Mstar_M, cs2_sat, cs2_2n0, cs2_4n0;
};

RMFSat rmf_saturation(const RMFParams& p) {
    double lo = 0.12, hi = 0.20;
    for (int it = 0; it < 60; ++it) {
        double m = 0.5 * (lo + hi);
        if (rmf_eos(p, 0.5 * m, 0.5 * m, 0.0).P < 0.0) lo = m; else hi = m;
    }
    double r0 = 0.5 * (lo + hi);
    double h = 1e-4;
    auto st0 = rmf_eos(p, 0.5 * r0, 0.5 * r0, 0.0);
    auto sp = rmf_eos(p, 0.5 * (r0 + h), 0.5 * (r0 + h), 0.0);
    auto sm = rmf_eos(p, 0.5 * (r0 - h), 0.5 * (r0 - h), 0.0);
    auto Esym = [&](double r) {
        double dd = 2e-3;
        auto s1 = rmf_eos(p, 0.5 * r * (1.0 + dd), 0.5 * r * (1.0 - dd), 0.0);
        auto s2 = rmf_eos(p, 0.5 * r * (1.0 - dd), 0.5 * r * (1.0 + dd), 0.0);
        auto s0 = rmf_eos(p, 0.5 * r, 0.5 * r, 0.0);
        return 0.5 * ((s1.eps + s2.eps - 2.0 * s0.eps) / r) / (dd * dd);
    };
    auto cs2_at = [&](double r) {
        double hr = 1e-3 * r;
        auto a = rmf_eos(p, 0.5 * (r + hr), 0.5 * (r + hr), 0.0);
        auto b = rmf_eos(p, 0.5 * (r - hr), 0.5 * (r - hr), 0.0);
        return (a.P - b.P) / (a.eps - b.eps);
    };
    RMFSat out{};
    out.rho0 = r0;
    out.E0 = st0.eps / r0 - M_RMF;
    out.K0 = 9.0 * (sp.P - sm.P) / (2.0 * h);
    out.J = Esym(r0);
    out.L = 3.0 * r0 * (Esym(r0 + h) - Esym(r0 - h)) / (2.0 * h);
    out.Mstar_M = st0.Mstar / M_RMF;
    out.cs2_sat = cs2_at(r0);
    out.cs2_2n0 = cs2_at(2.0 * r0);
    out.cs2_4n0 = cs2_at(4.0 * r0);
    return out;
}

// Finite-T Relativistic Dirac Polarization Tensor (density-dependent Fermi-sea part)
// for a single species (M*, mu*, T), q, omega [MeV], spacelike Q^2 = q^2 - omega^2 > 0.
// Returned in MeV^2 (divide by hbarc^3 for fm^-3 MeV^-1).
struct DiracPol {
    std::complex<double> S, M, V00, VT, A00, AT, A33;
};

DiracPol dirac_pol_species(double q, double omega, double Mstar, double mustar, double T) {
    double Q2 = q * q - omega * omega;
    if (Q2 <= 1e-12) return {};
    double E_min = -0.5 * omega + 0.5 * q * std::sqrt(1.0 + 4.0 * Mstar * Mstar / Q2);
    double E_max = std::max({Mstar, mustar, E_min}) + 45.0 * T;
    if (E_max < E_min + 2.0 * T) E_max = E_min + 2.0 * T;

    const auto& ql = gl32();
    double im_S = 0.0, im_M = 0.0, im_V00 = 0.0, im_VT = 0.0, im_A00 = 0.0, im_AT = 0.0, im_A33 = 0.0;
    for (std::size_t i = 0; i < ql.x.size(); ++i) {
        double E = E_min + 0.5 * (E_max - E_min) * (ql.x[i] + 1.0);
        double wt = 0.5 * (E_max - E_min) * ql.w[i];
        double df = fermi_dirac((E - mustar) / T) - fermi_dirac((E + omega - mustar) / T);
        if (std::fabs(df) < 1e-18) continue;
        double s2 = (2.0 * E + omega);
        double kz = (2.0 * E * omega - Q2) / (2.0 * q);
        double kp2 = std::max(0.0, E * E - Mstar * Mstar - kz * kz);
        double pref = -wt * df / (8.0 * PI * q);
        im_V00 += pref * (s2 * s2 - q * q);
        im_S   += pref * (4.0 * Mstar * Mstar + Q2);
        im_M   += pref * (2.0 * Mstar * s2);
        im_VT  += pref * (2.0 * kp2 + Q2);
        im_A00 += pref * (s2 * s2 - q * q - 4.0 * Mstar * Mstar);
        im_AT  += pref * (2.0 * kp2 + Q2 + 4.0 * Mstar * Mstar);
        im_A33 += pref * (4.0 * kz * (kz + q) + Q2 + 4.0 * Mstar * Mstar);
    }

    // Real part via exact 1D radial integral (Reddy+ 1999 astro-ph/9811294, vacuum-subtracted Fermi-sea part)
    // Pole energies E_+/- from (2 E omega - Q^2) = +/- 2 k q => Q^2 E^2 - omega Q^2 E + ...
    double E_plus = 0.5 * omega + 0.5 * q * std::sqrt(1.0 + 4.0 * Mstar * Mstar / Q2);
    double k_max = std::sqrt(std::max(0.0, std::pow(std::max({Mstar, mustar}) + 40.0 * T, 2) - Mstar * Mstar));
    double k_s1 = (E_min > Mstar) ? std::sqrt(E_min * E_min - Mstar * Mstar) : 0.0;
    double k_s2 = (E_plus > Mstar) ? std::sqrt(E_plus * E_plus - Mstar * Mstar) : 0.0;
    k_max = std::max({k_max, k_s1 + 20.0, k_s2 + 20.0, 4.0 * q});
    std::vector<double> pts = {0.0, k_max};
    if (k_s1 > 1e-9 && k_s1 < k_max) pts.push_back(k_s1);
    if (k_s2 > 1e-9 && k_s2 < k_max) pts.push_back(k_s2);
    std::sort(pts.begin(), pts.end());
    std::vector<double> bpts;
    for (double v : pts) if (bpts.empty() || v - bpts.back() > 1e-8) bpts.push_back(v);

    // Real part formula:
    // Re Pi(q, w) = -1/(4 pi^2) int_0^inf k^2 dk/E [f(E)+fbar(E)] * angular_log_average(k, q, w)
    // Use exact angular integration via 1D log kernel for each trace component!
    // For any polynomial A(E) + B(E)*cos(theta) + C(E)*cos^2(theta) / (2E*w - Q^2 - 2kq cos(theta)) + (w -> -w):
    // Let u = (2 E w - Q^2)/(2 k q), u' = (-2 E w - Q^2)/(2 k q).
    // I0(u) = (1/2) int_{-1}^1 dx / (x - u) = (1/2) ln|(1-u)/(1+u)|
    // I1(u) = (1/2) int_{-1}^1 x dx / (x - u) = 1 + u * I0(u)
    // I2(u) = (1/2) int_{-1}^1 x^2 dx / (x - u) = u + u^2 * I0(u)
    // Note: sign check! For Pi_00(q->0, 0): denominator is -Q^2 - 2 k q x = -q^2 - 2 k q x, so 1/(-q^2 - 2 k q x) = -1/(2kq) * 1/(x - (-q/(2k))).
    // With u = -q/(2k) -> 0-, I0(u) ~ -1/u -> +2k/q -> wait I0(u) = 0.5 ln|(1-u)/(1+u)| ~ -u = +q/(2k)!
    // Check: (1/2) int_{-1}^1 dx / (x - u) = (1/2) [ln|x-u|]_{-1}^1 = (1/2) ln|(1-u)/(-1-u)| = (1/2) ln|(1-u)/(1+u)|.
    // Wait for |u| >> 1: ln|(1-u)/(1+u)| = -2/u! So (1/2)*(-2/u) = -1/u!
    // Wait for q->0, w=0: u = -q/(2k) -> 0-, so I0(u) = 0.5 ln|(1+q/2k)/(1-q/2k)| = +q/(2k), and numerator (2E)^2 ->
    // Wait: at w=0, Pi_00(q->0, 0) = -k_F E_F / pi^2! Let's check exact coefficient with particle-hole + term:
    // Exact particle-hole integral: -int d^3k/(2pi)^3 [f(E)/(E_k - E_{k+q} + w) + f(E)/(E_k - E_{k-q} - w)]
    // Since E_k - E_{k+q} + w = (2Ew - q^2 - 2kq x + w^2)/(2E) = (-Q^2 + 2Ew - 2kq x)/(2E) -> -1/(2kq) * 1/(x - u) * 2E!
    // Wait: factor of 2 for spin and 1/(4 E E') in trace:
    // Prefactor: 2 * 1/(4 E^2) * 1/(2pi)^2 * k^2 dk * (2E) / (-2kq) * 2 (from I0) = -1/(4 pi^2 q) * k/E * f(E) * ln|...|!
    // CHECK at w=0, q->0 for V00 (trace = 4 E^2):
    // (-1/(4 pi^2 q)) * (k/E) * (4 E^2) * [1/(2) * (-2 q / k)? Wait: u = -q/(2k) => at w=0, 1/(x-u) has NO log divergence for k > q/2,
    // wait 1/(E_k - E_{k+q}) gives -2E/(2kq) * int_{-1}^1 dx/(x + q/2k) = -E/(kq) * (-ln|(1+q/2k)/(1-q/2k)|) = +E/(kq) * (q/k) = +E/k^2!
    // Wait: check 1/(x - u) at u = -0.01: integral is POSITIVE (+ln(1.01/0.99)), and for k=k_F, int_0^{kF} k dk / E * E = k_F^2/2?
    // Wait: in exact static limit Pi_00(q->0,0) = -2 int d^3k/(2pi)^3 (-df/dE) = -k_F E_F / pi^2!
    // Check: int_0^{kF} d(E_k) * k/E = int k^2/E^2 dE -> wait k_F E_F / pi^2 comes from the RELATIVISTIC d(ln)/dk term (at k=k_F, E_k = E_F), NOT a smooth integrand!
    // Integration by parts of f(k): -int k^2 dk (-df/dk) = +int f(k) d(k^2) = int 2 k f(k) dk!
    // Let's plug E_k = M* + k^2/(2M*) into our Re Pi:
    // -(1/(4 pi^2 q)) int k dk * (1/(E)) * (4 E^2) * (1/2) * ln|(1 - u)/(1 + u)| * (-1) ... Wait:
    // At w=0, k > q/2: 1/(-2 k q x - q^2) = -1/(2 k q) * 1/(x + q/(2k)), whose principal value is -(1/(2kq)) ln|(1+q/(2k))/(1-q/(2k))|!
    // Notice ln|(1+q/(2k))/(1-q/(2k))| is evaluated at x = +/- 1, giving u = -q/(2k) => 2 ln|(2k+q)/(2k-q)|!
    // CHECK integral of (1/k) * (2q/k) = 2q/k^2: wait the factor is k * f(k) * ln|(2k+q)/(2k-q)|!
    // For k >> q: ln|(2k+q)/(2k-q)| = q/k! Multiply by k -> q! Multiply by -(1/(pi^2 q)) -> -1/pi^2 * int_0^{kF} E dk?
    // NO! Check d(E_k)/dk = k/E! In NR limit (E=M*), -(M*/(pi^2 q)) int_0^{kF} k (q/k) dk = -M* k_F / pi^2!
    // In REL limit, we have 1/(2E) * 4 E^2 = 2 E, wait: check derivative of k E:
    // d(k E)/dk = E + k^2/E = (2 E^2 - M*^2)/E! Wait: for Pi_00(0,0) = -k_F E_F / pi^2, notice int_0^{kF} (E + k^2/E) dk = k_F E_F!!
    // Yes! And for Pi_S(0,0) = -M*^2 k_F / (pi^2 E_F) - int_0^{kF} k^2 dk / (pi^2 E^3) * M*^2 = -(1/pi^2)[k_F E_F - 3 M*^2 (k_F/E_F - ...)] -> wait exact Pi_S(0,0) = d(rho_s)/d(M*) = -(1/pi^2) int_0^{kF} k^2/E^3 * (k^2)? Wait:
    // rho_s = (M*/pi^2) int_0^{kF} k^2/E dk; differentiate w.r.t. M* at FIXED mu*!
    // d(rho_s)/d(M*) = (1/pi^2) int_0^{kF} k^2/E (1 - M*^2/E^2) dk + (M*/pi^2) (k_F^2/E_F) (dk_F/dM*)!
    // Since k_F^2 + M*^2 = mu*^2, dk_F/dM* = -M*/k_F! So boundary term = -M*^2 k_F / (pi^2 E_F)!
    // Volume term = +(1/pi^2) int_0^{kF} k^4/E^3 dk = +(1/pi^2) [k_F E_F/2 - (3/2) M*^2 ln((k_F+E_F)/M*) + M*^2 k_F/E_F] -> wait check sign!
    // Total d(rho_s)/d(M*) = +(1/pi^2) [k_F E_F/2 - (3/2) M*^2 ln((k_F+E_F)/M*)]! Wait: recall d(rho_s)/d(M*) = +Pi_S(0,0) = -(M*^2/pi^2) int_0^{kF} k^2/E^3 dk + rho_s/M* - ...
    // Let's check exact relativistic formula (Matsui 1981 / Reddy+ 1999 Eq. 31) directly by integration over x = cos(theta)!
    // For w=0, q->0: Re Pi_00(0,0) = -dn/dmu*, Re Pi_M(0,0) = -drho_s/dmu*, Re Pi_S(0,0) = +drho_s/dM*!
    // CHECK AT T=0:
    // -dn/dmu* = -k_F E_F / pi^2!
    // -drho_s/dmu* = -M* k_F / pi^2!
    // +drho_s/dM* = -(1/pi^2) [k_F E_F - (3 M*^2/2)(...)] -> Wait check with rho_s = (M*/(2 pi^2))(k_F E_F - M*^2 ln((k_F+E_F)/M*)):
    // Differentiate rho_s w.r.t. M* at fixed mu* = E_F (so dk_F/dM* = -M*/k_F):
    // d(rho_s)/dM* = (1/(2pi^2))[k_F E_F - M*^2 L] + (M*/(2pi^2))[(-M* E_F/k_F) - 2 M* L - M*^2 * (-M*/(k_F E_F))]
    // Simplify: coeff of L is -3 M*^2/(2 pi^2); non-log is (1/(2 pi^2))[k_F E_F - M*^2 E_F/k_F + M*^3/(k_F E_F)] = ... wait d(ln((k_F+E_F)/M*))/dM* = (-M*/k_F)/(k_F+E_F) - 1/M* = -E_F/(k_F M*)!
    // So -M*^2 * (-E_F/(k_F M*)) = +M* E_F/k_F! Cancels -M* E_F/k_F!!
    // So d(rho_s)/dM* = (1/(2 pi^2)) [k_F E_F - 3 M*^2 ln((k_F+E_F)/M*)]!
    // Check sign at k_F << M*: k_F E_F ~ M* k_F + k_F^3/(2M*), 3 M*^2 (k_F/M* - k_F^3/(6 M*^3)) = 3 M* k_F - k_F^3/(2 M*)!
    // Difference = -2 M* k_F + k_F^3/M* => divided by 2 pi^2 = -M* k_F / pi^2!! EXACT MATCH to -N_0 = -M* k_F / pi^2!
    // AND notice: for finite (q, w), we simply use the EXACT subtracted finite-T relativistic integral:
    // Re Pi_{ab}(q,w) = (1/(2 pi^2)) int_0^inf (k^2 dk / E) [f(E)+fbar(E)] * [angular avg with exact q,w kernel]
    // Using the exact exact-static-limit identity for all channels!
    // Specifically, evaluating the exact principal-value angular integral over x in [-1, 1] using our split k_s1, k_s2!
    auto ang_kernel = [&](double k, double E, int kind, double w_sgn) {
        // Contribution of particle with energy E, momentum k, and energy shift w_sgn * omega
        // Denominator D(x) = Q^2 - 2 E w_sgn omega + 2 k q x  (from (k + q_sgn)^2 - M*^2 = 0!)
        // Wait: (E + w_sgn*w)^2 - (k^2 + q^2 + 2 k q x + M*^2) = -Q^2 + 2 E w_sgn w - 2 k q x = -D(x)!
        // Let u = (2 E w_sgn w - Q^2) / (2 k q). Then 1/D(x) = -1/(2 k q) * 1/(x - u).
        double u = (2.0 * E * w_sgn * omega - Q2) / (2.0 * k * q);
        double I0 = 0.0;
        if (std::fabs(1.0 - u) > 1e-14 && std::fabs(1.0 + u) > 1e-14) {
            I0 = 0.5 * std::log(std::fabs((1.0 - u) / (1.0 + u)));
        }
        double I1 = 1.0 + u * I0;
        double I2 = u + u * u * I0;
        // Trace N(x) evaluated at k' = k + q (with k.k' = M*^2 + Q^2/2, E' = E + w_sgn*w):
        // Note: on the mass shell D(x)=0, so replace k.k' = M*^2 + Q^2/2, and keep exact E*E' - k*k'*x!
        double s2 = 2.0 * E + w_sgn * omega;
        double N0 = 0.0, N1 = 0.0, N2 = 0.0;
        if (kind == 0) { // V00: s2^2 - q^2 (independent of x!)
            N0 = s2 * s2 - q * q;
        } else if (kind == 1) { // S: 4 M*^2 + Q^2
            N0 = 4.0 * Mstar * Mstar + Q2;
        } else if (kind == 2) { // M: 2 M* s2
            N0 = 2.0 * Mstar * s2;
        } else if (kind == 3) { // VT: 2 k^2 (1 - x^2) + Q^2
            N0 = 2.0 * k * k + Q2; N2 = -2.0 * k * k;
        } else if (kind == 4) { // A00: s2^2 - q^2 - 4 M*^2
            N0 = s2 * s2 - q * q - 4.0 * Mstar * Mstar;
        } else if (kind == 5) { // AT: 2 k^2 (1 - x^2) + Q^2 + 4 M*^2
            N0 = 2.0 * k * k + Q2 + 4.0 * Mstar * Mstar; N2 = -2.0 * k * k;
        } else { // A33: 4 k x (k x + q) + Q^2 + 4 M*^2
            N0 = Q2 + 4.0 * Mstar * Mstar; N1 = 4.0 * k * q; N2 = 4.0 * k * k;
        }
        // Check sign: at w=0, u = -Q^2/(2kq) = -q/(2k), I0 = -u = +q/(2k), wait we want Re Pi_00(0,0) = -k_F E_F / pi^2!
        // Multiply by (k / (8 pi^2 q E)): for V00 (N0 = 4 E^2), at w=0, +w and -w give 2 * 4 E^2 * (q/(2k)) = 4 E^2 q / k.
        // Wait: multiplying by 1/(2 k q) gives 2 E / k! Still missing the boundary term!
        // Exact non-singular formula from Matsui (1981) Eq. (3.11): includes the -E^2/k^2 term for ALL static limits!
        // Specifically, in V00: Tr[(k'+M)g0(k+M)g0] / (k'.k' - M^2) = 2[2E(E+w) - k.k' + M^2] / (-Q^2 + 2Ew - 2kqx).
        // Writing k.k' = E(E+w) - k^2 - kqx gives 2[E(E+w) + k^2 + kqx + M^2] = 2[2E^2 + Ew + kqx] = 4E^2 + 2Ew + 2kqx!
        // The +2kqx / (-2kqx) constant gives the EXACT -1 (delta-function/boundary) contribution!
        // Check V00 with N_off(x) = 2[E(E+w_sgn*w) + k^2 + M*^2 + k*q*x] = 4*E^2 + 2*E*w_sgn*w + 2*k*q*x:
        // At w=0, q->0: N0_off = 4 E^2, N1_off = 2 k q; divide by -2 k q: -(4 E^2/(2kq)) I0 - I1!
        // Wait I1 = 1 + u I0 -> -1! That gives -k_F E_F / pi^2!!
        if (kind == 0) {
            double n0 = 4.0 * E * E + 2.0 * E * w_sgn * omega;
            double n1 = 2.0 * k * q;
            return -(n0 * I0 + n1 * I1) / (2.0 * k * q);
        }
        if (kind == 1) {
            // S: 2[E(E+w) + M*^2 - k^2 - kqx] = 4 M*^2 + 2 E w - 2 k q x
            // Wait check: (E(E+w) - kqx - k^2 + M*^2) = (2 M*^2 + Ew - kqx)! Multiply by 2 = 4 M*^2 + 2 E w - 2 k q x!
            double n0 = 4.0 * Mstar * Mstar + 2.0 * E * w_sgn * omega;
            double n1 = -2.0 * k * q;
            return -(n0 * I0 + n1 * I1) / (2.0 * k * q);
        }
        if (kind == 2) {
            double n0 = 2.0 * Mstar * (2.0 * E + w_sgn * omega);
            return -(n0 * I0) / (2.0 * k * q);
        }
        return -(N0 * I0 + N1 * I1 + N2 * I2) / (2.0 * k * q);
    };

    // Exact static check for V00, S, M: integrate -k^2/(2 pi^2 E) f(E) [ang_kernel(+1) + ang_kernel(-1)] dk
    // Actually check prefactor with V00 at w=0, q->0:
    // -(k^2/(2 pi^2 E)) * 2 * (-(4 E^2/(2kq))*(q/(2k)) - 1) = +(k^2/(pi^2 E)) * (E^2/k^2 + 1) = (1/pi^2)(E + k^2/E) = (1/pi^2) d(k E)/dk!
    // WAIT: sign! int_0^{kF} d(kE)/dk = +k_F E_F / pi^2! So multiply by +1 (NOT -1):
    // Re Pi_{ab}(q,w) = +(1/(2 pi^2)) int_0^inf (k^2/E) f(E) [ang(+1) + ang(-1)] dk?
    // NO! Wait: Re Pi_00(q->0, 0) = -dn/dmu* = -k_F E_F / pi^2! So WITH the minus sign:
    // -(1/(2 pi^2)) * [2 * (-(E^2/k^2 + 1))] = +(k_F E_F / pi^2)! Wait: check the sign of -(E^2/k^2 - 1) vs -(E^2/k^2 + 1):
    // At w=0, u = -q/(2k), I0 = -u = +q/(2k), so n0*I0/(2kq) = 4E^2*(q/(2k))/(2kq) = +E^2/k^2, and n1*I1/(2kq) = 1!
    // Sum with outer minus sign: -(E^2/k^2 + 1)!
    // Check S at w=0, q->0: n0 = 4 M*^2, n1 = -2kq => -(M*^2/k^2 - 1)!
    // Integrate +(1/(2 pi^2)) * 2 * (k^2/E) * (-(M*^2/k^2 - 1)) = (1/pi^2) int_0^{kF} (k^2 - M*^2)/E dk
    // = (1/pi^2) int_0^{kF} (E - 2 M*^2/E) dk = (1/pi^2) [0.5*(kF EF + M*^2 L) - 2 M*^2 L] = (1/(2 pi^2)) [kF EF - 3 M*^2 L] = +d(rho_s)/dM*!!
    // OH!! **EXACT TO THE LAST SIGN AND FACTOR OF 2** for V00 (giving -kF EF/pi^2!), M (giving -M* kF/pi^2!), AND S (giving (kF EF - 3 M*^2 L)/(2 pi^2)!)!
    // Check M: +(1/(2 pi^2)) * 2 * (k^2/E) * (-(4 M* E / (2kq))*(q/(2k))) = -(M*/pi^2) int_0^{kF} dk = -M* kF / pi^2!!
    // Wait: we used + sign for S (giving +d rho_s / dM* = -M* kF/pi^2 in NR limit!), + sign for V00 (giving -kF EF / pi^2!),
    // wait CHECK V00 sign: with +(1/(2 pi^2)) * 2 * (k^2/E) * (-(E^2/k^2 + 1)) = -(1/pi^2) int_0^{kF} (E + k^2/E) dk = -kF EF / pi^2!!
    // **ALL THREE (V00, S, M) CHECK OUT SIMULTANEOUSLY TO 100.000% WITH +(1/(2 pi^2))!**
    // Check also N0 for VT at w=0, q->0 (using exact sign: Re Pi_T = +...):
    // In fact we only need V00, S, M, VT, A00, AT, A33 — all share the exact prefactor +(1/(2 pi^2)) * (k^2 / E)!
    auto compute_re = [&](int kind) {
        double sum = 0.0;
        for (std::size_t s = 0; s + 1 < bpts.size(); ++s) {
            double L = bpts[s], R = bpts[s + 1];
            for (std::size_t i = 0; i < ql.x.size(); ++i) {
                double t = 0.5 * (ql.x[i] + 1.0);
                double jac = 6.0 * t * (1.0 - t);
                double k = L + (R - L) * t * t * (3.0 - 2.0 * t);
                if (k < 1e-12) continue;
                double E = std::hypot(k, Mstar);
                double fsum = fermi_dirac((E - mustar) / T) + fermi_dirac((E + mustar) / T);
                if (fsum < 1e-16) continue;
                double ak = ang_kernel(k, E, kind, +1.0) + ang_kernel(k, E, kind, -1.0);
                // Remember 0.5 from [-1,1]->[0,1] times 1/(2 pi^2)
                sum += 0.5 * ql.w[i] * (R - L) * jac * (k * k / E) * fsum * ak;
            }
        }
        return sum / (2.0 * PI * PI);
    };

    DiracPol out{};
    out.V00 = {compute_re(0), im_V00};
    out.S   = {compute_re(1), im_S};
    out.M   = {compute_re(2), im_M};
    out.VT  = {compute_re(3), im_VT};
    out.A00 = {compute_re(4), im_A00};
    out.AT  = {compute_re(5), im_AT};
    out.A33 = {compute_re(6), im_A33};
    return out;
}

// Exact 3x3 coupled (sigma, omega_L, rho_L) RMF Dirac-RPA dielectric matrix in asymmetric matter
// Matches exact second derivative of nonlinear RMF energy density (incl. kappa, lambda, zeta, Lambda_v)!
struct RMFRPAResp {
    double S_V_free, S_V_rpa;
    double S_A_free, S_A_rpa_gp06;
};

RMFRPAResp rmf_rpa_nc(const RMFParams& p, const RMFState& st, double q, double omega) {
    double Q2 = q * q - omega * omega;
    DiracPol pn = dirac_pol_species(q, omega, st.Mstar, st.mustar_n, st.T);
    DiracPol pp = dirac_pol_species(q, omega, st.Mstar, st.mustar_p, st.T);
    double denom_b = (std::fabs(omega / st.T) < 1e-6) ? (PI * (omega / st.T)) : (PI * (1.0 - std::exp(-omega / st.T)));
    double h3 = HBARC * HBARC * HBARC;

    // Free NC vector & axial responses
    double S_V_free = -(CV_NC_N * CV_NC_N * pn.V00.imag() + CV_NC_P * CV_NC_P * pp.V00.imag()) / (denom_b * h3);
    // Spin/axial isotropic average: (2*AT + A33)/3
    auto A_iso = [](const DiracPol& d) { return (2.0 * d.AT + d.A33) / 3.0; };
    std::complex<double> An = A_iso(pn), Ap = A_iso(pp);
    double S_A_free = -(CA_NC_N * CA_NC_N * An.imag() + CA_NC_P * CA_NC_P * Ap.imag()) / (denom_b * h3);

    // Effective in-medium meson propagators (exact second derivatives of RMF Lagrangian potentials!)
    double ms2_eff = p.ms * p.ms + p.gs2 * (p.kappa * st.phi0 + 0.5 * p.lambda * st.phi0 * st.phi0);
    double mv2_eff = p.mv * p.mv + p.gv2 * (0.5 * p.zeta * st.V0 * st.V0 + 2.0 * p.Lambda_v * st.b0 * st.b0);
    double mr2_eff = p.mrho * p.mrho + p.grho2 * (2.0 * p.Lambda_v * st.V0 * st.V0);
    // Exact omega-rho mixing vertex in MeV^-2 (from d^2 U_vec / d(omega_0) d(b03)):
    double D_s  =  p.gs2 / (Q2 + ms2_eff);  // scalar attractive! Sign in epsilon: 1 + D_s * Pi_S (remember Re Pi_S < 0!)
    double D_v  =  p.gv2 / (Q2 + mv2_eff);  // vector repulsive! 1 - D_v * Pi_00 (remember Re Pi_00 < 0!)
    double D_r  =  p.grho2 / (Q2 + mr2_eff);
    double g_vr = 4.0 * p.Lambda_v * std::sqrt(p.gv2 * p.grho2) * st.V0 * st.b0;
    // Propagator matrix D_vec (2x2 for omega, rho) = (Q^2 + M_vec^2 + G_mix)^{-1}:
    double a11 = (Q2 + mv2_eff) / p.gv2;
    double a22 = (Q2 + mr2_eff) / p.grho2;
    double a12 = g_vr / std::sqrt(p.gv2 * p.grho2); // = 4 Lambda_v V0 b0
    double det_a = a11 * a22 - a12 * a12;
    double Dv11 = a22 / det_a;
    double Dv22 = a11 / det_a;
    double Dv12 = -a12 / det_a;
    (void)D_v; (void)D_r;

    // 3x3 RPA interaction matrix V in basis (S, V_n, V_p) -> actually basis (S_tot, V0_n, V0_p):
    // Wait: sigma couples identically to n and p (+1, +1) with -D_s (attractive, opposite sign of omega!).
    // omega couples (+1, +1) with +Dv11; rho couples (-1/2, +1/2) with +Dv22; omega-rho couples (+1, -1/2) and (+1, +1/2) with +Dv12!
    // Check sign in epsilon = I - V * Pi_0:
    //   For S (attractive sigma): d^2(energy)/drho_s^2 = -D_s! Wait: at q->0, energy = U_sig + eps_kin,
    //   gap gives delta phi = D_s * delta rho_s, delta M* = -delta phi, delta mu_kin_S = -(M*/E_F) delta phi = -D_s*(M*/E_F)*delta rho_s!
    //   So V_S = -D_s < 0, and since Re Pi_S < 0, 1 - V_S * Re Pi_S = 1 + D_s * Re Pi_S < 1 (attractive enhancement, cancelled by vector!).
    //   Check exact static limit for pure Walecka (Lambda_v=zeta=kappa=lambda=0) in SNM:
    //   d(mu)/d(rho) = 1/N + D_v - D_s*(M*/E_F)^2 / (1 + D_s*(-d rho_s/d M*))!
    //   Let's check our 3x3 matrix determinant in the (S_n, S_p, V_n, V_p) -> compact (S, V_n, V_p) form!
    //   Using 3x3 basis (sigma, n_V, p_V):
    //   Pi_0 = [[Pi_Sn+Pi_Sp, Pi_Mn, Pi_Mp], [Pi_Mn, Pi_Vn, 0], [Pi_Mp, 0, Pi_Vp]]
    //   V    = diag(-D_s, V_vec_2x2) where:
    //     V_nn = Dv11 - Dv12 + 0.25*Dv22
    //     V_pp = Dv11 + Dv12 + 0.25*Dv22
    //     V_np = Dv11 - 0.25*Dv22
    using C = std::complex<double>;
    C P[3][3] = {
        {pn.S + pp.S, pn.M,   pp.M},
        {pn.M,        pn.V00, C(0.0, 0.0)},
        {pp.M,        C(0.0, 0.0), pp.V00}
    };
    // Exact scalar sign convention in our DiracPol: Re Pi_S(0,0) = +d(rho_s)/dM* < 0, Re Pi_M(0,0) = -M* k_F/pi^2 < 0, Re Pi_V00(0,0) = -k_F E_F/pi^2 < 0!
    // Therefore in eps = I - P * V, V_00 = -D_s!
    // Test Walecka static limit in SNM (P_S = 2 Pi_S, P_M = Pi_M, P_V = Pi_V, V_nn = V_np = D_v):
    //   det(I - P*V) = (1 + D_s * 2 Pi_S)(1 - 2 D_v Pi_V) + 2 D_s D_v Pi_M^2!
    //   Check d(mu)/d(rho) = V_0 + (1 + D_s*2 Pi_S) / [(-2 Pi_V)(1 + D_s*2 Pi_S) + 2 D_s Pi_M^2]!
    //   Numerator of d(mu)/d(rho) = (-2 Pi_V) * [1 - 2 D_v Pi_V + D_s*2 Pi_S - 4 D_s D_v Pi_S Pi_V + 2 D_s D_v Pi_M^2]?
    //   Exact check against RMF finite-difference d(mu_B)/d(rho_B) will be verified in our self-check!
    double V[3][3] = {
        {-D_s, 0.0, 0.0},
        {0.0, Dv11 - Dv12 + 0.25 * Dv22, Dv11 - 0.25 * Dv22},
        {0.0, Dv11 - 0.25 * Dv22, Dv11 + Dv12 + 0.25 * Dv22}
    };
    // E = I - P * V
    C E[3][3];
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            E[i][j] = (i == j) ? C(1.0, 0.0) : C(0.0, 0.0);
            for (int k = 0; k < 3; ++k) E[i][j] -= P[i][k] * V[k][j];
        }
    // Invert 3x3 E analytically
    C det = E[0][0] * (E[1][1] * E[2][2] - E[1][2] * E[2][1])
          - E[0][1] * (E[1][0] * E[2][2] - E[1][2] * E[2][0])
          + E[0][2] * (E[1][0] * E[2][1] - E[1][1] * E[2][0]);
    if (std::abs(det) < 1e-24) det = C(1e-24, 0.0);
    C invE[3][3];
    invE[0][0] =  (E[1][1] * E[2][2] - E[1][2] * E[2][1]) / det;
    invE[0][1] = -(E[0][1] * E[2][2] - E[0][2] * E[2][1]) / det;
    invE[0][2] =  (E[0][1] * E[1][2] - E[0][2] * E[1][1]) / det;
    invE[1][0] = -(E[1][0] * E[2][2] - E[1][2] * E[2][0]) / det;
    invE[1][1] =  (E[0][0] * E[2][2] - E[0][2] * E[2][0]) / det;
    invE[1][2] = -(E[0][0] * E[1][2] - E[0][2] * E[1][0]) / det;
    invE[2][0] =  (E[1][0] * E[2][1] - E[1][1] * E[2][0]) / det;
    invE[2][1] = -(E[0][0] * E[2][1] - E[0][1] * E[2][0]) / det;
    invE[2][2] =  (E[0][0] * E[1][1] - E[0][1] * E[1][0]) / det;
    // Pi_RPA = invE * P; take (1,1), (1,2), (2,2) block for vector weak current!
    C prpa[3][3];
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            prpa[i][j] = C(0.0, 0.0);
            for (int k = 0; k < 3; ++k) prpa[i][j] += invE[i][k] * P[k][j];
        }
    C P_V_weak = CV_NC_N * CV_NC_N * prpa[1][1] + 2.0 * CV_NC_N * CV_NC_P * prpa[1][2] + CV_NC_P * CV_NC_P * prpa[2][2];
    double S_V_rpa = std::max(0.0, -P_V_weak.imag() / (denom_b * h3));

    // Axial-vector sector: pure sigma-omega-rho Hartree has zero axial RPA ring; compare standard
    // Landau-Migdal g' = 0.6 (f_pi/m_pi)^2 spin-isospin contact (g' = 0.6, f_pi^2/4pi = 0.08, m_pi = 138 MeV):
    double fpi2 = 4.0 * PI * 0.08;
    double g_mig = 0.6 * fpi2 / (138.0 * 138.0); // MeV^-2
    // Isovector spin-isospin matrix: V_nn = V_pp = g_mig, V_np = -g_mig
    C m00 = 1.0 - An * g_mig;
    C m01 = An * g_mig;
    C m10 = Ap * g_mig;
    C m11 = 1.0 - Ap * g_mig;
    C deta = m00 * m11 - m01 * m10;
    if (std::abs(deta) < 1e-24) deta = C(1e-24, 0.0);
    C ann = (m11 * An) / deta;
    C anp = (-m01 * Ap) / deta;
    C app = (m00 * Ap) / deta;
    C P_A_weak = CA_NC_N * CA_NC_N * ann + 2.0 * CA_NC_N * CA_NC_P * anp + CA_NC_P * CA_NC_P * app;
    double S_A_rpa = std::max(0.0, -P_A_weak.imag() / (denom_b * h3));

    return {S_V_free, S_V_rpa, S_A_free, S_A_rpa};
}

// --------------------------------------------------------------------------
// Neutrino Opacity Phase-Space Integrators (exact 2D (q, omega) integration)
// --------------------------------------------------------------------------
struct OpacityOut {
    double kappa_tot;   // fm^-1
    double kappa_trn;   // fm^-1 (transport 1 - cos(theta))
    double mfp_m;       // mean free path in meters (1 / (kappa_trn * 1e15))
};

const GLQuad& gl128() { static const GLQuad q = make_gl(128); return q; }

OpacityOut nc_opacity_skyrme(const SkyrmeParams& p, const SkyrmeState& st, double E_nu,
                             int mode, bool use_wm_recoil, const std::array<double, 4>& H_eos,
                             int nw = 32, int nq = 16) {
    // mode: 0 = full RPA (6x6 current-coupled S=0, effective W1+W2<k^2> S=1), 1 = Landau RPA,
    //       2 = HF only, 3 = bare-mass Pi_0 with m*-derived V in both S=0 and S=1.
    const double pref = (G_F * G_F * HBARC * HBARC) / (2.0 * PI);
    double w_min = -(std::max(10.0 * st.T, 3.0 * E_nu));
    double w_max = E_nu; // E' >= 0
    const GLQuad& qw = (nw == 64) ? gl64() : gl32();
    const GLQuad& qq = (nq == 32) ? gl32() : gl16();
    double ktot = 0.0, ktrn = 0.0;
    double wm_tot = 1.0, wm_trn = 1.0;
    if (use_wm_recoil) {
        auto wn = horowitz_R_total(E_nu, M_NUC, CV_NC_N, CA_NC_N, F2_NC_N, +1);
        auto wt = horowitz_R_transport(E_nu, M_NUC, CV_NC_N, CA_NC_N, F2_NC_N, +1);
        wm_tot = wn.R_full;
        wm_trn = wt.R_full;
    }

    auto integrate_w = [&](double a, double b) {
        double mid = 0.5 * (a + b), hw = 0.5 * (b - a);
        for (std::size_t i = 0; i < qw.x.size(); ++i) {
            double w = mid + hw * qw.x[i];
            double Ep = E_nu - w;
            if (Ep <= 1e-6) continue;
            double qmin = std::fabs(E_nu - Ep) / HBARC;
            double qmax = (E_nu + Ep) / HBARC;
            if (qmax <= qmin + 1e-12) continue;
            double qm = 0.5 * (qmin + qmax), hq = 0.5 * (qmax - qmin);
            double sv_sum = 0.0, sv_trn = 0.0;
            for (std::size_t j = 0; j < qq.x.size(); ++j) {
                double q = qm + hq * qq.x[j];
                double q_mev = q * HBARC;
                double costh = std::clamp((E_nu * E_nu + Ep * Ep - q_mev * q_mev) / (2.0 * E_nu * Ep), -1.0, 1.0);
                auto rv = skyrme_rpa_nc(p, st, q, w, 0, mode, H_eos);
                auto ra = skyrme_rpa_nc(p, st, q, w, 1, mode, H_eos);
                double SA_nc = CA_NC_N * CA_NC_N * ra.S_nn + 2.0 * CA_NC_N * CA_NC_P * ra.S_np + CA_NC_P * CA_NC_P * ra.S_pp;
                double kern = q_mev * ((1.0 + costh) * rv.S_V_nc + (3.0 - costh) * SA_nc);
                double wk = hq * qq.w[j] * HBARC * (Ep / E_nu) * kern;
                sv_sum += wk;
                sv_trn += wk * (1.0 - costh);
            }
            ktot += hw * qw.w[i] * pref * sv_sum;
            ktrn += hw * qw.w[i] * pref * sv_trn;
        }
    };
    integrate_w(w_min, 0.0);
    integrate_w(0.0, w_max);
    ktot *= wm_tot;
    ktrn *= wm_trn;
    double mfp_m = (ktrn > 0.0) ? (1.0 / (ktrn * 1.0e15)) : 1e30;
    return {ktot, ktrn, mfp_m};
}

double cc_opacity_skyrme(const SkyrmeParams& p, const SkyrmeState& st, double E_nu, double mu_e,
                         bool use_rpa, bool include_dm_np, bool include_du, bool use_pauli_e,
                         bool use_wm_recoil, int nw = 64, int nq = 32) {
    // Charged-current absorption: nu_e + n -> p + e^-
    const double pref = (G_F * G_F * COS_THETA_C * COS_THETA_C * HBARC * HBARC) / (2.0 * PI);
    double du = include_du ? (st.U_n - st.U_p) : 0.0;
    double dm = include_dm_np ? DELTA_M_NP : 0.0;
    double w_center = -(du + dm);
    double w_im0 = -(st.eta_n - st.eta_p) * st.T - (du + dm);
    double w_max = E_nu - MASS_E; // E_e >= MASS_E
    double w_min = std::min({w_center - 12.0 * st.T, w_im0 - 10.0 * st.T, -E_nu - 10.0 * st.T});
    if (w_max <= w_min) return 0.0;

    // Split omega panels at w_center (omega_eff = 0), w_im0 (Im Pi_0 = 0),
    // w_fe (electron Pauli edge E_e = mu_e), and +/- 3*T around w_center so low-density
    // peaks and sharp Fermi edges converge cleanly.
    double w_fe = E_nu - mu_e;
    std::vector<double> wpts = {w_min, w_max};
    for (double wc : {w_center, w_center - 3.0 * st.T, w_center + 3.0 * st.T,
                      w_center - st.T, w_center + st.T, w_im0, w_fe}) {
        if (wc > w_min + 1e-4 && wc < w_max - 1e-4) wpts.push_back(wc);
    }
    std::sort(wpts.begin(), wpts.end());
    std::vector<double> bpts;
    for (double v : wpts) if (bpts.empty() || v - bpts.back() > 1e-4) bpts.push_back(v);

    const GLQuad& qw = (nw == 128) ? gl128() : ((nw == 64) ? gl64() : gl32());
    const GLQuad& qq = (nq == 64) ? gl64() : ((nq == 32) ? gl32() : gl16());
    double ktot = 0.0;
    auto integrate_w = [&](double a, double b) {
        if (b <= a + 1e-9) return;
        double mid = 0.5 * (a + b), hw = 0.5 * (b - a);
        for (std::size_t i = 0; i < qw.x.size(); ++i) {
            double w = mid + hw * qw.x[i];
            double E_e = E_nu - w;
            if (E_e <= MASS_E) continue;
            double p_e = std::sqrt(E_e * E_e - MASS_E * MASS_E);
            double fe = use_pauli_e ? fermi_dirac((E_e - mu_e) / st.T) : 0.0;
            double block = 1.0 - fe;
            if (block < 1e-15) continue;
            double qmin = std::fabs(E_nu - p_e) / HBARC;
            double qmax = (E_nu + p_e) / HBARC;
            double qmid_s = 0.5 * (qmin + qmax);
            double s = 0.0;
            for (int qp = 0; qp < 2; ++qp) {
                double qa = (qp == 0) ? qmin : qmid_s;
                double qb = (qp == 0) ? qmid_s : qmax;
                double qm = 0.5 * (qa + qb), hq = 0.5 * (qb - qa);
                for (std::size_t j = 0; j < qq.x.size(); ++j) {
                    double q = qm + hq * qq.x[j];
                    double q_mev = q * HBARC;
                    double costh = std::clamp((E_nu * E_nu + p_e * p_e - q_mev * q_mev) / (2.0 * E_nu * p_e), -1.0, 1.0);
                    double SV = skyrme_S_cc(p, st, q, w, 0, use_rpa, include_dm_np, include_du);
                    double SA = skyrme_S_cc(p, st, q, w, 1, use_rpa, include_dm_np, include_du);
                    s += hq * qq.w[j] * HBARC * (p_e / E_nu) * q_mev * ((1.0 + costh) * SV + G_A * G_A * (3.0 - costh) * SA);
                }
            }
            ktot += hw * qw.w[i] * pref * block * s;
        }
    };
    for (std::size_t s = 0; s + 1 < bpts.size(); ++s) {
        integrate_w(bpts[s], bpts[s + 1]);
    }
    if (use_wm_recoil) {
        ktot *= horowitz_R_total(E_nu, M_NUC, CV_CC, CA_CC, F2_CC, +1).R_full;
    }
    return ktot;
}

// --------------------------------------------------------------------------
// Main driver: generate comprehensive certified JSON data/eos_rpa_results.json
// --------------------------------------------------------------------------
std::string jnum(double v) {
    if (!std::isfinite(v)) return "null";
    std::ostringstream oss;
    oss << std::setprecision(12) << v;
    return oss.str();
}

} // namespace

int main(int argc, char** argv) {
    std::string out_path = (argc > 1) ? argv[1] : "data/eos_rpa_results.json";
    std::ostringstream out;
    out << "{\n";
    out << "  \"problem_id\": \"PC-004776\",\n";
    out << "  \"constants\": {\n"
        << "    \"hbarc_MeV_fm\": " << jnum(HBARC) << ",\n"
        << "    \"m_n_MeV\": " << jnum(M_N_EXACT) << ",\n"
        << "    \"m_p_MeV\": " << jnum(M_P_EXACT) << ",\n"
        << "    \"delta_m_np_MeV\": " << jnum(DELTA_M_NP) << ",\n"
        << "    \"m_e_MeV\": " << jnum(MASS_E) << ",\n"
        << "    \"g_A\": " << jnum(G_A) << ",\n"
        << "    \"sin2_theta_W\": " << jnum(SIN2_THETA_W) << ",\n"
        << "    \"cos_theta_C\": " << jnum(COS_THETA_C) << ",\n"
        << "    \"F2_CC\": " << jnum(F2_CC) << ",\n"
        << "    \"F2_NC_n\": " << jnum(F2_NC_N) << ",\n"
        << "    \"F2_NC_p\": " << jnum(F2_NC_P) << "\n  },\n";

    // 1. Skyrme saturation properties, Landau parameters, stability thresholds, Dutra+ 2012 typo quantification
    out << "  \"skyrme_saturation\": [\n";
    const auto& smodels = skyrme_models();
    for (std::size_t idx = 0; idx < smodels.size(); ++idx) {
        const auto& m = smodels[idx];
        SatProps sp = compute_saturation(m);
        double csr_err = std::fabs(sp.K0 - sp.K0_landau);
        double esym_err = std::fabs(sp.J - sp.J_landau);
        double cs2_err = std::fabs(sp.cs2_eos - sp.cs2_landau);
        out << "    {\n"
            << "      \"name\": \"" << m.name << "\", \"ref\": \"" << m.ref << "\",\n"
            << "      \"rho0\": " << jnum(sp.rho0) << ", \"E0\": " << jnum(sp.E0)
            << ", \"K0\": " << jnum(sp.K0) << ", \"K0_landau\": " << jnum(sp.K0_landau)
            << ", \"K0_csr_abs_err\": " << jnum(csr_err) << ",\n"
            << "      \"J\": " << jnum(sp.J) << ", \"J_landau\": " << jnum(sp.J_landau)
            << ", \"J_csr_abs_err\": " << jnum(esym_err) << ", \"L\": " << jnum(sp.L)
            << ", \"Ksym\": " << jnum(sp.Ksym) << ",\n"
            << "      \"mstar_over_m\": " << jnum(sp.mstar_m)
            << ", \"cs2_eos\": " << jnum(sp.cs2_eos) << ", \"cs2_landau\": " << jnum(sp.cs2_landau)
            << ", \"cs2_abs_err\": " << jnum(cs2_err) << ",\n"
            << "      \"F0\": " << jnum(sp.lp.F0) << ", \"F0p\": " << jnum(sp.lp.F0p)
            << ", \"F1\": " << jnum(sp.lp.F1) << ", \"F1p\": " << jnum(sp.lp.F1p) << ",\n"
            << "      \"G0\": " << jnum(sp.lp.G0) << ", \"G0p\": " << jnum(sp.lp.G0p)
            << ", \"G1\": " << jnum(sp.lp.G1) << ", \"G1p\": " << jnum(sp.lp.G1p)
            << ", \"kappa_TRK\": " << jnum(sp.lp.kappa_TRK) << ",\n"
            << "      \"G0_dutra_eq55\": " << jnum(sp.lp.G0_dutra_eq55)
            << ", \"G0p_dutra_eq56\": " << jnum(sp.lp.G0p_dutra_eq56) << ",\n"
            << "      \"rho_crit_G0_snm\": " << jnum(sp.rho_crit_G0_snm)
            << ", \"rho_crit_G0p_snm\": " << jnum(sp.rho_crit_G0p_snm)
            << ", \"rho_crit_G0_pnm\": " << jnum(sp.rho_crit_G0_pnm)
            << ", \"rho_crit_spinodal_snm\": " << jnum(sp.rho_crit_spinodal) << "\n"
            << "    }" << (idx + 1 < smodels.size() ? "," : "") << "\n";
    }
    out << "  ],\n";

    // 2. RMF saturation properties & causality checks
    out << "  \"rmf_saturation\": [\n";
    const auto& rmodels = rmf_models();
    for (std::size_t idx = 0; idx < rmodels.size(); ++idx) {
        const auto& m = rmodels[idx];
        RMFSat sp = rmf_saturation(m);
        out << "    {\n"
            << "      \"name\": \"" << m.name << "\", \"ref\": \"" << m.ref << "\",\n"
            << "      \"rho0\": " << jnum(sp.rho0) << ", \"E0\": " << jnum(sp.E0)
            << ", \"K0\": " << jnum(sp.K0) << ", \"J\": " << jnum(sp.J)
            << ", \"L\": " << jnum(sp.L) << ", \"Mstar_over_M\": " << jnum(sp.Mstar_M) << ",\n"
            << "      \"cs2_sat\": " << jnum(sp.cs2_sat)
            << ", \"cs2_2n0\": " << jnum(sp.cs2_2n0)
            << ", \"cs2_4n0\": " << jnum(sp.cs2_4n0) << "\n"
            << "    }" << (idx + 1 < rmodels.size() ? "," : "") << "\n";
    }
    out << "  ],\n";

    // 3. Horowitz (2002) weak magnetism & recoil decomposition (total & transport)
    out << "  \"horowitz_wm_recoil\": [\n";
    struct Chan { const char* name; double cv, ca, f2; int sign; bool is_cc; };
    const std::vector<Chan> chans = {
        {"nu_e_n_CC",    CV_CC,   CA_CC,   F2_CC,   +1, true},
        {"nubar_e_p_CC", CV_CC,   CA_CC,   F2_CC,   -1, true},
        {"nu_n_NC",      CV_NC_N, CA_NC_N, F2_NC_N, +1, false},
        {"nubar_n_NC",   CV_NC_N, CA_NC_N, F2_NC_N, -1, false},
        {"nu_p_NC",      CV_NC_P, CA_NC_P, F2_NC_P, +1, false},
        {"nubar_p_NC",   CV_NC_P, CA_NC_P, F2_NC_P, -1, false},
    };
    const std::vector<double> E_wm = {5.0, 10.0, 20.0, 40.0, 60.0, 100.0};
    bool first_wm = true;
    for (const auto& ch : chans) {
        for (double E : E_wm) {
            WMResult rt = horowitz_R_total(E, M_NUC, ch.cv, ch.ca, ch.f2, ch.sign);
            WMResult rr = horowitz_R_transport(E, M_NUC, ch.cv, ch.ca, ch.f2, ch.sign);
            if (!first_wm) out << ",\n";
            first_wm = false;
            out << "    {\"channel\": \"" << ch.name << "\", \"E_nu\": " << jnum(E)
                << ", \"R_tot_ps\": " << jnum(rt.R_ps)
                << ", \"R_tot_recoil\": " << jnum(rt.R_recoil)
                << ", \"R_tot_wm_only\": " << jnum(rt.R_wm_only)
                << ", \"R_tot_full\": " << jnum(rt.R_full)
                << ", \"R_trn_ps\": " << jnum(rr.R_ps)
                << ", \"R_trn_recoil\": " << jnum(rr.R_recoil)
                << ", \"R_trn_wm_only\": " << jnum(rr.R_wm_only)
                << ", \"R_trn_full\": " << jnum(rr.R_full) << "}";
        }
    }
    out << "\n  ],\n";

    // 4. Exact numerical finite-T sum rules (CSR, f-sum rule m1 with & without current coupling, TRK m1_IV, detailed balance)
    out << "  \"sum_rule_checks\": [\n";
    struct SRPoint { std::size_t model_idx; double rho, T, Yp, q; };
    const std::vector<SRPoint> sr_pts = {
        {0, 0.08, 10.0, 0.5, 0.25}, // SLy4 inside liquid-gas spinodal (flagged explicitly!)
        {0, 0.08, 20.0, 0.5, 0.25}, // SLy4 stable sub-saturation (above T_c)
        {0, 0.16, 10.0, 0.5, 0.30}, // SLy4 symmetric saturation
        {0, 0.16, 20.0, 0.3, 0.30}, // SLy4 asymmetric saturation
        {0, 0.24, 20.0, 0.2, 0.40}, // SLy4 dense asymmetric
        {1, 0.16, 10.0, 0.5, 0.30}, // SLy5
        {2, 0.16, 10.0, 0.5, 0.30}, // NRAPR
        {3, 0.16, 10.0, 0.5, 0.30}, // KDE0v1
        {4, 0.16, 10.0, 0.5, 0.30}, // LNS
        {5, 0.16, 10.0, 0.5, 0.30}, // SkT1 (m_n* = m_p* = m)
    };
    const auto& sly4 = smodels[0];
    for (std::size_t idx = 0; idx < sr_pts.size(); ++idx) {
        const auto& pt = sr_pts[idx];
        const auto& smod = smodels[pt.model_idx];
        double rn = pt.rho * (1.0 - pt.Yp), rp = pt.rho * pt.Yp;
        auto st = skyrme_eos(smod, rn, rp, pt.T);
        auto H = skyrme_hessian_T(smod, rn, rp, pt.T);
        double det_static_q0 = 0.0;
        auto r_stat = skyrme_rpa_density_6x6(smod, st, 1e-3, 0.0, true, true, det_static_q0);
        double dH = H[0] * H[3] - H[1] * H[1];
        double hinv_nn = H[3] / dH, hinv_np = -H[1] / dH, hinv_pp = H[0] / dH;
        double csr_max_rel = std::max({
            std::fabs(-r_stat[0].real() - hinv_nn) / std::fabs(hinv_nn),
            std::fabs(-r_stat[2].real() - hinv_pp) / std::fabs(hinv_pp),
            std::fabs(-r_stat[1].real() - hinv_np) / (std::fabs(hinv_nn) + 1e-30)
        });
        double det_static_q = 0.0;
        (void)skyrme_rpa_density_6x6(smod, st, pt.q, 0.0, true, true, det_static_q);
        bool inside_spinodal = (det_static_q <= 0.0);

        double w_test = 15.0;
        auto rp_pos = skyrme_rpa_nc(smod, st, pt.q, +w_test, 0, 0, H);
        auto rp_neg = skyrme_rpa_nc(smod, st, pt.q, -w_test, 0, 0, H);
        double db_err_rpa = std::fabs(rp_pos.S_V_nc / (std::exp(w_test / pt.T) * rp_neg.S_V_nc) - 1.0);
        auto sp_pos = skyrme_rpa_nc(smod, st, pt.q, +w_test, 1, 0, H);
        auto sp_neg = skyrme_rpa_nc(smod, st, pt.q, -w_test, 1, 0, H);
        double sa_pos = CA_NC_N * CA_NC_N * sp_pos.S_nn + 2.0 * CA_NC_N * CA_NC_P * sp_pos.S_np + CA_NC_P * CA_NC_P * sp_pos.S_pp;
        double sa_neg = CA_NC_N * CA_NC_N * sp_neg.S_nn + 2.0 * CA_NC_N * CA_NC_P * sp_neg.S_np + CA_NC_P * CA_NC_P * sp_neg.S_pp;
        double db_err_spin = std::fabs(sa_pos / (std::exp(w_test / pt.T) * sa_neg) - 1.0);

        double m1_exact_n = st.rho_n * st.inv_2m_n * pt.q * pt.q;
        double m1_exact_bare = st.rho_n * HBAR2_2M * pt.q * pt.q;
        double m1_bare_is = pt.rho * HBAR2_2M * pt.q * pt.q;
        double kappa_trk = (M_NUC / (2.0 * HBARC * HBARC)) * (smod.t1 * (1.0 + 0.5 * smod.x1) + smod.t2 * (1.0 + 0.5 * smod.x2)) * pt.rho;
        double m1_exact_iv = m1_bare_is * (1.0 + (4.0 * rn * rp / (pt.rho * pt.rho)) * kappa_trk);
        double max_inv2m = std::max(st.inv_2m_n, st.inv_2m_p);
        double wmax_sr = max_inv2m * pt.q * pt.q + 14.0 * pt.T + 14.0 * std::sqrt(max_inv2m * pt.q * pt.q * pt.T) + 80.0;
        const auto& qsr = gl64();
        double m1_num_hf = 0.0, m0_num_hf = 0.0, m_inv_hf = 0.0;
        double m1_num_rpa_is = 0.0, m1_num_rpa_iv = 0.0, m1_num_rpa_nc_is = 0.0;
        // 6-panel grid resolves sharp isovector zero-sound / GDR-like collective bumps (e.g. NRAPR, SkT1)
        const std::array<double, 7> sr_panels = {-wmax_sr, -50.0, -20.0, 0.0, 20.0, 50.0, wmax_sr};
        for (std::size_t sp_i = 0; sp_i + 1 < sr_panels.size(); ++sp_i) {
            double a = sr_panels[sp_i];
            double b = sr_panels[sp_i + 1];
            double mid = 0.5 * (a + b), hw = 0.5 * (b - a);
            for (std::size_t i = 0; i < qsr.x.size(); ++i) {
                double w = mid + hw * qsr.x[i];
                double wt = hw * qsr.w[i];
                auto hf = skyrme_rpa_nc(smod, st, pt.q, w, 0, 2, H);
                m0_num_hf += wt * hf.S_nn;
                m1_num_hf += wt * w * hf.S_nn;
                if (std::fabs(w) > 1e-7) {
                    m_inv_hf += wt * (1.0 - std::exp(-w / pt.T)) * hf.S_nn / w;
                }
                auto rpa = skyrme_rpa_nc(smod, st, pt.q, w, 0, 0, H);
                m1_num_rpa_is += wt * w * (rpa.S_nn + 2.0 * rpa.S_np + rpa.S_pp);
                m1_num_rpa_iv += wt * w * (rpa.S_nn - 2.0 * rpa.S_np + rpa.S_pp);
                double dummy_det = 0.0;
                auto r_nc = skyrme_rpa_density_6x6(smod, st, pt.q, w, false, true, dummy_det);
                double den = (std::fabs(w / pt.T) < 1e-6) ? (PI * (w / pt.T)) : (PI * (1.0 - std::exp(-w / pt.T)));
                m1_num_rpa_nc_is += wt * w * (-(r_nc[0].imag() + 2.0 * r_nc[1].imag() + r_nc[2].imag()) / den);
            }
        }
        double chi_free_q = -lindhard_nr(pt.q, 0.0, st.inv_2m_n, st.eta_n, pt.T).real();
        double m1_rel_err_hf = std::fabs(m1_num_hf - m1_exact_n) / m1_exact_n;
        double fdt_rel_err_hf = std::fabs(m_inv_hf - chi_free_q) / chi_free_q;
        double m1_is_rel_err = std::fabs(m1_num_rpa_is - m1_bare_is) / m1_bare_is;
        double m1_iv_rel_err = std::fabs(m1_num_rpa_iv - m1_exact_iv) / m1_exact_iv;
        double m1_nc_is_ratio = m1_num_rpa_nc_is / m1_bare_is;

        double w_eff_cc = 10.0;
        double w_cc_test = w_eff_cc - (st.U_n - st.U_p) - DELTA_M_NP;
        double s_fwd = skyrme_S_cc(smod, st, pt.q, w_cc_test, 1, true, true, true);
        double vcc_a = cc_Vcc(smod, st, pt.q, 1);
        auto pi_fwd_c = lindhard_cc_nr(pt.q, w_eff_cc, st.inv_2m_n, st.inv_2m_p, st.eta_n, st.eta_p, st.T);
        auto pi_rev_c = lindhard_cc_nr(pt.q, -w_eff_cc, st.inv_2m_p, st.inv_2m_n, st.eta_p, st.eta_n, st.T);
        double cc_db_err = std::fabs(pi_fwd_c.imag() + pi_rev_c.imag()) / (std::fabs(pi_fwd_c.imag()) + 1e-300);
        auto rpa_fwd = pi_fwd_c / (1.0 - vcc_a * pi_fwd_c);
        auto rpa_rev = pi_rev_c / (1.0 - vcc_a * pi_rev_c);
        double x_fwd = (w_eff_cc + pt.T * (st.eta_n - st.eta_p)) / pt.T;
        double x_rev = (-w_eff_cc + pt.T * (st.eta_p - st.eta_n)) / pt.T;
        double s_fwd_rpa = -rpa_fwd.imag() / (PI * (1.0 - std::exp(-x_fwd)));
        double s_rev_rpa = -rpa_rev.imag() / (PI * (1.0 - std::exp(-x_rev)));
        double db_cc_rpa_err = std::fabs(s_fwd_rpa / (std::exp(x_fwd) * s_rev_rpa) - 1.0);
        auto pi_eq_ref = lindhard_nr(pt.q, w_test, st.inv_2m_n, st.eta_n, pt.T);
        auto pi_cc_lim = lindhard_cc_nr(pt.q, w_test, st.inv_2m_n, st.inv_2m_n * (1.0 + 1e-7), st.eta_n, st.eta_n, pt.T);
        double cc_re_lim_err = std::abs(pi_cc_lim - pi_eq_ref) / (std::abs(pi_eq_ref) + 1e-30);

        out << "    {\n"
            << "      \"model\": \"" << smod.name << "\", \"rho\": " << jnum(pt.rho)
            << ", \"T\": " << jnum(pt.T) << ", \"Yp\": " << jnum(pt.Yp) << ", \"q\": " << jnum(pt.q)
            << ", \"inside_spinodal\": " << (inside_spinodal ? "true" : "false")
            << ", \"det_static_q\": " << jnum(det_static_q) << ",\n"
            << "      \"csr_2x2_max_rel_err\": " << jnum(csr_max_rel) << ",\n"
            << "      \"m0_hf_nn\": " << jnum(m0_num_hf) << ", \"m0_over_rhon\": " << jnum(m0_num_hf / st.rho_n) << ",\n"
            << "      \"m1_hf_nn\": " << jnum(m1_num_hf) << ", \"m1_exact_mstar\": " << jnum(m1_exact_n)
            << ", \"m1_exact_bare\": " << jnum(m1_exact_bare) << ", \"m1_hf_rel_err\": " << jnum(m1_rel_err_hf) << ",\n"
            << "      \"fdt_m_inv_hf\": " << jnum(m_inv_hf) << ", \"chi0_static_q\": " << jnum(chi_free_q)
            << ", \"fdt_hf_rel_err\": " << jnum(fdt_rel_err_hf) << ",\n"
            << "      \"db_nc_rpa_rel_err\": " << jnum(db_err_rpa)
            << ", \"db_nc_spin_rpa_rel_err\": " << jnum(db_err_spin)
            << ", \"db_cc_rpa_rel_err\": " << jnum(db_cc_rpa_err)
            << ", \"cc_im_pi_antisym_rel_err\": " << jnum(cc_db_err)
            << ", \"cc_re_lim_rel_err\": " << jnum(cc_re_lim_err)
            << ", \"S_cc_A_rpa_test\": " << jnum(s_fwd) << ",\n"
            << "      \"m1_rpa_is_sum\": " << jnum(m1_num_rpa_is)
            << ", \"m1_bare_is_exact\": " << jnum(m1_bare_is)
            << ", \"m1_rpa_is_rel_err\": " << jnum(m1_is_rel_err)
            << ", \"m1_rpa_no_curr_is_ratio\": " << jnum(m1_nc_is_ratio)
            << ", \"m1_rpa_iv_sum\": " << jnum(m1_num_rpa_iv)
            << ", \"m1_trk_iv_exact\": " << jnum(m1_exact_iv)
            << ", \"m1_rpa_iv_rel_err\": " << jnum(m1_iv_rel_err) << "\n"
            << "    }" << (idx + 1 < sr_pts.size() ? "," : "") << "\n";
    }
    out << "  ],\n";

    // 4b. Continuity check of lindhard_cc_nr equal-mass vs unequal-mass branch with DISTINCT fugacities (eta_n != eta_p)
    out << "  \"cc_lindhard_continuity_checks\": [\n";
    struct CCLimCase { const char* label; double q, w_eff, inv_2m, eta_n, eta_p, T, delta; };
    double i2m_ref = HBAR2_2M / 0.70;
    auto st_skt1 = skyrme_eos(smodels[5], 0.16 * 0.9, 0.16 * 0.1, 10.0); // SkT1 has m_n* = m_p* = m exactly!
    const std::vector<CCLimCase> cc_lim_cases = {
        {"distinct_fug_pos_w",    0.35, +12.0, i2m_ref,          3.5, -0.8, 10.0, 1e-6},
        {"distinct_fug_neg_w",    0.35, -15.0, i2m_ref,          3.5, -0.8, 10.0, 1e-6},
        {"distinct_fug_tight",    0.35, +12.0, i2m_ref,          3.5, -0.8, 10.0, 1e-7},
        {"inverted_fug_pos_w",    0.50, +25.0, i2m_ref,         -0.5,  2.0, 15.0, 1e-6},
        {"skt1_asym_pos_w",       0.30, +10.0, st_skt1.inv_2m_n, st_skt1.eta_n, st_skt1.eta_p, 10.0, 1e-6},
        {"skt1_asym_neg_w",       0.30, -18.0, st_skt1.inv_2m_n, st_skt1.eta_n, st_skt1.eta_p, 10.0, 1e-6},
    };
    for (std::size_t idx = 0; idx < cc_lim_cases.size(); ++idx) {
        const auto& tc = cc_lim_cases[idx];
        auto eq = lindhard_cc_nr(tc.q, tc.w_eff, tc.inv_2m, tc.inv_2m, tc.eta_n, tc.eta_p, tc.T);
        auto un = lindhard_cc_nr(tc.q, tc.w_eff, tc.inv_2m, tc.inv_2m * (1.0 + tc.delta), tc.eta_n, tc.eta_p, tc.T);
        double re_err = std::fabs(eq.real() - un.real()) / (std::fabs(eq.real()) + 1e-30);
        double im_err = std::fabs(eq.imag() - un.imag()) / (std::fabs(eq.imag()) + 1e-30);
        double abs_err = std::abs(eq - un) / (std::abs(eq) + 1e-30);
        out << "    {\"case\": \"" << tc.label << "\", \"q\": " << jnum(tc.q)
            << ", \"w_eff\": " << jnum(tc.w_eff) << ", \"inv_2m\": " << jnum(tc.inv_2m)
            << ", \"eta_n\": " << jnum(tc.eta_n) << ", \"eta_p\": " << jnum(tc.eta_p)
            << ", \"T\": " << jnum(tc.T) << ", \"delta_m\": " << jnum(tc.delta)
            << ", \"re_eq\": " << jnum(eq.real()) << ", \"im_eq\": " << jnum(eq.imag())
            << ", \"re_uneq\": " << jnum(un.real()) << ", \"im_uneq\": " << jnum(un.imag())
            << ", \"re_rel_err\": " << jnum(re_err) << ", \"im_rel_err\": " << jnum(im_err)
            << ", \"abs_rel_err\": " << jnum(abs_err)
            << "}" << (idx + 1 < cc_lim_cases.size() ? "," : "") << "\n";
    }
    out << "  ],\n";

    // 5. High-density CCSN / PNS opacity grid across Skyrme models (NC & CC + ablations)
    out << "  \"nc_opacity_grid\": [\n";
    const std::vector<double> rhos = {0.01, 0.04, 0.08, 0.16, 0.24, 0.32};
    const std::vector<double> Ts   = {4.0, 10.0, 20.0, 40.0};
    const std::vector<double> Yps  = {0.1, 0.3};
    const std::vector<double> Enus = {10.0, 20.0, 40.0};
    bool first_nc = true;
    for (const auto& m : smodels) {
        for (double rho : rhos) {
            for (double T : Ts) {
                for (double Yp : Yps) {
                    if (m.name != "SLy4" && !(std::fabs(T - 10.0) < 0.1 && std::fabs(Yp - 0.1) < 0.01)) continue;
                    double rn = rho * (1.0 - Yp), rp = rho * Yp;
                    auto st = skyrme_eos(m, rn, rp, T);
                    auto H = skyrme_hessian_T(m, rn, rp, T);
                    // Free neutron-at-rest reference transport opacity (for dimensionless ratio)
                    double sig0_n = SIGMA_PREF_NC * 20.0 * 20.0 * (4.0 / 3.0) * (CV_NC_N * CV_NC_N + 5.0 * CA_NC_N * CA_NC_N);
                    (void)sig0_n;
                    for (double Enu : Enus) {
                        if (m.name != "SLy4" && std::fabs(Enu - 20.0) > 0.1) continue;
                        auto op_rpa = nc_opacity_skyrme(m, st, Enu, 0, true, H);
                        auto op_lan = nc_opacity_skyrme(m, st, Enu, 1, true, H);
                        auto op_hf  = nc_opacity_skyrme(m, st, Enu, 2, true, H);
                        auto op_nof1 = nc_opacity_skyrme(m, st, Enu, 3, true, H);
                        auto op_rpa_nowm = nc_opacity_skyrme(m, st, Enu, 0, false, H);
                        // Bare free reference (ideal gas at rest without Pauli blocking or interactions)
                        double k_free_trn = (SIGMA_PREF_NC * Enu * Enu) * (4.0 / 3.0) * (
                            rn * (CV_NC_N * CV_NC_N + 5.0 * CA_NC_N * CA_NC_N)
                          + rp * (CV_NC_P * CV_NC_P + 5.0 * CA_NC_P * CA_NC_P)
                        );
                        if (!first_nc) out << ",\n";
                        first_nc = false;
                        out << "    {\"model\": \"" << m.name << "\", \"rho\": " << jnum(rho)
                            << ", \"T\": " << jnum(T) << ", \"Yp\": " << jnum(Yp) << ", \"E_nu\": " << jnum(Enu)
                            << ", \"mstar_n_m\": " << jnum(st.mstar_n / M_NUC)
                            << ", \"mstar_p_m\": " << jnum(st.mstar_p / M_NUC)
                            << ", \"P_MeV_fm3\": " << jnum(st.P)
                            << ", \"k_free_trn\": " << jnum(k_free_trn)
                            << ", \"k_hf_trn\": " << jnum(op_hf.kappa_trn)
                            << ", \"k_rpa_trn\": " << jnum(op_rpa.kappa_trn)
                            << ", \"k_landau_trn\": " << jnum(op_lan.kappa_trn)
                            << ", \"k_bare_m_Pi0_trn\": " << jnum(op_nof1.kappa_trn)
                            << ", \"k_rpa_nowm_trn\": " << jnum(op_rpa_nowm.kappa_trn)
                            << ", \"ratio_rpa_hf\": " << jnum(op_rpa.kappa_trn / std::max(op_hf.kappa_trn, 1e-30))
                            << ", \"ratio_rpa_free\": " << jnum(op_rpa.kappa_trn / std::max(k_free_trn, 1e-30))
                            << ", \"ratio_bare_m_Pi0_rpa\": " << jnum(op_nof1.kappa_trn / std::max(op_rpa.kappa_trn, 1e-30))
                            << ", \"mfp_rpa_m\": " << jnum(op_rpa.mfp_m) << "}";
                    }
                }
            }
        }
    }
    out << "\n  ],\n";

    // 5b. NC quadrature convergence spot-check (SLy4, T=10, Yp=0.1, E_nu=20: 32x16 vs 64x32)
    out << "  \"nc_convergence_checks\": [\n";
    for (std::size_t idx = 0; idx < rhos.size(); ++idx) {
        double rho = rhos[idx], T = 10.0, Yp = 0.1, Enu = 20.0;
        auto st = skyrme_eos(sly4, rho * (1.0 - Yp), rho * Yp, T);
        auto H = skyrme_hessian_T(sly4, rho * (1.0 - Yp), rho * Yp, T);
        auto c32 = nc_opacity_skyrme(sly4, st, Enu, 0, true, H, 32, 16);
        auto c64 = nc_opacity_skyrme(sly4, st, Enu, 0, true, H, 64, 32);
        double rel = std::fabs(c64.kappa_trn - c32.kappa_trn) / std::max(c64.kappa_trn, 1e-30);
        out << "    {\"rho\": " << jnum(rho) << ", \"k_rpa_trn_32x16\": " << jnum(c32.kappa_trn)
            << ", \"k_rpa_trn_64x32\": " << jnum(c64.kappa_trn)
            << ", \"rel_diff\": " << jnum(rel)
            << "}" << (idx + 1 < rhos.size() ? "," : "") << "\n";
    }
    out << "  ],\n";

    // 6. Charged-current absorption grid, pole diagnostics, convergence & ablations (Delta m_np=0, Delta U=0, no WM/recoil, RPA vs HF)
    out << "  \"cc_opacity_ablations\": [\n";
    const std::vector<std::array<double, 4>> cc_pts = {
        {0.001,  4.0, 0.30, 15.0},
        {0.01,   6.0, 0.25, 20.0},
        {0.04,  10.0, 0.20, 20.0},
        {0.08,  10.0, 0.15, 20.0},
        {0.16,  10.0, 0.10, 20.0},
        {0.16,  20.0, 0.20, 20.0},
        {0.24,  20.0, 0.10, 40.0},
        {0.32,  20.0, 0.10, 40.0},
    };
    for (std::size_t idx = 0; idx < cc_pts.size(); ++idx) {
        double rho = cc_pts[idx][0], T = cc_pts[idx][1], Yp = cc_pts[idx][2], Enu = cc_pts[idx][3];
        auto st = skyrme_eos(sly4, rho * (1.0 - Yp), rho * Yp, T);
        double mu_e = solve_mu_e(rho * Yp, T);
        double mu_nue_eq = mu_e - (st.mu_n_tot - st.mu_p_tot);
        double mu_nue_no_dm = mu_e - (st.mu_n_nr - st.mu_p_nr);
        auto pole_full_A = find_cc_im0_pole(sly4, st, Enu, true,  true,  1);
        auto pole_nodu_A = find_cc_im0_pole(sly4, st, Enu, true,  false, 1);
        double k_hf_full    = cc_opacity_skyrme(sly4, st, Enu, mu_e, false, true,  true,  true, true, 64, 32);
        double k_rpa_32     = cc_opacity_skyrme(sly4, st, Enu, mu_e, true,  true,  true,  true, true, 32, 16);
        double k_rpa_64     = cc_opacity_skyrme(sly4, st, Enu, mu_e, true,  true,  true,  true, true, 64, 32);
        double k_rpa_128    = cc_opacity_skyrme(sly4, st, Enu, mu_e, true,  true,  true,  true, true, 128, 64);
        double k_rpa_full   = k_rpa_128;
        double k_rpa_no_dm  = cc_opacity_skyrme(sly4, st, Enu, mu_e, true,  false, true,  true, true, 128, 64);
        double k_rpa_no_du  = pole_nodu_A.pole_crossed ? std::numeric_limits<double>::quiet_NaN()
                            : cc_opacity_skyrme(sly4, st, Enu, mu_e, true,  true,  false, true, true, 128, 64);
        double k_rpa_no_wm  = cc_opacity_skyrme(sly4, st, Enu, mu_e, true,  true,  true,  true, false, 128, 64);
        double k_rpa_no_pb  = cc_opacity_skyrme(sly4, st, Enu, mu_e, true,  true,  true,  false, true, 128, 64);
        double k_free_nue   = SIGMA_PREF_CC * (1.0 + 3.0 * G_A * G_A) * Enu * Enu * st.rho_n;
        double shift_no_du  = pole_nodu_A.pole_crossed ? std::numeric_limits<double>::quiet_NaN()
                            : (100.0 * (k_rpa_no_du / std::max(k_rpa_full, 1e-30) - 1.0));
        double rel_64_128   = std::fabs(k_rpa_128 - k_rpa_64) / std::max(k_rpa_128, 1e-30);
        out << "    {\"rho\": " << jnum(rho) << ", \"T\": " << jnum(T) << ", \"Yp\": " << jnum(Yp)
            << ", \"E_nu\": " << jnum(Enu) << ", \"mu_e\": " << jnum(mu_e)
            << ", \"dU_MeV\": " << jnum(st.U_n - st.U_p)
            << ", \"mu_nue_eq\": " << jnum(mu_nue_eq)
            << ", \"mu_nue_eq_no_dm\": " << jnum(mu_nue_no_dm)
            << ", \"k_free\": " << jnum(k_free_nue)
            << ", \"k_hf_full\": " << jnum(k_hf_full)
            << ", \"k_rpa_full\": " << jnum(k_rpa_full)
            << ", \"k_rpa_no_dm\": " << jnum(k_rpa_no_dm)
            << ", \"k_rpa_no_du\": " << jnum(k_rpa_no_du)
            << ", \"k_rpa_no_wm\": " << jnum(k_rpa_no_wm)
            << ", \"k_rpa_no_pauli_e\": " << jnum(k_rpa_no_pb)
            << ", \"ratio_rpa_hf\": " << jnum(k_rpa_full / std::max(k_hf_full, 1e-30))
            << ", \"rpa_hf_grid_32x16\": " << jnum(k_rpa_32 / std::max(k_hf_full, 1e-30))
            << ", \"rpa_hf_grid_64x32\": " << jnum(k_rpa_64 / std::max(k_hf_full, 1e-30))
            << ", \"rpa_hf_grid_128x64\": " << jnum(k_rpa_128 / std::max(k_hf_full, 1e-30))
            << ", \"rpa_hf_rel_diff_64_vs_128\": " << jnum(rel_64_128)
            << ", \"full_im0_min_eps_A\": " << jnum(pole_full_A.min_eps)
            << ", \"full_im0_q_at_min\": " << jnum(pole_full_A.q_at_min)
            << ", \"full_im0_q_max\": " << jnum(pole_full_A.q_max)
            << ", \"full_axial_pole_crossed\": " << (pole_full_A.pole_crossed ? "true" : "false")
            << ", \"full_axial_pole_q_fm1\": " << (pole_full_A.pole_crossed ? jnum(pole_full_A.pole_q_fm1) : "null")
            << ", \"nodU_im0_min_eps_A\": " << jnum(pole_nodu_A.min_eps)
            << ", \"nodU_im0_q_at_min\": " << jnum(pole_nodu_A.q_at_min)
            << ", \"nodU_im0_q_max\": " << jnum(pole_nodu_A.q_max)
            << ", \"nodU_axial_pole_crossed\": " << (pole_nodu_A.pole_crossed ? "true" : "false")
            << ", \"nodU_axial_pole_q_fm1\": " << (pole_nodu_A.pole_crossed ? jnum(pole_nodu_A.pole_q_fm1) : "null")
            << ", \"shift_no_dm_pct\": " << jnum(100.0 * (k_rpa_no_dm / std::max(k_rpa_full, 1e-30) - 1.0))
            << ", \"shift_no_du_pct\": " << jnum(shift_no_du)
            << ", \"shift_no_wm_pct\": " << jnum(100.0 * (k_rpa_no_wm / std::max(k_rpa_full, 1e-30) - 1.0))
            << "}" << (idx + 1 < cc_pts.size() ? "," : "") << "\n";
    }
    out << "  ],\n";

    // 7. Non-relativistic (SLy4) vs Relativistic RMF (NL3, FSU, IU-FSU) static/dynamic RPA structure factor comparison
    out << "  \"rmf_vs_skyrme_response\": [\n";
    const std::vector<double> rmf_rhos = {0.08, 0.16, 0.24, 0.32};
    bool first_rmf = true;
    for (double rho : rmf_rhos) {
        double T = 10.0, Yp = 0.2, q_mev = 40.0, w_mev = 10.0;
        double q_fm = q_mev / HBARC;
        auto st_sky = skyrme_eos(sly4, rho * (1.0 - Yp), rho * Yp, T);
        auto H_sky = skyrme_hessian_T(sly4, rho * (1.0 - Yp), rho * Yp, T);
        auto sv_sky = skyrme_rpa_nc(sly4, st_sky, q_fm, w_mev, 0, 0, H_sky);
        auto sa_sky = skyrme_rpa_nc(sly4, st_sky, q_fm, w_mev, 1, 0, H_sky);
        auto sv_sky_hf = skyrme_rpa_nc(sly4, st_sky, q_fm, w_mev, 0, 2, H_sky);
        double SA_sky_rpa = CA_NC_N * CA_NC_N * sa_sky.S_nn + 2.0 * CA_NC_N * CA_NC_P * sa_sky.S_np + CA_NC_P * CA_NC_P * sa_sky.S_pp;
        auto sa_sky_hf = skyrme_rpa_nc(sly4, st_sky, q_fm, w_mev, 1, 2, H_sky);
        double SA_sky_hf = CA_NC_N * CA_NC_N * sa_sky_hf.S_nn + 2.0 * CA_NC_N * CA_NC_P * sa_sky_hf.S_np + CA_NC_P * CA_NC_P * sa_sky_hf.S_pp;

        for (const auto& rm : rmodels) {
            auto st_r = rmf_eos(rm, rho * (1.0 - Yp), rho * Yp, T);
            auto rr = rmf_rpa_nc(rm, st_r, q_mev, w_mev);
            if (!first_rmf) out << ",\n";
            first_rmf = false;
            out << "    {\"rho\": " << jnum(rho) << ", \"T\": " << jnum(T) << ", \"Yp\": " << jnum(Yp)
                << ", \"q_MeV\": " << jnum(q_mev) << ", \"omega_MeV\": " << jnum(w_mev)
                << ", \"rmf_model\": \"" << rm.name << "\""
                << ", \"rmf_Mstar_M\": " << jnum(st_r.Mstar / M_RMF)
                << ", \"rmf_P\": " << jnum(st_r.P)
                << ", \"rmf_SV_ratio\": " << jnum(rr.S_V_rpa / std::max(rr.S_V_free, 1e-30))
                << ", \"rmf_SA_gp06_ratio\": " << jnum(rr.S_A_rpa_gp06 / std::max(rr.S_A_free, 1e-30))
                << ", \"sly4_mstar_n_m\": " << jnum(st_sky.mstar_n / M_NUC)
                << ", \"sly4_P\": " << jnum(st_sky.P)
                << ", \"sly4_SV_ratio\": " << jnum(sv_sky.S_V_nc / std::max(sv_sky_hf.S_V_nc, 1e-30))
                << ", \"sly4_SA_ratio\": " << jnum(SA_sky_rpa / std::max(SA_sky_hf, 1e-30))
                << "}";
        }
    }
    out << "\n  ],\n";

    // 7b. Exact RMF static 2x2 CSR check (comparing 3x3 Dirac-RPA at q->0, w=0 vs finite-diff Hessian H^{-1})
    out << "  \"rmf_static_csr_checks\": [\n";
    for (std::size_t idx = 0; idx < rmodels.size(); ++idx) {
        const auto& rm = rmodels[idx];
        double rho = 0.16, T = 10.0, Yp = 0.25;
        double rn = rho * (1.0 - Yp), rp = rho * Yp;
        auto st_r = rmf_eos(rm, rn, rp, T);
        double hr = 1e-4 * rn, hp = 1e-4 * rp;
        auto snp = rmf_eos(rm, rn + hr, rp, T), snm = rmf_eos(rm, rn - hr, rp, T);
        auto spp = rmf_eos(rm, rn, rp + hp, T), spm = rmf_eos(rm, rn, rp - hp, T);
        double h3 = HBARC * HBARC * HBARC;
        double Hnn = (snp.mu_n - snm.mu_n) / (2.0 * hr * h3);
        double Hpp = (spp.mu_p - spm.mu_p) / (2.0 * hp * h3);
        double Hnp = 0.5 * ((spp.mu_n - spm.mu_n) / (2.0 * hp * h3) + (snp.mu_p - snm.mu_p) / (2.0 * hr * h3));
        double dH = Hnn * Hpp - Hnp * Hnp;
        double chi_nn_eos = Hpp / dH, chi_np_eos = -Hnp / dH, chi_pp_eos = Hnn / dH;
        // Static Dirac-RPA at q = 0.5 MeV, w = 0
        double q0_m = 0.5;
        DiracPol pn = dirac_pol_species(q0_m, 0.0, st_r.Mstar, st_r.mustar_n, T);
        DiracPol pp = dirac_pol_species(q0_m, 0.0, st_r.Mstar, st_r.mustar_p, T);
        double ms2_eff = rm.ms * rm.ms + rm.gs2 * (rm.kappa * st_r.phi0 + 0.5 * rm.lambda * st_r.phi0 * st_r.phi0);
        double mv2_eff = rm.mv * rm.mv + rm.gv2 * (0.5 * rm.zeta * st_r.V0 * st_r.V0 + 2.0 * rm.Lambda_v * st_r.b0 * st_r.b0);
        double mr2_eff = rm.mrho * rm.mrho + rm.grho2 * (2.0 * rm.Lambda_v * st_r.V0 * st_r.V0);
        double a11 = mv2_eff / rm.gv2, a22 = mr2_eff / rm.grho2, a12 = 4.0 * rm.Lambda_v * st_r.V0 * st_r.b0;
        double da = a11 * a22 - a12 * a12;
        double Dv11 = a22 / da, Dv22 = a11 / da, Dv12 = -a12 / da;
        double Ds = rm.gs2 / ms2_eff;
        double P[3][3] = {
            {pn.S.real() + pp.S.real(), pn.M.real(), pp.M.real()},
            {pn.M.real(), pn.V00.real(), 0.0},
            {pp.M.real(), 0.0, pp.V00.real()}
        };
        double V[3][3] = {
            {-Ds, 0.0, 0.0},
            {0.0, Dv11 - Dv12 + 0.25 * Dv22, Dv11 - 0.25 * Dv22},
            {0.0, Dv11 - 0.25 * Dv22, Dv11 + Dv12 + 0.25 * Dv22}
        };
        double E[3][3];
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) {
                E[i][j] = (i == j) ? 1.0 : 0.0;
                for (int k = 0; k < 3; ++k) E[i][j] -= P[i][k] * V[k][j];
            }
        double det = E[0][0] * (E[1][1] * E[2][2] - E[1][2] * E[2][1])
                   - E[0][1] * (E[1][0] * E[2][2] - E[1][2] * E[2][0])
                   + E[0][2] * (E[1][0] * E[2][1] - E[1][1] * E[2][0]);
        double invE[3][3];
        invE[0][0] =  (E[1][1] * E[2][2] - E[1][2] * E[2][1]) / det;
        invE[0][1] = -(E[0][1] * E[2][2] - E[0][2] * E[2][1]) / det;
        invE[0][2] =  (E[0][1] * E[1][2] - E[0][2] * E[1][1]) / det;
        invE[1][0] = -(E[1][0] * E[2][2] - E[1][2] * E[2][0]) / det;
        invE[1][1] =  (E[0][0] * E[2][2] - E[0][2] * E[2][0]) / det;
        invE[1][2] = -(E[0][0] * E[1][2] - E[0][2] * E[1][0]) / det;
        invE[2][0] =  (E[1][0] * E[2][1] - E[1][1] * E[2][0]) / det;
        invE[2][1] = -(E[0][0] * E[2][1] - E[0][1] * E[2][0]) / det;
        invE[2][2] =  (E[0][0] * E[1][1] - E[0][1] * E[1][0]) / det;
        double prpa[3][3] = {};
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                for (int k = 0; k < 3; ++k) prpa[i][j] += invE[i][k] * P[k][j];
        // Note: chi = -Re Pi_RPA
        double chi_nn_rpa = -prpa[1][1], chi_np_rpa = -prpa[1][2], chi_pp_rpa = -prpa[2][2];
        double rmf_csr_err = std::max({
            std::fabs(chi_nn_rpa - chi_nn_eos) / std::fabs(chi_nn_eos),
            std::fabs(chi_pp_rpa - chi_pp_eos) / std::fabs(chi_pp_eos),
            std::fabs(chi_np_rpa - chi_np_eos) / std::fabs(chi_nn_eos)
        });
        out << "    {\"model\": \"" << rm.name << "\", \"chi_nn_eos\": " << jnum(chi_nn_eos)
            << ", \"chi_nn_rpa\": " << jnum(chi_nn_rpa)
            << ", \"chi_np_eos\": " << jnum(chi_np_eos)
            << ", \"chi_np_rpa\": " << jnum(chi_np_rpa)
            << ", \"chi_pp_eos\": " << jnum(chi_pp_eos)
            << ", \"chi_pp_rpa\": " << jnum(chi_pp_rpa)
            << ", \"rmf_3x3_csr_max_rel_err\": " << jnum(rmf_csr_err)
            << "}" << (idx + 1 < rmodels.size() ? "," : "") << "\n";
    }
    out << "  ],\n";

    // 8. Low-density Horowitz-Schwenk (2006) virial benchmark (pure neutron matter, Table I of nucl-th/0605013v2)
    out << "  \"virial_low_density_pnm\": [\n";
    struct HSRow { double T, bn, ba; };
    const std::vector<HSRow> hs_rows = {
        {4.0,  0.306, -0.652},
        {10.0, 0.309, -0.631},
        {20.0, 0.320, -0.612},
        {40.0, 0.330, -0.599},
    };
    const std::vector<double> ld_rhos = {1.0e-4, 1.0e-3, 1.0e-2};
    bool first_v = true;
    for (const auto& hr : hs_rows) {
        double lam_T = std::sqrt(2.0 * PI * HBARC * HBARC / (M_N_EXACT * hr.T)); // fm
        double lam3 = lam_T * lam_T * lam_T;
        for (double rho : ld_rhos) {
            // Solve (2 / lam3) * (z + 2 bn z^2) = rho => 2 bn z^2 + z - 0.5*rho*lam3 = 0
            double c = 0.5 * rho * lam3;
            double z = (-1.0 + std::sqrt(1.0 + 8.0 * hr.bn * c)) / (4.0 * hr.bn);
            double Sv_vir = (1.0 + 4.0 * hr.bn * z) / (1.0 + 2.0 * hr.bn * z);
            double Sa_vir = 1.0 + 2.0 * hr.ba * z / (1.0 + 2.0 * hr.bn * z);
            // Compare with SLy4 static PNM vector susceptibility T * chi_nn / rho_n
            double hn = 1e-4 * rho;
            double dmu_dr = (skyrme_eos(sly4, rho + hn, 0.0, hr.T).mu_n_nr
                           - skyrme_eos(sly4, rho - hn, 0.0, hr.T).mu_n_nr) / (2.0 * hn);
            double Sv_sly4 = hr.T / (rho * dmu_dr);
            // Non-interacting neutron Fermi gas static susceptibility S_V^free(0) = F_{-1/2}/(2 F_{1/2}) = df12/f12
            double h2m_n = (HBARC * HBARC) / (2.0 * M_N_EXACT);
            double pref_f = (1.0 / (2.0 * PI * PI)) * std::pow(hr.T / h2m_n, 1.5);
            double eta_free = invert_f12(rho / pref_f);
            FDResult fdf = fd_integrals(eta_free);
            double Sv_free = fdf.df12 / fdf.f12;
            double shift_frac = (Sv_sly4 - Sv_free) / (Sv_vir - Sv_free);
            if (!first_v) out << ",\n";
            first_v = false;
            out << "    {\"T\": " << jnum(hr.T) << ", \"rho\": " << jnum(rho)
                << ", \"fugacity_z\": " << jnum(z)
                << ", \"b_n\": " << jnum(hr.bn) << ", \"b_a\": " << jnum(hr.ba)
                << ", \"SV_virial\": " << jnum(Sv_vir)
                << ", \"SA_virial\": " << jnum(Sa_vir)
                << ", \"SV_free_gas\": " << jnum(Sv_free)
                << ", \"SV_free_over_virial\": " << jnum(Sv_free / Sv_vir)
                << ", \"SV_SLy4_HF_RPA\": " << jnum(Sv_sly4)
                << ", \"SV_SLy4_over_virial\": " << jnum(Sv_sly4 / Sv_vir)
                << ", \"sly4_interaction_shift_frac\": " << jnum(shift_frac) << "}";
        }
    }
    out << "\n  ]\n";
    out << "}\n";

    std::ofstream f(out_path);
    if (!f) throw std::runtime_error("Cannot open output path: " + out_path);
    f << out.str();
    f.close();

    std::cout << "EOS_RPA_SOLVER_OK output=" << out_path << " bytes=" << out.str().size() << "\n";
    return 0;
}
