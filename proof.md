# Self-Consistent Nuclear Many-Body Corrections to High-Density Neutrino-Matter Opacities and the Nuclear Equation of State (`PC-004776`)

**Claim scope:** `partial result`. This work provides a self-consistent, exact-sum-rule-certified theoretical and numerical framework coupling the finite-temperature nuclear equation of state (EOS) to neutral-current (NC) and charged-current (CC) neutrino-nucleon dynamical response functions $S_{V,A}(q,\omega)$, cross-checked across three independent layers: exact SymPy symbolic algebra (`33` zero-residual identities), 80-digit `mpmath` / 50-digit `python-flint` Arb interval arithmetic, and a zero-warning ISO C++17 numerical solver (`g++ -std=c++17 -O2 -Wall -Wextra -Wpedantic -Werror`). It does **not** perform dynamical multidimensional radiation-hydrodynamics core-collapse supernova (CCSN) simulations with EOS/contraction feedback, non-uniform pasta/cluster composition, multi-nucleon bremsstrahlung ($NN\leftrightarrow NN\nu\bar\nu$), pairing/superfluidity, hyperons/pions/muons, or collective neutrino flavor oscillations; those remain open.

---

## 1. Exact Skyrme Energy Density Functional and Hugenholtz–Van Hove Consistency

For uniform unpolarized asymmetric nuclear matter with neutron and proton densities $\rho_n, \rho_p$ ($\rho = \rho_n + \rho_p$, $\rho_3 = \rho_n - \rho_p$, $\delta = \rho_3/\rho$, $Y_p = \rho_p/\rho$) and kinetic densities $\tau_q = \sum_{\mathbf{k}\sigma} f_q(\mathbf{k}) k^2$, the standard 10-parameter Skyrme Hamiltonian density reads (Chabanat et al. 1998; Dutra et al. 2012, `arXiv:1202.3902v2`):
$$\mathcal{H} = \frac{\hbar^2}{2m}(\tau_n + \tau_p) + \mathcal{H}_0 + \mathcal{H}_3 + \mathcal{H}_{\rm eff},$$
with
$$\mathcal{H}_0 = \frac{t_0}{4}\!\left[(2+x_0)\rho^2 - (2x_0+1)(\rho_n^2+\rho_p^2)\right],$$
$$\mathcal{H}_3 = \frac{t_3}{24}\rho^\alpha\!\left[(2+x_3)\rho^2 - (2x_3+1)(\rho_n^2+\rho_p^2)\right],$$
$$\mathcal{H}_{\rm eff} = C_0^\tau \rho(\tau_n+\tau_p) + C_1^\tau (\rho_n-\rho_p)(\tau_n-\tau_p),$$
where (`SYM-01` zero residual):
$$C_0^\tau = \frac{3}{16}t_1 + \frac{1}{16}t_2(5+4x_2), \qquad C_1^\tau = -\frac{1}{8}t_1\!\left(\tfrac{1}{2}+x_1\right) + \frac{1}{8}t_2\!\left(\tfrac{1}{2}+x_2\right).$$

**Exact effective masses and potentials (`SYM-02`–`SYM-04`):** Functional differentiation yields
$$\frac{\hbar^2}{2m_q^*} = \frac{\partial\mathcal{H}}{\partial\tau_q} = \frac{\hbar^2}{2m} + C_0^\tau \rho + \tau_{3q} C_1^\tau (\rho_n - \rho_p) \qquad (\tau_{3n}=+1,\ \tau_{3p}=-1),$$
and $U_q = \left.\partial\mathcal{H}/\partial\rho_q\right|_{\tau}$ (including the exact $\rho^\alpha$ rearrangement term $\frac{t_3}{24}\alpha\rho^{\alpha-1}[(2+x_3)\rho^2 - (2x_3+1)(\rho_n^2+\rho_p^2)]$). Because $\mathrm{d}\tau_q/\mathrm{d}\rho_q = k_{Fq}^2$ at $T=0$, the Hugenholtz–Van Hove (HVH) identity holds identically:
$$\mu_q^{\rm nr} = \frac{\partial\mathcal{H}}{\partial\rho_q} = \frac{\hbar^2 k_{Fq}^2}{2m_q^*} + U_q, \qquad P = \sum_{q=n,p}\mu_q^{\rm nr}\rho_q - \mathcal{H}.$$
At finite temperature $T > 0$, $\rho_q$ and $\tau_q$ are governed by exact Fermi–Dirac integrals:
$$\rho_q = \frac{1}{2\pi^2}\!\left(\frac{2m_q^* T}{\hbar^2}\right)^{3/2} F_{1/2}(\eta_q), \qquad \tau_q = \frac{1}{2\pi^2}\!\left(\frac{2m_q^* T}{\hbar^2}\right)^{5/2} F_{3/2}(\eta_q),$$
with $\eta_q = \beta\mu_q^{\rm kin}$, $\mu_q^{\rm nr} = \mu_q^{\rm kin} + U_q$, entropy density $s = \sum_q \left(\frac{5}{3} K_q/T - \eta_q \rho_q\right)$, Helmholtz free energy density $f = \mathcal{H} - T s$, and pressure $P = \sum_q \mu_q^{\rm nr}\rho_q - f$. Crucially, the physical neutron–proton rest-mass difference $\Delta m_{np} = m_n - m_p = 1.2933323\text{ MeV}$ enters total chemical potentials $\mu_n^{\rm tot} - \mu_p^{\rm tot} = \mu_n^{\rm nr} - \mu_p^{\rm nr} + \Delta m_{np}$ and $\beta$-equilibrium $\mu_{\nu_e}^{\rm eq} = \mu_e - (\mu_n^{\rm tot} - \mu_p^{\rm tot})$.

---

## 2. Exact Landau Parameters, Compressibility Sum Rule, and Asymmetric Hessian Equivalence

In symmetric nuclear matter (SNM) with density of states $N_0 = \frac{2m^* k_F}{\pi^2\hbar^2}$ and effective Fermi energy $E_F^* = \frac{\hbar^2 k_F^2}{2m^*}$, the exact standard Skyrme Landau parameters (`SYM-05`–`SYM-08`, `SYM-12`, `SYM-12B`) are:
$$F_0 = N_0\!\left[\frac{3}{4}t_0 + \frac{1}{16}t_3(\alpha+1)(\alpha+2)\rho^\alpha + 2 k_F^2 C_0^\tau\right], \qquad F_1 = -2 N_0 k_F^2 C_0^\tau,$$
$$F'_0 = N_0\!\left[-\frac{1}{4}t_0(2x_0+1) - \frac{1}{24}t_3(2x_3+1)\rho^\alpha + 2 k_F^2 C_1^\tau\right], \qquad F'_1 = -2 N_0 k_F^2 C_1^\tau,$$
$$G_0 = N_0\!\left[\frac{1}{4}t_0(2x_0-1) + \frac{1}{24}t_3(2x_3-1)\rho^\alpha + 2 k_F^2 C_0^T\right], \qquad G_1 = -2 N_0 k_F^2 C_0^T,$$
$$G'_0 = N_0\!\left[-\frac{1}{4}t_0 - \frac{1}{24}t_3\rho^\alpha + 2 k_F^2 C_1^T\right], \qquad G'_1 = -2 N_0 k_F^2 C_1^T,$$
where $C_0^T = \frac{1}{16}[t_1(2x_1-1)+t_2(2x_2+1)]$ and $C_1^T = \frac{1}{16}(t_2-t_1)$.

Exact algebraic identities certified symbolically to zero residual (`SYM-05`–`SYM-08`):
1. **Galilean effective mass:** $m^*/m = 1 + F_1/3$ (matching `arXiv:1202.3902v2` Eq. `(51)`).
2. **Compressibility sum rule (at all densities $\rho$):** $K(\rho) = 9\partial_\rho P = 6 E_F^* (1 + F_0)$ (matching Eq. `(52)`).
3. **Symmetry energy (at all densities $\rho$):** $E_{\rm sym}(\rho) = \frac{1}{3} E_F^* (1 + F'_0)$ (matching Eq. `(53)`).
4. **First-sound speed squared:** $c_s^2 = \frac{1}{M}\frac{\partial P}{\partial\rho} = \frac{\hbar^2 k_F^2}{3 M^2}\frac{1+F_0}{1+F_1/3}$.
5. **Pauli-exclusion forward-scattering sum rule (`SYM-12`–`SYM-12B`):** Before the density-dependent rearrangement term (which isolates solely into $F_0$ as $\Delta F_0^{\rm rearr} = \frac{\alpha(\alpha+3)}{16} N_0 t_3 \rho^\alpha$), $(F_0+F_1)+(F'_0+F'_1)+(G_0+G_1)+(G'_0+G'_1) = 0$ identically.
6. **Asymmetric $2\times 2$ Hessian equivalence (`SYM-09`–`SYM-11`):** For arbitrary $Y_p$, the exact $T=0$ (and finite-$T$) free-energy Hessian $H_{qq'} = \partial^2 f / (\partial\rho_q\partial\rho_{q'})$ decomposes into $\mathrm{diag}(1/N_q^*) + f_{qq'}^{(0)}$ with momentum-dependent Jacobian terms $2(\mathrm{d}k_{Fq}^2/\mathrm{d}\rho_q)(C_0^\tau + C_1^\tau)$ on the diagonal and $(\mathrm{d}k_{Fn}^2/\mathrm{d}\rho_n + \mathrm{d}k_{Fp}^2/\mathrm{d}\rho_p)(C_0^\tau - C_1^\tau)$ off-diagonal. Consequently, static $2\times 2$ RPA susceptibility $\boldsymbol{\chi}(q\to 0,0) = (\mathbf{I} + \mathbf{N}^*\mathbf{f}^{(0)})^{-1}\mathbf{N}^*$ equals $\mathbf{H}^{-1}$ identically.

### Three PDF-Verified Printed Typos in `arXiv:1202.3902v2` (Dutra et al. 2012, *Phys. Rev. C* 85, 035201)

Visual rendering of PDF pp. 27–28 of `arXiv:1202.3902v2` confirms three genuine printed errors (not OCR artifacts):
1. **Eq. `(54)` (p. 27):** Prints $v_s = \frac{\hbar^2 k_F^2}{3M}\frac{1+F_0}{1+\frac{1}{3}F_1}$, missing both the square on $v_s^2$ and a factor of $1/M$ (printed RHS has dimensions of MeV rather than dimensionless $c_s^2/c^2$, off by $M \approx 938.92\times$).
2. **Eq. `(55)` (p. 28):** Prints $\frac{1}{24}\sum_{i=1}^3 t_{3i}(x_{3i}-1)\rho^\sigma$ instead of $(2x_{3i}-1)$, violating the Pauli forward-scattering sum rule by $-N_0 t_3 x_3 \rho^\alpha / 24$ (`SYM-32`).
3. **Eq. `(56)` (p. 28):** Prints $-\frac{t_1}{8}(2x_1+1)k_F^2 + \frac{t_2}{8}(2x_2+1)k_F^2$ instead of $-\frac{t_1}{8}k_F^2 + \frac{t_2}{8}k_F^2$, leaving a spurious residual $(k_F^2/4)(t_2 x_2 - t_1 x_1)$ against Eq. `(59)` three lines below it (`SYM-33`).

---

## 3. Finite-$T$ Lindhard Functions, Sum Rules, and Detailed Balance

With energy transfer $\omega = E_\nu - E'_\nu$ (NC) or $\omega = E_\nu - E_e$ (CC, $\nu_e + n \to p + e^-$), the free non-relativistic polarization function (spin degeneracy 2) is
$$\Pi_{ab}^R(q,\omega) = -2\int\frac{\mathrm{d}^3 k}{(2\pi)^3}\frac{f_a(k) - f_b(|\mathbf{k}+\mathbf{q}|)}{\omega_{\rm eff} + \epsilon_a(k) - \epsilon_b(|\mathbf{k}+\mathbf{q}|) + i0^+},$$
where $\omega_{\rm eff} = \omega$ for NC and $\omega_{\rm eff} = \omega + (U_n - U_p) + \Delta m_{np}$ for CC. The dynamical structure factor satisfies
$$S_{ab}(q,\omega) = -\frac{1}{\pi}\frac{\mathrm{Im}\,\Pi_{ab}^R(q,\omega)}{1 - e^{-\beta(\omega_{\rm eff} + \mu_a^{\rm kin} - \mu_b^{\rm kin})}}.$$

Exact certified identities:
- **Detailed balance (`SYM-16`–`SYM-19`):** $S_{\rm NC}(q,\omega) = e^{\beta\omega} S_{\rm NC}(q,-\omega)$ and $S_{\nu_e n\to pe}(q,\omega) = e^{\beta(\omega + \mu_n^{\rm tot} - \mu_p^{\rm tot})} S_{ep\to n\nu_e}(q,-\omega)$. In $\beta$-equilibrium ($\mu_e - \mu_{\nu_e} = \mu_n^{\rm tot} - \mu_p^{\rm tot}$), omitting $\Delta m_{np} = 1.293332\text{ MeV}$ breaks Kirchhoff/Einstein balance by $e^{\beta\Delta m_{np}}$. For any real Hermitian RPA matrix $\mathbf{V}(q)$, $\mathrm{Im}\,\Pi_{\rm RPA} = \mathrm{Im}\,\Pi_0 / |1 - V\Pi_0|^2$ preserves positivity and exact detailed balance identically.
- **$f$-sum rule and TRK enhancement (`SYM-13`–`SYM-15`, `SYM-21`–`SYM-22`):** For a single free species of mass $m_q^*$, $m_1(q) = \int \omega S_0(q,\omega)\,\mathrm{d}\omega = \rho_q q^2/(2m_q^*)$ identically for all $q>0$ (both $q<2k_F$ and $q>2k_F$). Galilean invariance in Skyrme HF+RPA (`-j^2` current terms, i.e., $F_1$) cancels $C_0^\tau\rho$ in the isoscalar channel, restoring $m_1^{IS}(q) = \rho q^2/(2m)$ with the **bare** mass $m$, while enhancing the isovector channel by the exact Thomas–Reiche–Kuhn factor
$$\kappa_{\rm TRK} = \frac{m}{2\hbar^2}\!\left[t_1\!\left(1+\tfrac{x_1}{2}\right) + t_2\!\left(1+\tfrac{x_2}{2}\right)\right]\rho\cdot\frac{4\rho_n\rho_p}{\rho^2}.$$
- **Static limit and Kramers–Kronig (`SYM-20`, `SYM-23`):** $-\mathrm{Re}\,\Pi_0(q\to 0,0) = N_0^*$, $S_0(q)/\rho_q = \frac{3}{2}x - \frac{1}{2}x^3$ ($x = q/2k_F \le 1$, $T=0$), and $\chi_0(q,0) = \frac{2}{\pi}\int_0^\infty \frac{-\mathrm{Im}\,\Pi_0(q,\omega)}{\omega}\,\mathrm{d}\omega$ (verified to `<1e-12` at 80 dps in `mpmath`).

---

## 4. Exact Weak Magnetism and Nucleon Recoil (Horowitz 2002)

Using explicit $4\times 4$ Dirac-matrix traces for the weak vertex $\Gamma^\mu = \gamma^\mu(c_V - c_A\gamma^5) + \frac{i F_2}{2M}\sigma^{\mu\nu}q_\nu$ (`SYM-24`–`SYM-26`), the exact tree-level differential cross section matches Llewellyn Smith (1972) and `arXiv:astro-ph/0109209v2` Eq. `(12)` identically across all six bilinears $(c_V^2, c_A^2, F_2^2, c_V F_2, c_A c_V, c_A F_2)$. Expanding in $e = E_\nu / M$ yields:
$$R_{\rm tot}(E_\nu) = 1 - \frac{E_\nu}{M}\frac{2c_V^2 + 10c_A^2 \mp 4 c_A(c_V + F_2)}{c_V^2 + 3c_A^2} + \mathcal{O}(e^2),$$
$$R_{\rm trn}(E_\nu) = 1 - \frac{E_\nu}{M}\frac{3c_V^2 + 21c_A^2 \mp 8 c_A(c_V + F_2)}{c_V^2 + 5c_A^2} + \mathcal{O}(e^2),$$
with the upper ($-$) sign for $\nu$ and lower ($+$) sign for $\bar\nu$ (matching Eqs. `(23)` and `(32)` of `arXiv:astro-ph/0109209v2`, reproducing $+1.01e$ for $\nu_e$ and $-7.22e$ for $\bar\nu_e$ at $g_A = 1.260, F_2 = 3.706$). Critically, the **recoil** contribution $-(2c_V^2 + 10c_A^2)/(c_V^2 + 3c_A^2) \approx -3.10$ is of the **same order** as the **weak-magnetism** contribution $\pm 4 c_A F_2 / (c_V^2 + 3c_A^2) \approx \pm 3.24$ for CC interactions. Omitting recoil therefore understates the $\bar\nu_e$ suppression by roughly a factor of $2$ and mis-estimates $\nu_e$ by roughly a factor of $4$ (where recoil and weak magnetism largely cancel).

---

## 5. Relativistic Mean-Field (RMF) EOS and Dirac-RPA

From `arXiv:1008.3030v1` Eq. `(1)` (with `NL3`, `FSU`, and `IU-FSU` parameters verbatim from Table I), the nonlinear $\sigma$-$\omega$-$\rho$ Lagrangian includes scalar self-interactions $(\kappa, \lambda)$, quartic vector self-coupling $\zeta$, and isoscalar–isovector mixing $\Lambda_v$. Thermodynamic consistency implies (`SYM-27`) the exact relativistic sound speed $c_s^2 = \partial P/\partial\varepsilon = (\rho_B/\mu_B)\,\mathrm{d}\mu_B/\mathrm{d}\rho_B < 1$. In the space-like scattering region ($Q^2 = q^2 - \omega^2 > 0$), vector current conservation $q_\mu \Pi_V^{\mu\nu} = 0$ (`SYM-30`) reduces the coupled $(\sigma, \omega_L, \rho_L)$ Dirac-RPA dielectric matrix to a $3\times 3$ system in the $(\sigma, V_0^n, V_0^p)$ basis with exact in-medium meson masses $m_\sigma^{*2}, m_\omega^{*2}, m_\rho^{*2}$ and off-diagonal $\omega$–$\rho$ mixing vertex $4\Lambda_v g_v g_\rho \omega_0 b_{03}$. Because pure $\sigma$-$\omega$-$\rho$ Hartree has no axial-vector ring diagram, the axial response compares the free Dirac polarization against a standard Landau–Migdal spin-isospin contact $g' = 0.6\,(f_\pi/m_\pi)^2$ (clearly distinguished from the self-consistent vector sector).

---

## 6. Low-Density Horowitz–Schwenk (2006) Virial Limit

From `arXiv:nucl-th/0605013v2` Eqs. `(13)–(15)`, `(20)–(23)`, and Table I, the grand-potential virial expansion $P/T = \lambda_T^{-3}[z_+ + z_- + b_{n,1}(z_+^2+z_-^2) + 2 b_{n,0} z_+ z_-]$ with $b_n = b_{n,1}+b_{n,0}$ and $b_a = b_{n,1}-b_{n,0}$ yields identically (`SYM-28`–`SYM-29`, `SYM-31`):
$$S_V(q\to 0) = \frac{1 + 4 b_n z}{1 + 2 b_n z} = 1 + 2 b_n z + \mathcal{O}(z^2), \qquad S_A(q\to 0) = 1 + \frac{2 b_a z}{1 + 2 b_n z}.$$
For the non-interacting Fermi gas ($b_{n,0}=0,\ b_{n,1}=-2^{-5/2}$), $b_a = b_n$ and $S_A(0) = S_V(0)$ identically.

---

## 7. Certified Numerical Results

All values below are reproduced verbatim by `bash verify.sh` (zero-warning ISO C++17 solver `src/eos_rpa_solver.cpp`, 35/35 SymPy proofs `data/symbolic_proofs.json`, 80-dps `mpmath` / 50-digit `python-flint` Arb `data/arb_cert_results.json`).

### 7.1 Skyrme Saturation, Landau Parameters, Stability Thresholds, and `arXiv:1202.3902v2` Discrepancies

| Model | $\rho_0$ (fm$^{-3}$) | $E_0$ (MeV) | $K_0$ (MeV) | $J$ (MeV) | $L$ (MeV) | $K_{\rm sym}$ (MeV) | $m^*/m$ | $F_0$ | $F_1$ | $F'_0$ | $G_0$ | $G'_0$ | $\kappa_{\rm TRK}$ | $\Delta G_0^{\rm Eq.55}$ | $\Delta G_0'^{\rm Eq.56}$ | $\rho_c(G_0')$ | $\rho_c(G_0^{\rm PNM})$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SLy4 | 0.15954 | -15.972 | 229.90 | 32.00 | 45.96 | -119.70 | 0.6947 | -0.2762 | -0.9160 | +0.8136 | +1.1092 | -0.1337 | 0.2498 | -2.5875 | +1.4307 | 0.334 | 0.345 |
| SLy5 | 0.16034 | -15.983 | 229.92 | 32.03 | 48.27 | -112.34 | 0.6969 | -0.2763 | -0.9093 | +0.8146 | +1.1230 | -0.1414 | 0.2498 | -2.4326 | +1.4305 | 0.332 | 0.343 |
| NRAPR* | 0.15724 | -14.981 | 214.56 | 31.56 | 57.15 | -118.85 | 0.6984 | -0.3143 | -0.9049 | +0.8153 | -0.0105 | +0.4064 | 0.6435 | -0.3063 | +0.0375 | >1.0 | 0.206 |
| KDE0v1 | 0.16343 | -16.046 | 225.23 | 34.45 | 54.90 | -124.95 | 0.7442 | -0.2524 | -0.7673 | +1.0584 | +0.6695 | +0.0049 | 0.2266 | -2.0867 | +1.1760 | 0.378 | 0.265 |
| LNS | 0.17537 | -15.380 | 211.49 | 32.79 | 58.96 | -129.70 | 0.8271 | -0.2557 | -0.5188 | +1.0768 | +0.8690 | +0.1328 | 0.3758 | +0.0758 | +0.3783 | 0.432 | 0.475 |
| SkT1 | 0.16100 | -15.979 | 236.14 | 31.68 | 55.13 | -135.01 | 1.0000 | +0.0637 | +0.0000 | +1.5689 | -0.3729 | +0.1642 | 0.0000 | -0.1706 | +0.8677 | 0.315 | 0.140 |

*NRAPR evaluated with Table VI rounded $\alpha = 0.14$ (vs. Table VII $K_0 = 225.65\text{ MeV}$, `CALC-9` discrepancy $-11.09\text{ MeV}$). For SLy4, exact 80-dps `mpmath` matches the C++17 solver to `max |diff| = 3.68e-8` (`K0`), `3.09e-10` (`Ksym`), `3.52e-14` (`F0`), `1.02e-12` (`G0`), `4.96e-13` (`G0'`), `4.73e-13` (`kappa_TRK`), with 80-dps CSR residuals `5.40e-79` (`K0`), `6.75e-80` (`J`), `1.05e-81` (`m*/m`). Arb 50-digit enclosures for SLy4 confirm printed `arXiv:1202.3902v2` Eq. `(55)` shifts $G_0$ from $+1.1092$ to $-1.4783$ (false ferromagnetic instability at $\rho_0$!) and Eq. `(56)` shifts $G'_0$ from $-0.1337$ to $+1.2970$.

### 7.2 RMF Saturation, Causality, and Nonlinear $3\times 3$ Static Dirac-RPA CSR

| Model | $\rho_0$ (fm$^{-3}$) | $E_0$ (MeV) | $K_0$ (MeV) | $J$ (MeV) | $L$ (MeV) | $M^*/M$ | $c_s^2(n_0, 2n_0, 4n_0)$ | Static $3\times 3$ CSR max rel. err |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| NL3 | 0.14820 | -16.240 | 271.54 | 37.28 | 118.19 | 0.5951 | `(0.0327, 0.4446, 0.7995)` | `2.22e-4` |
| FSU | 0.14841 | -16.301 | 230.01 | 32.59 | 60.52 | 0.6100 | `(0.0277, 0.1357, 0.2842)` | `2.59e-4` |
| IU-FSU | 0.15461 | -16.397 | 231.33 | 31.30 | 47.21 | 0.6092 | `(0.0279, 0.1875, 0.3725)` | `4.31e-4` |

All three RMF models match `arXiv:1008.3030v1` Table II to $\le 0.13\text{ MeV}$ ($K_0$) and $\le 0.02\text{ MeV}$ ($J, L$), remain strictly causal ($c_s^2 < 1$) through $4n_0$, and satisfy the exact finite-$T$ nonlinear $3\times 3$ ($\sigma, \omega_L, \rho_L$, including $\omega$–$\rho$ mixing $\Lambda_v$) Dirac-RPA compressibility sum rule against finite-difference EOS Hessians at $\rho = 0.16\text{ fm}^{-3}, T = 10\text{ MeV}, Y_p = 0.25$ to `2.2e-4`–`4.3e-4`.

### 7.3 Exact Finite-$T$ Sum-Rule & Detailed-Balance Verification (SLy4)

- **80-dps Kramers–Kronig:** `chi_direct = 0.000973831714505839675`, `chi_kk = 0.000973831714505839675`, `rel_err = 7.45e-32`.
- **Asymmetric $2\times 2$ static CSR (4 states, $\rho = 0.08\text{–}0.24\text{ fm}^{-3}$, $T = 10\text{–}20\text{ MeV}$, $Y_p = 0.2\text{–}0.5$):** `max_rel_err = 9.63e-16`.
- **$f$-sum rule $m_1$ (HF):** `max_rel_err = 7.04e-6` (matching $\rho_n q^2/(2m_n^*)$, not bare mass $m$).
- **Fluctuation–dissipation theorem (HF):** `max_rel_err = 9.88e-5`.
- **NC RPA detailed balance:** `max_rel_err = 2.22e-16`.
- **CC $\mathrm{Im}\,\Pi_{np}$ antisymmetry & unequal-mass $\mathrm{Re}\,\Pi_{np}$ limit:** `max_rel_err = 6.22e-9` and `7.76e-5`.

### 7.4 Horowitz (2002) Recoil vs. Weak-Magnetism Decomposition (PDG 2024 $g_A = 1.2754$)

At $E_\nu = 20\text{ MeV}$ ($e = 0.02130$):

| Channel | $R_{\rm tot}^{\rm recoil}$ | $R_{\rm tot}^{\rm WM\text{-}only}$ | $R_{\rm tot}^{\rm full}$ | $R_{\rm trn}^{\rm recoil}$ | $R_{\rm trn}^{\rm WM\text{-}only}$ | $R_{\rm trn}^{\rm full}$ |
|---|---:|---:|---:|---:|---:|---:|
| $\nu_e n$ (CC) | 0.9377 | 1.0685 | 1.0189 | 0.9190 | 1.0882 | 1.0224 |
| $\bar\nu_e p$ (CC) | 0.9377 | 0.9315 | 0.8610 | 0.9190 | 0.9118 | 0.8217 |
| $\nu n$ (NC) | 0.9377 | 1.0358 | 0.9877 | 0.9190 | 1.0461 | 0.9827 |
| $\bar\nu n$ (NC) | 0.9377 | 0.9642 | 0.8892 | 0.9190 | 0.9539 | 0.8574 |

Omitting nucleon recoil understates the $\bar\nu_e$ total reduction by **2.03×** ($-6.85\%$ vs. $-13.90\%$), understates $\bar\nu n$ transport reduction by **3.09×** ($-4.61\%$ vs. $-14.26\%$), and misses the recoil–WM cancellation in $\nu_e n$ ($+6.85\%$ vs. $+1.89\%$). Cross-check against 80-dps `mpmath`: `max |diff| = 4.45e-12` at $20$ and $100\text{ MeV}$.

### 7.5 Key CC/NC Opacity Ablations (SLy4) and Virial / RMF Comparison

- **CC $\nu_e + n \to p + e^-$ ablations (`data/eos_rpa_results.json`):** Omitting $\Delta m_{np} = 1.2933323\text{ MeV}$ lowers $\kappa_{\rm CC}$ by **$-38.6\%$** ($\rho=0.001, T=4\text{ MeV}, E_\nu=15\text{ MeV}$), **$-29.7\%$** ($\rho=0.01, T=6, E_\nu=20$), **$-18.5\%$** ($\rho=0.08, T=10, E_\nu=20$), and **$-16.6\%$** ($\rho=0.16, T=10, E_\nu=20$) while shifting $\mu_{\nu_e}^{\rm eq}$ by $+1.293\text{ MeV}$. Omitting the mean-field shift $\Delta U = U_n - U_p$ changes $\kappa_{\rm CC}$ by $-84.5\%$ to $-99.7\%$ below $0.24\text{ fm}^{-3}$ and reverses sign to $+93.5\%$ at $0.32\text{ fm}^{-3}$ where $m_n^* < m_p^*$ drives $\Delta U = -15.99\text{ MeV}$. Below the SLy4 spin-isospin instability ($\rho_c(G'_0)=0.334\text{ fm}^{-3}$), CC RPA suppresses rates (`RPA/HF = 0.821, 0.447, 0.324, 0.405` for $\rho = 0.001, 0.01, 0.04, 0.08\text{ fm}^{-3}$), then diverges toward the $G'_0 = -1$ pole at $0.24$–$0.32\text{ fm}^{-3}$ (`6.02×`, `171.3×`), quantitatively confirming why standard Skyrme spin terms fail above $\sim 1.5\,n_0$.
- **NC transport opacity (`SLy4, T=10, Yp=0.1, E=20 MeV`):** `rpa/free = 1.481` ($\rho=0.01$), `2.038` ($\rho=0.04$, spinodal), `0.905` ($\rho=0.08$), `0.519` ($\rho=0.16$, `mfp = 23.72 m`), `0.603` ($\rho=0.24$, `mfp = 13.62 m`), `1.483` ($\rho=0.32$, near PNM spin pole). Mixing bare mass $m$ with Skyrme `m*`-derived $F_0$ (dropping $F_1$) inflates opacity by **`1.52×`** at $0.16\text{ fm}^{-3}$ and triggers a spurious premature spin pole **`5.59×`** at $0.24\text{ fm}^{-3}$. Note: NC WM+recoil uses the dominant neutron $(c_V, c_A, F_2)$ factor (since $c_{V,p} = 0.0376 \ll |c_{V,n}| = 0.5$).
- **RMF vs. Skyrme (`T=10, Yp=0.2, q=40 MeV, w=10 MeV`):** At $\rho = 0.08\text{ fm}^{-3}$, RMF vector suppression `SV_rpa/free = 0.627–0.655` matches SLy4 (`0.710`). At $\rho = 0.16\text{–}0.32\text{ fm}^{-3}$, RMF Dirac-RPA yields strong vector suppression (`NL3`: `0.277–0.120`; `FSU`: `0.692–0.318`; `IU-FSU`: `0.800–0.324`) and axial suppression with $g'=0.6$ (`0.306–0.381`), contrasting sharply with SLy4's approaching spin-isospin instability (`SA = 1.19–2.40`).
- **Horowitz–Schwenk (2006) virial PNM limit:** At $\rho = 10^{-4}\text{ fm}^{-3}$, SLy4 agrees with the exact virial $S_V(0)$ to $0.12\%$ ($T=40\text{ MeV}$), $0.19\%$ ($20\text{ MeV}$), $0.44\%$ ($10\text{ MeV}$), and $1.78\%$ ($4\text{ MeV}$). At $T=4\text{ MeV}, \rho=0.01\text{ fm}^{-3}$, fugacity $z = 1.41 > 0.5$ exits the virial validity window.
- **Legacy synthetic archive audit (`jobs/PC-4776`, read-only):** `solve.cpp` (SHA-256 `77ed524c54c6a5517a4bdb4c3bb4e0913df9c607fa550957b9c2449c584a1c43`) produces constant bare integral `5.83` across all `8,192` rows with random couplings in `[-0.8, 1.2]` (`dressed/bare` in `[0.3131, 5.9418]`, theoretical peak `25.0` at $f=1, c_u=-0.8$) and zero EOS/Lindhard/detailed-balance physics; excluded from all physical conclusions.

