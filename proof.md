# Self-Consistent Nuclear Many-Body Corrections to High-Density Neutrino-Matter Opacities and the Nuclear Equation of State (`PC-004776`)

**Claim scope:** `partial result`. This work provides a self-consistent, exact-sum-rule-certified theoretical and numerical framework coupling the finite-temperature nuclear equation of state (EOS) to neutral-current (NC) and charged-current (CC) neutrino-nucleon dynamical response functions $S_{V,A}(q,\omega)$, cross-checked across three independent layers: exact SymPy symbolic algebra (`35` zero-residual identities), 80-digit `mpmath` / 50-digit `python-flint` Arb interval arithmetic, and a zero-warning ISO C++17 numerical solver (`g++ -std=c++17 -O2 -Wall -Wextra -Wpedantic -Werror`). **Narrowed dynamical certification scope:** (i) exact $6\times 6$ current-coupled Skyrme HF+RPA $(\delta\rho_q, \delta j_{Lq}, \delta\tau_{0q})$ is implemented and $f$-sum-rule verified solely in the $S=0$ (density / NC vector) channel across all 6 Skyrme forces at $(\rho,T,Y_p)=(0.16\text{ fm}^{-3},10\text{ MeV},0.5)$ plus 4 stable `SLy4` states (`0.08/20`, `0.16/10`, `0.16/20`, `0.24/20`; `0.08/10` is inside the spinodal and flagged non-applicable on the real $\omega$ axis); (ii) Skyrme $S=1$ (spin / NC axial) and CC ($S=0,1$) use the effective $W_1 + W_2\langle k^2\rangle$ approximation without spin-current $\mathbf{J}$, spin-orbit, or tensor couplings (detailed balance verified; no bare-mass $f$-sum rule); (iii) RMF $3\times 3$ Dirac-RPA is CSR-verified only statically ($q=0.5\text{ MeV},\omega=0$) at $(0.16,10,0.25)$ for `NL3`, `FSU`, `IU-FSU` (no dynamical RMF $f$-sum rule or detailed balance; axial RMF uses phenomenological $g'=0.6\,(f_\pi/m_\pi)^2$); (iv) Horowitz–Schwenk (2006) virial matching is static $q\to 0$ PNM $S_V(0)$ only ($S_A(0)$ analytical only); (v) CC opacity ablations are `SLy4` only; and (vi) Horowitz (2002) weak magnetism + recoil enters as a multiplicative elastic factor outside the $(q,\omega)$ integrand. It does **not** perform dynamical multidimensional radiation-hydrodynamics core-collapse supernova (CCSN) simulations with EOS/contraction feedback, non-uniform pasta/cluster composition, multi-nucleon bremsstrahlung ($NN\leftrightarrow NN\nu\bar\nu$), pairing/superfluidity, hyperons/pions/muons, or collective neutrino flavor oscillations; those remain open.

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
$$\Pi_{ab}^R(q,\omega) = +2\int\frac{\mathrm{d}^3 k}{(2\pi)^3}\frac{f_a(k) - f_b(|\mathbf{k}+\mathbf{q}|)}{\omega_{\rm eff} + \epsilon_a(k) - \epsilon_b(|\mathbf{k}+\mathbf{q}|) + i0^+},$$
where $\omega_{\rm eff} = \omega$ for NC and $\omega_{\rm eff} = \omega + (U_n - U_p) + \Delta m_{np}$ for CC. Under this Fetter–Walecka retarded sign convention (matching `eos_rpa_solver.cpp`), $\mathrm{Im}\,\Pi_{ab}^R(q,\omega) < 0$ and $\mathrm{Re}\,\Pi_{ab}^R(q,0) < 0$ for $\omega_{\rm eff} > 0$, and the dynamical structure factor satisfies
$$S_{ab}(q,\omega) = -\frac{1}{\pi}\frac{\mathrm{Im}\,\Pi_{ab}^R(q,\omega)}{1 - e^{-\beta(\omega_{\rm eff} + \mu_a^{\rm kin} - \mu_b^{\rm kin})}}.$$

**Equal-mass CC real part with distinct fugacities:** When $m_n^* = m_p^* = m^*$ (e.g., `SkT1`, where $m_n^* = m_p^* = m$ even for $Y_p \neq 0.5$), shifting $\mathbf{k}' = \mathbf{k}+\mathbf{q}$ in the second term maps the denominator to $\omega_{\rm eff} + \epsilon_n(\mathbf{k}) - \epsilon_p(\mathbf{k}')$ for $f_n(k)$ and $-\omega_{\rm eff} + \epsilon_p(\mathbf{k}') - \epsilon_n(\mathbf{k})$ for $f_p(k')$, yielding
$$\mathrm{Re}\,\Pi_{np}^R(q,\omega_{\rm eff}) = -\frac{m^*}{2\pi^2 q\hbar^2}\left[I(\eta_n, -\omega_{\rm eff}) + I(\eta_p, +\omega_{\rm eff})\right], \qquad I(\eta, s\omega) = \mathcal{P}\!\int_0^\infty k f(k;\eta)\ln\!\left|\frac{q^2/(2m^*) + qk/m^* + s\omega}{q^2/(2m^*) - qk/m^* + s\omega}\right|\mathrm{d}k.$$
(Note: our `revision-1` fix corrected reversed signs $I(\eta_n,+\omega_{\rm eff})+I(\eta_p,-\omega_{\rm eff})$ in the equal-mass branch of `lindhard_cc_nr`; this leaves equal-fugacity tests unchanged since $I(\eta,\omega)+I(\eta,-\omega)$ is symmetric, but is essential whenever $\eta_n \neq \eta_p$.)

**Exact $6\times 6$ current-coupled Skyrme HF+RPA ($S=0$):** Following Pastore et al. (2012, `arXiv:1207.4006v1` Eq. `(B4)`) and Chabanat et al. (1998), the isoscalar/isovector momentum-dependent density terms contain $C_t^\tau(\rho_t\tau_t - \mathbf{j}_t^2)$ and $C_t^{\Delta\rho}\rho_t\nabla^2\rho_t$, whose momentum-space $q^2$ residual-interaction term is $-(2C_t^{\Delta\rho} + \frac{1}{2}C_t^\tau)q^2$ (and $-(2C_t^{\Delta s} + \frac{1}{2}C_t^T)q^2$ in the $S=1$ spin channels), matching Davesne, Pastore & Navarro (`arXiv:1402.4284v1`, Appendix A Eqs. `(A5)–(A8)`; *Phys. Rev. C* **89**, 044302, 2014, Eqs. `(24)–(27)`). (`revision-2` fixed the reversed sign on the $\frac{1}{2}C_t^{\tau,T}$ piece across all 7 sites in `src/eos_rpa_solver.cpp` — for `SLy4` $(S,T)=(1,1)$, this shifts the $q^2$ coefficient from an artificially attractive `-60.8525` to mildly repulsive `+3.7231 MeV fm^4`.) In `skyrme_rpa_density_6x6`, we solve the exact $6\times 6$ linear response system in the $(\delta\rho_q, \delta j_{Lq}, \delta\tau_{0q})$ basis ($q\in\{n,p\}$) using the exact single-species Lindhard moments $(\Pi_0, \Pi_1, \Pi_2, \Pi_{11}, \Pi_{12}, \Pi_{22})$ linked by the continuity identity $\Pi_{12} = (m_q^*\omega/\hbar q)\Pi_2$ (exact because $2\int k^2[f(\mathbf{k}-\mathbf{q}/2)-f(\mathbf{k}+\mathbf{q}/2)]\,\mathrm{d}^3k = 0$), preserving machine-precision detailed balance while restoring exact Galilean cancellation of $C_0^\tau\rho$ in $m_1^{\rm IS}$ and exact TRK enhancement in $m_1^{\rm IV}$. Without the $-\mathbf{j}_t^2$ current coupling (i.e., retaining only $\delta\rho_q,\delta\tau_{0q}$), the isoscalar $f$-sum rule is inflated by $\approx 1/(m^*/m)$ (`1.4408×`, a `+44.08%` excess in symmetric `SLy4` at $\rho=0.16\text{ fm}^{-3}$).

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

### 7.3 Exact Finite-$T$ Sum-Rule, Current-Coupled $f$-Sum, Detailed-Balance, & CC Continuity Verification

- **80-dps Kramers–Kronig:** `chi_direct = 0.000973831714505839675`, `chi_kk = 0.000973831714505839675`, `rel_err = 7.45e-32`.
- **10-point / 6-Skyrme-force dynamical & static checks (`sum_rule_checks`, 6-panel $\omega$ `GL64` quadrature over `{-wmax, -50, -20, 0, 20, 50, wmax}`):**

| Model | $\rho$ | $T$ | $Y_p$ | $q$ | Spinodal? | $2\times 2$ CSR | $m_1^{\rm HF}$ | $m_1^{\rm IS}$ (6×6) | $m_1^{\rm IS}$ (no $-\mathbf{j}^2$)/bare | $m_1^{\rm IV}$ (TRK) | FDT | DB ($S=0$) | DB ($S=1$) | DB (CC) | $\mathrm{Im}\,\Pi_{np}$ anti | $\mathrm{Re}\,\Pi_{np}$ lim |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SLy4 | 0.08 | 10 | 0.5 | 0.25 | yes* | `1.47e-5` | `3.98e-12` | `1.08e-1`* | `1.1092` | `3.69e-7` | `2.94e-6` | `1.11e-16` | `3.33e-16` | `1.11e-16` | `2.49e-16` | `9.51e-6` |
| SLy4 | 0.08 | 20 | 0.5 | 0.25 | no | `6.42e-6` | `0.00e+0` | `3.51e-6` | `1.2204` | `1.06e-6` | `7.79e-6` | `2.22e-16` | `6.66e-16` | `2.22e-16` | `3.73e-16` | `1.47e-5` |
| SLy4 | 0.16 | 10 | 0.5 | 0.30 | no | `4.83e-7` | `2.66e-10` | `2.03e-6` | `1.4408` | `2.54e-7` | `1.01e-4` | `2.22e-16` | `2.22e-16` | `0.00e+0` | `0.00e+0` | `1.21e-5` |
| SLy4 | 0.16 | 20 | 0.3 | 0.30 | no | `2.24e-6` | `3.71e-11` | `2.32e-6` | `1.4713` | `2.00e-7` | `1.63e-5` | `2.22e-16` | `0.00e+0` | `5.29e-9` | `6.22e-9` | `7.44e-6` |
| SLy4 | 0.24 | 20 | 0.2 | 0.40 | no | `8.70e-6` | `1.33e-8` | `1.46e-6` | `1.7640` | `1.23e-6` | `6.90e-5` | `0.00e+0` | `0.00e+0` | `2.75e-10` | `1.39e-9` | `7.76e-5` |
| SLy5 | 0.16 | 10 | 0.5 | 0.30 | no | `2.87e-7` | `1.26e-9` | `2.03e-6` | `1.4340` | `2.49e-7` | `1.00e-4` | `2.22e-16` | `0.00e+0` | `0.00e+0` | `0.00e+0` | `1.10e-5` |
| NRAPR | 0.16 | 10 | 0.5 | 0.30 | no | `6.24e-7` | `4.71e-10` | `2.07e-6` | `1.4395` | `5.53e-7` | `1.01e-4` | `2.22e-16` | `3.33e-16` | `0.00e+0` | `0.00e+0` | `1.19e-5` |
| KDE0v1 | 0.16 | 10 | 0.5 | 0.30 | no | `4.81e-7` | `3.40e-9` | `1.83e-6` | `1.3364` | `8.49e-9` | `6.29e-5` | `2.22e-16` | `0.00e+0` | `0.00e+0` | `0.00e+0` | `2.36e-6` |
| LNS | 0.16 | 10 | 0.5 | 0.30 | no | `1.50e-6` | `9.90e-10` | `1.72e-6` | `1.1908` | `5.03e-7` | `1.22e-5` | `0.00e+0` | `2.22e-16` | `0.00e+0` | `0.00e+0` | `6.51e-6` |
| SkT1 | 0.16 | 10 | 0.5 | 0.30 | no | `4.07e-7` | `5.86e-11` | `1.76e-7` | `1.0000` | `3.33e-7` | `2.07e-5` | `2.22e-16` | `5.55e-16` | `2.22e-16` | `0.00e+0` | `8.07e-6` |

*`SLy4 (0.08, 10, 0.5, q=0.25)` lies inside the spinodal (`det_static_q = -0.08208 < 0`, $\rho_c^{\rm spinodal} = 0.10200\text{ fm}^{-3}$), so integrating along the real $\omega$ axis misses the unstable imaginary-frequency mode (`m1_rpa_is_rel_err = 0.108` is non-applicable there). Across all **9 stable** states, exact $6\times 6$ current-coupled Skyrme HF+RPA satisfies both the bare-mass isoscalar $f$-sum rule (`max = 3.51e-6`) and the asymmetric isovector TRK $f$-sum rule (`max = 1.23e-6`), while omitting $-\mathbf{j}^2$ produces a **`+44.08%` excess** (`1.4408×`) in symmetric `SLy4` at $\rho_0$ (and `1.0000×` identically in `SkT1`, where $m^*/m = 1$ and $\kappa_{\rm TRK} = 0$). Detailed balance holds to $\le 6.66\times 10^{-16}$ (NC $S=0,1$) and $\le 5.29\times 10^{-9}$ (CC). Because the $f$-sum rule and $q\to 0$ limits are insensitive to the $q^2$ term, `arb_certify.py` additionally verifies `-(2C^Delta + C^{tau/T}/2)q^2` directly against `(t1, t2, x1, x2)` to `80`-dps residual `< 1e-70` in all four $(S,T)$ channels (`SLy4`: `(0,0) = +125.4281`, `(0,1) = -43.6424`, `(1,0) = -85.5089`, `(1,1) = +3.7231 MeV fm^4`). Note that $S=1$ and CC remain in the effective $W_1 + W_2\langle k^2\rangle$ approximation without $\mathbf{J}$, spin-orbit, or tensor couplings.

- **Equal-mass vs. unequal-mass `lindhard_cc_nr` continuity with distinct fugacities ($\eta_n \neq \eta_p$, `cc_lindhard_continuity_checks`):** Across 6 test cases — `distinct_fug_pos_w` ($\eta_n=3.5, \eta_p=-0.8, \omega=+12, \delta=10^{-6}$), `distinct_fug_neg_w` ($\omega=-15$), `distinct_fug_tight` ($\delta=10^{-7}$), `inverted_fug_pos_w` ($\eta_n=-0.5, \eta_p=2.0, \omega=+25$), and `SkT1` asymmetric matter ($m_n^* = m_p^* = m$ identically, $\eta_n=5.2917, \eta_p=0.4329, \omega=+10,-18$) — equal-mass and unequal-mass branches agree to `re_rel_err = 2.37e-8–2.20e-5`, `im_rel_err = 3.63e-8–1.40e-5`, and `abs_rel_err = 8.56e-7–9.35e-6`. Independent 80-dps `mpmath` cross-check across the 5 distinct-fugacity cases agrees to `rel_re = 3.39e-7–5.57e-6` (purely the `GL32` log-singularity quadrature residual inside `lindhard_cc_nr`) and `rel_im = 8.59e-13–2.90e-12`.

### 7.4 Horowitz (2002) Recoil vs. Weak-Magnetism Decomposition (PDG 2024 $g_A = 1.2754$)

At $E_\nu = 20\text{ MeV}$ ($e = 0.02130$):

| Channel | $R_{\rm tot}^{\rm recoil}$ | $R_{\rm tot}^{\rm WM\text{-}only}$ | $R_{\rm tot}^{\rm full}$ | $R_{\rm trn}^{\rm recoil}$ | $R_{\rm trn}^{\rm WM\text{-}only}$ | $R_{\rm trn}^{\rm full}$ |
|---|---:|---:|---:|---:|---:|---:|
| $\nu_e n$ (CC) | 0.9377 | 1.0685 | 1.0189 | 0.9190 | 1.0882 | 1.0224 |
| $\bar\nu_e p$ (CC) | 0.9377 | 0.9315 | 0.8610 | 0.9190 | 0.9118 | 0.8217 |
| $\nu n$ (NC) | 0.9377 | 1.0358 | 0.9877 | 0.9190 | 1.0461 | 0.9827 |
| $\bar\nu n$ (NC) | 0.9377 | 0.9642 | 0.8892 | 0.9190 | 0.9539 | 0.8574 |

Omitting nucleon recoil understates the $\bar\nu_e$ total reduction by **2.03×** ($-6.85\%$ vs. $-13.90\%$), understates $\bar\nu n$ transport reduction by **3.09×** ($-4.61\%$ vs. $-14.26\%$), and misses the recoil–WM cancellation in $\nu_e n$ ($+6.85\%$ vs. $+1.89\%$). Cross-check against 80-dps `mpmath`: `max |diff| = 4.45e-12` at $20$ and $100\text{ MeV}$.

### 7.5 Key CC/NC Opacity Ablations (SLy4), Convergence/Pole Diagnostics, and Virial / RMF Comparison

- **CC $\nu_e + n \to p + e^-$ ablations (`SLy4` only, `data/eos_rpa_results.json`), grid convergence (`32×16`, `64×32`, `128×64`), and real axial-pole scan along $\mathrm{Im}\,\Pi_0 = 0$ (after `arXiv:1402.4284v1` Eqs. `(A5)–(A8)` $q^2$ sign fix):**

| $\rho$ (fm$^{-3}$) | $T$ | $Y_p$ | $E_\nu$ | $\Delta U$ (MeV) | RPA/HF (`32×16` / `64×32` / `128×64`) | $|64-128|/128$ | No-$\Delta m_{np}$ | No-$\Delta U$ | No-WM | $\min\varepsilon_A$ (full) @ $q$ | No-$\Delta U$ pole? |
|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---|---|
| 0.001 | 4 | 0.30 | 15 | +0.80 | `0.8245 / 0.8260 / 0.8246` | `1.64e-3` | `-38.43%` | `-25.71%` | `-1.43%` | `+1.08876 @ 0.181` | no |
| 0.010 | 6 | 0.25 | 20 | +6.85 | `0.4368 / 0.4367 / 0.4376` | `2.18e-3` | `-27.25%` | `-83.04%` | `-1.85%` | `+1.35054 @ 0.286` | no |
| 0.040 | 10 | 0.20 | 20 | +21.08 | `0.3213 / 0.3379 / 0.3247` | `4.07e-2`* | `-18.97%` | `-98.38%` | `-1.85%` | `+1.41545 @ 0.424` | no |
| 0.080 | 10 | 0.15 | 20 | +32.87 | `0.3764 / 0.3771 / 0.3784` | `3.57e-3` | `-18.41%` | `-99.72%` | `-1.85%` | `+1.35786 @ 0.564` | no |
| 0.160 | 10 | 0.10 | 20 | +34.73 | `0.9874 / 0.9874 / 0.9874` | `1.11e-7` | `-16.04%` | `-99.54%` | `-1.85%` | `+0.96671 @ 0.568` | no |
| 0.160 | 20 | 0.20 | 20 | +26.94 | `1.0329 / 1.0329 / 1.0329` | `7.87e-8` | `-10.07%` | `-91.71%` | `-1.85%` | `+0.93157 @ 0.462` | no |
| 0.240 | 20 | 0.10 | 40 | +15.67 | `2.9223 / 2.9223 / 2.9223` | `1.99e-8` | `-6.00%` | `-55.85%` | `-3.30%` | `+0.62860 @ 0.726` | no |
| 0.320 | 20 | 0.10 | 40 | -15.99 | `13.1203 / 13.1252 / 13.1252` | `6.79e-7` | `-5.49%` | `+84.18%` | `-3.30%` | `+0.31186 @ 0.783` | no |

**Resolution of the `arXiv:1402.4284v1` $q^2$ residual-interaction sign (`revision-2`) and withdrawn claims:** Correcting the sign of $\frac{1}{2}C_t^{\tau,T}$ from `(-2C^Delta + C^{tau/T}/2)q^2` to `-(2C^Delta + C^{tau/T}/2)q^2` eliminates the spurious deep attraction in the `SLy4` $(S,T)=(1,1)$ spin-isospin channel (`-60.8525` $\to$ `+3.7231 MeV fm^4`). Consequently, at $\rho = 0.32\text{ fm}^{-3}$, full effective-RPA drops from `132.5796` to **`13.1252`** (`|64-128|/128 = 6.79e-7`, `min eps_A = +0.31186` at `q = 0.783 fm^-1`); at `0.24 fm^-3`, from `5.9847` to **`2.9223`** (`1.99e-8`); at `0.16 fm^-3`, from `1.3030`/`1.1916` to **`0.9874`/`1.0329`** (`<=1.11e-7`). **No real axial pole is crossed without $\Delta U$** (`nodU_im0_min_eps_A = +0.31766` at `0.864 fm^-1`, `shift_no_du_pct = +84.18%`). The prior `171.3×`, `132.6×`, and no-$\Delta U$ `q = 1.22137 fm^-1` pole claims (all artifacts of the wrong $q^2$ sign and/or truncated `w_min`) are **explicitly withdrawn**. *Note at $\rho = 0.04\text{ fm}^{-3}$: under `6.2e-4` electron Pauli suppression, the `64×32` grid exhibits a residual `4.07%` oscillation (`0.3379` vs. `32×16` `0.3213` and `128×64` `0.3247`), reported honestly here; for `0.001, 0.01, 0.08`, `|64-128|/128 = 1.64e-3–3.57e-3`, and for `0.16–0.32`, $\le 6.79\times 10^{-7}$. Omitting $\Delta m_{np} = 1.2933323\text{ MeV}$ lowers $\kappa_{\rm CC}$ by `-5.49%` to `-38.43%` while shifting $\mu_{\nu_e}^{\rm eq}$ by $+1.293\text{ MeV}$.

- **NC transport opacity (`SLy4, T=10, Yp=0.1, E=20 MeV`, exact $6\times 6$ $S=0$):** `rpa/free = 1.4773` ($\rho=0.01$, `mfp = 133.31 m`), `2.0989` ($\rho=0.04$, spinodal, `23.46 m`), `0.9120` ($\rho=0.08$, `26.99 m`), `0.5141` ($\rho=0.16$, `23.94 m`), `0.5942` ($\rho=0.24$, `13.81 m`), `1.4130` ($\rho=0.32$, `4.36 m`, near PNM spin pole). `nc_convergence_checks` (`32×16` vs. `64×32`): `1.03e-7` (`0.01`), `3.40e-3` (`0.04`), `5.53e-4` (`0.08`), `9.23e-7` (`0.16`), `9.52e-8` (`0.24`), `5.69e-7` (`0.32`). At higher momentum transfer ($E_\nu = 40\text{ MeV}$) across the broader `nc_opacity_grid`, fixing the $q^2$ sign shifts several values by tens of percent (e.g., `SLy4` `0.08/4/0.1/40`: `1.1612` $\to$ `0.5794`, `-50.1%`; `0.32/4/0.3/40`: `2.5047` $\to$ `1.2940`, `-48.3%`; `0.32/10/0.3/40`: `5.5486` $\to$ `3.0259`, `-45.5%`; `NRAPR` `0.32/10/0.1/20`: `7.2005` $\to$ `9.8155`, `+36.3%`). In `mode = 3` (`bare_m_Pi0 / rpa`, renamed from `dropF1`), replacing $m_q^* \to m$ in $\Pi_0$ while retaining $m_q^*$-derived $V$ in both $S=0$ ($2\times 2$) and $S=1$ gives `1.5296×` at `0.16` and `5.6573×` at `0.24 fm^-3`; **the prior attribution to $F_1$ alone remains withdrawn**. Note: NC WM+recoil uses the dominant neutron $(c_V, c_A, F_2)$ factor (since $c_{V,p} = 0.0376 \ll |c_{V,n}| = 0.5$).
- **RMF vs. Skyrme (`T=10, Yp=0.2, q=40 MeV, w=10 MeV`):** At $\rho = 0.08\text{ fm}^{-3}$, RMF vector suppression `SV_rpa/free = 0.627–0.655` matches the exact $6\times 6$ `SLy4` value (`0.647`). At $\rho = 0.16\text{–}0.32\text{ fm}^{-3}$, RMF Dirac-RPA yields strong vector suppression (`NL3`: `0.277–0.120`; `FSU`: `0.692–0.318`; `IU-FSU`: `0.800–0.324`) and axial suppression with phenomenological $g'=0.6$ (`0.306–0.381`), contrasting with `SLy4`'s `S_V = 1.287, 1.290, 1.104` and approaching spin-isospin instability (`SA = 1.190–2.424`).
- **Horowitz–Schwenk (2006) virial PNM limit (static $q\to 0$ $S_V(0)$ only — `revision-2` restatement):** The prior claim that `SLy4` "agrees with virial $S_V(0)$ to `0.12%–1.78%`" is **withdrawn as misleading**, because at $\rho = 10^{-4}\text{ fm}^{-3}$ both models are close to unity and a **non-interacting Fermi gas** agrees comparably well (`-2.44%` to `-0.08%`):

| $T$ (MeV) | $S_V^{\rm virial}(0)$ | $S_V^{\rm free}(0)$ | $S_V^{\rm SLy4}(0)$ | `free/vir − 1` | `SLy4/vir − 1` | `(SLy4 − free) / (vir − free)` |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 1.01558 | 0.99081 | 0.99745 | `-2.44%` | `-1.78%` | **`+26.8%`** |
| 10 | 1.00407 | 0.99766 | 0.99963 | `-0.64%` | `-0.44%` | **`+30.8%`** |
| 20 | 1.00150 | 0.99917 | 0.99957 | `-0.23%` | `-0.19%` | **`+17.2%`** |
| 40 | 1.00055 | 0.99971 | 0.99932 | `-0.08%` | `-0.12%` | **`-46.4%` (opposite sign)** |

  Measured relative to the non-interacting Fermi gas, `SLy4` captures only `17.2%–30.8%` of the virial interaction shift at $T=4\text{–}20\text{ MeV}$ and predicts the **opposite sign** at $T=40\text{ MeV}$ (where the free Fermi gas is closer to the virial curve than `SLy4`). At $T=4\text{ MeV}, \rho=0.01\text{ fm}^{-3}$, fugacity $z = 1.41 > 0.5$ exits the virial validity window.
- **Legacy synthetic archive audit (`jobs/PC-4776`, read-only):** `solve.cpp` (SHA-256 `77ed524c54c6a5517a4bdb4c3bb4e0913df9c607fa550957b9c2449c584a1c43`) produces constant bare integral `5.83` across all `8,192` rows with random couplings in `[-0.8, 1.2]` (`dressed/bare` in `[0.3131, 5.9418]`, theoretical peak `25.0` at $f=1, c_u=-0.8$) and zero EOS/Lindhard/detailed-balance physics; excluded from all physical conclusions.
