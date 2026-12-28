# PC-004776 — Self-Consistent Nuclear Many-Body Corrections to High-Density Neutrino-Matter Opacities and the Nuclear EOS

**Claim:** `partial result`  
**Problem:** [PC-4776 · Self-consistent nuclear many-body corrections to high-density neutrino-matter opacities and the nuclear equation of state](https://openrsi.foundation/openrsi-physics/#commons/p/PC-4776)  
**Author:** Xiao Huang (Duke University, [ORCID 0000-0002-8680-7029](https://orcid.org/0000-0002-8680-7029), `xiaohuang-6`)  
**License:** Code under Apache-2.0; prose and derived data under CC BY 4.0 (see [LICENSE](LICENSE)).

## Scope and Honest Limitations

This repository certifies the self-consistent coupling between the finite-temperature nuclear equation of state (EOS) and neutral-current (NC) / charged-current (CC) neutrino-nucleon dynamical structure factors $S_{V,A}(q,\omega)$ across three independent verification layers:

1. **Exact SymPy symbolic proofs** (`src/exact_symbolic_proofs.py` $\to$ `data/symbolic_proofs.json`): `35` zero-residual algebraic identities covering Skyrme EDF thermodynamics, Hugenholtz–Van Hove consistency, Landau parameters $(F_0,F'_0,F_1,F'_1,G_0,G'_0,G_1,G'_1)$, asymmetric $2\times 2$ Hessian equivalence, Galilean invariance & TRK $f$-sum rule, detailed balance with $\Delta m_{np} = 1.2933323\text{ MeV}$ and $\Delta U$, explicit $4\times 4$ Dirac-Pauli trace derivation of Horowitz (2002) weak magnetism + nucleon recoil, relativistic RMF sound speed & vector Ward identity, Horowitz–Schwenk (2006) virial response, and three PDF-verified typos in `arXiv:1202.3902v2`.
2. **Zero-warning ISO C++17 numerical solver** (`src/eos_rpa_solver.cpp` $\to$ `data/eos_rpa_results.json`): six standard Skyrme forces (`SLy4`, `SLy5`, `NRAPR`, `KDE0v1`, `LNS`, `SkT1`), three nonlinear RMF forces (`NL3`, `FSU`, `IU-FSU`), exact $6\times 6$ current-coupled Skyrme HF+RPA in $S=0$ (restoring bare-mass $m_1^{\rm IS}$ and exact TRK $m_1^{\rm IV}$ across all 6 Skyrme forces at saturation and 4 stable `SLy4` states), effective $W_1 + W_2\langle k^2\rangle$ Skyrme $S=1$/CC response (detailed balance verified, no spin-current/spin-orbit/tensor terms), static $3\times 3$ RMF Dirac-RPA CSR checks, static $q\to 0$ PNM virial $S_V(0)$ comparison, `SLy4` CC/NC ablations with grid convergence and real-pole diagnostics, and equal-mass vs. unequal-mass `lindhard_cc_nr` continuity checks with distinct fugacities.
3. **80-dps `mpmath` / 50-digit `python-flint` Arb certification** (`src/arb_certify.py` $\to$ `data/arb_cert_results.json`), **read-only legacy toy archive audit** (`src/audit_legacy.py` $\to$ `data/legacy_archive_summary.json`), **computed primary-source audit** (`src/audit_primary_sources.py` $\to$ `data/primary_source_audit.json`), and **26-test mathematical/physics/manifest tamper suite** (`src/tamper_suite.py`).

**Narrowed dynamical certification scope:** Exact $6\times 6$ current-coupled HF+RPA is implemented and $f$-sum-rule verified in Skyrme $S=0$ only (9 stable points across 6 Skyrme forces; `SLy4` `0.08/10/0.5` is inside the spinodal and flagged). Skyrme $S=1$/CC lack spin-current, spin-orbit, and tensor terms; RMF $3\times 3$ CSR is static only (axial RMF uses phenomenological $g'=0.6$); virial matching is static $q\to 0$ PNM $S_V(0)$ only; CC ablations are `SLy4` only; and Horowitz (2002) WM+recoil is a multiplicative elastic factor. **What remains open:** Dynamical 1D/2D/3D radiation-hydrodynamics core-collapse supernova transport with EOS/contraction feedback, non-uniform clusters/pasta at sub-saturation density, multi-nucleon bremsstrahlung and finite collisional widths, pairing/superfluidity, hyperons/pions/muons, and collective neutrino flavor conversion.

## Key Verified Findings

- **35/35 exact zero-residual SymPy proofs** (`data/symbolic_proofs.json`): Skyrme EDF/HVH/Landau/Hessian equivalence, Galilean mass restoration and TRK $f$-sum rule, CC/NC detailed balance with $\Delta m_{np} = 1.2933323\text{ MeV}$ and $\Delta U$, explicit $4\times 4$ Dirac-Pauli trace matching PDF-verified Horowitz (2002) Eqs. `(12)` and `(22)`, RMF sound speed & vector Ward identity, and Horowitz–Schwenk (2006) virial response.
- **80-dps `mpmath` / 50-digit Arb certification** (`data/arb_cert_results.json`): SLy4 CSR residuals `5.4e-79` (`K0`), `6.7e-80` (`J`), `1.1e-81` (`m*/m`); Kramers–Kronig `rel_err = 7.45e-32`; C++17 cross-check `max |diff| = 3.68e-8` (`K0`), `3.09e-10` (`Ksym`), `4.45e-12` (WM+recoil), `2.22e-16` (NC RPA detailed balance), `9.63e-16` ($2\times 2$ Skyrme CSR), and `2.2e-4`–`4.3e-4` ($3\times 3$ nonlinear RMF CSR including $\Lambda_v$ $\omega$–$\rho$ mixing).
- **4 genuine PDF-verified primary-source discrepancies** (`data/primary_source_audit.json`, `arXiv:1202.3902v2`): Eq. `(54)` missing `^2` and `1/M` (`25.544 MeV` vs. `0.02721`); Eq. `(55)` `(x_3-1)` vs. `(2x_3-1)` (shifts SLy4 $G_0$ by `-2.5875`, creating a false ferromagnetic instability at $\rho_0$); Eq. `(56)` spurious `(2x_1+1),(2x_2+1)` (shifts SLy4 $G'_0$ by `+1.4307`, contradicting Eq. `(59)`); and Table VI 2-decimal rounding of NRAPR $\alpha=0.14$ (shifts $K_0$ from `225.65` to `214.56 MeV`).
- **Exact $6\times 6$ current-coupled Skyrme $S=0$ sum rules & `lindhard_cc_nr` frequency-sign fix:** Across 9 stable states (all 6 Skyrme forces at `(0.16, 10, 0.5)` plus `SLy4` at `0.08/20`, `0.16/20`, `0.24/20`), the $6\times 6$ $(\delta\rho_q, \delta j_{Lq}, \delta\tau_{0q})$ solver restores the bare-mass isoscalar $f$-sum rule (`max rel_err = 3.49e-6`) and exact asymmetric isovector TRK $f$-sum rule (`max rel_err = 1.20e-6`); omitting $-\mathbf{j}^2$ gives a `+44.08%` excess (`1.4408×`) in symmetric `SLy4` at $\rho_0$ (`1.0000×` for `SkT1`). Detailed balance holds to $\le 7.77\times 10^{-16}$ (NC $S=0,1$) and $\le 4.92\times 10^{-9}$ (CC). Fixing the reversed frequency signs in the equal-mass real part of `lindhard_cc_nr` (`eta_n -> -w_eff`, `eta_p -> +w_eff`) gives continuity against the unequal-mass branch to `8.56e-7`–`9.35e-6` across 6 distinct-fugacity cases (incl. `SkT1` asymmetric matter) and agrees with 80-dps `mpmath` to `3.39e-7`–`5.57e-6` (Re) and `8.59e-13`–`2.90e-12` (Im).
- **Critical opacity ablations & withdrawn `0.32 fm^-3` / `F_1`-alone claims:** Omitting $\Delta m_{np}$ shifts `SLy4` $\kappa_{\rm CC}$ by `-6.50%` to `-38.43%` and $\mu_{\nu_e}^{\rm eq}$ by `+1.293 MeV`; omitting nucleon recoil understates $\bar\nu_e$ total reduction by `2.03x` (`-6.85%` vs. `-13.90%` at `20 MeV`) and $\bar\nu n$ transport reduction by `3.09x`. At `SLy4` $\rho=0.32\text{ fm}^{-3}$, extending `w_min` (`-185.30` $\to$ `-354.42 MeV`) and splitting at `w_im0 = -154.42 MeV` converges full `RPA/HF = 132.5796` (`|64-128|/128 = 5.30e-7`, `min eps_A = +0.01414` at `q=1.188 fm^-1`), while omitting $\Delta U$ crosses a genuine real axial pole at `q = 1.22137 fm^-1` (`k_rpa_no_du = null`, withdrawing the prior `171.3x` and `+93.5%` claims). In NC `mode = 3` (`bare_m_Pi0 / rpa = 1.5172x` at `0.16`, `5.5717x` at `0.24`), $m_q^* \to m$ in $\Pi_0$ is combined with $m_q^*$-derived $V$ in both $S=0$ and $S=1$; the prior attribution to $F_1$ alone is withdrawn.
- **Read-only legacy archive audit:** `jobs/PC-4776` (`8,192` rows) is a synthetic dimensionless toy integral (constant bare rate `5.83`) with zero physical EOS/RPA ingredients; replaced completely.

## Repository Layout

- `proof.md` — full mathematical derivations, PDF-printed equation numbers, and certified numerical tables
- `log.md` — engineering log, bugs caught during self-audit, and Slurm provenance
- `verify.sh` — end-to-end deterministic verification script (`python3 -O` and `PYTHONOPTIMIZE=1` refused, manifest SHA-256, zero-warning C++17 build & replay, SymPy, 80-dps `mpmath`/50-digit Arb, legacy audit, primary-source audit, 26 tamper tests, leak & bytecode scan)
- `manifest.json` — SHA-256 integrity manifest (`pc-manifest/1`)
- `trace/events.jsonl` — redacted execution trace (`pc-trace/1`)
- `src/` — all source scripts and zero-dependency ISO C++17 solver
- `data/` — generated certified JSON outputs (zero redistributed PDFs, `.tex`, or raw legacy rows)

## Reproduction

```bash
bash verify.sh
```

Requires `g++` (C++17), Python 3 with `numpy`, `sympy`, `mpmath`, and `python-flint` (`arb`). All scripts refuse both `python3 -O` and `PYTHONOPTIMIZE=1`.
