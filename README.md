# PC-004776 — Self-Consistent Nuclear Many-Body Corrections to High-Density Neutrino-Matter Opacities and the Nuclear EOS

**Claim:** `partial result`  
**Problem:** [PC-4776 · Self-consistent nuclear many-body corrections to high-density neutrino-matter opacities and the nuclear equation of state](https://openrsi.foundation/openrsi-physics/#commons/p/PC-4776)  
**Author:** Xiao Huang (Duke University, [ORCID 0000-0002-8680-7029](https://orcid.org/0000-0002-8680-7029), `xiaohuang-6`)  
**License:** Code under Apache-2.0; prose and derived data under CC BY 4.0 (see [LICENSE](LICENSE)).

## Scope and Honest Limitations

This repository certifies the self-consistent coupling between the finite-temperature nuclear equation of state (EOS) and neutral-current (NC) / charged-current (CC) neutrino-nucleon dynamical structure factors $S_{V,A}(q,\omega)$ across three independent verification layers:

1. **Exact SymPy symbolic proofs** (`src/exact_symbolic_proofs.py` $\to$ `data/symbolic_proofs.json`): `33` zero-residual algebraic identities covering Skyrme EDF thermodynamics, Hugenholtz–Van Hove consistency, Landau parameters $(F_0,F'_0,F_1,F'_1,G_0,G'_0,G_1,G'_1)$, asymmetric $2\times 2$ Hessian equivalence, Galilean invariance & TRK $f$-sum rule, detailed balance with $\Delta m_{np} = 1.2933323\text{ MeV}$ and $\Delta U$, explicit $4\times 4$ Dirac-Pauli trace derivation of Horowitz (2002) weak magnetism + nucleon recoil, relativistic RMF sound speed & vector Ward identity, Horowitz–Schwenk (2006) virial response, and three PDF-verified typos in `arXiv:1202.3902v2`.
2. **Zero-warning ISO C++17 numerical solver** (`src/eos_rpa_solver.cpp` $\to$ `data/eos_rpa_results.json`): six standard Skyrme forces (`SLy4`, `SLy5`, `NRAPR`, `KDE0v1`, `LNS`, `SkT1`), three nonlinear RMF forces (`NL3`, `FSU`, `IU-FSU`), finite-$T$ Lindhard and Dirac polarization tensors, full CCSN/PNS opacity grids, CC/NC ablations (omitting $\Delta m_{np}$, $\Delta U$, recoil, $F_1$, Pauli blocking), spin/isospin/spinodal instability thresholds, and low-density Horowitz–Schwenk (2006) virial comparison.
3. **80-dps `mpmath` / 50-digit `python-flint` Arb certification** (`src/arb_certify.py` $\to$ `data/arb_cert_results.json`), **read-only legacy toy archive audit** (`src/audit_legacy.py` $\to$ `data/legacy_archive_summary.json`), **computed primary-source audit** (`src/audit_primary_sources.py` $\to$ `data/primary_source_audit.json`), and **22-test mathematical/physics/manifest tamper suite** (`src/tamper_suite.py`).

**What remains open:** Dynamical 1D/2D/3D radiation-hydrodynamics core-collapse supernova transport with EOS/contraction feedback, non-uniform clusters/pasta at sub-saturation density, multi-nucleon bremsstrahlung and finite collisional widths, pairing/superfluidity, hyperons/pions/muons, and collective neutrino flavor conversion.

## Key Verified Findings

- **35/35 exact zero-residual SymPy proofs** (`data/symbolic_proofs.json`): Skyrme EDF/HVH/Landau/Hessian equivalence, Galilean mass restoration and TRK $f$-sum rule, CC/NC detailed balance with $\Delta m_{np} = 1.2933323\text{ MeV}$ and $\Delta U$, explicit $4\times 4$ Dirac-Pauli trace matching PDF-verified Horowitz (2002) Eqs. `(12)` and `(22)`, RMF sound speed & vector Ward identity, and Horowitz–Schwenk (2006) virial response.
- **80-dps `mpmath` / 50-digit Arb certification** (`data/arb_cert_results.json`): SLy4 CSR residuals `5.4e-79` (`K0`), `6.7e-80` (`J`), `1.1e-81` (`m*/m`); Kramers–Kronig `rel_err = 7.45e-32`; C++17 cross-check `max |diff| = 3.68e-8` (`K0`), `3.09e-10` (`Ksym`), `4.45e-12` (WM+recoil), `2.22e-16` (NC RPA detailed balance), `9.63e-16` ($2\times 2$ Skyrme CSR), and `2.2e-4`–`4.3e-4` ($3\times 3$ nonlinear RMF CSR including $\Lambda_v$ $\omega$–$\rho$ mixing).
- **4 genuine PDF-verified primary-source discrepancies** (`data/primary_source_audit.json`, `arXiv:1202.3902v2`): Eq. `(54)` missing `^2` and `1/M` (`25.544 MeV` vs. `0.02721`); Eq. `(55)` `(x_3-1)` vs. `(2x_3-1)` (shifts SLy4 $G_0$ by `-2.5875`, creating a false ferromagnetic instability at $\rho_0$); Eq. `(56)` spurious `(2x_1+1),(2x_2+1)` (shifts SLy4 $G'_0$ by `+1.4307`, contradicting Eq. `(59)`); and Table VI 2-decimal rounding of NRAPR $\alpha=0.14$ (shifts $K_0$ from `225.65` to `214.56 MeV`).
- **Critical opacity ablations:** Omitting $\Delta m_{np}$ shifts $\kappa_{\rm CC}$ by `-16.6%` to `-38.6%` and $\mu_{\nu_e}^{\rm eq}$ by `+1.293 MeV`; omitting nucleon recoil understates $\bar\nu_e$ total reduction by `2.03x` (`-6.85%` vs. `-13.90%` at `20 MeV`) and $\bar\nu n$ transport reduction by `3.09x`; dropping $F_1$ inflates SLy4 NC opacity by `1.52x` at $0.16\text{ fm}^{-3}$ and triggers a premature spin pole (`5.59x`) at $0.24\text{ fm}^{-3}$.
- **Read-only legacy archive audit:** `jobs/PC-4776` (`8,192` rows) is a synthetic dimensionless toy integral (constant bare rate `5.83`) with zero physical EOS/RPA ingredients; replaced completely.

## Repository Layout

- `proof.md` — full mathematical derivations, PDF-printed equation numbers, and certified numerical tables
- `log.md` — engineering log, bugs caught during self-audit, and Slurm provenance
- `verify.sh` — end-to-end deterministic verification script (`python3 -O` refused, manifest SHA-256, zero-warning C++17 build & replay, SymPy, 80-dps `mpmath`/50-digit Arb, legacy audit, primary-source audit, 22 tamper tests, leak & bytecode scan)
- `manifest.json` — SHA-256 integrity manifest (`pc-manifest/1`)
- `trace/events.jsonl` — redacted execution trace (`pc-trace/1`)
- `src/` — all source scripts and zero-dependency ISO C++17 solver
- `data/` — generated certified JSON outputs (zero redistributed PDFs, `.tex`, or raw legacy rows)

## Reproduction

```bash
bash verify.sh
```

Requires `g++` (C++17), Python 3 with `numpy`, `sympy`, `mpmath`, and `python-flint` (`arb`). All scripts refuse `python3 -O`.
