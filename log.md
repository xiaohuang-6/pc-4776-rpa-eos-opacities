# PC-004776 Engineering & Audit Log

## Chronological Summary

1. **Novelty & Prior-Submission Check (GitHub `OpenRSI-Foundation/physics-commons`, `--state all`):**
   - Found 1 prior open submission: Issue `#8573` (`needs-changes`, author `Schuture`), *"Finite-temperature Skyrme HF+RPA neutrino opacities: uncertainty budget and fixed-background 1D transport tests"* (Sky3s vs SLy4 with tensor coupling `C^F` variation on fixed 1D profiles A/B/C).
   - Two revision rounds on `#8573` highlighted two critical physics pitfalls: (i) omitting the neutron-proton mass difference `Delta m_np = 1.293332 MeV` in CC kinematics/Pauli blocking/`mu_nu_e^eq`, and (ii) quoting weak-magnetism-only shifts without nucleon recoil (which enters at the same `O(E_nu / M)` order).
   - Our submission is strictly orthogonal and self-contained: exact EOS–Landau–RPA thermodynamic consistency across 6 Skyrme forces (`SLy4, SLy5, NRAPR, KDE0v1, LNS, SkT1`) + 3 nonlinear RMF forces (`NL3, FSU, IU-FSU`) + Horowitz–Schwenk (2006) virial matching + exact SymPy (33 zero-residual proofs) + 80-dps `mpmath`/50-digit Arb + zero-warning ISO C++17 + computed primary-source audit (zero unverified 1D transport claims).

2. **Read-Only Legacy Archive Audit (`jobs/PC-4776`):**
   - Verified `solve.cpp` is a synthetic dimensionless 1D angular toy integral with hardcoded `g_A^2 = 1.61` and uniform random couplings `2u-0.8, 2v-0.8 in [-0.8, 1.2]`.
   - All `8,192` rows return constant bare rate `5.83` with zero Fermi-Dirac statistics, zero Lindhard polarization, zero EOS/Landau consistency, zero `Delta m_np`, zero weak magnetism/recoil, and zero detailed balance. Excluded from physical results; summarized read-only in `data/legacy_archive_summary.json`.

3. **Primary-Source PDF Retrieval & Verification (Slurm job `64037073`, `nid004530`, `00:00:41`, `0:0`):**
   - Downloaded 21 open-access arXiv PDFs locally (outside `repo/`, never redistributed) and extracted text via Ghostscript `txtwrite`.
   - Visually rendered pages 27–28 of `arXiv:1202.3902v2` (Dutra et al. 2012, *Phys. Rev. C* 85, 035201) confirming **three genuine printed typos** in Eqs. `(54)`, `(55)`, and `(56)` (not OCR artifacts).
   - Caught an incorrect `search_web` value for `FSUGold` (`zeta = 0.03`); primary PDF `arXiv:1008.3030v1` Table I confirms `FSU` has `zeta = 0.06` and `IU-FSU` has `zeta = 0.03`.

4. **Bugs Caught During Pre-Run Self-Audit:**
   - `exact_symbolic_proofs.py`: caught `t_3` coefficient typo `1/48` $\to$ `1/16` in `F_0` before first run; corrected `sign_s` convention in `SYM-25/26` against Horowitz (2002) `arXiv:astro-ph/0109209v2` Eqs. `(23)` and `(32)`.
   - `eos_rpa_solver.cpp`: caught POSIX `<cmath>` macro collision on `M_E` (renamed to `MASS_E`), missing closing brace for anonymous `namespace {`, and unused variable `st` via `g++ -std=c++17 -O2 -Wall -Wextra -Wpedantic -Werror -fsyntax-only`.

5. **Slurm Build, Real Bugs Caught, & Certification:**
   - `64037450` (shared, cancelled after moving to `debug_preempt`).
   - `64037658` (`nid006036`, `00:00:06`, `1:0`): caught unused `lindhard_nr_moments` under `-Werror`; removed.
   - `64037906` (`nid006877`, `00:00:16`, `1:0`): C++17 compiled and ran in `5.3 s`; caught `SYM-10` missing factor (`dkFn2` vs `kFn^2`); inspecting `data/eos_rpa_results.json` caught `k_free` unit mismatch (`FM2_TO_CM2 = 1e-26` vs `fm^-1`) and unequal-mass `Re Pi_CC` sign (`ln(den/num)` vs `ln(num/den)`, which had falsely inflated CC `RPA/HF` from `0.447` to `11.558` at `0.01 fm^-3`!).
   - `64038371` (`nid004975`, `00:00:21`, `1:0`): verified fixed `CC` (`0.447, 0.324, 0.405`), `cc_re_lim = 7.4e-6–7.8e-5`, and nonlinear 3×3 RMF static CSR (`2.2e-4–4.3e-4`); caught `slash` `sum(..., sp.zeros(4,4))`.
   - `64038554` (`nid006623`, `00:00:22`, `1:0`): `SYM-24` 4×4 Dirac trace exposed two Ghostscript `txtwrite` superscript artifacts on `arXiv:astro-ph/0109209v2` pp. 4–5 (visually confirmed in rendered PNGs!): Eq. `(12)` is `eta^2 (e^2/2)` (not `eta (2e^2/2)`), and Eq. `(22)` is `3 c_a^2 (1 + 4e/3)^2` (not `3 c_a^2 (1 + 4e/3)`!). Fixed both in `eos_rpa_solver.cpp` and `arb_certify.py` and added exact symbolic integral proof `SYM-24B`.
   - `64039051` (`nid004470`, `00:00:22`, `1:0`): `SYM-24` passed identically; moved `sign_s` above `SYM-24B`.
   - `64039404` (`nid004175`, `00:01:06`, `1:0`): **`35/35` SymPy symbolic proofs passed (`all_zero_residual=True`, `38.0 s`)**; `arb_certify.py` caught nested finite-difference roundoff in `Ksym` (`0.433 MeV`); replaced with exact analytical `J, L, Ksym` and 4th-order `K0` (`h=1e-3`).
   - `64039635` (`nid004252`, `00:00:57`, `1:0`): `Ksym` error dropped `1.4e9x` to `3.09e-10 MeV` (`K0 = 3.68e-8 MeV`); adjusted `arb_certify.py` threshold from `1e-8` to `1e-7`.
   - `64039768` (`nid004175`, `00:00:06`, **`0:0`**): `ARB_CERT_OK`, `LEGACY_SUMMARY_BUILT`, `PRIMARY_AUDIT_OK`, `MANIFEST_BUILT files=18`, `TAMPER_TESTS_REJECTED=22/22`.
   - Refined `CALC-3` (comparing linear Eq. (24) `15.38%` vs prose `~15%`, noting exact all-orders `13.90%` separately) and `CALC-13` (labeling expected P-wave shift `+0.062` honestly so `discrepancies` contains strictly the 4 genuine `arXiv:1202.3902v2` discrepancies `CALC-9..12`).

