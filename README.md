# VID 4.0 — Provable Closure in Finite Cognitive–Organizational–Lineage Systems

**Virtual Invasion Dynamics (VID)** is reorganized in version 4.0 as a self-contained hierarchy of finite, auditable models, rather than a single unrestricted ontology. This repository hosts the companion computation and verification source code for the VID 4.0 preprint.

> **Preprint:** VID 4.0, 28 November 2026 — the preprint PDF and LaTeX manuscript source are distributed separately from this code repository; arXiv link and software DOI to be added upon release.
> **Theory lineage:** VID 3.0 on [Zenodo (DOI: 10.5281/zenodo.23378651)](https://doi.org/10.5281/zenodo.23378651) · [v1.2 (DOI: 10.5281/zenodo.22769690)](https://doi.org/10.5281/zenodo.22769690) · [v0.1 (DOI: 10.5281/zenodo.22699686)](https://doi.org/10.5281/zenodo.22699686)
> **Earlier framework versions:** v2.0 README preserved in git history; see `CHANGELOG.md`.

---

## Abstract

Nine connected modules establish: a three-state viability kernel and causal information controls; the exact finite-horizon value of one-step memory under noisy observation; a seven-state organizational kernel in which boundary and repairer regenerate one another; zero-death learning inside a physical shield; separation of population growth, lineage survival, and finite innovation; a unified cognition–organization–learning model; heredity of four explicit organizational states under two developmental protocols; and bidirectional feedback from cognition to organizational inheritance and from lineage composition to the next learning environment. The cross-generational model admits exact subcritical, critical, and supercritical realizations, with a proof that no fixed-parameter marginalization reproduces its two branches. A new module IX supplies the previously missing reproductive interface by a constructive microphysical realization: one versus two independent developmental routes yield $(s_0,s_1)=(1/2,3/4)$ and $(\rho_0,\rho_1)=(1/2,3/4)$. Its environment and growth thresholds coincide at $a=4/5$, with multipliers $31/32$ and $33/32$ on two self-consistent branches.

---

## Repository Layout

```
.
├── README.md            # This file
├── CHANGELOG.md         # Version history (v0.1 → v2.0 → v4.0)
├── LICENSE              # MIT
├── CITATION.cff         # Citation metadata
├── run_all.py           # Unified reproduction entry point (modules I–IX)
├── requirements.txt     # Python dependencies
├── SHA256SUMS.txt       # Integrity manifest for the files in this repository
├── src/
│   ├── I/   toy_model.py            rational_verify.py
│   ├── II/  memory_model.py
│   ├── III/ closure_model.py
│   ├── IV/  learning_model.py
│   ├── V/   lineage_model.py
│   ├── VI/  unified_cognition_model.py
│   ├── VII/ organizational_lineage_model.py
│   ├── VIII/ coupled_generational_model.py
│   └── IX/  ix_physical_interface.py
└── vid_core.py          # LEGACY v0.1 local dynamics demo (historical reference only)
```

**Saved verification outputs** (exact-verification JSON, acceptance CSVs, Monte Carlo tables, figures) are not committed to git — they ship with the separately distributed VID 4.0 computation-and-verification package and are fully regenerable:

```bash
python3 -m pip install -r requirements.txt
python3 run_all.py                 # all modules; final line must read:
                                   # "All selected VID 4.0 computational checks passed."
python3 run_all.py --modules VIII IX   # selected modules only
```

Seeds are fixed (`20261127`–`20261129`), `PYTHONHASHSEED=0` is set by the runner, and all output paths are generated relative to the script location — no machine-specific paths. Module logs are written to `outputs/run_logs/`.

## Evidence Discipline

1. Numerical claims accepted as theorems come from exact rational recursion or independent enumeration; Monte Carlo is an implementation diagnostic only.
2. Saved Monte Carlo acceptance rule is the predeclared $|z| < 4.2$ per case; estimates, standard errors, and $z$ are stored together.
3. Long-horizon figures use double-precision display of the same recursions beyond the exact range; permanent limits come from analytic fixed points.
4. Module VIII uses $s=(1/2,3/4)$, $\rho=(1/2,7/9)$; module IX uses route-induced $s=(1/2,3/4)$, $\rho=(1/2,3/4)$. These are two explicitly parallel local calibrations — neither overrides the other.
5. Module IX is a constructive realization, not a unique derivation of biological reproduction.
6. Literature search records, v3.0 candidate mathematical structures, and uploaded images are not part of the computational proof chain.

## Module Map

| Module | Question | Key exact results |
|---|---|---|
| I | When does an observer survive? | 3-state viability kernel; $S_{\mathrm{scr}}(2)=5/9$; alignment, not frequency |
| II | What is one-step memory worth? | $\Delta_3=\varepsilon^2(1-p)^2$; memory prolongs, never revives |
| III | What structure self-maintains? | 7-state kernel; both $M\!\to\!C$ and $C\!\to\!M$ load-bearing |
| IV | Can learning be death-free? | shielded learning converges with zero death; unsafe joint success $\to 0$ |
| V | Growth vs. persistence vs. novelty | mean growth and survival are distinct; extinction fixed point |
| VI | Cognition inside organization | shield veto keeps survival 1; cognition improves sampling |
| VII | Heredity and development timing | H-first $80/147$ vs. B-first $2/3$ |
| VIII | Two-way feedback | subcritical $11/12$ and supercritical $13/12$ coexist; no fixed-parameter reduction |
| IX | Reproductive microphysics | route-induced $(1/2,3/4)$; thresholds coincide at $a=4/5$; $31/32$ vs. $33/32$ |

## What VID 4.0 Does Not Claim

No open-ended evolution; no universal consciousness theory; no empirical validation of neural freezing; no unique derivation of real biological reproduction; v3.0's modular-flow / KMS / Bost–Connes structures remain imported background until a finite-model falsifiable bridge is produced.

## Legacy Code

`vid_core.py` (v0.1, September 2026) implements the local dynamics layer of the early framework. It is preserved untouched at the root for historical reference and does **not** reflect the v4.0 formalism. Its d2048 condensation detection uses $\Psi$ as a proxy ($\Psi(n) \propto |\mathrm{d}L/\mathrm{d}n|$), as stated in the v0.1 preprint §5.2.

## Citation

```bibtex
@software{trace_drift_vid_4_0,
  author = {Trace Drift},
  title = {VID 4.0: Provable Closure in Finite Cognitive--Organizational--Lineage Systems},
  year = {2026},
  month = nov,
  note = {Computation and verification source code},
  url = {https://github.com/TraceDrift/virtual-invasion-dynamics}
}
```

Earlier versions: v3.0 [Zenodo 23378651](https://doi.org/10.5281/zenodo.23378651) · v1.2 [Zenodo 22769690](https://doi.org/10.5281/zenodo.22769690) · v0.1 [Zenodo 22699686](https://doi.org/10.5281/zenodo.22699686).

## License

[MIT](LICENSE) — © 2026 Trace Drift (VID Project).

---

*VID 4.0 release package · 28 November 2026 · Verification protocol: exact rational recursion → independent enumeration → structural ablation → Monte Carlo (diagnostic only).*
