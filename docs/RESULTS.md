# Results & Experiment Log

This document tracks reproducible pipeline runs, validation benchmarks, control-sample calibrations, and newly confirmed strongly lensed quasar candidates from **Gaia DR4 `GravLens` × Vera C. Rubin Observatory Alerts**.

---

## 1. End-to-End Pipeline Verification (Synthetic Benchmark)

* **Run Date:** 2026-12-04
* **Command:** `uv run gravlens-rubin smoke-test --live-gemini`
* **Configuration:** [configs/pipeline.yaml](../configs/pipeline.yaml) (`jax 0.12.1`, `tinygp 0.3.1`, `google-genai 3.7.0`)

| Diagnostic Stage | Injected / Ground Truth | Measured Result | Status |
| :--- | :--- | :--- | :--- |
| Astrometric Centroid Alignment | $\theta_{AB} = 1.35''$, $\mathrm{PA} = 39.0^\circ$, 45% comp B | Elongation $= 17.71$, `frac_B = 0.50`, `aligned = True` | Pass |
| Cerro Pachón DCR Geometry | $g, r, i$ transit windows | Mean airmass $X \in [1.11, 1.16]$ across 30 epochs | Pass |
| JAX `tinygp` Resolved DRW Fit | $\Delta t = 35.0\text{ d}$ ($g, r, i$, linear microlensing) | $\Delta t = 35.07 \pm 0.21\text{ d}$ ($\Delta\mathrm{BIC} = 93.6$) | Pass |
| JAX `tinygp` Blended Echo Fit | $\Delta t = 35.0\text{ d}$ (Gaia $f_B/f_A = 0.65$) | $\Delta t = 36.30 \pm 0.51\text{ d}$ ($\Delta\mathrm{BIC} = 2.6$) | Pass |
| `gemini-embedding-2` (live) | 768-d composite triplet vectors | L2-normalized 768-d vectors (`cos_sim = 0.912`) | Pass |
| `gemini-decision-1` (live, `v1beta`) | Off-center B flicker vs. A dipole artifact | `ACCEPT_HIGH_PRIORITY` (`off_center_lensed_flicker`) vs. `REJECT_ARTIFACT` (`dipole_astrometric_residual`) | Pass |

---

## 2. Gaia DR4 Gold-Standard Benchmark Recovery (27 Time-Delay Lenses)

*Pending first live `fetch-gaia` + `match-rubin` sweep.*

| `lens_source_id` | Name | Gaia $\Delta t$ (d) | Rubin+JAX $\Delta t$ (d) | $\Delta\mathrm{BIC}$ | Stamp Disposition | Notes |
| :--- | :--- | :---: | :---: | :---: | :--- | :--- |
| *TBD* | | | | | | |

---

## 3. Observed Unlensed Quasar Control Calibration

*Pending calibration sweep on matched `n_components = 1` Gaia DR4 quasars (per `arXiv:2611.38153v1`).*

* Target false-positive rate (FPR): `< 1%`
* Empirical $\Delta\mathrm{BIC}$ threshold at 1% FPR: *TBD*

---

## 4. High-Priority New Candidate Discoveries

*Pending live sweep and `gemini-decision-1` + human vetting.*

| `lens_source_id` | RA, Dec (deg) | $\theta_{AB}$ ($''$) | $G_A / G_B$ | $\Delta t_{\text{JAX}}$ (d) | $\Delta\mathrm{BIC}$ | Axis Elong. | `gemini-decision-1` Class |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| *TBD* | | | | | | | |
