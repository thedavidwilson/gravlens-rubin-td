# Southern-Hemisphere Spectroscopic Follow-Up Observing Package (13 Dossiers)

This observing package provides proposal-ready coordinates, exact slit position angles ($\mathrm{PA}_{AB}$, degrees East of North), Southern-hemisphere visibility windows (for Paranal, Las Campanas, and Cerro Pachón at $\text{lat} \approx -30^\circ$), predicted broad emission-line wavelengths, and on-source exposure-time estimates for all `13` Southern strong-lens candidates from [docs/FOLLOWUP_DOSSIERS.md](FOLLOWUP_DOSSIERS.md).

Machine-readable target table (ready for Gemini PIT, ESO p1, Magellan, or SOAR upload): [`configs/observing_proposal_targets.csv`](../configs/observing_proposal_targets.csv).

---

## 1. Program Summary & Total Time Request

* **Active Spectroscopic Targets:** `12` Southern candidates (`1` Hubble-confirmed flagship lens, `3` sub-arcsecond 8 m targets, `7` wide 4 m-class targets, `1` chromatic caution test), plus `1` demoted ELAIS-S1 DDF projection (`#7`) held pending deep stack inspection.
* **Total On-Source Exposure Time:** **`6.00 hours`** (`~8.1 hours` total clock time including `35%` acquisition, slit-alignment, and calibration overhead), cleanly split into two Southern observing blocks:
  * **Block A (Nov–Feb, $\text{RA} = 05\text{h}\text{–}06\text{h}$):** `4` targets (`#11`, `#9`, `#12`, `#10`) — **`1.92 hr`** on-source (`~2.6 hr` total). Led by Hubble-confirmed `Dossier #11 (J0557-2959)` at zenith ($\sec z_{\min} = 1.00$).
  * **Block B (Jul–Nov, $\text{RA} = 20\text{h}\text{–}00\text{h}$):** `8` targets (`#5`, `#3`, `#1`, `#6`, `#13`, `#4`, `#8`, `#2`) — **`4.08 hr`** on-source (`~5.5 hr` total), including `7` live Rubin LSST alert systems (`#1`, `#2`, `#3`, `#4`, `#5`, `#6`, `#13`).

---

## 2. Priority 0 Flagship Target (Hubble-Confirmed Strong Lens)

| Dossier | Target (`Gaia DR4 ID`) | RA / Dec (J2000) | $\theta_{AB}$ | Slit PA | $G_A / G_B$ | $z_{\mathrm{qsoc}}$ | Min Airmass | Window | Instrument & Seeing | On-Source |
|---|---|---|---:|---:|---|---:|---:|---|---|---:|
| **#11** | `DR4Gaia055735.500-295936.06` (`2903331715240526592`) | `05:57:35.50` `-29:59:35.9` | `0.80''` | **`174.4°`** | `19.46 / 20.66` | `1.661` | `1.00` | **Nov–Feb** | VLT `FORS2` or Gemini-S `GMOS-S` (`≤0.65''`) | `1800 s` |

* **Why Priority 0:** Public *HST* `ACS/WFC F814W` imaging (PID `17308`) directly confirms the central lensing galaxy at `+230.8σ` (`r_A = 0.495''`, `r_B = 0.300''`, `F814W_AB = 22.66`), independently verifying the arrival-time sign of our blind `+82.2 ± 4.6 d` ($\Delta\mathrm{BIC} = +19.1$) *Gaia* DR4 time delay.
* **Key Spectral Features:** Confirm identical quasar broad lines across `A` and `B` (**C IV** `4122 Å`, **C III]** `5080 Å`, **Mg II** `7450 Å`) and measure the deflector redshift ($z_d \approx 0.93 \pm 0.15$ via Ca H&K / $4000\,\text{\AA}$ break near `7600–8000 Å` or [O II] `3727 Å` near `7200 Å`) to unlock immediate time-delay cosmography.

---

## 3. Priority 1A: Sub-Arcsecond 8 m / AO Targets (`0.41''–0.86''`)

| Dossier | Target (`Gaia DR4 ID`) | RA / Dec (J2000) | $\theta_{AB}$ | Slit PA | $G_A / G_B$ | $z$ | Min Airmass | Window | Instrument & Seeing | On-Source |
|---|---|---|---:|---:|---|---:|---:|---|---|---:|
| **#9** | `DR4Gaia061751.426-323313.81` (`2892680887835804416`) | `06:17:51.39` `-32:33:13.8` | `0.46''` | **`89.1°`** | `18.06 / 18.58` | `2.941` | `1.00` | **Nov–Feb** | VLT `MUSE`-NFM or Magellan `IMACS` (`≤0.50''`) | `900 s` |
| **#12** | `DR4Gaia050510.373-262341.92` (`2958933541517614336`) | `05:05:10.37` `-26:23:41.7` | `0.41''` | **`161.7°`** | `19.23 / 19.98` | — | `1.00` | **Nov–Feb** | VLT `MUSE`-NFM LTAO (`≤0.45''`) | `1800 s` |
| **#5** | `DR4Gaia211330.323-225259.06` (`6804647632016468352`) | `21:13:30.31` `-22:52:59.1` | `0.86''` | **`241.2°`** | `19.00 / 20.63` | — | `1.01` | **Jul–Oct** | Gemini-S `GMOS-S` or VLT `FORS2` (`≤0.70''`) | `1800 s` |

* **Key Features:** Dossier `#9` is our brightest sub-arcsecond target (`Lyα 4791 Å`, `C IV 6105 Å`); `#12` is an unscored (`HESIOD = NaN`) `0.41''` pair with `+17.7σ` DR10 red residual and coupled *Gaia* variability; `#5` carries the strongest WISE AGN dust excess in the sample (`W1 - W2 = +1.42 mag`) and `3` live Rubin LSST alerts.

---

## 4. Priority 1B: Wide 4 m-Class Long-Slit Targets (`1.40''–3.64''`, Standard Seeing)

All seven targets below are cleanly resolved in `0.9''–1.0''` seeing with `SOAR/Goodman`, `NTT/EFOSC2`, `Magellan/LDSS3`, or `Gemini-S/GMOS-S`:

| Dossier | Target (`Gaia DR4 ID`) | RA / Dec (J2000) | $\theta$ | Slit PA | $G_A / G_B$ | $z$ | Rubin Alerts | Window | On-Source | Target Lines |
|---|---|---|---:|---:|---|---:|---:|---|---:|---|
| **#3** | `DR4Gaia205654.758-142725.22` (`6886790569474006144`) | `20:56:54.76` `-14:27:26.0` | `1.64''` | **`173.3°`** | `18.33 / 18.55` | — | `1` | **Jul–Oct** | `900 s` | Optical `3800–9000 Å` search |
| **#1** | `DR4Gaia210231.676-211944.60` (`6808927760200769792`) | `21:02:31.63` `-21:19:45.3` | `2.11''` | **`221.7°`** | `20.45 / 20.63` | `1.482` | `6` | **Jul–Oct** | `2400 s` | C IV `3845`, C III] `4737`, Mg II `6947 Å` |
| **#6** | `DR4Gaia223151.251-031646.56` (`2628119591123584000`) | `22:31:51.22` `-03:16:46.6` | `1.40''` | **`268.1°`** | `19.77 / 20.58` | `3.199` | `7` | **Aug–Nov** | `2400 s` | Lyα `5105`, C IV `6505`, C III] `8015 Å` |
| **#13** | `DR4Gaia235612.354-053445.41` (`2446055068450086400`) | `23:56:12.34` `-05:34:46.0` | `1.78''` | **`19.2°`** | `20.00 / 20.63` | `1.508` | `6` | **Aug–Nov** | `2400 s` | C IV `3885`, C III] `4787`, Mg II `7020 Å` |
| **#4** | `DR4Gaia203520.746-123039.72` (`6900033534198022912`) | `20:35:20.69` `-12:30:39.1` | `2.14''` | **`310.5°`** | `19.94 / 20.08` | — | `1` | **Jul–Oct** | `1800 s` | Optical `3800–9000 Å` search |
| **#8** | `DR4Gaia001525.985+002328.65` (`2545591038614730880`) | `00:15:26.09` `+00:23:27.4` | `2.55''` | **`122.9°`** | `19.52 / 19.66` | `1.749` | `0` | **Sep–Dec** | `1800 s` | C IV `4258`, C III] `5247`, Mg II `7694 Å` + `SER` lens |
| **#10** | `DR4Gaia050826.163+004051.05` (`3227901534807384576`) | `05:08:26.24` `+00:40:52.7` | `3.64''` | **`41.5°`** | `20.37 / 21.12` | `0.783` | `0` | **Nov–Feb** | `2400 s` | Mg II `4991`, Hβ `8668 Å` + `DEV` lens |

---

## 5. Priority 2 Caution & Hold Targets

| Dossier | Target (`Gaia DR4 ID`) | $\theta_{AB}$ | Slit PA | $G_A / G_B$ | Window | Disposition & Observing Note |
|---|---|---:|---:|---|---|---|
| **#2** | `DR4Gaia210419.549-211950.66` (`6808273001025663488`) | `1.41''` | `143.7°` | `19.38 / 19.80` | **Jul–Oct** | **P2 Caution (`1200 s` on 4 m):** Strongly chromatic ($\Delta(g-z) = 1.96$); test heavily reddened counter-image vs. projected M-dwarf companion. |
| **#7** | `DR4Gaia004422.166-444835.14` (`4979532551238571136`) | `2.07''` | `144.2°` | `20.78 / 21.06` | **Sep–Dec** | **Hold (Demoted):** DR10 resolves `REX` QSO + bright `SER` galaxy projection inside ELAIS-S1 DDF; hold spectroscopy unless deep Euclid/Rubin stacks reveal a counter-image. |

---

## 6. Instrument Setup Guidelines

* **Slit Alignment & Atmospheric Dispersion:** Align the long slit directly along the listed `slit_pa_deg_eon` (which captures both lensed images and the intervening deflector simultaneously) while keeping airmass `< 1.35` (or using an atmospheric dispersion corrector, ADC, on `FORS2`/`GMOS-S`/`IMACS`) to avoid chromatic slit losses between blue quasar `A` and red deflector `G`.
* **Wavelength Coverage & Resolution:** Use a wide-coverage low/medium-resolution grating (`R ~ 600–1200`, `3800–9200 Å`, e.g. `GMOS-S` `R400` / `FORS2` `300V+300I` / `Goodman` `400 l/mm`) so both UV broad quasar lines (`Lyα` / `C IV` / `C III]` / `Mg II`) and the red-shifted $4000\,\text{\AA}$ break / Ca H&K absorption of the foreground lensing galaxy are captured in one setup.
* **Observing Chart:** Run `outputs/observing_package/southern_dossiers_observing_chart.png` for the Southern sky distribution and facility-regime plot.

---

## Related Documentation

* [Project Overview (README)](../README.md)
* [Detailed Candidate Dossiers (#1–#13)](FOLLOWUP_DOSSIERS.md)
* [Complete Experimental Results (Sections 1–13)](RESULTS.md)
* [Machine-Readable Observing Target CSV](../configs/observing_proposal_targets.csv)
