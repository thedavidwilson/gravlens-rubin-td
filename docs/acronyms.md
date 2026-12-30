# Acronyms & Glossary

[← Back to Project Overview](../README.md) · [Results](RESULTS.md) · [Approach & Pipeline](APPROACH.md) · [The Science](SCIENCE.md)

---

This page lists the astronomy, survey, instrumentation, statistical, and software acronyms used across this repository, its documentation, and the accompanying research note, sorted alphabetically.

| Acronym | Spelled Out | Brief Description |
| :--- | :--- | :--- |
| **AAS** | American Astronomical Society | Professional astronomy society publishing *ApJ*, *AJ*, and *RNAAS* and setting generative-AI disclosure policies referenced in this repository. |
| **AB** | Absolute Magnitude System (Oke & Gunn) | Flux-calibrated optical and infrared magnitude system anchored to a flat reference spectrum in frequency ($3631\text{ Jy}$ zero point). |
| **ACS / WFC** | Advanced Camera for Surveys / Wide Field Channel | High-resolution optical camera aboard the *Hubble Space Telescope* (`0.05''/pix`), used here for `F814W` PSF-subtracted deflector astrometry and Einstein-ring modeling. |
| **ADC** | Atmospheric Dispersion Corrector | Optical prism assembly on ground-based spectrographs that compensates for wavelength-dependent atmospheric refraction at high airmass. |
| **ADQL** | Astronomical Data Query Language | SQL-like query language used to query Virtual Observatory TAP archives such as the ESA *Gaia* DR4 Archive. |
| **AGN** | Active Galactic Nucleus | Luminous accreting supermassive black hole at the center of a galaxy; variable AGNs (quasars) serve as the background light sources in time-delay lensing. |
| **AJ** | The Astronomical Journal | Peer-reviewed AAS journal for observational and extragalactic astronomy. |
| **AO** | Adaptive Optics | Real-time wavefront correction on ground-based telescopes used to achieve near-diffraction-limited imaging and spectroscopy of compact lenses. |
| **API** | Application Programming Interface | Programmatic web interface used by this pipeline to query ESA *Gaia* TAP, Fink LSST, DESI Legacy Survey DR10, and STScI MAST. |
| **AUC** | Area Under the ROC Curve | Threshold-independent binary classification metric (1.0 = perfect separation). |
| **BFGS** | Broyden–Fletcher–Goldfarb–Shanno Algorithm | Quasi-Newton optimization method used for maximum-likelihood DRW and lens fitting. |
| **BIC** | Bayesian Information Criterion | Likelihood-based model-selection score ($\Delta\mathrm{BIC} = 2\Delta\ln\mathcal{L} - \Delta k \ln N$) used to compare coupled lensed time-delay models against uncoupled nulls and static vs. microlensed models. |
| **BP / RP** | Blue Photometer / Red Photometer | Low-resolution *Gaia* prism spectrophotometers covering blue (`330–680 nm`) and red (`640–1050 nm`) passbands. |
| **CAOM** | Common Archive Observation Model | STScI MAST standardized metadata catalog queried to discover public *HST* and *JWST* imaging across the 35-target watchlist. |
| **CDM** | Cold Dark Matter | Standard cosmological model of dark matter, tested via Hubble-constant and substructure lensing. |
| **CLI** | Command-Line Interface | Terminal interface exposed by `gravlens-rubin` (`typer`) for running screening, GP fitting, HST astrometry, Einstein-ring modeling, $H_0$ inference, and daily Rubin polls. |
| **CMB** | Cosmic Microwave Background | Relic thermal radiation from the early Universe observed by *Planck*, giving the early-Universe benchmark $H_0 = 67.4 \pm 0.5\text{ km s}^{-1}\text{ Mpc}^{-1}$. |
| **COSMOGRAIL** | COSmological MOnitoring of GRAvItational Lenses | Long-term optical monitoring program providing reference time delays (including `DES J0407-5006` and `SDSS J1335+0118`) used to benchmark blind *Gaia* recoveries. |
| **COSMOS** | Cosmic Evolution Survey | Deep equatorial extragalactic field included among the five primary Rubin LSST Deep Drilling Fields. |
| **CSV** | Comma-Separated Values | Plain-text tabular format used for configuration manifests (`configs/*.csv`) and exported astrometry/observing catalogs. |
| **DASCH** | Digital Access to a Sky Century @ Harvard | Digitized archive of Harvard College Observatory photographic glass plates (`DR7`, 1885–1992) queried via `daschlab` for bright ($B < 17$) multi-decade quasar variability checks. |
| **DBSCAN** | Density-Based Spatial Clustering of Applications with Noise | Clustering algorithm used to group nearby lensed-quasar image detections. |
| **DCR** | Differential Chromatic Refraction | Wavelength- and airmass-dependent shift of a source's apparent position toward the zenith, screened in `astrometry.py` so atmospheric shifts are not mistaken for lensed-image flickering. |
| **DDF** | Deep Drilling Field | High-cadence, deep Rubin LSST survey fields (`ECDFS`, `COSMOS`, `ELAIS-S1`, `XMM-LSS`, `EDFS`) targeted in early sweeps. |
| **DECam** | Dark Energy Camera | Wide-field optical imager on the 4-m Blanco telescope at CTIO providing the Southern $griz$ imaging in DESI Legacy Survey DR10. |
| **DES** | Dark Energy Survey | Wide-area Southern optical survey whose footprint overlaps many lenses in this study (e.g., `DES J0407-5006`, `DES J0405-3308`). |
| **DESI** | Dark Energy Spectroscopic Instrument | Spectroscopic survey and companion Legacy Imaging Surveys (`DR10`) used for deflector photometry, red-sequence photo-$z_d$, and $120''$ galaxy-environment counts. |
| **DEV** | de Vaucouleurs Profile | Tractor morphological model ($n = 4$ Sérsic profile) characteristic of massive early-type elliptical lensing galaxies in Legacy DR10. |
| **DPAC** | Data Processing and Analysis Consortium | European scientific consortium responsible for processing and releasing ESA *Gaia* data products, including the DR4 `GravLens` tables. |
| **DR3 / DR4 / DR7 / DR10** | Data Release 3 / 4 / 7 / 10 | Public survey releases used here: *Gaia* DR3 (parallax/proper-motion hygiene), *Gaia* DR4 (`GravLens` multiplets & 5.5-yr epoch photometry), Harvard DASCH DR7 (historical photographic plates), and DESI Legacy Survey DR10. |
| **DRW** | Damped Random Walk | First-order continuous-time stochastic process (Ornstein–Uhlenbeck kernel) modeling intrinsic quasar brightness variations with timescale $\tau_{\mathrm{DRW}}$. |
| **DSS** | Digitized Sky Survey | Digitized photographic sky atlas (POSS-I, POSS-II, and UKST plates) queried via `astroquery.skyview` for bright ($R < 20$, $\theta_{AB} \ge 1.5''$) multi-decade quasar variability checks. |
| **ECDFS** | Extended Chandra Deep Field-South | Southern extragalactic field among the five primary Rubin LSST Deep Drilling Fields. |
| **EDFS** | Euclid Deep Field South | Deep Southern field jointly observed by *Euclid* and Rubin LSST. |
| **EFOSC2** | ESO Faint Object Spectrograph and Camera v2 | Optical imager and spectrograph on the 3.58-m ESO New Technology Telescope at La Silla. |
| **ELAIS** | European Large Area ISO Survey | Deep extragalactic survey field (e.g., ELAIS-S1) in the Rubin Deep Drilling Fields. |
| **ELAIS-S1** | European Large-Area ISO Survey South 1 | Southern extragalactic field among the five primary Rubin LSST Deep Drilling Fields. |
| **EPL** | Elliptical Power-Law | Analytical 3D mass-density profile ($\rho(r) \propto r^{-\gamma'}$) with elliptical projected contours used in `lens_mass.py` and `einstein_ring.py` to model lensing galaxies. |
| **ESA** | European Space Agency | Intergovernmental space organization operating the *Gaia* mission. |
| **ESO** | European Southern Observatory | Organization operating the VLT and NTT facilities in Chile listed in the Southern spectroscopic follow-up package. |
| **EXP** | Exponential Profile | Tractor morphological model ($n = 1$ Sérsic disk profile) used to classify disk galaxies in DESI Legacy DR10. |
| **FITS** | Flexible Image Transport System | Standard astronomical file format for storing 2D telescope images, headers, and WCS metadata from HST and Legacy DR10. |
| **FORS2** | FOcal Reducer/low dispersion Spectrograph 2 | Optical spectrograph on the ESO Very Large Telescope recommended for faint Southern lens confirmations in `docs/OBSERVING_PROPOSAL_TARGETS.md`. |
| **FP** | Forced Photometry | Flux measurements extracted at fixed sky coordinates on every Rubin LSST difference image, retrieved via Fink LSST. |
| **FPR** | False Positive Rate | Fraction of isolated single-quasar control targets that erroneously trigger a lensed time-delay detection. |
| **FWHM** | Full Width at Half Maximum | Angular width of a point-source PSF at half of its peak intensity, measuring image sharpness (seeing or diffraction limit). |
| **GLS** | Generalized Least Squares | Analytical linear regression under a correlated Gaussian-process covariance matrix, used inside REML to marginalize per-image offsets and linear drifts. |
| **GMOS-S** | Gemini Multi-Object Spectrograph–South | Optical spectrograph on the 8.1-m Gemini South telescope on Cerro Pachón, recommended for Southern spectroscopic follow-up. |
| **GP** | Gaussian Process | Probabilistic time-series framework (`tinygp` + `JAX`) used to model correlated intrinsic quasar variability and smooth differential microlensing across irregular epochs. |
| **GraL** | *Gaia* Gravitational Lenses | Collaboration discovering and characterizing lensed quasars from *Gaia* multiplets (e.g., `GraL J0045-3937`, `GraL J2103-0850`). |
| **H0LiCOW** | $H_0$ Lenses in COSMOGRAIL's Wellspring | Strong-lensing cosmography collaboration that pioneered weighted galaxy-count external convergence ($\kappa_{\mathrm{ext}}$) calibration. |
| **HAPCut** | Hubble Advanced Products Cutout | STScI MAST web service returning drizzled *HST* science FITS cutouts centered on target sky coordinates. |
| **HDU** | Header Data Unit | Individual header-and-array block inside a FITS file. |
| **HESIOD** | *Gaia* GravLens Classifier | Machine-learning multiplet classifier in *Gaia* DR4 (`hesiod_score_mean`) scoring candidate gravitational lenses; Sweep #7 retains unscored (`NaN`) compact pairs. |
| **HST** | *Hubble Space Telescope* | Space observatory providing archival `ACS/WFC F814W` and `WFC3/IR F160W` cutouts for sub-0.05'' deflector astrometry, morphology, and Einstein-ring modeling. |
| **ICRS** | International Celestial Reference System | Standard equatorial celestial coordinate frame (RA, Dec) realized by *Gaia* astrometry. |
| **IMACS** | Inamori-Magellan Areal Camera and Spectrograph | Wide-field optical spectrograph on the 6.5-m Magellan Baade telescope at Las Campanas. |
| **IQR** | Interquartile Range | Robust spread statistic between the 25th and 75th percentiles. |
| **IR** | Infrared | Electromagnetic wavelengths longer than optical red light, where dust-obscured quasar tori and red early-type lens galaxies shine brightly. |
| **JAX** | Just After Execution (Google JAX) | Python library for compiled, automatically differentiable numerical computing powering the `tinygp` GP engine. |
| **JWST** | *James Webb Space Telescope* | Infrared space observatory checked alongside *HST* in the all-35 MAST archival coverage sweep. |
| **L-BFGS-B** | Limited-memory Broyden–Fletcher–Goldfarb–Shanno with Box constraints | Quasi-Newton gradient-based optimizer used with exact JAX gradients to polish GP time delays and hyperparameters. |
| **LDSS3** | Low Dispersion Survey Spectrograph 3 | Optical spectrograph on the 6.5-m Magellan Clay telescope listed for bright Southern follow-up targets. |
| **LLM** | Large Language Model | Generative AI model used strictly for optional cutout triage (`gemini-embedding-2`, `gemini-decision-1`) and routine digest prose via `model_router.py`—never for physical inference. |
| **LMC** | Large Magellanic Cloud | Nearby dwarf irregular galaxy used as a crowded-field or southern sky reference. |
| **LOLO** | Leave-One-Lens-Out Cross-Validation | Out-of-sample validation holding out one gravitational lens system per fold. |
| **LRG** | Luminous Red Galaxy | Massive passive early-type galaxy tracing the red sequence, used to calibrate photometric deflector redshifts (`lens_photoz.py`). |
| **LSS** | Large-Scale Structure | Cosmological matter distribution along the line of sight contributing external convergence. |
| **LSST** | Legacy Survey of Space and Time | Ten-year wide-field Southern-sky time-domain survey conducted by the Vera C. Rubin Observatory. |
| **LTAO** | Laser Tomography Adaptive Optics | Multi-laser adaptive optics mode (e.g., VLT MUSE NFM) enabling diffraction-limited integral-field spectroscopy of compact lenses. |
| **MAD** | Median Absolute Deviation | Robust dispersion estimator (`1.4826 × MAD` for Gaussian noise) used for single-epoch glitch clipping and sky-background RMS estimation. |
| **MAST** | Mikulski Archive for Space Telescopes | NASA/STScI public archive hosting *HST* and *JWST* cutouts and observation metadata. |
| **MC** | Monte Carlo | Stochastic sampling method used to propagate lens-model and time-delay uncertainties. |
| **MIN / SAD** | Minimum / Saddle Point | Stationary-point parities of the Fermat arrival-time surface: outer minima (`det A > 0`) arrive first, while inner saddle points (`det A < 0`) arrive later. |
| **MJD** | Modified Julian Date | Continuous day count ($\mathrm{JD} - 2400000.5$) used as the common time axis across *Gaia* DR4 and Rubin LSST light curves. |
| **MNRAS** | Monthly Notices of the Royal Astronomical Society | Peer-reviewed astronomy journal published for the Royal Astronomical Society. |
| **MSD** | Mass-Sheet Degeneracy | Fundamental strong-lensing invariance where rescaling the lens mass profile and adding a uniform mass sheet $\kappa_{\mathrm{ext}}$ leaves image positions unchanged while scaling $H_0 \propto (1 - \kappa_{\mathrm{ext}})$. |
| **MUSE** | Multi Unit Spectroscopic Explorer | Integral-field spectrograph on the ESO VLT suited for spatially resolving sub-arcsecond lensed images and faint deflectors simultaneously. |
| **NE** | Northeast | Compass direction on the sky (positive declination, positive right ascension). |
| **NFM** | Narrow-Field Mode | High-angular-resolution adaptive-optics mode (e.g., VLT MUSE-NFM). |
| **NGC / SGC** | North Galactic Cap / South Galactic Cap | High-Galactic-latitude sky regions ($|b| \ge 30^\circ$) queried for low-extinction extragalactic lenses and matched DR10 control sightlines. |
| **NIQ** | Nearly Identical Quasar | Close pair of quasars with nearly identical spectra that may be either a physical binary quasar or a gravitational lens lacking a detected deflector. |
| **NIR** | Near-Infrared | Wavelengths around `0.8–2.5 µm` (e.g., *HST* `WFC3/IR F160W`) where high-redshift lensing galaxies stand out against blue quasar images. |
| **NTT** | New Technology Telescope | 3.58-m ESO telescope at La Silla Observatory equipped with EFOSC2. |
| **NW** | Northwest | Compass direction on the sky (positive declination, negative right ascension). |
| **OJAp** | *The Open Journal of Astrophysics* | Peer-reviewed diamond open-access astrophysics journal whose AI-transparency guidelines are followed in this repository. |
| **PA** | Position Angle | Orientation angle of a galaxy major axis, image-separation vector, or external shear axis, measured in degrees East of North (`[0°, 180°)`). |
| **PASJ** | Publications of the Astronomical Society of Japan | Peer-reviewed Japanese astronomy journal. |
| **PDF** | Probability Density Function | Normalized posterior distribution over $H_0$ or $\mu_{\gamma'}$ (also Portable Document Format for `paper/main.pdf`). |
| **PI** | Principal Investigator | Lead scientist on an observing proposal or telescope program. |
| **PID** | Program Identifier | Numerical observing-proposal ID identifying an archival *HST* program (e.g., Snapshot Program `17308`, `17455`). |
| **PIT** | Probability Integral Transform | Calibration diagnostic testing whether posterior quantiles are uniformly distributed. |
| **PM** | Proper Motion | Apparent angular motion of a foreground star across the sky, used in *Gaia* DR3 screening to reject Milky Way stellar contaminants. |
| **POSS** | Palomar Observatory Sky Survey (POSS-I / POSS-II) | Photographic Schmidt-telescope sky surveys (1949–1958 and 1985–2002) used via DSS in `plate_variability.py` for multi-decade AGN brightness checks. |
| **PS** | Point Source / Pan-STARRS | Unresolved quasar image component or Pan-STARRS survey reference. |
| **PSF** | Point Spread Function | Two-dimensional image response of a telescope to an unresolved point source, modeled with Moffat profiles to subtract quasar images and reveal lens galaxies. |
| **Q3C** | Quad Tree Cube | PostgreSQL spatial indexing scheme for fast astronomical cone searches. |
| **QSO** | Quasi-Stellar Object | Luminous, point-like active galactic nucleus (quasar) serving as the multiply imaged background source. |
| **QSOC** | Quasar Classifier | *Gaia* DPAC spectroscopic module providing quasar redshift estimates (`z_qsoc`) from BP/RP spectra. |
| **QUELLS** | Quasar Echoes from Lensing in Light Curves | Unresolved light-curve echo-search framework contrasted with this space-resolved *Gaia*-anchored approach. |
| **RA** | Right Ascension | Celestial longitude coordinate in the equatorial ICRS frame (degrees). |
| **REML** | Restricted Maximum Likelihood | Marginal likelihood incorporating the Laplace determinant $-\frac{1}{2}\ln|\Phi^T K^{-1}\Phi|$ to prevent variance bias when profiling out linear nuisance parameters. |
| **REST** | Representational State Transfer | Stateless HTTP API architecture used by alert brokers and archive endpoints. |
| **REX** | Round Exponential Galaxy | Legacy Survey Tractor model for marginally resolved circular galaxies. |
| **RMS** | Root Mean Square | Standard scatter metric used to report image-plane astrometric residuals in milliarcseconds (`mas`). |
| **ROC** | Receiver Operating Characteristic | True-positive vs. false-positive diagnostic curve across score thresholds. |
| **RUWE** | Renormalised Unit Weight Error | *Gaia* astrometric goodness-of-fit statistic; values $> 1.4$ often indicate unresolved multiplicity or extended structure. |
| **SADDLE** | Saddle-Point Lensed Image | Secondary lensed quasar image located at a saddle point of the Fermat arrival-time surface. |
| **SDSS** | Sloan Digital Sky Survey | Wide-field optical imaging and spectroscopic survey that discovered several benchmark lenses in this sample (e.g., `SDSS J1335+0118`, `SDSS J0924+0219`). |
| **SE** | Southeast | Compass direction on the sky (negative declination, positive right ascension). |
| **SER** | Sérsic Profile | General galaxy surface-brightness profile parameterized by index $n$, used in Legacy DR10 Tractor catalogs and host-galaxy Einstein-ring models. |
| **SGP** | South Galactic Pole | High-latitude Southern extragalactic sky region covered in the Rubin WFD sweeps. |
| **SH0ES** | Supernovae and $H_0$ for the Equation of State | Local Cepheid-calibrated Type Ia supernova distance-ladder measurement yielding $H_0 = 73.04 \pm 1.04\text{ km s}^{-1}\text{ Mpc}^{-1}$ (Riess et al. 2022). |
| **SIE** | Singular Isothermal Ellipsoid | Elliptical $\gamma' = 2.0$ ($\rho \propto r^{-2}$) mass model (Kormann et al. 1994) used as the isothermal special case of EPL. |
| **SIS** | Singular Isothermal Sphere | Circular $\gamma' = 2.0$ halo model used in Faber–Jackson scaling to estimate neighbor-galaxy contributions to $\kappa_{\mathrm{ext}}$. |
| **SLACS** | Sloan Lens ACS Survey | Landmark *HST* strong-lens survey providing the empirical population prior on galaxy density slopes ($\mu_{\gamma'} \sim \mathcal{N}(2.02, 0.06^2)$). |
| **SMC** | Small Magellanic Cloud | Nearby dwarf irregular satellite galaxy of the Milky Way. |
| **SNR** | Signal-to-Noise Ratio | Ratio of measured signal to total uncertainty (including correlated empty-aperture noise, shot noise, and PSF-residual floor in calibrated HST photometry). |
| **SOAR** | Southern Astrophysical Research Telescope | 4.1-m optical telescope on Cerro Pachón (Goodman spectrograph) suited for bright Southern candidate follow-up. |
| **SQL** | Structured Query Language | Standard relational database query language used for BigQuery cross-matching (`export-bq-sql`). |
| **SQLS** | SDSS Quasar Lens Search | Systematic strong-lens survey within SDSS (`SDSS J1332+0347`, `SDSS J1335+0118`). |
| **STRIDES** | STRong-lensing Insights into Dark Energy Survey | Collaboration discovering and modeling lensed quasars in the Dark Energy Survey footprint. |
| **STScI** | Space Telescope Science Institute | Operations center for *HST* and *JWST* hosting the MAST archive. |
| **SW** | Southwest | Compass direction on the sky (negative declination, negative right ascension). |
| **TAP** | Table Access Protocol | Virtual Observatory web protocol used to execute remote ADQL queries against the ESA *Gaia* Archive. |
| **TCB** | Barycentric Coordinate Time | Relativistic time coordinate used by *Gaia* DR4 epoch photometry (`epoch + 55197.0 = MJD`). |
| **TDCOSMO** | Time-Delay COSMOgraphy | International collaboration developing hierarchical Bayesian strong-lensing $H_0$ inference (Birrer et al. 2020) followed in `cosmology.py`. |
| **TPR** | True-Positive Rate | Fraction of real strongly lensed quasars correctly recovered above threshold. |
| **UKST** | United Kingdom Schmidt Telescope | Southern-hemisphere Schmidt telescope at Siding Spring Observatory whose photographic plates form the Southern DSS/SERC archive checked in `plate_variability.py`. |
| **UTC** | Coordinated Universal Time | Standard civil time reference used to timestamp daily `watch-rubin` digests. |
| **UV** | Ultraviolet | Short-wavelength optical/UV band sensitive to quasar accretion-disk continuum. |
| **VLT** | Very Large Telescope | Four 8.2-m ESO telescopes at Paranal Observatory (FORS2, MUSE) recommended for faint Southern follow-up dossiers. |
| **WCS** | World Coordinate System | FITS header mapping between pixel coordinates $(x, y)$ and celestial coordinates $(\mathrm{RA}, \mathrm{Dec})$. |
| **WFC3 / IR** | Wide Field Camera 3 / Infrared Channel | Near-infrared camera aboard *HST* (`F160W`, `~0.13''/pix`), used to detect red high-redshift deflectors (`PS J2244-0550`, `2M1134-2103`, `DES J0407-5006`). |
| **WFD** | Wide-Fast-Deep | Primary 18,000 deg² Southern-sky survey mode of Rubin LSST. |
| **WG** | Working Group | Collaborative science working group (e.g., LSST DESC Strong Lensing WG). |
| **WISE** | Wide-field Infrared Survey Explorer | All-sky mid-infrared space telescope (`W1`, `W2` bands in `unWISE`) used to identify hot-dust AGN emission via $(W1 - W2)_{\mathrm{Vega}} \ge 0.5\text{ mag}$. |
| **XMM** | XMM-Newton (X-ray Multi-Mirror Mission) | ESA X-ray observatory whose deep fields (e.g., XMM-LSS) overlap Rubin DDFs. |
| **XMM-LSS** | XMM-Newton Large-Scale Structure | Deep extragalactic field among the five primary Rubin LSST Deep Drilling Fields. |
| **ZTF** | Zwicky Transient Facility | Northern optical time-domain survey referenced alongside *Gaia* and Rubin LSST for multi-survey light-curve baselines. |
