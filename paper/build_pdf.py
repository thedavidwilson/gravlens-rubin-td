"""Render paper/main.tex + paper/references.bib into a publication-grade PDF (paper/main.pdf)."""

from __future__ import annotations

import subprocess
from pathlib import Path

PAPER_DIR = Path(__file__).resolve().parent
HTML_OUT = PAPER_DIR / "main_print.html"
PDF_OUT = PAPER_DIR / "main.pdf"

HTML_DOC = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Blind Strong-Lens Time Delays, New Southern Candidates, and Hierarchical H0 Cosmography</title>
<style>
  @page {
    size: letter;
    margin: 0.72in 0.70in 0.75in 0.70in;
  }
  body {
    font-family: "Georgia", "Times New Roman", serif;
    font-size: 9.6pt;
    line-height: 1.42;
    color: #161616;
    margin: 0;
  }
  header {
    text-align: center;
    margin-bottom: 14pt;
    border-bottom: 1px solid #d0d7de;
    padding-bottom: 10pt;
  }
  h1.title {
    font-size: 14.5pt;
    line-height: 1.24;
    margin: 0 0 6pt 0;
    font-weight: 700;
  }
  .author {
    font-size: 10.2pt;
    margin: 0 0 2pt 0;
  }
  .meta {
    font-size: 8.6pt;
    color: #4a5568;
    margin: 0;
  }
  .abstract {
    background: #f8fafc;
    border-left: 2.5pt solid #1d3557;
    padding: 8pt 11pt;
    margin: 0 0 14pt 0;
    font-size: 8.9pt;
    line-height: 1.38;
  }
  .abstract strong.label {
    font-family: "Segoe UI", Arial, sans-serif;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    font-size: 8.2pt;
    color: #1d3557;
  }
  .columns {
    column-count: 2;
    column-gap: 18pt;
  }
  h2 {
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 10.6pt;
    font-weight: 700;
    color: #1d3557;
    margin: 12pt 0 4pt 0;
    break-after: avoid;
  }
  h3 {
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 9.4pt;
    font-weight: 600;
    color: #2b4c7e;
    margin: 8pt 0 3pt 0;
    break-after: avoid;
  }
  p {
    margin: 0 0 6.5pt 0;
    text-align: justify;
    hyphens: auto;
  }
  .eq {
    text-align: center;
    font-style: italic;
    margin: 7pt 0;
    font-size: 9.6pt;
    break-inside: avoid;
  }
  code {
    font-family: "Consolas", "Courier New", monospace;
    font-size: 8.4pt;
    background: #f1f5f9;
    padding: 0.5pt 2.5pt;
    border-radius: 2pt;
  }
  figure {
    margin: 9pt 0;
    break-inside: avoid;
    text-align: center;
  }
  figure.fullwidth {
    column-span: all;
    margin: 10pt 0 12pt 0;
  }
  figure.fullwidth img {
    width: 100%;
    max-width: 100%;
    height: auto;
    border: 0.5pt solid #e2e8f0;
  }
  figure img {
    max-width: 100%;
    height: auto;
    border: 0.5pt solid #e2e8f0;
  }
  figcaption {
    font-size: 8.2pt;
    line-height: 1.32;
    color: #334155;
    text-align: left;
    margin-top: 4pt;
  }
  .table-wrap {
    column-span: all;
    margin: 10pt 0 12pt 0;
    break-inside: avoid;
  }
  .table-caption {
    font-size: 8.6pt;
    font-weight: 600;
    margin-bottom: 4pt;
    color: #1e293b;
  }
  table {
    width: 100%;
    border-collapse: collapse;
    font-size: 8.0pt;
    line-height: 1.28;
  }
  th, td {
    padding: 3.5pt 4.5pt;
    border-bottom: 0.5pt solid #cbd5e1;
    text-align: left;
  }
  th {
    background: #f1f5f9;
    font-family: "Segoe UI", Arial, sans-serif;
    font-weight: 700;
    border-top: 1.2pt solid #1d3557;
    border-bottom: 1.0pt solid #1d3557;
  }
  td.num, th.num { text-align: right; }
  .refs {
    font-size: 8.1pt;
    line-height: 1.32;
  }
  .refs p {
    margin: 0 0 3.5pt 14pt;
    text-indent: -14pt;
    text-align: left;
  }
  a { color: #1d4ed8; text-decoration: none; }
</style>
</head>
<body>
<header>
  <h1 class="title">Blind Strong-Lens Time Delays, New Southern Candidates, and Hierarchical <i>H</i><sub>0</sub> Cosmography from Public Gaia DR4, Rubin LSST, DESI Legacy DR10, and HST Data</h1>
  <p class="author">David Wilson</p>
  <p class="meta">Research Note &bull; December 2026 &bull; Code &amp; Catalogs: <a href="https://github.com/thedavidwilson/gravlens-rubin-td">github.com/thedavidwilson/gravlens-rubin-td</a></p>
</header>

<div class="abstract">
  <strong class="label">Abstract.</strong>
  We present an end-to-end strong-lensing discovery, time-delay measurement, and hierarchical cosmography pipeline built strictly from public survey archives: ESA <i>Gaia</i> Data Release 4 (<code>GravLens</code>), Vera C. Rubin Observatory live alerts via Fink LSST, DESI Legacy Survey DR10 imaging, and archival <i>Hubble Space Telescope</i> (HST) cutouts. Across seven targeted Southern-sky sweeps (&delta; &le; +5&deg;), zero-parallax and zero-proper-motion screening combined with Legacy DR10 Tractor and <code>unWISE</code> forced photometry achieves 98.2% extragalactic purity on compact doubles (0.40'' &le; &theta;<sub>AB</sub> &le; 2.50''). Using a magnitude-space Restricted Maximum Likelihood (REML) JAX (<code>tinygp</code>) multi-band Damped Random Walk (DRW) Gaussian process with a strictly nested additive Mat&eacute;rn-5/2 differential microlensing kernel and local profile-likelihood delay uncertainties, we recover 22 published Southern strongly lensed quasars blindly. From <i>Gaia</i> DR4 epoch photometry, we report first-ever cosmological time delays for five confirmed lenses&mdash;J0504&minus;2446 (&Delta;<i>t</i><sub>AB</sub> = &minus;40.8 &plusmn; 2.0 d, &Delta;BIC = +42.9), PS J2244&minus;0550 (+36.2 &plusmn; 9.0 d, +27.3), GraL J0045&minus;3937 (+34.6 &plusmn; 5.0 d, +25.3), J0209&minus;3841 (+47.2 &plusmn; 23.0 d, +21.8), and J1206&minus;2543 (+95.9 &plusmn; 19.0 d, +12.2)&mdash;plus a tentative sparse-epoch delay on Benchmark #42 (&minus;32.0 &plusmn; 5.1 d, <i>N</i><sub>B</sub> = 11). We also catalog 13 Southern candidates for spectroscopic follow-up, led by DR4Gaia055735.500&minus;295936.06 (Dossier #11; &theta;<sub>AB</sub> = 0.80'', <i>z</i><sub>qsoc</sub> = 1.661, tentative &Delta;<i>t</i><sub>AB</sub> = +79.5 &plusmn; 18.0 d from <i>N</i><sub>B</sub> = 22 transits), which we confirm as a strong lens via Gaia-anchored HST ACS/WFC F814W PSF subtraction (calibrated aperture SNR = +28.1, <i>r</i><sub>A</sub> = 0.495'', <i>r</i><sub>B</sub> = 0.300''). For the quadruple lens 2M1134&minus;2103, a simultaneous four-image GP fit yields &Delta;BIC = +83.1 with &Delta;<i>t</i><sub>AC</sub> = &minus;3.8 &plusmn; 2.6 d, &Delta;<i>t</i><sub>AB</sub> = +19.0 &plusmn; 3.1 d, and &Delta;<i>t</i><sub>AD</sub> = +43.6 &plusmn; 3.1 d (propagating the full 3&times;3 delay covariance, &rho;<sub>AB,AD</sub> = +0.74). Calibrating external convergence &kappa;<sub>ext</sub> across 34 sightlines (21,543 DR10 Tractor sources, <i>z</i><sub>AB</sub> &isin; [12, 21.5]) against Millennium Simulation benchmarks and applying an objective |&Delta;<i>t</i>|/&sigma;<sub>&Delta;t</sub> &ge; 3.0 quality gate yields a two-tier hierarchical constraint under a SLACS slope prior: <i>H</i><sub>0</sub> = 37.6<sup>+7.1</sup><sub>&minus;6.2</sub> km s<sup>&minus;1</sup> Mpc<sup>&minus;1</sup> (&mu;<sub>&gamma;'</sub> = 2.02 &plusmn; 0.06) for the spectroscopic-<i>z</i><sub>d</sub> Gold Tier (<i>N</i> = 2: DES J0407&minus;5006 and SDSS J1335+0118), and <i>H</i><sub>0</sub> = 43.4<sup>+7.9</sup><sub>&minus;8.3</sub> km s<sup>&minus;1</sup> Mpc<sup>&minus;1</sup> (&mu;<sub>&gamma;'</sub> = 2.00 &plusmn; 0.06) across the full six-lens clean sample (3.04&sigma; from Planck 2018 and 3.73&sigma; from SH0ES), with individual posteriors for J0504&minus;2446 (71.1<sup>+26.9</sup><sub>&minus;30.0</sub>), J1206&minus;2543 (70.3<sup>+32.0</sup><sub>&minus;24.7</sub>), and 2M1134&minus;2103 (88.2<sup>+27.6</sup><sub>&minus;25.8</sub> km s<sup>&minus;1</sup> Mpc<sup>&minus;1</sup>) consistent with concordance cosmology. Pixel-level HST Einstein-ring modeling on J0504&minus;2446 (<code>RingSNR</code> = 75.6, PA<sub>mass</sub> = 157.7&deg; vs. stellar disk PA<sub>light</sub> = 155.3&deg;) combined with a systematic decomposition of SDSS J1335+0118 shows that substituting the published 9-yr COSMOGRAIL delay (56.0 &plusmn; 5.9 d) raises the 6-lens posterior to <i>H</i><sub>0</sub> = 53.1<sup>+6.8</sup><sub>&minus;6.5</sub> km s<sup>&minus;1</sup> Mpc<sup>&minus;1</sup>, while the 5-lens leave-one-out sample without SDSS J1335+0118 yields <i>H</i><sub>0</sub> = 57.8<sup>+8.5</sup><sub>&minus;7.7</sub> km s<sup>&minus;1</sup> Mpc<sup>&minus;1</sup> (1.12&sigma; from Planck 2018 and 1.78&sigma; from SH0ES).
</div>

<div class="columns">

<h2>1. Introduction</h2>
<p>Strongly lensed quasars provide a geometric distance ladder that is independent of local Cepheid or Type Ia supernova calibrations (Kochanek 2002; Birrer et al. 2020), offering a direct probe of the 5&sigma; tension between early-Universe <i>Planck</i> CMB measurements (<i>H</i><sub>0</sub> = 67.4 &plusmn; 0.5 km s<sup>&minus;1</sup> Mpc<sup>&minus;1</sup>; Planck Collaboration 2020) and the local SH0ES distance ladder (<i>H</i><sub>0</sub> = 73.04 &plusmn; 1.04 km s<sup>&minus;1</sup> Mpc<sup>&minus;1</sup>; Riess et al. 2022). When a background active galactic nucleus (AGN) varies intrinsically, observers record the same flux fluctuations in each lensed image shifted by the Fermat arrival-time delay &Delta;<i>t</i><sub>ij</sub> = (<i>D</i><sub>&Delta;t</sub>/<i>c</i>)&Delta;&phi;<sub>ij</sub>, where the time-delay distance <i>D</i><sub>&Delta;t</sub> = (1+<i>z</i><sub>d</sub>)<i>D</i><sub>d</sub><i>D</i><sub>s</sub>/<i>D</i><sub>ds</sub> &prop; <i>H</i><sub>0</sub><sup>&minus;1</sup> scales inversely with the Hubble constant. Two observational bottlenecks have historically limited the sample size of cosmography-grade lenses: dedicated multi-year ground-based optical monitoring campaigns (Millon et al. 2020) and the selection of sub-arcsecond multiplets free of Galactic stellar blends (Krone-Martins et al. 2019).</p>

<p>Two public datasets released in late 2026 remove both bottlenecks in the Southern hemisphere. First, ESA <i>Gaia</i> Data Release 4 (<code>GravLens</code>; Galluccio et al. 2026) clustered 5.5 yr of transit-level detections around 4.6 million quasars, releasing component-level positions and epoch photometry for thousands of candidate multiplets down to <i>G</i> &approx; 20.7. Second, the Vera C. Rubin Observatory alert stream, distributed publicly through brokers such as Fink LSST (M&ouml;ller et al. 2021), provides deep <i>ugrizy</i> difference imaging, 12-month trailing forced photometry, and 30&times;30 pixel cutouts. Unlike blind unresolved echo searches (Laguna-Miralles et al. 2026), anchoring Rubin alerts and DESI Legacy Survey DR10 imaging (Dey et al. 2019) directly to <i>Gaia</i> DR4 space-resolved component coordinates fixes image separations, position angles, and macro flux ratios before time-series modeling begins.</p>

<p>In this note, we combine <i>Gaia</i> DR4 epoch photometry, Fink LSST alerts, Legacy DR10 multi-band imaging, and archival HST cutouts in a reproducible pipeline (&lt;45 MB local data footprint). Section 2 describes our zero-proper-motion Southern selection and multi-survey triage. Section 3 presents the magnitude-space REML DRW plus Mat&eacute;rn-5/2 microlensing GP time-delay engine and our 22 blind lens recoveries. Section 4 details simultaneous four-image GP and elliptical power-law (EPL) plus shear Fermat modeling of six Southern quadruples. Section 5 derives external convergences &kappa;<sub>ext</sub>, red-sequence deflector photometric redshifts, version-controlled archival HST astrometry, and our two-tier hierarchical <i>H</i><sub>0</sub> posteriors. Section 6 summarizes our daily Rubin watchlist monitor, and Section 7 concludes.</p>

<h2>2. Sample Selection and Multi-Survey Triage</h2>
<h3>2.1 Gaia DR4 GravLens Queries and Zero-PM Hygiene</h3>
<p>We query <code>gaiadr4.grav_lens_component</code> across the Rubin Southern footprint (&delta; &le; +5&deg;) in two complementary modes: (i) <i>N</i><sub>comp</sub> &ge; 3 multiplets targeting quadruple lenses and asymmetric quasar-plus-deflector systems (Sweeps #1&ndash;#6), and (ii) compact two-component doubles (0.40'' &le; &theta;<sub>AB</sub> &le; 2.50'', |&Delta;<i>G</i>| &le; 2.0 mag; Sweep #7). Because <code>HESIOD</code> classifier scores are omitted (<code>NaN</code>) for many closely blended sub-arcsecond pairs lacking separate BP/RP spectra, Sweep #7 runs two single-table B-tree queries (<code>TOP 4500</code> per prong without <code>ORDER BY</code> to stay within ESA TAP timeouts; consequently Sweep #7 is a targeted discovery sample rather than a flux-complete census, and <code>io_gaia.py</code> provides matching <code>COUNT(*)</code> audit queries): Prong 7A selects dual-varying pairs (<code>is_quasar='true'</code> and <i>G</i>-band scatter &sigma;<sub>G</sub> &ge; 0.048 mag on both components, retaining <code>HESIOD=NaN</code>), and Prong 7B selects high-confidence scored doubles (<code>hesiod_score_mean</code> &ge; 0.65).</p>

<p>Every candidate is cross-matched via primary-key lookup against <code>gaiadr3.gaia_source</code> to enforce zero parallax (SNR<sub>&varpi;</sub> &lt; 3.0) and zero proper motion (SNR<sub>&mu;</sub> &lt; 3.5). After 2.5'' sky deduplication, Sweep #7 yields 167 unique compact Southern doubles, including 38 unscored (<code>HESIOD=NaN</code>) pairs and 161 systems absent from our earlier cohorts. Only four of the 167 systems overlap the 63-lens benchmark table of Galluccio et al. (2026).</p>

<h3>2.2 Legacy DR10 Photometry, unWISE AGN Colors, and Rubin Alerts</h3>
<p>For all 167 Sweep #7 doubles and our earlier multiplet cohorts, we retrieve DESI Legacy Survey DR10 Tractor catalogs and <code>unWISE</code> forced photometry within 6''. True lensed quasars exhibit either achromatic point-source (<code>PSF+PSF</code>) optical colors with hot-dust mid-infrared excess (<i>W1</i> &minus; <i>W2</i>)<sub>Vega</sub> &ge; 0.5 mag, or a resolved red early-type deflector (<code>DEV</code>/<code>SER</code>/<code>REX</code>) between the images. Across all 167 Sweep #7 systems, only 3 (1.8%) fail as Galactic stellar contaminants, establishing 98.2% extragalactic purity and isolating 131 high-grade AGN or intervening-deflector leads.</p>

<p>We cross-match all candidates against live Rubin LSST alerts via Fink (M&ouml;ller et al. 2021) within 4.5'', retrieving 12-month trailing forced photometry and 30&times;30 pixel Science, Template, and Difference cutouts. To guard against Differential Chromatic Refraction (DCR) shifts mimicking off-center lensed image flickering at high airmass, we project difference-image centroid offsets onto both the <i>Gaia</i> multiplet axis and the local Cerro Pach&oacute;n parallactic angle (Temple &amp; Lister 2026). Multimodal cutout triage uses <code>gemini-embedding-2</code> (768-d morphology clustering) and <code>gemini-decision-1</code> (calibrated artifact vs. off-center flicker probabilities), governed by a declarative stage-aware <code>model_router</code> that restricts routine steps to specialized or low-tier models.</p>

<h2>3. Coupled GP Time-Delay Measurements</h2>
<h3>3.1 Magnitude-Space REML DRW and Mat&eacute;rn-5/2 Microlensing Model</h3>
<p>For resolved lensed images, we transform positive fluxes <i>F</i><sub>i</sub> into relative magnitudes <i>m</i><sub>i</sub> = &minus;2.5 log<sub>10</sub> <i>F</i><sub>i</sub> with propagated uncertainties &sigma;<sub>m,i</sub> = (2.5/ln 10)(&sigma;<sub>F,i</sub>/<i>F</i><sub>i</sub>), so that intrinsic quasar variability is log-normal in flux, macro-magnification ratios become additive per-(component, band) offsets, and multiplicative stellar microlensing becomes an exact additive smooth process. Under the coupled static model (<code>M1_STATIC_DRW</code>), images sample a shared latent DRW process with characteristic timescale &tau;<sub>DRW</sub>, band amplitudes <i>A</i><sub>b</sub>, and arrival-time delay &Delta;<i>t</i><sub>AB</sub> (where &Delta;<i>t</i><sub>AB</sub> &gt; 0 means image <i>A</i> leads image <i>B</i>). Our extended model (<code>M2_MICROLENSED</code>) adds an independent twice-differentiable Mat&eacute;rn-5/2 kernel (&sigma;<sub>&mu;</sub>, &tau;<sub>&mu;</sub>) on image <i>B</i>. Both <code>M1</code> and <code>M2</code> include identical per-(component, band) mean offsets and linear drift columns (<code>microlensing_poly_order=1</code>) marginalized analytically via Restricted Maximum Likelihood (REML, including the &minus;0.5 ln|&Phi;<sup>T</sup><i>K</i><sup>&minus;1</sup>&Phi;| Laplace determinant), ensuring that <code>M1</code> is strictly nested inside <code>M2</code> (&Delta;<i>k</i> = 2).</p>

<p>We implement both models in JAX (<code>tinygp</code>, x64 precision), scan &Delta;<i>t</i><sub>AB</sub> &isin; [&minus;600, +600] d on a vectorized grid, and polish the top interior peaks jointly over all hyperparameters with L-BFGS-B. Evidence for gravitational lensing is quantified by &Delta;BIC = 2&Delta;ln <i>L</i> &minus; &Delta;<i>k</i> ln <i>N</i> against an uncoupled null model (<i>H</i><sub>0</sub>) in which <i>A</i> and <i>B</i> vary as independent DRWs. Delay uncertainties take the envelope of local profile-likelihood re-optimization (re-optimizing nuisance hyperparameters across an 11-point window around &Delta;<i>t</i>) and Wilks &Delta;ln <i>L</i> = &minus;0.5 and &minus;2.0 widths so correlations with (&tau;<sub>DRW</sub>, &sigma;<sub>&mu;</sub>, &tau;<sub>&mu;</sub>) are propagated into &sigma;<sub>&Delta;t</sub>.</p>

<figure class="fullwidth">
  <img src="figures/fig3_j0504_delay.png" alt="J0504-2446 time delay" />
  <figcaption><strong>Figure 1.</strong> First cosmological time-delay measurement for J0504&minus;2446 (2959785663027256832; <i>z</i><sub>s</sub> = 0.771). Across 113 <i>Gaia</i> DR4 epochs spanning four flare cycles, shifting image <i>B</i> by +40.8 d (&Delta;<i>t</i><sub>AB</sub> = &minus;40.8 &plusmn; 2.0 d, <i>r</i> = +0.934, &Delta;BIC = +42.9) aligns every inflection point. Archival HST ACS/WFC F814W imaging (Figure 6B) resolves a face-on spiral lensing galaxy closer to <i>A</i> (<i>r</i><sub>A</sub> = 0.884'') than to <i>B</i> (<i>r</i><sub>B</sub> = 1.221''), independently confirming that <i>B</i> is the outer Fermat minimum and must arrive first.</figcaption>
</figure>

<div class="table-wrap">
  <div class="table-caption">Table 1. Selected blind time-delay measurements from magnitude-space REML GP fits to <i>Gaia</i> DR4 (+ Rubin LSST where active) light curves. Every delay below except DES J0407&minus;5006 (14 Rubin <i>A</i>-image epochs) is measured strictly from <i>Gaia</i> DR4 epoch photometry.</div>
  <table>
    <thead>
      <tr>
        <th>System</th><th><i>Gaia</i> DR4 ID</th><th class="num">&theta;<sub>AB</sub> ('')</th><th class="num"><i>z</i><sub>s</sub></th><th class="num"><i>N</i><sub>Gaia</sub> (A/B)</th><th class="num"><i>N</i><sub>Rubin</sub> (A/B)</th><th class="num">&Delta;<i>t</i><sub>AB</sub> (d)</th><th class="num">&Delta;BIC</th><th>Notes / Prior Delay</th>
      </tr>
    </thead>
    <tbody>
      <tr><td>2M1134&minus;2103</td><td>3541826024524572544</td><td class="num">3.68</td><td class="num">2.770</td><td class="num">68/68</td><td class="num">0/0</td><td class="num">+19.0 &plusmn; 3.1</td><td class="num">+83.1</td><td>4-img quad (&Delta;<i>t</i><sub>AD</sub> = +43.6 &plusmn; 3.1 d)</td></tr>
      <tr><td>J0504&minus;2446</td><td>2959785663027256832</td><td class="num">2.02</td><td class="num">0.771</td><td class="num">62/51</td><td class="num">0/0</td><td class="num">&minus;40.8 &plusmn; 2.0</td><td class="num">+42.9</td><td><strong>First &Delta;<i>t</i></strong>; HST F814W spiral lens</td></tr>
      <tr><td>PS J2244&minus;0550</td><td>2623596445097415040</td><td class="num">1.02</td><td class="num">2.840</td><td class="num">31/31</td><td class="num">0/0</td><td class="num">+36.2 &plusmn; 9.0</td><td class="num">+27.3</td><td><strong>First &Delta;<i>t</i></strong>; HST F160W lens</td></tr>
      <tr><td>GraL J0045&minus;3937</td><td>4999447421238071936</td><td class="num">1.12</td><td class="num">1.850</td><td class="num">45/31</td><td class="num">0/0</td><td class="num">+34.6 &plusmn; 5.0</td><td class="num">+25.3</td><td><strong>First &Delta;<i>t</i></strong>; <code>M2</code> microlensed</td></tr>
      <tr><td>J0209&minus;3841</td><td>4964421000865877248</td><td class="num">1.27</td><td class="num">2.870</td><td class="num">56/37</td><td class="num">0/0</td><td class="num">+47.2 &plusmn; 23.0</td><td class="num">+21.8</td><td><strong>First &Delta;<i>t</i></strong>; audit (no HST yet)</td></tr>
      <tr><td>SDSS J1335+0118</td><td>3711531005707407104</td><td class="num">1.60</td><td class="num">1.571</td><td class="num">37/37</td><td class="num">0/0</td><td class="num">+82.1 &plusmn; 9.0</td><td class="num">+15.0</td><td>56.0 &plusmn; 5.9 d (Millon et al. 2020)</td></tr>
      <tr><td>DES J0407&minus;5006</td><td>4830236636170244480</td><td class="num">1.72</td><td class="num">1.515</td><td class="num">55/47</td><td class="num">14/0</td><td class="num">+123.7 &plusmn; 7.0</td><td class="num">+13.7</td><td>128.4<sup>+3.5</sup><sub>&minus;3.8</sub> d; 12-yr Gaia+Rubin</td></tr>
      <tr><td>J1206&minus;2543</td><td>3488423122720350976</td><td class="num">2.06</td><td class="num">1.765</td><td class="num">33/26</td><td class="num">0/0</td><td class="num">+95.9 &plusmn; 19.0</td><td class="num">+12.2</td><td><strong>First &Delta;<i>t</i></strong>; resolved <code>DEV</code> lens</td></tr>
      <tr><td>DR4Gaia0557&minus;2959</td><td>2903331715240526592</td><td class="num">0.80</td><td class="num">1.661</td><td class="num">61/22</td><td class="num">0/0</td><td class="num">+79.5 &plusmn; 18.0</td><td class="num">+9.4</td><td><strong>HST-confirmed</strong>; tentative (<i>N</i><sub>B</sub>=22)</td></tr>
      <tr><td>Benchmark #42</td><td>2455548531017809920</td><td class="num">0.94</td><td class="num">&mdash;</td><td class="num">41/11</td><td class="num">0/0</td><td class="num">&minus;32.0 &plusmn; 5.1</td><td class="num">+10.4</td><td>Tentative sparse-epoch delay (<i>N</i><sub>B</sub>=11)</td></tr>
    </tbody>
  </table>
</div>

<h3>3.2 First-Ever Time Delays and Blind Lens Recoveries</h3>
<p>Fetching 6,002 <i>Gaia</i> DR4 transit rows across the top 45 Sweep #7 extragalactic leads and 63 Legacy DR10 FITS cutouts across all 21 &Delta;BIC &ge; +10 detections yields a cumulative blind recovery tally of 22 published Southern lenses across Sweeps #1&ndash;#7 (including GraL doubles from Krone-Martins et al. 2019). Five confirmed lenses with well-sampled two-image <i>Gaia</i> DR4 light curves (<i>N</i><sub>B</sub> &ge; 26) receive their first cosmological time-delay measurements here (Table 1): J0504&minus;2446 (Figure 1), PS J2244&minus;0550, GraL J0045&minus;3937, J0209&minus;3841, and J1206&minus;2543, alongside a tentative sparse-epoch delay on Benchmark #42 (<i>N</i><sub>B</sub> = 11).</p>

<p>Three systems illustrate the role of the differential microlensing kernel <code>M2_MICROLENSED</code>: static DRW fails on SDSS J0924+0219, SDSS J1332+0347, and GraL J0045&minus;3937, whereas <code>M2</code> recovers strong coupling (bringing GraL J0045&minus;3937 to &Delta;<i>t</i><sub>AB</sub> = +34.6 &plusmn; 5.0 d, &Delta;BIC = +25.3). Conversely, we flag a critical systematic on sub-arcsecond zero-delay pairs lacking a detected lens galaxy: DES J0120&minus;4354 (&theta;<sub>AB</sub> = 0.88'', zero DR10 lens residual) produces high &Delta;BIC at &Delta;<i>t</i><sub>AB</sub> &approx; 0 d while hitting the lower &tau;<sub>DRW</sub> = 15 d bound, consistent with scan-angle PSF crosstalk at &lt;0.9''. We therefore require either a non-zero cosmological delay (|&Delta;<i>t</i>|/&sigma;<sub>&Delta;t</sub> &ge; 3.0) or a detected red deflector residual before advancing any candidate.</p>

<h3>3.3 New Strong-Lens Confirmation: DR4Gaia055735.500&minus;295936.06</h3>
<p>Among 13 unconfirmed Southern candidates cataloged in our follow-up dossiers, DR4Gaia055735.500&minus;295936.06 (2903331715240526592; Dossier #11) exhibits every photometric, morphological, and temporal signature of a strongly lensed quasar prior to confirmation spectroscopy (Figures 2 and 3). <i>Gaia</i> DR4 resolves two zero-PM point sources separated by 0.795'' along PA = 174.4&deg; (<i>G</i><sub>A</sub> = 19.46, <i>G</i><sub>B</sub> = 20.66, <i>z</i><sub>qsoc</sub> = 1.661). Legacy DR10 deblends both images as achromatic <code>PSF+PSF</code> sources (&Delta;(<i>g</i>&minus;<i>r</i>) = 0.155 mag, (<i>W1</i>&minus;<i>W2</i>)<sub>Vega</sub> = +1.05 mag) and exposes a red (<i>i</i>+<i>z</i>) lensing-galaxy residual centered between <i>A</i> and <i>B</i>. Public HST ACS/WFC F814W imaging (Program 17308; Figure 6A) directly confirms this central lensing galaxy after Gaia-anchored PSF subtraction (calibrated aperture SNR = +28.1, (89.397905&deg;, &minus;29.993214&deg;), &sigma;<sub>cen</sub> = 0.020'', <i>r</i><sub>A</sub> = 0.495'', <i>r</i><sub>B</sub> = 0.300'', <i>q</i><sub>light</sub> = 0.637, F814W<sub>AB</sub> = 22.66). Because image <i>B</i> has only 22 <i>Gaia</i> transits, our GP delay (&Delta;<i>t</i><sub>AB</sub> = +79.5 &plusmn; 18.0 d, &Delta;BIC = +9.4) is treated as a tentative candidate delay; we retain Dossier #11 in the audit tier pending spectroscopic <i>z</i><sub>d</sub>, <i>z</i><sub>s</sub> and dense Rubin Year-1 monitoring.</p>

<figure class="fullwidth">
  <img src="figures/fig4_j0557_discovery_lc.png" alt="DR4Gaia0557-2959 light curve" />
  <figcaption><strong>Figure 2.</strong> <i>Gaia</i> DR4 light curves and GP delay scan for our newly Hubble-confirmed strong lens DR4Gaia055735.500&minus;295936.06 (Dossier #11), showing a tentative positive delay (&Delta;<i>t</i><sub>AB</sub> = +79.5 &plusmn; 18.0 d under magnitude-space REML) consistent with the Fermat arrival sign (<i>r</i><sub>A</sub> &gt; <i>r</i><sub>B</sub>) from HST imaging.</figcaption>
</figure>

<figure class="fullwidth">
  <img src="figures/fig5_j0557_discovery_dr10.png" alt="DR4Gaia0557-2959 DR10" />
  <figcaption><strong>Figure 3.</strong> Legacy DR10 <i>griz</i> coadd, 2-PSF Tractor model, and red (<i>i</i>+<i>z</i>) residual for DR4Gaia055735.500&minus;295936.06, revealing the inter-image lensing galaxy centered between <i>Gaia</i> components <i>A</i> and <i>B</i> and subsequently confirmed in HST ACS/WFC F814W.</figcaption>
</figure>

<h2>4. Four-Image Quad GP and EPL+Shear Modeling</h2>
<p>Pairwise fits discard half the transit information in quadruple lenses. We extend our magnitude-space REML GP kernel (<code>MultiImageMicrolensedDRWKernel</code>) to couple <i>N</i><sub>img</sub> &isin; {3, 4} light curves onto one latent DRW source shifted by <b>&Delta;t</b> = (0, &Delta;<i>t</i><sub>AB</sub>, &Delta;<i>t</i><sub>AC</sub>, &Delta;<i>t</i><sub>AD</sub>), using sequential marginal conditioning ({<i>A</i>,<i>B</i>} &rarr; {<i>A</i>,<i>B</i>,<i>C</i>} &rarr; {<i>A</i>,<i>B</i>,<i>C</i>,<i>D</i>}), full-dimensional JAX L-BFGS-B polishing, and joint-Hessian inversion to extract the full (<i>N</i><sub>img</sub>&minus;1)&times;(<i>N</i><sub>img</sub>&minus;1) delay covariance <b>&Sigma;</b><sub>&Delta;t</sub>. We pair this with an analytical Singular Isothermal Ellipsoid (Kormann et al. 1994) and Tessore&ndash;Metcalf Elliptical Power-Law (Tessore &amp; Metcalf 2015) plus external shear solver that evaluates complex <sub>2</sub><i>F</i><sub>1</sub> deflections and Euler-homogeneous potentials &psi;<sub>EPL</sub> = (<i>x'</i>&alpha;<sub>x'</sub> + <i>y'</i>&alpha;<sub>y'</sub>)/(3 &minus; &gamma;') to machine precision.</p>

<figure class="fullwidth">
  <img src="figures/fig2_2m1134_quad_sie_gp.png" alt="2M1134-2103 quad fit" />
  <figcaption><strong>Figure 4.</strong> Simultaneous four-image GP light-curve fit and astrometric <code>SIE+Shear</code> Fermat model for 2M1134&minus;2103 (image-plane RMS = 0.21 mas). The astrometric model independently predicts the exact measured arrival order <i>C</i> (MIN) &rarr; <i>A</i> (MIN) &rarr; <i>B</i> (SAD) &rarr; <i>D</i> (SAD).</figcaption>
</figure>

<p>On 2M1134&minus;2103 (Figure 4), conditioning all four <i>Gaia</i> DR4 light curves (68/68/68/67 epochs down to <i>G</i><sub>D</sub> = 18.99) yields &Delta;BIC = +83.1 (<code>M1_STATIC_QUAD</code>) and the full correlated delay vector:</p>
<div class="eq">&Delta;t<sub>AC</sub> = &minus;3.8 &plusmn; 2.6 d, &nbsp;&nbsp; &Delta;t<sub>AB</sub> = +19.0 &plusmn; 3.1 d, &nbsp;&nbsp; &Delta;t<sub>AD</sub> = +43.6 &plusmn; 3.1 d,</div>
<p>with off-diagonal correlation &rho;<sub>AB,AD</sub> = +0.74 arising from the shared reference image <i>A</i>. Our pure astrometric model (&theta;<sub>E</sub> = 1.273'', <i>q</i> = 0.72, external shear &gamma; = 0.29, RMS = 0.21 mas) independently recovers the observed arrival order <i>C</i> &rarr; <i>A</i> &rarr; <i>B</i> &rarr; <i>D</i> and predicts the cosmology-free ratio &Delta;&phi;<sub>AD</sub>/&Delta;&phi;<sub>AB</sub> = 1.98, consistent with the measured &Delta;<i>t</i><sub>AD</sub>/&Delta;<i>t</i><sub>AB</sub> = 2.29 &plusmn; 0.26.</p>
<p>Extending this 4-image <code>EPL+Shear</code> inversion to five additional Hubble-imaged Southern quads via joint 4-PSF plus elliptical-deflector modeling on public HST WFC3/IR F160W and ACS/WFC F814W cutouts recovers sub-2 mas image-plane residuals across all five systems: DES J0405&minus;3308 (0.07 mas RMS, |&Delta;PA| = 1.0&deg;, &gamma;<sub>ext</sub> = 0.042), SDSS J0924+0219 (0.81 mas RMS, |&Delta;PA| = 0.8&deg;, &gamma;<sub>ext</sub> = 0.069), WG 0214&minus;2105 (0.49 mas RMS, |&Delta;PA| = 17.2&deg;, &gamma;<sub>ext</sub> = 0.125), HE 1113&minus;0641 (1.51 mas RMS, |&Delta;PA| = 28.8&deg;, &gamma;<sub>ext</sub> = 0.049, resolving the 4th blended image), and the barred spiral Q2237+0305 (1.28 mas RMS, |&Delta;PA| = 79.1&deg;, &gamma;<sub>ext</sub> = 0.106). The tight alignment (0.8&deg;&ndash;1.0&deg;) in clean early-type quads contrasted with larger offsets (17&deg;&ndash;79&deg;) in high-shear or barred-spiral systems motivates keeping a broad &plusmn;18&deg; PA prior and a 12&ndash;18% quadrupole systematic floor on 2-image doubles, while confirming sub-5 d geometric delays (0.1&ndash;4.3 d at <i>H</i><sub>0</sub> = 70) that require dense Rubin Year-1 cadence rather than sparse <i>Gaia</i> sampling.</p>

<h2>5. External Convergence, HST Astrometry, and Hierarchical <i>H</i><sub>0</sub></h2>
<h3>5.1 DESI Legacy DR10 120'' External Convergence</h3>
<p>To break the mass-sheet degeneracy &Delta;<i>t</i> &prop; (1 &minus; &kappa;<sub>ext</sub>)<i>D</i><sub>&Delta;t</sub>, we query 21,543 Legacy DR10 Tractor sources across 34 sightlines (18 strong lenses and 16 matched Southern |<i>b</i>| &ge; 30&deg; control fields) inside 3.5'' &le; &theta; &le; 120'' for extended galaxies down to <i>z</i><sub>AB</sub> &isin; [12.0, 21.5] (retaining bright foreground <i>z</i> ~ 0.05&ndash;0.25 group members). Calibrating (&zeta;<sub>N120</sub>, &zeta;<sub>1/&theta;</sub>) and Faber&ndash;Jackson SIS-halo excess against Millennium Simulation ray-tracing benchmarks and the 16 controls (16&ndash;84% range [&minus;0.029, +0.026]), 2M1134&minus;2103 ranks highest of all 34 sightlines with <i>N</i><sub>120</sub> = 104 and &kappa;<sub>ext</sub> = +0.182 &plusmn; 0.093, directly recovering its massive foreground galaxy group (Rusu et al. 2019). J0504&minus;2446 ranks second (<i>N</i><sub>120</sub> = 66, &kappa;<sub>ext</sub> = +0.110 &plusmn; 0.062), while Hubble-confirmed Dossier #11 (J0557&minus;2959) occupies a clean underdense sightline (<i>N</i><sub>120</sub> = 42, &kappa;<sub>ext</sub> = &minus;0.023 &plusmn; 0.033).</p>

<h3>5.2 Red-Sequence Photo-<i>z</i><sub>d</sub> and All-35 MAST Archival HST Astrometry</h3>
<p>For newly delayed doubles lacking spectroscopic lens redshifts, we calibrate an empirical DECam <i>griz</i> plus <code>unWISE</code> <i>W1</i> passive early-type red-sequence template (Zhou et al. 2021) against our spectroscopic deflector anchors: DES J2100&minus;4452 (<i>z</i><sub>spec</sub> = 0.203 &rarr; 0.168 &plusmn; 0.061, &minus;0.57&sigma;), SDSS J1335+0118 (0.440 &rarr; 0.525 &plusmn; 0.254, +0.34&sigma;), and DES J0407&minus;5006 (0.595 &rarr; 0.458 &plusmn; 0.165, &minus;0.83&sigma;). Applying this estimator to J1206&minus;2543 yields <i>z</i><sub>d</sub> = 0.693 &plusmn; 0.075; for J0504&minus;2446, because HST F814W reveals a face-on spiral disk rather than a passive elliptical, we inflate the photometric redshift uncertainty to <i>z</i><sub>d</sub> = 0.445 &plusmn; 0.150 to account for template mismatch.</p>

<figure class="fullwidth">
  <img src="figures/fig6_ps2244_hst_f160w.png" alt="PS J2244-0550 HST F160W" />
  <figcaption><strong>Figure 5.</strong> Public HST WFC3/IR F160W (Program 17455) imaging and empirical PSF subtraction for PS J2244&minus;0550 (<i>z</i><sub>s</sub> = 2.84). Radial PSF subtraction reveals the optical-dropout lensing galaxy between <i>A</i> and <i>B</i> (<i>r</i><sub>A</sub> = 0.591'', <i>r</i><sub>B</sub> = 0.443''), confirming the Fermat sign of our +36.2 &plusmn; 9.0 d <i>Gaia</i> DR4 delay.</figcaption>
</figure>

<p>Querying STScI MAST across all 35 watchlist targets identifies public HST and/or JWST imaging for 16 systems, including 4 of our 6 clean cosmology lenses and Dossier #11. Our version-controlled module <code>hst_astrometry.py</code> (<code>gravlens-rubin fit-hst-astrometry</code>) performs Gaia-anchored multi-Moffat PSF subtraction, reports calibrated aperture SNRs incorporating empirical empty-aperture correlated sky variance, Poisson shot noise, and a 3% PSF-subtraction residual floor (SNR = +18.9 to +32.9 across all 12 fitted HST deflectors), and measures sky-aligned light-profile ellipticities (<i>q</i><sub>light</sub>, PA; Figure 6). For PS J2244&minus;0550 (Figure 5), radial PSF subtraction on public WFC3/IR F160W (Program 17455) detects the optical-dropout deflector (<i>r</i><sub>A</sub> = 0.591'', <i>r</i><sub>B</sub> = 0.443''), promoting it into the cosmology sample (<i>z</i><sub>d</sub> = 1.00 &plusmn; 0.25). GraL J0045&minus;3937 and J0209&minus;3841 have no executed HST exposures yet and remain in our audit sample.</p>

<h3>5.3 Two-Tier Hierarchical Bayesian (<i>H</i><sub>0</sub>, &mu;<sub>&gamma;'</sub>) Inference</h3>
<p>Following TDCOSMO IV (Birrer et al. 2020), we evaluate warm-started EPL+shear Fermat curves across &gamma;' &isin; [1.50, 2.50] (with <i>H</i><sub>0</sub> &isin; [20, 140] km s<sup>&minus;1</sup> Mpc<sup>&minus;1</sup> and dynamic outer-minimum/inner-saddle parity assignment for 2-image doubles), marginalize &kappa;<sub>ext</sub> analytically via the generalized Sherman&ndash;Morrison&ndash;Woodbury identity over the full (<i>N</i>&minus;1)&times;(<i>N</i>&minus;1) quad delay covariance <b>&Sigma;</b><sub>&Delta;t</sub>, exclude regularization penalties from the &gamma;' likelihood (zero astrometric slope likelihood on 2-image doubles), propagate Kochanek's 2-image centroid variance &delta;(&Delta;&phi;<sub>AB</sub>) = &Delta;&theta;<sub>AB</sub>&sigma;<sub>d</sub> (Kochanek 2002), integrate (<i>z</i><sub>d</sub>, <i>z</i><sub>s</sub>) via 7-point Gauss&ndash;Hermite quadrature, and marginalize individual lens slopes &gamma;'<sub>i</sub> ~ <i>N</i>(&mu;<sub>&gamma;'</sub>, 0.10<sup>2</sup>). For 2-image doubles with HST morphology, we anchor the total mass axis ratio to a light-traces-mass prior (<i>q</i><sub>mass</sub> &approx; 0.25 + 0.75 <i>q</i><sub>light</sub> &plusmn; 0.12, PA<sub>mass</sub> = PA<sub>light</sub> &plusmn; 18&deg;) and include a 2-image quadrupole/shear systematic floor (12% for HST early-type doubles, 16% for ground-only doubles, 18% for spiral-disk J0504&minus;2446, and 0% for 4-image quads).</p>

<figure class="fullwidth">
  <img src="figures/fig7_hst_psf_subtraction.png" alt="HST PSF subtraction gallery" style="max-height: 8.1in; width: auto; max-width: 100%;" />
  <figcaption><strong>Figure 6.</strong> Gaia-anchored multi-Moffat PSF subtraction on public HST cutouts from our version-controlled <code>hst_astrometry.py</code> pipeline. <strong>A:</strong> ACS/WFC F814W confirmation of Dossier #11 (J0557&minus;2959; calibrated SNR = +28.1, <i>r</i><sub>A</sub> = 0.495'', <i>r</i><sub>B</sub> = 0.300'', <i>q</i><sub>light</sub> = 0.637). <strong>B:</strong> ACS/WFC F814W imaging of J0504&minus;2446 (F814W<sub>AB</sub> = 19.27, SNR = +21.6, <i>q</i><sub>light</sub> = 0.508), resolving a face-on spiral lensing galaxy and Einstein ring. <strong>C:</strong> ACS/WFC F814W imaging of PS J2122&minus;1621 (F814W<sub>AB</sub> = 21.80, SNR = +31.1, <i>q</i><sub>light</sub> = 0.971). <strong>D:</strong> WFC3/IR F160W imaging of 2M1134&minus;2103 (F160W<sub>AB</sub> = 19.83, SNR = +22.5, <i>q</i><sub>light</sub> = 0.833), anchoring the central quad deflector to 0.031''.</figcaption>
</figure>

<figure class="fullwidth">
  <img src="figures/fig1_h0_hierarchy.png" alt="6-lens H0 hierarchy" />
  <figcaption><strong>Figure 7.</strong> Four-panel summary of the remediated 6-lens (8-delay), 34-sightline hierarchical cosmology analysis. <strong>A:</strong> Calibrated DR10 120'' external convergence &kappa;<sub>ext</sub> (<i>z</i><sub>AB</sub> &isin; [12, 21.5]) across 18 lenses vs. 16 matched controls. <strong>B:</strong> Radial mass-slope &gamma;' and (1 &minus; &kappa;<sub>ext</sub>) scaling tracks for 2M1134&minus;2103, DES J0407&minus;5006, and SDSS J1335+0118. <strong>C:</strong> Joint 2D (<i>H</i><sub>0</sub>, &mu;<sub>&gamma;'</sub>) 68% and 95% contours under SLACS (solid) and flat (dashed) priors. <strong>D:</strong> Individual lens <i>H</i><sub>0</sub> posteriors and combined Tier-2 hierarchical posterior (<i>H</i><sub>0</sub> = 43.4<sup>+7.9</sup><sub>&minus;8.3</sub> km s<sup>&minus;1</sup> Mpc<sup>&minus;1</sup>).</figcaption>
</figure>

<p>Enforcing an objective |&Delta;<i>t</i>|/&sigma;<sub>&Delta;t</sub> &ge; 3.0 quality gate and spectroscopic <i>z</i><sub>s</sub> requirement demotes five unconstrained or sub-3&sigma; systems (GraL J2103&minus;0850, PS J2122&minus;1621, DES J2100&minus;4452, SDSS J1332+0347, and J1233&minus;0227) to the audit tier, leaving six clean time-delay lenses (eight delays), which we report in two tiers (Figure 7). <strong>Tier 1 (Spectroscopic-<i>z</i><sub>d</sub> Gold Tier, <i>N</i> = 2):</strong> Combining DES J0407&minus;5006 (51.3<sup>+11.7</sup><sub>&minus;10.6</sub>) and SDSS J1335+0118 (30.7<sup>+7.4</sup><sub>&minus;5.9</sub> km s<sup>&minus;1</sup> Mpc<sup>&minus;1</sup>) under the SLACS &mu;<sub>&gamma;'</sub> ~ <i>N</i>(2.02, 0.06<sup>2</sup>) prior yields <i>H</i><sub>0</sub> = 37.6<sup>+7.1</sup><sub>&minus;6.2</sub> km s<sup>&minus;1</sup> Mpc<sup>&minus;1</sup> (&mu;<sub>&gamma;'</sub> = 2.02 &plusmn; 0.06; flat prior 39.4<sup>+11.8</sup><sub>&minus;11.7</sub>). <strong>Tier 2 (Full Clean Sample, <i>N</i> = 6, 8 delays):</strong> Adding 2M1134&minus;2103 (88.2<sup>+27.6</sup><sub>&minus;25.8</sub>), J0504&minus;2446 (71.1<sup>+26.9</sup><sub>&minus;30.0</sub>), J1206&minus;2543 (70.3<sup>+32.0</sup><sub>&minus;24.7</sub>), and PS J2244&minus;0550 (48.3<sup>+35.5</sup><sub>&minus;19.5</sub> km s<sup>&minus;1</sup> Mpc<sup>&minus;1</sup>) yields:</p>
<div class="eq">H<sub>0</sub> = 43.4<sup>+7.9</sup><sub>&minus;8.3</sub> km s<sup>&minus;1</sup> Mpc<sup>&minus;1</sup>, &nbsp;&nbsp;&nbsp; &mu;<sub>&gamma;'</sub> = 2.00 &plusmn; 0.06</div>
<p>under the SLACS prior (3.04&sigma; from <i>Planck</i> 2018, Planck Collaboration 2020, and 3.73&sigma; from SH0ES, Riess et al. 2022; flat prior 32.0<sup>+10.1</sup><sub>&minus;6.1</sub> km s<sup>&minus;1</sup> Mpc<sup>&minus;1</sup>, vs. a naive &gamma;'=2, &kappa;<sub>ext</sub>=0 SIE baseline biased high at 84.1<sup>+2.6</sup><sub>&minus;2.4</sub> by unmodeled group convergence, Collett &amp; Cunnington 2016). Marginalizing &Omega;<sub>m</sub> ~ <i>N</i>(0.315, 0.007<sup>2</sup>) shifts the Tier-2 posterior by &lt;0.1 km s<sup>&minus;1</sup> Mpc<sup>&minus;1</sup>. The low joint median is driven primarily by SDSS J1335+0118 (30.7<sup>+7.4</sup><sub>&minus;5.9</sub> km s<sup>&minus;1</sup> Mpc<sup>&minus;1</sup>), where sparse 37-epoch <i>Gaia</i> sampling yields &Delta;<i>t</i><sub>AB</sub> = +82.1 &plusmn; 9.0 d compared to 56.0 &plusmn; 5.9 d from 9-yr COSMOGRAIL monitoring (Millon et al. 2020), and where strong external shear from the nearby Abell 1763&ndash;1770 supercluster (<i>z</i> = 0.228; Oguri et al. 2004; Eigenbrod et al. 2006) is unconstrained by a 2-image point-source model (noting that any additional positive line-of-sight convergence &kappa;<sub>ext</sub> &gt; 0 from the supercluster would lower <i>H</i><sub>0</sub> further via (1 &minus; &kappa;<sub>ext</sub>)). By contrast, J0504&minus;2446 (71.1<sup>+26.9</sup><sub>&minus;30.0</sub>), J1206&minus;2543 (70.3<sup>+32.0</sup><sub>&minus;24.7</sub>), and 4-image quad 2M1134&minus;2103 (88.2<sup>+27.6</sup><sub>&minus;25.8</sub> km s<sup>&minus;1</sup> Mpc<sup>&minus;1</sup>) all lie squarely in concordance with <i>Planck</i> and SH0ES.</p>

<figure class="fullwidth">
  <img src="figures/fig8_j0504_einstein_ring.png" alt="J0504-2446 HST Einstein ring EPL+Shear model" />
  <figcaption><strong>Figure 8.</strong> Pixel-level HST ACS/WFC F814W Einstein-ring (<code>EPL+Shear</code> + PSF-convolved S&eacute;rsic host) model for J0504&minus;2446 (<code>einstein_ring.py</code>). Forward ray-tracing with PSF resolution-element weighting (1/&radic;<i>A</i><sub>PSF</sub>) and 2 mas <i>Gaia</i> astrometry recovers <code>RingSNR</code> = 75.6, &theta;<sub>E</sub> = 1.117'', <i>q</i><sub>mass</sub> = 0.450, PA<sub>mass</sub> = 157.7&deg; (within 2.4&deg; of the spiral disk light PA 155.3&deg;), exact parities <code>(SADDLE, MINIMUM)</code>, and &Delta;&phi;<sub>AB</sub> = &minus;0.403, tightening the 2-image quadrupole floor from 18% to 10%.</figcaption>
</figure>

<p>To decompose these systematics directly, we implemented pixel-level HST Einstein-ring modeling (<code>einstein_ring.py</code>, <code>gravlens-rubin fit-einstein-rings</code>; Figure 8). On J0504&minus;2446, tightening the quadrupole floor from 18% to 10% raises the 6-lens posterior to <i>H</i><sub>0</sub> = 44.9<sup>+7.7</sup><sub>&minus;9.6</sub> km s<sup>&minus;1</sup> Mpc<sup>&minus;1</sup>. Substituting the published 9-yr COSMOGRAIL delay (56.0 &plusmn; 5.9 d) on SDSS J1335+0118 shifts the 6-lens posterior to <i>H</i><sub>0</sub> = 53.1<sup>+6.8</sup><sub>&minus;6.5</sub> km s<sup>&minus;1</sup> Mpc<sup>&minus;1</sup> (2.09&sigma; from Planck 2018), while the 5-lens leave-one-out sample without SDSS J1335+0118 yields <i>H</i><sub>0</sub> = 57.8<sup>+8.5</sup><sub>&minus;7.7</sub> km s<sup>&minus;1</sup> Mpc<sup>&minus;1</sup> (&mu;<sub>&gamma;'</sub> = 2.01 &plusmn; 0.06), within 1.12&sigma; of <i>Planck</i> 2018 and 1.78&sigma; of SH0ES.</p>

<h2>6. Operational Daily Rubin LSST Watchlist</h2>
<p>To capture Year-1 Rubin forced photometry as it arrives, we deployed an automated daily monitor (<code>gravlens-rubin watch-rubin</code>) over a 35-target master watchlist comprising all 22 blindly recovered published lenses and 13 follow-up dossiers. Each poll diffs live Fink LSST <code>diaSource</code> and forced-photometry counts against persisted state, selectively re-fits the 12-year <i>Gaia</i>+Rubin GP only on systems that gained new epochs, and writes a Markdown digest routed through the low-tier <code>routine_summary</code> model policy. Our initial live poll tracks 10 Rubin-active systems, led by DES J0407&minus;5006 (10 alerts, 51 forced-photometry epochs) and 8 live-active follow-up dossiers including Dossier #13 (DR4Gaia235612.354&minus;053445.41, <i>z</i><sub>qsoc</sub> = 1.508).</p>

<h2>7. Conclusions</h2>
<p>Combining public <i>Gaia</i> DR4 <code>GravLens</code> epoch photometry, Fink LSST alerts, DESI Legacy Survey DR10 imaging, and archival HST cutouts recovers 22 published Southern strongly lensed quasars blindly, delivers five first-ever cosmological time delays (plus a tentative delay on Benchmark #42), confirms a new strong lens (DR4Gaia055735.500&minus;295936.06 via HST ACS/WFC F814W PSF subtraction at calibrated SNR = +28.1), completes 4-image HST <code>EPL+Shear</code> inversions across six Southern quads, and yields a two-tier hierarchical constraint of <i>H</i><sub>0</sub> = 37.6<sup>+7.1</sup><sub>&minus;6.2</sub> km s<sup>&minus;1</sup> Mpc<sup>&minus;1</sup> (Tier-1 Spec-<i>z</i><sub>d</sub> Gold, <i>N</i> = 2) and <i>H</i><sub>0</sub> = 43.4<sup>+7.9</sup><sub>&minus;8.3</sub> km s<sup>&minus;1</sup> Mpc<sup>&minus;1</sup> (Tier-2 Full Clean, <i>N</i> = 6, 8 delays), with J0504&minus;2446, J1206&minus;2543, and 2M1134&minus;2103 individually consistent with concordance cosmology. Spectroscopic confirmation of Dossiers #8&ndash;#13, execution of HST Snapshot Program 17308 on GraL J0045&minus;3937 and J0209&minus;3841, pixel-level Einstein-ring modeling on HST doubles, and accumulating Year-1 Rubin <i>ugrizy</i> forced photometry will tighten both individual delay errors and the hierarchical <i>H</i><sub>0</sub> constraint without proprietary monitoring campaigns.</p>

<h2>Acknowledgments &amp; Generative AI Disclosure</h2>
<p>This work has made use of data from the European Space Agency (ESA) mission <i>Gaia</i> (https://www.cosmos.esa.int/gaia), processed by the <i>Gaia</i> Data Processing and Analysis Consortium (DPAC), alongside public data from the Vera C. Rubin Observatory via the Fink alert broker, the DESI Legacy Imaging Surveys (DR10), <code>unWISE</code>, and the Mikulski Archive for Space Telescopes (MAST; <i>Hubble Space Telescope</i>). Software used in this study includes <code>Python 3.12</code>, <code>JAX</code>, <code>tinygp</code>, <code>NumPy</code>, <code>SciPy</code>, <code>Astropy</code>, <code>Matplotlib</code>, and <code>pytest</code>.</p>
<p><strong>Generative AI Disclosure:</strong> During the preparation of this work, the author used Google Antigravity powered by Google Gemini models to assist with pipeline software engineering (<code>Python</code>/<code>JAX</code> implementation and visualization scripts), archival literature synthesis, and manuscript drafting and editing, as well as <code>gemini-embedding-2</code> and <code>gemini-decision-1</code> for optional multimodal cutout triage. No generative model was used to compute physical time delays, gravitational-lens mass models, external convergences, or cosmological posteriors. All numerical algorithms, catalogs, figures, and bibliographic references were independently verified via 45 deterministic <code>pytest</code> unit tests and full-text citation checks against primary sources. The author reviewed and edited all code, text, figures, and data, and takes full responsibility for the content of this paper.</p>

<h2>References</h2>
<div class="refs">
  <p>Birrer, S., Shajib, A. J., Galan, A., et al. 2020, A&amp;A, 643, A165</p>
  <p>Collett, T. E., &amp; Cunnington, S. D. 2016, MNRAS, 462, 3255</p>
  <p>Dey, A., Schlegel, D. J., Lang, D., et al. 2019, AJ, 157, 168</p>
  <p>Eigenbrod, A., Courbin, F., Meylan, G., Vuissoz, C., &amp; Magain, P. 2006, A&amp;A, 451, 759</p>
  <p>Galluccio, L., Delchambre, L., &amp; Gaia Collaboration 2026, arXiv:2612.05683v1 (https://arxiv.org/abs/2612.05683v1)</p>
  <p>Kochanek, C. S. 2002, ApJ, 578, 25</p>
  <p>Kormann, R., Schneider, P., &amp; Bartelmann, M. 1994, A&amp;A, 284, 285</p>
  <p>Krone-Martins, A., Graham, M. J., Stern, D., et al. 2019, arXiv:1912.08977</p>
  <p>Laguna-Miralles, J., Belokurov, V., Cranmer, M., Price, J., &amp; Koposov, S. E. 2026, arXiv:2611.38153v1 (https://arxiv.org/abs/2611.38153v1)</p>
  <p>Millon, M., Courbin, F., Bonvin, V., et al. 2020, A&amp;A, 640, A105</p>
  <p>M&ouml;ller, A., Peloton, J., Ishida, E. E. O., et al. 2021, MNRAS, 501, 3272</p>
  <p>Oguri, M., Inada, N., Castander, F. J., et al. 2004, PASJ, 56, 399</p>
  <p>Planck Collaboration, Aghanim, N., et al. 2020, A&amp;A, 641, A6</p>
  <p>Riess, A. G., Yuan, W., Macri, L. M., et al. 2022, ApJL, 934, L7</p>
  <p>Rusu, C. E., Berghea, C. T., Fassnacht, C. D., et al. 2019, MNRAS, 486, 4987</p>
  <p>Temple, M. J., &amp; Lister, P. N. 2026, MNRAS (doi:10.1093/mnras/stag2112; https://arxiv.org/abs/2611.07161v1)</p>
  <p>Tessore, N., &amp; Metcalf, R. B. 2015, A&amp;A, 580, A79</p>
  <p>Zhou, R., Newman, J. A., Mao, Y.-Y., et al. 2021, MNRAS, 501, 3309</p>
</div>

</div>
</body>
</html>
"""


def main() -> None:
    HTML_OUT.write_text(HTML_DOC, encoding="utf-8")
    chrome = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
    edge = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
    browser = chrome if chrome.exists() else edge
    if not browser.exists():
        raise RuntimeError("Neither Chrome nor Edge found for headless PDF rendering.")
    cmd = [
        str(browser),
        "--headless=new",
        "--no-sandbox",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={PDF_OUT}",
        HTML_OUT.resolve().as_uri(),
    ]
    subprocess.run(cmd, check=True)
    HTML_OUT.unlink(missing_ok=True)
    print(f"Rendered {PDF_OUT} ({PDF_OUT.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
