# Bayesian Retrieval of Exoplanet Atmospheric Composition

**Author:** Srikanth

## Overview
Transmission spectroscopy probes the chemical composition, thermal structure, and aerosol properties of transiting exoplanet atmospheres by measuring wavelength-dependent variations in transit depth \((R_p(\lambda) / R_\star)^2\) as starlight filters through the planetary limb. Because spectroscopic observations contain overlapping molecular absorption bands and observational noise, **Bayesian atmospheric retrieval** couples a parameterized 1D radiative transfer forward model with stochastic sampling (MCMC / Nested Sampling) to infer posterior probability distributions over atmospheric parameters.

This repository implements a forward transmission spectrum model and Bayesian retrieval pipeline spanning **0.35 µm to 5.3 µm** (covering optical Rayleigh scattering through near- and mid-infrared molecular bands accessible to **JWST NIRISS/NIRSpec/MIRI**), validating parameter recovery against known ground-truth values for a hot-Jupiter-like atmosphere.

---

## Key Simulation & Retrieval Results

### 1. Posterior Parameter Recovery (7-Parameter Retrieval)
Comparing marginalized posterior distributions against injected ground-truth values (dashed vertical lines in the posterior corner/histogram plot):

| Parameter | Physical Meaning | Ground Truth | Retrieved Posterior Behavior |
| :--- | :--- | :--- | :--- |
| **T [K]** | Isothermal limb temperature | **1400 K** | Tightly constrained Gaussian peak centered at **~1400 K** (σ ≈ 25 K) |
| **\(R_{10\text{bar}}\) [\(R_J\)]** | Planetary radius at 10 bar reference pressure | **1.330 \(R_J\)** | Well-constrained distribution centered near **~1.3303 \(R_J\)** (\(\sigma \approx 0.0008\ R_J\)) |
| **\(\log_{10} X_{\text{H}_2\text{O}}\)** | Water vapor volume mixing ratio | **−3.30** | Strongly detected; sharp posterior peak centered near **~−3.32** |
| **\(\log_{10} X_{\text{CH}_4}\)** | Methane volume mixing ratio | **−6.00** | Bounded trace-abundance constraint peaking near **~−5.92** |
| **\(\log_{10} X_{\text{CO}}\)** | Carbon monoxide volume mixing ratio | **−3.50** | Well-constrained Gaussian posterior centered at **~−3.52** |
| **\(\log_{10} X_{\text{CO}_2}\)** | Carbon dioxide volume mixing ratio | **−5.50** | Sharp detection peak near **~−5.65** driven by the prominent **4.3–4.8 µm** absorption band |
| **\(\log_{10} P_{\text{cloud}}\) [Pa]** | Gray cloud-top deck pressure | **4.50** (≈ 0.32 bar) | Asymmetric posterior peaking near **~4.3** with a high-pressure tail up to **6.0**, reflecting the classic cloud-deck / reference-radius degeneracy once the cloud deck sits below the optical photosphere |

### 2. Transmission Spectrum Fit & Credible Intervals (`0.35 – 5.3 µm`)
* **Optical Rayleigh Slope (`< 0.85 µm`):** Captures the downward scattering slope from **~1.515%** at 0.35 µm down to a continuum minimum of **~1.458%** near 0.85 µm.
* **Near-Infrared H₂O Bandheads (`0.9 – 3.5 µm`):** Reproduces the characteristic water vapor absorption peaks at **~0.95 µm**, **~1.15 µm**, **~1.4 µm**, **~1.9 µm**, and the broad **2.7–3.0 µm** complex reaching **~1.605%** transit depth.
* **Mid-Infrared CO₂ & CO Features (`4.0 – 5.3 µm`):** Accurately fits the deep spectral window near **3.85 µm** (**~1.460%**) followed by the strong CO₂/CO absorption feature peaking near **4.6–4.8 µm** (**~1.584%**), with the **95% credible interval** tightly bracketing the synthetic observations across the entire bandpass.

---

## Methodology & Pipeline Architecture
1. **1D Radiative Transfer Forward Model:** Computes hydrostatic pressure-altitude grids, slant optical depths \(\tau(\lambda, b)\) across impact parameters, collision-induced absorption (H₂–H₂, H₂–He), Rayleigh scattering, gray cloud opacity, and molecular cross-sections (H₂O, CH₄, CO, CO₂).
2. **Synthetic Observation Generator:** Convolves high-resolution model spectra onto realistic instrumental wavelength bins (`0.35 – 5.3 µm`) and adds Gaussian measurement uncertainties.
3. **Bayesian Inference Engine:** Evaluates log-likelihood \(\ln \mathcal{L} = -\frac{1}{2} \sum [(D_i - M_i(\theta))/\sigma_i]^2\) under uniform/log-uniform priors using Markov Chain Monte Carlo (MCMC) / Nested Sampling to generate posterior samples and median/credible spectral envelopes.

---

## Repository Structure
```text
├── src/
│   ├── forward_model.py     # 1D hydrostatic atmosphere & slant-path radiative transfer
│   ├── opacities.py         # Molecular cross-sections (H2O, CH4, CO, CO2), CIA, and Rayleigh scattering
│   ├── retrieval.py         # Log-likelihood, priors, and MCMC / nested sampling driver
│   └── plotting.py          # Posterior histogram grid and median/95% credible spectrum plots
├── results/
│   ├── posteriors.png       # Marginalized 1D posterior distributions vs. true parameters
│   └── spectrum_fit.png     # Observed transit spectrum with median model and 95% credible band
├── main.py                  # End-to-end synthetic retrieval workflow
└── requirements.txt         # Python dependencies (NumPy, SciPy, Matplotlib, emcee/dynesty)
```


python main.py
```
