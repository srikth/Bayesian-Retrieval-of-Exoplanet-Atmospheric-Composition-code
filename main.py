
import argparse

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import dynesty
from dynesty import utils as dyfunc

# ---------- constants (SI) ----------
K_B, AMU, G = 1.380649e-23, 1.66054e-27, 6.6743e-11
R_JUP, M_JUP, R_SUN = 7.1492e7, 1.898e27, 6.957e8

# ---------- system (HD 209458 b-like; edit for your target) ----------
M_PLANET = 0.69 * M_JUP
R_STAR = 1.16 * R_SUN
P_REF, P_TOP, P_BOTTOM = 1e6, 1e-3, 1e6      # Pa
N_LAYERS = 80

MOLECULES = ["H2O", "CH4", "CO", "CO2"]
MASS = {"H2O": 18.02, "CH4": 16.04, "CO": 28.01, "CO2": 44.01}

# name: (min, max, synthetic truth, plot label). All priors are uniform.
PARAMS = {
    "T":       (500.0, 2500.0, 1400.0, "T [K]"),
    "Rp":      (1.15, 1.50, 1.33, r"$R_{10bar}$ [$R_J$]"),
    "log_H2O": (-12.0, -1.0, -3.3, "log H2O"),
    "log_CH4": (-12.0, -1.0, -6.0, "log CH4"),
    "log_CO":  (-12.0, -1.0, -3.5, "log CO"),
    "log_CO2": (-12.0, -1.0, -5.5, "log CO2"),
    "log_Pc":  (-1.0, 6.0, 4.5, "log P_cloud [Pa]"),
}

# (centre [um], Gaussian width [um], peak cross section [m^2 per molecule])
BANDS = {
    "H2O": [(0.94, .03, 3e-27), (1.14, .05, 2e-26), (1.40, .08, 1e-25),
            (1.88, .10, 1.5e-25), (2.70, .22, 4e-25)],
    "CH4": [(1.67, .07, 5e-26), (2.30, .12, 8e-26), (3.33, .18, 8e-25)],
    "CO":  [(1.57, .04, 1e-27), (2.34, .08, 2e-26), (4.67, .20, 2e-25)],
    "CO2": [(2.00, .05, 8e-27), (2.75, .07, 1e-25), (4.30, .13, 2e-24)],
}


def cross_sections(wl):
    """Toy cross sections [m^2], shape (n_molecule, n_wavelength)."""
    sig = np.full((len(MOLECULES), wl.size), 1e-32)
    for i, mol in enumerate(MOLECULES):
        for centre, width, peak in BANDS[mol]:
            sig[i] += peak * np.exp(-0.5 * ((wl - centre) / width) ** 2)
    return sig


def forward_model(theta, wl, sigma_mol, exclude=None):
    """Return transit depth (Rp/Rs)^2 at each wavelength.

    theta is a dict of parameters; `exclude` removes one molecule.
    """
    T, r_ref = theta["T"], theta["Rp"] * R_JUP
    x = np.array([0.0 if m == exclude else 10.0 ** theta[f"log_{m}"]
                  for m in MOLECULES])
    x_bg = 1.0 - x.sum()
    if x_bg < 0.5:                       # must remain H2/He dominated
        return None
    x_h2, x_he = 0.854 * x_bg, 0.146 * x_bg
    mu = (2.016 * x_h2 + 4.003 * x_he
          + sum(x[i] * MASS[m] for i, m in enumerate(MOLECULES)))

    # The cloud deck (or the model base) is the lower, opaque boundary
    p_base = min(10.0 ** theta["log_Pc"], P_BOTTOM)
    p = np.logspace(np.log10(p_base), np.log10(P_TOP), N_LAYERS + 1)

    # Hydrostatic equilibrium with g = GM/r^2
    inv_r = 1.0 / r_ref - K_B * T * np.log(P_REF / p) / (mu * AMU * G * M_PLANET)
    if np.any(inv_r <= 0):
        return None
    r = 1.0 / inv_r

    p_mid = np.sqrt(p[:-1] * p[1:])
    n = p_mid / (K_B * T)                # total number density per layer

    # Extinction coefficient [1/m], shape (layer, wavelength)
    rayleigh = 2.3e-31 * (wl / 0.55) ** -4        # H2 cross section, m^2
    sigma_eff = x @ sigma_mol + x_h2 * rayleigh
    alpha = n[:, None] * sigma_eff[None, :]

    # Chord lengths: ray with impact parameter b[i] through shell j
    b = 0.5 * (r[:-1] + r[1:])
    outer = np.sqrt(np.clip(r[1:][None, :] ** 2 - b[:, None] ** 2, 0, None))
    inner = np.sqrt(np.clip(r[:-1][None, :] ** 2 - b[:, None] ** 2, 0, None))
    ds = 2.0 * (outer - inner)

    tau = ds @ alpha
    annulus = 2.0 * b * np.diff(r)
    area = r[0] ** 2 + annulus @ (1.0 - np.exp(-tau))
    return area / R_STAR ** 2


def make_synthetic(noise=50e-6, seed=42):
    wl = np.logspace(np.log10(0.35), np.log10(5.3), 160)
    truth = {k: v[2] for k, v in PARAMS.items()}
    depth = forward_model(truth, wl, cross_sections(wl))
    depth = depth + np.random.default_rng(seed).normal(0, noise, wl.size)
    return wl, depth, np.full(wl.size, noise), truth


def retrieve(wl, depth, err, exclude=None, nlive=400, seed=1):
    """Run nested sampling. Returns (names, equal-weight samples, lnZ, lnZ_err)."""
    sigma_mol = cross_sections(wl)
    names = [k for k in PARAMS if k != f"log_{exclude}"]
    lo = np.array([PARAMS[k][0] for k in names])
    hi = np.array([PARAMS[k][1] for k in names])
    norm = -0.5 * np.sum(np.log(2 * np.pi * err ** 2))

    def prior_transform(u):
        return lo + u * (hi - lo)

    def log_likelihood(v):
        theta = dict(zip(names, v))
        if exclude:
            theta[f"log_{exclude}"] = -99.0
        model = forward_model(theta, wl, sigma_mol, exclude)
        if model is None:
            return -1e100
        return norm - 0.5 * np.sum(((depth - model) / err) ** 2)

    rng = np.random.default_rng(seed)
    sampler = dynesty.NestedSampler(log_likelihood, prior_transform, len(names),
                                    nlive=nlive, sample="rslice", rstate=rng)
    sampler.run_nested(dlogz=0.5, print_progress=False)
    res = sampler.results
    weights = np.exp(res.logwt - res.logz[-1])
    weights /= weights.sum()
    samples = dyfunc.resample_equal(res.samples, weights, rstate=rng)
    return names, samples, res.logz[-1], res.logzerr[-1]


def summarise(names, samples, truth=None):
    print(f"\n{'parameter':<10}{'median':>10}{'-1sig':>9}{'+1sig':>9}"
          + (f"{'truth':>9}" if truth else ""))
    for i, k in enumerate(names):
        q16, q50, q84 = np.percentile(samples[:, i], [16, 50, 84])
        line = f"{k:<10}{q50:>10.3f}{q50 - q16:>9.3f}{q84 - q50:>9.3f}"
        if truth:
            line += f"{truth[k]:>9.3f}"
        print(line)


def plot(wl, depth, err, names, samples, truth=None):
    sigma_mol = cross_sections(wl)
    rng = np.random.default_rng(0)
    draws = samples[rng.choice(len(samples), min(300, len(samples)), replace=False)]
    models = np.array([forward_model(dict(zip(names, d)), wl, sigma_mol) for d in draws])
    lo, med, hi = np.percentile(models, [2.5, 50, 97.5], axis=0)

    plt.figure(figsize=(10, 4.5))
    plt.errorbar(wl, depth * 100, err * 100, fmt=".k", alpha=.5, label="data")
    plt.fill_between(wl, lo * 100, hi * 100, alpha=.35, label="95% credible")
    plt.plot(wl, med * 100, label="median model")
    plt.xlabel("wavelength [µm]")
    plt.ylabel("transit depth [%]")
    plt.legend()
    plt.tight_layout()
    plt.savefig("retrieval_spectrum.png", dpi=150)

    fig, axes = plt.subplots(2, 4, figsize=(13, 6))
    for i, (ax, k) in enumerate(zip(axes.flat, names)):
        ax.hist(samples[:, i], bins=40, density=True)
        if truth:
            ax.axvline(truth[k], color="k", ls="--")
        ax.set_xlabel(PARAMS[k][3])
        ax.set_yticks([])
    for ax in axes.flat[len(names):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig("retrieval_posteriors.png", dpi=150)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", help="CSV: wavelength_um,depth,sigma (header row)")
    ap.add_argument("--compare", action="store_true",
                    help="Bayes factor for each molecule")
    ap.add_argument("--nlive", type=int, default=400)
    args = ap.parse_args()

    if args.data:
        wl, depth, err = np.loadtxt(args.data, delimiter=",", skiprows=1, unpack=True)
        truth = None
    else:
        wl, depth, err, truth = make_synthetic()

    names, samples, lnz, lnz_err = retrieve(wl, depth, err, nlive=args.nlive)
    summarise(names, samples, truth)
    print(f"\nln Z (full model) = {lnz:.2f} +/- {lnz_err:.2f}")
    plot(wl, depth, err, names, samples, truth)

    if args.compare:
        print("\nMolecule   ln B (with / without)")
        for mol in MOLECULES:
            lnz_wo = retrieve(wl, depth, err, exclude=mol, nlive=args.nlive)[2]
            print(f"{mol:<10}{lnz - lnz_wo:>8.2f}")
        print("Rough guide: <1 inconclusive, 1-2.5 weak, 2.5-5 moderate, >5 strong")


if __name__ == "__main__":
    main()
