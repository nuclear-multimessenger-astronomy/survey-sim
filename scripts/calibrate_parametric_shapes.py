"""Reproduce the light-curve shape tables used by survey-sim's parametric SN populations.

Prints:
  1. SALT3_R_SHAPES (src/population/generator.rs): Bazin and Villar fits to SALT3 (c = 0) in
     rest-frame LSST r on an x1 grid, by continuation in x1 from x1 = 0.
  2. IBC_V19_VILLAR: Villar fits to the Vincenzi et al. (2019) templates of SN 2007Y, SN 2008D and
     SN 2007gr.
  3. The power laws in piro2021_r_band_half_times (src/lightcurve/parametric.rs): r-band half-light
     times of fiesta's analytic Piro (2021) ShockCoolingModel against the envelope diffusion time,
     over draws from SupernovaIIbPopulation's prior.

Conventions: fits are least squares in ln flux over the points above 2% of peak; the template start
(SALT3: -20 d from B maximum; v19: about -19.5 d) is taken as the explosion. The Villar and Bazin
shapes are lightcurve-fitting's (`villar_flux_eval`, `bazin_flux_eval`).

Needs sncosmo (SALT3 and v19 templates are fetched into its cache on first use) and fiesta.
"""
import numpy as np
from scipy.optimize import least_squares


def villar(p, t):
    ln_a, beta, ln_g, t0, ln_tr, ln_tf = p
    g, tr, tf = np.exp(ln_g), np.exp(ln_tr), np.exp(ln_tf)
    ph = t - t0
    sig = 1 / (1 + np.exp(-ph / tr))
    w = 1 / (1 + np.exp(-10 * (ph - g)))
    return np.exp(ln_a) * sig * ((1 - w) * (1 - beta * ph) + w * (1 - beta * g) * np.exp((g - ph) / tf))


def bazin(p, t):
    ln_a, t0, ln_tr, ln_tf = p
    return np.exp(ln_a) * np.exp(-(t - t0) / np.exp(ln_tf)) / (1 + np.exp(-(t - t0) / np.exp(ln_tr)))


V_LO = [-5, 0, np.log(0.5), -60, np.log(0.05), np.log(0.5)]
V_HI = [5, 0.05, np.log(200), 60, np.log(60), np.log(400)]
B_LO = [-5, -60, np.log(0.05), np.log(0.5)]
B_HI = [5, 60, np.log(60), np.log(400)]


def fit(model, t, f, p0, lo, hi, floor=0.02):
    sel = f > floor
    r = least_squares(lambda p: np.log(np.clip(model(p, t[sel]), 1e-30, None)) - np.log(f[sel]), p0,
                      bounds=(lo, hi), x_scale="jac")
    return r.x, np.sqrt(np.mean(r.fun ** 2)) * 2.5 / np.log(10)


def template_lc(source, params, tmin, tmax):
    import sncosmo
    m = sncosmo.Model(source=source)
    m.set(z=0.0, **params)
    t = np.arange(max(tmin, m.mintime()), min(tmax, m.maxtime()), 0.25)
    f = m.bandflux("lsstr", t)
    return t, f / f.max()


def best_villar(t, f, t0_guess, tf_guess, beta0, tr0):
    # several plateau-duration starts; the fit has local minima in (beta, gamma)
    fits = [fit(villar, t, f, [0, beta0, np.log(g0), t0_guess, np.log(tr0), np.log(tf_guess)], V_LO, V_HI)
            for g0 in (5, 12, 25, 40)]
    return min(fits, key=lambda r: r[1])


def salt3_table():
    print("SALT3 (c = 0), LSST r: x1, Bazin trise, tfall, Villar tau_rise, tau_fall, gamma | beta, rms V / B")
    order = [0.0] + [x for k in range(1, 7) for x in (0.5 * k, -0.5 * k)]
    sol = {}
    for x1 in order:
        t, f = template_lc("salt3", dict(x0=1, x1=x1, c=0.0), -20, 80)
        if x1 == 0.0:
            pv, rv = best_villar(t, f, 0.0, 25.0, 0.005, 2.4)
        else:
            pv, rv = fit(villar, t, f, sol[round(x1 - 0.5 * np.sign(x1), 2)][0], V_LO, V_HI)
        pb, rb = fit(bazin, t, f, [0, t[np.argmax(f)] - 5, np.log(3), np.log(20)], B_LO, B_HI)
        sol[x1] = (pv, rv, pb, rb)
    for x1 in sorted(sol):
        pv, rv, pb, rb = sol[x1]
        print(f"    [{x1:.1f}, {np.exp(pb[2]):.3f}, {np.exp(pb[3]):.2f}, {np.exp(pv[4]):.3f}, {np.exp(pv[5]):.2f}, "
              f"{np.exp(pv[2]):.2f}],  // beta {pv[1]:.1e}, rms {rv:.3f} / {rb:.3f} mag")


def ibc_table():
    print("v19 stripped-envelope templates, LSST r: beta, gamma, t0, tau_rise, tau_fall | rms")
    for sn in ("2007y", "2008d", "2007gr"):
        t, f = template_lc(f"v19-{sn}", {}, -40, 100)
        pv, rv = best_villar(t, f, t[np.argmax(f)] - 10, 40.0, 0.01, 3.0)
        print(f"    [{pv[1]:.5f}, {np.exp(pv[2]):.2f}, {pv[3] - t[0]:.4g}, {np.exp(pv[4]):.4g}, {np.exp(pv[5]):.4g}],"
              f"  // SN {sn.upper()}, rms {rv:.3f} mag")


def piro_half_times(n_draw=3000, seed=1):
    import jax
    import jax.numpy as jnp
    jax.config.update("jax_enable_x64", True)
    from fiesta.inference.analytical_models.shock_powered_models import ShockCoolingModel
    model = ShockCoolingModel(["lsstr"], times=jnp.geomspace(1e-3, 40, 4000))
    rng = np.random.default_rng(seed)
    l_m = np.log10(np.exp(rng.uniform(np.log(0.01), np.log(0.3), n_draw)))
    l_r = np.log10(np.exp(rng.uniform(np.log(30), np.log(500), n_draw)))
    l_e = np.clip(rng.normal(51, 0.2, n_draw), 50.5, 51.5)
    n, d, kap, c, msun = 10.0, 1.1, 0.2, 2.998e10, 1.989e33
    k = (n - 3) * (3 - d) / (4 * np.pi * (n - d))
    v_t = np.sqrt((n - 5) * (5 - d) / ((n - 3) * (3 - d)) * 2 * 10 ** l_e / (10 ** l_m * msun))
    t_d = np.sqrt(3 * kap * k * 10 ** l_m * msun / ((n - 1) * v_t * c)) / 86400
    pred = jax.jit(jax.vmap(lambda a, b, e: model.predict(
        {"log10_Menv": a, "log10_Renv": b, "log10_Ee": e, "luminosity_distance": 1e-5, "redshift": 0.0})[1]["lsstr"]))
    mags = np.asarray(pred(jnp.array(l_m), jnp.array(l_r), jnp.array(l_e)))
    t = np.asarray(model.times)
    rise, fade = [], []
    for mg in mags:
        kp = np.argmin(mg)
        f = 10 ** (-0.4 * (mg - mg[kp]))
        up, dn = np.where(f[:kp] < 0.5)[0], np.where(f[kp:] < 0.5)[0]
        rise.append(t[kp] - t[up[-1]] if len(up) else np.nan)
        fade.append(t[kp + dn[0]] - t[kp] if len(dn) else np.nan)
    rise, fade = np.array(rise), np.array(fade)
    ok = np.isfinite(rise) & np.isfinite(fade)
    for name, y in (("t_half_rise", rise), ("t_half_fade", fade)):
        p = np.polyfit(np.log(t_d[ok]), np.log(y[ok]), 1)
        scatter = np.std(np.log(y[ok]) - np.polyval(p, np.log(t_d[ok])))
        print(f"{name} = {np.exp(p[1]):.3f} t_d^{p[0]:.3f}   (scatter {scatter:.3f} in ln, {ok.sum()} draws)")


if __name__ == "__main__":
    salt3_table()
    ibc_table()
    piro_half_times()
