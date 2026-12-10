# Lightcurve Models

survey-sim supports three categories of lightcurve models, all implementing the `LightcurveModel` trait.

## LightcurveModel Trait

```rust
pub trait LightcurveModel: Send + Sync {
    fn evaluate(
        &self,
        instance: &TransientInstance,
        times_mjd: &[f64],
        bands: &[Band],
    ) -> Result<LightcurveEvaluation>;

    fn requires_gil(&self) -> bool { false }
}
```

Models receive a `TransientInstance` (redshift, distance, sky position, explosion time, physical parameters, extinction) and a list of observation times/bands. They return apparent magnitudes per band.

## Parametric Models (Rust-native)

The `ParametricModel` wraps the `lightcurve-fitting` crate's analytic templates:

1. Convert observer-frame MJD to rest-frame days since explosion
2. Evaluate flux via `eval_model_flux()`; curves for all analytic shapes (`Bazin`, `Villar`, `Tde`, `Afterglow`, `Arnett`, `Magnetar`, `ShockCooling`) are divided by their numerical/analytic peak and shifted to a 1% explosion onset when `t0` is omitted, so `peak_abs_mag` is the actual peak magnitude
3. Convert to absolute magnitude using `peak_abs_mag`
4. Apply distance modulus, K-correction, and extinction
5. Add per-band color offsets

Available templates: **MetzgerKN**, **Bazin**, **Villar**, **TDE**, **Afterglow**, **Arnett**, **Magnetar**, **ShockCooling**.

### Villar parameters

The Villar mapping reads each quantity either as log10 (the superphot+-style keys of `SupernovaIIPopulation`) or linear, in rest-frame days: `log10_A`/`A`, `beta` (plateau slope, fraction of A per day), `log10_gamma`/`gamma` (plateau duration), `t0` (sigmoid midpoint after explosion), `log10_tau_rise`/`tau_rise`, `log10_tau_fall`/`tau_fall`. The log10 key wins when both are given. Without `t0` the sigmoid starts at 1% at explosion. `beta` is capped at `0.9 / gamma`, so the plateau loses at most 90% of its flux and never reaches zero. Quantities given in neither form fall back to an SN II-like plateau, so every population evaluated with Villar stores its own shape:

| Population | Villar shape |
|---|---|
| `SupernovaIIPopulation` | superphot+-style priors (log10 keys) |
| `SupernovaIaPopulation` | SALT3 r-band fits as a function of `x1` (also Bazin `trise`, `tfall`) |
| `SupernovaIbcPopulation` | fits to the v19 templates of SN 2007Y, SN 2008D, SN 2007gr (one per instance) |
| `SupernovaIaxPopulation`, `CsmInteractionPopulation` | drawn rise time to peak, decline time, plateau slope and duration; `tau_rise` is solved so the peak falls at `t_rise` |

`scripts/calibrate_parametric_shapes.py` reproduces the template fits.

These models are fully parallel via Rayon (`requires_gil = false`).

## Blastwave Model (Rust-native)

The `BlastwaveModel` runs a full relativistic blast wave simulation for GRB afterglows using the [blastwave](https://github.com/nuclear-multimessenger-astronomy/blastwave) crate.

### Physics Pipeline

For each transient instance:

1. **Build jet configuration** --- top-hat angular profile with arcsinh-spaced grid (128 cells), ISM density, forward + reverse shock microphysics
2. **Solve hydrodynamics** --- finite-volume PDE with CFL-limited RK2, lateral spreading
3. **Solve reverse shock** --- coupled forward-reverse shock dynamics
4. **Configure afterglow radiation** --- synchrotron + self-absorption (`sync_ssa_smooth`)
5. **Compute luminosity** --- EATS integration at each observation time and frequency
6. **Convert to magnitudes** --- \(L_\nu \to F_\nu \to m_\mathrm{AB}\) with extinction

### Flux Conversion

Specific luminosity \(L_\nu\) (erg/s/Hz) from the EATS integral is converted to observed flux density:

\[
F_\nu = \frac{L_\nu \cdot (1 + z)}{4\pi d_L^2}
\]

Then to AB magnitude:

\[
m_\mathrm{AB} = -2.5 \log_{10}\left(\frac{F_\nu}{3631 \,\mathrm{Jy}}\right) = 23.9 - 2.5 \log_{10}(F_\mathrm{mJy})
\]

### Parameters

The blastwave model reads the following from `TransientInstance.model_params`:

| Key | Description | Units |
|-----|-------------|-------|
| `Eiso` | Isotropic equivalent energy | erg |
| `Gamma_0` | Initial bulk Lorentz factor | -- |
| `theta_v` | Viewing angle | rad |
| `logthc` | log10 of jet half-opening angle | rad |
| `logn0` | log10 of ISM number density | cm\(^{-3}\) |
| `logepse` | log10 of electron energy fraction | -- |
| `logepsB` | log10 of magnetic energy fraction | -- |
| `p` | Electron spectral index | -- |
| `av` | Host extinction \(A_V\) | mag |
| `p_rvs` | Reverse shock electron index | -- |
| `logepse_rvs` | log10 of RS electron energy fraction | -- |
| `logepsB_rvs` | log10 of RS magnetic energy fraction | -- |

### Band Frequencies

The model maps observation band names to frequencies (Hz). Default: `{"g": 6.3e14}` (Argus g-band).

```python
model = BlastwaveModel(
    radiation_model="sync_ssa_smooth",
    band_frequencies={"g": 6.3e14, "r": 4.8e14},
)
```

Available radiation models: `sync`, `sync_smooth`, `sync_ssa`, `sync_ssa_smooth`, `sync_dnp`, `sync_ssc`.

## Python Callback Models

Any Python object with a `.predict(params)` method can be used as a lightcurve model. The method receives a dictionary of parameters and must return `(times, {band: mags})`.

```python
class MyModel:
    def predict(self, params):
        z = params["redshift"]
        d_l = params["luminosity_distance"]
        times = params["_obs_times_mjd"]
        bands = params["_obs_bands"]
        # ... compute magnitudes ...
        return (times, {"g": mags_g, "r": mags_r})
```

### FiestaShockCoolingModel

Built-in analytical model adapter implementing the Piro (2021) piecewise shock-cooling solution for Type IIb supernovae. Wraps fiestaEM / JAX when installed, with automatic fallback to vectorized NumPy / pure-Python:

```python
from survey_sim.fiesta_shock_cooling_model import FiestaShockCoolingModel

model = FiestaShockCoolingModel(filters=["g", "r", "i"])
```

### FiestaCocoonModel

Built-in analytical adapter for relativistic shocked cocoons (Piro & Kollmeier 2018; Gottlieb et al. 2018). Wraps fiestaEM `ShockedCocoonModel` when JAX is installed, with an algebraic analytical fallback:

```python
from survey_sim.fiesta_cocoon_model import FiestaCocoonModel

model = FiestaCocoonModel(filters=["g", "r", "i"])
```

### FiestaCsmModel

Built-in analytical adapter for circumstellar interaction transients (Chevalier & Irwin 2011; Chatzopoulos et al. 2012). Wraps fiestaEM `CSMInteractionModel` when available, with an algebraic diffusion fallback:

```python
from survey_sim.fiesta_csm_model import FiestaCsmModel

model = FiestaCsmModel(filters=["g", "r", "i"])
```

!!! note "Performance & JAX/XLA Batching"
    Custom Python callbacks that only implement `.predict()` execute sequentially because CPython's [Global Interpreter Lock (GIL)](https://docs.python.org/3/glossary.html#term-global-interpreter-lock) allows only one Python thread at a time. The built-in `FiestaKNModel`, `FiestaAfterglowModel`, and `FiestaSALT3Model` adapters instead expose `batch_evaluate_arrays()`, passing contiguous NumPy columns into [JAX](https://docs.jax.dev/en/latest/) `jax.vmap`. Because [XLA](https://openxla.org/xla) compiles a separate kernel for every distinct array shape, `FiestaKNModel` pads batches to fixed power/tier buckets (`64, 256, 512, 2048`), evaluates spectral slices for `z <= 2.0`, and runs linear visit-time interpolation in GIL-free parallel Rust (`interpolate_batch_grids`). For maximum CPU throughput without JAX, prefer the native Rust models (`MetzgerKNModel`, `ParametricModel`, `BlastwaveModel`).

## Extinction

All models apply extinction from two sources:

- **Host galaxy**: \(A_\lambda^\mathrm{host} = A_V^\mathrm{host} \times R_\lambda\) using Cardelli et al. (1989) ratios
- **Milky Way**: \(A_\lambda^\mathrm{MW} = A_V^\mathrm{MW} \times R_\lambda\)

The extinction ratios \(R_\lambda = A_\lambda / A_V\) for standard bands:

| Band | \(R_\lambda\) |
|------|--------------|
| u | 1.56 |
| g | 1.31 |
| r | 1.00 |
| i | 0.75 |
| z | 0.55 |
| y | 0.47 |
| J | 0.29 |
| H | 0.18 |
| K | 0.11 |

Custom extinction coefficients can be defined in instrument YAML configurations.
