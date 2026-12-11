# Populations

survey-sim generates synthetic transient populations by drawing physical parameters from astrophysically motivated distributions. Each population implements the `PopulationGenerator` trait.

## PopulationGenerator Trait

```rust
pub trait PopulationGenerator: Send + Sync {
    fn generate(&self, n: usize, rng: &mut dyn RngCore) -> Vec<TransientInstance>;
    fn volumetric_rate(&self) -> f64;       // Gpc^-3 yr^-1
    fn transient_type(&self) -> TransientType;
}
```

All populations share the same sampling strategy for extrinsic parameters:

- **Redshift**: continuous [rejection sampling](https://en.wikipedia.org/wiki/Rejection_sampling) from \(dN/dz \propto dV/dz\) (exact comoving volume element without histogram binning; flat \(\Lambda\)CDM cosmology)
- **Sky position**: uniform on the sphere (isotropic)
- **Explosion time**: uniform within the survey's MJD range (plus any optional `pre_survey_padding_days`)
- **Milky Way extinction**: evaluated deterministically at `(ra, dec)` from an embedded all-sky [Planck Collaboration XI (2014)](https://ui.adsabs.harvard.edu/abs/2014A%26A...571A..11P/abstract) \(E(B-V)\) map with \(R_V = 3.1\) and [Cardelli, Clayton & Mathis (1989; CCM89)](https://ui.adsabs.harvard.edu/abs/1989ApJ...345..245C/abstract) band coefficients

## Built-in Populations

### KilonovaPopulation

[Metzger (2017)](https://ui.adsabs.harvard.edu/abs/2017LRR....20....3M/abstract) parametric kilonova model.

| Parameter | Distribution | Range |
|-----------|-------------|-------|
| `mej` | Log-uniform | \([10^{-3}, 0.1]\) M\(_\odot\) |
| `vej` | Gaussian | \(\mathcal{N}(0.2, 0.05)\), clipped \([0.05, 0.5]\) c |
| `kappa` | Log-uniform | \([0.5, 30]\) cm\(^2\)/g |
| `peak_abs_mag` | Gaussian | \(\mathcal{N}(-16, 1)\), clipped \(\pm 3\) |
| Host \(A_V\) | Disabled by default | `0.0` unless configured via `host_av_max > 0` |

```python
pop = KilonovaPopulation(rate=1000.0, z_max=0.3, peak_abs_mag=-16.0)
```

### FixedMetzgerKilonovaPopulation

Same 1-zone [Metzger (2017)](https://ui.adsabs.harvard.edu/abs/2017LRR....20....3M/abstract) blackbody ejecta model with fixed `(mej, vej, kappa)` while sampling redshift, sky position, explosion time, and optional host extinction.

```python
pop = FixedMetzgerKilonovaPopulation(mej=0.04, vej=0.15, kappa=5.0, rate=1000.0, z_max=0.3)
```

### Bu2026KilonovaPopulation

Two-component kilonova parameters matching the Bu2026 surrogate training bounds (for use with fiestaEM).

| Parameter | Distribution | Range |
|-----------|-------------|-------|
| `log10_mej_dyn` | Uniform | \([-4.0, -1.3]\) |
| `v_ej_dyn` | Uniform | \([0.12, 0.35]\) c |
| `Ye_dyn` | Uniform | \([0.15, 0.35]\) |
| `log10_mej_wind` | Uniform | \([-4.0, -0.56]\) |
| `v_ej_wind` | Uniform | \([0.05, 0.15]\) c |
| `Ye_wind` | Uniform | \([0.2, 0.4]\) |
| `inclination_EM` | \(\arccos(U(0,1))\) | \([0, \pi/2]\) rad |

```python
pop = Bu2026KilonovaPopulation(rate=1000.0, z_max=0.3)
```

### FixedBu2026KilonovaPopulation

Same as Bu2026 but with user-specified fixed physical parameters. Only redshift, sky position, explosion time, and extinction are randomized.

```python
pop = FixedBu2026KilonovaPopulation(
    log10_mej_dyn=-2.0, v_ej_dyn=0.2, ye_dyn=0.25,
    log10_mej_wind=-1.5, v_ej_wind=0.1, ye_wind=0.3,
    inclination_em=0.5,
    rate=1000.0, z_max=0.3,
)
```

### SupernovaIaPopulation

Type Ia supernovae with SALT2-like stretch and color parameters. The light-curve timescales for Bazin (the default) and Villar follow SALT3 r-band fits at the drawn `x1`.

| Parameter | Distribution | Range |
|-----------|-------------|-------|
| `x1` (stretch) | Gaussian | \(\mathcal{N}(0, 1)\), clipped \([-3, 3]\) |
| `c` (color) | Gaussian | \(\mathcal{N}(0, 0.1)\), clipped \([-0.3, 0.3]\) |
| `peak_abs_mag` | Gaussian | \(\mathcal{N}(-19.3, 0.15)\), clipped \(\pm 1\) |
| Host \(A_V\) | Gaussian | \(\mathcal{N}(0.2, 0.3)\), clipped \([0, 3]\) |

```python
pop = SupernovaIaPopulation(rate=30000.0, z_max=1.0, peak_abs_mag=-19.3)
```

### SupernovaIIPopulation

Type II supernovae with superphot+ / [Villar et al. (2019)](https://ui.adsabs.harvard.edu/abs/2019ApJ...884...83V/abstract) plateau priors ([Kenworthy et al. 2024](https://ui.adsabs.harvard.edu/abs/2024A%26A...691A.328K/abstract)).

| Parameter | Distribution | Range |
|-----------|-------------|-------|
| `log10_A` | Gaussian | \(\mathcal{N}(0.096, 0.058)\), clipped \([-0.3, 0.5]\) |
| `beta` | Gaussian | \(\mathcal{N}(0.008, 0.004)\), clipped \([0, 0.03]\) day\(^{-1}\) |
| `log10_gamma` | Gaussian | \(\mathcal{N}(1.43, 0.31)\), clipped \([0.0, 2.2]\) days |
| `log10_tau_rise` | Gaussian | \(\mathcal{N}(0.67, 0.43)\), clipped \([-1.5, 0.95]\) days |
| `log10_tau_fall` | Gaussian | \(\mathcal{N}(1.53, 0.30)\), clipped \([0.0, 2.5]\) days |
| `peak_abs_mag` | Gaussian | \(\mathcal{N}(-17, 0.8)\), clipped \(\pm 3\) |

```python
pop = SupernovaIIPopulation(rate=70000.0, z_max=0.5, peak_abs_mag=-17.0)
```

### FbotPopulation

Fast Blue Optical Transients (FBOTs) parameterized by Bazin rise/fade half-light times ([Ho et al. 2023, ApJ 949, 120](https://ui.adsabs.harvard.edu/abs/2023ApJ...949..120H/abstract)).

```python
pop = FbotPopulation(rate=65.0, z_max=0.3, peak_abs_mag=-18.7)
```

### SupernovaIIbPopulation

Type IIb supernovae with early shock-cooling optical/UV flash from stripped hydrogen envelopes (Piro 2021). Under `ParametricModel()` the light curve is a Bazin shape with half-light times derived from each instance's Piro (2021) diffusion time (see the SN IIb model page).

| Parameter | Distribution | Range |
|-----------|-------------|-------|
| `log10_Menv` | Uniform | \([-2.0, -0.5]\) \(M_\odot\) |
| `log10_Renv` | Uniform | \([1.48, 2.70]\) \(R_\odot\) |
| `log10_Ee` | Gaussian | \(\mathcal{N}(51.0, 0.2)\) erg |
| `peak_abs_mag` | Fixed / Default | \(-16.5\) mag |

```python
pop = SupernovaIIbPopulation(rate=1200.0, z_max=0.15, peak_abs_mag=-16.5)
```

### SupernovaIaxPopulation

Subluminous Type Iax white dwarf deflagrations with partial burning (Foley et al. 2013; Jha 2017).

| Parameter | Distribution | Range |
|-----------|-------------|-------|
| `m_ni` | Uniform | \([0.005, 0.08]\) \(M_\odot\) |
| `v_ej` | Uniform | \([2000, 6000]\) km/s |
| `m_ej` | Uniform | \([0.10, 0.50]\) \(M_\odot\) |
| `t_rise` | Uniform | \([6, 14]\) days (explosion to peak) |
| `t_fall` | Uniform | \([12, 25]\) days (post-peak e-folding) |
| `beta`, `gamma` | Uniform | \([0.01, 0.04]\) per day, \([10, 25]\) days (Villar plateau) |
| `peak_abs_mag` | Gaussian | \(\mathcal{N}(-15.0, 1.0)\) mag |

```python
pop = SupernovaIaxPopulation(rate=3000.0, z_max=0.20, peak_abs_mag=-15.0)
```

### CsmInteractionPopulation

Fast circumstellar interaction transients and interacting supernovae (Chevalier & Irwin 2011; Chatzopoulos et al. 2012).

| Parameter | Distribution | Range |
|-----------|-------------|-------|
| `log10_mej` | Uniform | \([-0.3, 0.7]\) \(M_\odot\) |
| `log10_csm_mass` | Uniform | \([-1.5, 0.2]\) \(M_\odot\) |
| `log10_vej` | Uniform | \([3.7, 4.2]\) km/s |
| `eta` | Gaussian | \(\mathcal{N}(1.5, 0.4)\) |
| `log10_rho` | Gaussian | \(\mathcal{N}(-13.0, 0.5)\) \(\mathrm{g\,cm}^{-3}\) |
| `log10_r0` | Gaussian | \(\mathcal{N}(1.0, 0.3)\) AU |
| `log10_kappa` | Gaussian | \(\mathcal{N}(-0.47, 0.1)\) \(\mathrm{cm}^2\,\mathrm{g}^{-1}\) |
| `t_rise`, `t_fall` | Uniform | \([2, 8]\), \([8, 25]\) days (explosion to peak; post-peak e-folding) |
| `beta`, `gamma` | Uniform | \([0.01, 0.05]\) per day, \([5, 20]\) days (Villar plateau) |
| `peak_abs_mag` | Gaussian | \(\mathcal{N}(-17.5, 0.8)\) mag |

```python
pop = CsmInteractionPopulation(rate=250.0, z_max=0.25, peak_abs_mag=-17.5)
```

### ShockedCocoonPopulation

Relativistic shocked cocoons from choked or emerging jets in compact mergers or core collapse (Piro & Kollmeier 2018; Gottlieb et al. 2018).

| Parameter | Distribution | Range |
|-----------|-------------|-------|
| `log10_mej` | Uniform | \([-3.0, -1.0]\) \(M_\odot\) |
| `log10_vej` | Uniform | \([-1.0, -0.4]\) \(c\) |
| `eta` | Gaussian | \(\mathcal{N}(1.5, 0.5)\) |
| `log10_tshock` | Gaussian | \(\mathcal{N}(2.2, 0.4)\) s |
| `peak_abs_mag` | Fixed / Default | \(-16.0\) mag |

```python
pop = ShockedCocoonPopulation(rate=30.0, z_max=0.30, peak_abs_mag=-16.0)
```

### TdePopulation

Tidal disruption events.

| Parameter | Distribution | Range |
|-----------|-------------|-------|
| `m_bh` | Log-uniform | \([10^5, 10^8]\) M\(_\odot\) |
| `m_star` | Gaussian | \(\mathcal{N}(1, 0.5)\), clipped \([0.1, 10]\) M\(_\odot\) |
| `peak_abs_mag` | Gaussian | \(\mathcal{N}(-20, 1)\), clipped \(\pm 3\) |

```python
pop = TdePopulation(rate=100.0, z_max=0.5, peak_abs_mag=-20.0)
```

### GrbPopulation

GRB afterglows sampled from a pre-computed CSV catalog. Each row contains a full set of blastwave parameters (jet energy, Lorentz factor, microphysics, viewing angle, etc.) drawn from astrophysical distributions.

The population samples catalog rows with replacement and assigns random sky positions, explosion times, and MW extinction. Redshifts and luminosity distances come directly from the catalog.

| CSV Column | model_params Key | Description |
|------------|-----------------|-------------|
| `Eiso` | `Eiso` | Isotropic equivalent energy (erg) |
| `Gamma_0` | `Gamma_0` | Initial Lorentz factor |
| `thv` | `theta_v` | Viewing angle (rad) |
| `logthc` | `logthc` | log10 jet half-opening angle |
| `logn0` | `logn0` | log10 ISM density (cm⁻³) |
| `logepse` | `logepse` | log10 electron energy fraction |
| `logepsB` | `logepsB` | log10 magnetic energy fraction |
| `p` | `p` | Electron spectral index |
| `av` | `av` | Host extinction A_V |
| `p_rvs` | `p_rvs` | Reverse shock electron index |
| `logepse_rvs` | `logepse_rvs` | log10 RS electron fraction |
| `logepsB_rvs` | `logepsB_rvs` | log10 RS magnetic fraction |
| `peak_mag` | --- | Pre-computed peak apparent mag (informational) |

```python
pop = GrbPopulation("GRB_afterglows_argus.csv", rate=1.0, z_max=6.0)
```

### OnAxisGrbPopulation

Filters the GRB catalog to on-axis rows only (θ_v ≤ θ_j). Uses catalog redshifts and luminosity distances directly, since these come from the gamma-ray-detected GRB redshift distribution. Appropriate for predicting blind-discovery rates of prompt-emission-triggered afterglows.

```python
pop = OnAxisGrbPopulation("GRB_afterglows_argus.csv", rate=1.0, z_max=6.0)
```

### OffAxisGrbPopulation

Samples jet intrinsic properties (E_iso, Γ₀, microphysics) from catalog rows, but draws redshift from the volumetric distribution (uniform in comoving volume) and viewing angle isotropically (θ_v > θ_j). This produces the physically correct distribution of "orphan afterglows" that are not associated with a detected gamma-ray burst.

```python
pop = OffAxisGrbPopulation("GRB_afterglows_argus.csv", rate=100.0, z_max=1.0)
```

The default z_max of 1.0 reflects the fact that off-axis afterglows beyond z ~ 1 are too faint for detection even with Rubin.

## Custom Populations

Implement the `PopulationGenerator` trait in Rust:

```rust
pub struct MyPopulation { /* ... */ }

impl PopulationGenerator for MyPopulation {
    fn generate(&self, n: usize, rng: &mut dyn RngCore) -> Vec<TransientInstance> {
        // Draw parameters, build TransientInstance structs
    }

    fn volumetric_rate(&self) -> f64 { 100.0 }
    fn transient_type(&self) -> TransientType { TransientType::Custom }
}
```

Or use a Python callback model with any of the built-in populations.
