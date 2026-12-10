# Pipeline Overview

survey-sim runs a Monte Carlo simulation in three phases to estimate transient detection efficiencies. Each phase is designed for parallelism where possible.

## Three-Phase Architecture

```
┌──────────────┐     ┌──────────────────┐     ┌──────────────────┐
│   Phase 1    │     │     Phase 2      │     │     Phase 3      │
│   Spatial    │────>│   Lightcurve     │────>│   Detection      │
│   Matching   │     │   Evaluation     │     │   Criteria       │
│  (parallel)  │     │ (parallel/seq)   │     │   (parallel)     │
└──────────────┘     └──────────────────┘     └──────────────────┘
```

### Phase 1: Spatial-Temporal Matching

For each transient instance, find all survey observations that overlap in both sky position and time window:

- **Sky position**: HEALPix cone query centered on the transient's (RA, Dec) with the instrument's field-of-view radius
- **Time window**: \([t_\mathrm{exp},\; t_\mathrm{exp} + \Delta t \cdot (1 + z)]\) where \(\Delta t\) is a configurable window (default 100 days)

This phase runs fully parallel via Rayon. Transients with zero matching observations are immediately discarded.

### Phase 2: Pre-Filtering & Lightcurve Evaluation

Matched transients first pass two **zero-false-negative pre-filters** before evaluating the full light curve:

- **Filter 1 (Deterministic ceiling)**: prunes candidates that lack enough post-explosion visits or cannot reach threshold even at the transient's brightest possible absolute magnitude, deepest overlapping pointing, and zero noise.
- **Filter 2 (Exact-seed noise bound)**: for unstacked runs (`include_undetected=False`), draws the candidate's exact deterministic per-source sky-noise sequence to obtain an exact upper-order-statistic boost without affecting any surviving source's RNG stream.

For surviving candidates, apparent magnitudes are evaluated at the observed times and bands:

- **Rust-native models** (`MetzgerKNModel`, `BlastwaveModel`, `ParametricModel`): run in parallel across CPU cores via [Rayon](https://docs.rs/rayon/latest/rayon/) with CPython's [Global Interpreter Lock (GIL)](https://docs.python.org/3/glossary.html#term-global-interpreter-lock) released (the GIL is CPython's mutex that ordinarily allows only one thread to execute Python bytecode at a time).
- **Columnar batched Python/JAX models** (`FiestaKNModel`, `FiestaAfterglowModel`, `FiestaSALT3Model`): avoid per-object Python dicts by passing contiguous NumPy arrays across PyO3 into [JAX](https://docs.jax.dev/en/latest/) `vmap` + XLA static shape buckets, followed by multi-threaded GIL-free Rust grid interpolation (`interpolate_batch_grids`).
- **Custom scalar `.predict()` Python callbacks**: run sequentially while holding the Python GIL.

The model returns a `LightcurveEvaluation` containing apparent AB magnitudes per band at each observation time.

### Phase 3: Detection Evaluation & `run_multi()`

Apply detection criteria independently to each transient using linear flux density sky noise (\(\sigma_F = F_{5\sigma} / 5\) from the [Oke & Gunn 1983](https://ui.adsabs.harvard.edu/abs/1983ApJ...266..713O/abstract) \(23.9\;\mathrm{mag}\) \(\mu\mathrm{Jy}\) zero point) and per-transient deterministic PRNG seeds:

- Compare linear-flux SNR against primary/secondary thresholds (and optional flux co-add `stack_windows_s`)
- Count detections and distinct bands within `max_timespan_days` or sliding `rolling_window_days`
- Evaluate rise/fade rate constraints and pre/post-peak phase cuts

When sweeping up to 128 detection criteria on the same survey and populations, `SimulationPipeline.run_multi()` shares Phases 0–2 across regimes for bit-identical outputs in a single pass. This phase runs fully parallel via Rayon.

## Population Generation

Before the pipeline runs, each `PopulationGenerator` draws \(N\) transient instances with:

- **Redshift** \(z\) sampled from the volumetric rate distribution \(dN/dz \propto dV/dz\) via rejection sampling
- **Luminosity distance** \(d_L(z)\) from flat \(\Lambda\)CDM cosmology
- **Sky position** (RA, Dec) uniform on the sphere
- **Explosion time** \(t_\mathrm{exp}\) uniform within the survey's MJD range
- **Physical parameters** drawn from population-specific distributions
- **Extinction** \(A_V^\mathrm{MW}\) and \(A_V^\mathrm{host}\) from Gaussian distributions

## Rate Recovery

For analytical volumetric populations (all populations with an exact sampling probability \(p(z)\)), `survey-sim` computes sensitive spacetime volume \(\langle VT \rangle\) via the **unbinned Horvitz-Thompson Monte Carlo estimator** ([Horvitz & Thompson 1952](https://doi.org/10.1080/01621459.1952.10483446); [Tiwari 2018, CQG 35, 145009](https://ui.adsabs.harvard.edu/abs/2018CQGra..35n5009T/abstract)), eliminating redshift-bin discretization bias:

\[
\langle VT \rangle = \frac{T_\mathrm{inj}}{N_\mathrm{sim}} \sum_{i \in \mathrm{det}} V(z_\mathrm{max}) \, \frac{R(z_i)}{R(0)} \, \frac{1}{1 + z_i},
\qquad \dot{N}_\mathrm{det} = \mathcal{R} \cdot \frac{\langle VT \rangle}{T_\mathrm{survey}}
\]

For empirical catalog-sampled populations without an analytical \(p(z)\), `survey-sim` falls back to integrating the binned 1D redshift efficiency \(\epsilon(z) = N_\mathrm{det}(z)/N_\mathrm{sim}(z)\):

\[
\dot{N}_\mathrm{det} = \mathcal{R} \cdot \int_0^{z_\mathrm{max}} \epsilon(z) \cdot 4\pi \frac{dV}{dz} \cdot \frac{R(z)}{R(0)} \cdot \frac{1}{1+z} \, dz
\]

where \(\mathcal{R}\) is the volumetric rate (Gpc\(^{-3}\) yr\(^{-1}\)) and the \(1/(1+z)\) factor accounts for cosmological time dilation. Non-detection rate limits use exact one-sided Garwood Poisson bounds ([Garwood 1936](https://doi.org/10.2307/2333958); [Gehrels 1986](https://ui.adsabs.harvard.edu/abs/1986ApJ...303..336G/abstract)).

## Multi-Population Simulations & Imposter Analysis

The pipeline supports simulating multiple distinct transient populations simultaneously:

```python
pipeline = SimulationPipeline(
    survey=survey,
    populations=[kn_pop, sn_iib_pop, fbot_pop],
    models={"Kilonova": kn_model, "SupernovaIIb": sn_model, "FBOT": fbot_model},
    detection=criteria,
    n_transients=10000,
)
result = pipeline.run()
```

Each population is tracked independently, yielding per-population detection efficiencies and `RateSummary` objects. Cross-population contamination and decontaminated rate recovery can be analyzed directly on the `SimulationResult`:

```python
analysis = result.analyze_imposters(
    signal_type="Kilonova",
    default_sys_err=0.20,
    followup_budget=25.0,
)
```

This calculates candidate sample purity, false discovery rate (FDR), naive rate recovery bias, and background-subtracted decontaminated rate recovery with variance inflation factors (VIF). See the [Kilonova Imposters Example](../examples/kilonova_imposters.md) for full details.
