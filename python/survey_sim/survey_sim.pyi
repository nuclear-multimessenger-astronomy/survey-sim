"""Type stubs for the compiled Rust extension ``survey_sim.survey_sim``."""

from __future__ import annotations

from typing import Any, Mapping, Sequence, overload
import numpy as np
import numpy.typing as npt

class Instrument:
    """Telescope, detector, passband, and CCM89 R_V=3.1 extinction configuration."""

    @staticmethod
    def rubin() -> Instrument: ...
    @staticmethod
    def ztf() -> Instrument: ...
    @staticmethod
    def ultrasat() -> Instrument: ...
    @staticmethod
    def uvex() -> Instrument: ...
    @staticmethod
    def argus() -> Instrument: ...
    @staticmethod
    def from_yaml(path: str) -> Instrument: ...
    @property
    def name(self) -> str: ...
    @property
    def description(self) -> str | None: ...
    @property
    def bands(self) -> list[str]: ...
    @property
    def fov_deg2(self) -> float: ...
    @property
    def aperture_m(self) -> float: ...
    @property
    def default_exposure_s(self) -> float: ...
    @property
    def extinction_coefficients(self) -> dict[str, float]: ...
    def extinction_ratio(self, band: str) -> float: ...

class GwEvent:
    """Simulated compact-binary gravitational-wave event from LVK observing scenarios."""

    @property
    def simulation_id(self) -> int: ...
    @property
    def ra(self) -> float: ...
    @property
    def dec(self) -> float: ...
    @property
    def distance_mpc(self) -> float: ...
    @property
    def mass1(self) -> float: ...
    @property
    def mass2(self) -> float: ...
    @property
    def inclination(self) -> float: ...
    @property
    def snr(self) -> float: ...
    @property
    def area_90(self) -> float: ...
    @property
    def area_50(self) -> float: ...
    @property
    def dist_mean(self) -> float: ...
    @property
    def dist_std(self) -> float: ...
    @property
    def ifos(self) -> str: ...
    @property
    def is_bns(self) -> bool: ...
    @property
    def is_nsbh(self) -> bool: ...
    @property
    def is_bbh(self) -> bool: ...
    @property
    def chirp_mass(self) -> float: ...

class PySurveyStore:
    """HEALPix + IVOA MOC spatially-indexed survey observation store."""

    @staticmethod
    def from_rubin(db_path: str, nside: int = 64, exclude_too: bool = False) -> PySurveyStore: ...
    @staticmethod
    def from_ztf(csv_path: str, nside: int = 64) -> PySurveyStore: ...
    @staticmethod
    def from_ztf_hdf5(
        h5_paths: Sequence[str],
        nside: int = 64,
        program_ids: Sequence[int] | None = None,
    ) -> PySurveyStore: ...
    @staticmethod
    def from_ztf_boom(
        h5_paths: Sequence[str],
        nside: int = 64,
        program_ids: Sequence[int] | None = None,
        impute_unalerted_quadrants: bool = True,
    ) -> PySurveyStore: ...
    @staticmethod
    def from_argus(
        parquet_paths: Sequence[str],
        band: str = "g",
        nside: int = 64,
        stack_window_s: float | None = None,
        fov_radius_deg: float | None = None,
    ) -> PySurveyStore: ...
    @staticmethod
    def from_argus_csv(
        csv_path: str,
        nside: int = 64,
        fov_radius_deg: float | None = None,
    ) -> PySurveyStore: ...
    @staticmethod
    def from_arrays(
        mjd: npt.NDArray[np.float64],
        ra: npt.NDArray[np.float64],
        dec: npt.NDArray[np.float64],
        depth: npt.NDArray[np.float64],
        bands: Sequence[str],
        nside: int = 64,
        fov_radius_deg: float | None = None,
    ) -> PySurveyStore: ...
    @staticmethod
    def from_python(
        observations: Sequence[Mapping[str, Any]],
        nside: int = 64,
    ) -> PySurveyStore: ...
    @staticmethod
    def from_too(
        strategy_name: str,
        ra: float,
        dec: float,
        trigger_mjd: float,
        localization_area_deg2: float,
        distance_mpc: float | None = None,
        nside: int = 64,
    ) -> PySurveyStore: ...
    def add_too(
        self,
        strategy_name: str,
        ra: float,
        dec: float,
        trigger_mjd: float,
        localization_area_deg2: float,
        distance_mpc: float | None = None,
    ) -> int: ...
    def query(
        self, ra_deg: float, dec_deg: float, mjd_min: float, mjd_max: float
    ) -> list[int]: ...
    def depth_at(self, obs_idx: int, ra_deg: float, dec_deg: float) -> float: ...
    @property
    def n_observations(self) -> int: ...
    @property
    def mjd_range(self) -> tuple[float, float]: ...
    @property
    def duration_years(self) -> float: ...
    @property
    def bands(self) -> list[str]: ...
    @property
    def instrument(self) -> Instrument | None: ...

class KilonovaPopulation:
    """1-zone Metzger (2017) kilonova population sampled over cosmological volume."""

    def __init__(
        self,
        rate: float = 1000.0,
        z_max: float = 0.3,
        peak_abs_mag: float = -16.0,
        host_av_mean: float = 0.0,
        host_av_std: float = 0.0,
        host_av_max: float = 0.0,
    ) -> None: ...

class FixedMetzgerKilonovaPopulation:
    """1-zone Metzger (2017) kilonova population with fixed ejecta parameters."""

    def __init__(
        self,
        mej: float,
        vej: float,
        kappa: float,
        rate: float = 1000.0,
        z_max: float = 0.3,
        host_av_mean: float = 0.0,
        host_av_std: float = 0.0,
        host_av_max: float = 0.0,
    ) -> None: ...

class Bu2026KilonovaPopulation:
    """Two-component Bu2026 kilonova population sampled across surrogate bounds."""

    def __init__(
        self,
        rate: float = 1000.0,
        z_max: float = 0.3,
        host_av_mean: float = 0.0,
        host_av_std: float = 0.0,
        host_av_max: float = 0.0,
    ) -> None: ...

class FixedBu2026KilonovaPopulation:
    """Fixed-ejecta two-component Bu2026 kilonova population."""

    def __init__(
        self,
        log10_mej_dyn: float,
        v_ej_dyn: float,
        ye_dyn: float,
        log10_mej_wind: float,
        v_ej_wind: float,
        ye_wind: float,
        inclination_em: float = 0.0,
        rate: float = 1000.0,
        z_max: float = 0.3,
        vary_inclination: bool = False,
        host_av_mean: float = 0.0,
        host_av_std: float = 0.0,
        host_av_max: float = 0.0,
    ) -> None: ...

class SupernovaIaPopulation:
    """Type Ia supernova population with SALT-like stretch (x1) and color (c)."""

    def __init__(
        self, rate: float = 30000.0, z_max: float = 1.0, peak_abs_mag: float = -19.3
    ) -> None: ...

class SupernovaIIPopulation:
    """Type II supernova population with superphot+/Villar plateau priors."""

    def __init__(
        self, rate: float = 70000.0, z_max: float = 0.5, peak_abs_mag: float = -17.0
    ) -> None: ...

class SupernovaIbcPopulation:
    """Stripped-envelope Type Ib/c supernova population."""

    def __init__(
        self, rate: float = 25000.0, z_max: float = 0.3, peak_abs_mag: float = -17.5
    ) -> None: ...

class SupernovaIIbPopulation:
    """Type IIb supernova population with Piro (2021) shock-cooling envelopes."""

    def __init__(
        self, rate: float = 1200.0, z_max: float = 0.15, peak_abs_mag: float = -16.5
    ) -> None: ...

class SupernovaIaxPopulation:
    """Subluminous Type Iax white-dwarf deflagration population."""

    def __init__(
        self, rate: float = 3000.0, z_max: float = 0.20, peak_abs_mag: float = -15.0
    ) -> None: ...

class CsmInteractionPopulation:
    """Circumstellar-interaction (CSM) supernova population with optional SFR evolution."""

    def __init__(
        self,
        rate: float = 250.0,
        z_max: float = 0.25,
        peak_abs_mag: float = -17.5,
        use_rate_evolution: bool = True,
    ) -> None: ...

class ShockedCocoonPopulation:
    """Relativistic shocked cocoon cooling emission population."""

    def __init__(
        self, rate: float = 30.0, z_max: float = 0.30, peak_abs_mag: float = -16.0
    ) -> None: ...

class TdePopulation:
    """Tidal Disruption Event population with optional Yao+2023 LF and Karmen+2026 evolution."""

    def __init__(
        self,
        rate: float = 100.0,
        z_max: float = 0.5,
        peak_abs_mag: float = -20.0,
        use_luminosity_function: bool = False,
        use_rate_evolution: bool = False,
        bhmf_model: str = "illustris",
    ) -> None: ...

class FbotPopulation:
    """Fast Blue Optical Transient (FBOT) population."""

    def __init__(
        self, rate: float = 65.0, z_max: float = 0.3, peak_abs_mag: float = -18.7
    ) -> None: ...

class AfterglowPopulation:
    """Parametric GRB optical afterglow population."""

    def __init__(
        self, rate: float = 1.0, z_max: float = 1.0, peak_abs_mag: float = -22.0
    ) -> None: ...

class GrbPopulation:
    """GRB afterglow population sampled from a pre-computed jet/microphysics CSV catalog."""

    def __init__(
        self, csv_path: str, rate: float = 1.0, z_max: float = 6.0
    ) -> None: ...

class OnAxisGrbPopulation:
    """On-axis GRB afterglow population filtered to optically eligible catalog events."""

    def __init__(
        self,
        csv_path: str,
        rate: float = 1.3,
        z_max: float = 6.0,
        fixed_coord: tuple[float, float] | None = None,
    ) -> None: ...

class OffAxisGrbPopulation:
    """Off-axis (orphan) GRB afterglow population with volumetric redshifts."""

    def __init__(
        self, csv_path: str, rate: float = 800.0, z_max: float = 1.0
    ) -> None: ...

class MetzgerKNModel:
    """Native parallel 300-shell 1-zone Metzger (2017) kilonova model."""

    def __init__(
        self, peak_abs_mag: float = -16.0, max_phase_days: float = 25.0
    ) -> None: ...
    def evaluate_abs_mags(
        self,
        mej: float,
        vej: float,
        kappa: float,
        times_days: Sequence[float],
        bands: Sequence[str] | None = None,
    ) -> dict[str, list[float]]: ...

class ParametricModel:
    """Native parallel parametric light-curve templates (Bazin, Villar, TDE, etc.)."""

    def __init__(
        self,
        model_name: str | None = None,
        max_phase_days: float | None = None,
        color_offsets: Mapping[str, float] | None = None,
    ) -> None: ...

class BlastwaveModel:
    """Relativistic GRB afterglow blastwave + synchrotron EATS model."""

    def __init__(
        self,
        radiation_model: str = "sync_ssa_smooth",
        band_frequencies: Mapping[str, float] | None = None,
        max_phase_days: float = 100.0,
    ) -> None: ...
    def evaluate_flux(
        self,
        params: Mapping[str, float],
        z: float,
        d_l_mpc: float,
        times_s: Sequence[float],
        band: str,
    ) -> tuple[list[float], list[float]]: ...

class DetectionCriteria:
    """Selection cuts and linear-flux sky noise configuration."""

    def __init__(
        self,
        min_detections: int = 2,
        min_bands: int = 1,
        min_per_band: int = 1,
        max_timespan_days: float = 30.0,
        rolling_window_days: float | None = None,
        snr_threshold: float = 5.0,
        snr_threshold_secondary: float | None = None,
        min_detections_primary: int = 1,
        min_time_separation_hours: float = 0.0,
        require_fast_transient: bool = False,
        min_rise_rate: float = 1.0,
        min_fade_rate: float = 0.3,
        min_pre_peak_detections: int = 0,
        min_post_peak_detections: int = 0,
        min_phase_range_days: float = 0.0,
        min_galactic_lat: float = 0.0,
        spectroscopic_completeness_k: float = 0.0,
        spectroscopic_completeness_m0: float = 19.46,
        early_detection_fast_days: float = 0.0,
        rate_dedup_window_days: float | None = None,
        stack_windows_s: Sequence[float] | None = None,
        noiseless: bool = False,
    ) -> None: ...
    @property
    def noiseless(self) -> bool: ...

class DetectionResult:
    """Per-source detection flags, counts, peak magnitude, and phase bounds."""

    @property
    def detected(self) -> bool: ...
    @property
    def n_detections(self) -> int: ...
    @property
    def n_detections_primary(self) -> int: ...
    @property
    def n_bands_detected(self) -> int: ...
    @property
    def first_detection_mjd(self) -> float | None: ...
    @property
    def last_detection_mjd(self) -> float | None: ...
    @property
    def detections_per_band(self) -> dict[str, int]: ...
    @property
    def peak_mjd(self) -> float | None: ...
    @property
    def peak_mag(self) -> float | None: ...
    @property
    def n_pre_peak(self) -> int: ...
    @property
    def n_post_peak(self) -> int: ...
    @property
    def phase_min_days(self) -> float | None: ...
    @property
    def phase_max_days(self) -> float | None: ...

class DetectedSource:
    """Simulated source with injected physical truth and noisy photometry/limits."""

    @property
    def true_params(self) -> dict[str, float]: ...
    @property
    def z(self) -> float: ...
    @property
    def ra(self) -> float: ...
    @property
    def dec(self) -> float: ...
    @property
    def mw_extinction_av(self) -> float: ...
    @property
    def host_extinction_av(self) -> float: ...
    @property
    def peak_abs_mag(self) -> float: ...
    @property
    def t_exp(self) -> float: ...
    @property
    def transient_type(self) -> str: ...
    @property
    def n_obs(self) -> int: ...
    @property
    def model_mags(self) -> list[float]: ...
    @property
    def n_non_detections(self) -> int: ...
    def photometry(self) -> tuple[list[float], list[float], list[float], list[str]]: ...
    def non_detections(self) -> tuple[list[float], list[float], list[str]]: ...

class RateUpperLimit:
    """Exact Garwood one-sided Poisson upper limit on a volumetric rate."""

    @property
    def transient_type(self) -> str: ...
    @property
    def n_observed(self) -> int: ...
    @property
    def confidence_level(self) -> float: ...
    @property
    def n_upper(self) -> float: ...
    @property
    def effective_vt_gpc3_yr(self) -> float: ...
    @property
    def rate_upper(self) -> float: ...
    @property
    def survey_duration_years(self) -> float: ...
    @property
    def survey_omega_sr(self) -> float: ...

class RateSummary:
    """Per-population volumetric rate forecast and sensitive spacetime volume ``<VT>``."""

    @property
    def transient_type(self) -> str: ...
    @property
    def volumetric_rate(self) -> float: ...
    @property
    def detections_per_year(self) -> float: ...
    @property
    def detections_total(self) -> float: ...
    @property
    def overall_efficiency(self) -> float: ...
    @property
    def n_simulated(self) -> int: ...
    @property
    def n_detected(self) -> int: ...
    @property
    def z_max(self) -> float: ...
    @property
    def survey_omega_sr(self) -> float: ...
    @property
    def survey_duration_years(self) -> float: ...
    @property
    def effective_vt_gpc3_yr(self) -> float: ...
    def upper_limit(
        self, confidence_level: float = 0.90, n_observed: int = 0
    ) -> RateUpperLimit: ...
    def analyze_imposters(
        self,
        imposter_counts: Sequence[tuple[str, float, float | None]] | None = None,
        imposter_summaries: Sequence[RateSummary] | None = None,
        default_sys_err: float = 0.20,
        followup_budget: float | None = None,
    ) -> KilonovaImposterAnalysis: ...

class SimulationResult:
    """Aggregated outputs from ``SimulationPipeline.run()`` or ``run_multi()``."""

    @property
    def n_simulated(self) -> int: ...
    @property
    def n_detected(self) -> int: ...
    @property
    def n_undetected(self) -> int: ...
    @property
    def rate_summaries(self) -> list[RateSummary]: ...
    @property
    def efficiency_grids(self) -> dict[str, list[tuple[float, float]]]: ...
    @property
    def undetected_sources(self) -> list[DetectedSource]: ...
    @property
    def n_sources(self) -> int: ...
    def get_source(self, index: int) -> DetectedSource: ...
    def sources(self) -> list[DetectedSource]: ...
    def analyze_imposters(
        self,
        signal_type: str = "Kilonova",
        default_sys_err: float = 0.20,
        followup_budget: float | None = None,
    ) -> KilonovaImposterAnalysis: ...

class SimulationPipeline:
    """Multi-threaded 3-phase Monte Carlo survey simulation pipeline."""

    def __init__(
        self,
        survey: PySurveyStore,
        populations: Sequence[Any],
        models: Mapping[str, Any],
        detection: DetectionCriteria,
        n_transients: int = 100000,
        seed: int = 42,
        stack_windows_s: Sequence[float] | None = None,
        time_window_days: float | None = None,
        skymap: Skymap | None = None,
        trigger_mjd: float | None = None,
        population_labels: Sequence[str] | None = None,
        pre_survey_padding_days: float = 0.0,
    ) -> None: ...
    def run(self, include_undetected: bool = False) -> SimulationResult: ...
    @overload
    def run_multi(
        self,
        criteria: Mapping[str, DetectionCriteria],
        include_undetected: bool = False,
    ) -> dict[str, SimulationResult]: ...
    @overload
    def run_multi(
        self,
        criteria: Sequence[DetectionCriteria],
        include_undetected: bool = False,
    ) -> list[SimulationResult]: ...

class TooSimulationResult:
    """Results from a Target-of-Opportunity GW follow-up simulation."""

    @property
    def strategy_name(self) -> str: ...
    @property
    def n_events(self) -> int: ...
    @property
    def n_detected(self) -> int: ...
    @property
    def efficiency(self) -> float: ...
    @property
    def detected(self) -> list[bool]: ...
    @property
    def distances(self) -> list[float]: ...
    @property
    def areas_90(self) -> list[float]: ...
    @property
    def n_detections_per_event(self) -> list[int]: ...

class CoverageResult:
    """2D sky probability coverage result with 3D distance integration methods."""

    @property
    def prob_2d(self) -> float: ...
    @property
    def area_deg2(self) -> float: ...
    @property
    def n_pixels(self) -> int: ...
    @property
    def covered(self) -> list[bool]: ...
    def coverage_3d(
        self,
        skymap: Skymap,
        d_max_mpc: float,
        n_samples: int = 2000,
        seed: int = 42,
    ) -> float: ...
    def coverage_3d_variable(
        self,
        skymap: Skymap,
        d_max_per_pixel: Sequence[float],
        n_samples: int = 2000,
        seed: int = 42,
    ) -> float: ...

class CoverageResult3D:
    """Combined 2D and per-observation-horizon 3D skymap coverage result."""

    @property
    def prob_2d(self) -> float: ...
    @property
    def prob_3d(self) -> float: ...
    @property
    def area_deg2(self) -> float: ...
    @property
    def n_pixels(self) -> int: ...
    @property
    def covered(self) -> list[bool]: ...
    @property
    def best_d_max(self) -> list[float]: ...

class Skymap:
    """Rasterized NESTED HEALPix GW localization skymap with optional 3D distance layers."""

    @staticmethod
    def from_hdf5(path: str) -> Skymap: ...
    @staticmethod
    def from_arrays(
        nside: int,
        prob: Sequence[float],
        distmu: Sequence[float] | None = None,
        distsigma: Sequence[float] | None = None,
        distnorm: Sequence[float] | None = None,
    ) -> Skymap: ...
    @property
    def nside(self) -> int: ...
    @property
    def npix(self) -> int: ...
    @property
    def has_distance(self) -> bool: ...
    @property
    def area_90(self) -> float: ...
    def prob_at(self, ra: float, dec: float) -> float: ...
    def coverage_2d(
        self,
        obs_ra: Sequence[float],
        obs_dec: Sequence[float],
        hw_ra: float,
        hw_dec: float,
    ) -> CoverageResult: ...
    def coverage_2d_3d(
        self,
        obs_ra: Sequence[float],
        obs_dec: Sequence[float],
        hw_ra: float,
        hw_dec: float,
        obs_d_max: Sequence[float],
        n_samples: int = 2000,
        seed: int = 42,
    ) -> CoverageResult3D: ...

class TdeRateForecast:
    """Analytical Karmen et al. (2026) TDE rate forecast engine."""

    def __init__(
        self, temperature_k: float = 0.0, n_mc: int = 200, seed: int = 42
    ) -> None: ...
    def compute_rate(
        self, survey_name: str, bhmf_model: str = "illustris"
    ) -> dict[str, Any]: ...
    def compute_rate_custom(
        self,
        name: str,
        area_deg2: float,
        depth: float,
        central_wavelength_nm: float,
        width_nm: float,
        bhmf_model: str = "illustris",
        is_time_domain: bool = True,
        seasonal_coverage: float = 1.0,
    ) -> dict[str, Any]: ...

class KilonovaImposterAnalysis:
    """Sample purity, FDR, VIF, and decontaminated rate recovery for kilonova searches."""

    @staticmethod
    def for_survey(
        survey: str = "ztf",
        volumetric_rate: float = 45.0,
        signal_name: str = "BNS Kilonova",
        default_sys_err: float = 0.20,
        followup_budget: float | None = None,
    ) -> KilonovaImposterAnalysis: ...
    @staticmethod
    def from_counts(
        signal_name: str,
        volumetric_rate: float,
        expected_detections: float,
        effective_vt: float,
        overall_efficiency: float,
        imposters: Sequence[tuple[str, float, float | None]],
        followup_budget: float | None = None,
    ) -> KilonovaImposterAnalysis: ...
    @staticmethod
    def from_simulation_result(
        result: SimulationResult,
        signal_type: str = "Kilonova",
        default_sys_err: float = 0.20,
        followup_budget: float | None = None,
    ) -> KilonovaImposterAnalysis: ...
    @staticmethod
    def from_rate_summaries(
        rate_summaries: Sequence[RateSummary],
        signal_type: str = "Kilonova",
        default_sys_err: float = 0.20,
        followup_budget: float | None = None,
    ) -> KilonovaImposterAnalysis: ...
    @property
    def signal_name(self) -> str: ...
    @property
    def signal_detections(self) -> float: ...
    @property
    def total_imposters(self) -> float: ...
    @property
    def total_candidates(self) -> float: ...
    @property
    def imposter_to_signal_ratio(self) -> float: ...
    @property
    def purity(self) -> float: ...
    @property
    def false_discovery_rate(self) -> float: ...
    @property
    def pure_efficiency(self) -> float: ...
    @property
    def raw_efficiency(self) -> float: ...
    @property
    def f1_score(self) -> float: ...
    def f_beta(self, beta: float) -> float: ...
    @property
    def significance_fom(self) -> float: ...
    @property
    def naive_recovered_rate(self) -> float: ...
    @property
    def rate_bias_absolute(self) -> float: ...
    @property
    def rate_bias_fractional(self) -> float: ...
    @property
    def naive_poisson_1sig_interval(self) -> tuple[float, float]: ...
    @property
    def decontaminated_recovered_rate(self) -> float: ...
    @property
    def decontaminated_1sig_interval(self) -> tuple[float, float]: ...
    @property
    def decontaminated_2sig_interval(self) -> tuple[float, float]: ...
    @property
    def variance_inflation_factor(self) -> float: ...
    @property
    def uncertainty_inflation_factor(self) -> float: ...
    @property
    def consistent_1sig(self) -> bool: ...
    @property
    def consistent_2sig(self) -> bool: ...
    @property
    def imposter_breakdown(self) -> list[tuple[str, float]]: ...
    def with_followup_budget(self, budget: float) -> KilonovaImposterAnalysis: ...
    @property
    def followup_metrics(self) -> dict[str, Any] | None: ...
    def to_dict(self) -> dict[str, Any]: ...

def load_gw_events(run_dir: str) -> list[GwEvent]: ...
def interpolate_batch_grids(
    model_times_batch: npt.NDArray[np.float64],
    model_mags_list: Sequence[tuple[str, npt.NDArray[np.float64]]],
    obs_times_flat: npt.NDArray[np.float64],
    obs_counts: npt.NDArray[np.int64],
    redshifts: npt.NDArray[np.float64],
    t_exps: npt.NDArray[np.float64],
    max_phase_days: float,
) -> dict[str, npt.NDArray[np.float64]]: ...
def run_too_simulation(
    events: Sequence[GwEvent],
    strategy: str,
    population: Any,
    model: Any,
    detection: DetectionCriteria,
    trigger_mjd: float = 60000.0,
    include_bbh: bool = False,
) -> TooSimulationResult: ...
def blackbody_k_correction(
    z: float,
    temperature_k: float,
    central_wavelength_nm: float,
    width_nm: float,
) -> float: ...
def blackbody_k_correction_instrument(
    z: float,
    temperature_k: float,
    instrument: str,
    band_name: str,
) -> float: ...
