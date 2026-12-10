"""Survey band and instrument configurations for survey-sim.

Provides unified passband mappings and survey profiles (e.g. ZTF, Rubin/LSST)
so that all Fiesta surrogate models and imposter efficiency pipelines can be
configured by simply passing ``survey="ztf"`` or ``survey="lsst"``.
"""

from typing import Dict, List, Optional, Union

ZTF_BAND_MAP: Dict[str, str] = {
    "g": "ztfg",
    "r": "ztfr",
    "i": "ztfi",
}

LSST_BAND_MAP: Dict[str, str] = {
    "u": "lsstu",
    "g": "lsstg",
    "r": "lsstr",
    "i": "lssti",
    "z": "lsstz",
    "y": "lssty",
}

SURVEY_BAND_MAPS: Dict[str, Dict[str, str]] = {
    "ztf": ZTF_BAND_MAP,
    "lsst": LSST_BAND_MAP,
    "rubin": LSST_BAND_MAP,
}

SURVEY_PRESETS: Dict[str, dict] = {
    "ztf": {
        "name": "ZTF",
        "band_map": ZTF_BAND_MAP,
        "default_bands": ["g", "r", "i"],
        "duration_years": 3.09,
        # Unbinned Horvitz-Thompson <VT> over 3.09 yr with 64-quadrant active silicon
        # and Galactic extinction (consistent with Andreoni et al. 2021 ZTFReST 13-month <VT> ~ 0.0028 Gpc^3 yr).
        "effective_vt_kn": 0.0068,
    },
    "lsst": {
        "name": "Rubin LSST",
        "band_map": LSST_BAND_MAP,
        "default_bands": ["u", "g", "r", "i", "z", "y"],
        "duration_years": 10.0,
        # Unbinned Horvitz-Thompson <VT> over 10 yr WFD with exact 9.62 deg^2 circular FoV
        # and Galactic extinction (consistent with Andreoni et al. 2022, ApJS 260, 18).
        "effective_vt_kn": 0.312,
    },
    "rubin": {
        "name": "Rubin LSST",
        "band_map": LSST_BAND_MAP,
        "default_bands": ["u", "g", "r", "i", "z", "y"],
        "duration_years": 10.0,
        "effective_vt_kn": 0.312,
    },
}


def resolve_band_map(
    survey: Optional[str] = None,
    band_map: Optional[Dict[str, str]] = None,
    filters: Optional[Union[List[str], Dict[str, str]]] = None,
    default_survey: str = "ztf",
) -> Dict[str, str]:
    """Resolve a unified {survey_band: fiesta_filter} mapping.

    Parameters
    ----------
    survey : str, optional
        Survey identifier (e.g. ``"ztf"`` or ``"lsst"``/``"rubin"``).
        Defaults to ``"ztf"`` if neither ``band_map`` nor ``filters`` is provided.
    band_map : dict[str, str], optional
        Explicit mapping from survey short band names to sncosmo/fiesta filter names.
    filters : list[str] or dict[str, str], optional
        Filter list or dictionary.
    default_survey : str, default "ztf"
        Fallback survey if none is explicitly specified.

    Returns
    -------
    dict[str, str]
        Mapping from short band names (e.g. ``"g"``) to fiesta filter names (e.g. ``"ztfg"``).
    """
    if band_map is not None:
        return dict(band_map)

    if isinstance(filters, dict):
        return dict(filters)

    if survey is not None:
        key = str(survey).lower().strip()
        if key not in SURVEY_BAND_MAPS:
            raise ValueError(
                f"Unknown survey '{survey}'. Available presets: {list(SURVEY_BAND_MAPS.keys())}"
            )
        base_map = dict(SURVEY_BAND_MAPS[key])
    else:
        key = default_survey.lower().strip()
        base_map = dict(SURVEY_BAND_MAPS.get(key, ZTF_BAND_MAP))

    if filters is not None and isinstance(filters, (list, tuple)):
        mapping = {}
        for f in filters:
            f_str = str(f)
            if f_str.startswith("ztf") and len(f_str) > 3:
                mapping[f_str[3:]] = f_str
            elif f_str.startswith("lsst") and len(f_str) > 4:
                mapping[f_str[4:]] = f_str
            elif f_str.startswith("sdss") and len(f_str) > 4:
                mapping[f_str[4:]] = f_str
            elif f_str in base_map:
                mapping[f_str] = base_map[f_str]
            else:
                mapping[f_str] = f_str
        return mapping

    return base_map


def columnar_batch_predict(adapter, params_list, default_peak_mag: float = -16.0):
    """Delegate dict-list ``batch_predict`` calls to ``adapter.batch_evaluate_arrays``.

    Unpacks per-transient parameter dictionaries into flat columnar arrays,
    separating reserved context keys (``redshift``, ``luminosity_distance``,
    ``peak_abs_mag``, ``_obs_times_mjd``, ``_obs_bands``, ``_t_exp``) from model
    parameters (filling ``0.0`` when a model parameter is absent from a dict in a
    heterogeneous batch), and splits the returned flat band arrays back into
    ``(times_list, {band: mags_list})`` tuples aligned with ``params_list``.
    """
    if not params_list:
        return []
    import numpy as np

    reserved = {
        "redshift",
        "luminosity_distance",
        "peak_abs_mag",
        "_obs_times_mjd",
        "_obs_bands",
        "_t_exp",
    }
    param_names = list({k: None for p in params_list for k in p if k not in reserved})
    redshifts = [float(p["redshift"]) for p in params_list]
    d_ls = [float(p["luminosity_distance"]) for p in params_list]
    peak_mags = [float(p.get("peak_abs_mag", default_peak_mag)) for p in params_list]
    param_arrays = [[float(p.get(k, 0.0)) for p in params_list] for k in param_names]
    obs_lists = [list(p["_obs_times_mjd"]) for p in params_list]
    obs_counts = [len(t) for t in obs_lists]
    obs_times_flat = [float(t) for sub in obs_lists for t in sub]
    unique_bands = list({str(b): None for p in params_list for b in p["_obs_bands"]})
    t_exps = [float(p["_t_exp"]) for p in params_list]

    _, out_mags, _ = adapter.batch_evaluate_arrays(
        redshifts, d_ls, peak_mags, param_names, param_arrays,
        obs_times_flat, unique_bands, obs_counts, t_exps,
    )
    out_np = {str(b): np.asarray(vals, dtype=np.float64) for b, vals in out_mags.items()}
    results = []
    off = 0
    for i, obs_t in enumerate(obs_lists):
        ni = obs_counts[i]
        mags_i = {b: arr[off : off + ni].tolist() for b, arr in out_np.items()}
        for b in params_list[i]["_obs_bands"]:
            if b not in mags_i:
                mags_i[b] = [99.0] * ni
        results.append(([float(t) for t in obs_t], mags_i))
        off += ni
    return results
