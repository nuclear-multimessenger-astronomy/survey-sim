# Spatial Indexing

`survey-sim` uses [HEALPix](https://healpix.sourceforge.io/) (Hierarchical Equal Area isoLatitude Pixelization; [Gorski et al. 2005, ApJ 622, 759](https://ui.adsabs.harvard.edu/abs/2005ApJ...622..759G/abstract)) to partition the celestial sphere into \(12 \times \mathrm{NSIDE}^2\) equal-area cells for fast sky-position queries.

## HEALPix & Exact Focal-Plane Footprints

The `SpatialIndex` maps each observation to its HEALPix pixel at a configurable NSIDE resolution (default 64, corresponding to ~0.9 deg pixel scale). Because a square HEALPix cell is only a fast spatial pre-index, `SurveyStore.query()` refines candidates against the instrument's true focal-plane geometry:

- **Circular FoV** (e.g. Rubin LSST at \(1.75^\circ\) radius / \(9.62\;\mathrm{deg}^2\), Argus): uses `cdshealpix`'s [IVOA Multi-Order Coverage (MOC)](https://www.ivoa.net/documents/MOC/) cone search to return all pixels intersecting the FoV circle without coordinate singularities at the poles or \(\mathrm{RA}=0/360^\circ\).
- **ZTF 64-Quadrant Camera Geometry**: projects sky positions into the gnomonic tangent plane of the 16-CCD / 64-readout-channel camera (\(\sim 47\;\mathrm{deg}^2\) active silicon; [Bellm et al. 2019](https://ui.adsabs.harvard.edu/abs/2019PASP..131a8002B/abstract); [Masci et al. 2019](https://ui.adsabs.harvard.edu/abs/2019PASP..131a8003M/abstract)), masking inter-CCD chip gaps and per-quadrant `diffmaglim`. For [BOOM](https://github.com/boom-astro/boom) HDF5 catalogs, unalerted active quadrants are imputed via hardware-liveness tracking (`impute_unalerted_quadrants=True`).

### Query Flow

```
query(coord, mjd_min, mjd_max)
  ├── HEALPix cone search → candidate pixel set
  ├── Retrieve observation indices from each pixel
  ├── Filter by MJD range [mjd_min, mjd_max]
  └── Return matching observation indices
```

## Performance

The HEALPix index provides \(O(1)\) lookup per pixel. For a typical 10-year survey with ~2M observations:

- Index construction: ~1 second
- Single cone query: ~10 microseconds
- Phase 1 matching for 10K transients: ~100 milliseconds (parallel)

## NSIDE Selection

Higher NSIDE gives finer pixels and fewer false positives per query, but increases memory for the index. The default NSIDE=64 balances well for degree-scale FoVs:

| NSIDE | Pixel scale | Npix | Best for |
|-------|-------------|------|----------|
| 16 | ~3.7 deg | 3,072 | Very wide FoV (Argus) |
| 64 | ~0.9 deg | 49,152 | Standard FoV (Rubin, ZTF) |
| 256 | ~0.2 deg | 786,432 | Narrow FoV instruments |
