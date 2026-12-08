"""End-to-end PyO3 tests for SurveyStore footprints, ZTF BOOM program/quadrant loading, and Rubin ToO exclusion."""

import sqlite3
import h5py
import numpy as np
from survey_sim import SurveyStore


def test_from_arrays_fov_radius_exact_containment():
    mjd = np.array([60000.0])
    ra = np.array([0.2])
    dec = np.array([0.0])
    depth = np.array([22.5])
    store = SurveyStore.from_arrays(mjd, ra, dec, depth, ["r"], nside=64, fov_radius_deg=1.5)

    assert store.query(0.2, 0.0, 59999.0, 60001.0) == [0]
    assert store.query(359.0, 0.0, 59999.0, 60001.0) == [0]  # 1.2 deg across RA=0/360 wrap
    assert store.query(2.0, 0.0, 59999.0, 60001.0) == []      # 1.8 deg > 1.5 deg


def test_from_rubin_exclude_too(tmp_path):
    db_path = tmp_path / "opsim.db"
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE observations (
            observationId INTEGER, fieldRA REAL, fieldDec REAL, observationStartMJD REAL,
            band TEXT, fiveSigmaDepth REAL, seeingFwhmEff REAL, visitExposureTime REAL,
            airmass REAL, skyBrightness REAL, night INTEGER,
            scheduler_note TEXT, observation_reason TEXT, target_name TEXT
        );
        INSERT INTO observations VALUES (1, 20.0, -10.0, 60500.1, 'r', 24.6, 0.8, 30.0, 1.1, 21.2, 1, 'pair_33', 'science', '');
        INSERT INTO observations VALUES (2, 20.0, -10.0, 60500.2, 'g', 24.8, 0.8, 30.0, 1.1, 21.5, 1, 'ToO, LIGO', 'ToO', 'GW250101');
        """
    )
    conn.close()

    s_all = SurveyStore.from_rubin(str(db_path), exclude_too=False)
    s_wfd = SurveyStore.from_rubin(str(db_path), exclude_too=True)
    assert s_all.n_observations == 2
    assert s_wfd.n_observations == 1

    # OpSim v4 `note` column schema
    db_v4 = tmp_path / "opsim_v4.db"
    conn4 = sqlite3.connect(db_v4)
    conn4.executescript(
        """
        CREATE TABLE observations (
            observationId INTEGER, fieldRA REAL, fieldDec REAL, observationStartMJD REAL,
            filter TEXT, fiveSigmaDepth REAL, seeingFwhmEff REAL, visitExposureTime REAL,
            airmass REAL, skyBrightness REAL, night INTEGER, note TEXT
        );
        INSERT INTO observations VALUES (1, 20.0, -10.0, 60500.1, 'r', 24.6, 0.8, 30.0, 1.1, 21.2, 1, 'blob_long');
        INSERT INTO observations VALUES (2, 20.0, -10.0, 60500.2, 'g', 24.8, 0.8, 30.0, 1.1, 21.5, 1, 'ToO, LIGO');
        """
    )
    conn4.close()
    assert SurveyStore.from_rubin(str(db_v4), exclude_too=False).n_observations == 2
    assert SurveyStore.from_rubin(str(db_v4), exclude_too=True).n_observations == 1


def test_from_ztf_boom_program_ids_and_quadrant_depth_at(tmp_path):
    dtype = np.dtype([
        ("obsjd", "<f8"),
        ("field", "<i2"),
        ("rcid", "i1"),
        ("ra", "<f8"),
        ("dec", "<f8"),
        ("nalertpackets", "<i2"),
        ("programid", "i1"),
        ("expid", "<i4"),
        ("fid", "i1"),
        ("scimaglim", "<f4"),
        ("diffmaglim", "<f4"),
        ("sciinpseeing", "<f4"),
        ("difffwhm", "<f4"),
        ("exptime", "<i2"),
    ])
    # Field 296 in ZTF_Fields.txt has official center near low Dec; let's use custom field 9999 at (0.2, 0.0)
    rows = np.zeros(3, dtype=dtype)
    # Exposure 1 (programid=1, rcid=0 populated with depth 20.75; rcid=60 unpopulated)
    rows[0] = (2460000.5, 9999, 0, 0.2, 0.0, 5, 1, 100, 2, 21.0, 20.75, 2.0, 2.1, 30)
    rows[1] = (2460000.5, 9999, 1, 0.2, 0.0, 5, 2, 100, 2, 20.6, 20.25, 2.0, 2.1, 30)
    # Exposure 2 (programid=3 only -> dropped when program_ids=[1, 2])
    rows[2] = (2460001.5, 9999, 0, 0.2, 0.0, 5, 3, 101, 1, 21.2, 20.95, 1.9, 2.0, 30)

    h5_file = tmp_path / "ztf_202303.h5"
    with h5py.File(h5_file, "w") as f:
        f.create_dataset("observations", data=rows)

    s_all = SurveyStore.from_ztf_boom([str(h5_file)])
    s_p12 = SurveyStore.from_ztf_boom([str(h5_file)], program_ids=[1, 2])
    s_p1 = SurveyStore.from_ztf_boom([str(h5_file)], program_ids=[1])

    assert s_all.n_observations == 2
    assert s_p12.n_observations == 1
    assert s_p1.n_observations == 1

    # rcid=0 (+3.42, -2.44) has depth 20.75; rcid=1 (+2.36, -2.44) has depth 20.25 in p12, excluded in p1!
    assert s_p12.query(3.42, -2.44, 59999.0, 60002.0) == [0]
    assert abs(s_p12.depth_at(0, 3.42, -2.44) - 20.75) < 1e-4
    assert s_p12.query(2.36, -2.44, 59999.0, 60002.0) == [0]
    assert abs(s_p12.depth_at(0, 2.36, -2.44) - 20.25) < 1e-4
    # In program_ids=[1], rcid=1 (programid=2) is absent -> rejected with 0.0 depth!
    assert s_p1.query(2.36, -2.44, 59999.0, 60002.0) == []
    assert s_p1.depth_at(0, 2.36, -2.44) == 0.0
    # Central inter-CCD chip gap at (0.2, 0.0) -> rejected with 0.0 depth!
    assert s_p12.query(0.2, 0.0, 59999.0, 60002.0) == []
    assert s_p12.depth_at(0, 0.2, 0.0) == 0.0


def test_from_ztf_boom_hardware_liveness_imputation(tmp_path):
    dtype = np.dtype([
        ("obsjd", "<f8"),
        ("field", "<i2"),
        ("rcid", "i1"),
        ("ra", "<f8"),
        ("dec", "<f8"),
        ("nalertpackets", "<i2"),
        ("programid", "i1"),
        ("expid", "<i4"),
        ("fid", "i1"),
        ("scimaglim", "<f4"),
        ("diffmaglim", "<f4"),
        ("sciinpseeing", "<f4"),
        ("difffwhm", "<f4"),
        ("exptime", "<i2"),
    ])
    rows_list = []
    # 120 epochs spaced 0.2 d apart (24 days): >=15 exposures per 3-day side window
    for epoch in range(120):
        jd = 2460000.5 + epoch * 0.2
        rows_list.append((jd, 9999, 0, 0.2, 0.0, 5, 1, 100 + epoch, 2, 21.0, 20.5, 2.0, 2.1, 30))
        if epoch % 2 == 0:
            rows_list.append((jd, 9999, 1, 0.2, 0.0, 5, 1, 100 + epoch, 2, 21.0, 20.4, 2.0, 2.1, 30))
        if epoch < 40 or epoch > 80:
            rows_list.append((jd, 9999, 2, 0.2, 0.0, 5, 1, 100 + epoch, 2, 21.0, 20.3, 2.0, 2.1, 30))
    rows = np.array(rows_list, dtype=dtype)
    h5_file = tmp_path / "ztf_202304.h5"
    with h5py.File(h5_file, "w") as f:
        f.create_dataset("observations", data=rows)

    s_imp = SurveyStore.from_ztf_boom([str(h5_file)], program_ids=[1], impute_unalerted_quadrants=True)
    # Epoch 1 (odd): rcid=1 (at 2.36, -2.44) is unalerted in this exposure but live -> imputed
    assert s_imp.depth_at(1, 2.36, -2.44) > 20.0
    # Epoch 60 (mid-outage): rcid=2 (at 2.36, -3.50: SE CCD SW quadrant) is offline -> masked 0.0
    assert s_imp.depth_at(60, 2.36, -3.50) == 0.0
    assert s_imp.depth_at(0, 2.36, -3.50) > 20.0
    # Explicit impute_unalerted_quadrants=False keeps odd-epoch rcid=1 at 0.0
    s_raw = SurveyStore.from_ztf_boom([str(h5_file)], program_ids=[1], impute_unalerted_quadrants=False)
    assert s_raw.depth_at(1, 2.36, -2.44) == 0.0
