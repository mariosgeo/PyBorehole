"""
Logging speed and acquisition settings of the gamma-ray log (no Geant4 needed).

    pytest tests/test_gamma_logging.py
"""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from geometry_class.gamma_logging import Acquisition, log_at_speed, logging_speed_study  # noqa: E402

CPS_PER_API = 1.0


def _static(rate=lambda z: np.full_like(z, 100.0), z0=0.5, z1=14.5, dz=0.05):
    z = np.round(np.arange(z0, z1 + 1e-9, dz), 6)
    cps = rate(z)
    return pd.DataFrame({"depth": z, "cps": cps, "GR_api": cps / CPS_PER_API, "GR_true": cps / CPS_PER_API})


def _step(z):
    """100 cps above 7 m, 300 cps below."""
    return np.where(z < 7.0, 100.0, 300.0)


def _crossing(log, level):
    """Depth where the log first crosses ``level`` going down."""
    d = log.sort_values("depth")
    i = int(np.argmax(d["cps"].to_numpy() >= level))
    return d["depth"].iloc[i]


def test_depth_triggered_counts():
    """Depth-triggered: counts per sample = rate * step / speed, at every speed."""
    for v in (3.0, 9.0, 18.0):
        log = log_at_speed(_static(), Acquisition(speed=v, sample_step=0.01, dead_time=0.0), CPS_PER_API)
        assert np.allclose(np.diff(log["depth"]), 0.01)
        assert np.allclose(log["expected_counts"], 100.0 * 0.01 / (v / 60.0))


def test_time_triggered_spacing():
    """Time-triggered: same counts per sample, depth step = speed * interval."""
    for v in (3.0, 9.0, 18.0):
        log = log_at_speed(_static(), Acquisition(speed=v, sampling="time", sample_interval=0.2,
                                                  dead_time=0.0), CPS_PER_API)
        assert np.allclose(np.diff(log["depth"]), v / 60.0 * 0.2)
        assert np.allclose(log["expected_counts"], 100.0 * 0.2)


def test_poisson_statistics():
    """Mean and scatter of the recorded rate match Poisson statistics."""
    acq = Acquisition(speed=9.0, sample_step=0.01, dead_time=0.0)
    log = log_at_speed(_static(), acq, CPS_PER_API)
    n = 100.0 * acq.sample_time
    assert abs(log["cps_raw"].mean() / 100.0 - 1) < 3 / np.sqrt(n * len(log))
    assert abs(log["cps_raw"].std() / log["cps_err"].mean() - 1) < 0.05
    assert np.allclose(log["cps_err"], np.sqrt(n) / acq.sample_time)


def test_running_average_reduces_noise():
    a = dict(speed=9.0, sample_step=0.01, dead_time=0.0)
    raw = log_at_speed(_static(), Acquisition(**a), CPS_PER_API)
    avg = log_at_speed(_static(), Acquisition(**a, filter="running_average", filter_samples=16), CPS_PER_API)
    # logging up: the filter starts at the bottom, so skip the deepest samples
    body = slice(0, len(avg) - 20)
    assert abs(avg["cps"].iloc[body].std() / raw["cps"].std() - 0.25) < 0.05
    assert np.allclose(avg["cps_err"].iloc[body], raw["cps_err"].iloc[body] / 4)


def test_motion_smears_with_sample_length():
    """Without noise or filter, a sample straddling a bed boundary reads the
    depth-weighted mean: the transition is one sample long."""
    log = log_at_speed(_static(_step), Acquisition(sampling="time", sample_interval=1.0, speed=12.0,
                                                   dead_time=0.0, counting_noise=False), CPS_PER_API)
    mid = log[(log.cps > 100.5) & (log.cps < 299.5)]
    assert len(mid) <= 1
    assert np.allclose(log["cps"].mean(), log["GR_static"].mean(), rtol=0.02)


@pytest.mark.parametrize("direction, sign", [("up", -1), ("down", +1)])
def test_time_constant_lag(direction, sign):
    """An RC filter delays the response by about tau, i.e. shifts the bed
    boundary by speed * tau in the logging direction."""
    v, tau = 18.0, 1.0
    log = log_at_speed(_static(_step), Acquisition(speed=v, filter="time_constant", time_constant=tau,
                                                   direction=direction, dead_time=0.0,
                                                   counting_noise=False), CPS_PER_API)
    half = _crossing(log, 200.0)
    # the 50 % point of an exponential response lags by tau * ln 2
    expected = 7.0 + sign * v / 60.0 * tau * np.log(2)
    assert abs(half - expected) < 0.03


def test_centered_average_does_not_shift():
    a = dict(speed=18.0, dead_time=0.0, counting_noise=False)
    raw = log_at_speed(_static(_step), Acquisition(**a), CPS_PER_API)
    avg = log_at_speed(_static(_step), Acquisition(**a, filter="running_average", filter_samples=21,
                                                   filter_centered=True), CPS_PER_API)
    assert abs(_crossing(avg, 200.0) - _crossing(raw, 200.0)) < 0.011


def test_dead_time_and_correction():
    tau = 1e-4                                      # large, to make the effect visible
    rate = lambda z: np.full_like(z, 2000.0)
    a = dict(speed=9.0, dead_time=tau, counting_noise=False)
    lost = log_at_speed(_static(rate), Acquisition(**a), CPS_PER_API)
    assert np.allclose(lost["cps"], 2000.0 / (1 + 2000.0 * tau))
    fixed = log_at_speed(_static(rate), Acquisition(**a, dead_time_correction=True), CPS_PER_API)
    assert np.allclose(fixed["cps"], 2000.0)


def test_background_and_calibration():
    log = log_at_speed(_static(), Acquisition(background_cps=5.0, dead_time=0.0, counting_noise=False),
                       cps_per_api=2.0)
    assert np.allclose(log["cps"], 105.0)
    assert np.allclose(log["GR_api"], 52.5)
    assert np.allclose(log["GR_static"], 50.0)


def test_cps_per_api_from_static_log():
    s = _static()
    s["GR_api"] = s["cps"] / 2.5
    log = log_at_speed(s, Acquisition(counting_noise=False, dead_time=0.0))
    assert np.isclose(log.attrs["cps_per_api"], 2.5)
    assert np.allclose(log["GR_api"], 40.0)


def test_speed_study_and_overrides():
    study = logging_speed_study(_static(), [3, 9, 18], dead_time=0.0)
    assert sorted(study["speed"].unique()) == [3.0, 9.0, 18.0]
    noise = study.groupby("speed")["cps_raw"].std()
    assert noise[3.0] < noise[9.0] < noise[18.0]


@pytest.mark.parametrize("bad", [dict(speed=0), dict(sampling="x"), dict(filter="x"),
                                 dict(direction="sideways"), dict(sample_step=0),
                                 dict(filter="time_constant", time_constant=0), dict(dead_time=-1)])
def test_invalid_settings(bad):
    with pytest.raises(ValueError):
        Acquisition(**bad)
