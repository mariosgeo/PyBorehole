# -*- coding: utf-8 -*-
"""
gamma_logging.py
================

Logging speed and acquisition-software settings for the natural gamma-ray log.

``GammaGeometry.run()`` gives the count rate of a tool standing still at each
station: the expected count rate, with the tool's volume of investigation and
the borehole and backfill effect included. A real log is recorded by a moving
tool, and the acquisition software decides how the counts are cut into
samples. ``log_at_speed`` turns the stationary log into such a recorded log.
It adds no new transport physics, so one Geant4 run serves every speed and
every software setting.

For each sample:

  1. **Motion.** The tool moves ``dz`` while it counts for ``dt = dz / v``.
     The expected counts are the stationary count rate integrated along that
     path: ``N = (1 / v) * integral of cps(z) dz`` over the sample.
       * depth-triggered sampling (winch encoder): ``dz = sample_step``;
       * time-triggered sampling: ``dt = sample_interval``, ``dz = v dt``.
  2. **Background** (tool and cosmic) is added to the count rate.
  3. **Dead time** (non-paralysable): the recorded rate is ``n / (1 + n tau)``.
  4. **Counting statistics.** The recorded counts are a Poisson draw.
  5. **Dead-time correction** by the software, if enabled.
  6. **Filter** of the software, applied in the order the samples were
     recorded: none, a running average over N samples, or an RC time
     constant. A causal filter shifts features in the logging direction.
  7. **API** with the calibration factor of the stationary log.

The recorded depth of a sample is the depth of the crystal centre when the
sample is closed (the trigger depth), as in the acquisition software.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Iterable, Optional, Union

import numpy as np
import pandas as pd

SAMPLING_MODES = ("depth", "time")
FILTERS = ("none", "running_average", "time_constant")
DIRECTIONS = ("up", "down")


@dataclass
class Acquisition:
    """
    Settings of the logging run and the acquisition software.

    speed : float
        Logging speed (m/min). Century 9012: 9 m/min (30 ft/min) recommended.
    sampling : "depth" or "time"
        "depth": a sample every ``sample_step`` of cable (winch encoder);
        "time": a sample every ``sample_interval`` seconds.
    sample_step : float
        Depth step (m) for depth-triggered sampling (LAS header ``STEP``).
    sample_interval : float
        Sample time (s) for time-triggered sampling.
    filter : "none", "running_average" or "time_constant"
        Smoothing applied by the software to the count rate.
    filter_samples : int
        Running average length (samples).
    filter_centered : bool
        Centred running average (post-processing) instead of a trailing one
        (real-time display); a centred one does not shift the log.
    time_constant : float
        RC time constant (s) of the ``time_constant`` filter.
    direction : "up" or "down"
        Logging direction; a causal filter shifts the log in this direction.
    dead_time : float
        Detector and electronics dead time (s), non-paralysable.
    dead_time_correction : bool
        The software corrects the count rate for the dead time.
    background_cps : float
        Count rate (counts/s) not from the formation: tool and cosmic.
    counting_noise : bool
        Poisson counting statistics; False gives the expected log (motion and
        filter only), useful to see the smearing alone.
    seed : int
        Random seed of the Poisson draw.
    """
    speed: float = 9.0
    sampling: str = "depth"
    sample_step: float = 0.01
    sample_interval: float = 0.1
    filter: str = "none"
    filter_samples: int = 10
    filter_centered: bool = False
    time_constant: float = 1.0
    direction: str = "up"
    dead_time: float = 5e-6
    dead_time_correction: bool = False
    background_cps: float = 0.0
    counting_noise: bool = True
    seed: int = 12345

    def __post_init__(self) -> None:
        if self.speed <= 0:
            raise ValueError("speed must be positive (m/min)")
        if self.sampling not in SAMPLING_MODES:
            raise ValueError(f"sampling must be one of {SAMPLING_MODES}")
        if self.filter not in FILTERS:
            raise ValueError(f"filter must be one of {FILTERS}")
        if self.direction not in DIRECTIONS:
            raise ValueError(f"direction must be one of {DIRECTIONS}")
        if self.sampling == "depth" and self.sample_step <= 0:
            raise ValueError("sample_step must be positive (m)")
        if self.sampling == "time" and self.sample_interval <= 0:
            raise ValueError("sample_interval must be positive (s)")
        if self.filter == "running_average" and int(self.filter_samples) < 1:
            raise ValueError("filter_samples must be at least 1")
        if self.filter == "time_constant" and self.time_constant <= 0:
            raise ValueError("time_constant must be positive (s)")
        if self.dead_time < 0 or self.background_cps < 0:
            raise ValueError("dead_time and background_cps must not be negative")

    @property
    def speed_m_s(self) -> float:
        return self.speed / 60.0

    @property
    def depth_step(self) -> float:
        """Depth (m) the tool moves during one sample."""
        return self.sample_step if self.sampling == "depth" else self.speed_m_s * self.sample_interval

    @property
    def sample_time(self) -> float:
        """Counting time (s) of one sample."""
        return self.depth_step / self.speed_m_s


def _acquisition(a: Union[Acquisition, dict, None]) -> Acquisition:
    if a is None:
        return Acquisition()
    return a if isinstance(a, Acquisition) else Acquisition(**a)


def _filter(x: np.ndarray, var: np.ndarray, acq: Acquisition, dt: float):
    """Filter the rates ``x`` (in recording order) and propagate their variance."""
    if acq.filter == "none":
        return x.copy(), var.copy()
    if acq.filter == "running_average":
        n = int(acq.filter_samples)
        k = np.ones(n)
        if acq.filter_centered:
            # same-length centred window, shortened at the ends
            cnt = np.convolve(np.ones_like(x), k, mode="same")
            y = np.convolve(x, k, mode="same") / cnt
            v = np.convolve(var, k, mode="same") / cnt ** 2
        else:
            cnt = np.convolve(np.ones_like(x), k)[:len(x)]
            y = np.convolve(x, k)[:len(x)] / cnt
            v = np.convolve(var, k)[:len(x)] / cnt ** 2
        return y, v
    # RC filter: y_k = y_{k-1} + alpha (x_k - y_{k-1})
    alpha = 1.0 - np.exp(-dt / acq.time_constant)
    y, v = np.empty_like(x), np.empty_like(var)
    y[0], v[0] = x[0], var[0]
    for j in range(1, len(x)):
        y[j] = y[j - 1] + alpha * (x[j] - y[j - 1])
        v[j] = (1.0 - alpha) ** 2 * v[j - 1] + alpha ** 2 * var[j]
    return y, v


def log_at_speed(static_log: pd.DataFrame, acquisition: Union[Acquisition, dict, None] = None,
                 cps_per_api: Optional[float] = None, top: Optional[float] = None,
                 bottom: Optional[float] = None, **settings) -> pd.DataFrame:
    """
    Gamma-ray log recorded by a moving tool.

    Parameters
    ----------
    static_log : DataFrame
        Output of ``GammaGeometry.run()``: at least ``depth`` and ``cps``
        (stationary count rate, counts/s). ``GR_api`` gives the calibration
        factor if ``cps_per_api`` is not given; ``GR_true`` is carried over.
    acquisition : Acquisition or dict
        Logging and software settings; keyword ``settings`` override them,
        e.g. ``log_at_speed(log, speed=18, filter="time_constant")``.
    cps_per_api : float, optional
        Calibration factor (counts/s per API), e.g. ``GammaGeometry.calibrate()
        ["cps_per_api"]`` or the tool's calibration sheet.
    top, bottom : float, optional
        Logged interval (m); default the stations of ``static_log``.

    Returns
    -------
    DataFrame, one row per recorded sample, sorted by depth:
      depth (m, at the end of the sample), time (s from the start of the run),
      expected_counts, counts (recorded), cps_raw (recorded rate, dead-time
      corrected if enabled), cps (after the filter), cps_err (1-sigma counting
      error of ``cps``), GR_api, GR_err, GR_static (stationary log at that
      depth, no noise, no motion) and GR_true if ``static_log`` has it.
    """
    acq = _acquisition(acquisition)
    if settings:
        acq = replace(acq, **settings)
    s = static_log.sort_values("depth")
    z = s["depth"].to_numpy(dtype=float)
    rate = s["cps"].to_numpy(dtype=float)
    if len(z) < 2:
        raise ValueError("the stationary log needs at least two stations")
    if cps_per_api is None:
        if "GR_api" not in s:
            raise ValueError("give cps_per_api or a static log with a GR_api column")
        ok = s["GR_api"].to_numpy() > 0
        cps_per_api = float(np.median(rate[ok] / s["GR_api"].to_numpy()[ok]))

    z0 = z[0] if top is None else max(float(top), z[0])
    z1 = z[-1] if bottom is None else min(float(bottom), z[-1])
    dz, dt = acq.depth_step, acq.sample_time
    n = int(np.floor((z1 - z0) / dz + 1e-9))
    if n < 1:
        raise ValueError("the logged interval is shorter than one sample")

    # sample edges in recording order
    k = np.arange(n + 1) * dz
    edges = z1 - k if acq.direction == "up" else z0 + k
    # cumulative integral of the stationary count rate along depth, exact for
    # the piecewise-linear rate: trapezoids on the stations and sample edges
    zz = np.union1d(z, edges)
    rr = np.interp(zz, z, rate)
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (rr[1:] + rr[:-1]) * np.diff(zz))])
    integ = np.abs(np.diff(np.interp(edges, zz, cum)))         # counts.m/s per sample
    true_rate = integ / dz + acq.background_cps                # mean rate seen in the sample
    live_rate = true_rate / (1.0 + true_rate * acq.dead_time)  # non-paralysable dead time
    expected = live_rate * dt

    if acq.counting_noise:
        counts = np.random.default_rng(acq.seed).poisson(expected).astype(float)
    else:
        counts = expected.copy()
    raw = counts / dt
    var = expected / dt ** 2                                   # Poisson variance of the rate
    if acq.dead_time_correction and acq.dead_time > 0:
        d = 1.0 - raw * acq.dead_time
        raw = raw / np.maximum(d, 1e-12)
        dexp = 1.0 - live_rate * acq.dead_time
        var = var / dexp ** 4                                  # d/dm [m / (1 - m tau)] = 1 / (1 - m tau)^2

    filt, fvar = _filter(raw, var, acq, dt)
    depth = edges[1:]
    out = pd.DataFrame({
        "depth": depth,
        "time": np.arange(1, n + 1) * dt,
        "expected_counts": expected,
        "counts": counts,
        "cps_raw": raw,
        "cps": filt,
        "cps_err": np.sqrt(fvar),
    })
    out["GR_api"] = out["cps"] / cps_per_api
    out["GR_err"] = out["cps_err"] / cps_per_api
    out["GR_static"] = np.interp(depth, z, rate) / cps_per_api
    if "GR_true" in s:
        idx = np.clip(np.searchsorted(z, depth), 0, len(z) - 1)
        out["GR_true"] = s["GR_true"].to_numpy()[idx]
    out.attrs["acquisition"] = asdict(acq)
    out.attrs["cps_per_api"] = cps_per_api
    return out.sort_values("depth").reset_index(drop=True)


def logging_speed_study(static_log: pd.DataFrame, speeds: Iterable[float],
                        acquisition: Union[Acquisition, dict, None] = None,
                        cps_per_api: Optional[float] = None, **settings) -> pd.DataFrame:
    """``log_at_speed`` for several speeds (m/min), stacked with a ``speed``
    column. Each speed gets its own random seed (``seed + i``)."""
    acq = _acquisition(acquisition)
    if settings:
        acq = replace(acq, **settings)
    parts = [log_at_speed(static_log, replace(acq, speed=float(v), seed=acq.seed + i), cps_per_api)
             .assign(speed=float(v)) for i, v in enumerate(speeds)]
    return pd.concat(parts, ignore_index=True)
