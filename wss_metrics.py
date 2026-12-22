
import json
from pathlib import Path
import warnings

import numpy as np


def compute_wss_metrics(series, times_s=None, *, centerline=None,
                        inlet_point=None, wss_epsilon=1e-8):
    points, faces = series.mesh
    points, faces = np.asarray(points), np.asarray(faces)
    steps = np.asarray(series.steps)
    tau = np.asarray(series.wss, dtype=float)
    normals = np.asarray(series.normals, dtype=float)
    wall = np.asarray(series.valid_points)
    caps = np.asarray(series.cap_faces)
    point_ids = np.asarray(series.source_point_ids)
    cell_ids = np.asarray(series.source_cell_ids)
    if (points.ndim != 2 or points.shape[1] != 3 or not len(points)
            or not np.isfinite(points).all()
            or faces.ndim != 1 or faces.dtype.kind not in "iu"):
        raise ValueError("Use the unchanged polygonal mesh from WSSSeries.")
    if (steps.ndim != 1 or not len(steps) or steps.dtype.kind not in "iu"
            or len(np.unique(steps)) != len(steps)):
        raise ValueError("series.steps must contain unique integer step numbers.")
    if tau.shape != (len(steps), len(points), 3) or normals.shape != points.shape:
        raise ValueError("WSS must be (steps, points, 3); normals must be (points, 3).")
    if wall.shape != (len(points),) or wall.dtype.kind != "b":
        raise ValueError("valid_points must be one Boolean per surface point.")
    if (point_ids.shape != (len(points),) or cell_ids.ndim != 1
            or caps.shape != cell_ids.shape or caps.dtype.kind != "b"):
        raise ValueError("Preserve WSSSeries source IDs and its per-polygon cap mask.")
    wss_epsilon = float(wss_epsilon)
    if not np.isfinite(wss_epsilon) or wss_epsilon < 0:
        raise ValueError("wss_epsilon must be finite and nonnegative.")
    if times_s is None:
        if len(steps) > 1:
            raise ValueError("Supply physical times_s for every WSS step; step numbers are not times.")
    else:
        times_s = np.asarray(times_s, dtype=float)
        if (times_s.shape != steps.shape or not np.isfinite(times_s).all()
                or np.any(np.diff(times_s) <= 0)):
            raise ValueError("times_s must be finite, strictly increasing, and match series.steps.")

    # Use WSS_from_velo's wall normals, rather than introducing a second plane.
    lengths = np.linalg.norm(normals, axis=1)
    normal_valid = wall & np.isfinite(normals).all(axis=1) & (lengths > 0)
    normal_valid &= np.isfinite(lengths)
    unit_normal = np.full_like(normals, np.nan)
    unit_normal[normal_valid] = normals[normal_valid] / lengths[normal_valid, None]
    normal_component = np.sum(tau * unit_normal, axis=2)
    original_magnitude = np.linalg.norm(tau, axis=2)
    normal_fraction = np.full(original_magnitude.shape, np.nan)
    np.divide(np.abs(normal_component), original_magnitude, out=normal_fraction,
              where=np.isfinite(original_magnitude) & (original_magnitude > wss_epsilon))
    large_normal = normal_fraction > 0.01
    if large_normal.any():
        warnings.warn(
            f"Removed a normal component exceeding 1% of WSS at {large_normal.sum()} "
            f"point/step samples (maximum {np.nanmax(normal_fraction):.1%}). "
            "Check WSS/normal correspondence before interpreting the metrics.",
            stacklevel=2,
        )
    tau = tau - normal_component[..., None] * unit_normal
    wss_valid = np.isfinite(tau).all(axis=2)
    tau[~wss_valid] = np.nan
    magnitude = np.linalg.norm(tau, axis=2)
    instantaneous = {
        "wss_magnitude": magnitude,
        "wss_valid": wss_valid,
        "normal_component_fraction": normal_fraction,
    }
    result = {
        "mesh": (points, faces), "steps": steps, "times_s": times_s,
        "wss": tau, "normals": unit_normal, "valid_points": wall,
        "cap_faces": caps, "source_point_ids": point_ids,
        "source_cell_ids": cell_ids, "instantaneous": instantaneous,
        "summary": {},
        "metadata": {
            **series.metadata,
            "association": "point",
            "wss_units": series.metadata.get("wss_units", "input WSS units"),
            "time_units": "s", "angle_units": "degrees",
            "coverage_units": "fraction", "reversed_time_units": "percent",
            "time_note": "Physical timestamps supplied; no inferred cycle or periodic closure."
                         if times_s is not None else "Single snapshot; physical time unknown.",
            "observation_interval_s": [float(times_s[0]), float(times_s[-1])]
                                      if times_s is not None else None,
            "duration_s": float(times_s[-1] - times_s[0]) if times_s is not None else None,
            "integration": "trapezoidal sampled quantities; two valid endpoints per interval",
            "missing_data": "full-interval averages undefined; reverse percentage uses valid duration",
            "wss_epsilon": wss_epsilon,
            "reference": "surface_directions projected onto WSSSeries tangent plane"
                         if centerline is not None else None,
            "backward_definition": "wss_parallel < 0 at direction_valid samples",
            "normal_projection_warning_count": int(large_normal.sum()),
        },
    }

    if centerline is not None:
        from surface_directions import compute_surface_directions

        reference, _, _ = compute_surface_directions(
            result["mesh"], centerline, inlet_point=inlet_point, cap_faces=caps)
        reference = reference - np.sum(reference * unit_normal, axis=1)[:, None] * unit_normal
        ref_length = np.linalg.norm(reference, axis=1)
        ref_valid = normal_valid & np.isfinite(ref_length) & (ref_length > 1e-8)
        reference[~ref_valid] = np.nan
        reference[ref_valid] /= ref_length[ref_valid, None]
        result["reference"] = reference
        parallel = np.sum(tau * reference, axis=2)
        direction_valid = wss_valid & ref_valid & (magnitude > wss_epsilon)
        cosine = np.full(magnitude.shape, np.nan)
        np.divide(parallel, magnitude, out=cosine, where=direction_valid)
        instantaneous.update(
            wss_parallel=parallel,
            angle_degrees=np.degrees(np.arccos(np.clip(cosine, -1, 1))),
            direction_valid=direction_valid,
            backward=direction_valid & (parallel < 0),
        )

    if len(steps) == 1:
        return result

    dt = np.diff(times_s)
    duration = times_s[-1] - times_s[0]

    def average(values):
        # NaN at any endpoint deliberately makes a full-interval average NaN.
        return np.tensordot(dt / duration, values[:-1] * 0.5 + values[1:] * 0.5, axes=(0, 0))

    tawss = average(magnitude)
    mean_vector = average(tau)
    mean_magnitude = np.linalg.norm(mean_vector, axis=1)
    ratio = np.full(len(points), np.nan)
    np.divide(mean_magnitude, tawss, out=ratio, where=tawss > wss_epsilon)
    available = wss_valid.any(axis=0)
    minimum = np.where(available, np.min(np.where(wss_valid, magnitude, np.inf), axis=0), np.nan)
    peak = np.where(available, np.max(np.where(wss_valid, magnitude, -np.inf), axis=0), np.nan)
    valid_time = np.sum(dt[:, None] * (wss_valid[:-1] & wss_valid[1:]), axis=0)
    summary = result["summary"]
    summary.update(
        tawss=tawss, mean_wss_vector=mean_vector, mean_wss_magnitude=mean_magnitude,
        peak_wss=peak, minimum_wss=minimum, wss_magnitude_range=peak - minimum,
        osi=0.5 * (1 - np.clip(ratio, 0, 1)),
        wss_valid_time_s=valid_time, wss_coverage_fraction=valid_time / duration,
    )
    if centerline is not None:
        valid = instantaneous["direction_valid"]
        backward = instantaneous["backward"]
        weights = dt[:, None] * (valid[:-1] & valid[1:])
        direction_time = weights.sum(axis=0)
        reverse_time = np.sum(weights * (backward[:-1] * 0.5 + backward[1:] * 0.5), axis=0)
        percent = np.full(len(points), np.nan)
        np.divide(100 * reverse_time, direction_time, out=percent, where=direction_time > 0)
        summary.update(
            reversed_time_percent=percent,
            backward_wss_strength=average(np.maximum(-instantaneous["wss_parallel"], 0)),
            direction_valid_time_s=direction_time,
            direction_coverage_fraction=direction_time / duration,
        )
    return result


def save_wss_metrics(metrics, filename):
    filename = Path(filename)
    if filename.suffix.lower() != ".npz":
        raise ValueError("Use an .npz filename.")
    arrays = {key: value for key, value in metrics.items() if isinstance(value, np.ndarray)}
    arrays.update(points=metrics["mesh"][0], faces=metrics["mesh"][1],
                  metadata_json=np.asarray(json.dumps(metrics["metadata"])))
    for group in ("instantaneous", "summary"):
        arrays.update({f"{group}__{key}": value for key, value in metrics[group].items()})
    filename.parent.mkdir(parents=True, exist_ok=True)
    with filename.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    return filename


def load_wss_metrics(filename):
    """Reload the dictionary produced by save_wss_metrics(), using NumPy only."""
    with np.load(filename, allow_pickle=False) as data:
        result = {"mesh": (data["points"], data["faces"]), "times_s": None,
                  "metadata": json.loads(str(data["metadata_json"])),
                  "instantaneous": {}, "summary": {}}
        for key in data.files:
            if key in ("points", "faces", "metadata_json"):
                continue
            if key.startswith(("instantaneous__", "summary__")):
                group, name = key.split("__", 1)
                result[group][name] = data[key]
            else:
                result[key] = data[key]
    return result


def _self_check():
    """Small runnable check: uneven times, cancellation, zero and missing WSS."""
    from types import SimpleNamespace

    series = SimpleNamespace(
        mesh=(np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]),
              np.array([3, 0, 1, 2])),
        steps=np.array([1, 2, 3]),
        wss=np.zeros((3, 3, 3)), normals=np.tile([0., 0., 1.], (3, 1)),
        valid_points=np.ones(3, dtype=bool), cap_faces=np.array([False]),
        source_point_ids=np.arange(3), source_cell_ids=np.array([0]),
        metadata={"wss_units": "Pa"},
    )
    series.wss[:, 0, 0] = [1, 1, -1]
    series.wss[1, 2] = np.nan
    result = compute_wss_metrics(series, [0, 1, 4])
    summary = result["summary"]
    np.testing.assert_allclose(summary["tawss"][:2], [1, 0])
    np.testing.assert_allclose(summary["mean_wss_magnitude"][0], 0.25)
    np.testing.assert_allclose(summary["osi"][0], 0.375)
    assert np.isnan(summary["osi"][1]) and np.isnan(summary["tawss"][2])
    assert summary["wss_coverage_fraction"][2] == 0
    assert "angle_degrees" not in result["instantaneous"]
    print("WSS metrics self-check passed.")


if __name__ == "__main__":
    _self_check()

pass