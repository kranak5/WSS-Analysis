from pathlib import Path
import numpy as np


# -------------------------- INPUT AND MODE --------------------------
INPUT_FILENAME = r"C:\Users\milan\Documents\BME\Final Thesis\Simulations\Stenosis50LEFT.vtu"
# A saved WSS_from_velo .npz also works and skips velocity reconstruction.
MODE = "both"                    # "fixed_points", "wss_metrics", or "both"
START_STEP = 1                    # Inclusive; used only for a VTU input.
END_STEP = 50                     # An NPZ uses all of its saved steps.
FIELD_PREFIX = "velocity_t"
ASSOCIATION = "auto"

# Existing simulation settings from WSS_from_velo.py; verify for each dataset.
VISCOSITY_PA_S = 0.0035
LENGTH_TO_M = 0.01
VELOCITY_TO_M_PER_S = 0.01

# Same original clipping state and coordinate units as the input VTU.
# These settings are used only when reconstructing WSS from a VTU.
PVSM_FILENAME = r"C:\Users\milan\Documents\BME\Final Thesis\Simulations\STATE.pvsm"
PVSM_SOURCE = None
CAP_TOLERANCE = 0.01
EXCLUDE_CAP_RIM = True
CHECK_MESH = False               # Optional existing geometry audit, before WSS.

# ---------------------------- TIME ----------------------------
# Supply TIMES_S (one actual time per selected/saved step), OR TIME_STEP_S.
# TIME_STEP_S is the interval between consecutive simulation step NUMBERS.
# No value is guessed: metrics over multiple steps require physical times.
# A WSS NPZ saved by this main also retains its times for automatic reuse.
TIMES_S = None                   # Example: [0.0, 0.02, 0.05, ...]
TIME_STEP_S = 0.8/(END_STEP - START_STEP)   # Set from your simulation, in seconds.
FIRST_TIME_S = 0.0               # Physical time of the FIRST selected step.

# ------------------------- CALCULATIONS -------------------------
DIRECTIONAL_METRICS = True       # False: strength metrics/OSI without centerlines.
CENTERLINE_FILENAME = None       # Optional existing full centerline .vtp.
# With None above, the existing picker asks for inlet, then outlets once.
INLET_POINT = None               # Usually stored as InletPoint in the centerline.
WSS_EPSILON = 1e-8               # Pa for the current WSS calculator.
FIXED_POINT_OPTIONS = {}         # Optional existing solver tolerances only.

# -------------------------- OUTPUT / VIEW --------------------------
SAVE_RESULTS = False
OUTPUT_DIRECTORY = None         # None -> wss_results beside the input file.
SHOW_VIEWER = True
SAVE_INITIAL_PNG = False         # The viewer's Save PNG button is always available.
VIEWER_OPTIONS = {
    "show_lic": True,           # Real surface LIC; needs working OpenGL support.
    "show_fixed_points": True,
    "show_labels": False,
    "show_vectors": False,     # WSS arrows; dark blue.
    "show_reference": False,   # Desired direction arrows; turquoise.
    "color_wall_by_wss": False,
    "initial_metric": None,    # Auto; or e.g. "angle_degrees", "tawss", "none".
    "surface_opacity": 1.0,    # LIC always uses an opaque wall.
    "point_radius": None,      # Automatic; otherwise a length in mesh units.
    "max_arrows": 400,
    "arrow_length": None,
    "lic_steps": 30,
    "lic_intensity": 0.65,
    "playback_interval_ms": 450,  # Display speed, not simulation time.
    "window_size": (1500, 950),
    "screenshot_scale": 2,
}


def _physical_times(steps, required, saved_times=None):
    steps = np.asarray(steps)
    if TIMES_S is not None and TIME_STEP_S is not None:
        raise ValueError("Set TIMES_S OR TIME_STEP_S, not both.")
    if TIMES_S is not None:
        times = np.asarray(TIMES_S, dtype=float)
    elif TIME_STEP_S is not None:
        dt = float(TIME_STEP_S)
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("TIME_STEP_S must be a positive duration in seconds.")
        times = float(FIRST_TIME_S) + (steps - steps[0]) * dt
    elif saved_times is not None:
        times = np.asarray(saved_times, dtype=float)
    elif required and len(steps) > 1:
        raise ValueError("Set TIMES_S or TIME_STEP_S in main.py for temporal WSS metrics.")
    else:
        return None
    if (times.shape != steps.shape or not np.isfinite(times).all()
            or np.any(np.diff(times) <= 0)):
        raise ValueError("Physical times must match the selected steps and increase strictly.")
    return times


def main():
    if MODE not in ("fixed_points", "wss_metrics", "both"):
        raise ValueError('MODE must be "fixed_points", "wss_metrics", or "both".')
    want_fixed = MODE in ("fixed_points", "both")
    want_metrics = MODE in ("wss_metrics", "both")
    source = Path(INPUT_FILENAME)
    if not source.is_file():
        raise FileNotFoundError(f"Set INPUT_FILENAME in main.py to an existing VTU or WSS NPZ: {source}")
    if source.suffix.lower() not in (".vtu", ".npz"):
        raise ValueError("Input must be a velocity volume .vtu or a WSS_from_velo .npz.")
    output = Path(OUTPUT_DIRECTORY) if OUTPUT_DIRECTORY is not None else source.parent / "wss_results"

    from WSS_from_velo import velocity_to_wss, load_wss_series, save_wss_series
    if source.suffix.lower() == ".npz":
        series = load_wss_series(source)
        times = _physical_times(series.steps, want_metrics, series.metadata.get("times_s"))
    else:
        # Reject missing physical times before expensive reconstruction/picking.
        from WSS_from_velo import _step_range
        times = _physical_times(_step_range(START_STEP, END_STEP), want_metrics)
        if CHECK_MESH:
            from mesh_check import check_mesh
            report = check_mesh(source, output / (source.stem + "_mesh_check"),
                                pvsm_filename=PVSM_FILENAME, pvsm_source=PVSM_SOURCE,
                                cap_tolerance=CAP_TOLERANCE)
            if report["status"] == "incomplete":
                raise RuntimeError("Mesh audit could not complete; check its report before continuing.")
        series = velocity_to_wss(
            source, START_STEP, END_STEP, viscosity_pa_s=VISCOSITY_PA_S,
            length_to_m=LENGTH_TO_M, velocity_to_m_per_s=VELOCITY_TO_M_PER_S,
            field_prefix=FIELD_PREFIX, association=ASSOCIATION,
            pvsm_filename=PVSM_FILENAME, pvsm_source=PVSM_SOURCE,
            cap_tolerance=CAP_TOLERANCE, exclude_cap_rim=EXCLUDE_CAP_RIM)
    prefix = output / f"{source.stem}_t{series.steps[0]}_t{series.steps[-1]}"
    # Preserve physical times in new result archives without editing any module.
    if times is not None:
        series.metadata = {**series.metadata, "times_s": times.tolist(), "time_units": "s"}
    if SAVE_RESULTS and source.suffix.lower() == ".vtu":
        save_wss_series(series, str(prefix) + "_wss")

    metrics, fixed = None, None
    if want_metrics:
        from wss_metrics import compute_wss_metrics, save_wss_metrics
        centerline = None
        if DIRECTIONAL_METRICS:
            import vtk
            if CENTERLINE_FILENAME is None:
                from surface_directions import compute_centerline
                centerline = compute_centerline(series.mesh)
            else:
                path = Path(CENTERLINE_FILENAME)
                reader = vtk.vtkXMLPolyDataReader()
                if not path.is_file() or not reader.CanReadFile(str(path)):
                    raise ValueError(f"Cannot read centerline VTP: {path}")
                reader.SetFileName(str(path))
                reader.Update()
                centerline = reader.GetOutput()
            if SAVE_RESULTS and CENTERLINE_FILENAME is None:
                output.mkdir(parents=True, exist_ok=True)
                writer = vtk.vtkXMLPolyDataWriter()
                writer.SetFileName(str(prefix) + "_centerline.vtp")
                writer.SetInputData(centerline)
                if writer.Write() != 1:
                    raise OSError("Could not save the selected centerline.")
        metrics = compute_wss_metrics(series, times, centerline=centerline,
                                      inlet_point=INLET_POINT, wss_epsilon=WSS_EPSILON)
        if SAVE_RESULTS:
            save_wss_metrics(metrics, str(prefix) + "_metrics.npz")

    if want_fixed:
        from fixed_points_module import compute_fixed_points_series
        from fixed_points_visualization import save_fixed_points_series
        fixed = compute_fixed_points_series(series, **FIXED_POINT_OPTIONS)
        if times is not None:
            fixed.metadata.update(times_s=times.tolist(), time_units="s",
                                  time_note="Physical times supplied by main.py.")
        if SAVE_RESULTS:
            save_fixed_points_series(fixed, str(prefix) + "_fixed_points")

    if SHOW_VIEWER or SAVE_INITIAL_PNG:
        from fixed_points_visualization import show_wss_results
        show_wss_results(fixed_points=fixed, metrics=metrics, times_s=times,
                         show=SHOW_VIEWER,
                         screenshot_filename=str(prefix) + "_map.png" if SAVE_INITIAL_PNG else None,
                         **VIEWER_OPTIONS)
    print(f"Finished: {MODE}; {len(series.steps)} WSS snapshots.")
    return {"wss": series, "fixed_points": fixed, "metrics": metrics}


if __name__ == "__main__":
    main()
