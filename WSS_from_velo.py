from dataclasses import dataclass
import json
from pathlib import Path
import re
import warnings

import numpy as np
import vtk
from vtkmodules.util import numpy_support as VN


@dataclass
class WSSSeries:
    mesh: tuple
    steps: np.ndarray
    wss: np.ndarray
    normals: np.ndarray
    valid_points: np.ndarray
    cap_faces: np.ndarray
    source_point_ids: np.ndarray
    source_cell_ids: np.ndarray
    metadata: dict

    def at_step(self, step):
        """Return the (N,3) WSS vector array for an actual step number."""
        matches = np.flatnonzero(self.steps == step)
        if not len(matches):
            raise KeyError(f"Step {step} was not calculated; available: {self.steps.tolist()}")
        return self.wss[matches[0]]


def _positive(value, name):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a positive finite number, not a Boolean.")
    try:
        value = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Set {name} explicitly to a positive finite number.") from exc
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number.")
    return value


def _step_range(start, end):
    for value in (start, end):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
            raise ValueError("start_step and end_step must be integers.")
    if start < 1 or end < start:
        raise ValueError("Require 1 <= start_step <= end_step (both ends included).")
    return np.arange(start, end + 1, dtype=np.int64)


def read_volume(input_filename):
    """Read supported volume data; mesh-quality auditing belongs to mesh_check.py."""
    path = Path(input_filename)
    if not path.is_file():
        raise FileNotFoundError(f"VTU file not found: {path}")
    reader = vtk.vtkXMLUnstructuredGridReader()
    if not reader.CanReadFile(str(path)):
        raise ValueError(f"Cannot read VTU: {path}")
    reader.SetFileName(str(path))
    reader.Update()
    grid = reader.GetOutput()
    if not grid.GetNumberOfPoints() or not grid.GetNumberOfCells():
        raise ValueError("The VTU has no points or cells.")
    if not np.isfinite(VN.vtk_to_numpy(grid.GetPoints().GetData())).all():
        raise ValueError("Mesh coordinates contain NaN or infinity.")
    allowed = {vtk.VTK_TETRA, vtk.VTK_HEXAHEDRON, vtk.VTK_VOXEL,
               vtk.VTK_WEDGE, vtk.VTK_PYRAMID}
    distinct = vtk.vtkCellTypes()
    if hasattr(grid, "GetDistinctCellTypes"):  # VTK 9.6 and later
        grid.GetDistinctCellTypes(distinct)
    else:  # Older VTK uses the output-argument overload.
        grid.GetCellTypes(distinct)
    types = {distinct.GetCellType(i) for i in range(distinct.GetNumberOfTypes())}
    if not types <= allowed:
        raise ValueError(
            f"Unsupported cell types {sorted(types - allowed)}. Use a pure 3D mesh "
            "of linear tetrahedra, hexahedra, voxels, wedges or pyramids. "
            "Surface-only, mixed-dimensional and higher-order meshes are not supported."
        )
    # Representation guards only: invalid references/counts are unsafe in VTK.
    cells = grid.GetCells()
    conn = VN.vtk_to_numpy(cells.GetConnectivityArray())
    offsets = VN.vtk_to_numpy(cells.GetOffsetsArray())
    sizes = np.zeros(256, dtype=int)
    for kind, count in ((vtk.VTK_TETRA, 4), (vtk.VTK_HEXAHEDRON, 8),
                        (vtk.VTK_VOXEL, 8), (vtk.VTK_WEDGE, 6), (vtk.VTK_PYRAMID, 5)):
        sizes[kind] = count
    if (np.any(conn < 0) or np.any(conn >= grid.GetNumberOfPoints())
            or offsets[0] != 0 or offsets[-1] != len(conn)
            or np.any(np.diff(offsets) != sizes[VN.vtk_to_numpy(grid.GetCellTypesArray())])):
        raise ValueError('Invalid volume connectivity or cell vertex counts.')
    result = vtk.vtkUnstructuredGrid()
    result.ShallowCopy(grid)
    return result


def _polygons(packed):
    offset = 0
    while offset < len(packed):
        count = int(packed[offset])
        yield packed[offset + 1:offset + 1 + count]
        offset += count + 1


def surface_from_volume(grid):

    # Geometry only: do not duplicate all 50 velocity arrays on the surface.
    geometry = vtk.vtkUnstructuredGrid()
    geometry.CopyStructure(grid)
    extract = vtk.vtkDataSetSurfaceFilter()
    extract.SetInputData(geometry)
    extract.PassThroughPointIdsOn()
    extract.PassThroughCellIdsOn()
    extract.Update()
    surface = extract.GetOutput()
    points = VN.vtk_to_numpy(surface.GetPoints().GetData()).astype(float, copy=True)
    packed_vtk = vtk.vtkIdTypeArray()
    surface.GetPolys().ExportLegacyFormat(packed_vtk)
    faces = VN.vtk_to_numpy(packed_vtk).copy()
    pids = VN.vtk_to_numpy(surface.GetPointData().GetArray("vtkOriginalPointIds")).copy()
    cids = VN.vtk_to_numpy(surface.GetCellData().GetArray("vtkOriginalCellIds")).copy()
    if len(faces) == 0 or surface.GetNumberOfCells() != surface.GetNumberOfPolys():
        raise ValueError("Could not extract a polygonal boundary from the volume.")
    return (points, faces), pids, cids


def _wall_normals(grid, mesh, source_cell_ids, caps, exclude_cap_rim):
    """Area-weighted point normals from wall faces, oriented using fluid cells."""
    points, packed = mesh
    sums = np.zeros_like(points)
    weights = np.zeros(len(points))
    cap_vertices = np.zeros(len(points), dtype=bool)
    undefined = np.zeros(len(points), dtype=bool)
    volume_points = VN.vtk_to_numpy(grid.GetPoints().GetData())
    for face_id, ids in enumerate(_polygons(packed)):
        if caps[face_id]:
            cap_vertices[ids] = True
            continue
        xyz = points[ids]
        local = xyz - xyz[0]
        area_vector = np.cross(local, np.roll(local, -1, axis=0)).sum(axis=0)
        length = np.linalg.norm(area_vector)
        if not np.isfinite(length) or length == 0:
            undefined[ids] = True
            continue
        cell = grid.GetCell(int(source_cell_ids[face_id]))
        cell_ids = [cell.GetPointId(i) for i in range(cell.GetNumberOfPoints())]
        toward_fluid = volume_points[cell_ids].mean(axis=0) - xyz.mean(axis=0)
        orientation = np.dot(area_vector, toward_fluid)
        if abs(orientation) <= 1e-12 * length * np.linalg.norm(toward_fluid):
            undefined[ids] = True
            continue
        if orientation < 0:
            area_vector *= -1
        np.add.at(sums, ids, area_vector)
        np.add.at(weights, ids, length)
    lengths = np.linalg.norm(sums, axis=1)
    valid = ~undefined & np.isfinite(lengths) & (weights > 0) & (lengths > 1e-12 * weights)
    if exclude_cap_rim:
        valid &= ~cap_vertices
    normals = np.full_like(points, np.nan)
    normals[valid] = sums[valid] / lengths[valid, None]
    return normals, valid


def _select_fields(grid, steps, prefix, association):
    if association not in ("auto", "point", "cell"):
        raise ValueError("association must be 'auto', 'point', or 'cell'.")
    if not isinstance(prefix, str) or not prefix:
        raise ValueError("field_prefix must be a nonempty string.")
    expected = [f"{prefix}{step}" for step in steps]
    selections = []
    for name in expected:
        found = [kind for kind, data in (("point", grid.GetPointData()),
                                         ("cell", grid.GetCellData())) if data.HasArray(name)]
        if association == "auto":
            if len(found) > 1:
                raise ValueError(f"{name} exists on both points and cells; set association explicitly.")
            kind = found[0] if found else None
        else:
            kind = association if association in found else None
        if kind is None:
            pattern = re.compile(re.escape(prefix) + r"(\d+)$")
            available = set()
            for data in (grid.GetPointData(), grid.GetCellData()):
                for i in range(data.GetNumberOfArrays()):
                    match = pattern.fullmatch(data.GetArrayName(i) or "")
                    if match:
                        available.add(int(match.group(1)))
            raise ValueError(f"Missing {name!r} for association={association!r}. "
                             f"Available velocity step numbers: {sorted(available)}")
        data = grid.GetPointData() if kind == "point" else grid.GetCellData()
        array = data.GetArray(name)
        count = grid.GetNumberOfPoints() if kind == "point" else grid.GetNumberOfCells()
        if array is None or array.GetNumberOfComponents() != 3 or array.GetNumberOfTuples() != count:
            raise ValueError(f"{name} must be a numeric ({count}, 3) velocity array.")
        if not np.isfinite(VN.vtk_to_numpy(array)).all():
            raise ValueError(f"{name} contains NaN or infinity; repair the input velocity field.")
        selections.append((name, kind))
    return selections


def _surface_gradient(grid, name, association, surface_point_ids):
    # Work on one double-precision field at a time. Never modify source arrays.
    work = vtk.vtkUnstructuredGrid()
    work.CopyStructure(grid)
    source = grid.GetPointData() if association == "point" else grid.GetCellData()
    velocity = VN.numpy_to_vtk(np.asarray(VN.vtk_to_numpy(source.GetArray(name)),
                                        dtype=np.float64), deep=True)
    velocity.SetName("_velocity")
    target = work.GetPointData() if association == "point" else work.GetCellData()
    target.AddArray(velocity)
    grad = vtk.vtkGradientFilter()
    grad.SetInputData(work)
    field_kind = (vtk.vtkDataObject.FIELD_ASSOCIATION_POINTS if association == "point"
                  else vtk.vtkDataObject.FIELD_ASSOCIATION_CELLS)
    grad.SetInputScalars(field_kind, "_velocity")
    grad.SetResultArrayName("_gradient")
    grad.SetContributingCellOption(vtk.vtkGradientFilter.DataSetMax)
    grad.SetReplacementValueOption(vtk.vtkGradientFilter.NaN)
    grad.FasterApproximationOff()
    grad.Update()
    output = grad.GetOutput()
    if association == "cell":
        # Cell-centred gradients must be interpolated to boundary vertices.
        to_points = vtk.vtkCellDataToPointData()
        to_points.SetInputData(output)
        to_points.ProcessAllArraysOff()
        to_points.AddCellDataArray("_gradient")
        to_points.Update()
        output = to_points.GetOutput()
    result = output.GetPointData().GetArray("_gradient")
    if result is None or result.GetNumberOfComponents() != 9:
        raise RuntimeError(f"VTK could not compute velocity gradients for {name}.")
    return VN.vtk_to_numpy(result)[surface_point_ids].reshape(-1, 3, 3).copy()


def velocity_to_wss(input_filename, start_step, end_step, *,
                    viscosity_pa_s, length_to_m, velocity_to_m_per_s,
                    field_prefix="velocity_t", association="auto",
                    cap_faces=None, pvsm_filename=None, pvsm_source=None,
                    cap_tolerance=None, exclude_cap_rim=True,
                    output_prefix=None, verbose=True):
    steps = _step_range(start_step, end_step)
    mu = _positive(viscosity_pa_s, "viscosity_pa_s")
    length_scale = _positive(length_to_m, "length_to_m")
    velocity_scale = _positive(velocity_to_m_per_s, "velocity_to_m_per_s")
    if cap_faces is not None and pvsm_filename is not None:
        raise ValueError("Supply cap_faces OR pvsm_filename, not both.")
    if output_prefix is not None:
        if Path(str(output_prefix) + ".vtu").resolve() == Path(input_filename).resolve():
            raise ValueError("Choose an output_prefix that does not overwrite the input VTU.")
    if verbose:
        print(f"Loading volume: {input_filename}")
    grid = read_volume(input_filename)
    fields = _select_fields(grid, steps, field_prefix, association)
    if any(kind == "cell" for _, kind in fields):
        warnings.warn("Cell-centred velocity: VTK reconstructs gradients and averages them "
                      "to wall vertices. Boundary estimates may be biased; compare with "
                      "solver-exported wall gradients/WSS or a mesh-refinement study.", stacklevel=2)
    mesh, point_ids, cell_ids = surface_from_volume(grid)
    if pvsm_filename is not None:
        tolerance = _positive(cap_tolerance, "cap_tolerance")
        try:
            from surface_directions import cap_cuts_from_pvsm, cap_faces_from_cuts
        except ImportError as exc:
            raise ImportError("Place your surface_directions.py beside this module to use PVSM masking.") from exc
        cuts = cap_cuts_from_pvsm(pvsm_filename, tolerance, source=pvsm_source)
        cap_faces = cap_faces_from_cuts(mesh, cuts)
    if cap_faces is None:
        warnings.warn("No cap mask supplied: ALL boundary faces are treated as vessel wall, "
                      "including any inlet/outlet caps. Supply pvsm_filename or cap_faces "
                      "to exclude them before interpreting wall WSS or fixed points.", stacklevel=2)
        caps = np.zeros(len(cell_ids), dtype=bool)
    else:
        caps = np.asarray(cap_faces)
        if caps.dtype != np.bool_ or caps.shape != (len(cell_ids),):
            raise ValueError(f"cap_faces must be a Boolean array of shape ({len(cell_ids)},).")
        caps = caps.copy()
    normals, valid = _wall_normals(grid, mesh, cell_ids, caps, exclude_cap_rim)
    wss = np.full((len(steps), len(point_ids), 3), np.nan)
    invalid_gradient_counts = []
    for index, (step, (name, kind)) in enumerate(zip(steps, fields)):
        if verbose:
            print(f"[{index + 1}/{len(steps)}] {name} -> vWSS_t{step}")
        if not valid.any():
            invalid_gradient_counts.append(0)
            continue
        g = _surface_gradient(grid, name, kind, point_ids) * (velocity_scale / length_scale)
        good = valid & np.isfinite(g).all(axis=(1, 2))
        bad_count = int(np.count_nonzero(valid & ~good))
        invalid_gradient_counts.append(bad_count)
        if not good.any():
            warnings.warn(f"{name}: no finite wall gradients; retaining this step as NaN.")
            continue
        if bad_count:
            warnings.warn(f"{name}: {bad_count} wall points have invalid gradients; WSS left as NaN.")
        n = normals[good]
        traction = mu * np.einsum("nij,nj->ni", g[good] + g[good].transpose(0, 2, 1), n)
        wss[index, good] = traction - np.einsum("ni,ni->n", traction, n)[:, None] * n
        if not np.isfinite(wss[index, good]).all():
            raise ValueError(f"{name}: WSS overflow; check input magnitudes and units.")
    metadata = {
        "input_filename": str(input_filename), "steps": steps.tolist(),
        "velocity_fields": [name for name, _ in fields],
        "associations": [kind for _, kind in fields],
        "viscosity_pa_s": mu, "length_to_m": length_scale,
        "velocity_to_m_per_s": velocity_scale, "wss_units": "Pa",
        "coordinate_units": "unchanged input units",
        "normal_convention": "wall into fluid; WSS is fluid-on-wall",
        "model": "constant-viscosity Newtonian; fixed geometry",
        "gradient_method": "vtkGradientFilter, FasterApproximationOff, volume derivatives",
        "vtk_version": vtk.vtkVersion.GetVTKVersion(),
        "exclude_cap_rim": bool(exclude_cap_rim),
        "cap_mask_supplied": cap_faces is not None,
        "cap_polygon_count": int(caps.sum()),
        "valid_wall_point_count": int(valid.sum()),
        "invalid_gradient_counts": invalid_gradient_counts,
        "pvsm_filename": str(pvsm_filename) if pvsm_filename is not None else None,
        "cap_tolerance": float(cap_tolerance) if pvsm_filename is not None else None,
        "pvsm_source": pvsm_source,
        "time_note": "Step numbers only; physical timestamps not inferred.",
    }
    series = WSSSeries(mesh, steps, wss, normals, valid, caps, point_ids, cell_ids, metadata)
    if output_prefix is not None:
        save_wss_series(series, output_prefix)
    return series


def save_wss_series(series, output_prefix):
    prefix = Path(output_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    npz_path, vtu_path = Path(str(prefix) + ".npz"), Path(str(prefix) + ".vtu")
    if vtu_path.resolve() == Path(series.metadata["input_filename"]).resolve():
        raise ValueError("Output must not overwrite the original volume VTU.")
    metadata_json = json.dumps(series.metadata)
    np.savez_compressed(npz_path, points=series.mesh[0], faces=series.mesh[1],
                        steps=series.steps, wss=series.wss, normals=series.normals,
                        valid_points=series.valid_points, cap_faces=series.cap_faces,
                        source_point_ids=series.source_point_ids,
                        source_cell_ids=series.source_cell_ids,
                        metadata_json=np.asarray(metadata_json))
    grid = vtk.vtkUnstructuredGrid()
    points = vtk.vtkPoints()
    points.SetData(VN.numpy_to_vtk(series.mesh[0], deep=True))
    grid.SetPoints(points)
    for ids in _polygons(series.mesh[1]):
        vtk_ids = vtk.vtkIdList()
        for idx in ids:
            vtk_ids.InsertNextId(int(idx))
        cell_type = vtk.VTK_TRIANGLE if len(ids) == 3 else vtk.VTK_POLYGON
        grid.InsertNextCell(cell_type, vtk_ids)

    def add(data, name, array):
        vtk_array = VN.numpy_to_vtk(np.ascontiguousarray(array), deep=True)
        vtk_array.SetName(name)
        data.AddArray(vtk_array)

    pd, cd = grid.GetPointData(), grid.GetCellData()
    add(pd, "wall_normal_into_fluid", series.normals)
    add(pd, "valid_wall_point", series.valid_points.astype(np.uint8))
    add(pd, "source_volume_point_id", series.source_point_ids)
    add(cd, "is_cap", series.cap_faces.astype(np.uint8))
    add(cd, "source_volume_cell_id", series.source_cell_ids)
    for step, field in zip(series.steps, series.wss):
        add(pd, f"vWSS_t{step}", field)
        add(pd, f"WSS_magnitude_t{step}", np.linalg.norm(field, axis=1))
    pd.SetActiveVectors(f"vWSS_t{series.steps[0]}")
    pd.SetActiveScalars(f"WSS_magnitude_t{series.steps[0]}")
    meta = vtk.vtkStringArray()
    meta.SetName("wss_metadata_json")
    meta.InsertNextValue(metadata_json)
    grid.GetFieldData().AddArray(meta)
    writer = vtk.vtkXMLUnstructuredGridWriter()
    writer.SetFileName(str(vtu_path))
    writer.SetInputData(grid)
    writer.SetDataModeToAppended()
    if writer.Write() != 1:
        raise OSError(f"Could not write {vtu_path}")
    return npz_path, vtu_path


def load_wss_series(npz_filename):
    """Reload results without recalculating gradients (no pickle required)."""
    with np.load(npz_filename, allow_pickle=False) as data:
        return WSSSeries(
            (data["points"], data["faces"]), data["steps"], data["wss"],
            data["normals"], data["valid_points"], data["cap_faces"],
            data["source_point_ids"], data["source_cell_ids"],
            json.loads(str(data["metadata_json"])),
        )


if __name__ == "__main__":
    # ---------------- Settings ----------------
    INPUT_FILENAME = r"C:\Users\milan\Documents\BME\Final Thesis\Verification\flat_wall.vtu"
    START_STEP = 1
    END_STEP = 1
    FIELD_PREFIX = "velocity_"
    ASSOCIATION = "auto"

    # Simulation values
    VISCOSITY_PA_S = 0.004         
    LENGTH_TO_M = 1.0               # 0.001 for mm coordinates; 1.0 for metres
    VELOCITY_TO_M_PER_S = 1.0      # 1.0 for m/s; 0.001 for mm/s; 0.01 for cm/s

    # Clipping settings
    PVSM_FILENAME = None                # e.g. r"C:\...\Simulations\STATE.pvsm"
    PVSM_SOURCE = None              # Optional source name or ID in that state.
    CAP_TOLERANCE = 0.01            # e.g. 0.01 in INPUT mesh units; verify it
    EXCLUDE_CAP_RIM = True

    OUTPUT_PREFIX = str(Path(INPUT_FILENAME).with_name(
        f"wss_t{START_STEP}_t{END_STEP}"))

 
    COMPUTE_FIXED_POINTS = False
    SHOW_FIXED_POINT_MAP = False
    SAVE_FIXED_POINT_MAP = False
    SHOW_POINT_IDS = False         # Toggle with L in the viewer.
    COLOR_WALL_BY_WSS = False      # Toggle with C in the viewer.
    SURFACE_OPACITY = 0.6          # 0 = transparent, 1 = opaque.
    FIXED_POINT_RADIUS = None      # Automatic, or a length in input mesh units.
    PLAYBACK_INTERVAL_MS = 450      # Viewer speed, not a physical time step.

    # Check the optional module before an expensive WSS calculation begins.
    if COMPUTE_FIXED_POINTS:
        try:
            from fixed_points_module import run_fixed_points_series
        except ImportError as exc:
            raise ImportError('Place the UPDATED fixed_points_module.py beside this script, '
                              'or set COMPUTE_FIXED_POINTS = False.') from exc

    results = velocity_to_wss(
        INPUT_FILENAME, START_STEP, END_STEP,
        viscosity_pa_s=VISCOSITY_PA_S,
        length_to_m=LENGTH_TO_M,
        velocity_to_m_per_s=VELOCITY_TO_M_PER_S,
        field_prefix=FIELD_PREFIX, association=ASSOCIATION,
        pvsm_filename=PVSM_FILENAME, pvsm_source=PVSM_SOURCE,
        cap_tolerance=CAP_TOLERANCE, exclude_cap_rim=EXCLUDE_CAP_RIM,
        output_prefix=OUTPUT_PREFIX,
    )
    print(f"Finished: {len(results.steps)} time steps; WSS shape {results.wss.shape}")
    print(f"Saved {OUTPUT_PREFIX}.vtu and {OUTPUT_PREFIX}.npz")
    if COMPUTE_FIXED_POINTS:
        fixed_points = run_fixed_points_series(
            results, output_prefix=OUTPUT_PREFIX + '_fixed_points',
            show=SHOW_FIXED_POINT_MAP, save_map_image=SAVE_FIXED_POINT_MAP,
            show_labels=SHOW_POINT_IDS, color_wall_by_wss=COLOR_WALL_BY_WSS,
            surface_opacity=SURFACE_OPACITY, point_radius=FIXED_POINT_RADIUS,
            viewer_options={'playback_interval_ms': PLAYBACK_INTERVAL_MS},
        )
        print(f'Finished fixed points: {len(fixed_points.steps)} time steps.')
