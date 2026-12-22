
import warnings
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import vtk
from vtkmodules.util import numpy_support as VN
from vmtk import vmtkscripts, vmtkrenderer

def reader(input_filename, fieldname):
    """Return the surface mesh and unchanged point-field values as NumPy arrays."""
    print("Loading", input_filename)

    reader = vtk.vtkXMLUnstructuredGridReader()
    if not reader.CanReadFile(input_filename):
        raise ValueError(f"Cannot read this VTU file: {input_filename}")
    reader.SetFileName(input_filename)
    reader.Update()
    data = reader.GetOutput()

    meshtosurf = vtk.vtkDataSetSurfaceFilter()
    meshtosurf.SetInputData(data)
    meshtosurf.Update()
    data = meshtosurf.GetOutput()

    if data.GetNumberOfPoints() == 0:
        raise ValueError("The file did not produce a surface mesh.")

    # Coordinates of the surface points.
    points = VN.vtk_to_numpy(data.GetPoints().GetData()).copy()

    # Face connections: [number of vertices, point indices, ...].
    face_array = vtk.vtkIdTypeArray()
    data.GetPolys().ExportLegacyFormat(face_array)
    faces = VN.vtk_to_numpy(face_array).copy()

    # Read the selected field without changing its values.
    point_data = data.GetPointData()
    field = point_data.GetArray(fieldname)
    if field is None:
        names = [point_data.GetArrayName(i) for i in range(point_data.GetNumberOfArrays())]
        raise ValueError(f"Point field {fieldname!r} was not found. Available fields: {names}")
    wss = VN.vtk_to_numpy(field).copy()

    mesh = (points, faces)
    return mesh, wss

def pick_endpoints(surface):
    """Pick one inlet followed by all outlets in a single viewer session."""
    renderer = vmtkrenderer.vmtkRenderer()
    renderer.Initialize()
    selected = []
    markers = []
    picker = vtk.vtkCellPicker()
    picker.SetTolerance(0.001)
    locator = vtk.vtkPointLocator()
    locator.SetDataSet(surface)
    locator.BuildLocator()

    def pick_point(obj):
        x, y = renderer.RenderWindowInteractor.GetEventPosition()
        if not picker.Pick(x, y, 0, renderer.Renderer):
            return
        point_id = locator.FindClosestPoint(picker.GetPickPosition())
        point = list(surface.GetPoint(point_id))
        if point in selected:
            return
        selected.append(point)

        sphere = vtk.vtkSphereSource()
        sphere.SetCenter(point)
        sphere.SetRadius(surface.GetLength() * 0.004)
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputConnection(sphere.GetOutputPort())
        marker = vtk.vtkActor()
        marker.SetMapper(mapper)
        marker.GetProperty().SetColor(1, 0, 0)
        marker.PickableOff()
        renderer.Renderer.AddActor(marker)
        markers.append(marker)
        renderer.RenderWindow.Render()
        label = "Inlet" if len(selected) == 1 else f"Outlet {len(selected) - 1}"
        print(label, point, flush=True)

    def undo_point(obj):
        if selected:
            selected.pop()
            renderer.Renderer.RemoveActor(markers.pop())
            renderer.RenderWindow.Render()

    renderer.AddKeyBinding("space", "Pick inlet FIRST, then outlets.", pick_point)
    renderer.AddKeyBinding("u", "Undo last point.", undo_point)
    viewer = vmtkscripts.vmtkSurfaceViewer()
    viewer.vmtkRenderer = renderer
    viewer.Surface = surface
    print("SPACE: inlet first, then outlets. U: undo. Q: finish ALL picks.", flush=True)
    try:
        viewer.Execute()
    finally:
        renderer.Deallocate()

    if len(selected) < 2:
        raise ValueError("Select one inlet and at least one outlet before pressing q.")
    return selected[0], [value for point in selected[1:] for value in point]


def compute_centerline(mesh):
    """Take the reader's (points, faces) arrays and return VTK centerlines."""
    points, faces = mesh

    # Rebuild a VTK surface from the NumPy arrays.
    vtk_points = vtk.vtkPoints()
    vtk_points.SetData(VN.numpy_to_vtk(points, deep=True))

    vtk_faces = vtk.vtkCellArray()
    vtk_faces.ImportLegacyFormat(VN.numpy_to_vtkIdTypeArray(faces, deep=True))

    surface = vtk.vtkPolyData()
    surface.SetPoints(vtk_points)
    surface.SetPolys(vtk_faces)

    # pointlist does not cap open ends automatically, so cap a working surface.
    capper = vmtkscripts.vmtkSurfaceCapper()
    capper.Surface = surface
    capper.Method = "centerpoint"
    capper.Interactive = 0
    capper.Execute()
    surface = capper.Surface

    source_points, target_points = pick_endpoints(surface)

    # Pass coordinates directly, bypassing VMTK's built-in selection windows.
    algorithm = vmtkscripts.vmtkCenterlines()
    algorithm.Surface = surface
    algorithm.SeedSelectorName = "pointlist"
    algorithm.SourcePoints = source_points
    algorithm.TargetPoints = target_points
    algorithm.AppendEndPoints = 1
    print("Computing centerlines...", flush=True)
    algorithm.Execute()

    centerline = algorithm.Centerlines
    if centerline is None or centerline.GetNumberOfLines() == 0:
        raise RuntimeError("No centerlines produced. Check the surface and selected points.")

    # Preserve the inlet so surface directions can orient each path downstream.
    inlet_array = vtk.vtkDoubleArray()
    inlet_array.SetName("InletPoint")
    inlet_array.SetNumberOfComponents(3)
    inlet_array.InsertNextTuple(source_points)
    centerline.GetFieldData().AddArray(inlet_array)
    return centerline

def cap_cuts_from_pvsm(filename, tolerance, source=None):
    
    tolerance = float(tolerance)
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("tolerance must be a positive finite distance in mesh units.")
    path = Path(filename)
    try:
        root = ET.parse(path).getroot()
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"ParaView state not found: {path}. Set PVSM_FILENAME to your saved .pvsm file."
        ) from exc
    except ET.ParseError as exc:
        raise ValueError(f"Invalid ParaView XML state: {path}") from exc
    state = root if root.tag == "ServerManagerState" else root.find("ServerManagerState")
    if state is None:
        raise ValueError("The file does not contain a ParaView ServerManagerState.")
    proxies = {}
    for proxy in state.findall("Proxy"):
        pid = proxy.get("id")
        if not pid or pid in proxies:
            raise ValueError("Missing or duplicate proxy ID in the state file.")
        proxies[pid] = proxy

    def prop(proxy, name):
        return proxy.find(f"Property[@name='{name}']")

    def refs(proxy, name):
        value = prop(proxy, name)
        # DIRECT children only: Domain/Proxy entries are unused alternatives.
        return [] if value is None else [p.get("value") for p in value.findall("Proxy")]

    def numbers(proxy, name, count, default=None):
        value = prop(proxy, name)
        if value is None:
            if default is not None:
                return np.full(count, default, dtype=float)
            raise ValueError(f"Proxy {proxy.get('id')} has no saved {name} property.")
        try:
            elements = sorted(value.findall("Element"), key=lambda e: int(e.get("index")))
            indices = [int(e.get("index")) for e in elements]
            result = np.array([float(e.get("value")) for e in elements])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid {name} values on proxy {proxy.get('id')}.") from exc
        if indices != list(range(count)) or not np.isfinite(result).all():
            raise ValueError(f"{name} on proxy {proxy.get('id')} must have {count} finite values.")
        return result

    names = {}
    for collection in state.findall("ProxyCollection"):
        if collection.get("name") == "sources":
            for item in collection.findall("Item"):
                names.setdefault(item.get("id"), []).append(item.get("name", item.get("id")))
    pipeline = {pid: p for pid, p in proxies.items()
                if p.get("group") in ("sources", "filters")}
    clips = {pid for pid, p in pipeline.items()
             if p.get("type") in ("Clip", "GenericClip", "ClipGenericDataset")}
    if not clips:
        raise ValueError("No Clip filters found. Save a state containing the original clipping pipeline.")

    def label(pid):
        return f"{names.get(pid, [pid])[0]} (id {pid})"

    def ancestors(pid, visiting=None):
        visiting = set() if visiting is None else visiting
        if pid in visiting:
            raise ValueError("A cycle was found in the saved pipeline.")
        if pid not in pipeline:
            raise ValueError(f"Pipeline input {pid!r} is missing or unsupported.")
        result = {pid}
        for parent in refs(pipeline[pid], "Input"):
            result.update(ancestors(parent, visiting | {pid}))
        return result

    if source is None:
        used_as_input = {pid for p in pipeline.values() for pid in refs(p, "Input")}
        leaves = [pid for pid in pipeline if pid not in used_as_input]
        candidates = [pid for pid in leaves if ancestors(pid) & clips]
        if len(candidates) != 1:
            options = ", ".join(label(pid) for pid in candidates) or ", ".join(label(pid) for pid in clips)
            raise ValueError(
                "Cannot select one clipped pipeline automatically. Set PVSM_SOURCE to the "
                f"name or ID of the item exported to VTU. Candidates: {options}"
            )
        selected = candidates[0]
    else:
        matches = [pid for pid in pipeline if str(source) == pid or str(source) in names.get(pid, [])]
        if len(matches) != 1:
            raise ValueError(f"PVSM_SOURCE {source!r} does not identify exactly one pipeline item.")
        selected = matches[0]

    # A single input chain avoids combining unrelated geometries/coordinate systems.
    chain, seen = [], set()
    current = selected
    while current is not None:
        if current in seen or current not in pipeline:
            raise ValueError("The selected pipeline contains a cycle or a missing input.")
        seen.add(current)
        chain.append(current)
        inputs = refs(pipeline[current], "Input")
        if len(inputs) > 1:
            raise ValueError(f"{label(current)} has multiple inputs; choose a single clipped branch.")
        current = inputs[0] if inputs else None
    chain.reverse()

    # These filters preserve the coordinate system of upstream clipping surfaces.
    passthrough = {"PassArrays", "PassThrough", "ExtractSurface", "DataSetSurfaceFilter",
                   "SurfaceNormals", "PolyDataNormals", "CellDatatoPointData",
                   "PointDatatoCellData", "CellDataToPointData", "PointDataToCellData",
                   "CleanPolyData", "CleanUnstructuredGrid", "TriangleFilter",
                   "Triangulate", "ExtractBlock", "ExtractBlockUsingDataAssembly"}
    cuts, cut_proxy_ids = [], set()
    for pid in chain:
        proxy = pipeline[pid]
        if pid not in clips:
            kind = proxy.get("type")
            safe = kind in passthrough
            if kind == "Calculator":
                safe = numbers(proxy, "CoordinateResults", 1, default=0)[0] == 0
            if cuts and not safe:
                raise ValueError(
                    f"{label(pid)} ({kind}) occurs after a Clip and is not supported by "
                    "the state reader. Its effect on the cut geometry must be checked."
                )
            continue
        for setting in ("PreserveInputCells", "Crinkleclip", "CrinkleClip"):
            if numbers(proxy, setting, 1, default=0)[0] != 0:
                raise ValueError(f"{label(pid)} uses Crinkle Clip, which cannot use a plane/sphere cap mask.")
        value = numbers(proxy, "Value", 1, default=0)[0]
        offset_enabled = numbers(proxy, "UseValueAsOffset", 1, default=1)[0] != 0
        if value != 0 and offset_enabled:
            raise ValueError(f"{label(pid)} has a nonzero Clip Value offset; effective geometry is unsupported.")
        shape_ids = refs(proxy, "ClipFunction") or refs(proxy, "ClipType")
        if len(shape_ids) != 1 or shape_ids[0] not in proxies:
            raise ValueError(f"{label(pid)} has no single saved geometric Clip function (possibly scalar clipping).")
        shape = proxies[shape_ids[0]]
        if shape.get("group") != "implicit_functions":
            raise ValueError(f"{label(pid)} does not reference an implicit cutting surface.")
        if refs(shape, "Transform"):
            raise ValueError(f"{label(pid)} has a transformed implicit function; this is unsupported.")
        kind = shape.get("type")
        cut = {"name": names.get(pid, [pid])[0], "tolerance": tolerance}
        if kind == "Sphere":
            radius = numbers(shape, "Radius", 1)[0]
            if radius <= 0:
                raise ValueError(f"{label(pid)} has a nonpositive sphere radius.")
            cut.update(type="sphere", center=numbers(shape, "Center", 3).tolist(), radius=float(radius))
        elif kind == "Plane":
            if numbers(shape, "Offset", 1, default=0)[0] != 0:
                raise ValueError(f"{label(pid)} has a nonzero plane Offset; effective geometry is unsupported.")
            normal = numbers(shape, "Normal", 3)
            if np.linalg.norm(normal) == 0:
                raise ValueError(f"{label(pid)} has a zero plane normal.")
            cut.update(type="plane", origin=numbers(shape, "Origin", 3).tolist(), normal=normal.tolist())
        else:
            raise ValueError(f"{label(pid)} uses {kind!r}; only plane and sphere clips are supported.")
        cuts.append(cut)
        cut_proxy_ids.update((pid, shape_ids[0]))
    if not cuts:
        raise ValueError(f"{label(selected)} has no upstream Clip filters.")
    for proxy in proxies.values():
        if (set(refs(proxy, "AnimatedProxy")) & cut_proxy_ids
                and numbers(proxy, "Enabled", 1, default=1)[0] != 0):
            raise ValueError("Animated clipping settings require a verified export-time snapshot; static extraction is unsupported.")
    return cuts


def _mesh_faces(mesh):
    """Validate packed polygon connectivity and return one ID array per face."""
    points, packed = mesh
    points = np.asarray(points, dtype=float)
    packed = np.asarray(packed)
    if (points.ndim != 2 or points.shape[1] != 3 or not len(points)
            or not np.isfinite(points).all()):
        raise ValueError("mesh[0] must contain finite coordinates with shape (N, 3).")
    if packed.ndim != 1 or packed.dtype.kind not in "iu":
        raise ValueError("mesh[1] must be a one-dimensional packed integer face array.")
    faces, offset = [], 0
    while offset < len(packed):
        count = int(packed[offset])
        if count < 3 or offset + 1 + count > len(packed):
            raise ValueError("Invalid packed polygon connectivity in mesh[1].")
        ids = packed[offset + 1:offset + 1 + count]
        if np.any(ids < 0) or np.any(ids >= len(points)):
            raise ValueError("A face references a point outside mesh[0].")
        faces.append(ids)
        offset += count + 1
    if not faces:
        raise ValueError("The surface contains no polygons.")
    return points, faces


def _cap_mask(cap_faces, number_of_faces):
    if cap_faces is None:
        return np.zeros(number_of_faces, dtype=bool)
    mask = np.asarray(cap_faces)
    if mask.dtype.kind != "b" or mask.shape != (number_of_faces,):
        raise ValueError("cap_faces must be one Boolean per polygon in mesh[1].")
    if mask.all():
        raise ValueError("Every face is marked as a cap; no vessel wall remains.")
    return mask


def cap_faces_from_cuts(mesh, cuts, *, allow_missing=False):

    points, faces = _mesh_faces(mesh)
    cuts = list(cuts)
    if not cuts:
        raise ValueError("Supply at least one plane/sphere cut definition.")
    caps = np.zeros(len(faces), dtype=bool)

    def vector3(value, name):
        value = np.asarray(value, dtype=float)
        if value.shape != (3,) or not np.isfinite(value).all():
            raise ValueError(f"{name} must contain three finite coordinates.")
        return value

    for index, cut in enumerate(cuts):
        tolerance = float(cut.get("tolerance", np.nan))
        if not np.isfinite(tolerance) or tolerance <= 0:
            raise ValueError(f"Cut {index + 1}: supply a positive tolerance in mesh units.")
        kind = str(cut.get("type", "")).lower()
        if kind == "plane":
            origin = vector3(cut.get("origin"), "Plane origin")
            normal = vector3(cut.get("normal"), "Plane normal")
            length = np.linalg.norm(normal)
            if not np.isfinite(length) or length == 0:
                raise ValueError("Plane normal must be nonzero and finite.")
            distance = np.abs((points - origin) @ (normal / length))
        elif kind == "sphere":
            center = vector3(cut.get("center"), "Sphere center")
            radius = float(cut.get("radius", np.nan))
            if not np.isfinite(radius) or radius <= 0:
                raise ValueError("Sphere radius must be positive and finite.")
            distance = np.abs(np.linalg.norm(points - center, axis=1) - radius)
        else:
            raise ValueError("Supported cut types are 'plane' and 'sphere'.")
        near = distance <= tolerance
        matched = np.array([near[ids].all() for ids in faces], dtype=bool)
        if not matched.any():
            message = (f"Cut {index + 1} ({cut.get('name', kind)}) matched no faces. "
                       "Check its coordinates, units, and tolerance. A later cut may "
                       "also have removed this cap entirely.")
            if not allow_missing:
                raise ValueError(message)
            warnings.warn(message, stacklevel=2)
        caps |= matched
    if not caps.any():
        raise ValueError("No cap faces matched any saved cut; check the state, mesh, and tolerance.")
    return _cap_mask(caps, len(faces))


def _unit(vectors):
    lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
    result = np.full(vectors.shape, np.nan, dtype=float)
    np.divide(vectors, lengths, out=result, where=lengths > 1e-8)
    return result


def _orient_centerlines(centerline, inlet_point):
    """Keep separate paths; orient each away from the inlet and skip duplicates."""
    xyz = VN.vtk_to_numpy(centerline.GetPoints().GetData()).astype(float)
    if not np.isfinite(xyz).all():
        raise ValueError("Centerline coordinates must be finite.")
    scale = max(centerline.GetLength(), np.finfo(float).tiny)
    original_lines = centerline.GetLines()
    original_lines.InitTraversal()
    ids = vtk.vtkIdList()
    lines = vtk.vtkCellArray()
    directions = []

    while original_lines.GetNextCell(ids):
        indices = np.array([ids.GetId(i) for i in range(ids.GetNumberOfIds())])
        if len(indices) < 2:
            continue
        path = xyz[indices]
        keep = np.r_[True, np.linalg.norm(np.diff(path, axis=0), axis=1) > scale * 1e-12]
        indices, path = indices[keep], path[keep]
        if len(indices) < 2:
            continue
        if np.linalg.norm(path[-1] - inlet_point) < np.linalg.norm(path[0] - inlet_point):
            indices, path = indices[::-1].copy(), path[::-1]
        if np.linalg.norm(path[0] - inlet_point) > scale * 1e-5:
            raise ValueError(
                "Each centerline must reach the selected inlet. Use the full "
                "compute_centerline() result with AppendEndPoints = 1, not split branches."
            )
        delta = np.diff(path, axis=0)
        directions.append(delta / np.linalg.norm(delta, axis=1, keepdims=True))
        lines.InsertNextCell(len(indices), indices)

    if not directions:
        raise ValueError("No nonzero centerline segments were found.")
    oriented = vtk.vtkPolyData()
    oriented.SetPoints(centerline.GetPoints())
    oriented.SetLines(lines)
    return oriented, directions


def compute_surface_directions(mesh, centerline, inlet_point=None, flip_normals=False,
                               *, cap_faces=None):
    points, face_ids = _mesh_faces(mesh)
    faces = np.asarray(mesh[1], dtype=np.int64)
    caps = _cap_mask(cap_faces, len(face_ids))
    active = np.zeros(len(points), dtype=bool)
    for ids in face_ids:
        active[ids] = True
    for is_cap, ids in zip(caps, face_ids):
        if is_cap:
            active[ids] = False
    if not active.any():
        raise ValueError("No wall points remain after excluding caps and their rims.")
    if not isinstance(centerline, vtk.vtkPolyData) or centerline.GetNumberOfLines() == 0:
        raise ValueError("Pass the full VTK centerline, including its line connectivity.")
    if inlet_point is None:
        inlet_array = centerline.GetFieldData().GetArray("InletPoint")
        if inlet_array is None:
            raise ValueError("Pass inlet_point=[x, y, z], or use the updated centerline module.")
        inlet_point = VN.vtk_to_numpy(inlet_array).reshape(-1)
    inlet_point = np.asarray(inlet_point, dtype=float)
    if inlet_point.shape != (3,) or not np.isfinite(inlet_point).all():
        raise ValueError("inlet_point must be one finite [x, y, z] coordinate.")

    # Rebuild the surface without merging, moving, or duplicating its points.
    vtk_points = vtk.vtkPoints()
    vtk_points.SetData(VN.numpy_to_vtk(points, deep=True))
    polygons = vtk.vtkCellArray()
    polygons.ImportLegacyFormat(VN.numpy_to_vtkIdTypeArray(faces, deep=True))
    surface = vtk.vtkPolyData()
    surface.SetPoints(vtk_points)
    surface.SetPolys(polygons)
    if surface.GetNumberOfPolys() == 0:
        raise ValueError("The surface contains no polygons.")

    # Outward orientation is best effort; audit closure separately with mesh_check.py.
    normals = vtk.vtkPolyDataNormals()
    normals.SetInputData(surface)
    normals.SplittingOff()
    normals.ConsistencyOn()
    normals.AutoOrientNormalsOn()
    normals.ComputePointNormalsOn()
    normals.ComputeCellNormalsOff()
    normals.SetFlipNormals(bool(flip_normals))
    normals.Update()
    output = normals.GetOutput()
    if not np.array_equal(VN.vtk_to_numpy(output.GetPoints().GetData()), points):
        raise RuntimeError("Normal computation changed point ordering.")
    normal = _unit(VN.vtk_to_numpy(output.GetPointData().GetNormals()).astype(float))
    normal[~active] = np.nan

    # Find the closest point ON a line, not just the closest sampled vertex.
    paths, directions = _orient_centerlines(centerline, inlet_point)
    locator = vtk.vtkStaticCellLocator()
    locator.SetDataSet(paths)
    locator.BuildLocator()
    cell = vtk.vtkGenericCell()
    cell_id, segment_id, distance2 = vtk.reference(0), vtk.reference(0), vtk.reference(0.0)
    closest = [0.0, 0.0, 0.0]
    flow = np.full_like(points, np.nan)
    for i in np.flatnonzero(active):
        locator.FindClosestPoint(points[i], closest, cell, cell_id, segment_id, distance2)
        flow[i] = directions[int(cell_id)][int(segment_id)]

    # Remove the normal component, normalize, then form the cross product.
    tangent = _unit(flow - np.sum(flow * normal, axis=1, keepdims=True) * normal)
    binormal = _unit(np.cross(tangent, normal))
    invalid = active & ~np.isfinite(tangent).all(axis=1)
    if invalid.any():
        warnings.warn(
            f"{invalid.sum()} points have undefined tangent/binormal (zero normal or "
            "zero wall projection). These rows are NaN; use vessel-wall points for WSS analysis.",
            stacklevel=2,
        )
    return tangent, binormal, normal

if __name__ == "__main__":

    input_filename = r"C:\Users\milan\Documents\BME\Final Thesis\Simulations\Stenosis50LEFT.vtu"
    fieldname = "vWSS"  # Use the exact field name from your working reader.

    # Save the ORIGINAL clipping pipeline with ParaView: File -> Save State.
    # By default look beside the VTU for the same basename with .pvsm extension.
    # Or replace the next line with r"C:\path\to\your_saved_state.pvsm".
    PVSM_FILENAME = r"C:\Users\milan\Documents\BME\Final Thesis\Simulations\STATE.pvsm"
    PVSM_SOURCE = None     # Auto for one branch; otherwise e.g. "Clip2" (exported item).
    CAP_TOLERANCE = 0.01   # Example distance in mesh units; check the cap preview.



    CAP_CUTS = cap_cuts_from_pvsm(PVSM_FILENAME, CAP_TOLERANCE, source=PVSM_SOURCE)
    print("Cut definitions read from state (plus any manual extras):")
    for cut in CAP_CUTS:
        print(" ", cut)
    mesh, wss = reader(input_filename, fieldname)
    cap_faces = cap_faces_from_cuts(mesh, CAP_CUTS, allow_missing=True)
    print(f"Excluded cap polygons: {cap_faces.sum()} / {len(cap_faces)}")
    # Keep the CLOSED mesh for centerlines and outward normal orientation.
    centerline = compute_centerline(mesh)
    tangent, binormal, normal = compute_surface_directions(
        mesh, centerline, cap_faces=cap_faces)
    print("Direction array shapes:", tangent.shape, binormal.shape, normal.shape)
    valid_directions = (np.isfinite(tangent).all(axis=1)
                        & np.isfinite(binormal).all(axis=1)
                        & np.isfinite(normal).all(axis=1))
    print(f"Points with valid wall directions: {valid_directions.sum()} / {len(tangent)}")
    # For point-based WSS analysis, use the SAME mask for every array:
    # valid = valid_directions & np.isfinite(wss).all(axis=1)
    # wss_tangent = np.sum(wss[valid] * tangent[valid], axis=1)

