from collections import Counter, defaultdict
from dataclasses import dataclass
from types import SimpleNamespace
import numpy as np

TYPE_NAMES = (
    'saddle', 'stable_node', 'unstable_node', 'stable_focus',
    'unstable_focus', 'center_or_weak_focus', 'nonhyperbolic',
    'ambiguous', 'boundary_unclassified',
)
TYPE_IDS = {name: i for i, name in enumerate(TYPE_NAMES)}


def _triangulate(mesh):
    """Triangulate without cleaning/reindexing points; keep polygon provenance."""
    points, packed = mesh
    points = np.asarray(points, dtype=float)
    packed = np.asarray(packed)
    if (points.ndim != 2 or points.shape[1] != 3 or len(points) == 0
            or not np.isfinite(points).all()):
        raise ValueError('mesh[0] must be finite coordinates of shape (N, 3).')
    if packed.ndim != 1 or packed.dtype.kind not in 'iu':
        raise ValueError('mesh[1] must be the packed integer face array from reader().')
    faces, offset = [], 0
    while offset < len(packed):
        count = int(packed[offset])
        if count < 3 or offset + count + 1 > len(packed):
            raise ValueError('Invalid packed polygon connectivity.')
        ids = packed[offset + 1:offset + count + 1]
        if np.any(ids >= len(points)) or np.any(ids < 0):
            raise ValueError('A polygon refers to a nonexistent point.')
        faces.append(ids.astype(np.int64))
        offset += count + 1
    if not faces:
        raise ValueError('The mesh contains no polygons.')
    if all(len(ids) == 3 for ids in faces):
        return points, faces, np.array(faces), np.arange(len(faces))

    import vtk
    from vtkmodules.util import numpy_support as VN
    surface = _polydata(points, packed)
    original_ids = VN.numpy_to_vtk(np.arange(len(faces), dtype=np.int64), deep=True)
    original_ids.SetName('_original_polygon_id')
    surface.GetCellData().AddArray(original_ids)
    triangulate = vtk.vtkTriangleFilter()
    triangulate.SetInputData(surface)
    triangulate.PassVertsOff()
    triangulate.PassLinesOff()
    triangulate.Update()
    output = triangulate.GetOutput()
    if not np.array_equal(VN.vtk_to_numpy(output.GetPoints().GetData()), points):
        raise RuntimeError('Triangulation changed point coordinates/order.')
    cells = vtk.vtkIdTypeArray()
    output.GetPolys().ExportLegacyFormat(cells)
    data = VN.vtk_to_numpy(cells)
    if len(data) % 4 or np.any(data.reshape(-1, 4)[:, 0] != 3):
        raise ValueError('VTK could not produce a triangular surface.')
    triangles = data.reshape(-1, 4)[:, 1:].astype(np.int64)
    parent = VN.vtk_to_numpy(output.GetCellData().GetArray('_original_polygon_id')).copy()
    return points, faces, triangles, parent


def _polydata(points, packed):
    import vtk
    from vtkmodules.util import numpy_support as VN
    vtk_points = vtk.vtkPoints()
    vtk_points.SetData(VN.numpy_to_vtk(np.asarray(points, dtype=float), deep=True))
    cells = vtk.vtkCellArray()
    cells.ImportLegacyFormat(VN.numpy_to_vtkIdTypeArray(
        np.asarray(packed, dtype=np.int64), deep=True))
    surface = vtk.vtkPolyData()
    surface.SetPoints(vtk_points)
    surface.SetPolys(cells)
    return surface


def _boolean_mask(value, size, name, default):
    if value is None:
        return np.full(size, default, dtype=bool)
    value = np.asarray(value)
    if value.dtype.kind != 'b' or value.shape != (size,):
        raise ValueError(f'{name} must be a Boolean array of shape ({size},).')
    return value.copy()


def _cross2(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _classify(jacobian, tolerance):
    """Scale before eigensolving; tolerance is relative to the matrix norm."""
    scale = float(np.max(np.abs(jacobian)))
    if scale == 0:
        return 'nonhyperbolic', np.zeros(2, complex), np.eye(2, dtype=complex)
    eigenvalues, eigenvectors = np.linalg.eig(jacobian / scale)
    eps = tolerance * np.linalg.norm(jacobian / scale, ord=2)
    real, imag = eigenvalues.real, np.abs(eigenvalues.imag)
    if np.any(np.abs(real) <= eps):
        name = ('center_or_weak_focus' if np.all(imag > eps)
                and np.all(np.abs(real) <= eps) else 'nonhyperbolic')
    elif np.all(imag <= eps) and real.min() < 0 < real.max():
        name = 'saddle'
    elif np.all(real < -eps):
        name = 'stable_focus' if np.any(imag > eps) else 'stable_node'
    elif np.all(real > eps):
        name = 'unstable_focus' if np.any(imag > eps) else 'unstable_node'
    else:
        name = 'ambiguous'
    order = np.lexsort((eigenvalues.imag, eigenvalues.real))
    return name, eigenvalues[order].astype(complex) * scale, eigenvectors[:, order].astype(complex)


def _segment_zero_distance(vectors):
    """Minimum distance of the velocity-triangle boundary to zero."""
    following = np.roll(vectors, -1, axis=0)
    delta = following - vectors
    denom = np.sum(delta * delta, axis=1)
    t = np.divide(-np.sum(vectors * delta, axis=1), denom,
                  out=np.zeros(len(vectors)), where=denom > 0)
    nearest = vectors + np.clip(t, 0, 1)[:, None] * delta
    return float(np.linalg.norm(nearest, axis=1).min())


def _winding(vectors, tolerance):
    scale = np.linalg.norm(vectors, axis=1).max()
    if scale == 0:
        return np.nan
    vectors = vectors / scale
    if _segment_zero_distance(vectors) <= tolerance:
        return np.nan  # An index is undefined if the contour crosses a zero.
    following = np.roll(vectors, -1, axis=0)
    turns = np.arctan2(_cross2(vectors, following),
                      np.sum(vectors * following, axis=1)).sum() / (2 * np.pi)
    rounded = round(float(turns))
    return float(rounded) if abs(turns - rounded) < 1e-6 else np.nan


def _patch_boundary(triangles):
    """Return the one closed outer loop of an edge/vertex star, or None."""
    counts = Counter(tuple(sorted((int(a), int(b))))
                     for tri in triangles for a, b in zip(tri, np.roll(tri, -1)))
    adjacency = defaultdict(list)
    for (a, b), count in counts.items():
        if count == 1:
            adjacency[a].append(b)
            adjacency[b].append(a)
        elif count != 2:
            return None
    if not adjacency or any(len(neighbors) != 2 for neighbors in adjacency.values()):
        return None
    start = min(adjacency)
    loop, previous, current = [start], None, start
    while True:
        nxt = next(v for v in adjacency[current] if v != previous)
        if nxt == start:
            break
        if nxt in loop:
            return None
        loop.append(nxt)
        previous, current = current, nxt
    return np.array(loop) if len(loop) == len(adjacency) else None


def prepare_mesh(mesh):
    if isinstance(mesh, SimpleNamespace):
        return mesh
    points, polygons, triangles, parent = _triangulate(mesh)
    # Local right-handed face basis. Normal winding may be arbitrary: the
    # resulting positions, eigenvalues and Poincare indices are invariant.
    xyz = points[triangles]
    edge1, edge2 = xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0]
    lengths = np.maximum.reduce([np.linalg.norm(edge1, axis=1),
                                 np.linalg.norm(edge2, axis=1),
                                 np.linalg.norm(edge2 - edge1, axis=1)])
    safe_lengths = np.where(lengths > 0, lengths, 1.)
    scaled1, scaled2 = edge1 / safe_lengths[:, None], edge2 / safe_lengths[:, None]
    cross = np.cross(scaled1, scaled2)
    area2 = np.linalg.norm(cross, axis=1)
    normal = np.divide(cross, area2[:, None], out=np.zeros_like(cross), where=area2[:, None] > 0)
    e1norm = np.linalg.norm(scaled1, axis=1)
    e1 = np.divide(scaled1, e1norm[:, None], out=np.zeros_like(scaled1), where=e1norm[:, None] > 0)
    basis = np.stack((e1, np.cross(normal, e1)), axis=2)  # (T, 3, 2)
    coordinates = np.stack((scaled1, scaled2), axis=1) @ basis

    return SimpleNamespace(mesh=(points, np.asarray(mesh[1])), points=points,
                           polygons=polygons, triangles=triangles, parent=parent,
                           lengths=lengths, area2=area2, normal=normal,
                           basis=basis, coordinates=coordinates)


def compute_fixed_points(mesh, wss, *, cap_faces=None, valid_points=None,
                         exclude_cap_rim=True, exclude_boundary=True,
                         barycentric_tolerance=1e-10, rank_tolerance=1e-10,
                         eigenvalue_tolerance=1e-7, residual_tolerance=1e-8,
                         merge_tolerance=1e-7, patch_fit_tolerance=0.1,
                         normal_residual_tolerance=0.1):
    prepared = prepare_mesh(mesh)
    points, polygons = prepared.points, prepared.polygons
    triangles, parent = prepared.triangles, prepared.parent
    wss = np.asarray(wss, dtype=float)
    if wss.shape != points.shape:
        raise ValueError('wss must be Cartesian POINT vectors, shape (N, 3), matching mesh[0].')
    caps = _boolean_mask(cap_faces, len(polygons), 'cap_faces', False)
    valid = _boolean_mask(valid_points, len(points), 'valid_points', True)
    valid &= np.isfinite(wss).all(axis=1)
    if exclude_cap_rim:
        for ids, is_cap in zip(polygons, caps):
            if is_cap:
                valid[ids] = False
    active = ~caps[parent] & valid[triangles].all(axis=1)
    diagnostics = {
        'polygons': len(polygons), 'triangles': len(triangles),
        'cap_polygons': int(caps.sum()), 'masked_triangles': int((~active).sum()),
        'unresolved_triangles': [], 'degenerate_triangles': [],
        'normal_only_triangles': [], 'excluded_boundary_candidates': 0,
    }

    lengths, area2 = prepared.lengths, prepared.area2
    normal, basis, coordinates = prepared.normal, prepared.basis, prepared.coordinates
    good_geometry = (lengths > 0) & (area2 > rank_tolerance)
    diagnostics['degenerate_triangles'] = np.flatnonzero(active & ~good_geometry).tolist()
    active &= good_geometry

    # Connectivity needed for shared roots and closed Poincare contours.
    selected = np.flatnonzero(active)
    diagnostics['analyzed_triangles'] = len(selected)
    edge_counts = Counter()
    incident = defaultdict(list)
    for tid in selected:
        tri = triangles[tid]
        for vertex in tri:
            incident[int(vertex)].append(int(tid))
        edge_counts.update(tuple(sorted((int(a), int(b))))
                           for a, b in zip(tri, np.roll(tri, -1)))
    boundary_edges = {edge for edge, count in edge_counts.items() if count == 1}
    boundary_vertices = {v for edge in boundary_edges for v in edge}

    groups = defaultdict(list)
    for tid in selected:
        tri = triangles[tid]
        raw = wss[tri]
        raw_scale = float(np.linalg.norm(raw, axis=1).max())
        if raw_scale == 0:
            diagnostics['unresolved_triangles'].append({'triangle_id': int(tid), 'reason': 'zero_patch'})
            continue
        uv = raw @ basis[tid]
        field_scale = float(np.linalg.norm(uv, axis=1).max())
        if field_scale <= rank_tolerance * raw_scale:
            diagnostics['normal_only_triangles'].append(int(tid))
            continue
        u = uv / field_scale
        # An origin outside either component range cannot be in the velocity triangle.
        if np.any(u.min(axis=0) > residual_tolerance) or np.any(u.max(axis=0) < -residual_tolerance):
            continue
        a = (u[1:] - u[0]).T
        singular = np.linalg.svd(a, compute_uv=False)
        if singular[0] == 0 or singular[-1] <= rank_tolerance * singular[0]:
            if _segment_zero_distance(u) <= residual_tolerance:
                diagnostics['unresolved_triangles'].append({
                    'triangle_id': int(tid), 'reason': 'nonisolated_or_ill_conditioned_zero'})
            continue
        st = np.linalg.solve(a, -u[0])
        barycentric = np.array([1 - st.sum(), st[0], st[1]])
        if np.min(barycentric) < -barycentric_tolerance or np.max(barycentric) > 1 + barycentric_tolerance:
            continue
        barycentric = np.maximum(barycentric, 0.)
        barycentric /= barycentric.sum()
        residual = float(np.linalg.norm(barycentric @ u))
        if residual > residual_tolerance:
            diagnostics['unresolved_triangles'].append({'triangle_id': int(tid), 'reason': 'residual_too_large'})
            continue
        # J = [dU/ds, dU/dt] [dX/ds, dX/dt]^-1, in physical units.
        jacobian = np.linalg.solve(coordinates[tid], a.T).T * (field_scale / lengths[tid])
        kind, eigenvalues, eigenvectors = _classify(jacobian, eigenvalue_tolerance)
        support = tuple(sorted(int(v) for v in tri[barycentric > barycentric_tolerance]))
        index = np.nan
        if len(support) == 3:
            determinants = _cross2(u, np.roll(u, -1, axis=0))
            if np.all(determinants > 0) or np.all(determinants < 0):
                index = float(np.sign(determinants[0]))  # Mazzi Eqs. 15-16
            if not np.isfinite(index) or index != np.sign(np.linalg.det(jacobian / (field_scale / lengths[tid]))):
                kind = 'ambiguous'
        on_boundary = ((len(support) == 1 and support[0] in boundary_vertices)
                       or (len(support) == 2 and support in boundary_edges))
        if on_boundary and exclude_boundary:
            diagnostics['excluded_boundary_candidates'] += 1
            continue
        record = dict(position=barycentric @ points[tri], type=kind, triangle_id=int(tid),
                      polygon_id=int(parent[tid]), barycentric=barycentric,
                      jacobian=jacobian, eigenvalues=eigenvalues,
                      eigenvectors=basis[tid] @ eigenvectors, basis=basis[tid],
                      poincare_index=index, method='triangle', fit_error=0.,
                      relative_residual=residual,
                      normal_residual=float(np.linalg.norm(barycentric @ raw) / raw_scale),
                      support=support, on_boundary=on_boundary)
        # Do not merge separate roots just because two vessel walls are close.
        key = ('face', int(tid)) if len(support) == 3 else ('feature', support)
        groups[key].append(record)

    records = []
    for key, candidates in groups.items():
        if key[0] == 'face':
            records.extend(candidates)
            continue
        # Each edge has at most one root in its linear interpolation. If the
        # incident face projections disagree, keep distinct flagged candidates.
        first = candidates[0]
        patch_ids = set(incident[first['support'][0]])
        for vertex in first['support'][1:]:
            patch_ids.intersection_update(incident[vertex])
        patch_ids = sorted(patch_ids)
        local_length = float(lengths[patch_ids].max())
        if any(np.linalg.norm(c['position'] - first['position']) > merge_tolerance * local_length
               for c in candidates):
            for candidate in candidates:
                candidate['type'] = 'ambiguous'
                candidate['method'] = 'inconsistent_shared_feature'
            records.extend(candidates)
            continue
        if first['on_boundary']:
            first.update(type='boundary_unclassified', method='boundary', poincare_index=np.nan)
        else:
            _classify_patch(first, candidates, patch_ids, points, triangles, wss,
                            normal, basis, eigenvalue_tolerance, residual_tolerance,
                            rank_tolerance, patch_fit_tolerance)
        records.append(first)

    diagnostics['large_normal_residual_points'] = []
    for i, record in enumerate(records):
        if record['normal_residual'] > normal_residual_tolerance:
            diagnostics['large_normal_residual_points'].append(i)
            if record['type'] != 'boundary_unclassified':
                record['type'] = 'ambiguous'
    return _assemble(records, diagnostics)


def _classify_patch(record, candidates, patch_ids, points, triangles, wss,
                    normals, bases, eigen_tol, residual_tol, rank_tol, fit_tol):
    """Conservative reconstruction for a zero on a shared edge or vertex."""
    record.update(type='ambiguous', method='patch_unresolved', fit_error=np.nan)
    if {c['triangle_id'] for c in candidates} != set(patch_ids):
        return
    ring = _patch_boundary(triangles[patch_ids])
    if ring is None:
        return
    reference = normals[patch_ids[0]]
    aligned = normals[patch_ids].copy()
    dot = aligned @ reference
    if np.any(np.abs(dot) < 0.5):  # A sharply folded star has no reliable single chart.
        return
    aligned[dot < 0] *= -1
    normal = aligned.sum(axis=0)
    normal /= np.linalg.norm(normal)
    e1 = bases[patch_ids[0], :, 0].copy()
    e1 -= np.dot(e1, normal) * normal
    e1 /= np.linalg.norm(e1)
    basis = np.column_stack((e1, np.cross(normal, e1)))
    ids = np.unique(triangles[patch_ids])
    xy = (points[ids] - record['position']) @ basis
    uv = wss[ids] @ basis
    length = float(np.linalg.norm(xy, axis=1).max())
    scale = float(np.linalg.norm(uv, axis=1).max())
    if length == 0 or scale == 0:
        return
    fit, _, rank, _ = np.linalg.lstsq(xy / length, uv / scale, rcond=rank_tol)
    if rank != 2:
        return
    error = float(np.linalg.norm((xy / length) @ fit - uv / scale) / np.linalg.norm(uv / scale))
    ring_xy = (points[ring] - record['position']) @ basis
    if _cross2(ring_xy, np.roll(ring_xy, -1, axis=0)).sum() < 0:
        ring = ring[::-1]
        ring_xy = ring_xy[::-1]
    if _winding(ring_xy, residual_tol) != 1:
        return
    index = _winding(wss[ring] @ basis, residual_tol)
    jacobian = fit.T * (scale / length)
    kind, eigenvalues, eigenvectors = _classify(jacobian, eigen_tol)
    local_types = {_classify(c['jacobian'], eigen_tol)[0] for c in candidates}
    if (error > fit_tol or index not in (-1, 1)
            or index != np.sign(np.linalg.det(fit)) or local_types != {kind}):
        kind = 'ambiguous'
    record.update(type=kind, method='patch_fit', fit_error=error,
                  jacobian=jacobian, eigenvalues=eigenvalues,
                  eigenvectors=basis @ eigenvectors, basis=basis, poincare_index=index)


def _assemble(records, diagnostics):
    n = len(records)
    def array(key, shape, dtype=float):
        return np.asarray([r[key] for r in records], dtype=dtype).reshape((n,) + shape)
    kinds = np.asarray([r['type'] for r in records], dtype='U32')
    diagnostics['number_of_points'] = n
    diagnostics['types'] = dict(Counter(kinds.tolist()))
    result = {
        'positions': array('position', (3,)), 'types': kinds,
        'type_ids': np.array([TYPE_IDS[k] for k in kinds], dtype=int),
        'triangle_ids': array('triangle_id', (), int),
        'polygon_ids': array('polygon_id', (), int),
        'barycentric': array('barycentric', (3,)),
        'jacobians': array('jacobian', (2, 2)),
        'eigenvalues': array('eigenvalues', (2,), complex),
        'eigenvectors': array('eigenvectors', (3, 2), complex),
        'bases': array('basis', (3, 2)),
        'poincare_index': array('poincare_index', ()),
        'methods': array('method', (), 'U32'),
        'fit_error': array('fit_error', ()),
        'relative_residual': array('relative_residual', ()),
        'normal_residual': array('normal_residual', ()),
        'diagnostics': diagnostics,
    }
    return result


@dataclass
class FixedPointSeries:
    mesh: tuple
    steps: np.ndarray
    results: list
    cap_faces: np.ndarray
    valid_points: np.ndarray
    wss: object
    metadata: dict

    def at_step(self, step):
        matches = np.flatnonzero(self.steps == step)
        if not len(matches):
            raise KeyError(f'Step {step} not solved; available: {self.steps.tolist()}')
        return self.results[int(matches[0])]


def _validate_steps(steps):
    steps = np.asarray(steps)
    if (steps.ndim != 1 or not len(steps) or steps.dtype.kind not in 'iu'
            or len(np.unique(steps)) != len(steps)):
        raise ValueError('steps must be a nonempty 1-D array of unique integer step numbers.')
    return steps.copy()


def compute_fixed_points_series(wss_series, *, verbose=True, **solver_options):
    from pathlib import Path
    if isinstance(wss_series, (str, Path)):
        from fixed_points_visualization import _read_wss_npz
        wss_series = _read_wss_npz(wss_series)
    forbidden = {'cap_faces', 'valid_points', 'exclude_cap_rim'} & set(solver_options)
    if forbidden:
        raise ValueError(f'{sorted(forbidden)} are inherited from the WSS series.')
    prepared = prepare_mesh(wss_series.mesh)
    points, polygons = prepared.points, prepared.polygons
    steps = _validate_steps(wss_series.steps)
    fields = np.asarray(wss_series.wss, dtype=float)
    if fields.shape != (len(steps), len(points), 3):
        raise ValueError('WSS must have shape (number_of_steps, number_of_points, 3).')
    caps = _boolean_mask(wss_series.cap_faces, len(polygons), 'cap_faces', False)
    valid = _boolean_mask(wss_series.valid_points, len(points), 'valid_points', True)
    metadata = dict(wss_series.metadata)
    exclude_rim = bool(metadata.get('exclude_cap_rim', True))
    results = []
    for i, (step, field) in enumerate(zip(steps, fields)):
        if verbose:
            print(f'[{i + 1}/{len(steps)}] Solving fixed points at t{step} ...', flush=True)
        try:
            result = compute_fixed_points(
                prepared, field, cap_faces=caps, valid_points=valid,
                exclude_cap_rim=exclude_rim, **solver_options)
        except Exception as exc:
            raise RuntimeError(f'Fixed-point calculation failed at t{step}: {exc}') from exc
        result['diagnostics']['step'] = int(step)
        result['diagnostics']['finite_valid_wall_points'] = int(
            np.count_nonzero(valid & np.isfinite(field).all(axis=1)))
        results.append(result)
        if verbose:
            print(f"    {len(result['positions'])} candidates; "
                  f"{result['diagnostics']['types']}", flush=True)
    metadata.update(
        fixed_point_step_numbers=steps.tolist(),
        fixed_point_solver_options=solver_options,
        fixed_point_id_note='IDs are local to each step; no temporal tracking.',
        time_note='Step numbers only; physical timestamps not inferred.',
    )
    return FixedPointSeries(wss_series.mesh, steps, results, caps, valid, fields, metadata)


def __getattr__(name):
    """Keep existing visualization/export imports working without loading them during a solve."""
    if name in {'FixedPointViewer', 'TYPE_COLORS', 'TYPE_LABELS', 'show_fixed_points', 'show_fixed_points_series',
                'run_fixed_points', 'run_fixed_points_series', 'save_fixed_points',
                'save_fixed_points_series', 'load_fixed_points_series'}:
        import fixed_points_visualization
        return getattr(fixed_points_visualization, name)
    raise AttributeError(name)


if __name__ == '__main__':
    from fixed_points_visualization import run_fixed_points_series
    # Standalone alternative: point to WSS_from_velo's NPZ, then press Run.
    # Every saved step is used automatically. A saved fixed-point series NPZ
    # can also be selected here to reopen its map WITHOUT recomputing anything.
    INPUT_FILENAME = r"C:\Users\milan\Documents\BME\Final Thesis\Simulations\wss_t1_t50.npz"
    SHOW_FIXED_POINTS = True
    SHOW_POINT_IDS = False
    SAVE_MAP_IMAGE = True
    COLOR_WALL_BY_WSS = False  # Press C in the viewer to toggle the WSS map.
    SURFACE_OPACITY = 0.6
    POINT_RADIUS = None       # Automatic, or a positive length in mesh units.
    PLAYBACK_INTERVAL_MS = 450  # Display speed only; NOT a physical time step.

    run_fixed_points_series(
        INPUT_FILENAME, show=SHOW_FIXED_POINTS, show_labels=SHOW_POINT_IDS,
        save_map_image=SAVE_MAP_IMAGE, color_wall_by_wss=COLOR_WALL_BY_WSS,
        point_radius=POINT_RADIUS, surface_opacity=SURFACE_OPACITY,
        viewer_options={'playback_interval_ms': PLAYBACK_INTERVAL_MS},
    )
