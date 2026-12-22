import argparse
from collections import Counter
import json
from pathlib import Path
import warnings

import numpy as np
import vtk
from vtkmodules.util import numpy_support as VN

from fixed_points_module import prepare_mesh, _polydata
from WSS_from_velo import surface_from_volume, _wall_normals

CELL_SIZES = {vtk.VTK_TETRA: 4, vtk.VTK_HEXAHEDRON: 8, vtk.VTK_VOXEL: 8,
              vtk.VTK_WEDGE: 6, vtk.VTK_PYRAMID: 5}


def _read_geometry(filename, max_cells, max_points):
    path = Path(filename)
    readers = {'.vtu': vtk.vtkXMLUnstructuredGridReader, '.vtp': vtk.vtkXMLPolyDataReader}
    if path.suffix.lower() not in readers:
        raise ValueError('Choose a .vtu volume or a polygonal .vtp surface.')
    if not path.is_file():
        raise FileNotFoundError(path)
    reader = readers[path.suffix.lower()]()
    if not reader.CanReadFile(str(path)):
        raise ValueError('VTK cannot read this file.')
    reader.SetFileName(str(path))
    reader.UpdateInformation()
    reader.GetPointDataArraySelection().DisableAllArrays()
    reader.GetCellDataArraySelection().DisableAllArrays()
    # VTK 9.3 GetNumberOfCells() is zero before Update; read Piece metadata.
    root = reader.GetXMLParser().GetRootElement()
    if root is None:
        raise ValueError('XML geometry metadata could not be read.')
    counts = {'points': 0, 'cells': 0}
    for i in range(root.GetNumberOfNestedElements()):
        dataset = root.GetNestedElement(i)
        for j in range(dataset.GetNumberOfNestedElements()):
            piece = dataset.GetNestedElement(j)
            if piece.GetName() != 'Piece':
                continue
            counts['points'] += int(piece.GetAttribute('NumberOfPoints') or 0)
            names = ('NumberOfCells',) if path.suffix.lower() == '.vtu' else (
                'NumberOfPolys', 'NumberOfLines', 'NumberOfStrips', 'NumberOfVerts')
            counts['cells'] += sum(int(piece.GetAttribute(name) or 0) for name in names)
    for count, limit, label in ((counts['cells'], max_cells, 'cells'),
                                (counts['points'], max_points, 'points')):
        if limit and count > limit:
            raise ValueError(f'{count:,} {label} exceeds the audit budget {limit:,}; '
                             'increase the explicit limit if memory permits.')
    reader.Update()
    data = reader.GetOutput()
    if not data.GetNumberOfPoints() or not data.GetNumberOfCells():
        raise ValueError('No readable points/cells.')
    if ((max_cells and data.GetNumberOfCells() > max_cells)
            or (max_points and data.GetNumberOfPoints() > max_points)):
        raise ValueError('Loaded geometry exceeds the audit budget; preprocessing was not started.')
    return data


def _sampled_jacobians(grid):
    derivatives = {}
    bad = np.zeros(grid.GetNumberOfCells(), dtype=bool)
    quality = np.full(len(bad), np.nan)
    for cid in range(len(bad)):
        cell = grid.GetCell(cid)
        kind = cell.GetCellType()
        if kind not in derivatives:
            if kind == vtk.VTK_TETRA:
                samples = [(.25, .25, .25)]
            elif kind == vtk.VTK_WEDGE:
                triangle = [(0., 0.), (1., 0.), (0., 1.), (.5, 0.),
                            (0., .5), (.5, .5), (1./3, 1./3)]
                samples = [(r, s, t) for r, s in triangle for t in (0., .25, .5, .75, 1.)]
            else:
                heights = (0., .5, .99) if kind == vtk.VTK_PYRAMID else (0., .5, 1.)
                samples = [(r, s, t) for r in (0., .5, 1.) for s in (0., .5, 1.) for t in heights]
            matrices = []
            for sample in samples:
                d = [0.] * (3 * cell.GetNumberOfPoints())
                cell.InterpolateDerivs(sample, d)
                matrices.append(np.asarray(d).reshape(3, -1))
            derivatives[kind] = np.asarray(matrices)
        xyz = VN.vtk_to_numpy(cell.GetPoints().GetData()).astype(float)
        with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
            xyz -= xyz[0]
            scale = np.max(np.linalg.norm(xyz, axis=1))
            if not np.isfinite(scale) or scale == 0:
                bad[cid] = True
                continue
            jac = derivatives[kind] @ (xyz / scale)
            det = np.linalg.det(jac)
            row_product = np.prod(np.linalg.norm(jac, axis=2), axis=1)
            relative = np.abs(det) / row_product
        quality[cid] = np.min(relative)
        bad[cid] = (not np.isfinite(relative).all() or np.any(relative <= 1e-12)
                    or (np.any(det < 0) and np.any(det > 0)))
    return bad, quality


def _add(data, name, values):
    array = VN.numpy_to_vtk(np.ascontiguousarray(values), deep=True)
    array.SetName(name)
    data.AddArray(array)


def _write(data, filename):
    writer = vtk.vtkXMLPolyDataWriter() if isinstance(data, vtk.vtkPolyData) else vtk.vtkXMLUnstructuredGridWriter()
    writer.SetFileName(str(filename))
    writer.SetInputData(data)
    if writer.Write() != 1:
        raise OSError(f'Could not write {filename}')


def check_mesh(input_filename, output_prefix=None, *, pvsm_filename=None,
               cap_tolerance=None, pvsm_source=None, max_cells=1_000_000,
               max_points=2_000_000):
    path = Path(input_filename)
    prefix = Path(output_prefix) if output_prefix is not None else path.with_name(path.stem + '_mesh_check')
    prefix.parent.mkdir(parents=True, exist_ok=True)
    outputs = {key: Path(str(prefix) + suffix) for key, suffix in
               [('report', '.json'), ('surface', '_surface.vtp'),
                ('volume', '_volume.vtu'), ('prepared', '_surface.npz')]}
    if path.resolve() in {p.resolve() for p in outputs.values()}:
        raise ValueError('Output filenames must not overwrite the input mesh.')
    report = {'input': str(path), 'status': 'incomplete', 'issues': {}, 'outputs': {},
              'limitations': 'Geometry only. No flow-physics, units, field, overlap, self-intersection, '
                             'or exhaustive interior-Jacobian validation. Open edges may be intentional.'}
    def issue(name, ids):
        ids = np.asarray(ids)
        report['issues'][name] = {'count': len(ids), 'first_ids': ids[:12].tolist()}
    try:
        grid = _read_geometry(path, max_cells, max_points)
        points = VN.vtk_to_numpy(grid.GetPoints().GetData())
        report.update(points=len(points), cells=grid.GetNumberOfCells())
        issue('nonfinite_points', np.flatnonzero(~np.isfinite(points).all(axis=1)))
        if report['issues']['nonfinite_points']['count']:
            raise ValueError('Nonfinite coordinates cannot safely be preprocessed or rendered.')
        report['bounds'] = [float(v) for v in grid.GetBounds()]
        unstructured = isinstance(grid, vtk.vtkUnstructuredGrid)
        types = VN.vtk_to_numpy(grid.GetCellTypesArray()) if unstructured else None
        surface_types = {vtk.VTK_TRIANGLE: 3, vtk.VTK_QUAD: 4, vtk.VTK_POLYGON: 0}
        volume = unstructured and not np.isin(types, list(surface_types)).all()
        report['mesh_kind'] = 'volume' if volume else 'surface'
        cells = grid.GetCells() if unstructured else grid.GetPolys()
        if not unstructured and grid.GetNumberOfCells() != grid.GetNumberOfPolys():
            raise ValueError('Surface input must contain polygons only, without vertex/line/strip cells.')
        conn, offsets = (VN.vtk_to_numpy(a) for a in
                         (cells.GetConnectivityArray(), cells.GetOffsetsArray()))
        if (len(offsets) != grid.GetNumberOfCells() + 1 or offsets[0] != 0
                or offsets[-1] != len(conn) or np.any(np.diff(offsets) < 3)
                or np.any(conn < 0) or np.any(conn >= len(points))):
            raise ValueError('Invalid connectivity/counts; native geometry filters were not called.')
        if volume:
            issue('unsupported_volume_cells', np.flatnonzero(~np.isin(types, list(CELL_SIZES))))
            if report['issues']['unsupported_volume_cells']['count']:
                raise ValueError('WSS requires linear tetrahedra, hexahedra, voxels, wedges, or pyramids.')
            expected = np.array([CELL_SIZES[int(t)] for t in types])
            if np.any(np.diff(offsets) != expected):
                raise ValueError('Cell vertex counts do not match their declared VTK types.')
            bad_cells, quality = _sampled_jacobians(grid)
            issue('singular_or_folded_cells', np.flatnonzero(bad_cells))
            audit = vtk.vtkUnstructuredGrid()
            audit.CopyStructure(grid)
            _add(audit.GetCellData(), 'invalid_sampled_jacobian', bad_cells.astype(np.uint8))
            _add(audit.GetCellData(), 'min_absolute_scaled_jacobian', quality)
            _write(audit, outputs['volume'])
            report['outputs']['volume'] = str(outputs['volume'])
            mesh, pids, cids = surface_from_volume(grid)
        elif unstructured:
            expected = np.array([surface_types[int(t)] for t in types])
            if np.any((expected > 0) & (np.diff(offsets) != expected)):
                raise ValueError('Surface cell vertex counts do not match their VTK types.')
            mesh, pids, cids = surface_from_volume(grid)
        else:
            packed = vtk.vtkIdTypeArray()
            cells.ExportLegacyFormat(packed)
            mesh = (points.copy(), VN.vtk_to_numpy(packed).copy())
            pids, cids = np.arange(len(points)), np.arange(grid.GetNumberOfCells())
        used = np.zeros(len(points), dtype=bool)
        used[conn] = True
        issue('unused_input_points', np.flatnonzero(~used))
        _, first, counts = np.unique(points, axis=0, return_index=True, return_counts=True)
        issue('coincident_point_groups', first[counts > 1])

        prepared = prepare_mesh(mesh)
        polygons, triangles, parent = prepared.polygons, prepared.triangles, prepared.parent
        edges, faces_seen, duplicate, repeated, zero_edge = Counter(), {}, [], [], []
        for fid, ids in enumerate(polygons):
            key = tuple(sorted(int(v) for v in ids))
            if key in faces_seen:
                duplicate.append(fid)
            faces_seen[key] = fid
            if len(set(key)) != len(ids):
                repeated.append(fid)
            if np.any(np.all(mesh[0][ids] == mesh[0][np.roll(ids, -1)], axis=1)):
                zero_edge.append(fid)
            edges.update(tuple(sorted((int(a), int(b)))) for a, b in zip(ids, np.roll(ids, -1)))
        boundary = np.array([e for e, count in edges.items() if count == 1], dtype=np.int64).reshape(-1, 2)
        nonmanifold = np.array([e for e, count in edges.items() if count > 2], dtype=np.int64).reshape(-1, 2)
        degenerate = ~np.isfinite(prepared.area2) | (prepared.area2 <= 1e-10) | ~np.isfinite(prepared.lengths)
        dropped = np.setdiff1d(np.arange(len(polygons)), parent)
        for name, ids in [('duplicate_polygons', duplicate), ('repeated_vertex_polygons', repeated),
                          ('zero_length_edge_polygons', zero_edge), ('boundary_edges', boundary),
                          ('nonmanifold_edges', nonmanifold), ('degenerate_triangles', np.flatnonzero(degenerate)),
                          ('untriangulated_polygons', dropped)]:
            issue(name, ids)
        caps = np.zeros(len(polygons), dtype=bool)
        if pvsm_filename is not None:
            if cap_tolerance is None:
                raise ValueError('Supply cap_tolerance in mesh coordinate units with a PVSM file.')
            from surface_directions import cap_cuts_from_pvsm, cap_faces_from_cuts
            cuts = cap_cuts_from_pvsm(pvsm_filename, cap_tolerance, source=pvsm_source)
            caps = cap_faces_from_cuts(mesh, cuts, allow_missing=True)
        normals, valid_normals = (np.full_like(mesh[0], np.nan), np.zeros(len(mesh[0]), dtype=bool))
        if volume:
            normals, valid_normals = _wall_normals(grid, mesh, cids, caps, True)
        else:
            # Area-weighted normals with original winding; no outward claim on an open surface.
            sums = np.zeros_like(mesh[0])
            for corner in range(3):
                np.add.at(sums, triangles[~degenerate, corner],
                          prepared.normal[~degenerate] *
                          (prepared.area2[~degenerate] * prepared.lengths[~degenerate] ** 2)[:, None])
            lengths = np.linalg.norm(sums, axis=1)
            valid_normals = np.isfinite(lengths) & (lengths > 0)
            normals[valid_normals] = sums[valid_normals] / lengths[valid_normals, None]
        excluded = np.zeros(len(mesh[0]), dtype=bool)
        for ids, cap in zip(polygons, caps):
            if cap:
                excluded[ids] = True
        valid_normals &= ~excluded
        normals[~valid_normals] = np.nan
        issue('unavailable_normal_points', np.flatnonzero(~valid_normals & ~excluded))
        report.update(surface_points=len(mesh[0]), surface_polygons=len(polygons),
                      surface_triangles=len(triangles), cap_polygons=int(caps.sum()),
                      surface_normal_convention='into fluid' if volume else 'original polygon winding')
        surface = _polydata(*mesh)
        flags = np.zeros(len(polygons), dtype=np.uint8)
        flags[np.unique(parent[degenerate])] |= 1
        flags[np.asarray(duplicate, dtype=int)] |= 2
        flags[dropped] |= 4
        bad_edge_set = {tuple(e) for e in nonmanifold}
        for fid, ids in enumerate(polygons):
            if any(tuple(sorted((int(a), int(b)))) in bad_edge_set for a, b in zip(ids, np.roll(ids, -1))):
                flags[fid] |= 8
        _add(surface.GetCellData(), 'mesh_issue_bits', flags)
        _add(surface.GetCellData(), 'source_cell_id', cids)
        _add(surface.GetCellData(), 'is_cap', caps.astype(np.uint8))
        _add(surface.GetPointData(), 'source_point_id', pids)
        _add(surface.GetPointData(), 'prepared_normal', normals)
        _add(surface.GetPointData(), 'normal_available', valid_normals.astype(np.uint8))
        report['surface_issue_bits'] = {'1': 'degenerate triangle', '2': 'duplicate polygon',
                                        '4': 'triangulation unavailable', '8': 'nonmanifold edge'}
        _write(surface, outputs['surface'])
        report['outputs']['surface'] = str(outputs['surface'])
        np.savez_compressed(outputs['prepared'], points=mesh[0], faces=mesh[1],
                            triangles=triangles, parent=parent, lengths=prepared.lengths,
                            area2=prepared.area2, normal=prepared.normal, basis=prepared.basis,
                            coordinates=prepared.coordinates, cap_faces=caps,
                            point_normals=normals, valid_normals=valid_normals,
                            source_point_ids=pids, source_cell_ids=cids,
                            boundary_edges=boundary, nonmanifold_edges=nonmanifold,
                            preprocessing_version=np.asarray(1))
        report['outputs']['prepared'] = str(outputs['prepared'])
        report['status'] = 'issues_found' if any(v['count'] for v in report['issues'].values()) else 'checks_completed'
    except (ValueError, OSError, RuntimeError) as exc:
        report['error'] = str(exc)
        warnings.warn(f'Mesh audit incomplete: {exc}', stacklevel=2)
    outputs['report'].write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    print(f"Mesh audit: {report['status']} | {outputs['report']}")
    for name, item in report['issues'].items():
        if item['count']:
            print(f"  {name}: {item['count']:,}")
    if 'error' in report:
        print('  ' + report['error'])
    return report


if __name__ == '__main__':
    # Edit this path and press Run in VS Code, or pass a mesh on the command line.
    INPUT_FILENAME = r'C:\Users\milan\Documents\BME\Final Thesis\Simulations\Stenosis50LEFT.vtu'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mesh', nargs='?', default=INPUT_FILENAME,
                        help='VTU volume/surface or polygonal VTP surface')
    parser.add_argument('--output-prefix')
    parser.add_argument('--pvsm')
    parser.add_argument('--cap-tolerance', type=float)
    parser.add_argument('--pvsm-source')
    parser.add_argument('--max-cells', type=int, default=1_000_000)
    parser.add_argument('--max-points', type=int, default=2_000_000)
    args = parser.parse_args()
    result = check_mesh(args.mesh, args.output_prefix, pvsm_filename=args.pvsm,
                        cap_tolerance=args.cap_tolerance, pvsm_source=args.pvsm_source,
                        max_cells=args.max_cells, max_points=args.max_points)
    raise SystemExit(2 if result['status'] == 'incomplete' else 0)
