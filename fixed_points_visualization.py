from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import csv
import json
import warnings
import xml.etree.ElementTree as ET
import numpy as np
from fixed_points_module import (TYPE_NAMES, FixedPointSeries, compute_fixed_points,
                                 compute_fixed_points_series, _triangulate,
                                 _polydata, _boolean_mask, _validate_steps)



def save_fixed_points(result, output_prefix):
    """Save .csv (table), .npz (all numerical results) and .vtp (ParaView points)."""
    import vtk
    from vtkmodules.util import numpy_support as VN
    prefix = Path(output_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    csv_path, npz_path, vtp_path = [Path(str(prefix) + ext) for ext in ('.csv', '.npz', '.vtp')]
    with csv_path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['id', 'x', 'y', 'z', 'type', 'type_id', 'triangle_id', 'polygon_id',
                         'poincare_index', 'lambda1_real', 'lambda1_imag', 'lambda2_real',
                         'lambda2_imag', 'method', 'fit_error', 'relative_residual', 'normal_residual'])
        for i, xyz in enumerate(result['positions']):
            eig = result['eigenvalues'][i]
            writer.writerow([i, *xyz, result['types'][i], result['type_ids'][i],
                             result['triangle_ids'][i], result['polygon_ids'][i],
                             result['poincare_index'][i], eig[0].real, eig[0].imag,
                             eig[1].real, eig[1].imag, result['methods'][i],
                             result['fit_error'][i], result['relative_residual'][i],
                             result['normal_residual'][i]])
    arrays = {key: value for key, value in result.items() if key != 'diagnostics'}
    arrays['diagnostics_json'] = np.array(json.dumps(result['diagnostics']))
    np.savez_compressed(npz_path, **arrays)
    points = vtk.vtkPoints()
    points.SetData(VN.numpy_to_vtk(result['positions'], deep=True))
    cloud = vtk.vtkPolyData()
    cloud.SetPoints(points)
    vertices = vtk.vtkCellArray()
    for i in range(len(result['positions'])):
        vertices.InsertNextCell(1)
        vertices.InsertCellPoint(i)
    cloud.SetVerts(vertices)
    for name in ('type_ids', 'triangle_ids', 'polygon_ids', 'poincare_index',
                 'fit_error', 'relative_residual', 'normal_residual'):
        data = VN.numpy_to_vtk(result[name], deep=True)
        data.SetName(name)
        cloud.GetPointData().AddArray(data)
    for name, data in [('eigenvalues_real', result['eigenvalues'].real),
                       ('eigenvalues_imag', result['eigenvalues'].imag)]:
        value = VN.numpy_to_vtk(np.ascontiguousarray(data), deep=True)
        value.SetName(name)
        cloud.GetPointData().AddArray(value)
    labels = vtk.vtkStringArray()
    labels.SetName('type')
    for name in result['types']:
        labels.InsertNextValue(name)
    cloud.GetPointData().AddArray(labels)
    writer = vtk.vtkXMLPolyDataWriter()
    writer.SetFileName(str(vtp_path))
    writer.SetInputData(cloud)
    if writer.Write() != 1:
        raise OSError(f'Failed to write {vtp_path}.')
    return csv_path, npz_path, vtp_path


def _read_wss_npz(filename):
    """Read WSS_from_velo's saved series without importing/rerunning that file."""
    path = Path(filename)
    if path.suffix.lower() != '.npz':
        raise ValueError('Select the wss_t..._t....npz produced by WSS_from_velo.py, '
                         'not the original volume VTU.')
    with np.load(path, allow_pickle=False) as data:
        required = {'points', 'faces', 'steps', 'wss', 'cap_faces', 'valid_points'}
        missing = required - set(data.files)
        if missing:
            raise ValueError(f'Not a complete WSS archive; missing {sorted(missing)}.')
        return SimpleNamespace(
            mesh=(data['points'], data['faces']), steps=data['steps'], wss=data['wss'],
            cap_faces=data['cap_faces'], valid_points=data['valid_points'],
            metadata=json.loads(str(data['metadata_json'])) if 'metadata_json' in data else {},
        )


def save_fixed_points_series(series, output_prefix, *, include_wss=True):
    """Save a replayable NPZ, count table, per-step CSV/NPZ/VTP and a PVD.

    PVD timesteps are simulation step NUMBERS, not physical seconds. Its VTP
    files contain fixed points only. The series NPZ also stores the wall and,
    by default, WSS so the complete interactive map can be reopened directly.
    """
    prefix = Path(output_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    steps = _validate_steps(series.steps)
    if len(series.results) != len(steps):
        raise ValueError('There must be one result for every step.')
    folder = prefix.with_name(prefix.name + '_steps')
    folder.mkdir(parents=True, exist_ok=True)
    collection_root = ET.Element('VTKFile', type='Collection', version='0.1', byte_order='LittleEndian')
    collection = ET.SubElement(collection_root, 'Collection')
    for step, result in zip(steps, series.results):
        _, _, path = save_fixed_points(result, folder / f'fixed_points_t{step}')
        ET.SubElement(collection, 'DataSet', timestep=str(int(step)), group='', part='0',
                      file=path.relative_to(prefix.parent).as_posix())
    pvd_path = Path(str(prefix) + '.pvd')
    ET.ElementTree(collection_root).write(pvd_path, encoding='utf-8', xml_declaration=True)

    counts_path = Path(str(prefix) + '_counts.csv')
    with counts_path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['step', 'total_candidates', *TYPE_NAMES, 'analyzed_triangles',
                         'unresolved_triangles', 'degenerate_triangles'])
        for step, result in zip(steps, series.results):
            counts = Counter(result['types'].tolist())
            diagnostic = result['diagnostics']
            writer.writerow([int(step), len(result['positions']),
                             *(counts[name] for name in TYPE_NAMES),
                             diagnostic['analyzed_triangles'],
                             len(diagnostic['unresolved_triangles']),
                             len(diagnostic['degenerate_triangles'])])
    offsets = np.r_[0, np.cumsum([len(r['positions']) for r in series.results])]
    arrays = {f'result_{key}': np.concatenate([r[key] for r in series.results], axis=0)
              for key in series.results[0] if key != 'diagnostics'}
    arrays.update(
        fixed_point_series_format=np.array(1), points=series.mesh[0], faces=series.mesh[1],
        steps=steps, offsets=offsets, cap_faces=series.cap_faces, valid_points=series.valid_points,
        metadata_json=np.array(json.dumps(series.metadata)),
        diagnostics_json=np.array(json.dumps([r['diagnostics'] for r in series.results])),
    )
    if include_wss and series.wss is not None:
        arrays['wss'] = series.wss
    npz_path = Path(str(prefix) + '.npz')
    np.savez_compressed(npz_path, **arrays)
    return {'archive': npz_path, 'counts': counts_path, 'paraview': pvd_path, 'steps': folder}


def load_fixed_points_series(filename):
    """Reload solved steps without rerunning WSS or the fixed-point solver."""
    with np.load(filename, allow_pickle=False) as data:
        if ('fixed_point_series_format' not in data
                or int(data['fixed_point_series_format']) != 1):
            raise ValueError('This is not a supported fixed-point series archive.')
        steps = _validate_steps(data['steps'])
        offsets = data['offsets']
        diagnostics = json.loads(str(data['diagnostics_json']))
        flat = {key[7:]: data[key] for key in data.files if key.startswith('result_')}
        if (offsets.shape != (len(steps) + 1,) or offsets.dtype.kind not in 'iu'
                or offsets[0] != 0 or np.any(np.diff(offsets) < 0)
                or len(diagnostics) != len(steps)
                or any(len(array) != offsets[-1] for array in flat.values())):
            raise ValueError('Invalid fixed-point series offsets or diagnostics.')
        results = []
        for i in range(len(steps)):
            result = {key: value[offsets[i]:offsets[i + 1]].copy() for key, value in flat.items()}
            result['diagnostics'] = diagnostics[i]
            results.append(result)
        return FixedPointSeries(
            (data['points'], data['faces']), steps, results,
            data['cap_faces'], data['valid_points'], data['wss'] if 'wss' in data else None,
            json.loads(str(data['metadata_json'])),
        )


TYPE_COLORS = (
    (.72, .43, .02), (.05, .36, .68), (.82, .22, .12), (.00, .48, .42),
    (.63, .20, .49), (.43, .31, .68), (.38, .43, .49), (.84, .42, .04), (.17, .23, .30),
)


TYPE_LABELS = (
    'Saddle', 'Stable node', 'Unstable node', 'Stable focus', 'Unstable focus',
    'Center / weak focus', 'Nonhyperbolic', 'Ambiguous', 'Boundary / unclassified',
)



# Label, fixed range (otherwise a shared 0..maximum scale), and units.
FIELD_INFO = {
    'none': ('Neutral wall', None, ''),
    'wss_magnitude': ('WSS magnitude', None, 'stress'),
    'angle_degrees': ('Angle to reference', (0., 180.), 'degrees'),
    'backward': ('Backward direction', (0., 1.), '0 forward / 1 backward'),
    'tawss': ('Time-averaged WSS', None, 'stress'),
    'peak_wss': ('Peak sampled WSS', None, 'stress'),
    'minimum_wss': ('Minimum sampled WSS', None, 'stress'),
    'osi': ('Oscillatory shear index', (0., .5), ''),
    'reversed_time_percent': ('Time spent backward', (0., 100.), '% of valid time'),
}


def _view_inputs(series, metrics, mesh, times_s):
    """Validate correspondence; never align different datasets by array length."""
    if series is None and metrics is None and mesh is None:
        raise ValueError('Supply fixed points, metrics, or a surface mesh.')
    if series is None:
        source_mesh = metrics['mesh'] if metrics is not None else mesh
        steps = _validate_steps(metrics['steps']) if metrics is not None else np.array([0])
        empty = dict(positions=np.empty((0, 3)), types=np.array([], dtype='U32'), diagnostics={})
        series = SimpleNamespace(
            mesh=source_mesh, steps=steps, results=[empty for _ in steps],
            wss=metrics['wss'] if metrics is not None else None,
            cap_faces=metrics.get('cap_faces') if metrics is not None else None,
            valid_points=metrics.get('valid_points') if metrics is not None else None,
            metadata=dict(metrics['metadata']) if metrics is not None else {})
    steps = _validate_steps(series.steps)
    for candidate in ([mesh] if mesh is not None else []) + (
            [metrics['mesh']] if metrics is not None else []):
        if any(not np.array_equal(a, b) for a, b in zip(series.mesh, candidate)):
            raise ValueError('Surfaces differ in coordinates, point order or connectivity; map them explicitly.')
    if metrics is not None:
        if not np.array_equal(steps, metrics['steps']):
            raise ValueError('Fixed points and metrics must use the same selected steps in the same order.')
        for name in ('wss_units', 'coordinate_units', 'length_to_m', 'input_filename'):
            a, b = series.metadata.get(name), metrics['metadata'].get(name)
            if a is not None and b is not None and a != b:
                raise ValueError(f'Fixed points and metrics disagree on {name}.')
        for name in ('cap_faces', 'valid_points'):
            a, b = getattr(series, name), metrics.get(name)
            if a is not None and b is not None and not np.array_equal(a, b):
                raise ValueError(f'Fixed points and metrics disagree on {name}.')
    candidates = [v for v in (times_s, series.metadata.get('times_s'),
                               metrics.get('times_s') if metrics is not None else None)
                  if v is not None]
    times = None
    for value in candidates:
        value = np.asarray(value, dtype=float)
        if (value.shape != steps.shape or not np.isfinite(value).all()
                or np.any(np.diff(value) <= 0)):
            raise ValueError('Physical times must be finite, strictly increasing and match the steps.')
        if times is not None and not np.allclose(times, value, rtol=0, atol=1e-12):
            raise ValueError('The supplied physical timestamps disagree.')
        times = value
    return series, times


class FixedPointViewer:
    def __init__(self, series=None, *, metrics=None, mesh=None, times_s=None,
                 point_radius=None, show_labels=False, show_fixed_points=True,
                 color_wall_by_wss=False, surface_opacity=1., show_lic=True,
                 show_vectors=False, show_reference=False, initial_metric=None,
                 max_arrows=400, arrow_length=None, lic_steps=30,
                 lic_intensity=.65, screenshot_filename=None, offscreen=False,
                 window_size=(1500, 950), playback_interval_ms=450,
                 screenshot_scale=2, clean_screenshots=True, title='WSS analysis'):
        import vtk
        from vtkmodules.util import numpy_support as VN
        self.has_fixed = series is not None
        if (self.has_fixed and metrics is not None and len(metrics['steps']) > 1
                and times_s is None and series.metadata.get('times_s') is None):
            raise ValueError("Supply times_s for the fixed-point series, or metadata['times_s'], "
                             "before combining it with timed metrics.")
        self.vtk, self.VN = vtk, VN
        self.series, self.times = _view_inputs(series, metrics, mesh, times_s)
        series = self.series
        self.metrics = metrics
        self.steps = _validate_steps(series.steps)
        if len(series.results) != len(self.steps):
            raise ValueError('There must be one fixed-point result for every step.')
        for result in series.results:
            positions, types = np.asarray(result['positions']), np.asarray(result['types'])
            if (positions.ndim != 2 or positions.shape[1] != 3
                    or not np.isfinite(positions).all() or types.shape != (len(positions),)
                    or not np.isin(types, TYPE_NAMES).all()):
                raise ValueError('Invalid fixed-point positions/types.')
        if not np.isfinite(surface_opacity) or not 0 <= surface_opacity <= 1:
            raise ValueError('surface_opacity must lie between zero and one.')
        for value, name, low, high in ((playback_interval_ms, 'playback_interval_ms', 30, 60000),
                                      (screenshot_scale, 'screenshot_scale', 1, 8),
                                      (max_arrows, 'max_arrows', 1, 10000),
                                      (lic_steps, 'lic_steps', 1, 200)):
            if isinstance(value, bool) or int(value) != value or not low <= value <= high:
                raise ValueError(f'{name} must be an integer in {low}..{high}.')
        if not np.isfinite(lic_intensity) or not 0 < lic_intensity <= 1:
            raise ValueError('lic_intensity must lie in (0, 1].')
        self.interval, self.screenshot_scale = int(playback_interval_ms), int(screenshot_scale)
        self.max_arrows, self.surface_opacity = int(max_arrows), float(surface_opacity)
        # clean_screenshots is accepted for compatibility. PNGs always contain the map and scale.
        self.index, self.timer_id, self.saved_path = 0, None, None
        self.initialized, self.closed = False, False
        self.labels_visible, self.fixed_visible = bool(show_labels), bool(show_fixed_points)
        self.lic_visible, self.vectors_visible = bool(show_lic), bool(show_vectors)
        self.reference_visible = bool(show_reference)
        self.lic_available = hasattr(vtk, 'vtkSurfaceLICMapper')
        self.lic_note = '' if self.lic_available else 'LIC unavailable in this VTK build'
        self.target = Path(screenshot_filename or 'wss_map.png')
        if self.target.suffix.lower() != '.png':
            self.target = Path(str(self.target) + '.png')
        self._texts, self._buttons, self._transport_props = [], [], []
        self._rectangle_mappers, self.menu_items = [], []
        self.menu_open = False
        self.ink, self.muted, self.accent = (.10, .16, .23), (.37, .43, .50), (.02, .39, .48)
        self.mode = 'snapshot'
        self.wss_units = str(series.metadata.get('wss_units', 'input units'))
        self.epsilon = float(metrics['metadata'].get('wss_epsilon', 1e-8)) if metrics is not None else 1e-8
        points, polygons, triangles, parent = _triangulate(series.mesh)
        caps = _boolean_mask(series.cap_faces, len(polygons), 'cap_faces', False)
        self.valid = _boolean_mask(series.valid_points, len(points), 'valid_points', True)
        triangles = triangles[~caps[parent]]
        if not len(triangles):
            raise ValueError('No non-cap surface remains to display.')
        # Only the display is compacted; every result retains its original IDs.
        self.used = np.unique(triangles)
        remap = np.full(len(points), -1, dtype=np.int64)
        remap[self.used] = np.arange(len(self.used))
        self.triangles = remap[triangles]
        self.xyz = points[self.used]
        self.surface = _polydata(self.xyz, self._packed(self.triangles))
        self.wss = metrics['wss'] if metrics is not None else series.wss
        if self.wss is not None and np.shape(self.wss) != (len(self.steps), len(points), 3):
            raise ValueError('WSS must match the steps and original mesh points.')
        self.fields = {'snapshot': {}, 'summary': {}}
        if self.wss is not None:
            self.fields['snapshot']['wss_magnitude'] = np.linalg.norm(self.wss, axis=2)
        self.mean_wss, self.reference = None, None
        if metrics is not None:
            for scope, source in (('snapshot', 'instantaneous'), ('summary', 'summary')):
                for key, value in metrics[source].items():
                    if key not in FIELD_INFO:
                        continue
                    value = np.asarray(value, dtype=float)
                    expected = (len(self.steps), len(points)) if scope == 'snapshot' else (len(points),)
                    if value.shape != expected:
                        raise ValueError(f'{key} must have shape {expected}.')
                    if key == 'backward':
                        value = np.where(metrics['instantaneous']['direction_valid'], value, np.nan)
                    self.fields[scope][key] = value
            self.mean_wss, self.reference = metrics['summary'].get('mean_wss_vector'), metrics.get('reference')
            for name, value in (('mean_wss_vector', self.mean_wss), ('reference', self.reference)):
                if value is not None and np.shape(value) != points.shape:
                    raise ValueError(f'{name} must match the original mesh points.')
        self.selection = {
            'snapshot': 'angle_degrees' if 'angle_degrees' in self.fields['snapshot']
                        else 'wss_magnitude' if color_wall_by_wss and self.wss is not None else 'none',
            'summary': 'tawss' if 'tawss' in self.fields['summary'] else 'none'}
        self.ranges = {}
        for fields in self.fields.values():
            for key, values in fields.items():
                finite = values[..., self.used[self.valid[self.used]]]
                finite = finite[np.isfinite(finite)]
                self.ranges[key] = FIELD_INFO[key][1] or (0., max(float(finite.max()), 1e-12) if finite.size else 1.)
        if initial_metric is not None:
            matches = [mode for mode in self.fields if initial_metric in self.fields[mode]]
            if initial_metric != 'none' and not matches:
                raise ValueError(f'Metric {initial_metric!r} is unavailable.')
            self.mode = matches[0] if matches else 'snapshot'
            self.selection[self.mode] = initial_metric
        self.window = vtk.vtkRenderWindow()
        self.window.SetWindowName(title)
        self.window.SetSize(*window_size)
        self.window.SetOffScreenRendering(bool(offscreen))
        self.window.SetAlphaBitPlanes(1)
        self.window.SetMultiSamples(0)  # Needed for depth peeling of translucent walls.
        self.window.SetNumberOfLayers(2)
        self.background = vtk.vtkRenderer()
        self.background.SetBackground(.975, .981, .987)
        self.background.InteractiveOff()
        self.window.AddRenderer(self.background)
        self.scene = vtk.vtkRenderer()
        # VTK 9.3 surface LIC renders in full-window coordinates. Keep the
        # scene viewport full-size and position the camera beside the sidebar.
        self.scene.SetViewport(0., 0., 1., 1.)
        self.scene.SetBackground(.975, .981, .987)
        self.scene.SetUseDepthPeeling(True)
        self.scene.SetMaximumNumberOfPeels(100)
        self.scene.SetOcclusionRatio(.1)
        self.scene.SetUseFXAA(True)
        self.window.AddRenderer(self.scene)
        self.ui = vtk.vtkRenderer()
        self.ui.SetLayer(1)
        self.ui.InteractiveOff()
        self.window.AddRenderer(self.ui)
        self.interactor = vtk.vtkRenderWindowInteractor()
        self.interactor.SetRenderWindow(self.window)
        self.style = vtk.vtkInteractorStyleTrackballCamera()
        self.style.SetDefaultRenderer(self.scene)
        self.interactor.SetInteractorStyle(self.style)
        # Suppress built-in character shortcuts (e.g. S = wireframe); ours are below.
        self.style.AddObserver('CharEvent', lambda caller, event: None)


        self.display_normals = vtk.vtkPolyDataNormals()
        self.display_normals.SetInputData(self.surface)
        self.display_normals.SplittingOff()
        self.display_normals.ConsistencyOn()
        self.display_normals.ComputePointNormalsOn()
        self.display_normals.Update()
        self.base_surface = vtk.vtkPolyData()
        self.base_surface.ShallowCopy(self.display_normals.GetOutput())
        self.wall_mapper = vtk.vtkPolyDataMapper()
        self.wall_mapper.SetInputData(self.base_surface)
        self.wall_mapper.ScalarVisibilityOff()
        self.wall_actor = vtk.vtkActor()
        self.wall_actor.SetMapper(self.wall_mapper)
        self.scene.AddActor(self.wall_actor)
        self.overlay = vtk.vtkPolyData()
        self.overlay.ShallowCopy(self.display_normals.GetOutput())
        self.mapper = vtk.vtkSurfaceLICMapper() if self.lic_available else vtk.vtkPolyDataMapper()
        self.mapper.SetInputData(self.overlay)
        self.mapper.SetScalarModeToUsePointData()
        self.mapper.SelectColorArray('colour')
        # Surface LIC uses its own textures; map vertex colours before rendering.
        self.mapper.InterpolateScalarsBeforeMappingOff()
        self.lic = self.mapper.GetLICInterface() if self.lic_available else None
        if self.lic is not None:
            self.mapper.SetInputArrayToProcess(0, 0, 0, vtk.vtkDataObject.FIELD_ASSOCIATION_POINTS, 'WSS')
            self.lic.SetEnable(0)  # Enable only after checking the live OpenGL context.
            self.lic.SetNumberOfSteps(int(lic_steps))
            self.lic.SetStepSize(1.)
            self.lic.SetNormalizeVectors(1)
            self.lic.SetEnhancedLIC(1)
            self.lic.SetEnhanceContrast(1)
            self.lic.SetLICIntensity(float(lic_intensity))
            self.lic.SetMaskOnSurface(1)
            self.lic.SetMaskThreshold(self.epsilon)
            self.lic.SetMaskIntensity(0.)
            self.lic.SetNoiseGeneratorSeed(3)
        self.field_actor = vtk.vtkActor()
        self.field_actor.SetMapper(self.mapper)
        self.scene.AddActor(self.field_actor)
        for actor in (self.wall_actor, self.field_actor):
            prop = actor.GetProperty()
            prop.SetColor(.72, .76, .80)
            prop.SetAmbient(.40)
            prop.SetDiffuse(.60)
            prop.SetSpecular(.05)
        length = (self.surface.GetLength() or 1.) * .025 if arrow_length is None else float(arrow_length)
        if not np.isfinite(length) or length <= 0:
            raise ValueError('arrow_length must be positive and finite.')
        self.arrow_clouds, self.arrow_actors = [], []
        arrow = vtk.vtkArrowSource()
        for colour in ((.12, .19, .28), (.00, .64, .68)):
            cloud = vtk.vtkPolyData()
            cloud.SetPoints(vtk.vtkPoints())
            mapper = vtk.vtkGlyph3DMapper()
            mapper.SetInputData(cloud)
            mapper.SetSourceConnection(arrow.GetOutputPort())
            mapper.SetOrientationArray('direction')
            mapper.SetOrientationModeToDirection()
            mapper.OrientOn()
            mapper.SetScaleModeToNoDataScaling()
            mapper.SetScaleFactor(length)
            mapper.ScalarVisibilityOff()
            actor = vtk.vtkActor()
            actor.SetMapper(mapper)
            actor.GetProperty().SetColor(*colour)
            self.scene.AddActor(actor)
            self.arrow_clouds.append(cloud)
            self.arrow_actors.append(actor)
        radius = (self.surface.GetLength() or 1.) * .008 if point_radius is None else float(point_radius)
        if not np.isfinite(radius) or radius <= 0:
            raise ValueError('point_radius must be positive and finite.')
        self.sphere = vtk.vtkSphereSource()
        self.sphere.SetRadius(radius)
        self.sphere.SetThetaResolution(24)
        self.sphere.SetPhiResolution(24)
        self.clouds, self.markers = [], []
        for color in TYPE_COLORS:
            cloud = vtk.vtkPolyData()
            cloud.SetPoints(vtk.vtkPoints())
            mapper = vtk.vtkGlyph3DMapper()
            mapper.SetInputData(cloud)
            mapper.SetSourceConnection(self.sphere.GetOutputPort())
            mapper.ScalingOff()
            mapper.ScalarVisibilityOff()
            marker = vtk.vtkActor()
            marker.SetMapper(mapper)
            marker.GetProperty().SetColor(*color)
            marker.GetProperty().SetAmbient(.55)
            marker.GetProperty().SetDiffuse(.45)
            self.scene.AddActor(marker)
            self.clouds.append(cloud)
            self.markers.append(marker)

        self.label_data = vtk.vtkPolyData()
        self.label_data.SetPoints(vtk.vtkPoints())
        self.hierarchy = vtk.vtkPointSetToLabelHierarchy()
        self.hierarchy.SetInputData(self.label_data)
        self.hierarchy.SetLabelArrayName('FixedPointID')
        self.hierarchy.GetTextProperty().SetFontFamilyToArial()
        self.hierarchy.GetTextProperty().SetFontSize(15)
        self.hierarchy.GetTextProperty().SetColor(*self.ink)
        self.hierarchy.GetTextProperty().SetBackgroundColor(1., 1., 1.)
        self.hierarchy.GetTextProperty().SetBackgroundOpacity(.8)
        label_mapper = vtk.vtkLabelPlacementMapper()
        label_mapper.SetInputConnection(self.hierarchy.GetOutputPort())
        self.label_actor = vtk.vtkActor2D()
        self.label_actor.SetMapper(label_mapper)
        self.scene.AddViewProp(self.label_actor)


        self._rectangle((.014, .17, .245, .962), (1., 1., 1.))
        self._text('WALL SHEAR STRESS', .035, .934, 13, color=self.accent, bold=True)
        self._text('Flow explorer', .035, .895, 26, bold=True)
        self.snapshot_button = self._button('Snapshot', (.035, .827, .128, .867),
                                            lambda: self.set_mode('snapshot'))
        self.summary_button = self._button('Summary', (.137, .827, .226, .867),
                                           lambda: self.set_mode('summary'))
        self._text('SURFACE COLOUR', .035, .803, 12, color=self.muted, bold=True)
        self.field_button = self._button('', (.035, .742, .226, .782), self.toggle_menu)
        self._text('LAYERS', .035, .719, 12, color=self.muted, bold=True)
        self.layer_buttons = {}
        for key, bounds in [
                ('fixed', (.035, .661, .128, .700)), ('labels', (.137, .661, .226, .700)),
                ('lic', (.035, .613, .128, .652)), ('vectors', (.137, .613, .226, .652)),
                ('reference', (.035, .565, .128, .604)), ('opacity', (.137, .565, .226, .604))]:
            self.layer_buttons[key] = self._button('', bounds, lambda k=key: self.toggle_layer(k))
        self._text('FIXED-POINT CLASSIFICATION', .035, .490, 11, color=self.muted, bold=True)
        self.total_text = self._text('', .035, .463, 13)
        self.legend_counts = []
        for i, (name, colour) in enumerate(zip(TYPE_LABELS, TYPE_COLORS)):
            y = .427 - i * .024
            self._rectangle((.035, y - .010, .040, y + .005), colour)
            self._text(name, .049, y, 13)
            self.legend_counts.append(self._text('-', .223, y, 13, bold=True, right=True))
        self._text('Point IDs belong to each snapshot.\nGrey surface: undefined / excluded data.',
                   .035, .202, 11, color=self.muted)
        self._text(title, .283, .935, 30, bold=True)
        self.step_text = self._text('', .283, .889, 17, color=self.muted)
        self.status_text = self._text('', .283, .154, 12, color=self.muted)
        self.scale_text = self._text('', .283, .270, 13, color=self.muted)
        self._transport_props.append(self._text(
            'Drag rotate / Wheel zoom    F fixed points / I LIC / V WSS arrows / D reference / L IDs / R reset / S save',
            .283, .033, 11, color=self.muted))
        self.lut = vtk.vtkColorTransferFunction()
        self.lut.SetNanColor(.72, .76, .80)
        self.mapper.SetLookupTable(self.lut)
        self.bar = vtk.vtkScalarBarActor()
        self.bar.SetLookupTable(self.lut)
        self.bar.SetOrientationToHorizontal()
        self.bar.SetPosition(.375, .185)
        self.bar.SetWidth(.49)
        self.bar.SetHeight(.065)
        self.bar.SetNumberOfLabels(5)
        self.bar.SetLabelFormat('%.3g')
        self.bar.UnconstrainedFontSizeOn()
        for prop in (self.bar.GetTitleTextProperty(), self.bar.GetLabelTextProperty()):
            prop.SetFontFamilyToArial()
            prop.SetColor(*self.ink)
            prop.SetBold(False)
            prop.SetItalic(False)
            prop.SetShadow(False)
            prop.SetFontSize(13)
            self._texts.append((prop, 13))
        self.ui.AddViewProp(self.bar)
        self.previous_text = self._button('Previous', (.283, .083, .355, .125), lambda: self._manual_move(-1))
        self.play_text = self._button('Play', (.364, .083, .426, .125), self.toggle_play)
        self.next_text = self._button('Next', (.435, .083, .497, .125), lambda: self._manual_move(1))
        self._button('Save PNG', (.818, .083, .908, .125), self.save_view)
        self._button('Close', (.918, .083, .973, .125), self._quit)
        self.slider_rep = vtk.vtkSliderRepresentation2D()
        self.slider_rep.SetMinimumValue(0)
        self.slider_rep.SetMaximumValue(max(1, len(self.steps) - 1))
        self.slider_rep.SetValue(0)
        self.slider_rep.ShowSliderLabelOff()  # Frame index is not an actual step number.
        self.slider_rep.SetTitleText('')
        for coordinate, xy in [(self.slider_rep.GetPoint1Coordinate(), (.535, .103)),
                               (self.slider_rep.GetPoint2Coordinate(), (.785, .103))]:
            coordinate.SetCoordinateSystemToNormalizedDisplay()
            coordinate.SetValue(*xy)
        self.slider_rep.SetSliderLength(.013)
        self.slider_rep.SetSliderWidth(.021)
        self.slider_rep.SetTubeWidth(.004)
        self.slider_rep.SetEndCapLength(.003)
        self.slider_rep.SetEndCapWidth(.012)
        self.slider_rep.GetSliderProperty().SetColor(*self.accent)
        self.slider_rep.GetSelectedProperty().SetColor(.02, .59, .65)
        self.slider_rep.GetTubeProperty().SetColor(.76, .81, .85)
        self.slider_rep.GetCapProperty().SetColor(.76, .81, .85)
        self.slider = vtk.vtkSliderWidget()
        self.slider.SetInteractor(self.interactor)
        self.slider.SetRepresentation(self.slider_rep)
        self.slider.SetDefaultRenderer(self.ui)
        self.slider.SetCurrentRenderer(self.ui)
        self.slider.SetAnimationModeToJump()
        self.slider.AddObserver('StartInteractionEvent', lambda caller, event: self.stop_play())
        self.slider.AddObserver('InteractionEvent', self._on_slider)
        self.slider.AddObserver('EndInteractionEvent', self._on_slider)

        self.axes = vtk.vtkAxesActor()
        self.axes.SetTotalLength(1., 1., 1.)
        for caption in (self.axes.GetXAxisCaptionActor2D(), self.axes.GetYAxisCaptionActor2D(),
                        self.axes.GetZAxisCaptionActor2D()):
            caption.GetCaptionTextProperty().SetColor(*self.muted)
            caption.GetCaptionTextProperty().SetShadow(False)
            caption.GetCaptionTextProperty().SetItalic(False)
        self.orientation = vtk.vtkOrientationMarkerWidget()
        self.orientation.SetOrientationMarker(self.axes)
        self.orientation.SetInteractor(self.interactor)
        self.orientation.SetViewport(.88, .18, .975, .32)

        self.interactor.AddObserver('KeyPressEvent', self._on_key, 1.)
        self.interactor.AddObserver('LeftButtonPressEvent', self._on_click, .6)
        self.interactor.AddObserver('TimerEvent', self._on_timer)
        self.window.AddObserver('WindowResizeEvent', self._resize_text)

        # A small native-VTK menu; only available scalar fields are offered.
        for mode, fields in self.fields.items():
            for row, key in enumerate(['none', *fields]):
                y = .84 - row * .039
                self._button(FIELD_INFO[key][0], (.278, y - .035, .530, y),
                             lambda k=key: self.set_metric(k))
                bounds, callback, rectangle, label = self._buttons[-1]
                rectangle.SetVisibility(False)
                label.SetVisibility(False)
                self.menu_items.append((mode, rectangle, label))
        self.reset_camera(render=False)
        self.set_frame(0, render=False)

    def _text(self, value, x, y, size=16, *, color=None, bold=False, right=False):
        actor = self.vtk.vtkTextActor()
        actor.SetInput(value)
        actor.GetPositionCoordinate().SetCoordinateSystemToNormalizedViewport()
        actor.SetPosition(x, y)
        prop = actor.GetTextProperty()
        prop.SetFontFamilyToArial()
        prop.SetFontSize(size)
        prop.SetColor(*(self.ink if color is None else color))
        prop.SetBold(bold)
        prop.SetVerticalJustificationToTop()
        if right:
            prop.SetJustificationToRight()
        self.ui.AddViewProp(actor)
        self._texts.append((prop, size))
        return actor

    def _rectangle(self, bounds, color):
        x0, y0, x1, y1 = bounds
        rectangle = _polydata(np.array([(x0, y0, 0), (x1, y0, 0),
                                        (x1, y1, 0), (x0, y1, 0)]),
                              np.array([4, 0, 1, 2, 3]))
        coordinate = self.vtk.vtkCoordinate()
        coordinate.SetCoordinateSystemToNormalizedViewport()
        mapper = self.vtk.vtkPolyDataMapper2D()
        mapper.SetInputData(rectangle)
        mapper.SetTransformCoordinate(coordinate)
        actor = self.vtk.vtkActor2D()
        actor.SetMapper(mapper)
        actor.GetProperty().SetColor(*color)
        self.ui.AddViewProp(actor)
        self._rectangle_mappers.append(mapper)
        return actor

    def _button(self, label, bounds, callback):
        rectangle = self._rectangle(bounds, (.88, .93, .95))
        x0, y0, x1, y1 = bounds
        actor = self._text(label, (x0 + x1) / 2, (y0 + y1) / 2, 14,
                           color=self.accent, bold=True)
        actor.GetTextProperty().SetJustificationToCentered()
        actor.GetTextProperty().SetVerticalJustificationToCentered()
        self._buttons.append((bounds, callback, rectangle, actor))
        self._transport_props.extend((rectangle, actor))
        return actor

    def _resize_text(self, caller=None, event=None):
        width, height = self.window.GetSize()
        scale = min(width / 1500., height / 950.)
        for prop, size in self._texts:
            prop.SetFontSize(max(8, round(size * scale)))
        self.hierarchy.GetTextProperty().SetFontSize(max(8, round(15 * scale)))
        # VTK caches transformed 2-D polygon vertices; refresh after resizing.
        for mapper in self._rectangle_mappers:
            mapper.GetTransformCoordinate().Modified()
            mapper.Modified()


    @staticmethod
    def _packed(triangles):
        return np.column_stack((np.full(len(triangles), 3), triangles)).ravel().astype(np.int64)

    def _array(self, data, name, values):
        array = self.VN.numpy_to_vtk(np.ascontiguousarray(values), deep=True)
        array.SetName(name)
        data.RemoveArray(name)
        data.AddArray(array)
        if name == 'colour':
            data.SetActiveScalars(name)
        elif name == 'WSS':
            data.SetActiveVectors(name)

    def _vectors(self):
        return self.mean_wss if self.mode == 'summary' else (
            None if self.wss is None else self.wss[self.index])

    def toggle_menu(self):
        self.menu_open = not self.menu_open
        for mode, rectangle, label in self.menu_items:
            rectangle.SetVisibility(self.menu_open and mode == self.mode)
            label.SetVisibility(self.menu_open and mode == self.mode)
        self.window.Render()

    def set_metric(self, key, *, render=True):
        if key != 'none' and key not in self.fields[self.mode]:
            raise ValueError(f'{key!r} is not available in {self.mode} mode.')
        self.selection[self.mode] = key
        self.menu_open = False
        for _, rectangle, label in self.menu_items:
            rectangle.SetVisibility(False)
            label.SetVisibility(False)
        self.set_frame(self.index, render=render)

    def set_mode(self, mode, *, render=True):
        if mode not in self.fields:
            raise ValueError("Mode must be 'snapshot' or 'summary'.")
        if mode == 'summary' and not self.fields['summary']:
            return
        self.stop_play()
        self.mode = mode
        self.set_metric(self.selection[mode], render=render)

    def toggle_layer(self, layer):
        flags = {'fixed': 'fixed_visible', 'labels': 'labels_visible',
                 'lic': 'lic_visible', 'vectors': 'vectors_visible',
                 'reference': 'reference_visible'}
        if layer in ('fixed', 'labels') and (not self.has_fixed or self.mode == 'summary'):
            return
        if layer == 'lic' and (not self.lic_available or self._vectors() is None):
            return
        if layer == 'vectors' and self._vectors() is None:
            return
        if layer == 'reference' and self.reference is None:
            return
        if layer == 'opacity':
            self.lic_visible = False
            self.surface_opacity = .35 if self.surface_opacity >= 1 else 1.
        else:
            setattr(self, flags[layer], not getattr(self, flags[layer]))
        self.set_frame(self.index)

    def _update_arrows(self, vectors, index, visible):
        actor = self.arrow_actors[index]
        if vectors is None or not visible:
            actor.SetVisibility(False)
            return
        vectors = np.asarray(vectors)[self.used]
        good = self.valid[self.used] & np.isfinite(vectors).all(axis=1)
        good &= np.linalg.norm(vectors, axis=1) > (1e-8 if index else self.epsilon)
        ids = np.flatnonzero(good)
        if len(ids) > self.max_arrows:
            ids = ids[np.linspace(0, len(ids) - 1, self.max_arrows, dtype=int)]
        points = self.vtk.vtkPoints()
        points.SetData(self.VN.numpy_to_vtk(np.ascontiguousarray(self.xyz[ids]), deep=True))
        cloud = self.arrow_clouds[index]
        cloud.SetPoints(points)
        self._array(cloud.GetPointData(), 'direction', vectors[ids])
        cloud.Modified()
        actor.SetVisibility(bool(len(ids)))

    def set_frame(self, index, *, render=True):
        """Select a frame without resetting the camera or colour scale."""
        if isinstance(index, (bool, np.bool_)) or not isinstance(index, (int, np.integer)):
            raise TypeError('Frame index must be an integer.')
        if not 0 <= index < len(self.steps):
            raise IndexError(f'Frame index must be in 0..{len(self.steps) - 1}.')
        self.index = int(index)
        snapshot = self.mode == 'snapshot'
        result = self.series.results[self.index]
        positions, kinds = result['positions'], result['types']
        fixed_on = self.has_fixed and snapshot and self.fixed_visible
        for name, cloud, marker in zip(TYPE_NAMES, self.clouds, self.markers):
            xyz = np.ascontiguousarray(positions[kinds == name], dtype=float)
            vtk_points = self.vtk.vtkPoints()
            vtk_points.SetData(self.VN.numpy_to_vtk(xyz, deep=True))
            cloud.SetPoints(vtk_points)
            cloud.Modified()
            marker.SetVisibility(fixed_on and bool(len(xyz)))
        label_points = self.vtk.vtkPoints()
        label_points.SetData(self.VN.numpy_to_vtk(np.ascontiguousarray(positions), deep=True))
        self.label_data.SetPoints(label_points)
        labels = self.vtk.vtkStringArray()
        labels.SetName('FixedPointID')
        for i in range(len(positions)):
            labels.InsertNextValue(f'FP{i}')
        self.label_data.GetPointData().RemoveArray('FixedPointID')
        self.label_data.GetPointData().AddArray(labels)
        self.label_data.Modified()
        self.label_actor.SetVisibility(fixed_on and self.labels_visible and bool(len(positions)))
        counts = Counter(kinds.tolist())
        for name, actor in zip(TYPE_NAMES, self.legend_counts):
            actor.SetInput(str(counts[name]) if self.has_fixed and snapshot else '-')
        self.total_text.SetInput(
            f'{len(positions)} candidates in this snapshot' if self.has_fixed and snapshot else
            'Instantaneous markers hidden' if self.has_fixed else 'Fixed points not loaded')
        if snapshot:
            time_label = f'  |  {self.times[self.index]:.6g} s' if self.times is not None else '  |  physical time not supplied'
            self.step_text.SetInput(f'Snapshot  |  step {self.steps[self.index]}{time_label}'
                                   f'  |  {self.index + 1} / {len(self.steps)}')
        else:
            interval = self.metrics['metadata'].get('observation_interval_s')
            label = f'{interval[0]:.6g} to {interval[1]:.6g} s' if interval else 'selected interval'
            self.step_text.SetInput(f'Time summary  |  {label}  |  LIC / arrows use mean WSS')
        key = self.selection[self.mode]
        self.colored = key != 'none'
        self.field_button.SetInput(FIELD_INFO[key][0] + '  v')
        values = self.fields[self.mode].get(key)
        if values is not None:
            values = values[self.index] if snapshot else values
            values = np.asarray(values)[self.used].copy()
            values[~self.valid[self.used]] = np.nan
            low, high = self.ranges[key]
            self.lut.RemoveAllPoints()
            palette = [(0., (.267, .005, .329)), (.25, (.230, .322, .546)),
                       (.5, (.128, .567, .551)), (.75, (.369, .789, .383)),
                       (1., (.993, .906, .144))]
            if key in ('angle_degrees', 'backward', 'reversed_time_percent'):
                palette = [(0., (.10, .35, .70)), (.5, (.94, .94, .87)), (1., (.78, .16, .12))]
            for fraction, colour in palette:
                self.lut.AddRGBPoint(low + fraction * (high - low), *colour)
            self.mapper.SetScalarRange(low, high)
            self._array(self.overlay.GetPointData(), 'colour', values)
            unit = FIELD_INFO[key][2]
            unit = self.wss_units if unit == 'stress' else unit
            self.bar.SetTitle(FIELD_INFO[key][0] + (f' ({unit})' if unit else ''))
            self.bar.SetNumberOfLabels(3 if key == 'angle_degrees' else 2 if key == 'backward' else 5)
        vectors = self._vectors()
        lic_on = self.lic_visible and self.lic_available and vectors is not None
        good = self.valid[self.used].copy()
        if values is not None:
            good &= np.isfinite(values)
        if vectors is not None:
            vector_values = np.asarray(vectors)[self.used]
            finite_vectors = np.isfinite(vector_values).all(axis=1)
            # Remove invalid triangles: never interpolate LIC across missing WSS.
            # True finite zeros remain for the LIC stagnation mask.
            self._array(self.overlay.GetPointData(), 'WSS',
                        np.where(finite_vectors[:, None], vector_values, 0.))
            if lic_on:
                good &= finite_vectors
        face_valid = good[self.triangles].all(axis=1)
        visible_triangles = self.triangles[face_valid]
        cells = self.vtk.vtkCellArray()
        cells.ImportLegacyFormat(self.VN.numpy_to_vtkIdTypeArray(self._packed(visible_triangles), deep=True))
        self.overlay.SetPolys(cells)
        self.overlay.Modified()
        self.field_actor.SetVisibility(bool(len(visible_triangles)) and (self.colored or lic_on))
        self.mapper.SetScalarVisibility(self.colored)
        self.bar.SetVisibility(self.colored)
        if self.lic is not None:
            self.lic.SetEnable(int(lic_on and self.initialized))
        opacity = 1. if lic_on else self.surface_opacity
        # Disjoint base/field geometry avoids coincident surfaces, including
        # LIC's depth pass and translucent rendering.
        base_triangles = self.triangles[~face_valid] if self.field_actor.GetVisibility() else self.triangles
        base_cells = self.vtk.vtkCellArray()
        base_cells.ImportLegacyFormat(self.VN.numpy_to_vtkIdTypeArray(self._packed(base_triangles), deep=True))
        self.base_surface.SetPolys(base_cells)
        self.base_surface.Modified()
        self.wall_actor.SetVisibility(bool(len(base_triangles)))
        for actor in (self.wall_actor, self.field_actor):
            actor.GetProperty().SetOpacity(opacity)
        self._update_arrows(vectors, 0, self.vectors_visible)
        self._update_arrows(self.reference, 1, self.reference_visible)
        labels = {
            'fixed': 'Fixed: ' + ('on' if fixed_on else 'off' if self.has_fixed and snapshot else 'n/a'),
            'labels': 'IDs: ' + ('on' if fixed_on and self.labels_visible else 'off'),
            'lic': 'LIC: ' + ('on' if lic_on else 'off' if self.lic_available and vectors is not None else 'n/a'),
            'vectors': 'WSS: ' + ('on' if self.vectors_visible and vectors is not None else 'off' if vectors is not None else 'n/a'),
            'reference': 'Ref: ' + ('on' if self.reference_visible and self.reference is not None else 'off' if self.reference is not None else 'n/a'),
            'opacity': 'Wall: solid' if opacity == 1 else 'Wall: faint'}
        for name, text in labels.items():
            self.layer_buttons[name].SetInput(text)
        self.snapshot_button.GetTextProperty().SetColor(*(self.accent if snapshot else self.muted))
        self.summary_button.GetTextProperty().SetColor(*(self.accent if not snapshot else self.muted))
        self.summary_button.SetInput('Summary' if self.fields['summary'] else 'Summary n/a')
        for actor in (self.previous_text, self.play_text, self.next_text):
            actor.GetTextProperty().SetColor(*(self.accent if snapshot and len(self.steps) > 1 else self.muted))
        self.scale_text.SetInput(
            ('Shared scale across snapshots.  ' if snapshot and self.colored else '')
            + ('LIC: instantaneous WSS. ' if lic_on and snapshot else 'LIC: mean WSS. ' if lic_on else '')
            + ('Arrows show direction; LIC has no arrowhead.' if lic_on else 'Grey: undefined / excluded surface.'))
        diagnostic = result.get('diagnostics', {})
        status = []
        if self.has_fixed and snapshot:
            status += [f"{diagnostic.get('analyzed_triangles', 0):,} analyzed triangles",
                       f"{len(diagnostic.get('unresolved_triangles', [])):,} unresolved"]
        if not snapshot:
            status.append('Summary maps cover the supplied interval; instantaneous fixed points are hidden.')
        if self.lic_note:
            status.append(self.lic_note)
        if values is not None and not np.isfinite(values).any():
            status.append('No valid values for this field.')
        self.status_text.SetInput('  |  '.join(status))
        self.slider_rep.SetValue(self.index)
        if self.initialized:
            self.slider.SetEnabled(snapshot and len(self.steps) > 1)
        if render:
            self.window.Render()

    def reset_camera(self, *, direction=(1., 1., .7), render=True):
        center = np.mean(np.array(self.surface.GetBounds()).reshape(3, 2), axis=1)
        camera = self.scene.GetActiveCamera()
        camera.SetFocalPoint(*center)
        camera.SetPosition(*(center + (self.surface.GetLength() or 1.) * np.array(direction)))
        camera.SetViewUp(*((0., 1., 0.) if direction == (0, 0, 1) else (0., 0., 1.)))
        camera.ParallelProjectionOn()
        self.scene.ResetCamera()
        camera.SetWindowCenter(-.25, -.13)
        camera.Zoom(.65)
        self.scene.ResetCameraClippingRange()
        if render:
            self.window.Render()

    def _manual_move(self, direction):
        if self.mode == 'summary':
            return
        self.stop_play()
        self.set_frame(int(np.clip(self.index + direction, 0, len(self.steps) - 1)))

    def _on_slider(self, caller, event):
        index = int(np.clip(np.floor(self.slider_rep.GetValue() + .5), 0, len(self.steps) - 1))
        self.set_frame(index)

    def stop_play(self):
        if self.timer_id is not None:
            self.interactor.DestroyTimer(self.timer_id)
            self.timer_id = None
        self.play_text.SetInput('Play')

    def toggle_play(self):
        if len(self.steps) <= 1 or self.mode == 'summary':
            return
        if self.timer_id is not None:
            self.stop_play()
        else:
            self.initialize()
            if self.index == len(self.steps) - 1:
                self.set_frame(0, render=False)
            self.timer_id = self.interactor.CreateRepeatingTimer(self.interval)
            if self.timer_id <= 0:
                self.timer_id = None
                warnings.warn('VTK could not start playback; use the slider or arrow keys.')
            else:
                self.play_text.SetInput('Pause')
        self.window.Render()

    def _on_timer(self, caller, event):
        if self.timer_id is None:
            return
        if self.index < len(self.steps) - 1:
            self.set_frame(self.index + 1, render=False)
        if self.index == len(self.steps) - 1:
            self.stop_play()
        self.window.Render()

    def _on_click(self, caller, event):
        x, y = caller.GetEventPosition()
        width, height = self.window.GetSize()
        if width <= 0 or height <= 0:
            return
        for (x0, y0, x1, y1), action, rectangle, _ in reversed(self._buttons):
            if rectangle.GetVisibility() and x0 <= x / width <= x1 and y0 <= y / height <= y1:
                action()
                break


    def _on_key(self, caller, event):
        key = caller.GetKeySym().lower()
        if key in ('right', 'down'):
            self._manual_move(1)
        elif key in ('left', 'up'):
            self._manual_move(-1)
        elif key in ('home', 'end') and self.mode == 'snapshot':
            self.stop_play()
            self.set_frame(0 if key == 'home' else len(self.steps) - 1)
        elif key in ('space', 'p'):
            self.toggle_play()
        elif key in ('f', 'l', 'i', 'v', 'd', 'o'):
            self.toggle_layer({'f': 'fixed', 'l': 'labels', 'i': 'lic',
                               'v': 'vectors', 'd': 'reference', 'o': 'opacity'}[key])
        elif key == 'c':
            fields = ['none', *self.fields[self.mode]]
            self.set_metric(fields[(fields.index(self.selection[self.mode]) + 1) % len(fields)])
        elif key == 'tab':
            self.set_mode('summary' if self.mode == 'snapshot' else 'snapshot')
        elif key == 'r':
            self.reset_camera()
        elif key == 's':
            self.save_view()
        elif key in ('q', 'escape'):
            self._quit()

    def _quit(self):
        self.stop_play()
        self.interactor.TerminateApp()


    def initialize(self):
        if self.closed:
            raise RuntimeError('This viewer has been closed.')
        if not self.initialized:
            self.interactor.Initialize()
            self.orientation.SetEnabled(True)
            self.orientation.InteractiveOff()
            self._resize_text()
            self.window.Render()  # First render has LIC disabled.
            if self.lic is not None and not self.lic.IsSupported(self.window):
                self.lic_available = False
                self.lic_note = 'LIC unavailable: this graphics context lacks the required support.'
                warnings.warn(self.lic_note, stacklevel=2)
            self.initialized = True
            self.set_frame(self.index)

    def save_view(self, filename=None):
        """Export the current frame; default series filenames include the real step."""
        self.initialize()
        if filename is None:
            suffix = f't{self.steps[self.index]}' if self.mode == 'snapshot' else 'summary'
            target = self.target.with_name(f'{self.target.stem}_{suffix}_{self.selection[self.mode]}.png')
        else:
            target = Path(filename)
            if target.suffix.lower() != '.png':
                target = Path(str(target) + '.png')
        target.parent.mkdir(parents=True, exist_ok=True)
        old_size = self.window.GetSize()
        # The controls and orientation widget render on separate overlay layers.
        overlays = [renderer for renderer in self.window.GetRenderers()
                    if renderer.GetLayer() > 0 and renderer.GetDraw()]
        try:
            for renderer in overlays:
                renderer.DrawOff()
            self.scene.AddViewProp(self.bar)
            # Resize the render target instead of tiled magnification, so text
            # and markers retain the same proportions at publication resolution.
            self.window.SetSize(*(int(value * self.screenshot_scale) for value in old_size))
            self._resize_text()
            self.window.Render()
            capture = self.vtk.vtkWindowToImageFilter()
            capture.SetInput(self.window)
            capture.SetScale(1)
            # Crop the sidebar and transport margins after the full-window LIC render.
            capture.SetViewport(.25, .14, 1., 1.)
            capture.ReadFrontBufferOff()
            capture.Update()
            writer = self.vtk.vtkPNGWriter()
            writer.SetFileName(str(target))
            writer.SetInputConnection(capture.GetOutputPort())
            writer.Write()
            if writer.GetErrorCode() or not target.is_file():
                raise OSError(f'Could not save {target}.')
        finally:
            self.scene.RemoveViewProp(self.bar)
            for renderer in overlays:
                renderer.DrawOn()
            self.window.SetSize(*old_size)
            self._resize_text()
            self.window.Render()
        self.saved_path = target
        print('Saved map:', target)
        return target

    def close(self):
        if not self.closed:
            self.stop_play()
            self.slider.SetEnabled(False)
            self.orientation.SetEnabled(False)
            self.window.Finalize()
            self.interactor.SetRenderWindow(None)
            self.closed = True



WSSViewer = FixedPointViewer  # Keep existing fixed-point imports working.


def show_wss_results(*, fixed_points=None, metrics=None, mesh=None, times_s=None,
                     show=True, screenshot_filename=None, initial_step=None, **viewer_options):
    """Display either result independently or combine their matching datasets."""
    if not show and screenshot_filename is None:
        raise ValueError('Supply screenshot_filename when show=False.')
    viewer = WSSViewer(fixed_points, metrics=metrics, mesh=mesh, times_s=times_s,
                       screenshot_filename=screenshot_filename, offscreen=not show, **viewer_options)
    try:
        if initial_step is not None:
            matches = np.flatnonzero(viewer.steps == initial_step)
            if not len(matches):
                raise KeyError(f'Step {initial_step} is unavailable.')
            viewer.set_frame(int(matches[0]), render=False)
        viewer.initialize()
        if screenshot_filename is not None:
            viewer.save_view()
        if show:
            viewer.interactor.Start()
        return viewer.saved_path
    finally:
        viewer.close()


def show_fixed_points_series(series, *, show=True, screenshot_filename=None,
                             initial_step=None, **viewer_options):
    if not show and screenshot_filename is None:
        raise ValueError('Supply screenshot_filename when show=False.')
    viewer = FixedPointViewer(series, screenshot_filename=screenshot_filename,
                              offscreen=not show, **viewer_options)
    try:
        if initial_step is not None:
            matches = np.flatnonzero(viewer.steps == initial_step)
            if not len(matches):
                raise KeyError(f'Step {initial_step} was not solved.')
            viewer.set_frame(int(matches[0]), render=False)
        viewer.initialize()
        if screenshot_filename is not None:
            viewer.save_view()
        if show:
            viewer.interactor.Start()
        return viewer.saved_path
    finally:
        viewer.close()


def show_fixed_points(mesh, result, *, cap_faces=None, point_radius=None,
                      wss=None, show_labels=True, surface_opacity=0.3,
                      screenshot_filename=None, show=True):
    """Backward-compatible single-snapshot entry point using the new map style."""
    series = FixedPointSeries(mesh, np.array([0]), [result], cap_faces, None,
                              None if wss is None else np.asarray(wss)[None, ...],
                              {'wss_units': 'input units'})
    return show_fixed_points_series(
        series, show=show, screenshot_filename=screenshot_filename,
        point_radius=point_radius, show_labels=show_labels,
        color_wall_by_wss=wss is not None, surface_opacity=surface_opacity,
    )


def run_fixed_points_series(wss_series_or_filename, *, output_prefix=None,
                            show=True, save_map_image=True, show_labels=False,
                            color_wall_by_wss=False, point_radius=None,
                            surface_opacity=0.6, verbose=True, solver_options=None,
                            viewer_options=None):
    """Compute, save and display every step from WSSSeries or a saved WSS NPZ.

    A saved fixed-point series NPZ is also accepted: reopen it without solving.
    The WSS main script calls this after velocity_to_wss() finishes.
    """
    source = wss_series_or_filename
    if isinstance(source, (str, Path)):
        path = Path(source)
        if path.suffix.lower() != '.npz':
            raise ValueError('Use the WSS .npz output or a saved fixed-point series .npz.')
        with np.load(path, allow_pickle=False) as data:
            is_solved = 'fixed_point_series_format' in data
        if is_solved:
            series = load_fixed_points_series(path)
        else:
            series = compute_fixed_points_series(source, verbose=verbose, **(solver_options or {}))
        if output_prefix is None:
            output_prefix = path.with_suffix('') if is_solved else path.with_name(path.stem + '_fixed_points')
    else:
        is_solved = isinstance(source, FixedPointSeries)
        series = source if is_solved else compute_fixed_points_series(
            source, verbose=verbose, **(solver_options or {}))
        if output_prefix is None:
            output_prefix = Path('fixed_points_series')
    if not is_solved:
        paths = save_fixed_points_series(series, output_prefix)
        if verbose:
            for kind, path in paths.items():
                print(f'Saved {kind}: {path}')
    if show or save_map_image:
        options = dict(point_radius=point_radius, show_labels=show_labels,
                       color_wall_by_wss=color_wall_by_wss, surface_opacity=surface_opacity)
        options.update(viewer_options or {})
        show_fixed_points_series(
            series, show=show,
            screenshot_filename=str(output_prefix) + '_map.png' if save_map_image else None,
            **options,
        )
    return series


def run_fixed_points(input_filename, fieldname='vWSS', *, pvsm_filename=None,
                     pvsm_source=None, cap_tolerance=0.01, output_prefix=None, show=True,
                     show_labels=True, save_map_image=False, color_wall_by_wss=False,
                     point_radius=None):
    """Convenience workflow using the user's existing reader and cap helpers."""
    from surface_directions import reader
    mesh, wss = reader(str(input_filename), fieldname)
    cap_faces = None
    if pvsm_filename is not None:
        from surface_directions import cap_cuts_from_pvsm, cap_faces_from_cuts
        cuts = cap_cuts_from_pvsm(pvsm_filename, cap_tolerance, source=pvsm_source)
        cap_faces = cap_faces_from_cuts(mesh, cuts, allow_missing=True)
    else:
        warnings.warn('No cap mask supplied. Use this option only for an already wall-only mesh.', stacklevel=2)
    result = compute_fixed_points(mesh, wss, cap_faces=cap_faces)
    print('Fixed points:', len(result['positions']))
    print('Types:', result['diagnostics']['types'])
    print('Excluded cap polygons:', result['diagnostics']['cap_polygons'])
    print('Masked triangles:', result['diagnostics']['masked_triangles'])
    print('Analyzed triangles:', result['diagnostics']['analyzed_triangles'])
    for key in ('degenerate_triangles', 'normal_only_triangles', 'unresolved_triangles'):
        if result['diagnostics'][key]:
            print(key + ':', len(result['diagnostics'][key]), '(see NPZ diagnostics_json)')
    if output_prefix is None:
        path = Path(input_filename)
        output_prefix = path.with_name(path.stem + '_fixed_points')
    for path in save_fixed_points(result, output_prefix):
        print('Saved:', path)
    if show or save_map_image:
        show_fixed_points(mesh, result, cap_faces=cap_faces, point_radius=point_radius,
                          wss=wss if color_wall_by_wss else None, show_labels=show_labels,
                          screenshot_filename=str(output_prefix) + '_map.png' if save_map_image else None,
                          show=show)
    return result


def demo(*, show=True):
    """Synthetic saddle for checking the UI without a patient mesh or VMTK."""
    import vtk
    from vtkmodules.util import numpy_support as VN
    from wss_metrics import compute_wss_metrics

    side = 31
    x, y = np.meshgrid(np.linspace(-1, 1, side), np.linspace(-1, 1, side))
    points = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
    faces = []
    for row in range(side - 1):
        for col in range(side - 1):
            a = row * side + col
            faces.extend([3, a, a + 1, a + side + 1, 3, a, a + side + 1, a + side])
    fields = np.array([np.column_stack((points[:, 0] - shift, -points[:, 1], np.zeros(len(points))))
                       for shift in (-.16, 0., .16)])
    times = np.array([0., .1, .3])
    source = SimpleNamespace(
        mesh=(points, np.array(faces)), steps=np.array([10, 11, 13]), wss=fields,
        normals=np.tile([0., 0., 1.], (len(points), 1)),
        valid_points=np.ones(len(points), dtype=bool),
        cap_faces=np.zeros(len(faces) // 4, dtype=bool),
        source_point_ids=np.arange(len(points)), source_cell_ids=np.arange(len(faces) // 4),
        metadata={'wss_units': 'Pa', 'times_s': times.tolist()})
    line_points = vtk.vtkPoints()
    line_points.SetData(VN.numpy_to_vtk(np.array([[-1., 0., .1], [1., 0., .1]]), deep=True))
    lines = vtk.vtkCellArray()
    lines.InsertNextCell(2, [0, 1])
    centerline = vtk.vtkPolyData()
    centerline.SetPoints(line_points)
    centerline.SetLines(lines)
    metrics = compute_wss_metrics(source, times, centerline=centerline, inlet_point=[-1., 0., .1])
    fixed = compute_fixed_points_series(source, verbose=False)
    viewer = WSSViewer(fixed, metrics=metrics, times_s=times, show_lic=True,
                       title='WSS analysis | synthetic saddle', screenshot_scale=1)
    assert all('saddle' in r['types'] for r in fixed.results)
    viewer.set_mode('summary', render=False)
    assert not any(actor.GetVisibility() for actor in viewer.markers)
    np.testing.assert_array_equal(viewer._vectors(), metrics['summary']['mean_wss_vector'])
    viewer.set_mode('snapshot', render=False)
    assert viewer.selection['snapshot'] == 'angle_degrees'
    if show:
        try:
            viewer.initialize()
            viewer.interactor.Start()
        finally:
            viewer.close()
    return viewer

