"""3D assets (Gaussian splats and meshes) of one statue for the browser viewer.

Only the pipeline's main results are listed (see curated_files), so the browser never has to
hold more than it needs. Every URL points under outputs/: the /static/ route, or for 2DGS
surfels /api/viewer/surfel/, which streams the file with the third scale Spark requires.
A PLY is classified from its header alone: Gaussian properties (opacity + scale/SH) make it a
splat, a non-empty face element a mesh, anything else a point cloud.
"""
import json
import math

from pathlib import Path

from pipeline_tools.dataset_registry import CATALOG, scene_pairs
from pipeline_tools.model_names import read_model_names, model_display_name

METHODS = (('3dgs', '3DGS'), ('sugar', 'SuGaR'), ('2dgs', '2DGS'), ('radegs', 'RaDe-GS'))
EXPERIMENTS = (('baseline', 'outputs'), ('scaffold_anchor', 'outputs/ablations/scaffold_anchor'))
MAX_CAMERAS = 400
SURFEL_URL = '/api/viewer/surfel/'
# Thickness given to a flat 2DGS surfel: 1% of its smaller in-plane scale (log space).
SURFEL_THICKNESS = math.log(0.01)
PLY_TYPES = {'char': 'i1', 'int8': 'i1', 'uchar': 'u1', 'uint8': 'u1', 'short': 'i2', 'int16': 'i2',
             'ushort': 'u2', 'uint16': 'u2', 'int': 'i4', 'int32': 'i4', 'uint': 'u4', 'uint32': 'u4',
             'float': 'f4', 'float32': 'f4', 'double': 'f8', 'float64': 'f8'}


def ply_header(path):
    """Return {element: {'count': n, 'props': [...]}} or None when the file is not a PLY."""
    with Path(path).open('rb') as stream:
        head = stream.read(65536)
    end = head.find(b'end_header')
    if not head.startswith(b'ply') or end < 0:
        return None
    elements, current = {}, None
    for line in head[:end].decode('ascii', 'replace').splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[0] == 'element':
            current = parts[1]
            elements[current] = {'count': int(parts[2]), 'props': []}
        elif len(parts) >= 2 and parts[0] == 'property' and current:
            elements[current]['props'].append(parts[-1])
    return elements


def classify_ply(elements):
    vertex = elements.get('vertex', {'count': 0, 'props': []})
    props = set(vertex['props'])
    # Scaffold-GS anchors have opacity/scale but no SH colour: show them as points, not splats.
    anchor = 'f_anchor_feat_0' in props and 'f_dc_0' not in props
    if 'chunk' in elements or (not anchor and 'opacity' in props and props & {'scale_0', 'f_dc_0'}):
        return 'gaussian', vertex['count'], 0
    faces = elements.get('face', {}).get('count', 0)
    return ('mesh' if faces else 'points'), vertex['count'], faces


def is_surfel(elements):
    props = set(elements.get('vertex', {}).get('props', []))
    return {'scale_0', 'scale_1'} <= props and 'scale_2' not in props


def obj_material(path):
    """URL-relative MTL name referenced by an OBJ, when that file exists next to it."""
    with Path(path).open('r', encoding='utf-8', errors='replace') as stream:
        for index, line in enumerate(stream):
            if line.startswith('mtllib'):
                name = line[6:].strip()
                return name if name and (Path(path).parent / name).is_file() else None
            if index > 2000:
                return None
    return None


def first_file(*candidates):
    for path in candidates:
        if path and Path(path).is_file():
            return Path(path)
    return None


def first_glob(folder, pattern):
    return first_file(*sorted(Path(folder).glob(pattern)))


def sugar_manifest(output):
    try:
        data = json.loads((Path(output) / 'pipeline_result.json').read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}
    return {key: Path(output) / value for key, value in data.items() if isinstance(value, str)} \
        if isinstance(data, dict) else {}


def curated_files(output, key):
    """[(label, path, primary)] the viewer offers for one method, in display order, existing only.

    primary marks the result shown first when the statue is opened.
    """
    output = Path(output)
    gaussian_30k = output / 'point_cloud/iteration_30000/point_cloud.ply'
    if key == '3dgs':
        files = [('Gaussian 7.000 iterasi', output / 'point_cloud/iteration_7000/point_cloud.ply', False),
                 ('Gaussian 30.000 iterasi', gaussian_30k, True)]
    elif key == 'sugar':
        manifest = sugar_manifest(output)
        coarse = first_file(manifest.get('coarse_mesh')) or first_glob(output / 'mesh', 'sugarmesh_*.ply')
        refined = first_file(manifest.get('surface_mesh'), manifest.get('textured_mesh'),
                             output / 'surface/refined_surface.ply') or first_glob(output / 'textured_mesh', '*.obj')
        cropped = first_file(output / 'object_mesh/object.ply')
        files = [('Mesh awal (coarse)', coarse, False),
                 ('Mesh refined (sebelum crop)', refined, not cropped),
                 ('Mesh refined (sudah crop)', cropped, True),
                 ('Gaussian refined', first_glob(output / 'refined', 'refined_ply/**/*.ply'), False)]
    else:
        from pipeline_tools.external_methods import mesh_path
        files = [('Gaussian 30.000 iterasi', gaussian_30k, True),
                 ('Mesh', mesh_path(output, key), True)]
    return [(label, Path(path), primary) for label, path, primary in files if path and Path(path).is_file()]


def describe(path, root):
    """Asset dict for one file, or None when it is empty or unreadable."""
    try:
        size = path.stat().st_size
        if size == 0:
            return None
        suffix = path.suffix.lower()
        entry = {'url': '/static/' + path.relative_to(root).as_posix(), 'format': suffix[1:],
                 'size': size, 'count': None, 'faces': None, 'material': None}
        if suffix == '.ply':
            elements = ply_header(path)
            if elements is None:
                return None
            entry['kind'], entry['count'], entry['faces'] = classify_ply(elements)
            # 2DGS surfels store two scales: served through a route that adds a thin third one.
            entry['surfel'] = entry['kind'] == 'gaussian' and is_surfel(elements)
            if entry['surfel']:
                entry['url'] = SURFEL_URL + path.relative_to(root).as_posix()
        elif suffix == '.obj':
            entry['kind'], entry['material'] = 'mesh', obj_material(path)
        else:
            entry['kind'] = 'gaussian'
        return entry
    except (OSError, ValueError, UnicodeDecodeError):
        return None


def read_cameras(root, cls, mdl):
    """Training cameras (COLMAP world frame) and the scene's up direction, from cameras.json."""
    for base in ('outputs/3dgs', 'outputs/2dgs', 'outputs/radegs'):
        path = Path(root) / base / cls / mdl / 'cameras.json'
        try:
            raw = json.loads(path.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            continue
        cameras, up = [], [0.0, 0.0, 0.0]
        for item in raw if isinstance(raw, list) else []:
            try:
                rot = [[float(v) for v in row] for row in item['rotation']]
                camera = {'name': str(item.get('img_name', item.get('id', ''))),
                          'position': [float(v) for v in item['position']], 'rotation': rot,
                          'width': int(item['width']), 'height': int(item['height']),
                          'fy': float(item['fy'])}
            except (KeyError, TypeError, ValueError):
                continue
            # rotation is camera-to-world; COLMAP cameras look down +Z with +Y pointing down.
            for axis in range(3):
                up[axis] -= rot[axis][1]
            cameras.append(camera)
        if not cameras:
            continue
        length = math.sqrt(sum(v * v for v in up))
        cameras.sort(key=lambda camera: camera['name'])
        step = max(1, math.ceil(len(cameras) / MAX_CAMERAS))
        return {'cameras': cameras[::step],
                'up': [v / length for v in up] if length > 1e-6 else [0.0, -1.0, 0.0]}
    return {'cameras': [], 'up': [0.0, -1.0, 0.0]}


def viewer_assets(cls, mdl, root):
    scene_pairs(cls, mdl)
    root = Path(root).resolve()
    assets = []
    for experiment, base in EXPERIMENTS:
        for key, label in METHODS:
            output = root / base / key / cls / mdl
            if not output.is_dir():
                continue
            for name, path, primary in curated_files(output, key):
                entry = describe(path, root)
                if entry is None or entry['kind'] == 'points':
                    continue
                entry.update({'id': entry['url'], 'method': label, 'experiment': experiment, 'label': name,
                              'name': path.relative_to(output).as_posix(), 'primary': primary})
                assets.append(entry)
    names = read_model_names(root)
    return {'class_name': cls, 'model_id': mdl, 'display_name': model_display_name(cls, mdl, names),
            'assets': assets, **read_cameras(root, cls, mdl)}


def surfel_file(relative, root):
    """Resolve a surfel URL path, refusing anything outside outputs/ or that is not a 2DGS PLY."""
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if (root / 'outputs').resolve() not in path.parents or path.suffix.lower() != '.ply' or not path.is_file():
        raise FileNotFoundError(relative)
    elements = ply_header(path)
    if not elements or not is_surfel(elements):
        raise ValueError('Bukan file Gaussian 2DGS.')
    return path


def surfel_stream(path, chunk=65536):
    """(byte length, iterator of bytes) of a binary 2DGS PLY with an added float scale_2 per vertex.

    The file is streamed in chunks, so neither server nor browser holds two copies of it.
    """
    path = Path(path)
    with path.open('rb') as stream:
        head = stream.read(65536)
    end = head.find(b'end_header')
    if end < 0:
        raise ValueError('Header PLY tidak valid.')
    header_end = head.index(b'\n', end) + 1
    lines = head[:header_end].decode('ascii').rstrip('\n').split('\n')
    lines = [line.rstrip('\r') for line in lines]
    if 'format binary_little_endian 1.0' not in (line.strip() for line in lines):
        raise ValueError('PLY 2DGS harus binary little-endian.')
    fields, element, first, count, last_prop = [], None, None, 0, -1
    for index, line in enumerate(lines):
        parts = line.split()
        if parts[:1] == ['element']:
            element = parts[1]
            first = first or element
            if element == 'vertex':
                count = int(parts[2])
        elif parts[:1] == ['property'] and element == 'vertex':
            if parts[1] not in PLY_TYPES:
                raise ValueError(f'Tipe properti PLY tidak didukung: {line}')
            fields.append((parts[2], '<' + PLY_TYPES[parts[1]]))
            last_prop = index
    if first != 'vertex' or dict(fields).get('scale_0') != '<f4' or dict(fields).get('scale_1') != '<f4':
        raise ValueError('Struktur PLY 2DGS tidak dikenali.')
    lines.insert(last_prop + 1, 'property float scale_2')
    header = ('\n'.join(lines) + '\n').encode('ascii')
    import numpy as np
    dtype = np.dtype(fields)
    stride = dtype.itemsize
    size = path.stat().st_size
    trailing = max(0, size - header_end - count * stride)

    def chunks():
        yield header
        with path.open('rb') as stream:
            stream.seek(header_end)
            remaining = count
            while remaining:
                n = min(chunk, remaining)
                raw = stream.read(n * stride)
                if len(raw) != n * stride:
                    raise ValueError('File PLY 2DGS terpotong.')
                vertices = np.frombuffer(raw, dtype=dtype)
                scale = (np.minimum(vertices['scale_0'], vertices['scale_1']) + SURFEL_THICKNESS).astype('<f4')
                out = np.empty((n, stride + 4), dtype=np.uint8)
                out[:, :stride] = np.frombuffer(raw, dtype=np.uint8).reshape(n, stride)
                out[:, stride:] = scale.view(np.uint8).reshape(n, 4)
                yield out.tobytes()
                remaining -= n
            while True:
                rest = stream.read(1 << 20)
                if not rest:
                    break
                yield rest

    return len(header) + count * (stride + 4) + trailing, chunks()


def viewer_scenes(root):
    root = Path(root)
    names = read_model_names(root)
    scenes = []
    for cls, models in CATALOG.items():
        for mdl in models:
            methods = [label for key, label in METHODS if (root / 'outputs' / key / cls / mdl).is_dir()]
            scenes.append({'class_name': cls, 'model_id': mdl,
                           'display_name': model_display_name(cls, mdl, names), 'methods': methods})
    return scenes
