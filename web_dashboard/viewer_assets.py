"""3D assets (Gaussian splats, meshes, point clouds) of one statue for the browser viewer.

Only files under outputs/ are listed, so every URL is served by the existing /static/ route.
A PLY is classified from its header alone: Gaussian properties (opacity + scale/SH) make it a
splat, a non-empty face element a mesh, anything else a point cloud.
"""
import json
import math
import os
from pathlib import Path

from pipeline_tools.dataset_registry import CATALOG, scene_pairs
from pipeline_tools.model_names import read_model_names, model_display_name

METHODS = (('3dgs', '3DGS'), ('sugar', 'SuGaR'), ('2dgs', '2DGS'), ('radegs', 'RaDe-GS'))
EXPERIMENTS = (('baseline', 'outputs'), ('scaffold_anchor', 'outputs/ablations/scaffold_anchor'))
EXTENSIONS = {'.ply', '.obj', '.spz', '.splat', '.ksplat'}
SPLAT_EXTENSIONS = {'.spz', '.splat', '.ksplat'}
# Folders holding images, logs or checkpoints only; skipping them keeps the scan cheap.
SKIP_DIRS = {'renders', 'gt', 'images', 'logs', '__pycache__', 'evaluation', 'evaluation_coarse'}
MAX_DEPTH = 5
MAX_ASSETS = 300
MAX_CAMERAS = 400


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
    if 'chunk' in elements or ('opacity' in props and props & {'scale_0', 'f_dc_0'}):
        return 'gaussian', vertex['count'], 0
    faces = elements.get('face', {}).get('count', 0)
    return ('mesh' if faces else 'points'), vertex['count'], faces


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


def primary_files(output, key):
    """Paths the pipeline itself names as the final result of a method."""
    output = Path(output)
    if key in ('3dgs', '2dgs', 'radegs'):
        files = {output / 'point_cloud/iteration_30000/point_cloud.ply'}
        if key == '2dgs':
            files.add(output / 'train/ours_30000/fuse_post.ply')
        if key == 'radegs':
            files.add(output / 'recon_post.ply')
        return {path.resolve() for path in files}
    try:
        manifest = json.loads((output / 'pipeline_result.json').read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return set()
    files = {output / value for name, value in manifest.items()
             if isinstance(value, str) and name in ('surface_mesh', 'textured_mesh')}
    files |= set((output / 'textured_mesh').glob('*.obj'))
    files |= set((output / 'refined').glob('refined_ply/*.ply'))  # refined Gaussians (export_ply)
    return {path.resolve() for path in files}


def walk_assets(output):
    output = Path(output)
    base_depth = len(output.parts)
    for folder, dirs, files in os.walk(output):
        depth = len(Path(folder).parts) - base_depth
        dirs[:] = [] if depth >= MAX_DEPTH else sorted(d for d in dirs if d not in SKIP_DIRS)
        for name in sorted(files):
            if Path(name).suffix.lower() in EXTENSIONS:
                yield Path(folder) / name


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
            primary = primary_files(output, key)
            for path in walk_assets(output):
                entry = describe(path, root)
                if entry is None:
                    continue
                entry.update({'id': entry['url'], 'method': label, 'experiment': experiment,
                              'name': path.relative_to(output).as_posix(),
                              'primary': path.resolve() in primary})
                assets.append(entry)
    order = {label: index for index, (_, label) in enumerate(METHODS)}
    assets.sort(key=lambda a: (a['experiment'] != 'baseline', order[a['method']], not a['primary'], a['name']))
    names = read_model_names(root)
    return {'class_name': cls, 'model_id': mdl, 'display_name': model_display_name(cls, mdl, names),
            'assets': assets[:MAX_ASSETS], **read_cameras(root, cls, mdl)}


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
