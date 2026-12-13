"""Local dashboard and persistent, single-worker pipeline queue."""
import argparse
import csv
import io
import json
import mimetypes
import subprocess
import sys
from datetime import datetime
from email.utils import formatdate, parsedate_to_datetime
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import urlparse, unquote, parse_qs

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from pipeline_tools.dataset_registry import (CATALOG, VIDEO_EXTENSIONS, has_checkpoint,
    has_colmap_model, has_data, has_sugar_result, has_evaluation, media_files, scene_pairs)
from pipeline_tools.init_dataset_folders import initialize_workspace
from pipeline_tools.gpu_lock import gpu_lock
from web_dashboard.auth import Auth, session_cookie
from web_dashboard.job_queue import JobQueue
from web_dashboard.training_logs import archived_logs
from web_dashboard.model_cleanup import delete_model_data
from pipeline_tools.object_region import read_region, save_region, object_arguments
from pipeline_tools.object_mesh import object_status
from pipeline_tools.external_methods import METHODS as EXTERNAL_METHODS, trained, visual_metrics, output_base
from web_dashboard.metrics_export import build_excel
from web_dashboard.viewer_assets import viewer_assets, viewer_scenes, surfel_file, surfel_stream
from web_dashboard.geometry_status import stored_geometry_results, geometry_status
from pipeline_tools.scaffold_settings import scaffold_settings, scaffold_arguments
from pipeline_tools.run_settings import (resolution_settings, colmap_settings, colmap_arguments,
    sugar_settings, sugar_arguments, research_presets)
from pipeline_tools.colmap_capabilities import inspect_colmap
from pipeline_tools.model_names import read_model_names, model_display_name, save_model_name
from pipeline_tools.geometry_config import (read_geometry_scales, save_geometry_scales, positive_scale,
    geometry_model_path, geometry_source_ready, geometry_result_current, nonempty_file,
    read_geometry_settings, save_geometry_settings, geometry_options)


def get_project_status(root=PROJECT_ROOT):
    root = Path(root)
    names = read_model_names(root)
    scales = read_geometry_scales(root)
    geometry_settings = read_geometry_settings(root)
    result = {}
    stored_geometry = stored_geometry_results(root)
    for cls, mdl in scene_pairs():
        scene = root / "datasets" / cls / mdl
        dgs = root / "outputs" / "3dgs" / cls / mdl
        sugar = root / "outputs" / "sugar" / cls / mdl
        input_count = len(media_files(scene / "input"))
        image_count = len(media_files(scene / "images"))
        has_video = bool(media_files(scene / "raw_video", VIDEO_EXTENSIONS))
        dgs_done = has_checkpoint(dgs, 30000)
        sugar_done = has_sugar_result(sugar)
        evaluated = all(has_evaluation(out) for out in (dgs, sugar))
        external_status = {key: {'trained': trained(root / 'outputs' / key / cls / mdl),
            'evaluated': bool(visual_metrics(root / 'outputs' / key / cls / mdl))} for key in EXTERNAL_METHODS}
        all_trained = dgs_done and sugar_done and all(value['trained'] for value in external_status.values())
        all_evaluated = evaluated and all(value['evaluated'] for value in external_status.values())
        scale = scales.get(cls, {}).get(mdl)
        options = geometry_settings.get(cls, {}).get(mdl)
        region = {'mode': 'camera_focus_v1'}
        geometry_methods = {method: geometry_result_current(root, cls, mdl, method, scale, options)
                            for method in ('3DGS', 'SuGaR')}
        result.setdefault(cls, {})[mdl] = {
            "display_name": model_display_name(cls, mdl, names),
            "custom_name": names.get(cls, {}).get(mdl, ""),
            "input_count": input_count, "images_count": input_count or image_count,
            "undistorted_count": image_count, "has_video": has_video,
            "has_gt_lidar": nonempty_file(scene / "ground_truth/lidar.ply"),
            "geometry_scale_factor": scale,
            "geometry_settings": options,
            "geometry_resume_settings": options,
            "object_region": region,
            "object_meshes": {key: object_status(root / 'outputs' / key / cls / mdl, region)
                              for key in ('sugar',)},
            "geometry_sources": {method: geometry_source_ready(root, cls, mdl, method)
                                 for method in ('3DGS', 'SuGaR', '2DGS', 'RaDe-GS')},
            "geometry_sources_by_experiment": {experiment: {
                method: geometry_source_ready(root, cls, mdl, method, experiment)
                for method in ('3DGS', 'SuGaR', '2DGS', 'RaDe-GS')}
                for experiment in ('baseline', 'scaffold_anchor')},
            "geometry_methods_by_experiment": {experiment: {
                method: geometry_result_current(root, cls, mdl, method, scale, options, experiment)
                for method in ('3DGS', 'SuGaR', '2DGS', 'RaDe-GS')}
                for experiment in ('baseline', 'scaffold_anchor')},
            "geometry_resume_by_experiment": {experiment: {str(icp).lower(): {
                method: geometry_result_current(root, cls, mdl, method, scale, options, experiment, apply_icp=icp)
                for method in ('3DGS', 'SuGaR', '2DGS', 'RaDe-GS')} for icp in (True, False)}
                for experiment in ('baseline', 'scaffold_anchor')},
            "geometry_results_by_experiment": {experiment: geometry_status(
                root, cls, mdl, scale, options, experiment, stored_geometry)
                for experiment in ('baseline', 'scaffold_anchor')},
            "geometry_methods": geometry_methods, "geometry_evaluated": all(geometry_methods.values()),
            "colmap_done": has_colmap_model(scene), "3dgs_7k": has_checkpoint(dgs, 7000),
            "3dgs_30k": dgs_done, "sugar_mesh": any((sugar / "mesh").glob("*.ply")),
            "sugar_obj": sugar_done, "evaluated": all_evaluated,
            "external_methods": external_status,
            "ablations": {key: {'trained': (has_checkpoint(output_base(root, 'scaffold_anchor') / key / cls / mdl, 30000)
                                            if key == '3dgs' else has_sugar_result(output_base(root, 'scaffold_anchor') / key / cls / mdl)),
                'evaluated': has_evaluation(output_base(root, 'scaffold_anchor') / key / cls / mdl)}
                for key in ('3dgs', 'sugar')},
            "external_ablations": {key: {'trained': trained(output_base(root, 'scaffold_anchor') / key / cls / mdl),
                'evaluated': bool(visual_metrics(output_base(root, 'scaffold_anchor') / key / cls / mdl))}
                for key in EXTERNAL_METHODS},
            "input_path": f"datasets/{cls}/{mdl}/input/",
            "output_path": f"outputs/{{3dgs,sugar,2dgs,radegs}}/{cls}/{mdl}/",
            "overall_status": "Completed" if all_trained and all_evaluated else
                              "Trained" if all_trained else
                              "Ready" if input_count or image_count or has_video else "No Data"}
    return result


def get_metrics_table(root=PROJECT_ROOT):
    path = Path(root) / "outputs/logs/evaluation_reports/summary_comparison.csv"
    names = read_model_names(root)
    rows = []
    if path.is_file():
        with path.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
    # Imported native outputs are visible even before a local evaluation is queued.
    for cls, mdl in scene_pairs():
        for key, (label, _) in EXTERNAL_METHODS.items():
            for experiment in ('baseline', 'scaffold_anchor'):
                output = output_base(root, experiment) / key / cls / mdl
                values = visual_metrics(output)
                if values and trained(output):
                    rows.append({'Kelas': cls, 'Model ID': mdl,
                        'Metode': label + ('_scaffold_anchor' if experiment == 'scaffold_anchor' else ''), 'Status': 'COMPLETED',
                        'Timestamp': datetime.fromtimestamp((output / 'results.json').stat().st_mtime).strftime('%Y-%m-%d %H:%M:%S'),
                        'PSNR (dB)': values['PSNR'], 'SSIM': values['SSIM'], 'LPIPS': values['LPIPS']})
    for row in rows:
        row['Nama Model'] = model_display_name(row.get('Kelas', ''), row.get('Model ID', ''), names)
    return rows


def get_preview_images(cls, mdl, root=PROJECT_ROOT):
    scene_pairs(cls, mdl)
    items = []
    for method in ("3dgs", "sugar", "sugar_coarse", "2dgs", "radegs"):
        folder = Path(root) / 'outputs' / ('sugar' if method == 'sugar_coarse' else method) / cls / mdl
        folder = folder / ('test/ours_30000/renders' if method in EXTERNAL_METHODS else
                           'evaluation_coarse/renders' if method == 'sugar_coarse' else 'evaluation/renders')
        for index, path in enumerate(media_files(folder)[:3]):
            items.append({"src": "/static/" + path.relative_to(root).as_posix(),
                          "label": f"{method} test view #{index + 1}", "type": method})
    # SuGaR optimization runs live in their own folders; newest run first.
    quality = Path(root) / 'outputs/quality/sugar' / cls / mdl
    runs = [path for path in quality.glob('*/evaluation/renders') if media_files(path)] if quality.is_dir() else []
    for folder in sorted(runs, key=lambda path: path.stat().st_mtime, reverse=True)[:2]:
        for index, path in enumerate(media_files(folder)[:3]):
            items.append({"src": "/static/" + path.relative_to(root).as_posix(),
                          "label": f"sugar optimasi {folder.parent.parent.name} test view #{index + 1}",
                          "type": "sugar_quality"})
    return {"images": items}


def build_command(job, root=PROJECT_ROOT):
    root = Path(root)
    cls, mdl, action = job["class_name"], job["model_id"], job["action"]
    scene_pairs(cls, mdl)
    scene = root / "datasets" / cls / mdl
    common = ["--statue_class", cls, "--model_id", mdl]
    if action == 'evaluate' and job.get('evaluation_methods'):
        payload = {key: job[key] for key in ('action', 'class_name', 'model_id',
            'evaluation_methods', 'experiment', 'geometry_options', 'scale_factor', 'apply_icp') if key in job}
        return [sys.executable, '-u', str(root / 'pipeline_tools/evaluate_geometry_model.py'),
                '--job_json', json.dumps(payload)]
    if job.get('experiment') == 'scaffold_anchor' and action in ('3dgs', 'sugar', '2dgs', 'radegs'):
        return [sys.executable, '-u', str(root / 'pipeline_tools/train_scaffold_method.py'),
                '--job_json', json.dumps(job)]
    gpu = ["--gpu", str(job.get("gpu", 0))]
    settings = resolution_settings(job)
    image_args = ['--image_downscale', str(settings['image_downscale']),
                  '--image_max_size', str(settings['image_max_size'])]
    external_method = action if action in EXTERNAL_METHODS else {
        '2DGS': '2dgs', 'RaDe-GS': 'radegs'}.get(job.get('evaluation_method')) if action == 'evaluate_visual' else None
    if external_method:
        args = [sys.executable, '-u', str(root / 'pipeline_tools/run_external_method.py'),
                '--method', external_method, *common, *gpu, '--python', job.get('external_python') or sys.executable,
                '--resolution', str(job.get('external_resolution', 1)),
                '--radegs_profile', job.get('radegs_profile', 'legacy'),
                '--visual_protocol', job.get('visual_protocol', 'legacy'), *image_args]
        if action == 'evaluate_visual':
            args.append('--evaluate_only')
        if external_method == 'radegs':
            args.extend(['--mesh_backend', job.get('radegs_mesh_backend', 'scalable')])
        if job.get('resume', True) is False:
            args.append('--no_resume')
        return args
    if action == "full_pipeline":
        script = "batch_run_all.py"
        args = ["--class_name", cls, "--model_id", mdl, *gpu,
                *sugar_arguments(job), '--sugar_mesh_export', job.get('sugar_mesh_export', 'obj'),
                *object_arguments(job.get('object_region'))]
        if job.get('sugar_diagnostics', False):
            args.append('--sugar_diagnostics')
        if job.get('include_external', False):
            args.extend(['--include_external', '--python_2dgs', job.get('python_2dgs') or sys.executable,
                         '--python_radegs', job.get('python_radegs') or sys.executable,
                         '--external_resolution', str(job.get('external_resolution', 1)),
                         '--radegs_profile', job.get('radegs_profile', 'legacy'),
                         '--radegs_mesh_backend', job.get('radegs_mesh_backend', 'scalable'),
                         '--visual_protocol', job.get('visual_protocol', 'legacy')])
        if not job.get("resume", True):
            args.append("--no_resume")
        if job.get('pipeline_start') == 'existing_colmap':
            args.append('--skip_colmap')
        if job.get('skip_sugar', False):
            args.append('--skip_sugar')
        if job.get('experiment', 'baseline') == 'scaffold_anchor':
            args.extend(['--experiment', 'scaffold_anchor', '--scaffold_repo', job['scaffold_repo'],
                         '--scaffold_python', job.get('scaffold_python') or sys.executable,
                         '--scaffold_iterations', str(job.get('scaffold_iterations', 30000)),
                         '--scaffold_resolution', str(job.get('scaffold_resolution', 1))])
            args.extend(scaffold_arguments(job))
    elif action == "extract_frames":
        videos = media_files(scene / "raw_video", VIDEO_EXTENSIONS)
        if not videos:
            raise ValueError("Tidak ada video pada raw_video/.")
        if media_files(scene / "input"):
            raise ValueError("input/ sudah berisi foto. Gunakan folder kosong untuk ekstraksi agar foto tidak tertimpa.")
        script, args = "01_extract_frames.py", ["-v", str(videos[0]), "-o", str(scene / "input"), *common]
    elif action == "colmap":
        script, args = "02_run_colmap.py", ["-s", str(scene), *common, *gpu]
    elif action == "3dgs":
        script, args = "03_train_3dgs.py", ["-s", str(scene), *common, *gpu]
    elif action == "sugar":
        script, args = "04_train_sugar.py", ["-s", str(scene), "-c",
            str(root / "outputs/3dgs" / cls / mdl), *common, *gpu,
            *sugar_arguments(job), '--mesh_export', job.get('sugar_mesh_export', 'obj'),
            *object_arguments(job.get('object_region'))]
    elif action == 'sugar_quality':
        from pipeline_tools.optimize_sugar import job_settings, output_name
        quality = job_settings(job.get('sugar_quality'))
        output = root / 'outputs/quality/sugar' / cls / mdl / output_name(quality)
        # Resolution, split and regularization are inherited from the baseline run, never from the form.
        return [sys.executable, '-u', str(root / 'pipeline_tools/optimize_sugar.py'), *common, *gpu,
                '--gaussians_per_triangle', str(quality['gaussians_per_triangle']),
                '--refinement_iterations', str(quality['refinement_iterations']),
                '--foreground_triangles', str(quality['foreground_triangles']),
                '--background_triangles', str(quality['background_triangles']),
                '--poisson_depth', str(quality['poisson_depth']),
                '--statue_focus' if quality['statue_focus'] else '--no-statue_focus',
                '--statue_poisson_depth', str(quality['statue_poisson_depth']), '--output_dir', str(output)]
    elif action == "evaluate_visual":
        script, args = "06_evaluate_rendering.py", [*common, *gpu, "--method", job["evaluation_method"]]
    elif action == "evaluate":
        method = job["evaluation_method"]
        model = geometry_model_path(root, cls, mdl, method, job.get("experiment", "baseline"))
        script, args = "05_evaluate_comparison.py", [*common, "--method", method, "-p", str(model),
            "-g", str(scene / "ground_truth/lidar.ply"), "--experiment", job.get("experiment", "baseline")]
        options = job.get('geometry_options')
        if options:
            args.extend(['--lidar_unit', options['lidar_unit']])
        if options and options['alignment_mode'] == 'automatic':
            args.append('--auto_align')
            if options.get('allow_weak_alignment'):
                args.append('--allow_weak_alignment')
        else:
            args.extend(['--scale_factor', str(job['scale_factor'])])
        if job.get('apply_icp', True) is False:
            args.append('--no_icp')
    else:
        raise ValueError("Tahap pipeline tidak dikenal.")
    if action in {'full_pipeline', 'colmap'}:
        args.extend(['--colmap_max_image_size', str(settings['colmap_max_image_size'])])
        args.extend(colmap_arguments(job))
    if action in {'full_pipeline', '3dgs', 'sugar', 'evaluate_visual'}:
        args.extend(image_args)
    if action in {'3dgs', 'sugar'} and job.get('resume', True) is False:
        args.append('--no_resume')
    return [sys.executable, "-u", str(root / "pipeline_tools" / script), *args]


def prepare_jobs(data, root=PROJECT_ROOT):
    if not isinstance(data, dict):
        raise ValueError("Body harus berupa objek JSON.")
    action = data.get("action", "full_pipeline")
    experiment = data.get('experiment', 'baseline')
    if experiment not in ('baseline', 'scaffold_anchor'):
        raise ValueError('Eksperimen harus baseline atau scaffold_anchor.')
    scaffold = {}
    if experiment == 'scaffold_anchor' and action != 'evaluate':
        if action not in ('full_pipeline', '3dgs', 'sugar', '2dgs', 'radegs'):
            raise ValueError('Eksperimen Scaffold hanya tersedia untuk training dan evaluasi geometri.')
        repo = data.get('scaffold_repo')
        if not isinstance(repo, str) or not repo.strip() or not (Path(repo) / 'train.py').is_file():
            raise ValueError('Isi lokasi repository Scaffold-GS pada komputer training (harus memuat train.py).')
        python = data.get('scaffold_python') or sys.executable
        if not isinstance(python, str):
            raise ValueError('Python Scaffold harus berupa path executable.')
        iterations = data.get('scaffold_iterations', 30000)
        resolution = data.get('scaffold_resolution', 1)
        if isinstance(iterations, bool) or not isinstance(iterations, int) or iterations < 1:
            raise ValueError('Iterasi Scaffold harus bilangan bulat positif.')
        if isinstance(resolution, bool) or resolution not in (1, 2, 4, 8):
            raise ValueError('Downscale Scaffold harus 1, 2, 4, atau 8.')
        scaffold = dict(scaffold_repo=str(Path(repo).resolve()), scaffold_python=python,
                        scaffold_iterations=iterations, scaffold_resolution=resolution, **scaffold_settings(data))
    if action not in {"full_pipeline", "extract_frames", "colmap", "3dgs", "sugar", "sugar_quality", "2dgs", "radegs", "evaluate", "evaluate_visual"}:
        raise ValueError("Tahap pipeline tidak dikenal.")
    quality = None
    if action == 'sugar_quality':
        from pipeline_tools.optimize_sugar import job_settings
        quality = job_settings(data.get('sugar_quality'))
    pipeline_start = data.get('pipeline_start', 'auto')
    if not isinstance(pipeline_start, str) or pipeline_start not in ('auto', 'existing_colmap'):
        raise ValueError('Awal pipeline harus auto atau existing_colmap.')
    if pipeline_start != 'auto' and action != 'full_pipeline':
        raise ValueError('Awal pipeline hanya berlaku untuk Pipeline lengkap.')
    skip_sugar = data.get('skip_sugar', False)
    if not isinstance(skip_sugar, bool) or (skip_sugar and action != 'full_pipeline'):
        raise ValueError('Lewati SuGaR hanya berlaku untuk Pipeline lengkap dan harus boolean.')
    cls, mdl = data.get("class_name", ""), data.get("model_id", "")
    if not isinstance(cls, str) or not isinstance(mdl, str):
        raise ValueError("Kelas dan model harus berupa teks.")
    if action not in {"full_pipeline", "3dgs", "sugar", "2dgs", "radegs", "evaluate_visual", "evaluate"} and (not cls or not mdl):
        raise ValueError("Pilih satu kelas dan satu model untuk tahap ini.")
    pairs = scene_pairs(cls, mdl)
    settings = {**resolution_settings(data), **colmap_settings(data), **sugar_settings(data)}
    mesh_export = data.get('sugar_mesh_export', 'obj')
    diagnostics = data.get('sugar_diagnostics', False)
    if mesh_export not in ('obj', 'surface') or not isinstance(diagnostics, bool):
        raise ValueError('Pilihan ekspor/diagnostik SuGaR tidak valid.')
    references = research_presets()
    selected_sugar = sugar_settings(data)
    source_preset = next((key for key, preset in references['presets'].items()
                          if preset['values'] == selected_sugar), 'custom')
    try:
        raw_gpu = data.get('gpu', 0)
        if isinstance(raw_gpu, bool) or not isinstance(raw_gpu, (str, int)):
            raise ValueError('GPU harus berupa bilangan bulat.')
        gpu = int(raw_gpu)
        vertices = settings['vertices']
    except (TypeError, ValueError):
        raise ValueError("GPU dan target mesh harus berupa bilangan bulat.")
    if gpu < 0 or vertices < 1000 or vertices > 2000000:
        raise ValueError("GPU harus >= 0; target mesh antara 1000 dan 2000000.")
    refinement = settings['refinement_time']
    if refinement not in {"short", "medium", "long"}:
        raise ValueError("Refinement harus short, medium, atau long.")
    method = data.get("evaluation_method", "SuGaR")
    allowed_methods = {'3DGS', 'SuGaR', '2DGS', 'RaDe-GS', 'both'} if action in {'evaluate_visual', 'evaluate'} else {'3DGS', 'SuGaR'}
    if not isinstance(method, str) or method not in allowed_methods:
        raise ValueError("Metode evaluasi harus 3DGS, SuGaR, atau keduanya untuk evaluasi.")
    methods = ('3DGS', 'SuGaR') if method == 'both' else (method,)
    if action == 'evaluate' and 'evaluation_methods' in data:
        selected = data['evaluation_methods']
        if (not isinstance(selected, list) or not selected
                or any(not isinstance(item, str) or item not in {'3DGS', 'SuGaR', '2DGS', 'RaDe-GS'}
                       for item in selected)):
            raise ValueError('Pilih setidaknya satu metode geometri yang valid.')
        methods = tuple(dict.fromkeys(selected))
    external_python = data.get('external_python') or sys.executable
    external_resolution = data.get('external_resolution', -1)
    radegs_profile = data.get('radegs_profile', 'yaml')
    if radegs_profile not in ('yaml', 'legacy'):
        raise ValueError('Profil RaDe-GS harus yaml atau legacy.')
    radegs_mesh_backend = data.get('radegs_mesh_backend', 'scalable')
    if radegs_mesh_backend not in ('native', 'scalable'):
        raise ValueError('Backend mesh RaDe-GS harus native atau scalable.')
    include_external = data.get('include_external', True)
    if not isinstance(include_external, bool):
        raise ValueError('Pilihan pipeline empat metode harus boolean.')
    python_2dgs = data.get('python_2dgs') or sys.executable
    python_radegs = data.get('python_radegs') or sys.executable
    for value in (python_2dgs, python_radegs):
        if not isinstance(value, str) or '\x00' in value:
            raise ValueError('Python metode harus berupa path executable.')
    if not isinstance(external_python, str) or '\x00' in external_python:
        raise ValueError('Python metode harus berupa path executable.')
    if type(external_resolution) is not int or external_resolution not in (-1, 1, 2, 4, 8):
        raise ValueError('Resolusi metode harus -1 (otomatis), 1, 2, 4, atau 8.')
    external_key = action if action in EXTERNAL_METHODS else {'2DGS': '2dgs', 'RaDe-GS': 'radegs'}.get(method)
    if external_key and action != 'evaluate':
        if not Path(external_python).is_file():
            raise ValueError('Isi path lengkap Python environment metode pada server.')
        if not (Path(root) / 'external' / EXTERNAL_METHODS[external_key][1] / 'train.py').is_file():
            raise ValueError('Clone repository metode ke external/ terlebih dahulu.')
    apply_icp = data.get('apply_icp', True)
    if not isinstance(apply_icp, bool):
        raise ValueError('Pilihan ICP harus berupa boolean.')
    require_geometry_settings = data.get('geometry_settings_required', False)
    if not isinstance(require_geometry_settings, bool):
        raise ValueError('Pilihan pengaturan geometri wajib harus berupa boolean.')
    explicit_scale, scales, geometry_settings = None, {}, {}
    if action == "evaluate":
        if 'scale_factor' in data:
            if len(pairs) != 1:
                raise ValueError('Evaluasi semua model harus memakai skala kalibrasi per model, bukan satu skala bersama.')
            explicit_scale = positive_scale(data['scale_factor'])
        scales = read_geometry_scales(root)
        if require_geometry_settings:
            scales = {}
        geometry_settings = read_geometry_settings(root)
        if 'geometry_options' in data:
            selected_options = geometry_options(data['geometry_options'])
            geometry_settings = {cls: {mdl: selected_options for c, mdl in pairs if c == cls}
                                 for cls, _ in pairs}
    jobs, skipped = [], []
    # Bulk 3DGS/SuGaR skips unprepared models; a single model keeps its direct job.
    bulk = not (cls and mdl)
    for cls, mdl in pairs:
        if (bulk or experiment == 'scaffold_anchor') and action in ('3dgs', 'sugar') and not has_colmap_model(Path(root) / 'datasets' / cls / mdl):
            skipped.append(f'{cls}/{mdl}: jalankan COLMAP terlebih dahulu')
            continue
        if bulk and action == 'sugar' and experiment == 'baseline' and not has_checkpoint(Path(root) / 'outputs/3dgs' / cls / mdl, 7000):
            skipped.append(f'{cls}/{mdl}: checkpoint 3DGS 7k diperlukan')
            continue
        if action in EXTERNAL_METHODS and not has_colmap_model(Path(root) / 'datasets' / cls / mdl):
            skipped.append(f'{cls}/{mdl}: jalankan COLMAP terlebih dahulu')
            continue
        if action == "full_pipeline" and not has_data(Path(root) / "datasets" / cls / mdl):
            skipped.append(f"{cls}/{mdl}")
            continue
        if action == 'full_pipeline' and pipeline_start == 'existing_colmap' and not has_colmap_model(Path(root) / 'datasets' / cls / mdl):
            skipped.append(f'{cls}/{mdl}: images/ hasil undistorsi dan sparse/0 COLMAP belum lengkap')
            continue
        # Scaffold reuse must compare the anchor configuration inside prepare().
        if action == 'full_pipeline' and experiment == 'baseline' and data.get('resume', True) is True:
            from pipeline_tools.batch_run_all import pipeline_complete
            if pipeline_complete(root, cls, mdl, settings['image_downscale'], settings['image_max_size'],
                                 sugar_settings(data), mesh_export, skip_sugar=skip_sugar,
                                 include_external=include_external, experiment=experiment):
                skipped.append(f'{cls}/{mdl}: sudah selesai dengan pengaturan yang sama')
                continue
        scale = explicit_scale if explicit_scale is not None else scales.get(cls, {}).get(mdl)
        options = None if explicit_scale is not None else geometry_settings.get(cls, {}).get(mdl)
        if options and options['alignment_mode'] == 'manual':
            scale = options['scale_factor']
        if options and options['alignment_mode'] == 'automatic' and not apply_icp:
            raise ValueError('Penyelarasan otomatis tidak dapat digabungkan dengan --no_icp.')
        for current_method in methods:
            reason = ''
            if action == 'sugar_quality' and not (
                    has_checkpoint(Path(root) / 'outputs/3dgs' / cls / mdl, 7000)
                    and has_sugar_result(Path(root) / 'outputs/sugar' / cls / mdl)):
                reason = 'hasil SuGaR baseline (coarse) dan checkpoint 3DGS 7k diperlukan'
            if action == 'evaluate':
                if not nonempty_file(Path(root) / 'datasets' / cls / mdl / 'ground_truth/lidar.ply'):
                    reason = 'ground_truth/lidar.ply belum tersedia'
                elif scale is None and options is None:
                    reason = 'pilih satuan LiDAR dan penyelarasan otomatis, atau isi kalibrasi manual'
                elif not geometry_source_ready(root, cls, mdl, current_method, experiment):
                    reason = f'hasil rekonstruksi {current_method} belum tersedia'
                elif geometry_result_current(root, cls, mdl, current_method, scale, options,
                                             experiment, apply_icp=apply_icp):
                    reason = f'evaluasi geometri {current_method} sudah selesai dan masih sesuai; dilewati'
            elif action == 'evaluate_visual':
                baseline = Path(root) / 'outputs/3dgs' / cls / mdl
                ready = (has_checkpoint(baseline, 30000) if current_method == '3DGS' else
                         has_checkpoint(baseline, 7000) and has_sugar_result(Path(root) / 'outputs/sugar' / cls / mdl))
                if current_method in ('2DGS', 'RaDe-GS'):
                    ready = trained(Path(root) / 'outputs' / current_method.replace('-', '').lower() / cls / mdl)
                if not ready:
                    reason = f'checkpoint evaluasi {current_method} belum lengkap'
            if reason:
                skipped.append(f'{cls}/{mdl} ({current_method}): {reason}')
                continue
            jobs.append(dict(action=action, class_name=cls, model_id=mdl, gpu=gpu,
                             include_external=include_external, python_2dgs=python_2dgs, python_radegs=python_radegs,
                             external_python=external_python, external_resolution=external_resolution,
                             radegs_profile=radegs_profile, visual_protocol='shared',
                             radegs_mesh_backend=radegs_mesh_backend,
                             sugar_mesh_export=mesh_export, sugar_diagnostics=diagnostics,
                             **({'sugar_quality': quality} if quality else {}),
                             object_region={'mode': 'camera_focus_v1'},
                             experiment=experiment, **scaffold,
                             pipeline_start=pipeline_start, skip_sugar=skip_sugar,
                             resume=data.get("resume", True) is True,
                             evaluation_method=current_method, scale_factor=scale, apply_icp=apply_icp,
                             geometry_options=options,
                             sugar_configuration_source=source_preset,
                             upstream_reference=references['source'], **settings))
    group_geometry = data.get('group_geometry', False)
    if not isinstance(group_geometry, bool):
        raise ValueError('Pilihan kelompok evaluasi geometri harus boolean.')
    if action == 'evaluate' and group_geometry:
        grouped = {}
        for job in jobs:
            key = (job['class_name'], job['model_id'], job['experiment'])
            if key not in grouped:
                grouped[key] = dict(job, evaluation_methods=[])
            grouped[key]['evaluation_methods'].append(job['evaluation_method'])
        for job in grouped.values():
            job['evaluation_methods'] = [method for method in ('3DGS', 'SuGaR', '2DGS', 'RaDe-GS')
                                         if method in job['evaluation_methods']]
            job['evaluation_method'] = ', '.join(job['evaluation_methods'])
        jobs = list(grouped.values())
    return jobs, skipped


class DashboardHandler(BaseHTTPRequestHandler):
    @property
    def root(self):
        return getattr(self.server, 'project_root', PROJECT_ROOT)

    @property
    def queue(self):
        return self.server.job_queue

    def authenticated(self):
        # A server without an explicit auth attribute refuses changes (fail closed).
        # Tests opt out with server.auth = None.
        auth = getattr(self.server, 'auth', False)
        return auth is None or bool(auth and auth.valid(self.headers.get('Cookie')))

    def handle_auth(self, path, data):
        auth = getattr(self.server, 'auth', None)
        if auth is None:
            self.send_json({'error': 'Login tidak aktif pada server ini.'}, 404)
            return
        secure = self.headers.get('X-Forwarded-Proto', '').lower() == 'https'
        if path == '/api/logout':
            auth.logout(self.headers.get('Cookie'))
            self.send_json({'authenticated': False}, headers={'Set-Cookie': session_cookie('', secure)})
            return
        token = auth.login(data.get('username'), data.get('password'))
        if token is None:
            self.send_json({'error': 'Username atau password salah.'}, 401)
        else:
            self.send_json({'authenticated': True}, headers={'Set-Cookie': session_cookie(token, secure)})

    def do_GET(self):
        path = unquote(urlparse(self.path).path)
        try:
            if not self.authenticated():
                if path in ("/", "/index.html", "/viewer", "/viewer.html"):
                    # Login form in place: after login the page reloads where the user wanted to go.
                    self.send_file(self.root / "web_dashboard/login.html", "text/html; charset=utf-8")
                else:
                    self.send_json({'error': 'Login diperlukan.'}, 401)
            elif path in ("/", "/index.html"):
                self.send_file(self.root / "web_dashboard/index.html", "text/html; charset=utf-8")
            elif path == "/dashboard.js":
                self.send_file(self.root / "web_dashboard/dashboard.js", "text/javascript; charset=utf-8")
            elif path in ("/viewer", "/viewer.html"):
                self.send_file(self.root / "web_dashboard/viewer.html", "text/html; charset=utf-8")
            elif path == "/viewer.js":
                self.send_file(self.root / "web_dashboard/viewer.js", "text/javascript; charset=utf-8")
            elif path.startswith("/vendor/"):
                vendor = (self.root / "web_dashboard/vendor").resolve()
                file = (vendor / path[len("/vendor/"):]).resolve()
                if vendor not in file.parents:
                    self.send_error(403)
                else:
                    # Windows may map .js to text/plain, which browsers refuse for ES modules.
                    self.send_file(file, "text/javascript; charset=utf-8" if file.suffix == ".js" else None)
            elif path == "/api/viewer/scenes":
                self.send_json(viewer_scenes(self.root))
            elif path.startswith("/api/viewer/surfel/"):
                try:
                    file = surfel_file(path[len("/api/viewer/surfel/"):], self.root)
                except FileNotFoundError:
                    self.send_error(404)
                else:
                    self.send_surfel(file)
            elif path.startswith("/api/viewer/assets/"):
                parts = path.strip("/").split("/")
                if len(parts) != 5:
                    raise ValueError("Format aset viewer tidak valid.")
                self.send_json(viewer_assets(parts[3], parts[4], self.root))
            elif path == "/api/catalog":
                self.send_json({"classes": CATALOG, "total_models": len(scene_pairs())})
            elif path == "/api/status":
                self.send_json(get_project_status(self.root))
            elif path == '/api/colmap':
                self.send_json(inspect_colmap())
            elif path == '/api/presets':
                self.send_json(research_presets())
            elif path == "/api/metrics":
                self.send_json(get_metrics_table(self.root))
            elif path == '/api/training-logs':
                query = parse_qs(urlparse(self.path).query)
                self.send_json(archived_logs(self.root,
                    query.get('class', [''])[0], query.get('model', [''])[0],
                    query.get('method', [''])[0], query.get('session', [''])[0]))
            elif path == "/api/metrics.csv":
                self.send_metrics_csv()
            elif path == "/api/metrics.xlsx":
                names = read_model_names(self.root)
                payload = build_excel(get_metrics_table(self.root), self.root,
                                      [(cls, mdl, model_display_name(cls, mdl, names)) for cls, mdl in scene_pairs()])
                self.send_response(200)
                self.send_header('Content-Type', 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet')
                self.send_header('Content-Disposition', 'attachment; filename="evaluasi_baseline_dan_ablasi.xlsx"')
                self.send_header('Content-Length', str(len(payload)))
                self.send_header('Cache-Control', 'no-cache')
                self.end_headers()
                self.wfile.write(payload)
            elif path in ("/api/logs", "/api/queue"):
                self.send_json(self.queue.snapshot())
            elif path.startswith('/api/jobs/') and path.endswith('/logs'):
                parts = path.strip('/').split('/')
                if len(parts) != 4:
                    raise ValueError('Format ID pekerjaan tidak valid.')
                self.send_json(self.queue.job_logs(parts[2]))
            elif path.startswith("/api/previews/"):
                parts = path.strip("/").split("/")
                if len(parts) != 4:
                    raise ValueError("Format preview tidak valid.")
                self.send_json(get_preview_images(parts[2], parts[3], self.root))
            elif path.startswith("/static/"):
                file = (self.root / path[len("/static/"):]).resolve()
                output = (self.root / "outputs").resolve()
                if output not in file.parents:
                    self.send_error(403)
                else:
                    self.send_file(file)
            else:
                self.send_error(404)
        except ValueError as exc:
            self.send_json({"error": str(exc)}, 400)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            self.close_connection = True
        except OSError:
            self.send_json({"error": "File dashboard tidak dapat dibaca. Periksa izin dan ruang penyimpanan server."}, 500)

    def do_POST(self):
        path = urlparse(self.path).path
        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 <= length <= 65536:
                raise ValueError("Body terlalu besar.")
            data = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
            if not isinstance(data, dict):
                raise ValueError("Body harus berupa objek JSON.")
            if path in ('/api/login', '/api/logout'):
                self.handle_auth(path, data)
            elif not self.authenticated():
                self.send_json({'error': 'Login diperlukan untuk melakukan aksi ini.'}, 401)
            elif path == '/api/model/delete':
                self.send_json(delete_model_data(self.queue, data))
            elif path == '/api/object-region':
                cls, mdl = data.get('class_name'), data.get('model_id')
                if not isinstance(cls, str) or not isinstance(mdl, str) or not cls or not mdl:
                    raise ValueError('Pilih satu patung untuk batas objek.')
                scene_pairs(cls, mdl)
                self.send_json({'object_region': save_region(self.root / 'datasets' / cls / mdl, data.get('region'))})
            elif path == '/api/geometry-scales':
                self.send_json({'scales': save_geometry_scales(data.get('scales'), self.root)})
            elif path == '/api/geometry-settings':
                self.send_json({'settings': save_geometry_settings(data.get('settings'), self.root)})
            elif path == "/api/model-name":
                result = save_model_name(data.get('class_name'), data.get('model_id'),
                                         data.get('display_name'), self.root)
                self.send_json(result)
            elif path == "/api/run":
                jobs, skipped = prepare_jobs(data, self.root)
                finished = [reason for reason in skipped if reason.endswith('sudah selesai dengan pengaturan yang sama')]
                if not jobs and data.get('action', 'full_pipeline') == 'full_pipeline' and not finished:
                    if data.get('pipeline_start') == 'existing_colmap':
                        raise ValueError('Belum ada target dengan hasil COLMAP lengkap. Siapkan images/ dan sparse/0 pada model yang dipilih.')
                    raise ValueError("Belum ada foto/video pada dataset yang dipilih. Isi input/ atau raw_video/ terlebih dahulu.")
                added, duplicates = self.queue.enqueue(jobs)
                self.send_json({"message": f"{len(added)} pekerjaan ditambahkan ke antrean.",
                    "added": added, "duplicates": duplicates, "skipped_empty": skipped, "skipped": skipped}, 202)
            elif path == "/api/stop":
                self.queue.stop()
                self.send_json({"message": "Proses dihentikan; antrean dijeda. Klik Lanjutkan untuk pekerjaan berikutnya."})
            elif path == '/api/queue/retry':
                if not isinstance(data.get('job_id'), str):
                    raise ValueError('ID pekerjaan wajib diisi.')
                self.send_json(self.queue.retry(data['job_id']), 202)
            elif path in ("/api/queue/pause", "/api/queue/resume"):
                self.queue.set_paused(path.endswith("pause"))
                self.send_json({"message": "Antrean dijeda setelah pekerjaan aktif selesai." if path.endswith("pause") else "Antrean dilanjutkan."})
            elif path == "/api/queue/cancel":
                job_id = data.get("job_id")
                if job_id is not None and not isinstance(job_id, str):
                    raise ValueError("ID pekerjaan tidak valid.")
                self.send_json({"cancelled": self.queue.cancel_pending(job_id)})
            elif path in ("/api/queue/remove", "/api/queue/clear"):
                job_id = data.get("job_id") if path.endswith("remove") else None
                if path.endswith("remove") and not isinstance(job_id, str):
                    raise ValueError("ID pekerjaan wajib diisi.")
                removed = self.queue.remove(job_id)
                self.send_json({"removed": removed, "message": f"{removed} pekerjaan dihapus dari daftar antrean."})
            else:
                self.send_error(404)
        except (ValueError, TypeError, UnicodeError) as exc:
            self.send_json({"error": str(exc)}, 400)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            self.close_connection = True
        except OSError:
            self.send_json({"error": "Perubahan tidak dapat disimpan. Periksa izin dan ruang penyimpanan server."}, 500)

    def send_metrics_csv(self):
        query = parse_qs(urlparse(self.path).query)
        experiment = query.get('experiment', ['all'])[0]
        method = query.get('method', ['all'])[0]
        if experiment not in ('all', 'baseline', 'scaffold_anchor') or method not in ('all', '3DGS', 'SuGaR', '2DGS', 'RaDe-GS'):
            self.send_json({'error': 'Filter evaluasi tidak valid.'}, 400)
            return
        rows = get_metrics_table(self.root)
        if not rows:
            self.send_error(404)
            return
        fields = list(dict.fromkeys(key for row in rows for key in row))
        if 'Nama Model' not in fields:
            fields.append('Nama Model')
        text = io.StringIO(newline='')
        writer = csv.DictWriter(text, fieldnames=fields)
        writer.writeheader()
        for row in get_metrics_table(self.root):
            row_method = row.get('Metode', '')
            allowed = {'baseline': ('3DGS', 'SuGaR', '2DGS', 'RaDe-GS'),
                       'scaffold_anchor': ('3DGS_scaffold_anchor', 'SuGaR_scaffold_anchor', '2DGS_scaffold_anchor', 'RaDe-GS_scaffold_anchor')}
            if experiment != 'all' and row_method not in allowed[experiment]:
                continue
            if method != 'all' and row_method not in (method, method + '_scaffold_anchor'):
                continue
            if row['Nama Model'].startswith(('=', '+', '-', '@')):
                row['Nama Model'] = "'" + row['Nama Model']
            writer.writerow(row)
        payload = text.getvalue().encode('utf-8-sig')
        self.send_response(200)
        self.send_header('Content-Type', 'text/csv; charset=utf-8')
        filename = 'summary_comparison.csv' if experiment == 'all' else f'summary_{experiment}.csv'
        self.send_header('Content-Disposition', f'attachment; filename="{filename}"')
        self.send_header('Content-Length', str(len(payload)))
        self.send_header('Cache-Control', 'no-cache')
        self.end_headers()
        self.wfile.write(payload)

    def send_file(self, path, mime=None, download=False):
        if not path.is_file():
            self.send_error(404)
            return
        stat = path.stat()
        modified = formatdate(int(stat.st_mtime), usegmt=True)
        # HTML is never revalidated: "/" serves login.html or index.html depending on the session,
        # so a 304 after logging in would make the browser show the cached login page again.
        page = (mime or "").startswith("text/html")
        # no-cache still lets the browser revalidate, so a large splat/mesh is not resent unchanged.
        if not download and not page and self.not_modified(stat.st_mtime):
            self.send_response(304)
            self.send_header("Last-Modified", modified)
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Type", mime or mimetypes.guess_type(str(path))[0] or "application/octet-stream")
        self.send_header("Content-Length", str(stat.st_size))
        if page:
            self.send_header("Cache-Control", "no-store")
        else:
            self.send_header("Last-Modified", modified)
            self.send_header("Cache-Control", "no-cache")
        if download:
            self.send_header("Content-Disposition", 'attachment; filename="summary_comparison.csv"')
        self.end_headers()
        with path.open("rb") as stream:
            while True:
                chunk = stream.read(65536)
                if not chunk:
                    break
                self.wfile.write(chunk)

    def send_surfel(self, path):
        """2DGS Gaussians with a thin third scale added on the fly (see viewer_assets.surfel_stream)."""
        mtime = path.stat().st_mtime
        modified = formatdate(int(mtime), usegmt=True)
        if self.not_modified(mtime):
            self.send_response(304)
            self.send_header("Last-Modified", modified)
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            return
        length, chunks = surfel_stream(path)
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(length))
        self.send_header("Last-Modified", modified)
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        for chunk in chunks:
            self.wfile.write(chunk)

    def not_modified(self, mtime):
        since = self.headers.get("If-Modified-Since")
        try:
            return bool(since) and int(mtime) <= parsedate_to_datetime(since).timestamp()
        except (TypeError, ValueError, OverflowError):
            return False

    def send_json(self, data, status=200, headers=None):
        payload = json.dumps(data).encode("utf-8")
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            for name, value in (headers or {}).items():
                self.send_header(name, value)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(payload)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            # Browser navigation/cancellation is not a disk error. Never attempt
            # another HTTP response on a connection that has already closed.
            self.close_connection = True

    def log_message(self, format, *args):
        pass


def run_server(port=8080, host="127.0.0.1"):
    with gpu_lock("dashboard", wait=False):
        initialize_workspace()
        # Threads: a large splat/mesh download must not stall the dashboard for other users.
        httpd = ThreadingHTTPServer((host, port), DashboardHandler)
        httpd.daemon_threads = True
        queue = JobQueue(PROJECT_ROOT, build_command)
        httpd.job_queue = queue
        httpd.auth = Auth()
        print(f"Dashboard 18 model: http://{host}:{port} | satu worker | Ctrl+C untuk berhenti", flush=True)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            queue.close()
            httpd.server_close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port", type=int, nargs="?", default=8080)
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args()
    run_server(args.port, args.host)
