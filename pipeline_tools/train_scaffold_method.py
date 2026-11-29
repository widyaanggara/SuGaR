"""Prepare shared Scaffold anchors, then train one requested method."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline_tools.dataset_registry import scene_pairs
from pipeline_tools.scaffold_init import prepare
from pipeline_tools.scaffold_settings import scaffold_settings
from web_dashboard.server import build_command


def run(job, root=ROOT):
    root = Path(root)
    action = job['action']
    if action not in ('3dgs', 'sugar', '2dgs', 'radegs') or job.get('experiment') != 'scaffold_anchor':
        raise ValueError('Expected one Scaffold training method.')
    cls, mdl = job['class_name'], job['model_id']
    scene_pairs(cls, mdl)
    base = root / 'outputs/ablations/scaffold_anchor'
    initial = prepare(root / 'datasets' / cls / mdl, base / 'scaffold' / cls / mdl,
                      job['scaffold_repo'], python=job.get('scaffold_python') or sys.executable,
                      iterations=job.get('scaffold_iterations', 30000),
                      resolution=job.get('scaffold_resolution', 1), gpu=job.get('gpu', 0),
                      resume=job.get('resume', True), settings=scaffold_settings(job))
    # Reuse the ordinary method arguments, replacing only experiment-specific inputs.
    for method in (('3dgs', 'sugar') if action == 'sugar' else (action,)):
        command = build_command({**job, 'action': method, 'experiment': 'baseline'}, root)
        command.extend(['--experiment', 'scaffold_anchor'])
        if method == 'sugar':
            command[command.index('-c') + 1] = str(base / '3dgs' / cls / mdl)
        else:
            command.extend(['--initial_ply', str(initial)])
        print('[RUN] ' + subprocess.list2cmdline(command), flush=True)
        subprocess.run(command, cwd=str(root), check=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job_json', required=True)
    run(json.loads(parser.parse_args().job_json))
