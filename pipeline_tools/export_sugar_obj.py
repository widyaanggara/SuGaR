"""Export a textured OBJ from a finished SuGaR run without retraining.

Runs only SuGaR stage 4 (upstream texture baking) on the refined checkpoint that the run already
saved. The existing PLY/surface mesh and pipeline_result.json are left untouched; the OBJ, MTL and
PNG texture are written to <run>/textured_mesh/.

Example:
    python pipeline_tools/export_sugar_obj.py --statue_class Dewa --model_id model_01 --gpu 0
"""
import argparse
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))


class AttrDict(dict):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.__dict__ = self


def main():
    parser = argparse.ArgumentParser(description='Ekspor OBJ bertekstur dari hasil SuGaR yang sudah selesai.')
    parser.add_argument('--statue_class', default='Dewa')
    parser.add_argument('--model_id', default='model_01')
    parser.add_argument('--run_dir', default=None, help='Default: outputs/sugar/<Kelas>/<Model_ID>.')
    parser.add_argument('--checkpoint_3dgs', default=None, help='Default: outputs/3dgs/<Kelas>/<Model_ID>.')
    parser.add_argument('--gpu', type=int, default=0)
    args = parser.parse_args()

    run_dir = Path(args.run_dir or PROJECT_ROOT / 'outputs/sugar' / args.statue_class / args.model_id).resolve()
    checkpoint_3dgs = Path(args.checkpoint_3dgs or PROJECT_ROOT / 'outputs/3dgs' / args.statue_class / args.model_id).resolve()
    manifest = json.loads((run_dir / 'pipeline_result.json').read_text(encoding='utf-8'))
    refined = run_dir / manifest['refined_checkpoint']
    coarse_mesh = run_dir / manifest['coarse_mesh']
    for path in (refined, coarse_mesh, checkpoint_3dgs / 'point_cloud/iteration_7000/point_cloud.ply'):
        if not path.is_file():
            raise FileNotFoundError(f'Tidak ditemukan: {path}')

    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    os.environ['SUGAR_IMAGE_DOWNSCALE'] = str(manifest.get('image_downscale', 1))
    os.environ['SUGAR_IMAGE_MAX_SIZE'] = str(manifest.get('image_max_size', 1600))
    os.environ.setdefault('SUGAR_IMAGE_DEVICE', 'cpu')
    from sugar_extractors.refined_mesh import extract_mesh_and_texture_from_refined_sugar

    output = extract_mesh_and_texture_from_refined_sugar(AttrDict({
        'scene_path': str(Path(manifest['scene_path']).resolve()),
        'iteration_to_load': 7000,
        'checkpoint_path': str(checkpoint_3dgs) + os.path.sep,
        'refined_model_path': str(refined),
        'coarse_mesh_path': str(coarse_mesh),
        'mesh_output_dir': str(run_dir / 'textured_mesh'),
        'n_gaussians_per_surface_triangle': manifest.get('gaussians_per_triangle', 1),
        'square_size': 8,
        'eval': True,
        'gpu': 0,  # the chosen GPU is exposed as cuda:0
        'postprocess_mesh': False,
        'postprocess_density_threshold': 0.1,
        'postprocess_iterations': 5,
    }))
    print(f'[DONE] OBJ bertekstur: {output}', flush=True)


if __name__ == '__main__':
    main()
