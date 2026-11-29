import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from web_dashboard.server import build_command, prepare_jobs
from pipeline_tools.train_scaffold_method import run


class SingleScaffoldTrainingTests(unittest.TestCase):
    def test_single_method_queue_and_execution(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            scene = root / 'datasets/Dewa/model_01'
            for name in ('images/a.jpg', 'sparse/0/cameras.bin', 'sparse/0/images.bin', 'sparse/0/points3D.bin'):
                path = scene / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text('x')
            repo = root / 'scaffold_repo'
            repo.mkdir()
            (repo / 'train.py').write_text('x')
            for name in ('2DGS', 'RaDe-GS'):
                external = root / 'external' / name
                external.mkdir(parents=True)
                (external / 'train.py').write_text('x')
            for action in ('3dgs', 'sugar', '2dgs', 'radegs'):
                with self.subTest(action=action):
                    jobs, skipped = prepare_jobs(dict(action=action, class_name='Dewa', model_id='model_01',
                        experiment='scaffold_anchor', scaffold_repo=str(repo), resume=False), root)
                    self.assertEqual(skipped, [])
                    self.assertEqual(len(jobs), 1)
                    command = build_command(jobs[0], root)
                    self.assertTrue(command[2].endswith('train_scaffold_method.py'))
                    self.assertEqual(json.loads(command[-1])['experiment'], 'scaffold_anchor')
                    anchor = root / 'anchors.ply'
                    with patch('pipeline_tools.train_scaffold_method.prepare', return_value=anchor) as prep, \
                         patch('pipeline_tools.train_scaffold_method.subprocess.run') as launch:
                        run(jobs[0], root)
                    self.assertFalse(prep.call_args.kwargs['resume'])
                    self.assertEqual(launch.call_count, 2 if action == 'sugar' else 1)
                    for call in launch.call_args_list:
                        cmd = call.args[0]
                        self.assertEqual(cmd[cmd.index('--experiment') + 1], 'scaffold_anchor')
                        self.assertIn('--no_resume', cmd)
                        if '-c' in cmd:
                            self.assertEqual(cmd[cmd.index('-c') + 1], str(root / 'outputs/ablations/scaffold_anchor/3dgs/Dewa/model_01'))
                        else:
                            self.assertEqual(cmd[cmd.index('--initial_ply') + 1], str(anchor))
                    if action in ('radegs', '2dgs'):
                        self.assertEqual(cmd[cmd.index('--method') + 1], action)

    def test_baseline_keeps_direct_launcher(self):
        command = build_command(dict(action='radegs', class_name='Dewa', model_id='model_01'))
        self.assertTrue(command[2].endswith('run_external_method.py'))


if __name__ == '__main__':
    unittest.main()
