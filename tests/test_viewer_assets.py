import json
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from web_dashboard.server import DashboardHandler
from web_dashboard.viewer_assets import classify_ply, ply_header, viewer_assets, viewer_scenes

GAUSSIAN_PROPS = ['x', 'y', 'z', 'nx', 'ny', 'nz', 'f_dc_0', 'f_dc_1', 'f_dc_2', 'opacity',
                  'scale_0', 'scale_1', 'scale_2', 'rot_0', 'rot_1', 'rot_2', 'rot_3']


def write_ply(path, vertices, props, faces=0):
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ['ply', 'format binary_little_endian 1.0', f'element vertex {vertices}']
    lines += [f'property float {name}' for name in props]
    if faces:
        lines += [f'element face {faces}', 'property list uchar int vertex_indices']
    lines.append('end_header')
    path.write_bytes(('\n'.join(lines) + '\n').encode() + b'\0' * 64)


def camera(name, position, rotation):
    return {'id': 0, 'img_name': name, 'width': 800, 'height': 600, 'position': position,
            'rotation': rotation, 'fy': 700.0, 'fx': 700.0}


class ViewerAssetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        dgs = self.root / 'outputs/3dgs/Dewa/model_01'
        sugar = self.root / 'outputs/sugar/Dewa/model_01'
        write_ply(dgs / 'point_cloud/iteration_30000/point_cloud.ply', 5, GAUSSIAN_PROPS)
        write_ply(dgs / 'point_cloud/iteration_7000/point_cloud.ply', 5, GAUSSIAN_PROPS)
        write_ply(dgs / 'input.ply', 9, ['x', 'y', 'z', 'red', 'green', 'blue'])
        write_ply(sugar / 'surface/refined_surface.ply', 4, ['x', 'y', 'z'], faces=2)
        write_ply(sugar / 'refined/refined_ply/run.ply', 3, GAUSSIAN_PROPS)
        write_ply(sugar / 'evaluation/renders/ignored.ply', 3, GAUSSIAN_PROPS)
        (sugar / 'textured_mesh').mkdir(parents=True)
        (sugar / 'textured_mesh/mesh.obj').write_text('mtllib mesh.mtl\nv 0 0 0\n', encoding='utf-8')
        (sugar / 'textured_mesh/mesh.mtl').write_text('newmtl a\n', encoding='utf-8')
        (sugar / 'empty.ply').write_bytes(b'')
        (sugar / 'pipeline_result.json').write_text(json.dumps(
            {'surface_mesh': 'surface/refined_surface.ply', 'textured_mesh': None}), encoding='utf-8')
        # Two cameras at +-X looking at the origin, COLMAP convention (+Y down, world up = -Y).
        (dgs / 'cameras.json').write_text(json.dumps([
            camera('b.jpg', [-2, 0, 0], [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]),
            camera('a.jpg', [2, 0, 0], [[0, 0, -1], [0, 1, 0], [1, 0, 0]])]), encoding='utf-8')

    def tearDown(self):
        self.temp.cleanup()

    def test_ply_classification(self):
        dgs = self.root / 'outputs/3dgs/Dewa/model_01'
        self.assertEqual(classify_ply(ply_header(dgs / 'point_cloud/iteration_30000/point_cloud.ply')), ('gaussian', 5, 0))
        self.assertEqual(classify_ply(ply_header(dgs / 'input.ply')), ('points', 9, 0))
        mesh = self.root / 'outputs/sugar/Dewa/model_01/surface/refined_surface.ply'
        self.assertEqual(classify_ply(ply_header(mesh)), ('mesh', 4, 2))

    def test_assets_listing(self):
        data = viewer_assets('Dewa', 'model_01', self.root)
        by_name = {(a['method'], a['name']): a for a in data['assets']}
        self.assertNotIn(('SuGaR', 'empty.ply'), by_name)
        self.assertFalse(any('renders' in name for _, name in by_name))
        final = by_name[('3DGS', 'point_cloud/iteration_30000/point_cloud.ply')]
        self.assertTrue(final['primary'])
        self.assertEqual(final['url'], '/static/outputs/3dgs/Dewa/model_01/point_cloud/iteration_30000/point_cloud.ply')
        self.assertFalse(by_name[('3DGS', 'point_cloud/iteration_7000/point_cloud.ply')]['primary'])
        self.assertTrue(by_name[('SuGaR', 'surface/refined_surface.ply')]['primary'])
        self.assertEqual(by_name[('SuGaR', 'refined/refined_ply/run.ply')]['kind'], 'gaussian')
        obj = by_name[('SuGaR', 'textured_mesh/mesh.obj')]
        self.assertEqual((obj['kind'], obj['material'], obj['primary']), ('mesh', 'mesh.mtl', True))
        self.assertEqual(data['assets'][0]['method'], '3DGS')
        self.assertEqual([c['name'] for c in data['cameras']], ['a.jpg', 'b.jpg'])
        self.assertEqual(data['up'], [0.0, -1.0, 0.0])

    def test_unknown_model_is_rejected(self):
        with self.assertRaises(ValueError):
            viewer_assets('Dewa', '../../etc', self.root)

    def test_scene_list_marks_methods(self):
        scenes = {(s['class_name'], s['model_id']): s for s in viewer_scenes(self.root)}
        self.assertEqual(scenes[('Dewa', 'model_01')]['methods'], ['3DGS', 'SuGaR'])
        self.assertEqual(scenes[('Dewa', 'model_02')]['methods'], [])


class ViewerRouteTests(unittest.TestCase):
    def setUp(self):
        self.server = ThreadingHTTPServer(('127.0.0.1', 0), DashboardHandler)
        self.server.auth = None
        self.server.job_queue = Mock()
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()

    def call(self, path, **headers):
        request = urllib.request.Request(f'http://127.0.0.1:{self.server.server_port}{path}', headers=headers)
        try:
            response = urllib.request.urlopen(request, timeout=10)
        except urllib.error.HTTPError as error:
            response = error
        with response:
            return response.status, response.headers, response.read()

    def test_viewer_page_and_modules(self):
        status, _, page = self.call('/viewer')
        self.assertEqual(status, 200)
        self.assertIn(b'/viewer.js', page)
        for path in ('/viewer.js', '/vendor/three/three.module.js', '/vendor/spark/spark.module.min.js',
                     '/vendor/three/addons/postprocessing/Pass.js',
                     '/vendor/three/addons/controls/OrbitControls.js', '/vendor/three/addons/loaders/PLYLoader.js'):
            status, headers, _ = self.call(path)
            self.assertEqual(status, 200, path)
            self.assertTrue(headers['Content-Type'].startswith('text/javascript'), path)
        for path in ('/vendor/../server.py', '/vendor/%2e%2e/server.py', '/vendor/..%2fserver.py'):
            self.assertIn(self.call(path)[0], (403, 404), path)

    def test_unchanged_file_is_not_resent(self):
        _, headers, _ = self.call('/vendor/three/three.module.js')
        status, _, body = self.call('/vendor/three/three.module.js', **{'If-Modified-Since': headers['Last-Modified']})
        self.assertEqual((status, body), (304, b''))

    def test_page_after_login_is_not_the_cached_login_form(self):
        # "/" is login.html before login and index.html after: it must never answer 304.
        self.server.auth = Mock(valid=Mock(return_value=False))
        _, headers, page = self.call('/')
        self.assertIn(b'id="password"', page)
        self.assertNotIn('Last-Modified', headers)
        self.assertEqual(headers['Cache-Control'], 'no-store')
        self.server.auth = None
        status, _, page = self.call('/', **{'If-Modified-Since': 'Fri, 01 Jan 2100 00:00:00 GMT'})
        self.assertEqual(status, 200)
        self.assertNotIn(b'id="password"', page)

    def test_viewer_requires_login(self):
        self.server.auth = Mock(valid=Mock(return_value=False))
        status, _, page = self.call('/viewer')
        self.assertEqual(status, 200)
        self.assertIn(b'id="password"', page)
        self.assertNotIn(b'viewer.js', page)
        self.assertEqual(self.call('/api/viewer/scenes')[0], 401)
        self.assertEqual(self.call('/vendor/three/three.module.js')[0], 401)


if __name__ == '__main__':
    unittest.main()
