import json
import math
import struct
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
from web_dashboard.viewer_assets import classify_ply, ply_header, surfel_file, surfel_stream, viewer_assets, viewer_scenes

GAUSSIAN_PROPS = ['x', 'y', 'z', 'nx', 'ny', 'nz', 'f_dc_0', 'f_dc_1', 'f_dc_2', 'opacity',
                  'scale_0', 'scale_1', 'scale_2', 'rot_0', 'rot_1', 'rot_2', 'rot_3']


def write_ply(path, vertices, props, faces=0, body=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ['ply', 'format binary_little_endian 1.0', f'element vertex {vertices}']
    lines += [f'property float {name}' for name in props]
    if faces:
        lines += [f'element face {faces}', 'property list uchar int vertex_indices']
    lines.append('end_header')
    path.write_bytes(('\n'.join(lines) + '\n').encode() + (b'\0' * 64 if body is None else body))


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
        write_ply(sugar / 'mesh/sugarmesh_run_level03_decim1000000.ply', 4, ['x', 'y', 'z'], faces=2)
        write_ply(sugar / 'object_mesh/object.ply', 4, ['x', 'y', 'z'], faces=2)
        write_ply(sugar / 'refined/refined_ply/run.ply', 3, GAUSSIAN_PROPS)
        write_ply(sugar / 'evaluation/renders/ignored.ply', 3, GAUSSIAN_PROPS)
        write_ply(sugar / 'geometry/aligned_reconstruction.ply', 3, ['x', 'y', 'z'])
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

    def test_assets_listing_is_curated(self):
        data = viewer_assets('Dewa', 'model_01', self.root)
        listed = [(a['method'], a['label'], a['name']) for a in data['assets']]
        self.assertEqual(listed, [
            ('3DGS', 'Gaussian 7.000 iterasi', 'point_cloud/iteration_7000/point_cloud.ply'),
            ('3DGS', 'Gaussian 30.000 iterasi', 'point_cloud/iteration_30000/point_cloud.ply'),
            ('SuGaR', 'Mesh awal (coarse)', 'mesh/sugarmesh_run_level03_decim1000000.ply'),
            ('SuGaR', 'Mesh refined (sebelum crop)', 'surface/refined_surface.ply'),
            ('SuGaR', 'Mesh refined (sudah crop)', 'object_mesh/object.ply'),
            ('SuGaR', 'Gaussian refined', 'refined/refined_ply/run.ply')])
        by_name = {(a['method'], a['name']): a for a in data['assets']}
        final = by_name[('3DGS', 'point_cloud/iteration_30000/point_cloud.ply')]
        self.assertTrue(final['primary'])
        self.assertEqual(final['url'], '/static/outputs/3dgs/Dewa/model_01/point_cloud/iteration_30000/point_cloud.ply')
        self.assertFalse(by_name[('3DGS', 'point_cloud/iteration_7000/point_cloud.ply')]['primary'])
        self.assertTrue(by_name[('SuGaR', 'object_mesh/object.ply')]['primary'])
        self.assertFalse(by_name[('SuGaR', 'surface/refined_surface.ply')]['primary'])
        self.assertEqual([c['name'] for c in data['cameras']], ['a.jpg', 'b.jpg'])
        self.assertEqual(data['up'], [0.0, -1.0, 0.0])

    def test_sugar_textured_obj_when_no_surface_mesh(self):
        sugar = self.root / 'outputs/sugar/Dewa/model_01'
        (sugar / 'surface/refined_surface.ply').unlink()
        (sugar / 'pipeline_result.json').write_text(json.dumps(
            {'surface_mesh': None, 'textured_mesh': 'textured_mesh/mesh.obj'}), encoding='utf-8')
        by_label = {a['label']: a for a in viewer_assets('Dewa', 'model_01', self.root)['assets'] if a['method'] == 'SuGaR'}
        obj = by_label['Mesh refined (sebelum crop)']
        self.assertEqual((obj['kind'], obj['material'], obj['name']), ('mesh', 'mesh.mtl', 'textured_mesh/mesh.obj'))

    def test_2dgs_and_radegs_gaussian_and_mesh(self):
        surfel = [p for p in GAUSSIAN_PROPS if p != 'scale_2']
        dgs2 = self.root / 'outputs/2dgs/Dewa/model_01'
        write_ply(dgs2 / 'point_cloud/iteration_30000/point_cloud.ply', 5, surfel)
        write_ply(dgs2 / 'point_cloud/iteration_7000/point_cloud.ply', 5, surfel)
        write_ply(dgs2 / 'train/ours_30000/fuse_post.ply', 4, ['x', 'y', 'z'], faces=2)
        write_ply(dgs2 / 'train/ours_30000/fuse.ply', 4, ['x', 'y', 'z'], faces=2)
        rade = self.root / 'outputs/radegs/Dewa/model_01'
        write_ply(rade / 'point_cloud/iteration_30000/point_cloud.ply', 5, GAUSSIAN_PROPS)
        write_ply(rade / 'recon_post.ply', 4, ['x', 'y', 'z'], faces=2)
        assets = viewer_assets('Dewa', 'model_01', self.root)['assets']
        listed = [(a['method'], a['label'], a['name']) for a in assets if a['method'] in ('2DGS', 'RaDe-GS')]
        self.assertEqual(listed, [
            ('2DGS', 'Gaussian 30.000 iterasi', 'point_cloud/iteration_30000/point_cloud.ply'),
            ('2DGS', 'Mesh', 'train/ours_30000/fuse_post.ply'),
            ('RaDe-GS', 'Gaussian 30.000 iterasi', 'point_cloud/iteration_30000/point_cloud.ply'),
            ('RaDe-GS', 'Mesh', 'recon_post.ply')])
        by_key = {(a['method'], a['name']): a for a in assets}
        gaussian = by_key[('2DGS', 'point_cloud/iteration_30000/point_cloud.ply')]
        self.assertTrue(gaussian['surfel'])
        self.assertEqual(gaussian['url'], '/api/viewer/surfel/outputs/2dgs/Dewa/model_01/point_cloud/iteration_30000/point_cloud.ply')
        self.assertFalse(by_key[('RaDe-GS', 'point_cloud/iteration_30000/point_cloud.ply')]['surfel'])

    def test_surfel_stream_adds_thin_third_scale(self):
        props = ['x', 'y', 'z', 'opacity', 'scale_0', 'scale_1', 'rot_0']
        rows = [[float(i * 10 + j) for j in range(len(props))] for i in range(3)]
        body = b''.join(struct.pack('<7f', *row) for row in rows)
        path = self.root / 'outputs/2dgs/Dewa/model_01/point_cloud/iteration_30000/point_cloud.ply'
        write_ply(path, 3, props, body=body)
        resolved = surfel_file('outputs/2dgs/Dewa/model_01/point_cloud/iteration_30000/point_cloud.ply', self.root)
        length, chunks = surfel_stream(resolved, chunk=2)
        data = b''.join(chunks)
        self.assertEqual(len(data), length)
        end = data.index(b'end_header\n') + len(b'end_header\n')
        self.assertIn(b'property float rot_0\nproperty float scale_2\nend_header', data)
        for i, row in enumerate(rows):
            values = struct.unpack_from('<8f', data, end + i * 32)
            self.assertEqual(list(values[:7]), row)
            self.assertAlmostEqual(values[7], min(row[4], row[5]) + math.log(0.01), places=4)
        with self.assertRaises(FileNotFoundError):
            surfel_file('datasets/secret.ply', self.root)
        with self.assertRaises(ValueError):   # a 3DGS file has scale_2 already
            surfel_file('outputs/3dgs/Dewa/model_01/point_cloud/iteration_30000/point_cloud.ply', self.root)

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

    def test_surfel_route_streams_converted_file(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / 'web_dashboard').mkdir()
            props = ['x', 'y', 'z', 'opacity', 'scale_0', 'scale_1']
            relative = 'outputs/2dgs/Dewa/model_01/point_cloud/iteration_30000/point_cloud.ply'
            write_ply(root / relative, 2, props, body=struct.pack('<12f', *range(12)))
            self.server.project_root = root
            status, headers, body = self.call('/api/viewer/surfel/' + relative)
            self.assertEqual(status, 200)
            self.assertEqual(int(headers['Content-Length']), len(body))
            self.assertIn(b'property float scale_2', body)
            self.assertEqual(self.call('/api/viewer/surfel/outputs/../web_dashboard/x.ply')[0], 404)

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
