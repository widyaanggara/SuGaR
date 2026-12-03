import json
import re
import sys
import threading
import unittest
import urllib.error
import urllib.request
from http.server import HTTPServer
from pathlib import Path
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from web_dashboard import auth as auth_module
from web_dashboard.auth import Auth, credential_digest
from web_dashboard.server import DashboardHandler

SALT = '00' * 16


class AuthTests(unittest.TestCase):
    def setUp(self):
        self.now = 1000
        self.server = HTTPServer(('127.0.0.1', 0), DashboardHandler)
        self.server.auth = Auth(SALT, credential_digest('operator', 'rahasia', SALT), lambda: self.now)
        self.server.job_queue = Mock()
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()

    def call(self, path, body=None, **headers):
        request = urllib.request.Request(f'http://127.0.0.1:{self.server.server_port}{path}',
            data=None if body is None else json.dumps(body).encode(),
            headers={k.replace('_', '-'): v for k, v in headers.items()})
        try:
            response = urllib.request.urlopen(request, timeout=10)
        except urllib.error.HTTPError as error:
            response = error
        with response:
            return response.status, response.headers, response.read()

    def login(self, password='rahasia', **headers):
        return self.call('/api/login', {'username': 'operator', 'password': password}, **headers)

    def test_every_mutation_is_blocked_and_reading_requires_login(self):
        source = (ROOT / 'web_dashboard/server.py').read_text(encoding='utf-8').split('def do_POST')[1]
        paths = set(re.findall(r'["\'](/api/[^"\']+)', source)) - {'/api/login', '/api/logout'}
        self.assertIn('/api/run', paths)
        for path in paths:
            self.assertEqual(self.call(path, {})[0], 401, path)
        self.assertEqual(self.server.job_queue.mock_calls, [])
        for path in ('/dashboard.js', '/api/catalog', '/api/metrics.xlsx', '/static/outputs/a.png'):
            self.assertEqual(self.call(path)[0], 401, path)
        for path in ('/', '/index.html'):
            status, _, page = self.call(path)
            self.assertEqual(status, 200)
            self.assertIn(b'id="password"', page)
            self.assertNotIn(b'dashboard.js', page)

    def test_dashboard_opens_after_login(self):
        cookie = self.login()[1]['Set-Cookie'].split(';')[0]
        self.assertIn(b'dashboard.js', self.call('/', Cookie=cookie)[2])
        self.assertEqual(self.call('/api/catalog', Cookie=cookie)[0], 200)

    def test_login_session_logout_and_expiry(self):
        status, headers, _ = self.login(X_Forwarded_Proto='https')
        self.assertEqual(status, 200)
        for flag in ('HttpOnly', 'SameSite=Strict', 'Secure'):
            self.assertIn(flag, headers['Set-Cookie'])
        cookie = headers['Set-Cookie'].split(';')[0]
        self.assertEqual(self.call('/api/queue/pause', {}, Cookie=cookie)[0], 200)
        self.now += auth_module.SESSION_SECONDS + 1
        self.assertEqual(self.call('/api/queue/pause', {}, Cookie=cookie)[0], 401)
        cookie = self.login()[1]['Set-Cookie'].split(';')[0]
        self.call('/api/logout', {}, Cookie=cookie)
        self.assertEqual(self.call('/api/queue/pause', {}, Cookie=cookie)[0], 401)
        self.assertEqual(self.call('/api/queue/pause', {}, Cookie='togoglab_session=palsu')[0], 401)

    def test_wrong_password_never_locks_out_the_operator(self):
        for _ in range(8):
            self.assertEqual(self.login('salah')[0], 401)
        self.assertEqual(self.login()[0], 200)

    def test_missing_auth_configuration_fails_closed(self):
        del self.server.auth
        self.assertEqual(self.call('/api/stop', {})[0], 401)


if __name__ == '__main__':
    unittest.main()
