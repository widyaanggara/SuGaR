"""Operator login: the whole dashboard, pages and API alike, needs a session.

Only a salted scrypt digest of the username and password is stored. Generate a
replacement with: python -m web_dashboard.auth
"""
import hashlib
import hmac
import secrets
import threading
import time
from http.cookies import CookieError, SimpleCookie

COOKIE = 'togoglab_session'
SESSION_SECONDS = 12 * 3600
CREDENTIAL_SALT = 'f250b2ff154782a5f49025cc928d4f77'
CREDENTIAL_DIGEST = 'cbb5613d0f3f5f5b4bfd7e24006b172cdc3fe2f38508fdc8676f7ae500a046bebe84006c214a018471e95ac896acd0ff6356e4555a686d948b611ff72b63580d'


def credential_digest(username, password, salt):
    secret = f'{len(username)}:{username}:{password}'.encode('utf-8')
    return hashlib.scrypt(secret, salt=bytes.fromhex(salt), n=2 ** 14, r=8, p=1).hex()


class Auth:
    def __init__(self, salt=CREDENTIAL_SALT, digest=CREDENTIAL_DIGEST, clock=time.time):
        self.salt, self.digest, self.clock = salt, digest, clock
        self.sessions = {}
        self.lock = threading.Lock()

    def login(self, username, password):
        """Return a session token, or None when the credentials are wrong."""
        if not isinstance(username, str) or not isinstance(password, str)                 or len(username) > 200 or len(password) > 200:
            return None
        if not hmac.compare_digest(credential_digest(username, password, self.salt), self.digest):
            return None
        with self.lock:
            now = self.clock()
            self.sessions = {t: end for t, end in self.sessions.items() if end > now}
            token = secrets.token_urlsafe(32)
            self.sessions[token] = now + SESSION_SECONDS
            return token

    def valid(self, cookie_header):
        token = self.token(cookie_header)
        with self.lock:
            return bool(token) and self.sessions.get(token, 0) > self.clock()

    def logout(self, cookie_header):
        with self.lock:
            self.sessions.pop(self.token(cookie_header), None)

    @staticmethod
    def token(cookie_header):
        try:
            morsel = SimpleCookie(cookie_header or '').get(COOKIE)
        except CookieError:
            return None
        return morsel.value if morsel else None


def session_cookie(token, secure):
    age = SESSION_SECONDS if token else 0
    return f'{COOKIE}={token}; Path=/; Max-Age={age}; HttpOnly; SameSite=Strict' + ('; Secure' if secure else '')


if __name__ == '__main__':
    import getpass
    new_salt = secrets.token_hex(16)
    print(f"CREDENTIAL_SALT = '{new_salt}'")
    print(f"CREDENTIAL_DIGEST = '{credential_digest(input('Username: '), getpass.getpass('Password: '), new_salt)}'")
