"""
JWKS Server with AES Encryption, User Registration, Auth Logging, and Rate Limiting.

CSCE 3550 - Project 3
"""

import os
import sys
import json
import time
import uuid
import base64
import sqlite3
import threading
from datetime import datetime, timezone, timedelta
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler

from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.primitives import padding as sym_padding
from cryptography.hazmat.backends import default_backend

import jwt
from argon2 import PasswordHasher

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
HOST = "localhost"
PORT = 8080
DB_FILE = "totally_not_my_privateKeys.db"

# AES encryption key from environment variable
AES_KEY_ENV = "NOT_MY_KEY"

# Rate limiter settings
RATE_LIMIT_WINDOW = 1  # seconds
RATE_LIMIT_MAX = 10    # max requests per window


def get_aes_key():
    """Retrieve the AES encryption key from the environment variable."""
    key = os.environ.get(AES_KEY_ENV)
    if not key:
        # Default key for development/testing only
        key = "a_default_key_for_dev_only_32b!"
    # Ensure key is exactly 32 bytes for AES-256
    key_bytes = key.encode("utf-8")
    if len(key_bytes) < 32:
        key_bytes = key_bytes.ljust(32, b"\0")
    elif len(key_bytes) > 32:
        key_bytes = key_bytes[:32]
    return key_bytes


def encrypt_private_key(private_key_pem: bytes) -> bytes:
    """Encrypt a PEM-encoded private key using AES-CBC."""
    aes_key = get_aes_key()
    iv = os.urandom(16)
    padder = sym_padding.PKCS7(128).padder()
    padded_data = padder.update(private_key_pem) + padder.finalize()
    cipher = Cipher(algorithms.AES(aes_key), modes.CBC(iv), backend=default_backend())
    encryptor = cipher.encryptor()
    encrypted = encryptor.update(padded_data) + encryptor.finalize()
    # Prepend IV to ciphertext
    return iv + encrypted


def decrypt_private_key(encrypted_data: bytes) -> bytes:
    """Decrypt an AES-CBC encrypted private key."""
    aes_key = get_aes_key()
    iv = encrypted_data[:16]
    ciphertext = encrypted_data[16:]
    cipher = Cipher(algorithms.AES(aes_key), modes.CBC(iv), backend=default_backend())
    decryptor = cipher.decryptor()
    padded_data = decryptor.update(ciphertext) + decryptor.finalize()
    unpadder = sym_padding.PKCS7(128).unpadder()
    return unpadder.update(padded_data) + unpadder.finalize()


# ---------------------------------------------------------------------------
# Database setup
# ---------------------------------------------------------------------------
def init_db(db_path=None):
    """Initialize the SQLite database and create tables."""
    path = db_path or DB_FILE
    conn = sqlite3.connect(path, check_same_thread=False)
    conn.execute("PRAGMA foreign_keys = ON")
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS keys(
            kid INTEGER PRIMARY KEY AUTOINCREMENT,
            key BLOB NOT NULL,
            exp INTEGER NOT NULL
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL UNIQUE,
            password_hash TEXT NOT NULL,
            email TEXT UNIQUE,
            date_registered TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            last_login TIMESTAMP
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS auth_logs(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            request_ip TEXT NOT NULL,
            request_timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            user_id INTEGER,
            FOREIGN KEY(user_id) REFERENCES users(id)
        )
    """)

    conn.commit()
    return conn


# ---------------------------------------------------------------------------
# Key management
# ---------------------------------------------------------------------------
def generate_rsa_key():
    """Generate an RSA key pair."""
    private_key = rsa.generate_private_key(
        public_exponent=65537,
        key_size=2048,
        backend=default_backend(),
    )
    return private_key


def save_key(conn, private_key, exp_timestamp):
    """Save an encrypted private key to the database."""
    pem = private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.TraditionalOpenSSL,
        encryption_algorithm=serialization.NoEncryption(),
    )
    encrypted_pem = encrypt_private_key(pem)
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO keys (key, exp) VALUES (?, ?)",
        (encrypted_pem, int(exp_timestamp)),
    )
    conn.commit()
    return cursor.lastrowid


_key_cache = {}


def _load_key(encrypted_pem):
    """Decrypt and load a stored private key; return None if it can't be decrypted
    (e.g. it was encrypted under a different NOT_MY_KEY).

    Loading an RSA key is slow (~0.25s), so results are cached per (secret, blob).
    """
    cache_key = (get_aes_key(), bytes(encrypted_pem))
    if cache_key in _key_cache:
        return _key_cache[cache_key]
    try:
        pem = decrypt_private_key(encrypted_pem)
        private_key = serialization.load_pem_private_key(pem, password=None, backend=default_backend())
    except Exception:
        private_key = None
    _key_cache[cache_key] = private_key
    return private_key


def _first_loadable(rows):
    for kid, encrypted_pem in rows:
        private_key = _load_key(encrypted_pem)
        if private_key is not None:
            return kid, private_key
    return None, None


def get_valid_key(conn):
    """Get the newest valid (non-expired) key from the database."""
    now = int(time.time())
    cursor = conn.cursor()
    cursor.execute("SELECT kid, key FROM keys WHERE exp > ? ORDER BY kid DESC", (now,))
    return _first_loadable(cursor.fetchall())


def get_expired_key(conn):
    """Get the newest expired key from the database."""
    now = int(time.time())
    cursor = conn.cursor()
    cursor.execute("SELECT kid, key FROM keys WHERE exp <= ? ORDER BY kid DESC", (now,))
    return _first_loadable(cursor.fetchall())


def get_all_valid_keys(conn):
    """Get all valid (non-expired) keys that can be decrypted."""
    now = int(time.time())
    cursor = conn.cursor()
    cursor.execute("SELECT kid, key FROM keys WHERE exp > ?", (now,))
    keys = []
    for kid, encrypted_pem in cursor.fetchall():
        private_key = _load_key(encrypted_pem)
        if private_key is not None:
            keys.append((kid, private_key))
    return keys


def int_to_base64url(n):
    """Convert a large integer to a Base64URL-encoded string."""
    byte_length = (n.bit_length() + 7) // 8
    n_bytes = n.to_bytes(byte_length, byteorder="big")
    return base64.urlsafe_b64encode(n_bytes).rstrip(b"=").decode("utf-8")


# ---------------------------------------------------------------------------
# Rate limiter
# ---------------------------------------------------------------------------
class RateLimiter:
    """Simple time-window rate limiter."""

    def __init__(self, max_requests=RATE_LIMIT_MAX, window=RATE_LIMIT_WINDOW):
        self.max_requests = max_requests
        self.window = window
        self.requests = []
        self.lock = threading.Lock()

    def allow(self):
        """Check if a request is allowed."""
        with self.lock:
            now = time.time()
            # Remove old requests outside the window
            self.requests = [t for t in self.requests if now - t < self.window]
            if len(self.requests) < self.max_requests:
                self.requests.append(now)
                return True
            return False


# ---------------------------------------------------------------------------
# HTTP Request Handler
# ---------------------------------------------------------------------------
class MyServer(BaseHTTPRequestHandler):
    """HTTP request handler for the JWKS server."""

    db_conn = None
    rate_limiter = RateLimiter()
    # Requests run on separate threads but share one SQLite connection,
    # so request handling is serialized with this lock.
    db_lock = threading.RLock()

    def log_message(self, format, *args):
        """Suppress default logging."""
        pass

    def _set_headers(self, status=200, content_type="application/json"):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.end_headers()

    def _send_json(self, data, status=200):
        self._set_headers(status)
        self.wfile.write(json.dumps(data).encode("utf-8"))

    def _read_body(self):
        content_length = int(self.headers.get("Content-Length", 0))
        if content_length == 0:
            return None
        body = self.rfile.read(content_length)
        return json.loads(body)

    def _get_client_ip(self):
        """Get the client IP address."""
        return self.client_address[0]

    def do_GET(self):
        """Handle GET requests."""
        with self.__class__.db_lock:
            self._dispatch_get()

    def _dispatch_get(self):
        if self.path == "/.well-known/jwks.json":
            self._handle_jwks()
        else:
            self._set_headers(405)
            self.wfile.write(b'{"error": "Method Not Allowed"}')

    def do_POST(self):
        """Handle POST requests."""
        with self.__class__.db_lock:
            self._dispatch_post()

    def _dispatch_post(self):
        if self.path == "/auth" or self.path.startswith("/auth?"):
            self._handle_auth()
        elif self.path == "/register":
            self._handle_register()
        else:
            self._set_headers(405)
            self.wfile.write(b'{"error": "Method Not Allowed"}')

    def do_PUT(self):
        self._set_headers(405)
        self.wfile.write(b'{"error": "Method Not Allowed"}')

    def do_DELETE(self):
        self._set_headers(405)
        self.wfile.write(b'{"error": "Method Not Allowed"}')

    def do_PATCH(self):
        self._set_headers(405)
        self.wfile.write(b'{"error": "Method Not Allowed"}')

    def do_HEAD(self):
        self._set_headers(405)
        self.wfile.write(b'{"error": "Method Not Allowed"}')

    def _handle_jwks(self):
        """Handle the JWKS endpoint."""
        conn = self.__class__.db_conn
        keys = get_all_valid_keys(conn)
        jwks_keys = []
        for kid, private_key in keys:
            public_key = private_key.public_key()
            public_numbers = public_key.public_numbers()
            jwks_keys.append({
                "alg": "RS256",
                "kty": "RSA",
                "use": "sig",
                "kid": str(kid),
                "n": int_to_base64url(public_numbers.n),
                "e": int_to_base64url(public_numbers.e),
            })
        self._send_json({"keys": jwks_keys})

    def _handle_auth(self):
        """Handle the auth endpoint; respond 500 rather than drop the connection on error."""
        try:
            self._issue_token()
        except Exception as e:
            self._send_json({"error": f"Internal Server Error: {e}"}, 500)

    def _issue_token(self):
        """Issue a JWT and log the request."""
        conn = self.__class__.db_conn

        # Rate limiting
        if not self.__class__.rate_limiter.allow():
            self._send_json({"error": "Too Many Requests"}, 429)
            return

        # Parse query params
        expired = "expired=true" in self.path

        # Read request body for user credentials
        user_id = None
        try:
            body = self._read_body()
            if body and "username" in body:
                cursor = conn.cursor()
                cursor.execute("SELECT id FROM users WHERE username = ?", (body["username"],))
                row = cursor.fetchone()
                if row:
                    user_id = row[0]
        except Exception:
            pass

        if expired:
            kid, private_key = get_expired_key(conn)
        else:
            kid, private_key = get_valid_key(conn)

        if not private_key:
            self._send_json({"error": "No suitable key found"}, 500)
            return

        # Create JWT
        now = int(time.time())
        if expired:
            exp_time = now - 3600
        else:
            exp_time = now + 3600

        token_payload = {
            "sub": "user",
            "iat": now,
            "exp": exp_time,
        }

        headers = {
            "kid": str(kid),
        }

        token = jwt.encode(
            token_payload,
            private_key,
            algorithm="RS256",
            headers=headers,
        )

        # Log the authentication request
        client_ip = self._get_client_ip()
        try:
            cursor = conn.cursor()
            cursor.execute(
                "INSERT INTO auth_logs (request_ip, user_id) VALUES (?, ?)",
                (client_ip, user_id),
            )
            conn.commit()
        except Exception:
            pass

        self._set_headers(200)
        self.wfile.write(token.encode("utf-8"))

    def _handle_register(self):
        """Handle user registration."""
        conn = self.__class__.db_conn

        try:
            body = self._read_body()
        except Exception:
            self._send_json({"error": "Invalid JSON"}, 400)
            return

        if not body or "username" not in body or "email" not in body:
            self._send_json({"error": "Missing username or email"}, 400)
            return

        username = body["username"]
        email = body["email"]

        # Generate a secure password using UUIDv4
        password = str(uuid.uuid4())

        # Hash the password using Argon2
        ph = PasswordHasher(
            time_cost=2,
            memory_cost=65536,
            parallelism=1,
            hash_len=32,
            salt_len=16,
        )
        password_hash = ph.hash(password)

        # Store user in database
        try:
            cursor = conn.cursor()
            cursor.execute(
                "INSERT INTO users (username, password_hash, email) VALUES (?, ?, ?)",
                (username, password_hash, email),
            )
            conn.commit()
        except sqlite3.IntegrityError:
            self._send_json({"error": "Username or email already exists"}, 409)
            return

        self._send_json({"password": password}, 201)


# ---------------------------------------------------------------------------
# Server startup
# ---------------------------------------------------------------------------
class JWKSHTTPServer(ThreadingHTTPServer):
    """Threaded server with a deep accept queue so request bursts aren't refused."""

    request_queue_size = 128
    daemon_threads = True
    allow_reuse_address = True


def run_server(port=PORT, db_path=None):
    """Start the JWKS server."""
    # Bind and listen first: connections that arrive while keys are being
    # generated wait in the accept queue instead of being refused.
    server = JWKSHTTPServer((HOST, port), MyServer)

    conn = init_db(db_path)
    MyServer.db_conn = conn

    # Generate initial keys: one valid, one expired
    now = int(time.time())
    valid_key = generate_rsa_key()
    expired_key = generate_rsa_key()
    save_key(conn, valid_key, now + 3600)      # Expires in 1 hour
    save_key(conn, expired_key, now - 3600)    # Already expired

    print(f"Server started on http://{HOST}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        conn.close()
        print("Server stopped.")


if __name__ == "__main__":
    run_server()
