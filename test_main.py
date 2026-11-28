"""
Test suite for the JWKS Server.
Covers: AES encryption, database initialization, user registration,
        auth endpoint, JWKS endpoint, auth logging, and rate limiting.
"""

import os
import json
import time
import sqlite3
import threading
import uuid
import unittest
from unittest.mock import patch
from http.server import HTTPServer

import jwt
import requests
from argon2 import PasswordHasher

from main import (
    MyServer,
    init_db,
    generate_rsa_key,
    save_key,
    get_valid_key,
    get_expired_key,
    get_all_valid_keys,
    encrypt_private_key,
    decrypt_private_key,
    int_to_base64url,
    RateLimiter,
)
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.backends import default_backend


TEST_DB = "test_jwks.db"
TEST_PORT = 8181
BASE_URL = f"http://localhost:{TEST_PORT}"


class TestAESEncryption(unittest.TestCase):
    """Test AES encryption and decryption of private keys."""

    def test_encrypt_decrypt_roundtrip(self):
        """Encrypting then decrypting should return original data."""
        key = generate_rsa_key()
        pem = key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.TraditionalOpenSSL,
            encryption_algorithm=serialization.NoEncryption(),
        )
        encrypted = encrypt_private_key(pem)
        decrypted = decrypt_private_key(encrypted)
        self.assertEqual(pem, decrypted)

    def test_encrypted_differs_from_plaintext(self):
        """Encrypted data should not match the original."""
        key = generate_rsa_key()
        pem = key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.TraditionalOpenSSL,
            encryption_algorithm=serialization.NoEncryption(),
        )
        encrypted = encrypt_private_key(pem)
        self.assertNotEqual(pem, encrypted)

    def test_different_encryptions_produce_different_ciphertext(self):
        """Two encryptions of the same data should differ (random IV)."""
        data = b"test data for encryption"
        enc1 = encrypt_private_key(data)
        enc2 = encrypt_private_key(data)
        self.assertNotEqual(enc1, enc2)

    def test_encrypt_with_env_key(self):
        """Encryption should work with a custom environment key."""
        with patch.dict(os.environ, {
            "NOT_MY_KEY": "my_custom_test_key_for_aes_256!!"
        }):
            data = b"sensitive private key data"
            encrypted = encrypt_private_key(data)
            decrypted = decrypt_private_key(encrypted)
            self.assertEqual(data, decrypted)


class TestDatabase(unittest.TestCase):
    """Test database initialization and key storage."""

    def setUp(self):
        if os.path.exists(TEST_DB):
            os.remove(TEST_DB)
        self.conn = init_db(TEST_DB)

    def tearDown(self):
        self.conn.close()
        if os.path.exists(TEST_DB):
            os.remove(TEST_DB)

    def test_tables_created(self):
        """All required tables should be created."""
        cursor = self.conn.cursor()
        cursor.execute(
            "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
        )
        tables = [row[0] for row in cursor.fetchall()]
        self.assertIn("keys", tables)
        self.assertIn("users", tables)
        self.assertIn("auth_logs", tables)

    def test_users_table_schema(self):
        """Users table should have the correct columns."""
        cursor = self.conn.cursor()
        cursor.execute("PRAGMA table_info(users)")
        columns = {row[1] for row in cursor.fetchall()}
        expected = {"id", "username", "password_hash", "email", "date_registered", "last_login"}
        self.assertEqual(columns, expected)

    def test_auth_logs_table_schema(self):
        """Auth logs table should have the correct columns."""
        cursor = self.conn.cursor()
        cursor.execute("PRAGMA table_info(auth_logs)")
        columns = {row[1] for row in cursor.fetchall()}
        expected = {"id", "request_ip", "request_timestamp", "user_id"}
        self.assertEqual(columns, expected)

    def test_save_and_retrieve_valid_key(self):
        """Should save and retrieve a valid key."""
        key = generate_rsa_key()
        now = int(time.time())
        kid = save_key(self.conn, key, now + 3600)
        self.assertIsNotNone(kid)

        retrieved_kid, retrieved_key = get_valid_key(self.conn)
        self.assertEqual(kid, retrieved_kid)
        self.assertIsNotNone(retrieved_key)

    def test_save_and_retrieve_expired_key(self):
        """Should save and retrieve an expired key."""
        key = generate_rsa_key()
        now = int(time.time())
        kid = save_key(self.conn, key, now - 3600)

        retrieved_kid, retrieved_key = get_expired_key(self.conn)
        self.assertEqual(kid, retrieved_kid)
        self.assertIsNotNone(retrieved_key)

    def test_get_all_valid_keys(self):
        """Should return all valid keys."""
        now = int(time.time())
        save_key(self.conn, generate_rsa_key(), now + 3600)
        save_key(self.conn, generate_rsa_key(), now + 7200)
        save_key(self.conn, generate_rsa_key(), now - 3600)  # expired

        keys = get_all_valid_keys(self.conn)
        self.assertEqual(len(keys), 2)

    def test_no_valid_key_returns_none(self):
        """Should return None when no valid key exists."""
        kid, key = get_valid_key(self.conn)
        self.assertIsNone(kid)
        self.assertIsNone(key)

    def test_no_expired_key_returns_none(self):
        """Should return None when no expired key exists."""
        kid, key = get_expired_key(self.conn)
        self.assertIsNone(kid)
        self.assertIsNone(key)


class TestIntToBase64URL(unittest.TestCase):
    """Test the integer to Base64URL conversion."""

    def test_known_value(self):
        """Should correctly encode a known integer."""
        result = int_to_base64url(65537)
        self.assertEqual(result, "AQAB")

    def test_large_number(self):
        """Should handle large numbers."""
        large_num = 2**2048 - 1
        result = int_to_base64url(large_num)
        self.assertIsInstance(result, str)
        self.assertTrue(len(result) > 0)


class TestRateLimiter(unittest.TestCase):
    """Test the rate limiter."""

    def test_allows_under_limit(self):
        """Should allow requests under the limit."""
        limiter = RateLimiter(max_requests=5, window=1)
        for _ in range(5):
            self.assertTrue(limiter.allow())

    def test_blocks_over_limit(self):
        """Should block requests over the limit."""
        limiter = RateLimiter(max_requests=3, window=1)
        for _ in range(3):
            limiter.allow()
        self.assertFalse(limiter.allow())

    def test_allows_after_window(self):
        """Should allow requests after the window expires."""
        limiter = RateLimiter(max_requests=2, window=0.1)
        limiter.allow()
        limiter.allow()
        self.assertFalse(limiter.allow())
        time.sleep(0.15)
        self.assertTrue(limiter.allow())


class TestServerEndpoints(unittest.TestCase):
    """Integration tests for HTTP endpoints."""

    @classmethod
    def setUpClass(cls):
        """Start the test server."""
        if os.path.exists(TEST_DB):
            os.remove(TEST_DB)
        conn = init_db(TEST_DB)
        MyServer.db_conn = conn
        MyServer.rate_limiter = RateLimiter()

        # Generate test keys
        now = int(time.time())
        save_key(conn, generate_rsa_key(), now + 3600)
        save_key(conn, generate_rsa_key(), now - 3600)

        cls.server = HTTPServer(("localhost", TEST_PORT), MyServer)
        cls.thread = threading.Thread(target=cls.server.serve_forever)
        cls.thread.daemon = True
        cls.thread.start()
        time.sleep(0.3)

    @classmethod
    def tearDownClass(cls):
        """Stop the test server."""
        cls.server.shutdown()
        cls.thread.join(timeout=5)
        MyServer.db_conn.close()
        if os.path.exists(TEST_DB):
            os.remove(TEST_DB)

    def test_jwks_endpoint(self):
        """GET /.well-known/jwks.json should return valid JWKS."""
        resp = requests.get(f"{BASE_URL}/.well-known/jwks.json")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertIn("keys", data)
        # Should only have non-expired keys
        for key in data["keys"]:
            self.assertIn("kid", key)
            self.assertIn("n", key)
            self.assertIn("e", key)
            self.assertEqual(key["alg"], "RS256")
            self.assertEqual(key["kty"], "RSA")

    def test_auth_endpoint_valid(self):
        """POST /auth should return a valid JWT."""
        resp = requests.post(f"{BASE_URL}/auth")
        self.assertEqual(resp.status_code, 200)
        token = resp.text
        # Should be a valid JWT format
        parts = token.split(".")
        self.assertEqual(len(parts), 3)

    def test_auth_endpoint_expired(self):
        """POST /auth?expired=true should return a JWT with expired key."""
        resp = requests.post(f"{BASE_URL}/auth?expired=true")
        self.assertEqual(resp.status_code, 200)
        token = resp.text
        parts = token.split(".")
        self.assertEqual(len(parts), 3)

    def test_auth_jwt_has_correct_kid(self):
        """JWT from /auth should have a kid header matching JWKS."""
        resp = requests.post(f"{BASE_URL}/auth")
        token = resp.text
        header = jwt.get_unverified_header(token)
        self.assertIn("kid", header)

        # Check kid matches one in JWKS
        jwks_resp = requests.get(f"{BASE_URL}/.well-known/jwks.json")
        jwks = jwks_resp.json()
        kids = [k["kid"] for k in jwks["keys"]]
        self.assertIn(header["kid"], kids)

    def test_register_endpoint(self):
        """POST /register should create user and return password."""
        payload = {
            "username": f"testuser_{uuid.uuid4().hex[:8]}",
            "email": f"test_{uuid.uuid4().hex[:8]}@example.com",
        }
        resp = requests.post(f"{BASE_URL}/register", json=payload)
        self.assertIn(resp.status_code, [200, 201])
        data = resp.json()
        self.assertIn("password", data)
        # Password should be a valid UUID
        try:
            uuid.UUID(data["password"], version=4)
        except ValueError:
            self.fail("Password is not a valid UUIDv4")

    def test_register_hashes_password(self):
        """Registered user should have an Argon2 hashed password."""
        username = f"hashtest_{uuid.uuid4().hex[:8]}"
        payload = {
            "username": username,
            "email": f"{username}@example.com",
        }
        resp = requests.post(f"{BASE_URL}/register", json=payload)
        self.assertIn(resp.status_code, [200, 201])
        password = resp.json()["password"]

        # Check database
        conn = MyServer.db_conn
        cursor = conn.cursor()
        cursor.execute(
            "SELECT password_hash FROM users WHERE username = ?", (username,)
        )
        row = cursor.fetchone()
        self.assertIsNotNone(row)
        # Verify it's an Argon2 hash
        self.assertTrue(row[0].startswith("$argon2"))
        # Verify the password matches the hash
        ph = PasswordHasher()
        self.assertTrue(ph.verify(row[0], password))

    def test_register_duplicate_username(self):
        """Registering with duplicate username should fail."""
        username = f"dupuser_{uuid.uuid4().hex[:8]}"
        payload = {
            "username": username,
            "email": f"{username}@example.com",
        }
        resp1 = requests.post(f"{BASE_URL}/register", json=payload)
        self.assertIn(resp1.status_code, [200, 201])

        payload2 = {
            "username": username,
            "email": f"{username}_2@example.com",
        }
        resp2 = requests.post(f"{BASE_URL}/register", json=payload2)
        self.assertEqual(resp2.status_code, 409)

    def test_register_missing_fields(self):
        """Registering with missing fields should fail."""
        resp = requests.post(f"{BASE_URL}/register", json={"username": "only_user"})
        self.assertEqual(resp.status_code, 400)

    def test_auth_logging(self):
        """Auth requests should be logged in auth_logs table."""
        conn = MyServer.db_conn
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM auth_logs")
        count_before = cursor.fetchone()[0]

        requests.post(f"{BASE_URL}/auth")

        cursor.execute("SELECT COUNT(*) FROM auth_logs")
        count_after = cursor.fetchone()[0]
        self.assertEqual(count_after, count_before + 1)

    def test_auth_logging_records_ip(self):
        """Auth log should contain the request IP."""
        requests.post(f"{BASE_URL}/auth")
        conn = MyServer.db_conn
        cursor = conn.cursor()
        cursor.execute(
            "SELECT request_ip FROM auth_logs ORDER BY id DESC LIMIT 1"
        )
        row = cursor.fetchone()
        self.assertIsNotNone(row)
        self.assertIn("127.0.0.1", row[0])

    def test_auth_with_username_logs_user_id(self):
        """Auth request with username should log user_id."""
        # Register a user first
        username = f"logtest_{uuid.uuid4().hex[:8]}"
        reg_payload = {
            "username": username,
            "email": f"{username}@example.com",
        }
        reg_resp = requests.post(f"{BASE_URL}/register", json=reg_payload)
        self.assertIn(reg_resp.status_code, [200, 201])

        # Auth with that username
        auth_payload = {"username": username}
        requests.post(f"{BASE_URL}/auth", json=auth_payload)

        # Check log
        conn = MyServer.db_conn
        cursor = conn.cursor()
        cursor.execute(
            "SELECT user_id FROM auth_logs ORDER BY id DESC LIMIT 1"
        )
        row = cursor.fetchone()
        self.assertIsNotNone(row[0])

    def test_unsupported_methods(self):
        """PUT, DELETE, PATCH, HEAD should return 405."""
        for method in ["put", "delete", "patch", "head"]:
            resp = getattr(requests, method)(f"{BASE_URL}/auth")
            self.assertEqual(resp.status_code, 405, f"{method.upper()} should return 405")

    def test_invalid_path_get(self):
        """GET to invalid path should return 405."""
        resp = requests.get(f"{BASE_URL}/invalid")
        self.assertEqual(resp.status_code, 405)

    def test_rate_limiter_integration(self):
        """Rate limiter should return 429 when limit exceeded."""
        # Reset rate limiter
        MyServer.rate_limiter = RateLimiter(max_requests=5, window=2)

        responses = []
        for _ in range(10):
            resp = requests.post(f"{BASE_URL}/auth")
            responses.append(resp.status_code)

        self.assertIn(429, responses)

        # Reset rate limiter for other tests
        MyServer.rate_limiter = RateLimiter()
        time.sleep(1)

    def test_rate_limited_requests_not_logged(self):
        """Rate-limited requests (429) should not be logged."""
        MyServer.rate_limiter = RateLimiter(max_requests=2, window=2)

        conn = MyServer.db_conn
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM auth_logs")
        count_before = cursor.fetchone()[0]

        # Send 5 requests, only 2 should succeed
        for _ in range(5):
            requests.post(f"{BASE_URL}/auth")

        cursor.execute("SELECT COUNT(*) FROM auth_logs")
        count_after = cursor.fetchone()[0]
        # Only 2 should have been logged (the successful ones)
        self.assertEqual(count_after - count_before, 2)

        # Reset rate limiter
        MyServer.rate_limiter = RateLimiter()
        time.sleep(1)


if __name__ == "__main__":
    unittest.main()
