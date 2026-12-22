"""Shared helpers for seed.py and verify.py (standard library only).

Talks to the disposable Immich test server only (v4.0.1, the server baseline). `base_url()` refuses
anything that is not a loopback address so these scripts can never be pointed
at a real server by accident.
"""

from __future__ import annotations

import json
import os
import pathlib
import urllib.error
import urllib.parse
import urllib.request
import uuid

HERE = pathlib.Path(__file__).resolve().parent
STATE_DIR = HERE / ".state"
MANIFEST_PATH = STATE_DIR / "manifest.json"
GENERATED_DIR = STATE_DIR / "generated"

DOCKER_CONTEXT = "colima-immich-test"
COMPOSE_PROJECT = "skylab-immich-test"
SERVER_CONTAINER = "skylab-immich-server"
EXPECTED_VERSION = (4, 0, 1)

# Dummy credentials for the synthetic accounts. Not secrets.
PASSWORD = "skylab-test-password"
EMAIL_DOMAIN = "skylab.test"

# key, display name. `owner` is the first sign-up and therefore the admin.
USERS = [
    ("owner", "Olivia Owner"),
    ("alex", "Alex Partner"),
    ("blake", "Blake Partner"),
    ("casey", "Casey Hidden"),
    ("frankie", "Frankie Outgoing"),
    ("evan", "Evan Stranger"),
    ("dana", "Dana Solo"),
    # Shares with nobody: holds the labelled photographs of seed_relevance.py, so that what the
    # other tests count in owner's libraries stays as it is.
    ("riley", "Riley Relevance"),
]

# The CLIP model the test server searches with. A server upgraded from Immich v3 keeps the
# model it had (v4's migration "KeepClipModelForExistingInstances"), and that was v3's default;
# a new v4 server would start with another one (ViT-B-16-SigLIP2__webli). The test server is
# told to use the former, as the real server does unless its owner chose otherwise.
# relevance_eval.py measures with both.
CLIP_MODEL = "ViT-B-32__openai"

# What the owner account must (not) see in search results.
VISIBLE_TO_OWNER = ["owner", "alex", "blake"]
NEVER_VISIBLE_TO_OWNER = ["casey", "frankie", "evan", "dana", "riley"]


def email_for(key: str) -> str:
    return f"{key}@{EMAIL_DOMAIN}"


def read_dotenv() -> dict[str, str]:
    values: dict[str, str] = {}
    env_file = HERE / ".env"
    if env_file.exists():
        for line in env_file.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                values[k.strip()] = v.strip()
    return values


def base_url() -> str:
    url = os.environ.get("IMMICH_TEST_URL")
    if not url:
        port = read_dotenv().get("IMMICH_HOST_PORT", "2283")
        url = f"http://127.0.0.1:{port}"
    url = url.rstrip("/")
    host = urllib.parse.urlparse(url).hostname
    if host not in ("127.0.0.1", "localhost", "::1"):
        raise SystemExit(f"refusing to talk to non-loopback server {url!r}: this tooling is for the local test server only")
    return url


class ApiError(Exception):
    def __init__(self, method: str, path: str, status: int, body: str):
        super().__init__(f"{method} {path} -> HTTP {status}: {body[:500]}")
        self.status = status
        self.body = body


class Api:
    """Minimal Immich REST client. Auth is an API key or a session token."""

    def __init__(self, base: str, api_key: str | None = None, token: str | None = None):
        self.base = base.rstrip("/") + "/api"
        self.api_key = api_key
        self.token = token

    def _headers(self) -> dict[str, str]:
        headers = {"Accept": "application/json"}
        if self.api_key:
            headers["x-api-key"] = self.api_key
        elif self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        return headers

    def _send(self, method: str, path: str, data: bytes | None, headers: dict[str, str], timeout: float):
        req = urllib.request.Request(self.base + path, data=data, method=method, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read()
                status = resp.status
        except urllib.error.HTTPError as e:
            raise ApiError(method, path, e.code, e.read().decode("utf-8", "replace")) from None
        if not raw:
            return status, None
        return status, json.loads(raw)

    def call(self, method: str, path: str, body=None, query: dict | None = None, timeout: float = 120):
        if query:
            path = path + "?" + urllib.parse.urlencode(query)
        headers = self._headers()
        data = None
        if body is not None:
            data = json.dumps(body).encode()
            headers["Content-Type"] = "application/json"
        return self._send(method, path, data, headers, timeout)[1]

    def get(self, path: str, **query):
        return self.call("GET", path, query=query or None)

    def post(self, path: str, body=None, **kw):
        return self.call("POST", path, body=body, **kw)

    def put(self, path: str, body=None, **kw):
        return self.call("PUT", path, body=body, **kw)

    def upload_asset(self, filename: str, content: bytes, mime: str, fields: dict[str, str], sha1_hex: str | None = None):
        """POST /assets (multipart/form-data). Returns (http_status, {id, status})."""
        boundary = "----skylab" + uuid.uuid4().hex
        parts: list[bytes] = []
        for name, value in fields.items():
            parts.append(
                f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode()
            )
        parts.append(
            (
                f'--{boundary}\r\nContent-Disposition: form-data; name="assetData"; filename="{filename}"\r\n'
                f"Content-Type: {mime}\r\n\r\n"
            ).encode()
            + content
            + b"\r\n"
        )
        parts.append(f"--{boundary}--\r\n".encode())
        headers = self._headers()
        headers["Content-Type"] = f"multipart/form-data; boundary={boundary}"
        if sha1_hex:
            headers["x-immich-checksum"] = sha1_hex
        return self._send("POST", "/assets", b"".join(parts), headers, 300)


def login(base: str, key: str) -> dict:
    """POST /auth/login with the dummy credentials of a synthetic user."""
    return Api(base).post("/auth/login", {"email": email_for(key), "password": PASSWORD})


def load_manifest() -> dict:
    if not MANIFEST_PATH.exists():
        raise SystemExit(f"{MANIFEST_PATH} not found: run seed.py first")
    return json.loads(MANIFEST_PATH.read_text())
