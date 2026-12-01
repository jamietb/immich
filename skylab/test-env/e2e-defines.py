#!/usr/bin/env python3
"""Writes the --dart-define-from-file JSON for the simulator test from the manifest.

Usage: python3 e2e-defines.py > .state/e2e-defines.json
Only dummy test-server values are written; .state/ is not committed.
"""
import json
import pathlib

manifest = json.loads((pathlib.Path(__file__).resolve().parent / ".state" / "manifest.json").read_text())
users = manifest["users"]
print(json.dumps({
    "SKYLAB_E2E_SERVER": manifest["server"]["url"],
    "SKYLAB_E2E_EMAIL": users["owner"]["email"],
    "SKYLAB_E2E_PASSWORD": users["owner"]["password"],
    **{f"SKYLAB_E2E_{key.upper()}_ID": users[key]["id"] for key in ("owner", "alex", "blake", "casey")},
}, indent=2))
