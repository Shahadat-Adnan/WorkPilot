"""
Read-only Supabase connectivity diagnostic for WorkPilot.

Loads the existing project .env without printing secrets, checks DNS,
then performs a one-row read against job_postings. It does not insert,
update, or delete any records.
"""
from __future__ import annotations

import os
import socket
import sys
from pathlib import Path
from urllib.parse import urlparse

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")

url = (os.getenv("SUPABASE_URL") or "").strip()
key = (os.getenv("SUPABASE_KEY") or "").strip()

if not url or not key:
    print("FAIL: SUPABASE_URL or SUPABASE_KEY is missing from the environment.")
    sys.exit(1)

parsed = urlparse(url)
host = parsed.hostname

if parsed.scheme != "https" or not host:
    print("FAIL: SUPABASE_URL must be a valid https:// project URL.")
    sys.exit(1)

print(f"Supabase host configured: {host}")

try:
    addresses = socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
except socket.gaierror as exc:
    print(f"DNS FAIL: Windows cannot resolve the Supabase host ({exc}).")
    print("Check the project status and compare SUPABASE_URL with Project Settings → API.")
    sys.exit(2)

unique_ips = sorted({item[4][0] for item in addresses})
print(f"DNS PASS: resolved to {', '.join(unique_ips)}")

try:
    from supabase import create_client

    client = create_client(url, key)
    response = (
        client.table("job_postings")
        .select("run_id")
        .limit(1)
        .execute()
    )
except Exception as exc:
    print(f"SUPABASE API FAIL: {type(exc).__name__}.")
    print("DNS works; check the exact Project URL, API key, table name, and table permissions.")
    sys.exit(3)

print(f"SUPABASE API PASS: read access confirmed; sample rows returned: {len(response.data or [])}.")
print("Diagnostic complete. No database records were changed.")
