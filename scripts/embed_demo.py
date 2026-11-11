#!/usr/bin/env python3
"""Embed demo/session_demo.jsonl into dashboard.html so the page replays it offline.

Usage: python3 scripts/embed_demo.py

Also refuses to embed a trace that contains an absolute home-directory path or
other obviously private strings, since the dashboard ships to public users.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "demo" / "session_demo.jsonl"
PAGE = ROOT / "dashboard.html"
BLOCKED = ("/home/", "/Users/", "C:\\Users", "api_key", "sk-", "Bearer ")

text = DEMO.read_text(encoding="utf-8")
for needle in BLOCKED:
    if needle in text:
        sys.exit(f"refusing to embed: demo trace contains {needle!r}")
if "</script" in text.lower():
    sys.exit("refusing to embed: trace contains a closing script tag")

page = PAGE.read_text(encoding="utf-8")
pattern = re.compile(r'(<script id="demo-data" type="text/plain">)(.*?)(</script>)', re.S)
if not pattern.search(page):
    sys.exit("dashboard.html has no demo-data script element")
PAGE.write_text(pattern.sub(lambda m: m.group(1) + "\n" + text + m.group(3), page), encoding="utf-8")
print(f"embedded {len(text.splitlines())} turn line(s), {len(text)} bytes")
