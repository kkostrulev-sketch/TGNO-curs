"""Рендер Mermaid-схемы в SVG/PNG через mermaid.ink (для документации)."""
from __future__ import annotations

import base64
import pathlib
import time

import httpx

ROOT = pathlib.Path(__file__).resolve().parents[1]
src = (ROOT / "docs" / "architecture.mmd").read_text(encoding="utf-8")
enc = base64.urlsafe_b64encode(src.encode("utf-8")).decode("ascii")

for attempt in range(3):
    r = httpx.get(f"https://mermaid.ink/img/{enc}?type=png&bgColor=FFFFFF", timeout=60.0, follow_redirects=True)
    print("img", attempt, r.status_code, len(r.content), r.headers.get("content-type"))
    if r.status_code == 200 and len(r.content) > 5000 and r.content[:4] == b"\x89PNG":
        (ROOT / "docs" / "architecture.png").write_bytes(r.content)
        break
    time.sleep(2)
