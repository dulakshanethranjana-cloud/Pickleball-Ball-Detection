#!/usr/bin/env python3
"""Generate the phone-app QR code PNGs and OFFICIAL_APPS.json in phone_setup/.

Only official store / vendor pages are encoded. This script requires the optional
build-time package `qrcode[pil]` (not needed at application runtime); the generated
PNG files are already committed in the ZIP so end users never need this script.

Run:  python tools/generate_phone_qr.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from camera.phone_streams import OFFICIAL_APPS  # noqa: E402


def main() -> int:
    try:
        import qrcode
    except Exception as exc:  # noqa: BLE001
        print(f"[error] qrcode is required to regenerate QR images: {exc}")
        print("        pip install qrcode[pil]")
        return 1
    qr_dir = ROOT / "phone_setup" / "qr"
    qr_dir.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for key, app in OFFICIAL_APPS.items():
        rel = app["qr"]
        out = ROOT / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        qr = qrcode.QRCode(version=None, error_correction=qrcode.constants.ERROR_CORRECT_M,
                           box_size=10, border=4)
        qr.add_data(app["url"])
        qr.make(fit=True)
        img = qr.make_image(fill_color="black", back_color="white")
        img.save(out)
        manifest[key] = {**app, "qr_exists": out.is_file()}
        print(f"generated {rel} -> {app['url']}")
    (ROOT / "phone_setup" / "OFFICIAL_APPS.json").write_text(
        json.dumps({"note": ("Official download pages only. No APK or installer binary is bundled; "
                             "mobile apps must be installed by the user from the store."),
                    "apps": manifest}, indent=2), encoding="utf-8")
    print("wrote phone_setup/OFFICIAL_APPS.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
