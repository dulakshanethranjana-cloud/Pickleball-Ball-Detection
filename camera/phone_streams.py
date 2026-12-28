"""Phone-camera streaming helpers: official app links, LAN discovery and probing.

Supported phone-to-PC streaming paths
-------------------------------------
1. **Direct network MJPEG stream (recommended, no PC-side app needed)**
   * Android — *IP Webcam* (Pavel Khlebnikov): MJPEG at
     ``http://<phone-ip>:8080/video``.
   * Android / iPhone — *DroidCam* (Dev47Apps): WiFi video at
     ``http://<phone-ip>:4747/video`` (documented at https://droidcam.app/help/).
   These streams are opened directly by OpenCV, so two phones can stream
   simultaneously without any virtual-camera driver. The phone app still has to
   be installed and started by the user on the phone; mobile OSes never allow
   silent installation from a PC.
2. **USB / WiFi virtual webcam via the vendor's Windows client**
   * *DroidCam* Windows client or *Iriun Webcam* driver expose the phone as a
     DirectShow camera named e.g. "DroidCam Source 3" / "Iriun Webcam". Those
     devices are classified as ``phone`` by :mod:`camera.camera_detection` and
     can be selected in USB mode. The vendor client must be installed manually
     from the official link; this project never bundles or silently installs it.

No Android APK is redistributed in this ZIP: IP Webcam and DroidCam are
third-party proprietary apps whose APKs are not licensed for redistribution.
Official Google Play / Apple App Store links and QR codes are shipped instead
(see ``phone_setup/``).
"""
from __future__ import annotations

import ipaddress
import socket
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, asdict
from typing import Any, Iterable
from urllib.parse import urlsplit

# Official application download pages (verified 2026-12-28). Links only; no app
# binary or PC installer is bundled or downloaded silently by this project.
OFFICIAL_APPS: dict[str, dict[str, str]] = {
    "ip_webcam_android": {
        "name": "IP Webcam",
        "platform": "Android",
        "company": "Pavel Khlebnikov",
        "purpose": "Direct Wi-Fi MJPEG stream at http://<phone-ip>:8080/video (no PC client)",
        "url": "https://play.google.com/store/apps/details?id=com.pas.webcam",
        "qr": "phone_setup/qr/qr_android_ip_webcam.png",
    },
    "droidcam_android": {
        "name": "DroidCam Webcam & OBS Camera",
        "platform": "Android",
        "company": "Dev47Apps",
        "purpose": "Direct Wi-Fi stream at http://<phone-ip>:4747/video or USB/Wi-Fi virtual webcam via Windows client",
        "url": "https://play.google.com/store/apps/details?id=com.dev47apps.obsdroidcam",
        "qr": "phone_setup/qr/qr_android_droidcam.png",
    },
    "droidcam_ios": {
        "name": "DroidCam Webcam & OBS Camera",
        "platform": "iPhone / iPad",
        "company": "Dev47Apps",
        "purpose": "DroidCam iPhone app (direct WiFi video URL / virtual webcam with Windows client)",
        "url": "https://apps.apple.com/us/app/droidcam-webcam-obs-camera/id1510258102",
        "qr": "phone_setup/qr/qr_ios_droidcam.png",
    },
    "droidcam_windows": {
        "name": "DroidCam Windows Client",
        "platform": "Windows PC",
        "company": "Dev47Apps",
        "purpose": "Optional USB/Wi-Fi virtual webcam driver for DroidCam phones (install manually)",
        "url": "https://droidcam.app/windows/",
        "qr": "phone_setup/qr/qr_windows_droidcam.png",
    },
    "iriun_android": {
        "name": "Iriun 4K Webcam",
        "platform": "Android",
        "company": "Iriun Oy",
        "purpose": "Optional USB/Wi-Fi virtual webcam (needs Iriun Windows driver)",
        "url": "https://play.google.com/store/apps/details?id=com.jacksoftw.webcam",
        "qr": "phone_setup/qr/qr_android_iriun.png",
    },
    "iriun_ios": {
        "name": "Iriun Webcam for PC and Mac",
        "platform": "iPhone / iPad",
        "company": "Iriun Oy",
        "purpose": "Optional USB/Wi-Fi virtual webcam for iPhone (needs Iriun Windows driver)",
        "url": "https://apps.apple.com/us/app/iriun-webcam-for-pc-and-mac/id1439303579",
        "qr": "phone_setup/qr/qr_ios_iriun.png",
    },
    "iriun_windows": {
        "name": "Iriun Webcam for Windows",
        "platform": "Windows PC",
        "company": "Iriun Oy",
        "purpose": "Optional virtual webcam driver for Iriun phones (install manually)",
        "url": "https://iriun.com/",
        "qr": "phone_setup/qr/qr_windows_iriun.png",
    },
}

# Default direct-stream endpoints. Port 8080 is IP Webcam's documented MJPEG
# endpoint; port 4747 is DroidCam's documented `/video` endpoint.
PHONE_STREAM_PORTS: dict[int, str] = {8080: "IP Webcam", 4747: "DroidCam"}
PHONE_STREAM_PATHS: dict[int, str] = {8080: "/video", 4747: "/video"}
VIDEO_CONTENT_HINTS = ("multipart/x-mixed-replace", "image/jpeg", "image/jpg",
                       "video/", "application/octet-stream")


@dataclass
class PhoneStream:
    url: str
    host: str
    port: int
    app: str
    ok: bool
    status: str = ""
    content_type: str = ""
    error: str = ""
    configured: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _parse_host_port(url: str) -> tuple[str, int, str]:
    parts = urlsplit(url)
    scheme = (parts.scheme or "http").lower()
    host = parts.hostname or ""
    port = parts.port or (443 if scheme == "https" else 80)
    path = parts.path or "/"
    if parts.query:
        path += "?" + parts.query
    return host, int(port), scheme


def app_for_port(port: int) -> str:
    return PHONE_STREAM_PORTS.get(int(port), "Phone stream")


def default_stream_url(host: str, port: int) -> str:
    path = PHONE_STREAM_PATHS.get(int(port), "/video")
    return f"http://{host}:{int(port)}{path}"


def probe_phone_url(url: str, *, connect_timeout_s: float = 0.5,
                    read_timeout_s: float = 1.0) -> PhoneStream:
    """Check whether *url* is a live phone video stream (HTTP MJPEG or RTSP).

    Reads only the response headers of ``GET /video`` (or ``OPTIONS`` for RTSP);
    it does not download video frames. A camera app must be open and streaming
    on the phone for the port to answer. Never raises for network errors.
    """
    host, port, scheme = _parse_host_port(url)
    stream = PhoneStream(url=url, host=host, port=port, app=app_for_port(port), ok=False)
    if not host:
        stream.error = "invalid URL (missing host)"
        return stream
    if scheme not in ("http", "rtsp"):
        stream.error = f"unsupported URL scheme {scheme!r} (use http://<phone-ip>:<port>/video)"
        return stream
    sock: socket.socket | None = None
    try:
        sock = socket.create_connection((host, port), timeout=float(connect_timeout_s))
        sock.settimeout(float(read_timeout_s))
        if scheme == "rtsp":
            req = (f"OPTIONS {url} RTSP/1.0\r\nCSeq: 1\r\nUser-Agent: PickleballAI\r\n\r\n").encode()
        else:
            path = urlsplit(url).path or "/"
            if urlsplit(url).query:
                path += "?" + urlsplit(url).query
            req = (f"GET {path} HTTP/1.0\r\nHost: {host}:{port}\r\n"
                   "User-Agent: PickleballAI\r\nAccept: */*\r\nConnection: close\r\n\r\n").encode()
        sock.sendall(req)
        chunks = []
        try:
            while sum(len(c) for c in chunks) < 4096:
                data = sock.recv(2048)
                if not data:
                    break
                chunks.append(data)
                if b"\r\n\r\n" in b"".join(chunks):
                    break
        except socket.timeout:
            pass
        head = b"".join(chunks).decode("latin-1", errors="replace")
        lines = head.split("\r\n")
        status_line = lines[0] if lines else ""
        stream.status = status_line
        headers: dict[str, str] = {}
        for ln in lines[1:]:
            if ":" in ln:
                k, v = ln.split(":", 1)
                headers[k.strip().lower()] = v.strip()
        stream.content_type = headers.get("content-type", "")
        if scheme == "rtsp":
            if "RTSP/1.0 200" in status_line or "RTSP/1.0 2" in status_line:
                stream.ok = True
                stream.content_type = stream.content_type or "video/rtsp"
            else:
                stream.error = f"RTSP probe did not return 200 ({status_line or 'no response'})"
            return stream
        if not status_line.startswith("HTTP/"):
            stream.error = "not an HTTP response"
            return stream
        try:
            code = int(status_line.split()[1])
        except Exception:
            stream.error = f"malformed HTTP status line: {status_line[:60]!r}"
            return stream
        if not (200 <= code < 300):
            stream.error = f"HTTP {code}"
            return stream
        ct_low = stream.content_type.lower()
        if any(h in ct_low for h in VIDEO_CONTENT_HINTS):
            stream.ok = True
        else:
            stream.error = (f"HTTP {code} but not an MJPEG video stream "
                            f"(Content-Type: {stream.content_type or 'missing'})")
        return stream
    except socket.timeout:
        stream.error = f"connection timed out ({host}:{port})"
        return stream
    except OSError as exc:
        stream.error = f"{type(exc).__name__}: {exc}"
        return stream
    finally:
        if sock is not None:
            try:
                sock.close()
            except Exception:
                pass


def local_ipv4() -> str:
    """Best-effort local IPv4 address used to pick the LAN /24 to scan."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        # UDP connect performs no packet exchange; it only asks the OS for the
        # outbound interface address.
        s.connect(("192.168.1.1", 80))
        return str(s.getsockname()[0])
    except Exception:
        try:
            for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
                ip = info[4][0]
                if not ip.startswith("127."):
                    return ip
        except Exception:
            pass
        return ""
    finally:
        try:
            s.close()
        except Exception:
            pass


def subnet_hosts(local_ip: str, prefix: int = 24) -> list[str]:
    """Return host addresses of the local private /24 (or *prefix*) network."""
    if not local_ip:
        return []
    try:
        ip = ipaddress.ip_address(local_ip)
    except ValueError:
        return []
    if ip.is_loopback or ip.is_unspecified or not ip.is_private:
        return []
    try:
        net = ipaddress.ip_network(f"{local_ip}/{int(prefix)}", strict=False)
    except ValueError:
        return []
    if net.num_addresses > 1024:
        return []
    return [str(h) for h in net.hosts() if str(h) != str(ip)]


def discover_phone_streams(*, auto_discover: bool = True,
                           hosts: Iterable[str] | None = None,
                           streams: Iterable[str] | None = None,
                           ports: Iterable[int] | None = None,
                           scan_subnet: bool = True,
                           connect_timeout_s: float = 0.15,
                           probe_timeout_s: float = 0.8,
                           total_timeout_s: float = 3.0,
                           max_workers: int = 64,
                           local_ip: str | None = None,
                           subnet_prefix: int = 24,
                           probe_fn=probe_phone_url) -> list[PhoneStream]:
    """Discover phone camera streams on the LAN and/or explicit URLs.

    * Explicit ``streams`` URLs are always probed; failed explicit URLs are
      returned with ``ok=False`` so the caller can print a clear reason.
    * ``hosts`` plus the local private subnet are scanned on ``ports``
      (default 8080 IP Webcam, 4747 DroidCam) when ``auto_discover`` is true.
      Only responding video streams are returned from the automatic scan.
    """
    explicit_urls = [str(u).strip() for u in (streams or []) if str(u).strip()]
    port_list = [int(p) for p in (ports if ports is not None else PHONE_STREAM_PORTS.keys())]

    results: list[PhoneStream] = []
    seen_urls: set[str] = set()

    # Explicit URL entries (configured by the user) — include failures for diagnostics.
    for url in explicit_urls:
        if url in seen_urls:
            continue
        seen_urls.add(url)
        res = probe_fn(url, connect_timeout_s=connect_timeout_s, read_timeout_s=probe_timeout_s)
        res.configured = True
        results.append(res)

    if not auto_discover:
        return sorted(results, key=lambda r: (not r.ok, r.url))

    host_set: list[str] = []
    for h in (hosts or []):
        h = str(h).strip()
        if h and h not in host_set:
            host_set.append(h)
    if scan_subnet:
        lip = local_ip if local_ip is not None else local_ipv4()
        for h in subnet_hosts(lip, subnet_prefix):
            if h not in host_set:
                host_set.append(h)

    candidate_urls: list[str] = []
    for host in host_set:
        for port in port_list:
            url = default_stream_url(host, port)
            if url not in seen_urls:
                seen_urls.add(url)
                candidate_urls.append(url)

    if not candidate_urls:
        return sorted(results, key=lambda r: (not r.ok, r.url))

    workers = max(1, min(int(max_workers), len(candidate_urls)))
    executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="phone-scan")
    try:
        futures = {
            executor.submit(probe_fn, url, connect_timeout_s=connect_timeout_s,
                            read_timeout_s=probe_timeout_s): url
            for url in candidate_urls
        }
        # As-completed with a hard overall budget; automatic-scan failures are
        # intentionally dropped to keep the device report readable.
        for fut in as_completed(futures, timeout=float(total_timeout_s)):
            try:
                res = fut.result()
            except Exception:  # noqa: BLE001
                continue
            if res.ok:
                res.configured = False
                results.append(res)
    except Exception:
        # Timeout (or probe error): keep whatever completed already.
        pass
    finally:
        executor.shutdown(wait=False, cancel_futures=True)
    return sorted(results, key=lambda r: (not r.ok, r.configured is False, r.url))
