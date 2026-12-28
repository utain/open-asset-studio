"""Explicit single-image Rodin jobs. Never replay a generation or forward auth to a file host."""
from __future__ import annotations

import struct
import time
from contextlib import closing
from uuid import UUID

import httpx

from ..providers import PROVIDERS, ProviderError, Providers
from .base import MAX_DOWNLOAD, CloudRun

API = PROVIDERS["rodin"]["base"]["api"]
NOTICE = {"trial": "Rodin public trial (shared, rate limited). Use non-sensitive images for evaluation only.",
          "personal": "Rodin personal key. This can consume your credits."}


def check_base(p: Providers):
    if p.base("rodin") != API:
        raise ProviderError("Rodin requires its official API. Disable cloud mock and base URL overrides.", "input")


def test_key(p: Providers) -> dict:
    key = p.get_key("rodin")
    if not key or key == "vibecoding" or not p.cloud_allowed():
        return {"ok": False, "message": "Enable cloud and configure a personal Rodin key to test it.", "details": {}}
    check_base(p)
    try:
        res = httpx.get(API + "/check_balance", headers={"Authorization": f"Bearer {key}"},
                        follow_redirects=False, timeout=20)
        data = res.json() if res.status_code == 200 else {}
        ok = isinstance(data, dict) and not data.get("error") and isinstance(data.get("balance"), (int, float))
    except (httpx.HTTPError, httpx.InvalidURL, ValueError):
        ok = False
    return {"ok": ok, "message": "Key accepted." if ok else "Could not verify the Rodin key.", "details": {}}


def _wait(r, delay, deadline):
    if time.monotonic() + delay >= deadline:
        raise ProviderError("Rodin timed out. The remote job may still finish.", "timeout")
    r.ctx.cancel_event.wait(delay)
    r.check()


def _post(r, headers, path, deadline, **kwargs):
    # Only status and the file listing are safe to replay, once, within the polling deadline.
    for attempt in range(2):
        r.check()
        res = r.client.post(API + path, headers=headers, follow_redirects=False, **kwargs)
        code = res.status_code
        if path != "/rodin" and not attempt and (code == 429 or code >= 500):
            retry = res.headers.get("Retry-After", "")
            _wait(r, max(5, int(retry[:9])) if retry.isdecimal() else 5, deadline)
            continue
        if res.status_code != 201:
            kind = {401: "auth", 403: "auth", 429: "rate_limit"}.get(code, "provider")
            raise ProviderError(f"Rodin {path} returned HTTP {code}.", kind)
        data = res.json()
        if not isinstance(data, dict):
            raise ProviderError("Invalid Rodin response.", "provider")
        if data.get("error"):
            if data["error"] == "API_INSUFFICIENT_FUNDS":
                raise ProviderError("Rodin reported insufficient credits.", "billing")
            raise ProviderError(f"Rodin rejected {path}.", "provider")
        return data


def _download(r, url):
    # httpx.Client logs full URLs at INFO. Use an isolated transport with no auth, cookies or redirects.
    request = httpx.Request("GET", url, extensions={"timeout": httpx.Timeout(300, connect=20).as_dict()})
    path = r.out / "rodin.glb"
    with httpx.HTTPTransport() as transport, closing(transport.handle_request(request)) as response:
        if response.status_code != 200:
            raise ProviderError("Rodin GLB download failed. The link may have expired.", "provider")
        with path.open("wb") as output:
            for chunk in response.iter_bytes(1 << 20):
                r.check()
                if output.tell() + len(chunk) > MAX_DOWNLOAD:
                    raise ProviderError("Rodin GLB exceeds the download limit.", "provider")
                output.write(chunk)
    with path.open("rb") as source:
        if source.read(12) != struct.pack("<4sII", b"glTF", 2, path.stat().st_size):
            raise ProviderError("Invalid or truncated Rodin GLB.", "provider")
    r.add_file(path, "mesh", index=0)


def _generate(r, headers, image):
    deadline = time.monotonic() + 1800
    result = _post(r, headers, "/rodin", deadline, files={"images": ("concept.png", image, "image/png")},
                   data={"tier": r.remote(), "mesh_mode": "Raw", "quality": "low",
                         "geometry_file_format": "glb", "material": "PBR"})
    r.submitted = True
    task = str(UUID(result["uuid"]))
    r.request_ids.append(task)
    subscription = result["jobs"]["subscription_key"]
    ids = result["jobs"]["uuids"]
    if not isinstance(subscription, str) or not subscription.strip() or not isinstance(ids, list) or not ids:
        raise ProviderError("Missing Rodin job identifiers.", "provider")
    expected = {UUID(item) for item in ids}
    delay = 5
    while True:
        _wait(r, delay, deadline)
        jobs = _post(r, headers, "/status", deadline, json={"subscription_key": subscription})["jobs"]
        if not isinstance(jobs, list):
            raise ProviderError("Invalid Rodin job list.", "provider")
        done = set()
        for job in jobs:
            state = job["status"]
            if state == "Failed":
                raise ProviderError("Rodin generation failed.", "provider")
            if state == "Done":
                done.add(UUID(job["uuid"]))
            elif state not in ("Waiting", "Generating"):
                raise ProviderError("Unknown Rodin job state.", "provider")
        r.progress(0.1 + 0.8 * len(done & expected) / len(expected), "Rodin: generating mesh", stage="generating")
        if done == expected and len(jobs) == len(done):
            break
        delay = min(30, delay * 2)

    files = _post(r, headers, "/download", deadline, json={"task_uuid": task})["list"]
    for item in files:
        if item["name"].lower().endswith(".glb"):
            url = httpx.URL(item["url"])
            if url.scheme != "https" or not url.host or url.userinfo or url.fragment:
                raise ProviderError("Unsafe Rodin file URL.", "provider")
            r.progress(0.93, "Rodin: downloading GLB", stage="download")
            r.check()
            _download(r, url)
            return
    raise ProviderError("Rodin returned no GLB.", "provider")


def run(r: CloudRun):
    if r.pid != "rodin" or r.task != "shape" or len(r.inputs) != 1 or not r.images_in():
        raise ProviderError("Rodin requires one concept image.", "input")
    check_base(r.p)
    image, _ = r.read_input(r.images_in()[0], fmt="png")
    key = r.p.get_key("rodin") or "vibecoding"
    mode = "trial" if key == "vibecoding" else "personal"
    if (r.ctx.job.get("_rodin_mode") != mode or r.ctx.job.get("_rodin_revision") != r.p.rodin_revision
            or not r.p.upload_acknowledged("rodin") or not r.p.cloud_allowed()):
        raise ProviderError("Rodin settings changed. Review and confirm again.", "input")
    r.progress(0.03, NOTICE[mode], stage="submit")
    try:
        _generate(r, {"Authorization": f"Bearer {key}"}, image)
    except (ProviderError, httpx.HTTPError, httpx.InvalidURL, KeyError, ValueError, TypeError, AttributeError) as exc:
        # Never include the raw response, subscription key, signed URL or transport exception.
        error = exc if isinstance(exc, ProviderError) else ProviderError("Rodin request or response failed.", "provider")
        fix = ("Public trial limited or unavailable? Set your personal key in Providers and retry manually."
               if mode == "trial" else "Check the personal key and account before retrying. You may still be charged.")
        raise ProviderError(str(error), error.kind, fix) from None
