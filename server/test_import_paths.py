"""Offline check that the importer refuses a manifest that points outside the asset folder
or at another site. No network: the manifest and the downloads are faked."""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lab"))
import simready_import as imp  # noqa: E402

ROOT = "https://huggingface.co/datasets/acme/assets/tree/0123456789abcdef/robot_a"
BLOB = ROOT.replace("/tree/", "/blob/")
ASSET = BLOB + "/robot_a.usd"


def run(manifest, asset=ASSET):
    tmp = Path(tempfile.mkdtemp())
    imp.fetch_json = lambda url, timeout=120: manifest
    imp.urllib.request.urlretrieve = lambda url, out: Path(out).write_bytes(b"x")
    try:
        imp.download(asset, tmp / "assets", 600)
        outside = [p for p in tmp.rglob("*") if p.is_file() and (tmp / "assets") not in p.parents]
        return "ok" if not outside else "ESCAPED"
    except SystemExit as e:
        return "refused" if "refused" in str(e) else f"stopped: {e}"


def man(**kw):
    m = {"total_size": 1, "package_root": ROOT, "root_path": "robot_a.usd",
         "files": [{"url": BLOB + "/robot_a.usd", "size": 1}]}
    m.update(kw)
    return m


cases = [
    ("a normal package is imported", man(), ASSET, "ok"),
    ("a file path that climbs out is refused", man(files=[{"url": BLOB + "/../../../../evil.sh", "size": 1}]), ASSET, "refused"),
    ("an encoded climbing path is refused", man(files=[{"url": BLOB + "/%2e%2e/%2e%2e/%2e%2e/evil.sh", "size": 1}]), ASSET, "refused"),
    ("a file from another site is refused", man(files=[{"url": "https://example.com/evil.usd", "size": 1}]), ASSET, "refused"),
    ("a root path that climbs out is refused", man(root_path="../../../etc/passwd"), ASSET, "refused"),
    ("a package root on another site is refused", man(package_root="https://example.com/datasets/a/b/tree/0123456789abcdef/x"), ASSET, "refused"),
    ("an asset link on another site is refused", man(), "https://example.com/x.usd", "refused"),
]
bad = 0
for name, m, asset, want in cases:
    got = run(m, asset)
    if got != want:
        bad += 1
        print(f"  FAIL  {name}: got {got}, want {want}")
print(json.dumps({"cases": len(cases), "failed": bad}))
sys.exit(1 if bad else 0)
