"""Import a SimReady Central asset and, for legged robots, describe it well enough to train.

    simready_import.py <asset_url> [--assets-dir DIR] [--max-mb 600]

1. Asks SimReady Central for the package manifest of the asset (pinned to a revision).
2. Downloads every file of the package, keeping its folder structure, and checks sizes.
3. Opens the root USD and reads the robot from it: bodies, joints, limits, drive limits,
   mass, feet, the root body. Nothing is taken from a per-robot table.
4. For a four-legged robot, derives a standing pose and height from the joint limits and
   writes an entry to assets/registry.json. simready_tasks.py builds environments from it.
   Other assets (humanoids, arms, grippers, props) are downloaded and listed, with no task.

Run with the Isaac Lab python (needs pxr). Prints one JSON object.
"""
import argparse
import json
import math
import os
import re
import sys
import urllib.parse
import urllib.request
from pathlib import Path

SERVICE = os.environ.get("SIMREADY_SERVICE", "https://nvidia-simready-central.hf.space")
FOOT_RE = re.compile(r"foot|feet|toe|sole|ankle_roll|ankle$", re.I)


def fetch_json(url, timeout=120):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.load(r)


HF = "https://huggingface.co/datasets/"
_SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def _inside(base, path):
    """path, resolved, if it stays inside base; otherwise stop. The manifest comes from a
    remote service, so no name in it is allowed to place a file outside the asset folder."""
    base, p = Path(base).resolve(), Path(path).resolve()
    if base != p and base not in p.parents:
        raise SystemExit(json.dumps({"error": f"refused: the package lists a path outside its own folder ({path})"}))
    return p


def download(asset_url, assets_dir, max_mb):
    if not asset_url.startswith(HF):
        raise SystemExit(json.dumps({"error": "refused: assets are only imported from huggingface.co/datasets pages"}))
    man = fetch_json(f"{SERVICE}/download/asset?manifest_only=true&asset_url={urllib.parse.quote(asset_url, safe='')}")
    if man["total_size"] > max_mb * 1e6:
        raise SystemExit(json.dumps({"error": f"package is {man['total_size'] / 1e6:.0f} MB, over the {max_mb} MB limit",
                                     "fix": "pass a higher max_mb to import it anyway"}))
    m = re.search(r"^https://huggingface\.co/datasets/([^/]+)/([^/]+)/tree/([0-9a-f]{7,40})/(.*?)/?$", str(man.get("package_root", "")))
    if not m:
        raise SystemExit(json.dumps({"error": "refused: the package is not a pinned Hugging Face dataset folder"}))
    owner, dataset, rev, pkg = m.group(1), m.group(2), m.group(3), m.group(4)
    if not (_SAFE_NAME.match(owner) and _SAFE_NAME.match(dataset) and _SAFE_NAME.match(Path(pkg).name)):
        raise SystemExit(json.dumps({"error": "refused: unexpected characters in the package name"}))
    dest = _inside(assets_dir, Path(assets_dir) / owner / f"{Path(pkg).name}@{rev[:8]}")
    root_blob = man["package_root"].replace("/tree/", "/blob/").rstrip("/")
    for f in man["files"]:
        if not str(f["url"]).startswith(root_blob + "/"):      # every file must belong to this package
            raise SystemExit(json.dumps({"error": f"refused: the package lists a file from somewhere else ({f['url']})"}))
        rel = urllib.parse.unquote(f["url"][len(root_blob) + 1:])
        out = _inside(dest, dest / rel)
        out.parent.mkdir(parents=True, exist_ok=True)
        if not (out.exists() and out.stat().st_size == f["size"]):
            urllib.request.urlretrieve(f["url"].replace("/blob/", "/resolve/"), out)
        if out.stat().st_size != f["size"]:
            raise SystemExit(json.dumps({"error": f"size mismatch after download: {rel}"}))
    lic = None
    pj = dest / "com.nvidia.simready.packaging.json"
    if pj.exists():
        lic = json.loads(pj.read_text()).get("license")
    return {"owner": owner, "dataset": dataset, "revision": rev, "package": pkg, "dir": str(dest),
            "root_usd": str(_inside(dest, dest / man["root_path"])), "files": len(man["files"]),
            "megabytes": round(man["total_size"] / 1e6, 1), "license": lic,
            "source_url": asset_url}


def inspect(usd_path):
    from pxr import Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.Open(usd_path)
    root = stage.GetDefaultPrim()
    bodies, joints, art_root, mass = [], [], None, 0.0
    for p in stage.Traverse():
        if p.HasAPI(UsdPhysics.ArticulationRootAPI) and art_root is None:
            art_root = p
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            bodies.append(p.GetName())
            m = UsdPhysics.MassAPI(p).GetMassAttr().Get() if p.HasAPI(UsdPhysics.MassAPI) else None
            mass += float(m or 0.0)
        if p.IsA(UsdPhysics.RevoluteJoint):
            j = UsdPhysics.RevoluteJoint(p)
            b0 = [t.name for t in j.GetBody0Rel().GetTargets()]
            b1 = [t.name for t in j.GetBody1Rel().GetTargets()]
            drive = UsdPhysics.DriveAPI.Get(p, "angular")
            lo, hi = j.GetLowerLimitAttr().Get(), j.GetUpperLimitAttr().Get()
            joints.append({"name": p.GetName(), "axis": j.GetAxisAttr().Get(),
                           "parent": b0[0] if b0 else None, "child": b1[0] if b1 else None,
                           "lo": math.radians(lo) if lo is not None and abs(lo) < 1e4 else None,
                           "hi": math.radians(hi) if hi is not None and abs(hi) < 1e4 else None,
                           "max_force": (drive.GetMaxForceAttr().Get() if drive else None)})
    base = art_root.GetName() if art_root is not None and art_root.HasAPI(UsdPhysics.RigidBodyAPI) else (bodies[0] if bodies else None)
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    box = cache.ComputeWorldBound(root).ComputeAlignedRange()
    mpu = UsdGeom.GetStageMetersPerUnit(stage) or 1.0
    base_z = 0.0
    if art_root is not None:
        base_z = UsdGeom.Xformable(art_root).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation()[2]
    root_z = UsdGeom.Xformable(root).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation()[2]
    attr = root.GetAttribute("isaac:robotType")
    base_path = None                                    # the root body's path under the robot prim
    if art_root is not None and art_root.HasAPI(UsdPhysics.RigidBodyAPI):
        base_path = str(art_root.GetPath())[len(str(root.GetPath())) + 1:]
    return {"root_prim": str(root.GetPath()), "bodies": bodies, "joints": joints, "base_body": base,
            "base_path": base_path or base,
            "mass": round(mass, 3), "robot_type": (attr.Get() if attr and attr.HasValue() else None),
            "leg_drop": round((base_z - box.GetMin()[2]) * mpu, 4),
            # where the asset's own origin sits between its lowest and highest point [m]
            "below_origin": round((root_z - box.GetMin()[2]) * mpu, 4),
            "above_origin": round((box.GetMax()[2] - root_z) * mpu, 4),
            "size": [round((box.GetMax()[i] - box.GetMin()[i]) * mpu, 3) for i in range(3)]}


def describe(name, info, usd_path):
    """Derive what a walking task needs. Returns (entry, notes)."""
    notes = []
    feet = [b for b in info["bodies"] if FOOT_RE.search(b)]
    joints = info["joints"]
    if len(feet) != 4 or len(joints) < 8 or not info["base_body"]:
        kind = info.get("robot_type") or "this asset"
        return None, [f"imported and ready to load, but no training task was made: automatic tasks cover four-legged "
                      f"robots only ({kind}: {len(feet)} bodies named as feet, {len(joints)} revolute joints)"]
    by_child = {j["child"]: j for j in joints}
    fixed_parent = {}                                   # feet often hang off a fixed joint
    pose = {j["name"]: 0.0 for j in joints}
    knee_angles = []
    for foot in feet:
        chain, body, guard = [], foot, 0
        while body and guard < 40:                       # walk up from the foot to the base
            guard += 1
            j = by_child.get(body)
            if j is None:
                body = fixed_parent.get(body) or _parent_via_name(body, info["bodies"], by_child)
                continue
            chain.append(j)
            body = j["parent"]
        chain.reverse()
        knee = next((j for j in chain if j["lo"] is not None and j["hi"] is not None and (j["lo"] > 0.05 or j["hi"] < -0.05)), None)
        if knee is not None:
            k = knee["lo"] + 0.45 * (knee["hi"] - knee["lo"])
            pose[knee["name"]] = round(k, 3)
            knee_angles.append(abs(k))
            i = chain.index(knee)
            hip = next((j for j in reversed(chain[:i]) if j["axis"] == knee["axis"]), None)
            if hip is not None:                          # two equal links: thigh = -knee/2 keeps the foot under the hip
                h = -k / 2
                if hip["lo"] is not None and hip["hi"] is not None:
                    h = min(max(h, hip["lo"] * 0.9), hip["hi"] * 0.9)
                pose[hip["name"]] = round(h, 3)
    for j in joints:                                     # keep every default inside its limits
        if j["lo"] is not None and j["hi"] is not None and not (j["lo"] <= pose[j["name"]] <= j["hi"]):
            pose[j["name"]] = round((j["lo"] + j["hi"]) / 2, 3)
    bend = (sum(knee_angles) / len(knee_angles)) if knee_angles else 0.0
    height = round(max(0.05, info["leg_drop"] * math.cos(bend / 2)), 3)
    if not knee_angles:
        notes.append("no knee with a one-sided range found: the robot starts with straight legs")
    mass = info["mass"] or 10.0
    stiffness = round(min(max(2.0 * mass, 15.0), 200.0), 1)
    forces = [j["max_force"] for j in joints if j["max_force"]]
    common = _common_token(feet)
    entry = {"name": name, "trainable": True, "usd_path": usd_path, "base_body": info["base_body"],
             "base_path": info["base_path"],
             "feet_regex": f".*{common}.*" if common else "(" + "|".join(feet) + ")",
             "feet": feet, "standing_height": height, "default_joint_pos": pose,
             "stiffness": stiffness, "damping": round(stiffness / 40.0, 2),
             "effort_limit": round(min(forces), 2) if forces else None,
             "mass": mass, "robot_type": info["robot_type"], "joints": len(joints)}
    notes.append("gains are a mass-based starting point (stiffness = 2 x mass), not the maker's controller gains")
    return entry, notes


def describe_articulation(info):
    """What a scene needs to hold any articulated asset in its default pose: joint targets inside
    the limits, gains from the mass, and whether to pin its base (anything without feet)."""
    joints = info["joints"]
    pose = {}
    for j in joints:
        lo, hi = j["lo"], j["hi"]
        pose[j["name"]] = 0.0 if lo is None or hi is None or lo <= 0.0 <= hi else round((lo + hi) / 2, 3)
    mass = info["mass"] or 5.0
    stiffness = round(min(max(2.0 * mass, 15.0), 200.0), 1)
    forces = [j["max_force"] for j in joints if j["max_force"]]
    feet = [b for b in info["bodies"] if FOOT_RE.search(b)]
    return {"default_joint_pos": pose, "stiffness": stiffness, "damping": round(stiffness / 40.0, 2),
            "effort_limit": round(min(forces), 2) if forces else None,
            # each joint's own torque limit: a shoulder is far stronger than a wrist
            "effort_limits": {j["name"]: round(float(j["max_force"]), 2) for j in joints if j["max_force"]},
            "base_body": info["base_body"],
            "base_path": info["base_path"], "fixed_base": len(feet) < 2, "mass": mass, "joints": len(joints)}


def _parent_via_name(body, bodies, by_child):
    """A foot on a fixed joint has no revolute parent: fall back to the sibling body that shares its prefix."""
    prefix = re.split(r"[_\-]", body)[0]
    for cand in bodies:
        if cand != body and cand.startswith(prefix) and cand in by_child and re.search(r"shank|calf|shin|lower|ankle", cand, re.I):
            return cand
    return None


def _common_token(names):
    toks = [set(re.split(r"[_\-]", n)) for n in names]
    common = set.intersection(*toks) if toks else set()
    return max(common, key=len) if common else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("asset_url")
    ap.add_argument("--assets-dir", default=str(Path(__file__).resolve().parents[1] / "assets"))
    ap.add_argument("--max-mb", type=float, default=600)
    a = ap.parse_args()

    pkg = download(a.asset_url, a.assets_dir, a.max_mb)
    info = inspect(pkg["root_usd"])
    name = re.sub(r"[^A-Za-z0-9]", "", Path(pkg["package"]).name) or "Robot"
    entry, notes = describe(name, info, pkg["root_usd"])

    reg_path = Path(a.assets_dir) / "registry.json"
    reg = json.loads(reg_path.read_text()) if reg_path.exists() else {}
    record = {"name": name, "trainable": False, "usd_path": pkg["root_usd"]}
    if info["joints"]:                                  # any robot: enough to stand it in a scene
        record.update(describe_articulation(info))
        record["kind"] = "robot"
    else:
        record["kind"] = "prop"
        record["mass"] = info["mass"] or None
    if entry:                                           # four-legged: also enough to train it
        record.update(entry)
        record["fixed_base"] = False
    record.update({"below_origin": info["below_origin"], "above_origin": info["above_origin"],
                   "robot_type": info["robot_type"]})
    record.update({"license": pkg["license"], "owner": pkg["owner"], "source_url": pkg["source_url"],
                   "revision": pkg["revision"], "megabytes": pkg["megabytes"], "size_m": info["size"]})
    reg["robots"] = [r for r in reg.get("robots", []) if r.get("name") != name] + [record]
    reg_path.write_text(json.dumps(reg, indent=1))

    out = {"imported": name, "from": f"{pkg['owner']}/{pkg['dataset']}", "revision": pkg["revision"][:8],
           "license": pkg["license"], "megabytes": pkg["megabytes"], "files": pkg["files"],
           "root_usd": pkg["root_usd"], "robot_type": info["robot_type"], "mass_kg": info["mass"],
           "size_m": info["size"], "bodies": len(info["bodies"]), "revolute_joints": len(info["joints"]),
           "kind": record["kind"], "trainable": bool(entry), "notes": notes}
    if entry:
        out.update({"robot": name, "feet": entry["feet"], "base_body": entry["base_body"],
                    "standing_height_m": entry["standing_height"], "default_joint_pos": entry["default_joint_pos"],
                    "stiffness": entry["stiffness"], "damping": entry["damping"]})
    print(json.dumps(out))


if __name__ == "__main__":
    main()
