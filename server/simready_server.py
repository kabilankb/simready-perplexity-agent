#!/usr/bin/env python3
"""SimReady Perplexity Agent: the local server behind the MCP tools.

One prompt in Perplexity becomes: find the robot on NVIDIA SimReady Central, import it,
build the environment that was described, pick a training configuration by short trials,
train, and check the result. This server does the deterministic work for each step.

    GET  /status                      is a GPU job running
    GET  /assets/search?q=&limit=     search SimReady Central            (online)
    GET  /assets                      robots imported on this machine
    GET  /envs                        environments built so far
    GET  /presets                     the PPO configurations the trials choose between
    GET  /algorithm?env=              progress / result of the trials for an environment
    GET  /training[?log=]             metrics of the running or latest training run
    GET  /runs  /checkpoints?env=     past runs, trained checkpoints
    GET  /trail                       the newest recording as one motion-trail picture
    GET  /scenes  /scene/report?scene=   scenes built so far; a scene's test result and picture
    POST /scene/plan  {robot, props, robot_on_furniture, pins}   what each word would become; downloads nothing (online)
    POST /scene/build {robot, props, robot_on_furniture, scene, remove, pins}   any robot + props, laid out (online if not imported)
    POST /scene/test {scene, steps}   launch it, hold the robot's pose, check the physics
    POST /scene/view {scene}          launch it with the live web viewer
    POST /assets/import {url}         download a package and read the robot    (online)
    POST /setup {robot, terrain, max_speed, pushes}   search + import + build, in one call
    POST /envs/create {robot, terrain, max_speed, pushes}
    POST /algorithm/pick {env, trial_iterations}
    POST /train {env, iterations, num_envs, preset, checkpoint}
    POST /record {env, checkpoint, steps}
    POST /stop

Standard library only. One GPU job at a time. Listens on 127.0.0.1.
"""
import base64
import json
import os
import re
import signal
import subprocess
import tempfile
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote_plus, urlencode

ROOT = Path(os.environ.get("SIMREADY_AGENT_DIR", Path(__file__).resolve().parents[1]))
LAB = ROOT / "lab"
ASSETS_DIR = Path(os.environ.get("SIMREADY_ASSETS", ROOT / "assets"))
REGISTRY = ASSETS_DIR / "registry.json"
LOG_DIR = ROOT / "runs"
RESULTS_DIR = Path(os.environ.get("SIMREADY_RESULTS", "~/simready-results")).expanduser()
SERVICE = os.environ.get("SIMREADY_SERVICE", "https://nvidia-simready-central.hf.space")
HOST = os.environ.get("SIMREADY_HOST", "127.0.0.1")
PORT = int(os.environ.get("SIMREADY_PORT", "5571"))
# Host headers this server answers to. Anything else is a request aimed at another name
# that resolved here (DNS rebinding) and is refused.
LOCAL_NAMES = {"127.0.0.1", "localhost", "[::1]", HOST}
# Assets are only ever imported from Hugging Face dataset pages, which is where SimReady
# Central lists them.
ASSET_URL = re.compile(r"^https://huggingface\.co/datasets/[\w.-]+/[\w.-]+/(blob|resolve|tree)/[\w./%@+-]+$")


def _find_isaac_lab():
    """SIMREADY_LAB_DIR if set; otherwise the first Isaac Lab checkout that has a uv .venv."""
    if os.environ.get("SIMREADY_LAB_DIR"):
        return Path(os.environ["SIMREADY_LAB_DIR"]).expanduser()
    found = [Path(d).expanduser() for d in ("~/IsaacLab", "~/IsaacLab-main", "~/projects/isaac-sim/IsaacLab-develop")
             if (Path(d).expanduser() / "source" / "isaaclab").is_dir()]
    return next((d for d in found if (d / ".venv" / "bin" / "python").exists()), found[0] if found else Path("~/IsaacLab").expanduser())


LAB_DIR = _find_isaac_lab()
LAB_PYTHON = Path(os.environ.get("SIMREADY_LAB_PYTHON") or (LAB_DIR / ".venv" / "bin" / "python"))
os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")

# The algorithm is PPO (RSL-RL), the one Isaac Lab ships for massively parallel locomotion.
# What is worth choosing between is its configuration, so the trials compare these.
PRESETS = {
    "compact": {"what": "PPO, 3x128 network. Isaac Lab's choice for flat ground: fastest to train.",
                "overrides": ["agent.actor.hidden_dims=[128,128,128]", "agent.critic.hidden_dims=[128,128,128]"]},
    "wide": {"what": "PPO, 512-256-128 network. Isaac Lab's choice for rough terrain: more capacity.",
             "overrides": ["agent.actor.hidden_dims=[512,256,128]", "agent.critic.hidden_dims=[512,256,128]"]},
    "wide_steady": {"what": "PPO, 512-256-128 network with half the exploration bonus: steadier, slower to explore.",
                    "overrides": ["agent.actor.hidden_dims=[512,256,128]", "agent.critic.hidden_dims=[512,256,128]",
                                  "agent.algorithm.entropy_coef=0.005"]},
}


class Refused(RuntimeError):
    """A request that cannot be done, with a message meant for the user."""


# --------------------------------------------------------------------------- registry
_reg_lock = threading.Lock()


def registry():
    try:
        return json.loads(REGISTRY.read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def save_registry(reg):
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    REGISTRY.write_text(json.dumps(reg, indent=1))


def robots():
    return registry().get("robots", [])


def envs():
    return registry().get("envs", [])


def env_by_id(env_id):
    return next((e for e in envs() if e["id"] == env_id), None)


# --------------------------------------------------------------------------- SimReady Central
SEARCH_WAIT = float(os.environ.get("SIMREADY_SEARCH_WAIT", "15"))
_SEARCH = {"quick_until": 0.0, "limited": False}


def _fetch_json(url, wait):
    """GET with a limit on the WHOLE request. urlopen's own timeout only limits each read,
    so a server that trickles its answer could hold a request for minutes."""
    box = {}

    def run():
        try:
            with urllib.request.urlopen(url, timeout=wait) as r:
                box["ok"] = json.load(r)
        except Exception as e:
            box["err"] = e

    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(wait)
    if "ok" in box:
        return box["ok"]
    raise box.get("err") or TimeoutError(f"no complete answer within {wait:g} s")


def search(query, limit=5, file_name=None):
    """The one call that sends anything out: the search words go to NVIDIA's public catalog.
    file_name narrows it to files whose name matches a wildcard, e.g. '*so101*'."""
    params = {"description": query, "limit": max(1, min(int(limit), 10)), "return_metadata": "true"}
    if file_name:
        params["file_name"] = file_name
    # The full answer (maker, type, joints) can be slow when the catalogue is busy. Ask for it
    # with a short wait, then fall back to the quick answer: names and links only.
    hits, last = None, None
    tries = [({"return_root_prims": "true"}, SEARCH_WAIT), ({}, SEARCH_WAIT), ({}, SEARCH_WAIT)]
    if time.time() < _SEARCH["quick_until"]:
        tries = tries[1:]          # the full answer just timed out: do not wait for it again yet
    for extra, wait in tries:
        try:
            hits = _fetch_json(f"{SERVICE}/search?" + urlencode({**params, **extra}), wait)
            _SEARCH["limited"] = not extra
            break
        except Exception as e:  # timeout, DNS, connection reset, 5xx
            last = e
            if extra:
                _SEARCH["quick_until"] = time.time() + 600
    if hits is None:
        raise Refused(f"NVIDIA SimReady Central ({SERVICE}) did not answer: {type(last).__name__}: {last}. "
                      "This machine's server is running; check the internet connection and try again. "
                      "Assets that are already imported still work without it.")
    out = []
    for h in hits:
        props = ((h.get("root_prims") or [{}])[0].get("properties") or {})
        m = re.search(r"/datasets/([^/]+)/([^/]+)/blob/([0-9a-f]+)/(.*)$", h.get("url", ""))
        joints = props.get("isaac:physics:robotJoints")
        out.append({"name": props.get("simready_metadata_asset_name") or (Path(m.group(4)).stem if m else None),
                    "by": props.get("simready_metadata_author") or (m.group(1) if m else None),
                    "type": props.get("isaac:robotType") or props.get("simready_metadata_asset_type"),
                    "license": props.get("simready_metadata_asset_license"),
                    "mass_kg": round(float(props["simready_metadata_mass"]), 2) if props.get("simready_metadata_mass") else None,
                    "joints": len(joints.split(",")) if joints else None,
                    "size_m": _extents(props.get("simready_metadata_asset_extents")),
                    "category": props.get("simready_metadata_category"),
                    "url": h.get("url")})
    return out


def _extents(s):
    """'(0.6, 1.2, 0.44)' from the catalogue -> [0.6, 1.2, 0.44] (metres, Z up), or None."""
    try:
        v = [round(float(x), 3) for x in re.findall(r"[-\d.eE]+", str(s or ""))]
        return v if len(v) == 3 and all(0 < x < 100 for x in v) else None
    except ValueError:
        return None


def _validator():
    """NVIDIA's simready-validate CLI (github.com/NVIDIA/simready-foundation), if installed."""
    cands = [os.environ.get("SIMREADY_VALIDATE"), "~/simready-foundation/.venv/bin/simready-validate",
             "~/projects/isaac-sim/simready-foundation/.venv/bin/simready-validate"]
    return next((p for p in (Path(c).expanduser() for c in cands if c) if p.exists()), None)


# The profile each kind of asset is checked against. "baseline" is the version the catalogue's
# assets were published for; "latest" is the newest, stricter one, reported for information.
VALIDATE_PROFILES = {"prop": [("Robotics-Prop", "4.0.0", "baseline"), ("Robotics-Prop", None, "latest")],
                     "robot": [("Robot-Body", None, "latest")]}


def validate_asset(name):
    """Check an imported asset against NVIDIA's SimReady profiles."""
    a = next((r for r in robots() if r["name"].lower() == str(name or "").lower()), None)
    if a is None:
        w = _norm(name or "")
        a = next((r for r in robots() if w and w in _norm(r["name"])), None)
    if a is None:
        raise Refused(f"'{name}' is not imported; imported: {[r['name'] for r in robots()]}")
    cli = _validator()
    if cli is None:
        raise Refused("the SimReady validator is not installed on this machine. Install it with: "
                      "uv venv ~/simready-foundation/.venv --python 3.12 && uv pip install --python "
                      "~/simready-foundation/.venv/bin/python simready-validate simready-foundation-tier-core usd-core")
    # Assets are stored here as "<folder>@<revision>". The specification's folder-naming rule
    # (NP.003) would fail on that "@", which is this tool's doing and not the asset's, so the
    # file is checked through a link that carries the asset's original folder name.
    import tempfile
    usd, tmp = Path(a["usd_path"]), None
    root = next((p for p in usd.parents if "@" in p.name), None)
    if root is not None:
        tmp = tempfile.TemporaryDirectory(prefix="simready-validate-")
        link = Path(tmp.name) / root.name.split("@")[0]
        link.symlink_to(root, target_is_directory=True)
        usd = link / usd.relative_to(root)
    results = []
    for profile, version, role in VALIDATE_PROFILES["robot" if a.get("kind") == "robot" else "prop"]:
        cmd = [str(cli), "--profile", profile] + (["--version", version] if version else []) + [str(usd)]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        lines = (r.stdout + r.stderr).splitlines()
        head = next((l for l in lines if "[PASSED]" in l or "[FAILED]" in l), None)
        if head is None:
            results.append({"profile": profile, "version": version, "role": role,
                            "error": " ".join(lines[-2:])[-300:] or "the validator printed nothing"})
            continue
        blocking = sorted({q for l in lines if "(blocking)" in l for q in re.findall(r"'([^']+)'", l)})
        m = re.search(r"\] (\S+) v(\S+)", head)
        results.append({"profile": m.group(1) if m else profile, "version": m.group(2) if m else version, "role": role,
                        "passed": "[PASSED]" in head, "blocking_requirements": blocking,
                        "optional_notes": sum(1 for l in lines if "nonblocking" in l)})
    if tmp is not None:
        tmp.cleanup()
    base = next((x for x in results if x.get("role") == "baseline"), results[0])
    return {"asset": a["name"], "kind": a.get("kind"), "validator": "simready-validate (NVIDIA SimReady Foundation)",
            "results": results,
            "summary": (f"{a['name']} " + ("passes" if base.get("passed") else "does not pass")
                        + f" {base.get('profile')} v{base.get('version')}"),
            "note": "This is a static check of the USD file against NVIDIA's specification. It is separate from "
                    "test_scene, which runs the physics. An asset can fail the newest profile and still simulate."}


def import_asset(url, max_mb=600):
    url = str(url)
    if not ASSET_URL.match(url) or ".." in url:
        raise Refused("that is not a SimReady asset link: it must be a huggingface.co/datasets/... page from search_assets")
    try:
        max_mb = min(max(float(max_mb), 1.0), 5000.0)
    except (TypeError, ValueError):
        max_mb = 600
    if not LAB_PYTHON.exists():
        raise Refused(f"Isaac Lab python not found at {LAB_PYTHON}; set SIMREADY_LAB_DIR or SIMREADY_LAB_PYTHON")
    r = subprocess.run([str(LAB_PYTHON), str(LAB / "simready_import.py"), url, "--assets-dir", str(ASSETS_DIR),
                        "--max-mb", str(max_mb)], capture_output=True, text=True, timeout=1500)
    try:
        return json.loads((r.stdout.strip().splitlines() or [""])[-1])
    except json.JSONDecodeError:
        raise Refused(f"import failed: {(r.stderr or r.stdout).strip()[-400:]}")


# --------------------------------------------------------------------------- environments
def create_env(robot, terrain="flat", max_speed=1.0, pushes=True):
    rob = next((r for r in robots() if r["name"].lower() == str(robot).lower()), None)
    if rob is None:
        raise Refused(f"robot '{robot}' is not imported; imported: {[r['name'] for r in robots()]}")
    if not rob.get("trainable"):
        raise Refused(f"{rob['name']} was imported but cannot be trained: environments cover four-legged robots only")
    terrain = str(terrain or "flat").lower()
    if terrain not in ("flat", "rough"):
        raise Refused("terrain must be 'flat' or 'rough'")
    speed = float(max_speed or 1.0)
    if not 0.2 <= speed <= 3.0:
        raise Refused("max_speed must be between 0.2 and 3.0 m/s")
    pushes = bool(pushes)
    env_id = f"SimReady-{rob['name']}-{terrain.capitalize()}"
    if abs(speed - 1.0) > 1e-6:
        env_id += f"-{speed:g}mps".replace(".", "p")
    if not pushes:
        env_id += "-NoPush"
    env = {"id": env_id, "robot": rob["name"], "terrain": terrain, "max_speed": speed, "pushes": pushes}
    with _reg_lock:
        reg = registry()
        old = next((e for e in reg.get("envs", []) if e["id"] == env_id), {})
        env.update({k: old[k] for k in ("preset", "trials") if k in old})    # keep an earlier choice
        reg["envs"] = [e for e in reg.get("envs", []) if e["id"] != env_id] + [env]
        save_registry(reg)
    return env


def setup(robot, terrain="flat", max_speed=1.0, pushes=True):
    """One call from one prompt: find the robot (locally, else on SimReady Central), import it,
    and build the environment that was described."""
    steps, found = [], next((r for r in robots() if r["name"].lower() == str(robot).lower()), None)
    alternatives = []
    if found is None:
        # a bare model name ("X30") searches poorly on its own, so say what kind of thing it is
        query = robot if re.search(r"robot|quadruped|legged|dog", str(robot), re.I) else f"{robot} quadruped robot"
        hits = search(query, 8)
        steps.append(f"searched SimReady Central for '{query}': {len(hits)} results")
        words = re.sub(r"[^a-z0-9]", "", str(robot).lower())
        pick = next((h for h in hits if h["name"] and re.sub(r"[^a-z0-9]", "", h["name"].lower()) in words), None) \
            or next((h for h in hits if (h.get("type") or "").lower() == "quadruped"), None)
        alternatives = [f"{h['name']} ({h.get('type')}, {h.get('by')})" for h in hits if h is not pick]
        if pick is None:
            raise Refused(f"no four-legged robot found for '{robot}'. Results: {alternatives}")
        imp = import_asset(pick["url"])
        if imp.get("error"):
            raise Refused(imp["error"])
        steps.append(f"imported {imp['imported']} ({imp['megabytes']} MB, licence {imp['license']}) from {imp['from']}")
        if not imp.get("trainable"):
            raise Refused(f"{imp['imported']} was imported, but {imp['notes'][0]}. Other results: {alternatives}")
        found = next(r for r in robots() if r["name"] == imp["imported"])
    else:
        steps.append(f"{found['name']} was already imported")
    env = create_env(found["name"], terrain, max_speed, pushes)
    steps.append(f"built environment {env['id']}")
    default = "wide" if env["terrain"] == "rough" else "compact"
    return {"env": env["id"], "robot": found["name"], "by": found.get("owner"), "license": found.get("license"),
            "mass_kg": found.get("mass"), "joints": found.get("joints"), "feet": found.get("feet"),
            "standing_height_m": found.get("standing_height"),
            "terrain": env["terrain"], "max_speed_mps": env["max_speed"], "pushes": env["pushes"],
            "algorithm": f"PPO (RSL-RL), configuration '{env.get('preset') or default}'"
                         + ("" if env.get("preset") else " by default; pick_algorithm tests the alternatives"),
            "steps": steps, "other_results": alternatives[:5],
            "notes": ["gains are a mass-based starting point, not the maker's controller gains"]}


# --------------------------------------------------------------------------- scenes
def _norm(s):
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


NUMBER_WORDS = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "pair": 2, "couple": 2}
SURFACE_WORDS = ("table", "bench", "workbench", "desk", "counter", "cart", "stand", "pedestal")
ROBOT_TYPES = re.compile(r"manipulator|robot|quadruped|humanoid|gripper|arm|legged|mobile", re.I)
FILLER = {"a", "an", "the", "of", "with", "and", "some", "on", "in", "small", "big", "large", "little"}
MAX_PROPS = 12


def parse_item(words):
    """'3 red apples' / 'three x apple' -> ('red apple', 3). Counts 1 to 6."""
    s = str(words).strip()
    m = re.match(r"^\s*(\d+|" + "|".join(NUMBER_WORDS) + r")\s*(?:x\s+|of\s+)?(.+)$", s, re.I)
    if not m:
        return s, 1
    n = NUMBER_WORDS.get(m.group(1).lower()) or int(m.group(1))
    rest = m.group(2).strip()
    if n > 1:      # 'boxes' -> 'box', 'apples' -> 'apple'; leave 'glass' alone
        if re.search(r"(ss|x|z|ch|sh)es$", rest):
            rest = rest[:-2]
        elif re.search(r"[^s]s$", rest):
            rest = rest[:-1]
    return rest, max(1, min(n, 6))


GENERIC = {"arm", "robot", "robotic"}       # words that say what kind of thing, not which one


def _tokens(words, robot=False):
    t = [t for t in re.split(r"[^a-z0-9]+", str(words).lower()) if len(t) >= 2 and t not in FILLER]
    specific = [x for x in t if x not in GENERIC]
    return specific if (robot and specific) else t


def _has(t, n):
    """A word of the request in a normalised asset name, allowing 'wooden' ~ 'wood', 'apples' ~ 'apple'."""
    return t in n or (len(t) >= 5 and t[-2:] in ("en", "ed", "es") and t[:-2] in n) or \
        (len(t) >= 4 and t.endswith("s") and t[:-1] in n)


def _height(size):
    return size[2] if size else None


def resolve(words, is_robot, surface_for_robot=False):
    """Decide which asset the words mean, WITHOUT downloading anything.
    Returns {status, pick, alternatives, why}. status: imported | exact | likely | guess.
      exact  : a model number in the words matches, or every word is in the asset's name
      likely : most of the words are in the name and the kind of thing fits
      guess  : the catalogue's best hit, but the name does not say it is what was asked
    surface_for_robot: the asset is the table or bench a robot arm works at, so a working
    height (0.6 to 1.1 m) beats a coffee table."""
    w = _norm(words)
    tokens = _tokens(words, robot=is_robot)
    local_models = [m for m in (_norm(t) for t in re.split(r"\s+", str(words)))
                    if re.search(r"\d", m) and re.search(r"[a-z]", m) and len(m) >= 2]
    for r in robots():
        n = _norm(r["name"])
        by_model = local_models and any(re.search(re.escape(m) + r"(?!\d)", n) for m in local_models)
        if n and (n == w or by_model or (len(w) >= 4 and (w in n or n in w)) or (tokens and all(_has(t, n) for t in tokens))):
            if (r.get("kind") == "robot") == bool(is_robot):
                return {"status": "imported", "pick": {"name": r["name"], "type": r.get("kind"), "size_m": r.get("size_m"),
                                                       "license": r.get("license"), "imported": True},
                        "alternatives": [], "why": f"{r['name']} is already on this machine"}
    query = words if (not is_robot or ROBOT_TYPES.search(str(words))) else f"{words} robot"
    # A model name ("SO-101", "X30") is matched against file names first: the description
    # search alone returned a different maker's arm for "SO-101".
    models = [m for m in (_norm(t) for t in re.split(r"\s+", str(words)))
              if re.search(r"\d", m) and re.search(r"[a-z]", m) and len(m) >= 2]
    hits, seen = [], set()
    for m in models:
        hits += search(query, 6, file_name=f"*{m}*")
    hits += search(query, 8)
    hits = [h for h in hits if not (h["url"] in seen or seen.add(h["url"]))]
    if not hits:
        raise Refused(f"nothing found on SimReady Central for '{words}'")

    def is_robotlike(h):
        return bool(h.get("joints")) or bool(ROBOT_TYPES.search(str(h.get("type") or "")))

    def has_model(n):
        # 'g1' must not match inside '2fg14': the model number may not run on into more digits
        return any(re.search(re.escape(m) + r"(?!\d)", n) for m in models)

    if is_robot:
        robots_only = [h for h in hits if is_robotlike(h)]
        if not robots_only:
            raise Refused(f"no robot found on SimReady Central for '{words}'. Results were not robots: "
                          + ", ".join(f"{h['name']} ({h.get('type')})" for h in hits[:5]))
        hits = robots_only

    def score(h):
        n = _norm(h.get("name") or "") + _norm(h.get("url", "").rsplit("/", 1)[-1])
        cover = sum(_has(t, n) for t in tokens) / len(tokens) if tokens else 0.0
        s = 2.0 * cover
        if models and has_model(n):
            s += 3.0
        s += 1.0 if is_robotlike(h) == bool(is_robot) else -2.0     # a robot for a robot, a prop for a prop
        hgt = _height(h.get("size_m"))
        if surface_for_robot and hgt:
            s += 1.0 if 0.6 <= hgt <= 1.1 else (-1.0 if hgt < 0.5 else 0.0)
        return s, cover

    ranked = sorted(hits, key=lambda h: -score(h)[0])
    pick = ranked[0]
    _, cover = score(pick)
    n = _norm(pick.get("name") or "") + _norm(pick.get("url", "").rsplit("/", 1)[-1])
    if models and not has_model(n):
        # never swap in a different model for the one that was named
        raise Refused(f"'{words}' was not found on SimReady Central. Closest results: "
                      + ", ".join(f"{h['name']} ({h.get('type')}, {h.get('by')})" for h in ranked[:5]))
    if is_robot and not is_robotlike(pick):
        raise Refused(f"no robot found for '{words}'. Closest results: "
                      + ", ".join(f"{h['name']} ({h.get('type')})" for h in ranked[:5]))
    status = "exact" if (models or cover == 1.0) else ("likely" if cover >= 0.5 else "guess")
    why = {"exact": "the name matches what was asked",
           "likely": "most of the words are in the name",
           "guess": "the catalogue's best hit; its name does not confirm it is what was asked"}[status]
    hgt = _height(pick.get("size_m"))
    if surface_for_robot and hgt:
        why += f"; {hgt:.2f} m high" + (", a working height for an arm" if 0.6 <= hgt <= 1.1 else ", low for an arm to work at")
    slim = lambda h: {k: h.get(k) for k in ("name", "by", "type", "size_m", "mass_kg", "license", "url")}
    return {"status": status, "pick": slim(pick), "alternatives": [slim(h) for h in ranked[1:4]], "why": why}


def _import_pick(res, words):
    """Import what resolve() chose (or nothing, if it is already here). Returns (record, how)."""
    p = res["pick"]
    if p.get("imported"):
        return next(r for r in robots() if r["name"] == p["name"]), p["name"] + " was already imported"
    imp = import_asset(p["url"])
    if imp.get("error"):
        raise Refused(imp["error"])
    rec = next(r for r in robots() if r["name"] == imp["imported"])
    note = {"exact": "", "likely": f" (closest match for '{words}')",
            "guess": f" (NOT an exact match for '{words}': the catalogue's best hit)"}.get(res["status"], "")
    return rec, f"imported {imp['imported']} ({imp['megabytes']} MB, licence {imp['license']}) from {imp['from']}{note}"


def _pinned(url, words):
    """A choice the user made from plan_scene's alternatives: import exactly that link."""
    if not ASSET_URL.match(str(url)) or ".." in str(url):
        raise Refused(f"the link chosen for '{words}' is not a SimReady asset link from plan_scene or search_assets")
    for r in robots():
        if r.get("source_url") == url:
            return {"status": "imported", "pick": {"name": r["name"], "imported": True}, "alternatives": [], "why": "chosen by the user"}
    return {"status": "exact", "pick": {"name": Path(str(url)).stem, "url": url}, "alternatives": [], "why": "chosen by the user"}


def find_or_import(words, is_robot, surface_for_robot=False, url=None):
    res = _pinned(url, words) if url else resolve(words, is_robot, surface_for_robot)
    rec, how = _import_pick(res, words)
    return rec, how, res


def _surface_index(items_words, robot_on_furniture):
    """Which prop (if any) is the work surface, judged from the words before anything is fetched."""
    for i, w in enumerate(items_words):
        if any(s in str(w).lower() for s in SURFACE_WORDS):
            return i
    return None


def plan_scene(robot, props=None, robot_on_furniture=False, pins=None):
    """What build_scene would use for each part of the request, decided from the catalogue's
    names, types and sizes. Downloads nothing. Lists alternatives where the match is not exact."""
    pins = pins or {}
    items = [parse_item(p) for p in (props or [])]
    if sum(n for _, n in items) > MAX_PROPS:
        raise Refused(f"at most {MAX_PROPS} objects in one scene")
    surf = _surface_index([w for w, _ in items], robot_on_furniture)
    out = {"robot": {"asked": robot, **(_pinned(pins[robot], robot) if robot in pins else resolve(robot, True))}, "props": []}
    for i, (words, n) in enumerate(items):
        r = _pinned(pins[words], words) if words in pins else resolve(words, False, surface_for_robot=(i == surf))
        out["props"].append({"asked": words, "count": n, "role": "work surface" if i == surf else "object", **r})
    unsure = [x["asked"] for x in [out["robot"]] + out["props"] if x["status"] == "guess"]
    out["ready"] = not unsure
    out["confirm"] = (f"not sure about: {', '.join(unsure)}. Ask the user to pick one of the alternatives "
                      "(pass its url in build_scene's pins) or to describe it differently.") if unsure else \
        "every item matched; build_scene will use exactly these"
    out["downloads"] = "none: nothing was downloaded. build_scene imports what is not already on this machine."
    return out


def build_scene(robot=None, props=None, robot_on_furniture=None, scene=None, remove=None, pins=None):
    """Any robot plus any props, laid out so they do not overlap:
    furniture (anything over half a metre) stands on the floor, small things go on top of it,
    and the robot stands beside it, or on it when asked.

    props: the user's words, one entry per kind of object; a count may lead ('3 apples').
    scene: change an existing scene instead of starting over: keep its robot and objects,
           drop the ones named in remove, add props.
    pins:  {words: url} choices the user made from plan_scene's alternatives."""
    steps, matched, pins = [], [], (pins or {})
    if not isinstance(pins, dict):
        raise Refused("pins must map the words of an item to the url chosen for it")
    keep = []                                   # (asset name, count) kept from an earlier scene
    if scene:
        old = scene_by_id(scene)
        if old is None:
            raise Refused(f"unknown scene {scene}; built so far: {[s['id'] for s in registry().get('scenes', [])]}")
        robot = robot or old["robot"]
        robot_on_furniture = old.get("robot_on_furniture", False) if robot_on_furniture is None else robot_on_furniture
        steps.append(f"started from scene {scene}")
        drop = [_tokens(w) for w in (remove or [])]
        removed = []
        for p in old["props"]:
            n = _norm(p["name"])
            if any(t and all(_has(x, n) for x in t) for t in drop):
                removed.append(p["name"])
                continue
            keep.append(p["name"])
        for name in dict.fromkeys(removed):
            k = removed.count(name)
            steps.append(f"removed {name}" + (f" ({k} of them)" if k > 1 else ""))
        missing = [w for w, t in zip(remove or [], drop) if not any(all(_has(x, _norm(p["name"])) for x in t) for p in old["props"])]
        if missing:
            steps.append(f"nothing in the scene matched: {', '.join(missing)}")
    if not robot:
        raise Refused("name the robot, or give the scene to change")
    rob, how, res = find_or_import(robot, True, url=pins.get(robot))
    steps.append(how)
    matched.append({"asked": robot, "got": rob["name"], "match": res["status"], "why": res["why"],
                    **({"alternatives": res["alternatives"]} if res["status"] in ("guess", "likely") else {})})
    if rob.get("kind") != "robot":
        raise Refused(f"{rob['name']} has no joints, so it cannot be the robot of a scene; use it as a prop")
    wanted = [parse_item(p) for p in (props or [])]
    if len(keep) + sum(n for _, n in wanted) > MAX_PROPS:
        raise Refused(f"at most {MAX_PROPS} objects in one scene")
    has_surface = any(max(a.get("size_m") or [0]) >= 0.5 for a in robots() if a["name"] in keep)
    surf = None if has_surface else _surface_index([w for w, _ in wanted], robot_on_furniture)
    items = [next(a for a in robots() if a["name"] == k) for k in keep]
    for i, (words, n) in enumerate(wanted):
        a, how, res = find_or_import(words, False, surface_for_robot=(i == surf), url=pins.get(words))
        steps.append(how + (f", {n} of them" if n > 1 else ""))
        matched.append({"asked": words, "got": a["name"], "count": n, "match": res["status"], "why": res["why"],
                        **({"alternatives": res["alternatives"]} if res["status"] in ("guess", "likely") else {})})
        items += [a] * n
    robot_on_furniture = bool(robot_on_furniture)
    def half(a):
        s = a.get("size_m") or [0.2, 0.2, 0.2]
        return s[0] / 2, s[1] / 2

    def height(a):
        return a.get("below_origin", 0.0) + a.get("above_origin", 0.0)

    # furniture: wide enough to put things on and tall enough to be a surface
    furniture = next((a for a in items if max(a.get("size_m") or [0]) >= 0.5 and height(a) >= 0.3), None)
    base_r = min(0.3, min(rob.get("size_m") or [0.3, 0.3]) / 2)       # footprint of the robot's base
    reach_r = min(0.6, max((rob.get("size_m") or [0.4, 0.4])[:2]) / 2)  # how far its body extends
    floor_z = (rob["standing_height"] + 0.03) if rob.get("trainable") else rob.get("below_origin", 0.0) + 0.005
    on_top = False
    if furniture:
        hx, hy = half(furniture)
        top = height(furniture)
        if robot_on_furniture and 2 * base_r + 0.1 <= 2 * hx and 2 * base_r + 0.1 <= 2 * hy:
            on_top = True
        elif robot_on_furniture:
            steps.append(f"{rob['name']} is too big to stand on {furniture['name']}, so it stands beside it")
        fx = 0.0 if on_top else round(reach_r + hx + 0.25, 3)        # in front of a robot on the floor
        # on the furniture: towards one end, but never past the edge
        robot_pos = [round(fx - min(hx - base_r - 0.05, 0.45), 3), 0.0, round(top + rob.get("below_origin", 0.0) + 0.005, 4)] \
            if on_top else [0.0, 0.0, round(floor_z, 4)]
    else:
        robot_pos = [0.0, 0.0, round(floor_z, 4)]
    placed = []
    # Small things go in a row. A robot on the furniture whose default pose lies along the
    # furniture (longer in x than in y, like a UR10e stretched out) would have them dropped on its
    # own arm, so for it they go in a lane beside the arm, towards the camera.
    rs = rob.get("size_m") or [0.3, 0.3, 0.3]
    lane = on_top and rs[0] > rs[1]
    rob_hy = rs[1] / 2
    cursor_top = (robot_pos[0] + base_r + 0.12) if on_top else ((fx - hx + 0.12) if furniture else 0.0)
    if lane:
        cursor_top = fx - hx + 0.05
    cursor_floor = base_r + 0.15
    furniture_done = False
    for a in items:
        if a is furniture and not furniture_done:
            furniture_done = True
            placed.append({"name": a["name"], "pos": [fx, 0.0, round(a.get("below_origin", 0.0), 4)], "static": True})
            continue
        ax, ay = half(a)
        y_lane = -(rob_hy + 0.05 + ay)
        fits_lane = lane and abs(y_lane) + ay <= hy - 0.03 and cursor_top + 2 * ax <= fx + hx - 0.03
        if fits_lane:
            pos = [round(cursor_top + ax, 3), round(y_lane, 3), round(top + a.get("below_origin", 0.0) + 0.02, 4)]
            cursor_top += 2 * ax + 0.08
        elif furniture and not lane and cursor_top + 2 * ax <= fx + hx - 0.03:
            pos = [round(cursor_top + ax, 3), 0.0, round(top + a.get("below_origin", 0.0) + 0.02, 4)]
            cursor_top += 2 * ax + 0.08
        else:
            if furniture:
                why = "there is no room beside the robot's arm on" if lane else "it does not fit on"
                steps.append(f"{a['name']}: {why} {furniture['name']}, so it is on the floor")
            pos = [round(cursor_floor + ax, 3), (0.0 if not furniture else round(-(hy + 0.35), 3)),
                   round(a.get("below_origin", 0.0) + 0.02, 4)]
            cursor_floor += 2 * ax + 0.1
        placed.append({"name": a["name"], "pos": pos, "static": False, "mass": a.get("mass") or 0.2})
    # a camera that frames what was placed, however small
    by_name = {a["name"]: a for a in items}
    pts = [(robot_pos, reach_r, rob.get("above_origin", 0.3))] + \
          [(p["pos"], max(half(by_name[p["name"]])), by_name[p["name"]].get("above_origin", 0.1)) for p in placed]
    cx = (min(p[0] - r for p, r, _ in pts) + max(p[0] + r for p, r, _ in pts)) / 2
    cy = (min(p[1] - r for p, r, _ in pts) + max(p[1] + r for p, r, _ in pts)) / 2
    span = max(0.45, max(p[0] + r for p, r, _ in pts) - min(p[0] - r for p, r, _ in pts),
               max(p[1] + r for p, r, _ in pts) - min(p[1] - r for p, r, _ in pts))
    ztop = max(p[2] + up for p, _, up in pts)
    dist = 1.1 * span + 0.35
    view = {"lookat": [round(cx, 3), round(cy, 3), round(0.6 * ztop, 3)],
            "eye": [round(cx + 0.35 * dist, 3), round(cy - dist, 3), round(0.6 * ztop + 0.65 * dist, 3)]}
    with _reg_lock:
        reg = registry()
        same = next((s for s in reg.get("scenes", []) if s["robot"] == rob["name"]
                     and [p["name"] for p in s["props"]] == [p["name"] for p in placed]
                     and s.get("robot_on_furniture") == on_top), None)
        sid = same["id"] if same else f"SimReady-Scene-{rob['name']}-{len(reg.get('scenes', [])) + 1}"
        scene = {"id": sid, "robot": rob["name"], "robot_pos": robot_pos, "props": placed, "robot_on_furniture": on_top,
                 "view": view}
        reg["scenes"] = [s for s in reg.get("scenes", []) if s["id"] != sid] + [scene]
        save_registry(reg)
    steps.append(f"built scene {sid}")
    return {"scene": sid, "robot": {"name": rob["name"], "at": robot_pos, "joints": rob.get("joints"),
                                    "base": "pinned in place" if rob.get("fixed_base") else "free to move",
                                    "license": rob.get("license")},
            "props": [{"name": p["name"], "at": p["pos"], "kind": "fixed furniture" if p["static"] else "loose object",
                       "license": next((a.get("license") for a in items if a["name"] == p["name"]), None)} for p in placed],
            "matched": matched, "steps": steps,
            "next": "test_scene runs the physics check; view_scene opens the live viewer"}


def scene_by_id(sid):
    return next((s for s in registry().get("scenes", []) if s["id"] == sid), None)


def scene_report_path(sid):
    return LOG_DIR / f"scene_{re.sub(r'[^A-Za-z0-9]', '_', sid)}.json"


def test_scene(sid, steps=300):
    if scene_by_id(sid) is None:
        raise Refused(f"unknown scene {sid}; built so far: {[s['id'] for s in registry().get('scenes', [])]}")
    if not LAB_PYTHON.exists():
        raise Refused(f"Isaac Lab python not found at {LAB_PYTHON}")
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    out = scene_report_path(sid)
    out.unlink(missing_ok=True)
    return start_job("scene-test", sid, [str(LAB_PYTHON), str(LAB / "scene_test.py"), "--task", sid, "--steps",
                                         str(int(steps)), "--out", str(out), "--video", f"--video_length={int(steps)}"])


def view_scene(sid):
    if scene_by_id(sid) is None:
        raise Refused(f"unknown scene {sid}")
    info = start_job("scene-view", sid, [str(LAB_PYTHON), str(LAB / "scene_test.py"), "--task", sid, "--steps", "1000000",
                                         "--out", str(LOG_DIR / "scene_view.json"), "--viz", "viser"])
    info["viewer_url"] = f"http://localhost:{os.environ.get('SIMREADY_VISER_PORT', '8013')}"
    info["note"] = "runs until stop_job"
    return info


def scene_report(sid):
    """The test's numbers turned into checks, with a still picture of the settled scene."""
    p = scene_report_path(sid)
    if not p.exists():
        raise Refused(f"{sid} has not been tested yet")
    r = json.loads(p.read_text())
    scene = scene_by_id(sid) or {}
    names = {f"prop_{i}": pr["name"] for i, pr in enumerate(scene.get("props", []))}
    checks = [{"check": "the scene loads in the simulator", "passed": bool(r.get("loaded")),
               "detail": r.get("error") or f"loaded in {r.get('load_seconds')} s"}]
    if r.get("loaded"):
        rb = r.get("robot", {})
        checks.append({"check": "nothing blew up (all positions stay finite)", "passed": bool(r.get("finite")),
                       "detail": f"{r.get('steps')} steps simulated"})
        drop = (rb.get("start_height_m") or 0) - (rb.get("lowest_height_m") or 0)
        # a pinned arm should hold its pose closely; a free-standing legged robot settles onto its legs
        pinned = next((a.get("fixed_base") for a in robots() if a["name"] == scene.get("robot")), False)
        held = (rb.get("worst_joint_error_rad") or 9) < (0.2 if pinned else 0.5) \
            and drop < 0.5 * max(rb.get("start_height_m") or 0, 0.2)
        checks.append({"check": "the robot holds its default pose", "passed": bool(held),
                       "detail": f"largest joint error {rb.get('worst_joint_error_rad')} rad; base went from "
                                 f"{rb.get('start_height_m')} m to {rb.get('end_height_m')} m"})
        for k, v in (r.get("props") or {}).items():
            ok = v.get("moved_m") is not None and v["moved_m"] < 0.1
            checks.append({"check": f"{names.get(k, k)} stays where it was put", "passed": bool(ok),
                           "detail": f"moved {v.get('moved_m')} m while settling"})
    out = {"scene": sid, "verdict": "PASS" if all(c["passed"] for c in checks) else "FAIL", "checks": checks,
           "robot_joints": len(r.get("robot_joints") or []), "seconds": r.get("seconds")}
    vids = sorted((LAB_DIR / "logs" / "simready_scene" / sid).rglob("*.mp4"), key=lambda v: v.stat().st_mtime) \
        if (LAB_DIR / "logs" / "simready_scene" / sid).exists() else []
    if vids and r.get("loaded"):
        jpg = Path(tempfile.gettempdir()) / f"simready_scene_{os.getpid()}.jpg"
        fr = subprocess.run([str(LAB_PYTHON), str(LAB / "frame.py"), str(vids[-1]), str(jpg)],
                            capture_output=True, text=True, timeout=120)
        if fr.returncode == 0:
            # copies with plain names in one folder, so the result is easy to open
            import shutil
            RESULTS_DIR.mkdir(parents=True, exist_ok=True)
            pic, vid = RESULTS_DIR / f"{sid}.jpg", RESULTS_DIR / f"{sid}.mp4"
            shutil.copyfile(jpg, pic)
            shutil.copyfile(vids[-1], vid)
            out["picture"], out["video"] = str(pic), str(vid)
            out["image_jpeg_base64"] = base64.b64encode(jpg.read_bytes()).decode()
    return out


# --------------------------------------------------------------------------- jobs
job = {"process": None, "pid": None, "kind": None, "label": None, "start_time": None, "log_file": None}
TRIALS = {"status": "idle"}


def job_running():
    p = job["process"]
    if p is None:
        return False
    if p.poll() is not None:
        job["process"] = None
        return False
    return True


def busy():
    return job_running() or TRIALS.get("status") == "running"


def start_job(kind, label, cmd):
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_file = LOG_DIR / f"{kind}_{label}_{int(time.time())}.log"
    with open(log_file, "w") as lf:
        try:
            proc = subprocess.Popen(cmd, cwd=str(LAB_DIR), stdout=lf, stderr=subprocess.STDOUT)
        except OSError as e:
            raise Refused(f"could not launch {cmd[0]}: {e.strerror or e}")
    job.update(process=proc, pid=proc.pid, kind=kind, label=label, start_time=time.time(), log_file=str(log_file))
    return {"status": "started", "kind": kind, "env": label, "log": log_file.name}


def stop_job():
    TRIALS["cancel"] = True
    if not job_running():
        return {"status": "no job running"}
    p = job["process"]
    p.send_signal(signal.SIGTERM)
    try:
        p.wait(timeout=15)
    except subprocess.TimeoutExpired:
        p.kill()
    job["process"] = None
    return {"status": "stopped", "kind": job["kind"], "env": job["label"]}


def lab_cmd(verb, env_id, extra):
    if not LAB_PYTHON.exists():
        raise Refused(f"Isaac Lab python not found at {LAB_PYTHON}; set SIMREADY_LAB_DIR or SIMREADY_LAB_PYTHON")
    return [str(LAB_PYTHON), str(LAB / "launch.py"), verb, "--rl_library", "rsl_rl", f"--task={env_id}"] + extra


def default_preset(env):
    return env.get("preset") or ("wide" if env["terrain"] == "rough" else "compact")


def train(env_id, iterations=600, num_envs=4096, preset=None, checkpoint=None):
    env = env_by_id(env_id)
    if env is None:
        raise Refused(f"unknown environment {env_id}; built so far: {[e['id'] for e in envs()]}")
    preset = preset or default_preset(env)
    if preset not in PRESETS:
        raise Refused(f"unknown configuration '{preset}'; choose from {list(PRESETS)}")
    extra = [f"--num_envs={int(num_envs)}", f"--max_iterations={int(iterations)}"]
    if checkpoint:
        extra.append(f"--checkpoint={resolve_checkpoint(env_id, checkpoint)}")
    info = start_job("train", env_id, lab_cmd("train", env_id, extra + PRESETS[preset]["overrides"]))
    info.update({"algorithm": "PPO (RSL-RL)", "configuration": preset, "robots": int(num_envs),
                 "iterations": int(iterations)})
    return info


def pick_algorithm(env_id, trial_iterations=80, num_envs=4096):
    """Train each PPO configuration for a short while and keep the one that learned most."""
    env = env_by_id(env_id)
    if env is None:
        raise Refused(f"unknown environment {env_id}; built so far: {[e['id'] for e in envs()]}")
    TRIALS.clear()
    TRIALS.update(status="running", env=env_id, trial_iterations=int(trial_iterations), results=[], current=None,
                  cancel=False, started=time.time())

    def run():
        for name, preset in PRESETS.items():
            if TRIALS.get("cancel"):
                break
            TRIALS["current"] = name
            t0 = time.time()
            try:
                info = start_job("trial", f"{env_id}_{name}", lab_cmd("train", env_id, [
                    f"--num_envs={int(num_envs)}", f"--max_iterations={int(trial_iterations)}",
                    f"--run_name=trial_{name}"] + preset["overrides"]))
                job["process"].wait()
                m = parse_training_log(LOG_DIR / info["log"])
            except Exception as e:      # one failed trial must not lose the others
                m = {"error": str(e)}
            TRIALS["results"].append({"configuration": name, "what": preset["what"],
                                      "mean_reward": m.get("mean_reward"), "fell_over": m.get("fell_over"),
                                      "mean_episode_length": m.get("mean_episode_length"),
                                      "iterations": m.get("iteration"), "seconds": round(time.time() - t0),
                                      "error": (m.get("error") or "")[-200:] or None})
        done = [r for r in TRIALS["results"] if r["mean_reward"] is not None and not r["error"]]
        TRIALS["current"] = None
        if TRIALS.get("cancel") or not done:
            TRIALS["status"] = "cancelled" if TRIALS.get("cancel") else "failed"
            return
        best = max(done, key=lambda r: (r["mean_reward"], -(r["fell_over"] or 0)))
        # A winner only means something if somebody learned. If every configuration still falls
        # in nearly every episode, the differences are noise: say so and keep the default.
        learned = [r for r in done if (r["fell_over"] if r["fell_over"] is not None else 1.0) < 0.9]
        if not learned:
            fallback = "wide" if env["terrain"] == "rough" else "compact"
            best = next((r for r in done if r["configuration"] == fallback), best)
            TRIALS.update(status="done", winner=best["configuration"], conclusive=False,
                          why=f"no configuration learned to stay up within {trial_iterations} iterations, so the trials "
                              f"cannot tell them apart; keeping Isaac Lab's default for {env['terrain']} terrain. "
                              f"Run longer trials, or train and judge the result")
        else:
            TRIALS.update(status="done", winner=best["configuration"], conclusive=True,
                          why=f"highest mean reward after {trial_iterations} iterations ({best['mean_reward']})")
        with _reg_lock:
            reg = registry()
            for e in reg.get("envs", []):
                if e["id"] == env_id:
                    e["preset"], e["trials"] = best["configuration"], TRIALS["results"]
            save_registry(reg)

    threading.Thread(target=run, daemon=True).start()
    return {"status": "started", "env": env_id, "testing": list(PRESETS), "trial_iterations": int(trial_iterations),
            "note": "takes a few minutes; ask for the algorithm report when it is done"}


def algorithm_report(env_id=None):
    if TRIALS.get("status") in ("running", "done", "failed", "cancelled") and (not env_id or TRIALS.get("env") == env_id):
        out = {k: TRIALS.get(k) for k in ("status", "env", "current", "results", "winner", "conclusive", "why", "trial_iterations")}
        if TRIALS["status"] == "running":
            out["elapsed_seconds"] = round(time.time() - TRIALS["started"])
        return out
    env = env_by_id(env_id) if env_id else None
    if env and env.get("trials"):
        return {"status": "done", "env": env_id, "winner": env.get("preset"), "results": env["trials"]}
    return {"status": "not run", "env": env_id, "default": default_preset(env) if env else None,
            "note": "PPO (RSL-RL) is used either way; pick_algorithm tests its configurations"}


# --------------------------------------------------------------------------- reading runs
_ANSI = re.compile(r"\x1b\[[0-9;]*m")
_ITER = re.compile(r"Learning iteration (\d+)/(\d+)")
_REWARD = re.compile(r"^\s*Mean reward:\s*(-?[\d.]+)", re.M)
_EPLEN = re.compile(r"^\s*Mean episode length:\s*(-?[\d.]+)", re.M)
_TERM = re.compile(r"Episode_Termination/(\w+):\s*(-?[\d.]+)")
_ETA = re.compile(r"ETA:\s*([\d:]+)")
_ITER_TIME = re.compile(r"Iteration time:\s*([\d.]+)s")
_FALL_TERMS = ("fell_over", "base_contact", "illegal_contact", "bad_orientation", "base_height")


def parse_training_log(path):
    text = _ANSI.sub("", Path(path).read_text(errors="replace"))
    iters = _ITER.findall(text)
    rewards = [float(x) for x in _REWARD.findall(text)]
    terms = dict(_TERM.findall(text))
    pick = lambda rx: (rx.findall(text) or [None])[-1]
    n = max(1, len(rewards) // 12)
    out = {"log": Path(path).name, "env": Path(path).stem.split("_", 1)[-1].rsplit("_", 1)[0],
           "iteration": int(iters[-1][0]) if iters else None, "max_iterations": int(iters[-1][1]) if iters else None,
           "mean_reward": rewards[-1] if rewards else None, "reward_curve": rewards[::n][-12:],
           "mean_episode_length": float(pick(_EPLEN)) if pick(_EPLEN) else None,
           "fell_over": round(sum(float(terms[k]) for k in _FALL_TERMS if k in terms), 4) if terms else None,
           "survived_to_time_out": float(terms["time_out"]) if "time_out" in terms else None,
           "eta": pick(_ETA), "iteration_time_s": float(pick(_ITER_TIME)) if pick(_ITER_TIME) else None,
           "finished": "Training time:" in text}
    if "Traceback (most recent call last):" in text:
        out["error"] = text.split("Traceback (most recent call last):")[-1].strip()[-600:]
    return out


def list_runs(kind="train_"):
    logs = sorted(LOG_DIR.glob(f"{kind}*.log"), key=lambda p: p.stat().st_mtime, reverse=True) if LOG_DIR.exists() else []
    return [p for p in logs if p.stat().st_size > 2000]


def training(log=None):
    lf = (LOG_DIR / Path(log).name) if log else (
        Path(job["log_file"]) if job_running() and job["kind"] == "train" else (list_runs() or [None])[0])
    if not lf or not Path(lf).exists():
        return {"error": "no training run yet"}
    m = parse_training_log(lf)
    m["running"] = job_running() and str(lf) == job.get("log_file")
    return m


def checkpoints(env_id):
    """Trained runs of an environment, most-trained first (trial runs come last)."""
    runs = []
    for rj in (LAB_DIR / "logs").glob("*/*/*/run.json"):
        try:
            if json.loads(rj.read_text()).get("task") != env_id:
                continue
        except (OSError, json.JSONDecodeError):
            continue
        models = [(int(m.stem.split("_")[1]), m) for m in rj.parent.glob("model_*.pt") if m.stem.split("_")[1].isdigit()]
        if models:
            it, path = max(models)
            runs.append({"run": rj.parent.name, "iteration": it, "checkpoint": str(path), "mtime": path.stat().st_mtime})
    return sorted(runs, key=lambda r: ("trial_" in r["run"], -r["iteration"], -r["mtime"]))


def resolve_checkpoint(env_id, requested):
    if requested and requested != "best":       # only a trained model inside the Isaac Lab logs folder
        logs = (LAB_DIR / "logs").resolve()
        p = Path(str(requested)).expanduser().resolve()
        if p.suffix != ".pt" or logs not in p.parents or not p.is_file():
            raise Refused(f"checkpoint must be 'best' or a .pt file under {logs} (see list_runs)")
        return str(p)
    runs = checkpoints(env_id)
    if not runs:
        raise Refused(f"{env_id} has no trained checkpoint yet; train it first")
    return runs[0]["checkpoint"]


def record(env_id, checkpoint=None, steps=300):
    if env_by_id(env_id) is None:
        raise Refused(f"unknown environment {env_id}")
    ck = resolve_checkpoint(env_id, checkpoint or "best")
    info = start_job("record", env_id, lab_cmd("play", env_id, [
        "--num_envs=4", f"--checkpoint={ck}", "--video", f"--video_length={int(steps)}"]))
    info["checkpoint"] = ck
    return info


def latest_video():
    vids = list((LAB_DIR / "logs").rglob("*.mp4")) if (LAB_DIR / "logs").exists() else []
    return max(vids, key=lambda p: p.stat().st_mtime) if vids else None


def motion_trail(frames=6):
    v = latest_video()
    if v is None:
        raise Refused("no recording yet")
    out = Path(tempfile.gettempdir()) / f"simready_trail_{os.getpid()}.jpg"
    r = subprocess.run([str(LAB_PYTHON), str(LAB / "motion_trail.py"), str(v), str(out), "--frames", str(int(frames))],
                       capture_output=True, text=True, timeout=120)
    if r.returncode != 0:
        raise Refused(f"motion trail failed: {r.stderr.strip()[-300:]}")
    info = json.loads(r.stdout.strip().splitlines()[-1])
    first, late = info["moving_percent"][0] or 0, info["moving_percent_late"]
    ratio = round(late / first, 2) if first else 0
    m = re.search(r"model_(\d+)", v.name)
    return {"video": str(v), "run": v.parents[2].name, "checkpoint_iteration": int(m.group(1)) if m else None,
            "measured_motion": {"verdict": "KEPT MOVING" if ratio >= 0.6 else "STOPPED" if ratio < 0.4 else "SLOWED DOWN",
                                "kept_moving_ratio": ratio},
            "image_jpeg_base64": base64.b64encode(out.read_bytes()).decode()}


# --------------------------------------------------------------------------- HTTP
class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, data):
        body = json.dumps(data, indent=1).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _local_only(self):
        """Refuse anything a browser could send on a web page's behalf. The MCP server sends
        no Origin header and names 127.0.0.1; a page cannot do either."""
        host = self.headers.get("Host") or ""
        host = host[:host.index("]") + 1] if host.startswith("[") else host.split(":")[0]
        if self.headers.get("Origin") or host not in LOCAL_NAMES:
            self._send(403, {"error": "this server only answers local, non-browser requests"})
            return False
        return True

    def _guard(self):
        if busy():
            what = f"algorithm trials for {TRIALS.get('env')}" if TRIALS.get("status") == "running" else f"{job['kind']} of {job['label']}"
            raise Refused(f"the GPU is busy with {what}; wait for it or stop it first")

    def do_GET(self):
        if not self._local_only():
            return
        path, _, qs = self.path.partition("?")
        q = {k: unquote_plus(v) for k, v in (p.split("=", 1) for p in qs.split("&") if "=" in p)}
        try:
            if path == "/status":
                out = {"running": busy(), "kind": job["kind"] if job_running() else None,
                       "env": job["label"] if job_running() else None}
                if job_running():
                    out["elapsed_seconds"] = round(time.time() - job["start_time"])
                if TRIALS.get("status") == "running":
                    out.update(kind="algorithm trials", env=TRIALS["env"], testing_now=TRIALS.get("current"),
                               trials_done=len(TRIALS["results"]), trials_total=len(PRESETS))
                self._send(200, out)
            elif path == "/assets/search":
                res = search(q.get("q", ""), q.get("limit", 5))
                out = {"service": SERVICE, "results": res}
                if _SEARCH["limited"]:
                    out["note"] = ("The catalogue is answering slowly, so these are names and links only: "
                                   "maker, type and joint count are not available right now. "
                                   "Importing and building a scene still work.")
                self._send(200, out)
            elif path == "/assets":
                self._send(200, {"imported": [{k: r.get(k) for k in ("name", "kind", "trainable", "robot_type", "license",
                                               "owner", "megabytes", "mass", "joints")} for r in robots()]})
            elif path == "/assets/validate":
                self._send(200, validate_asset(q.get("name")))
            elif path == "/envs":
                self._send(200, {"environments": [dict(e, algorithm="PPO (RSL-RL)", configuration=default_preset(e),
                                                       isaac_lab=LAB_PYTHON.exists()) for e in
                                                  [{k: v for k, v in e.items() if k != "trials"} for e in envs()]]})
            elif path == "/presets":
                self._send(200, {"algorithm": "PPO (RSL-RL)", "configurations": {k: v["what"] for k, v in PRESETS.items()}})
            elif path == "/algorithm":
                self._send(200, algorithm_report(q.get("env")))
            elif path == "/training":
                self._send(200, training(q.get("log")))
            elif path == "/runs":
                self._send(200, {"runs": [p.name for p in list_runs()[:20]]})
            elif path == "/checkpoints":
                self._send(200, {"env": q.get("env"), "runs": checkpoints(q.get("env"))[:10]})
            elif path == "/scenes":
                self._send(200, {"scenes": [{"scene": s["id"], "robot": s["robot"],
                                             "props": [p["name"] for p in s["props"]]} for s in registry().get("scenes", [])]})
            elif path == "/scene/view/result":
                p = LOG_DIR / "scene_view.json"
                self._send(200, json.loads(p.read_text()) if p.exists() else {})
            elif path == "/scene/report":
                self._send(200, scene_report(q.get("scene")))
            elif path == "/trail":
                self._send(200, motion_trail(q.get("frames", 6)))
            else:
                self._send(404, {"error": f"unknown GET {path}"})
        except Refused as e:
            self._send(409, {"error": str(e)})
        except Exception as e:       # offline, timeouts, bad input: always answer
            self._send(502, {"error": f"{type(e).__name__}: {e}"})

    def do_POST(self):
        if not self._local_only():
            return
        if "application/json" not in (self.headers.get("Content-Type") or "").lower():
            return self._send(415, {"error": "send application/json"})
        try:
            n = int(self.headers.get("Content-Length", 0) or 0)
            if n > 1_000_000:
                return self._send(400, {"error": "request body too large"})
            b = json.loads(self.rfile.read(n)) if n else {}
            if not isinstance(b, dict):
                return self._send(400, {"error": "the request body must be a JSON object"})
            p = self.path
            if p == "/stop":
                return self._send(200, stop_job())
            if p == "/assets/import":
                return self._send(200, import_asset(b["url"], b.get("max_mb", 600)))
            if p == "/setup":
                return self._send(200, setup(b["robot"], b.get("terrain", "flat"), b.get("max_speed", 1.0), b.get("pushes", True)))
            if p == "/envs/create":
                return self._send(200, create_env(b["robot"], b.get("terrain", "flat"), b.get("max_speed", 1.0), b.get("pushes", True)))
            if p == "/scene/plan":
                return self._send(200, plan_scene(b["robot"], b.get("props") or [], b.get("robot_on_furniture", False),
                                                  b.get("pins")))
            if p == "/scene/build":
                return self._send(200, build_scene(b.get("robot"), b.get("props") or [], b.get("robot_on_furniture"),
                                                   b.get("scene"), b.get("remove"), b.get("pins")))
            self._guard()
            if p == "/scene/test":
                return self._send(200, test_scene(b["scene"], b.get("steps", 300)))
            if p == "/scene/view":
                return self._send(200, view_scene(b["scene"]))
            if p == "/train":
                return self._send(200, train(b["env"], b.get("iterations", 600), b.get("num_envs", 4096),
                                             b.get("preset"), b.get("checkpoint")))
            if p == "/algorithm/pick":
                return self._send(200, pick_algorithm(b["env"], b.get("trial_iterations", 80), b.get("num_envs", 4096)))
            if p == "/record":
                return self._send(200, record(b["env"], b.get("checkpoint"), b.get("steps", 300)))
            self._send(404, {"error": f"unknown POST {p}"})
        except Refused as e:
            self._send(409, {"error": str(e)})
        except KeyError as e:
            self._send(400, {"error": f"missing field {e}"})
        except Exception as e:
            self._send(502, {"error": f"{type(e).__name__}: {e}"})


def main():
    # one thread per request, so a slow catalogue search never blocks /status
    srv = ThreadingHTTPServer((HOST, PORT), Handler)
    srv.daemon_threads = True
    print(f"SimReady agent server on {HOST}:{PORT}")
    if HOST not in ("127.0.0.1", "localhost", "::1"):
        print("  WARNING: listening beyond this machine. There is no login on this server.")
    print(f"  Isaac Lab: {LAB_DIR}  python: {LAB_PYTHON}  ({'found' if LAB_PYTHON.exists() else 'NOT FOUND'})")
    print(f"  assets: {ASSETS_DIR}  ({len(robots())} robots, {len(envs())} environments)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        stop_job()
        srv.server_close()


if __name__ == "__main__":
    main()
