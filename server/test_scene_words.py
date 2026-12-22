#!/usr/bin/env python3
"""Offline checks of how scene requests are read: counts, word matching, and which catalogue
hit is chosen. The catalogue search is replaced by fixed results, so no network is used."""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["SIMREADY_ASSETS"] = tempfile.mkdtemp()          # an empty registry: nothing imported
import simready_server as s  # noqa: E402

fail = 0


def check(what, got, want):
    global fail
    ok = got == want
    print(("PASS  " if ok else "FAIL  ") + what + ("" if ok else f": got {got!r}, want {want!r}"))
    fail |= not ok


for words, want in [("3 red apples", ("red apple", 3)), ("three boxes", ("box", 3)), ("a mug", ("mug", 1)),
                    ("2 glasses", ("glass", 2)), ("glass", ("glass", 1)), ("10 cubes", ("cube", 6)),
                    ("SO-101", ("SO-101", 1))]:
    check(f"count read from '{words}'", s.parse_item(words), want)

check("'wooden' matches a name with 'wood'", s._has("wooden", "tabledarkwoodmetalframe"), True)
check("'arm' is ignored when a robot has a real name", s._tokens("SO-101 arm", robot=True), ["so", "101"])

HU = "https://huggingface.co/datasets/nvidia/simready-assets/blob/abc/"
FAKE = {
    "table": [{"name": "furniture_table_coffee_low_a01", "type": "prop", "size_m": [0.6, 1.2, 0.44], "url": HU + "a.usd"},
              {"name": "table_dark_wood_metal_frame", "type": "prop", "size_m": [1.6, 0.8, 0.76], "url": HU + "b.usd"}],
    "robot": [{"name": "onrobot_2fg14", "type": "End Effector", "joints": 2, "url": HU + "c.usd"},
              {"name": "X30", "type": "Quadruped", "joints": 12, "url": HU + "d.usd"}],
    "stuff": [{"name": "utensil_set_wooden_b01", "type": "prop", "url": HU + "e.usd"}],
}


def fake_search(query, limit=5, file_name=None):
    key = next((k for k in FAKE if k in query), "stuff")
    return [dict(h) for h in FAKE[key]]


s.search = fake_search
r = s.resolve("wooden table", False, surface_for_robot=True)
check("an arm's table is chosen at working height", r["pick"]["name"], "table_dark_wood_metal_frame")
check("that match is exact", r["status"], "exact")
r = s.resolve("table", False, surface_for_robot=False)
check("without an arm, the catalogue's order stands", r["pick"]["name"], "furniture_table_coffee_low_a01")
try:
    s.resolve("Unitree G1", True)
    check("'G1' does not match '2fg14'", "matched", "refused")
except s.Refused:
    check("'G1' does not match '2fg14'", "refused", "refused")
r = s.resolve("kitchen stuff", False)
check("vague words are a guess, not a match", r["status"], "guess")
sys.exit(fail)
