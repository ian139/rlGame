#!/usr/bin/env python3
"""Print a summary of a .glb's JSON chunk: node/mesh names, animations, images. glb_info.py <file.glb> [--all]"""
import json, struct, sys

def glb_json(path):
    with open(path, "rb") as f:
        magic, _ver, _len = struct.unpack("<III", f.read(12))
        assert magic == 0x46546C67, "not a glb"
        clen, ctype = struct.unpack("<II", f.read(8))
        return json.loads(f.read(clen))

if __name__ == "__main__":
    J = glb_json(sys.argv[1])
    full = "--all" in sys.argv
    lim = None if full else 40
    for k in ("nodes", "meshes", "materials", "images", "animations", "skins"):
        print(f"{k}: {len(J.get(k, []))}")
    print("mesh nodes:", [n.get("name") for n in J.get("nodes", []) if "mesh" in n][:lim])
    print("animations:", [a.get("name") for a in J.get("animations", [])][:lim])
    print("images:", [i.get("uri") for i in J.get("images", [])][:lim])
    names = [n.get("name") for n in J.get("nodes", [])]
    print("node names:", names[:lim if lim else None])
    for p in J.get("meshes", [])[:3]:
        print("prim attrs:", [list(pr["attributes"].keys()) for pr in p["primitives"]][:2])
