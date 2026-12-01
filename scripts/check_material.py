"""
检查锥桶 glb 中的材质属性
"""
import json
import sys

from pygltflib import GLTF2


def check_extras(glb_path):
    print(f"\n=== {glb_path} ===")
    gltf = GLTF2().load(glb_path)
    for idx, m in enumerate(gltf.materials):
        print(f"  material [{idx}] {m.name}")
        if m.extras:
            print(json.dumps(m.extras, ensure_ascii=False, indent=2))
        else:
            print("    （empty）")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(f"usage: {sys.argv[0]} <file.glb> [file.glb ...]")
        sys.exit(1)
    for path in sys.argv[1:]:
        check_extras(path)