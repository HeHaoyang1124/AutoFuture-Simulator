"""
清除锥桶 glb 中的材质属性
"""
import sys

from pygltflib import GLTF2

def clear_extras(glb_path):
    gltf = GLTF2().load(glb_path)
    for m in gltf.materials:
        m.extras = {}
    gltf.save_binary(glb_path)
    print(f"{glb_path} cleared")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(f"usage: {sys.argv[0]} <file.glb> [file.glb ...]")
        sys.exit(1)
    for path in sys.argv[1:]:
        clear_extras(path)