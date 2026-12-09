"""Convert a glTF/GLB interchange file to a runtime OpenUSD layer.

Run with Blender:
    blender --background --python tools/convert_glb_to_usd.py -- input.glb output.usdc
"""

import sys
from pathlib import Path

import bpy


def main() -> None:
    if "--" not in sys.argv:
        raise SystemExit("expected input and output paths after '--'")
    args = sys.argv[sys.argv.index("--") + 1 :]
    if len(args) != 2:
        raise SystemExit("usage: blender --background --python tools/convert_glb_to_usd.py -- input.glb output.usdc")

    source = Path(args[0]).expanduser().resolve()
    destination = Path(args[1]).expanduser().resolve()
    if not source.is_file():
        raise SystemExit(f"input does not exist: {source}")
    if destination.suffix.lower() not in {".usd", ".usda", ".usdc"}:
        raise SystemExit("output must use .usd, .usda, or .usdc")
    destination.parent.mkdir(parents=True, exist_ok=True)

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    bpy.ops.import_scene.gltf(filepath=str(source))
    bpy.ops.wm.usd_export(
        filepath=str(destination),
        selected_objects_only=False,
        export_animation=False,
        export_uvmaps=True,
        export_mesh_colors=True,
        export_normals=True,
        export_materials=True,
        export_subdivision="TESSELLATE",
        generate_preview_surface=True,
        use_instancing=True,
        convert_orientation=True,
        convert_scene_units="METERS",
    )


if __name__ == "__main__":
    main()
