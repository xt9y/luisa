# OpenUSD runtime scenes

The runtime accepts USD stages (`.usd`, `.usda`, `.usdc`, and `.usdz`). Convert
GLB and other interchange formats before launching the renderer. Blender's
bundled USD exporter is one available conversion path:

```sh
blender --background --python tools/convert_glb_to_usd.py -- input.glb output.usdc
```

Build the app with `c build luisa`. The build script pins Pixar OpenUSD v26.08
and compiles the core libraries needed by `Usd`, `UsdGeom`, and `UsdShade`;
Python bindings, Hydra/imaging, usdview, tools, tests, examples, and tutorials
are disabled. It uses oneTBB for current macOS toolchains.

The importer composes USD references and native instances, reads static
`UsdGeomMesh` geometry, triangulates polygon faces, carries normals/UVs/colors
into the internal scene data, resolves `UsdPreviewSurface` base parameters and
face material subsets, and converts stage units/up-axis into the renderer's
world convention. `UsdGeomPointInstancer` and nested instance proxies create
shared Nanite mesh instances rather than expanded triangle copies.

`third-party/openusd.h` exposes `openusd::load_scene()` and
`openusd::register_plugins()` behind the `OPENUSD_IMPLEMENTATION` one-header
implementation pattern. `sources/model.h` adapts its format-neutral scene data
to Nanite and contains no USD parsing code.

The current Nanite builder requires source mesh data at scene creation, so the
stage is loaded in full during import. Nanite then streams compressed cluster
pages into GPU residency. USD payload-driven asynchronous cluster generation,
payload eviction, dynamic geometry, subdiv evaluation, texture-backed
MaterialX/OpenPBR shading, lights, curves, volumes, and animation are not yet
connected to the runtime. Subdivision meshes fail explicitly instead of being
silently treated as their control cages.
