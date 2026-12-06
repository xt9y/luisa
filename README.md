# Luisa

Minimal LuisaCompute Vulkan instanced voxel example, based on the build and dependency setup of Lina.

```sh
git clone --recursive https://github.com/xt9y/luisa.git
cd luisa
c build run
```

Requires the cbuild tool, CMake 3.26+, Ninja, Clang and a working Vulkan installation (MoltenVK on macOS). The dependency build applies the ImGui bindless-capacity patch automatically. On macOS, set `LUISA_VULKAN_LIBRARY` to the MoltenVK dylib path if automatic discovery fails.

One indexed cube mesh is drawn with hardware raster instancing. The ImGui slider changes the instance count from 1 to 64; the vertex shader derives positions from the instance ID. The Vulkan raster shader is serialized and loaded at startup. No systems, networking, or scene assets are required.
