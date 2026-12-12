# P0/P1 experimental runtime

The staging branch retains the reference renderer. New features are opt-in
until native Vulkan and MoltenVK integrated validation has completed.

## Persistent topology and ownership

- `NANITE_BASIC_PERMANENT_RENDERER=1`: stable public renderer handle across
  archive transitions, including empty regions. Fence-retire the old heap
  generation without moving its captured resources.
- `NANITE_BASIC_STABLE_BVH=1`, `NANITE_BASIC_PREFIX_BVH=1`,
  `NANITE_BASIC_RETAIN_BVH_TOPOLOGY=1`: immutable compressed Morton trie,
  path copying for changed buckets (limit 16,384 blocks). GPU tables are still
  materialized per generation.
- `NANITE_BASIC_RETAIN_BVH_BOUNDS=1`: exact child-sphere enclosure cache.
- `NANITE_BASIC_INCREMENTAL_GPU_TABLES=1`,
  `NANITE_BASIC_GROWABLE_GPU_TABLES=1`, `NANITE_BASIC_SPARSE_BVH=1`:
  publish sparse node metadata changes on the runtime stream.
- `NANITE_BASIC_RETAIN_SCRATCH=1`, `NANITE_BASIC_GROWABLE_SCRATCH=1`:
  bounded scratch reuse.
- `NANITE_BASIC_RETAIN_HIERARCHY_PROGRAMS=1`: reuse parameterized hierarchy,
  streaming, raster maintenance and compact queue programs.

## Streaming and memory

- `NANITE_BASIC_PREDICTIVE_PREFETCH=1` and
  `NANITE_BASIC_DEPENDENCY_STREAMING=1`: bounded speculative requests and
  ancestor priority promotion.
- `NANITE_BASIC_GPU_BUDGET_MIB=500`: nominal GPU storage limit, checked
  before candidate creation against mandatory allocations and again against
  the actual counted union of old and new GPU resources.
- `NANITE_BASIC_PROCESS_BUDGET_MIB=500`: separate cooperative process
  footprint check during archive loading, not a hard RSS or driver cap.
  Neither limit prices all backend allocations; do not sum them on unified
  memory devices.

## Hybrid raster

`NANITE_BASIC_COMPACT_RASTER=1 NANITE_BASIC_HYBRID_RASTER=1` routes small
fully projectable triangle clusters to a bounded compute queue. Voxel,
near-plane and larger clusters remain on hardware. Depth and ID use two
32-bit atomic passes, then merge with the hardware visibility image.
The HZB remains hardware-only; this is conservative but may lose culling
efficiency. Subpixel coverage equivalence and performance require GPU tests.

## HLOD sidecar

Run the built executable with:

```sh
./luisa --cook-hlod /path/to/world.nanite 4
```

The executable name/path depends on the local build. Factor can be 2, 4 or 8.
This creates `world.nanite.hlod.nanite` and
`world.nanite.hlod.coverage` without modifying the base archive.
Set `NANITE_BASIC_WORLD_HLOD=1` for interactive use. Only complete distant
parent tiles may replace the explicit source placement keys in the coverage
manifest. Non-covered and boundary-crossing placements use the original
source. Missing/stale sidecars fall back to the base archive.

This is one configurable parent tier, not a fully multilevel streaming
cut. The bounded offline cooker groups exact source triangles by material
and attributes and builds ordinary mesh cluster DAGs for aggregates.
It does not guarantee triangle reduction for every candidate.

## Remaining verification

The development tunnel is unavailable. The topology helper was tested
standalone with ASan/UBSan; the integrated application and new shader
programs have not been compiled or run on a GPU. Do not treat these
experimental flags as production-ready. Compare identical camera paths,
coverage/depth/ID images, CPU/GPU timings, resident memory and chunk
transition behavior against the reference before enabling by default.

The public renderer handle is persistent, but region-specific generation
setup still exists. Culling/emission shader caching and full application
memory enforcement remain incomplete.
