/*
 * nanite.h - single-header virtualized geometry renderer.
 *
 * Include this file for the C-compatible API. Define NANITE_IMPLEMENTATION
 * in exactly one C++20 translation unit to build the LuisaCompute backend.
 * Requires LuisaCompute. The meshoptimizer algorithms used by Nanite and its
 * cluster-LOD builder are embedded below under their MIT license.
 * No application, file format, windowing or input dependencies.
 *
 * Scene data is compiled from caller-owned arrays, which may be released
 * after nanite_add_mesh returns. Instances use column-major 4x4 affine matrices.
 * Device and stream are borrowed LuisaCompute C++ object addresses, not native
 * Vulkan handles. They must outlive the renderer. All calls on a renderer and
 * its stream must be serialized by the caller.
 */
#ifndef NANITE_H_INCLUDED
#define NANITE_H_INCLUDED

#ifndef NANITE_DEBUG_TIMING
#define NANITE_DEBUG_TIMING 0
#endif

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define NANITE_INVALID_ID UINT32_MAX
#define NANITE_CLUSTER_TRIANGLES 128u
#define NANITE_WORDS_PER_CLUSTER (NANITE_CLUSTER_TRIANGLES * 2u)

typedef struct nanite_scene nanite_scene;
typedef struct nanite_renderer nanite_renderer;

#if NANITE_DEBUG_TIMING
typedef struct nanite_debug_timings {
    uint64_t frame;
    double cpu_chunk_cull_ms;
    double cpu_instance_lod_ms;
    double cpu_command_build_ms;
    double cpu_command_commit_ms;
    double cpu_stream_enqueue_ms;
    double cpu_stream_submit_ms;
    double cpu_render_api_ms;
    double cpu_page_service_ms;
    double cpu_page_service_event_poll_ms;
    double cpu_page_service_upload_ms;
    double cpu_page_service_request_ms;
    double cpu_page_service_decode_ms;
    double cpu_page_service_submit_ms;
    uint32_t gpu_counters_valid;
    uint64_t gpu_counters_frame;
    uint32_t early_hzb_culled_assemblies;
    uint32_t candidate_blocks;
    uint32_t candidate_blocks_queued;
    uint32_t early_hzb_culled_candidate_blocks;
    uint32_t candidate_block_queue_overflows;
    uint32_t visible_chunks;
    uint32_t visible_instances;
    uint32_t visible_direct_instances;
    uint32_t visible_assemblies;
    uint64_t visible_chunk_assembly_candidates;
    uint64_t gpu_assembly_candidates;
    uint64_t assembly_candidates_skipped;
    uint64_t visible_root_work_bound;
    uint32_t aggregate_chunks_selected;
    uint32_t aggregate_proxy_candidates;
    uint32_t aggregate_proxy_rejected;
    uint32_t aggregate_proxy_error_bins[8];
    uint32_t capacity_fallback_chunks;
    float capacity_fallback_error_pixels_max;
    uint32_t capacity_overflow_predicted;
    uint32_t selected_clusters;
    uint32_t groups_visited;
    uint32_t group_cluster_candidates;
    uint32_t group_queue_overflows;
    uint32_t root_queue_overflows;
    uint32_t groups_active;
    uint32_t groups_refined;
    uint32_t groups_lod_stopped;
    uint32_t groups_page_wait;
    uint32_t root_groups_visited;
    uint32_t groups_terminal;
    uint32_t group_lod_error_bins[7];
    uint32_t visible_instance_overflow;
    uint32_t selected_triangles;
    uint32_t visible_triangles;
    uint32_t recovered_triangles;
    uint64_t submitted_vertex_invocations;
    uint32_t initial_visible_clusters;
    uint32_t recovered_clusters;
    uint32_t cluster_overflow;
    uint32_t requested_pages;
    uint32_t page_request_queue_overflows;
    uint32_t assembly_proxy_selected;
    uint32_t assembly_proxy_available_but_rejected;
    uint32_t assembly_proxy_error_bins[8];
    uint32_t indexed_reference_draws;
    uint64_t indexed_reference_triangles;
} nanite_debug_timings;
#endif

typedef struct nanite_mesh {
    size_t vertex_count;
    const float *positions; /* tightly packed xyz, required */
    const float *normals;   /* tightly packed xyz, optional */
    const float *uvs;       /* tightly packed uv, optional */
    size_t index_count;
    const uint32_t *indices; /* triangles; NULL for nonindexed geometry */
    uint32_t material_id;
    float base_color[4];
    uint32_t double_sided; /* Nonzero disables single-sided cone rejection. */
} nanite_mesh;

/* A mesh part in a reusable assembly. The affine transform is a row-major
 * 3x4 matrix in assembly-local space. Mesh data and hierarchy remain shared. */
typedef struct nanite_assembly_part {
    uint32_t mesh_id;
    float transform[12];
} nanite_assembly_part;

typedef struct nanite_config {
    uint32_t width, height;
    uint32_t page_pool_mib; /* Automatically raised to fit pinned root pages. */
    float lod_pixels;
    /* Maximum number of visible cluster references uploaded per frame. */
    uint32_t visible_cluster_capacity;
    /* Maximum camera distance for chunk requests; zero disables the limit. */
    float streaming_radius;
    /* Horizontal world chunk size; zero preserves ordinary screen-error LOD. */
    float world_chunk_size;
    /* Horizontal square render radius, in chunks; zero means unlimited. */
    uint32_t world_chunk_radius;
} nanite_config;

typedef struct nanite_camera {
    float position[3];
    float forward[3], right[3], up[3]; /* orthonormal world-space basis */
    float near_plane;
    float tan_half_fov_y;
    /* Basic archive render volume: world-space center and positive XYZ radii.
       Zero radii select the snapshot's legacy default. */
    float render_center[3];
    float render_axes[3];
    uint32_t debug_render_cells;
} nanite_camera;

typedef struct nanite_scene_info {
    size_t clusters, groups, nodes, pages;
    size_t source_triangles, stored_triangles;
    float bounds_min[3], bounds_max[3];
    size_t voxel_proxy_meshes, voxel_proxy_triangles;
} nanite_scene_info;

typedef struct nanite_chunk_info {
    size_t instances;
    float bounds_min[3], bounds_max[3];
} nanite_chunk_info;

/* Borrowed addresses of LuisaCompute Buffer<T> objects, not raw GPU pointers.
 * The renderer owns them; never destroy or resize them. They remain valid
 * until nanite_destroy. Read the output on the same stream after nanite_render
 * and before nanite_service, which may evict geometry referenced by the IDs.
 *
 * Depth: positive camera-space float bits, infinity for background.
 * ID: cluster * NANITE_CLUSTER_TRIANGLES + triangle; NANITE_INVALID_ID if empty.
 * Clusters: uint4(page, local cluster, group, refined group).
 * Cluster info: uint4(triangle count, frame-local visible instance, level, material).
 * Transforms: three float4 affine rows per visible instance. Colors: float4 per
 * visible instance. These frame-local indices and tables are valid until the next
 * nanite_render call.
 * Page table: uint slot or NANITE_INVALID_ID. Page pool: uint4 words;
 * position xyz bits + packed local triangle indices, followed by normal/UV words.
 */
typedef struct nanite_buffers {
    void *depth, *id;                 /* Buffer<uint32_t> */
    void *clusters, *cluster_info;    /* Buffer<uint4> */
    void *transforms, *colors;        /* Buffer<float4> */
    void *page_pool;                  /* Buffer<uint4> */
    void *page_table;                 /* Buffer<uint32_t> */
    uint32_t width, height;
    void *counts;                     /* Buffer<uint32_t>; [0] selected count */
    uint32_t frame_local_clusters;    /* IDs address compact frame-local slots */
    uint32_t packed_pages; /* table slots are uint4 word offsets when set */
} nanite_buffers;

/* Status functions return 1 on success, 0 on failure; create returns NULL,
 * add_mesh/add_chunk return NANITE_INVALID_ID on failure. Error text is thread-local
 * and valid until the next status/create operation on that thread.
 * A failed mesh/instance insertion invalidates that builder; destroy it.
 */
const char *nanite_error(void);
nanite_config nanite_default_config(void);
nanite_scene *nanite_scene_create(void);
void nanite_scene_destroy(nanite_scene *scene);
uint32_t nanite_add_mesh(nanite_scene *scene, const nanite_mesh *mesh);
/* Reuse a compiled mesh from an immutable prepared scene. Geometry and
 * compressed pages are copied, not rebuilt; material IDs are scene-local. */
uint32_t nanite_copy_mesh(nanite_scene *destination, const nanite_scene *source,
                         uint32_t mesh_id, const nanite_mesh *metadata);
/* Copy an immutable assembly and its proxy using destination-local mesh IDs. */
uint32_t nanite_copy_assembly(nanite_scene *destination, const nanite_scene *source,
                              uint32_t assembly_id, const uint32_t *mesh_remap,
                              size_t mesh_remap_count);
/* Legacy flattened insertion. Shared chunk instances use the API below. */
int nanite_add_instance(nanite_scene *scene, uint32_t mesh_id, const float transform[16]);
uint32_t nanite_add_chunk(nanite_scene *scene);
/* Chunk instances reference one mesh hierarchy and store only an affine
 * transform. Bounds are accumulated from transformed mesh bounds. */
int nanite_add_chunk_instance(nanite_scene *scene, uint32_t chunk_id,
                              uint32_t mesh_id, const float transform[16]);
/* Assigns the instance to a Nanite-owned spatial cell of chunk_size units. */
int nanite_add_spatial_instance(nanite_scene *scene, uint32_t mesh_id,
                                const float transform[16], float chunk_size);
/* Adds a reusable group of mesh references. Each assembly instance applies
 * one world transform to the complete group; part transforms are composed
 * with it during visible traversal. */
uint32_t nanite_add_assembly(nanite_scene *scene,
                             const nanite_assembly_part *parts,
                             size_t part_count);
int nanite_add_spatial_assembly_instance(
    nanite_scene *scene, uint32_t assembly_id, const float transform[16],
    float chunk_size);
int nanite_get_chunk_info(const nanite_scene *scene, uint32_t chunk_id,
                          nanite_chunk_info *info);
int nanite_get_scene_info(const nanite_scene *scene, nanite_scene_info *info);
/* CPU-only finalization; may run on a worker before GPU renderer creation. */
int nanite_prepare_scene(nanite_scene *scene);

/* Freezes scene construction on success. Renderer retains scene data so the
 * builder may be destroyed immediately. Multiple renderers may share a scene. */
nanite_renderer *nanite_create(nanite_scene *scene, void *device, void *stream,
                               const nanite_config *config);
/* Initialize resources on a private upload stream, then render/service on stream. */
nanite_renderer *nanite_create_with_upload_stream(nanite_scene *scene, void *device,
    void *stream, void *upload_stream, const nanite_config *config);
/* Build a new immutable draw snapshot while retaining identical GPU page slots
 * from the previously published basic renderer. The previous renderer must
 * remain alive until initialization completes. */
nanite_renderer *nanite_create_reusing(nanite_scene *scene, void *device,
    void *stream, void *upload_stream, const nanite_config *config,
    const nanite_renderer *previous);
void nanite_destroy(nanite_renderer *renderer);
/* Copy already resident pages for byte-identical reused compiled meshes. */
int nanite_migrate_residency(nanite_renderer *destination, const nanite_renderer *source,
                            const uint32_t *mesh_remap, size_t mesh_count);
/* Must be called on the render thread, at snapshot publication. The old
 * renderer must stay alive until the queued same-stream transfers complete. */
int nanite_migrate_basic_pages(nanite_renderer *destination,const nanite_renderer *source);
/* Publish deferred same-size table patches on the runtime stream after
 * the last old frame. A patched source must never render again. */
int nanite_publish_basic_metadata(nanite_renderer *destination,nanite_renderer *source);
int nanite_render(nanite_renderer *renderer, const nanite_camera *camera);
void nanite_set_lod_pixels(nanite_renderer *renderer, float pixels);
void nanite_set_world_chunk_radius(nanite_renderer *renderer, uint32_t radius);
void nanite_set_streaming_radius(nanite_renderer *renderer, float radius);
/* Actual radius after bounded-workload fallback (zero = unlimited). */
float nanite_get_effective_streaming_radius(const nanite_renderer *renderer);
/* Fixed world-chunk windows must never change their radius implicitly. */
void nanite_set_capacity_radius_fallback(nanite_renderer *renderer, int enabled);
int nanite_service(nanite_renderer *renderer);
nanite_buffers nanite_get_buffers(nanite_renderer *renderer);
#if NANITE_DEBUG_TIMING
int nanite_get_debug_timings(const nanite_renderer *renderer,
                             nanite_debug_timings *timings);
#endif

#ifdef __cplusplus
}
#endif
#endif /* NANITE_H_INCLUDED */

#if defined(NANITE_IMPLEMENTATION) && !defined(NANITE_IMPLEMENTATION_INCLUDED)
#define NANITE_IMPLEMENTATION_INCLUDED
#ifndef __cplusplus
#error NANITE_IMPLEMENTATION requires C++20 (LuisaCompute backend)
#endif

#include <luisa/luisa-compute.h>
#include <luisa/runtime/event.h>
#include <luisa/dsl/syntax.h>
#include <luisa/backends/ext/native_shader_ext.h>

// Embedded meshoptimizer v1.3 and clusterlod implementation.
// Copyright (c) 2016-2026 Arseny Kapoulkine. Both upstream components are
// distributed under the MIT license; their full license notices are retained
// below. These are the exact builder/codec sources used by Nanite.

#pragma push_macro("NANITE_MESHOPTIMIZER_VERSION")
#pragma push_macro("NANITE_MESHOPTIMIZER_API")
#pragma push_macro("NANITE_MESHOPTIMIZER_ALLOC_CALLCONV")
#pragma push_macro("NANITE_MESHOPTIMIZER_EXPERIMENTAL")
#pragma push_macro("NANITE_MESHOPTIMIZER_NO_SIMD")

/**
 * meshoptimizer - version 1.3
 *
 * Copyright (C) 2016-2026, by Arseny Kapoulkine (arseny.kapoulkine@gmail.com)
 * Report bugs and download new versions at https://github.com/zeux/meshoptimizer
 *
 * This library is distributed under the MIT License. See notice at the end of this file.
 */

#include <assert.h>
#include <stddef.h>

/* Version macro; major * 1000 + minor * 10 + patch */
#define NANITE_MESHOPTIMIZER_VERSION 1030 /* 1.3 */

/* If no API is defined, assume default */
#ifndef NANITE_MESHOPTIMIZER_API
#define NANITE_MESHOPTIMIZER_API
#endif

/* Set the calling-convention for alloc/dealloc function pointers */
#ifndef NANITE_MESHOPTIMIZER_ALLOC_CALLCONV
#ifdef _MSC_VER
#define NANITE_MESHOPTIMIZER_ALLOC_CALLCONV __cdecl
#else
#define NANITE_MESHOPTIMIZER_ALLOC_CALLCONV
#endif
#endif

/* Experimental APIs have unstable interface and might have implementation that's not fully tested or optimized */
#ifndef NANITE_MESHOPTIMIZER_EXPERIMENTAL
#define NANITE_MESHOPTIMIZER_EXPERIMENTAL NANITE_MESHOPTIMIZER_API
#endif

/* C interface */
#ifdef __cplusplus
extern "C"
{
#endif

/**
 * Vertex attribute stream
 * Each element takes size bytes, beginning at data, with stride controlling the spacing between successive elements (stride >= size).
 */
struct nanite_meshopt_Stream
{
	const void* data;
	size_t size;
	size_t stride;
};

/**
 * Generates a vertex remap table from the vertex buffer and an optional index buffer and returns number of unique vertices
 * As a result, all vertices that are binary equivalent map to the same (new) location, with no gaps in the resulting sequence.
 * Resulting remap table maps old vertices to new vertices and can be used in nanite_meshopt_remapVertexBuffer/nanite_meshopt_remapIndexBuffer.
 * Note that binary equivalence considers all vertex_size bytes, including padding which should be zero-initialized.
 *
 * destination must contain enough space for the resulting remap table (vertex_count elements)
 * indices can be NULL if the input is unindexed
 */
NANITE_MESHOPTIMIZER_API size_t nanite_meshopt_generateVertexRemap(unsigned int* destination, const unsigned int* indices, size_t index_count, const void* vertices, size_t vertex_count, size_t vertex_size);

/**
 * Generates a vertex remap table from multiple vertex streams and an optional index buffer and returns number of unique vertices
 * As a result, all vertices that are binary equivalent map to the same (new) location, with no gaps in the resulting sequence.
 * Resulting remap table maps old vertices to new vertices and can be used in nanite_meshopt_remapVertexBuffer/nanite_meshopt_remapIndexBuffer.
 * To remap vertex buffers, you will need to call nanite_meshopt_remapVertexBuffer for each vertex stream.
 * Note that binary equivalence considers all size bytes in each stream, including padding which should be zero-initialized.
 *
 * destination must contain enough space for the resulting remap table (vertex_count elements)
 * indices can be NULL if the input is unindexed
 * stream_count must be <= 16
 */
NANITE_MESHOPTIMIZER_API size_t nanite_meshopt_generateVertexRemapMulti(unsigned int* destination, const unsigned int* indices, size_t index_count, size_t vertex_count, const struct nanite_meshopt_Stream* streams, size_t stream_count);

/**
 * Generates a vertex remap table from the vertex buffer and an optional index buffer and returns number of unique vertices
 * As a result, all vertices that are equivalent map to the same (new) location, with no gaps in the resulting sequence.
 * Equivalence is checked in two steps: vertex positions are compared for equality, and then the user-specified equality function is called (if provided).
 * Resulting remap table maps old vertices to new vertices and can be used in nanite_meshopt_remapVertexBuffer/nanite_meshopt_remapIndexBuffer.
 *
 * destination must contain enough space for the resulting remap table (vertex_count elements)
 * indices can be NULL if the input is unindexed
 * vertex_positions should have float3 position in the first 12 bytes of each vertex
 * callback can be NULL if no additional equality check is needed; otherwise, it should return 1 if vertices with specified indices are equivalent and 0 if they are not
 */
NANITE_MESHOPTIMIZER_API size_t nanite_meshopt_generateVertexRemapCustom(unsigned int* destination, const unsigned int* indices, size_t index_count, const float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride, int (*callback)(void*, unsigned int, unsigned int), void* context);

/**
 * Generates vertex buffer from the source vertex buffer and remap table generated by nanite_meshopt_generateVertexRemap
 *
 * destination must contain enough space for the resulting vertex buffer (unique_vertex_count elements, returned by nanite_meshopt_generateVertexRemap)
 * vertex_count should be the initial vertex count and not the value returned by nanite_meshopt_generateVertexRemap
 */
NANITE_MESHOPTIMIZER_API void nanite_meshopt_remapVertexBuffer(void* destination, const void* vertices, size_t vertex_count, size_t vertex_size, const unsigned int* remap);

/**
 * Generate index buffer from the source index buffer and remap table generated by nanite_meshopt_generateVertexRemap
 *
 * destination must contain enough space for the resulting index buffer (index_count elements)
 * indices can be NULL if the input is unindexed
 */
NANITE_MESHOPTIMIZER_API void nanite_meshopt_remapIndexBuffer(unsigned int* destination, const unsigned int* indices, size_t index_count, const unsigned int* remap);

/**
 * Filter out redundant triangles from the index buffer and return the number of remaining indices
 * Triangles are considered redundant if they are degenerate (two vertices have the same vertex key) or duplicate (matching triangle was present earlier).
 * First vertex_size bytes of every vertex are compared for equality; typically vertex_size should be set to the size of the position attribute.
 * Note that duplicate triangles with opposite windings are preserved, as they may be needed for double-sided rendering.
 *
 * destination must contain enough space for the resulting index buffer (index_count elements)
 */
NANITE_MESHOPTIMIZER_API size_t nanite_meshopt_filterIndexBuffer(unsigned int* destination, const unsigned int* indices, size_t index_count, const void* vertices, size_t vertex_count, size_t vertex_size, size_t vertex_stride);

/**
 * Filter out redundant triangles from the index buffer and return the number of remaining indices
 * Triangles are considered redundant if they are degenerate (two vertices have the same vertex key) or duplicate (matching triangle was present earlier).
 * All bytes in specified streams are compared for equality; streams should include attributes relevant for position transform (e.g. bone influences).
 * Note that duplicate triangles with opposite windings are preserved, as they may be needed for double-sided rendering.
 *
 * destination must contain enough space for the resulting index buffer (index_count elements)
 * stream_count must be <= 16
 */
NANITE_MESHOPTIMIZER_API size_t nanite_meshopt_filterIndexBufferMulti(unsigned int* destination, const unsigned int* indices, size_t index_count, size_t vertex_count, const struct nanite_meshopt_Stream* streams, size_t stream_count);

/**
 * Generate index buffer that can be used for more efficient rendering when only a subset of the vertex attributes is necessary
 * All vertices that are binary equivalent (wrt first vertex_size bytes) map to the first vertex in the original vertex buffer.
 * This makes it possible to use the index buffer for Z pre-pass or shadowmap rendering, while using the original index buffer for regular rendering.
 * Note that binary equivalence considers all vertex_size bytes, including padding which should be zero-initialized.
 *
 * destination must contain enough space for the resulting index buffer (index_count elements)
 */
NANITE_MESHOPTIMIZER_API void nanite_meshopt_generateShadowIndexBuffer(unsigned int* destination, const unsigned int* indices, size_t index_count, const void* vertices, size_t vertex_count, size_t vertex_size, size_t vertex_stride);

/**
 * Generate index buffer that can be used for more efficient rendering when only a subset of the vertex attributes is necessary
 * All vertices that are binary equivalent (wrt specified streams) map to the first vertex in the original vertex buffer.
 * This makes it possible to use the index buffer for Z pre-pass or shadowmap rendering, while using the original index buffer for regular rendering.
 * Note that binary equivalence considers all size bytes in each stream, including padding which should be zero-initialized.
 *
 * destination must contain enough space for the resulting index buffer (index_count elements)
 * stream_count must be <= 16
 */
NANITE_MESHOPTIMIZER_API void nanite_meshopt_generateShadowIndexBufferMulti(unsigned int* destination, const unsigned int* indices, size_t index_count, size_t vertex_count, const struct nanite_meshopt_Stream* streams, size_t stream_count);

/**
 * Generates a remap table that maps all vertices with the same position to the same (existing) index.
 * Similarly to nanite_meshopt_generateShadowIndexBuffer, this can be helpful to pre-process meshes for position-only rendering.
 * This can also be used to implement algorithms that require positional-only connectivity, such as hierarchical simplification.
 *
 * destination must contain enough space for the resulting remap table (vertex_count elements)
 * vertex_positions should have float3 position in the first 12 bytes of each vertex
 */
NANITE_MESHOPTIMIZER_API void nanite_meshopt_generatePositionRemap(unsigned int* destination, const float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride);

/**
 * Generate index buffer that can be used as a geometry shader input with triangle adjacency topology
 * Each triangle is converted into a 6-vertex patch with the following layout:
 * - 0, 2, 4: original triangle vertices
 * - 1, 3, 5: vertices adjacent to edges 02, 24 and 40
 * The resulting patch can be rendered with geometry shaders using e.g. VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY.
 * This can be used to implement algorithms like silhouette detection/expansion and other forms of GS-driven rendering.
 *
 * destination must contain enough space for the resulting index buffer (index_count*2 elements)
 * vertex_positions should have float3 position in the first 12 bytes of each vertex
 */
NANITE_MESHOPTIMIZER_API void nanite_meshopt_generateAdjacencyIndexBuffer(unsigned int* destination, const unsigned int* indices, size_t index_count, const float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride);

/**
 * Generate index buffer that can be used for PN-AEN tessellation with crack-free displacement
 * Each triangle is converted into a 12-vertex patch with the following layout:
 * - 0, 1, 2: original triangle vertices
 * - 3, 4: opposing edge for edge 0, 1
 * - 5, 6: opposing edge for edge 1, 2
 * - 7, 8: opposing edge for edge 2, 0
 * - 9, 10, 11: dominant vertices for corners 0, 1, 2
 * The resulting patch can be rendered with hardware tessellation using PN-AEN and displacement mapping.
 * See "Tessellation on Any Budget" (John McDonald, GDC 2011) for implementation details.
 *
 * destination must contain enough space for the resulting index buffer (index_count*4 elements)
 * vertex_positions should have float3 position in the first 12 bytes of each vertex
 */
NANITE_MESHOPTIMIZER_API void nanite_meshopt_generateTessellationIndexBuffer(unsigned int* destination, const unsigned int* indices, size_t index_count, const float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride);

/**
 * Generate index buffer that can be used for visibility buffer rendering and returns the size of the reorder table
 * Each triangle's provoking vertex index is equal to primitive id; this allows passing it to the fragment shader using flat/nointerpolation attribute.
 * This is important for performance on hardware where primitive id can't be accessed efficiently in fragment shader.
 * The reorder table stores the original vertex id for each vertex in the new index buffer, and should be used in the vertex shader to load vertex data.
 * The provoking vertex is assumed to be the first vertex in the triangle; if this is not the case (OpenGL), rotate each triangle (abc -> bca) before rendering.
 * For maximum efficiency the input index buffer should be optimized for vertex cache first.
 *
 * destination must contain enough space for the resulting index buffer (index_count elements)
 * reorder must contain enough space for the worst case reorder table (vertex_count + index_count/3 elements)
 */
NANITE_MESHOPTIMIZER_API size_t nanite_meshopt_generateProvokingIndexBuffer(unsigned int* destination, unsigned int* reorder, const unsigned int* indices, size_t index_count, size_t vertex_count);

/**
 * Vertex transform cache optimizer
 * Reorders indices to reduce the number of GPU vertex shader invocations
 * If index buffer contains multiple ranges for multiple draw calls, this function needs to be called on each range individually.
 *
 * destination must contain enough space for the resulting index buffer (index_count elements)
 */
NANITE_MESHOPTIMIZER_API void nanite_meshopt_optimizeVertexCache(unsigned int* destination, const unsigned int* indices, size_t index_count, size_t vertex_count);

/**
 * Vertex transform cache optimizer for strip-like caches
 * Produces inferior results to nanite_meshopt_optimizeVertexCache from the GPU vertex cache perspective
 * However, the resulting index order is more optimal if the goal is to reduce the triangle strip length or improve compression efficiency
 *
 * destination must contain enough space for the resulting index buffer (index_count elements)
 */
NANITE_MESHOPTIMIZER_API void nanite_meshopt_optimizeVertexCacheStrip(unsigned int* destination, const unsigned int* indices, size_t index_count, size_t vertex_count);

/**
 * Vertex transform cache optimizer for FIFO caches
 * Reorders indices to reduce the number of GPU vertex shader invocations
 * Generally takes ~3x less time to optimize meshes but produces inferior results compared to nanite_meshopt_optimizeVertexCache
 * If index buffer contains multiple ranges for multiple draw calls, this function needs to be called on each range individually.
 *
 * destination must contain enough space for the resulting index buffer (index_count elements)
 * cache_size should be less than the actual GPU cache size to avoid cache thrashing
 */
NANITE_MESHOPTIMIZER_API void nanite_meshopt_optimizeVertexCacheFifo(unsigned int* destination, const unsigned int* indices, size_t index_count, size_t vertex_count, unsigned int cache_size);

/**
 * Overdraw optimizer
 * Reorders indices to reduce the number of GPU vertex shader invocations and the pixel overdraw
 * If index buffer contains multiple ranges for multiple draw calls, this function needs to be called on each range individually.
 *
 * destination must contain enough space for the resulting index buffer (index_count elements)
 * indices must contain index data that is the result of nanite_meshopt_optimizeVertexCache (*not* the original mesh indices!)
 * vertex_positions should have float3 position in the first 12 bytes of each vertex
 * threshold indicates how much the overdraw optimizer can degrade vertex cache efficiency (1.05 = up to 5%) to reduce overdraw more efficiently
 */
NANITE_MESHOPTIMIZER_API void nanite_meshopt_optimizeOverdraw(unsigned int* destination, const unsigned int* indices, size_t index_count, const float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride, float threshold);

/**
 * Vertex fetch cache optimizer
 * Reorders vertices and changes indices to reduce the amount of GPU memory fetches during vertex processing
 * Returns the number of unique vertices, which is the same as input vertex count unless some vertices are unused
 * This function works for a single vertex stream; for multiple vertex streams, use nanite_meshopt_optimizeVertexFetchRemap + nanite_meshopt_remapVertexBuffer for each stream.
 *
 * destination must contain enough space for the resulting vertex buffer (vertex_count elements)
 * indices is used both as an input and as an output index buffer
 */
NANITE_MESHOPTIMIZER_API size_t nanite_meshopt_optimizeVertexFetch(void* destination, unsigned int* indices, size_t index_count, const void* vertices, size_t vertex_count, size_t vertex_size);

/**
 * Vertex fetch cache optimizer
 * Generates vertex remap to reduce the amount of GPU memory fetches during vertex processing
 * Returns the number of unique vertices, which is the same as input vertex count unless some vertices are unused
 * The resulting remap table should be used to reorder vertex/index buffers using nanite_meshopt_remapVertexBuffer/nanite_meshopt_remapIndexBuffer
 *
 * destination must contain enough space for the resulting remap table (vertex_count elements)
 */
NANITE_MESHOPTIMIZER_API size_t nanite_meshopt_optimizeVertexFetchRemap(unsigned int* destination, const unsigned int* indices, size_t index_count, size_t vertex_count);

/**
 * Index buffer encoder
 * Encodes index data into an array of bytes that is generally much smaller (<1.5 bytes/triangle) and compresses better (<1 bytes/triangle) compared to original.
 * Input index buffer must represent a triangle list.
 * Returns encoded data size on success, 0 on error; the only error condition is if buffer doesn't have enough space
 * For maximum efficiency the index buffer being encoded has to be optimized for vertex cache and vertex fetch first.
 *
 * buffer must contain enough space for the encoded index buffer (use nanite_meshopt_encodeIndexBufferBound to compute worst case size)
 */
NANITE_MESHOPTIMIZER_API size_t nanite_meshopt_encodeIndexBuffer(unsigned char* buffer, size_t buffer_size, const unsigned int* indices, size_t index_count);
NANITE_MESHOPTIMIZER_API size_t nanite_meshopt_encodeIndexBufferBound(size_t index_count, size_t vertex_count);

/**
 * Set index encoder format version (defaults to 1)
 * This function is not thread safe and must not be called concurrently with nanite_meshopt_encodeIndexBuffer/nanite_meshopt_encodeIndexSequence.
 *
 * version must specify the data format version to encode; valid values are 0 (decodable by all library versions) and 1 (decodable by 0.14+)
 */
NANITE_MESHOPTIMIZER_API void nanite_meshopt_encodeIndexVersion(int version);

/**
 * Index buffer decoder
 * Decodes index data from an array of bytes generated by nanite_meshopt_encodeIndexBuffer
 * Returns 0 if decoding was successful, and an error code otherwise
 * The decoder is safe to use for untrusted input, but it may produce garbage data (e.g. out of range indices).
 *
 * destination must contain enough space for the resulting index buffer (index_count elements)
 */
NANITE_MESHOPTIMIZER_API int nanite_meshopt_decodeIndexBuffer(void* destination, size_t index_count, size_t index_size, const unsigned char* buffer, size_t buffer_size);

/**
 * Get encoded index format version
 * Returns format version of the encoded index buffer/sequence, or -1 if the buffer header is invalid
 * Note that a non-negative value doesn't guarantee that the buffer will be decoded correctly if the input is malformed.
 */
NANITE_MESHOPTIMIZER_API int nanite_meshopt_decodeIndexVersion(const unsigned char* buffer, size_t buffer_size);

/**
 * Index sequence encoder
 * Encodes index sequence into an array of bytes that is generally smaller and compresses better compared to original.
 * Input index sequence can represent arbitrary topology; for triangle lists nanite_meshopt_encodeIndexBuffer is likely to be better.
 * Returns encoded data size on success, 0 on error; the only error condition is if buffer doesn't have enough space
 *
 * buffer must contain enough space for the encoded index sequence (use nanite_meshopt_encodeIndexSequenceBound to compute worst case size)
 */
NANITE_MESHOPTIMIZER_API size_t nanite_meshopt_encodeIndexSequence(unsigned char* buffer, size_t buffer_size, const unsigned int* indices, size_t index_count);
NANITE_MESHOPTIMIZER_API size_t nanite_meshopt_encodeIndexSequenceBound(size_t index_count, size_t vertex_count);

/**
 * Index sequence decoder
 * Decodes index data from an array of bytes generated by nanite_meshopt_encodeIndexSequence
 * Returns 0 if decoding was successful, and an error code otherwise
 * The decoder is safe to use for untrusted input, but it may produce garbage data (e.g. out of range indices).
 *
 * destination must contain enough space for the resulting index sequence (index_count elements)
 */
NANITE_MESHOPTIMIZER_API int nanite_meshopt_decodeIndexSequence(void* destination, size_t index_count, size_t index_size, const unsigned char* buffer, size_t buffer_size);

/**
 * Meshlet encoder
 * Encodes meshlet data into an array of bytes that is generally smaller and compresses better compared to original.
 * Returns encoded data size on success, 0 on error; the only error condition is if buffer doesn't have enough space
 * This function encodes a single meshlet; when encoding multiple meshlets, additional headers may be necessary to store vertex/triangle count and encoded size.
 * For maximum efficiency the meshlet being encoded should be optimized using nanite_meshopt_optimizeMeshletLevel with level 1+ (3 recommended); additionally, vertex reference data should be optimized for locality (fetch).
 *
 * buffer must contain enough space for the encoded meshlet (use nanite_meshopt_encodeMeshletBound to compute worst case size)
 * vertices may be NULL, in which case vertex_count must be 0 and only triangle data is encoded
 * vertex_count and triangle_count must be <= 256.
 */
NANITE_MESHOPTIMIZER_API size_t nanite_meshopt_encodeMeshlet(unsigned char* buffer, size_t buffer_size, const unsigned int* vertices, size_t vertex_count, const unsigned char* triangles, size_t triangle_count);
NANITE_MESHOPTIMIZER_API size_t nanite_meshopt_encodeMeshletBound(size_t max_vertices, size_t max_triangles);

/**
 * Meshlet decoder
 * Decodes meshlet data from an array of bytes generated by nanite_meshopt_encodeMeshlet
 * Returns 0 if decoding was successful, and an error code otherwise
 * The decoder is safe to use for untrusted input, but it may produce garbage data.
 *
 * vertices must contain enough space for the resulting vertex data, aligned to 4 bytes (align(vertex_count * vertex_size, 4) bytes)
 * vertex_size must be 2 (16-bit vertex references) or 4 (32-bit vertex references)
 * triangles must contain enough space for the resulting triangle data, aligned to 4 bytes (align(triangle_count * triangle_size, 4) bytes)
 * triangle_size must be 3 (8-bit triangle indices) or 4 (32-bit packed triangles, stored as (a) | (b << 8) | (c << 16))
 * vertex_count, triangle_count match those used during encoding exactly; buffer_size must be equal to the encoded size returned by nanite_meshopt_encodeMeshlet.
 * vertices may be NULL, in which case vertex_count must be 0 and the meshlet must contain just triangle data
 *
 * When using "raw" decoding (nanite_meshopt_decodeMeshletRaw), both vertices and triangles should have available space further aligned to 16 bytes for efficient SIMD decoding.
 */
NANITE_MESHOPTIMIZER_API int nanite_meshopt_decodeMeshlet(void* vertices, size_t vertex_count, size_t vertex_size, void* triangles, size_t triangle_count, size_t triangle_size, const unsigned char* buffer, size_t buffer_size);
NANITE_MESHOPTIMIZER_API int nanite_meshopt_decodeMeshletRaw(unsigned int* vertices, size_t vertex_count, unsigned int* triangles, size_t triangle_count, const unsigned char* buffer, size_t buffer_size);

/**
 * Vertex buffer encoder
 * Encodes vertex data into an array of bytes that is generally smaller and compresses better compared to original.
 * Returns encoded data size on success, 0 on error; the only error condition is if buffer doesn't have enough space
 * This function works for a single vertex stream; for multiple vertex streams, call nanite_meshopt_encodeVertexBuffer for each stream.
 * Note that all vertex_size bytes of each vertex are encoded verbatim, including padding which should be zero-initialized.
 * For maximum efficiency the vertex buffer being encoded has to be quantized and optimized for locality of reference (cache/fetch) first.
 *
 * buffer must contain enough space for the encoded vertex buffer (use nanite_meshopt_encodeVertexBufferBound to compute worst case size)
 * vertex_size must be a multiple of 4 (and <= 256)
 */
NANITE_MESHOPTIMIZER_API size_t nanite_meshopt_encodeVertexBuffer(unsigned char* buffer, size_t buffer_size, const void* vertices, size_t vertex_count, size_t vertex_size);
NANITE_MESHOPTIMIZER_API size_t nanite_meshopt_encodeVertexBufferBound(size_t vertex_count, size_t vertex_size);

/**
 * Vertex buffer encoder
 * Encodes vertex data just like nanite_meshopt_encodeVertexBuffer, but allows to override compression level.
 * For compression level to take effect, the vertex encoding version must be set to 1.
 * The default compression level implied by nanite_meshopt_encodeVertexBuffer is 2.
 *
 * buffer must contain enough space for the encoded vertex buffer (use nanite_meshopt_encodeVertexBufferBound to compute worst case size)
 * vertex_size must be a multiple of 4 (and <= 256)
 * level should be in the range [0, 3] with 0 being the fastest and 3 being the slowest and producing the best compression ratio.
 * version should be -1 to use the default version (specified via nanite_meshopt_encodeVertexVersion), or 0/1 to override the version; per above, level won't take effect if version is 0.
 */
NANITE_MESHOPTIMIZER_API size_t nanite_meshopt_encodeVertexBufferLevel(unsigned char* buffer, size_t buffer_size, const void* vertices, size_t vertex_count, size_t vertex_size, int level, int version);

/**
 * Set vertex encoder format version (defaults to 1)
 * This function is not thread safe and must not be called concurrently with nanite_meshopt_encodeVertexBuffer/nanite_meshopt_encodeVertexBufferLevel.
 *
 * version must specify the data format version to encode; valid values are 0 (decodable by all library versions) and 1 (decodable by 0.23+)
 */
NANITE_MESHOPTIMIZER_API void nanite_meshopt_encodeVertexVersion(int version);

/**
 * Vertex buffer decoder
 * Decodes vertex data from an array of bytes generated by nanite_meshopt_encodeVertexBuffer
 * Returns 0 if decoding was successful, and an error code otherwise
 * The decoder is safe to use for untrusted input, but it may produce garbage data.
 *
 * destination must contain enough space for the resulting vertex buffer (vertex_count * vertex_size bytes)
 * vertex_size must be a multiple of 4 (and <= 256)
 */
NANITE_MESHOPTIMIZER_API int nanite_meshopt_decodeVertexBuffer(void* destination, size_t vertex_count, size_t vertex_size, const unsigned char* buffer, size_t buffer_size);

/**
 * Get encoded vertex format version
 * Returns format version of the encoded vertex buffer, or -1 if the buffer header is invalid
 * Note that a non-negative value doesn't guarantee that the buffer will be decoded correctly if the input is malformed.
 */
NANITE_MESHOPTIMIZER_API int nanite_meshopt_decodeVertexVersion(const unsigned char* buffer, size_t buffer_size);

/**
 * Vertex buffer filters
 * These functions can be used to filter output of nanite_meshopt_decodeVertexBuffer in-place.
 *
 * nanite_meshopt_decodeFilterOct decodes octahedral encoding of a unit vector with K-bit signed X/Y as an input; Z must store 1.0f.
 * Each component is stored as an 8-bit or 16-bit normalized integer; stride must be equal to 4 or 8. W is preserved as is.
 *
 * nanite_meshopt_decodeFilterQuat decodes 3-component quaternion encoding with K-bit component encoding and a 2-bit component index indicating which component to reconstruct.
 * Each component is stored as a 16-bit integer; stride must be equal to 8.
 *
 * nanite_meshopt_decodeFilterExp decodes exponential encoding of floating-point data with 8-bit exponent and 24-bit integer mantissa as 2^E*M.
 * Each 32-bit component is decoded in isolation; stride must be divisible by 4.
 *
 * nanite_meshopt_decodeFilterColor decodes RGBA colors from YCoCg (+A) color encoding where RGB is converted to YCoCg space with K-bit component encoding, and A is stored using K-1 bits.
 * Each component is stored as an 8-bit or 16-bit normalized integer; stride must be equal to 4 or 8.
 */
NANITE_MESHOPTIMIZER_API void nanite_meshopt_decodeFilterOct(void* buffer, size_t count, size_t stride);
NANITE_MESHOPTIMIZER_API void nanite_meshopt_decodeFilterQuat(void* buffer, size_t count, size_t stride);
NANITE_MESHOPTIMIZER_API void nanite_meshopt_decodeFilterExp(void* buffer, size_t count, size_t stride);
NANITE_MESHOPTIMIZER_API void nanite_meshopt_decodeFilterColor(void* buffer, size_t count, size_t stride);

/**
 * Vertex buffer filter encoders
 * These functions can be used to encode data in a format that nanite_meshopt_decodeFilter can decode
 *
 * nanite_meshopt_encodeFilterOct encodes unit vectors with K-bit (2 <= K <= 16) signed X/Y as an output.
 * Each component is stored as an 8-bit or 16-bit normalized integer; stride must be equal to 4 (K <= 8) or 8 (K <= 16). Z will store 1.0f, W is preserved as is.
 * Input data must contain 4 floats for every vector (count*4 total).
 *
 * nanite_meshopt_encodeFilterQuat encodes unit quaternions with K-bit (4 <= K <= 16) component encoding.
 * Each component is stored as a 16-bit integer; stride must be equal to 8.
 * Input data must contain 4 floats for every quaternion (count*4 total).
 *
 * nanite_meshopt_encodeFilterExp encodes arbitrary (finite) floating-point data with 8-bit exponent and K-bit integer mantissa (1 <= K <= 24).
 * Exponent can be shared between all components of a given vector as defined by stride or all values of a given component; stride must be divisible by 4 (and <= 256).
 * Input data must contain stride/4 floats for every vector (count*stride/4 total).
 *
 * nanite_meshopt_encodeFilterColor encodes RGBA color data by converting RGB to YCoCg color space with K-bit (2 <= K <= 16) component encoding; A is stored using K-1 bits.
 * Each component is stored as an 8-bit or 16-bit integer; stride must be equal to 4 (K <= 8) or 8 (K <= 16).
 * Input data must contain 4 floats for every color (count*4 total).
 */
enum nanite_meshopt_EncodeExpMode
{
	/* When encoding exponents, use separate values for each component (maximum quality) */
	nanite_meshopt_EncodeExpSeparate,
	/* When encoding exponents, use shared value for all components of each vector (better compression) */
	nanite_meshopt_EncodeExpSharedVector,
	/* When encoding exponents, use shared value for each component of all vectors (best compression) */
	nanite_meshopt_EncodeExpSharedComponent,
	/* When encoding exponents, use separate values for each component, but clamp to 0 (good quality if very small values are not important) */
	nanite_meshopt_EncodeExpClamped,
};

NANITE_MESHOPTIMIZER_API void nanite_meshopt_encodeFilterOct(void* destination, size_t count, size_t stride, int bits, const float* data);
NANITE_MESHOPTIMIZER_API void nanite_meshopt_encodeFilterQuat(void* destination, size_t count, size_t stride, int bits, const float* data);
NANITE_MESHOPTIMIZER_API void nanite_meshopt_encodeFilterExp(void* destination, size_t count, size_t stride, int bits, const float* data, enum nanite_meshopt_EncodeExpMode mode);
NANITE_MESHOPTIMIZER_API void nanite_meshopt_encodeFilterColor(void* destination, size_t count, size_t stride, int bits, const float* data);

/**
 * Simplification options
 */
enum
{
	/* Do not move vertices that are located on the topological border (vertices on triangle edges that don't have a paired triangle). Useful for simplifying portions of the larger mesh. */
	nanite_meshopt_SimplifyLockBorder = 1 << 0,
	/* Improve simplification performance assuming input indices are a sparse subset of the mesh. Note that error becomes relative to subset extents. */
	nanite_meshopt_SimplifySparse = 1 << 1,
	/* Treat error limit and resulting error as absolute instead of relative to mesh extents. */
	nanite_meshopt_SimplifyErrorAbsolute = 1 << 2,
	/* Remove disconnected parts of the mesh during simplification incrementally, regardless of the topological restrictions inside components. */
	nanite_meshopt_SimplifyPrune = 1 << 3,
	/* Produce more regular triangle sizes and shapes during simplification, at some cost to geometric and attribute quality. */
	nanite_meshopt_SimplifyRegularize = 1 << 4,
	/* Allow collapses across attribute discontinuities, except for vertices that are tagged with nanite_meshopt_SimplifyVertex_Protect in vertex_lock. */
	nanite_meshopt_SimplifyPermissive = 1 << 5,
	/* Produce more regular triangle sizes and shapes during simplification, at a small cost to geometric and attribute quality. */
	nanite_meshopt_SimplifyRegularizeLight = 1 << 6,
	/* Experimental: Try to preserve fold lines between opposite-facing triangles, at a small performance cost. */
	nanite_meshopt_SimplifyPreserveFolds = 1 << 7,
	/* Experimental: Clamp attribute error to match position error scale and avoid extreme error values in areas with high attribute variance. */
	nanite_meshopt_SimplifyErrorClamped = 1 << 8,
};

/**
 * Simplification vertex flags/locks, for use in `vertex_lock` arrays in simplification APIs
 */
enum
{
	/* Do not move this vertex. */
	nanite_meshopt_SimplifyVertex_Lock = 1 << 0,
	/* Protect attribute discontinuity at this vertex; must be used together with nanite_meshopt_SimplifyPermissive option. */
	nanite_meshopt_SimplifyVertex_Protect = 1 << 1,
	/* Increase priority for this vertex, making it more likely that it's preserved during simplification. */
	nanite_meshopt_SimplifyVertex_Priority = 1 << 2,
};

/**
 * Mesh simplifier
 * Reduces the number of triangles in the mesh, attempting to preserve mesh appearance as much as possible
 * The algorithm tries to preserve mesh topology and can stop short of the target goal based on topology constraints or target error.
 * If not all attributes from the input mesh are needed, it's recommended to reindex the mesh without them prior to simplification.
 * Returns the number of indices after simplification, with destination containing new index data
 *
 * The resulting index buffer references vertices from the original vertex buffer.
 * If the original vertex data isn't needed, creating a compact vertex buffer using nanite_meshopt_optimizeVertexFetch is recommended.
 *
 * destination must contain enough space for the target index buffer, worst case is index_count elements (*not* target_index_count)!
 * vertex_positions should have float3 position in the first 12 bytes of each vertex
 * target_error represents the error relative to mesh extents that can be tolerated, e.g. 0.01 = 1% deformation (unless absolute error option is used)
 * options must be a bitmask composed of nanite_meshopt_SimplifyX options; 0 is a safe default
 * result_error can be NULL; when it's not NULL, it will contain the resulting (relative/absolute) error after simplification
 */
NANITE_MESHOPTIMIZER_API size_t nanite_meshopt_simplify(unsigned int* destination, const unsigned int* indices, size_t index_count, const float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride, size_t target_index_count, float target_error, unsigned int options, float* result_error);

/**
 * Mesh simplifier with attribute metric
 * Reduces the number of triangles in the mesh, attempting to preserve mesh appearance as much as possible.
 * Similar to nanite_meshopt_simplify, but incorporates attribute values into the error metric used to prioritize simplification order.
 * The algorithm tries to preserve mesh topology and can stop short of the target goal based on topology constraints or target error.
 * If not all attributes from the input mesh are needed, it's recommended to reindex the mesh without them prior to simplification.
 * Returns the number of indices after simplification, with destination containing new index data
 *
 * The resulting index buffer references vertices from the original vertex buffer.
 * If the original vertex data isn't needed, creating a compact vertex buffer using nanite_meshopt_optimizeVertexFetch is recommended.
 * Note that the number of attributes with non-zero weights affects memory requirements and running time.
 *
 * destination must contain enough space for the target index buffer, worst case is index_count elements (*not* target_index_count)!
 * vertex_positions should have float3 position in the first 12 bytes of each vertex
 * vertex_attributes should have attribute_count floats for each vertex
 * attribute_weights should have attribute_count floats in total; the weights determine relative priority of attributes between each other and wrt position
 * attribute_count must be <= 32
 * vertex_lock can be NULL; when it's not NULL, it should have a value for each vertex composed of nanite_meshopt_SimplifyVertex_* flags
 * target_error represents the error relative to mesh extents that can be tolerated, e.g. 0.01 = 1% deformation (unless absolute error option is used)
 * options must be a bitmask composed of nanite_meshopt_SimplifyX options; 0 is a safe default
 * result_error can be NULL; when it's not NULL, it will contain the resulting (relative/absolute) error after simplification
 */
NANITE_MESHOPTIMIZER_API size_t nanite_meshopt_simplifyWithAttributes(unsigned int* destination, const unsigned int* indices, size_t index_count, const float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride, const float* vertex_attributes, size_t vertex_attributes_stride, const float* attribute_weights, size_t attribute_count, const unsigned char* vertex_lock, size_t target_index_count, float target_error, unsigned int options, float* result_error);

/**
 * Mesh simplifier with position/attribute update
 * Reduces the number of triangles in the mesh, attempting to preserve mesh appearance as much as possible.
 * Similar to nanite_meshopt_simplifyWithAttributes, but destructively updates positions and attribute values for optimal appearance.
 * The algorithm tries to preserve mesh topology and can stop short of the target goal based on topology constraints or target error.
 * If not all attributes from the input mesh are needed, it's recommended to reindex the mesh without them prior to simplification.
 * Returns the number of indices after simplification, indices are destructively updated with new index data
 *
 * The updated index buffer references vertices from the original vertex buffer, however the vertex positions and attributes are updated in-place.
 * Creating a compact vertex buffer using nanite_meshopt_optimizeVertexFetch is recommended; if the original vertex data is needed, it should be copied before simplification.
 * Note that the number of attributes with non-zero weights affects memory requirements and running time. Attributes with zero weights are not updated.
 *
 * vertex_positions should have float3 position in the first 12 bytes of each vertex
 * vertex_attributes should have attribute_count floats for each vertex
 * attribute_weights should have attribute_count floats in total; the weights determine relative priority of attributes between each other and wrt position
 * attribute_count must be <= 32
 * vertex_lock can be NULL; when it's not NULL, it should have a value for each vertex composed of nanite_meshopt_SimplifyVertex_* flags
 * target_error represents the error relative to mesh extents that can be tolerated, e.g. 0.01 = 1% deformation (unless absolute error option is used)
 * options must be a bitmask composed of nanite_meshopt_SimplifyX options; 0 is a safe default
 * result_error can be NULL; when it's not NULL, it will contain the resulting (relative/absolute) error after simplification
 */
NANITE_MESHOPTIMIZER_API size_t nanite_meshopt_simplifyWithUpdate(unsigned int* indices, size_t index_count, float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride, float* vertex_attributes, size_t vertex_attributes_stride, const float* attribute_weights, size_t attribute_count, const unsigned char* vertex_lock, size_t target_index_count, float target_error, unsigned int options, float* result_error);

/**
 * Mesh simplifier (sloppy)
 * Reduces the number of triangles in the mesh, sacrificing mesh appearance for simplification performance
 * The algorithm doesn't preserve mesh topology but can stop short of the target goal based on target error.
 * Returns the number of indices after simplification, with destination containing new index data
 * The resulting index buffer references vertices from the original vertex buffer.
 * If the original vertex data isn't needed, creating a compact vertex buffer using nanite_meshopt_optimizeVertexFetch is recommended.
 *
 * destination must contain enough space for the target index buffer, worst case is index_count elements (*not* target_index_count)!
 * vertex_positions should have float3 position in the first 12 bytes of each vertex
 * vertex_lock can be NULL; when it's not NULL, it should have a value for each vertex; vertices that can't be moved should set 1 consistently for all indices with the same position
 * target_error represents the error relative to mesh extents that can be tolerated, e.g. 0.01 = 1% deformation; value range [0..1]
 * result_error can be NULL; when it's not NULL, it will contain the resulting (relative) error after simplification
 */
NANITE_MESHOPTIMIZER_API size_t nanite_meshopt_simplifySloppy(unsigned int* destination, const unsigned int* indices, size_t index_count, const float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride, const unsigned char* vertex_lock, size_t target_index_count, float target_error, float* result_error);

/**
 * Mesh simplifier (pruner)
 * Reduces the number of triangles in the mesh by removing small isolated parts of the mesh
 * Returns the number of indices after simplification, with destination containing new index data
 * The resulting index buffer references vertices from the original vertex buffer.
 * If the original vertex data isn't needed, creating a compact vertex buffer using nanite_meshopt_optimizeVertexFetch is recommended.
 *
 * destination must contain enough space for the target index buffer, worst case is index_count elements
 * vertex_positions should have float3 position in the first 12 bytes of each vertex
 * target_error represents the error relative to mesh extents that can be tolerated, e.g. 0.01 = 1% deformation; value range [0..1]
 */
NANITE_MESHOPTIMIZER_API size_t nanite_meshopt_simplifyPrune(unsigned int* destination, const unsigned int* indices, size_t index_count, const float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride, float target_error);

/**
 * Point cloud simplifier
 * Reduces the number of points in the cloud to reach the given target
 * Returns the number of points after simplification, with destination containing new index data
 * The resulting index buffer references vertices from the original vertex buffer.
 * If the original vertex data isn't needed, creating a compact vertex buffer using nanite_meshopt_optimizeVertexFetch is recommended.
 *
 * destination must contain enough space for the target index buffer (target_vertex_count elements)
 * vertex_positions should have float3 position in the first 12 bytes of each vertex
 * vertex_colors can be NULL; when it's not NULL, it should have float3 color in the first 12 bytes of each vertex
 * color_weight determines relative priority of color wrt position; 1.0 is a safe default
 */
NANITE_MESHOPTIMIZER_API size_t nanite_meshopt_simplifyPoints(unsigned int* destination, const float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride, const float* vertex_colors, size_t vertex_colors_stride, float color_weight, size_t target_vertex_count);

/**
 * Returns the error scaling factor used by the simplifier to convert between absolute and relative extents
 *
 * Absolute error must be *divided* by the scaling factor before passing it to nanite_meshopt_simplify as target_error
 * Relative error returned by nanite_meshopt_simplify via result_error must be *multiplied* by the scaling factor to get absolute error.
 */
NANITE_MESHOPTIMIZER_API float nanite_meshopt_simplifyScale(const float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride);

/**
 * Mesh stripifier
 * Converts a previously vertex cache optimized triangle list to triangle strip, stitching strips using restart index or degenerate triangles
 * Returns the number of indices in the resulting strip, with destination containing new index data
 * For maximum efficiency the index buffer being converted has to be optimized for vertex cache first.
 * Using restart indices can result in ~5-10% smaller index buffers, but on some GPUs restart indices may result in decreased performance.
 *
 * destination must contain enough space for the target index buffer, worst case can be computed with nanite_meshopt_stripifyBound
 * restart_index should be 0xffff or 0xffffffff depending on index size, or 0 to use degenerate triangles
 */
NANITE_MESHOPTIMIZER_API size_t nanite_meshopt_stripify(unsigned int* destination, const unsigned int* indices, size_t index_count, size_t vertex_count, unsigned int restart_index);
NANITE_MESHOPTIMIZER_API size_t nanite_meshopt_stripifyBound(size_t index_count);

/**
 * Mesh unstripifier
 * Converts a triangle strip to a triangle list
 * Returns the number of indices in the resulting list, with destination containing new index data
 *
 * destination must contain enough space for the target index buffer, worst case can be computed with nanite_meshopt_unstripifyBound
 */
NANITE_MESHOPTIMIZER_API size_t nanite_meshopt_unstripify(unsigned int* destination, const unsigned int* indices, size_t index_count, unsigned int restart_index);
NANITE_MESHOPTIMIZER_API size_t nanite_meshopt_unstripifyBound(size_t index_count);

struct nanite_meshopt_VertexCacheStatistics
{
	unsigned int vertices_transformed;
	unsigned int warps_executed;
	float acmr; /* transformed vertices / triangle count; best case 0.5, worst case 3.0, optimum depends on topology */
	float atvr; /* transformed vertices / vertex count; best case 1.0, worst case 6.0, optimum is 1.0 (each vertex is transformed once) */
};

/**
 * Vertex transform cache analyzer
 * Returns cache hit statistics using a simplified FIFO model
 * Results may not match actual GPU performance
 */
NANITE_MESHOPTIMIZER_API struct nanite_meshopt_VertexCacheStatistics nanite_meshopt_analyzeVertexCache(const unsigned int* indices, size_t index_count, size_t vertex_count, unsigned int cache_size, unsigned int warp_size, unsigned int primgroup_size);

struct nanite_meshopt_VertexFetchStatistics
{
	unsigned int bytes_fetched;
	float overfetch; /* fetched bytes / vertex buffer size; best case 1.0 (each byte is fetched once) */
};

/**
 * Vertex fetch cache analyzer
 * Returns cache hit statistics using a simplified direct mapped model
 * Results may not match actual GPU performance
 */
NANITE_MESHOPTIMIZER_API struct nanite_meshopt_VertexFetchStatistics nanite_meshopt_analyzeVertexFetch(const unsigned int* indices, size_t index_count, size_t vertex_count, size_t vertex_size);

struct nanite_meshopt_OverdrawStatistics
{
	unsigned int pixels_covered;
	unsigned int pixels_shaded;
	float overdraw; /* shaded pixels / covered pixels; best case 1.0 */
};

/**
 * Overdraw analyzer
 * Returns overdraw statistics using a software rasterizer
 * Results may not match actual GPU performance
 *
 * vertex_positions should have float3 position in the first 12 bytes of each vertex
 */
NANITE_MESHOPTIMIZER_API struct nanite_meshopt_OverdrawStatistics nanite_meshopt_analyzeOverdraw(const unsigned int* indices, size_t index_count, const float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride);

struct nanite_meshopt_CoverageStatistics
{
	float coverage[3];
	float extent; /* viewport size in mesh coordinates */
};

/**
 * Coverage analyzer
 * Returns coverage statistics (ratio of viewport pixels covered from each axis) using a software rasterizer
 *
 * vertex_positions should have float3 position in the first 12 bytes of each vertex
 */
NANITE_MESHOPTIMIZER_API struct nanite_meshopt_CoverageStatistics nanite_meshopt_analyzeCoverage(const unsigned int* indices, size_t index_count, const float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride);

/**
 * Meshlet is a small mesh cluster (subset) that consists of:
 * - triangles, an 8-bit micro triangle (index) buffer, that for each triangle specifies three local vertices to use;
 * - vertices, a 32-bit vertex indirection buffer, that for each local vertex specifies which mesh vertex to fetch vertex attributes from.
 *
 * For efficiency, meshlet triangles and vertices are packed into two large arrays; this structure contains offsets and counts to access the data.
 */
struct nanite_meshopt_Meshlet
{
	/* offsets within meshlet_vertices and meshlet_triangles arrays with meshlet data */
	unsigned int vertex_offset;
	unsigned int triangle_offset;

	/* number of vertices and triangles used in the meshlet; data is stored in consecutive range [offset..offset+count) for vertices and [offset..offset+count*3) for triangles */
	unsigned int vertex_count;
	unsigned int triangle_count;
};

/**
 * Meshlet builder
 * Splits the mesh into a set of meshlets where each meshlet has a micro index buffer indexing into meshlet vertices that refer to the original vertex buffer
 * The resulting data can be used to render meshes using NVidia programmable mesh shading pipeline, or in other cluster-based renderers.
 * When targeting mesh shading hardware, for maximum efficiency meshlets should be further optimized using nanite_meshopt_optimizeMeshlet.
 * When using buildMeshlets, vertex positions need to be provided to minimize the size of the resulting clusters.
 * When using buildMeshletsScan, for maximum efficiency the index buffer being converted has to be optimized for vertex cache first.
 *
 * meshlets must contain enough space for all meshlets, worst case size can be computed with nanite_meshopt_buildMeshletsBound
 * meshlet_vertices must contain enough space for all meshlets, worst case is index_count elements (*not* vertex_count!)
 * meshlet_triangles must contain enough space for all meshlets, worst case is index_count elements
 * vertex_positions should have float3 position in the first 12 bytes of each vertex
 * max_vertices and max_triangles must not exceed implementation limits (max_vertices <= 256, max_triangles <= 512)
 * cone_weight should be set to 0 when cone culling is not used, and a value between 0 and 1 otherwise to balance between cluster size and cone culling efficiency
 */
NANITE_MESHOPTIMIZER_API size_t nanite_meshopt_buildMeshlets(struct nanite_meshopt_Meshlet* meshlets, unsigned int* meshlet_vertices, unsigned char* meshlet_triangles, const unsigned int* indices, size_t index_count, const float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride, size_t max_vertices, size_t max_triangles, float cone_weight);
NANITE_MESHOPTIMIZER_API size_t nanite_meshopt_buildMeshletsScan(struct nanite_meshopt_Meshlet* meshlets, unsigned int* meshlet_vertices, unsigned char* meshlet_triangles, const unsigned int* indices, size_t index_count, size_t vertex_count, size_t max_vertices, size_t max_triangles);
NANITE_MESHOPTIMIZER_API size_t nanite_meshopt_buildMeshletsBound(size_t index_count, size_t max_vertices, size_t max_triangles);

/**
 * Meshlet builder with flexible cluster sizes
 * Splits the mesh into a set of meshlets, similarly to nanite_meshopt_buildMeshlets, but allows to specify minimum and maximum number of triangles per meshlet.
 * Clusters between min and max triangle counts are split when the cluster size would have exceeded the expected cluster size by more than split_factor.
 *
 * meshlets must contain enough space for all meshlets, worst case size can be computed with nanite_meshopt_buildMeshletsBound using min_triangles (*not* max!)
 * meshlet_vertices must contain enough space for all meshlets, worst case is index_count elements (*not* vertex_count!)
 * meshlet_triangles must contain enough space for all meshlets, worst case is index_count elements
 * vertex_positions should have float3 position in the first 12 bytes of each vertex
 * max_vertices, min_triangles and max_triangles must not exceed implementation limits (max_vertices <= 256, max_triangles <= 512; min_triangles <= max_triangles)
 * cone_weight should be set to 0 when cone culling is not used, and a value between 0 and 1 otherwise to balance between cluster size and cone culling efficiency
 * split_factor should be set to a non-negative value; when greater than 0, clusters that have large bounds may be split unless they are under the min_triangles threshold
 */
NANITE_MESHOPTIMIZER_API size_t nanite_meshopt_buildMeshletsFlex(struct nanite_meshopt_Meshlet* meshlets, unsigned int* meshlet_vertices, unsigned char* meshlet_triangles, const unsigned int* indices, size_t index_count, const float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride, size_t max_vertices, size_t min_triangles, size_t max_triangles, float cone_weight, float split_factor);

/**
 * Meshlet builder that produces clusters optimized for raytracing
 * Splits the mesh into a set of meshlets, similarly to nanite_meshopt_buildMeshlets, but optimizes cluster subdivision for raytracing and allows to specify minimum and maximum number of triangles per meshlet.
 *
 * meshlets must contain enough space for all meshlets, worst case size can be computed with nanite_meshopt_buildMeshletsBound using min_triangles (*not* max!)
 * meshlet_vertices must contain enough space for all meshlets, worst case is index_count elements (*not* vertex_count!)
 * meshlet_triangles must contain enough space for all meshlets, worst case is index_count elements
 * vertex_positions should have float3 position in the first 12 bytes of each vertex
 * max_vertices, min_triangles and max_triangles must not exceed implementation limits (max_vertices <= 256, max_triangles <= 512; min_triangles <= max_triangles)
 * fill_weight allows to prioritize clusters that are closer to maximum size at some cost to SAH quality; 0.5 is a safe default
 */
NANITE_MESHOPTIMIZER_API size_t nanite_meshopt_buildMeshletsSpatial(struct nanite_meshopt_Meshlet* meshlets, unsigned int* meshlet_vertices, unsigned char* meshlet_triangles, const unsigned int* indices, size_t index_count, const float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride, size_t max_vertices, size_t min_triangles, size_t max_triangles, float fill_weight);

/**
 * Meshlet optimizer
 * Reorders meshlet vertices and triangles to maximize locality which can improve rasterizer throughput or ray tracing performance when using fast-build modes.
 *
 * meshlet_triangles and meshlet_vertices must refer to meshlet data; when buildMeshlets* is used, these need to be computed from meshlet's vertex_offset and triangle_offset
 * triangle_count and vertex_count must not exceed implementation limits (vertex_count <= 256, triangle_count <= 512)
 */
NANITE_MESHOPTIMIZER_API void nanite_meshopt_optimizeMeshlet(unsigned int* meshlet_vertices, unsigned char* meshlet_triangles, size_t triangle_count, size_t vertex_count);

/**
 * Meshlet optimizer
 * Reorders meshlet vertices and triangles to maximize locality, with higher levels resulting in smaller compressed size at the cost of optimization time.
 * At level 0 the result is equivalent to nanite_meshopt_optimizeMeshlet; levels >= 1 may rotate triangle corners to improve compression (which can change provoking vertex and affect OMM data).
 *
 * level should be in the range [0, 9] with 0 equivalent to nanite_meshopt_optimizeMeshlet and 9 being the slowest; the sweet spot for compression ratio is around 3
 */
NANITE_MESHOPTIMIZER_API void nanite_meshopt_optimizeMeshletLevel(unsigned int* meshlet_vertices, size_t vertex_count, unsigned char* meshlet_triangles, size_t triangle_count, int level);

struct nanite_meshopt_Bounds
{
	/* bounding sphere, useful for frustum and occlusion culling */
	float center[3];
	float radius;

	/* normal cone, useful for backface culling */
	float cone_apex[3];
	float cone_axis[3];
	float cone_cutoff; /* = cos(angle/2) */

	/* normal cone axis and cutoff, stored in 8-bit SNORM format; decode using x/127.0 */
	signed char cone_axis_s8[3];
	signed char cone_cutoff_s8;
};

/**
 * Cluster bounds generator
 * Creates bounding volumes that can be used for frustum, backface and occlusion culling.
 *
 * For backface culling with orthographic projection, use the following formula to reject backfacing clusters:
 *   dot(view, cone_axis) >= cone_cutoff
 *
 * For perspective projection, you can use the formula that needs cone apex in addition to axis & cutoff:
 *   dot(normalize(cone_apex - camera_position), cone_axis) >= cone_cutoff
 *
 * Alternatively, you can use the formula that doesn't need cone apex and uses bounding sphere instead:
 *   dot(normalize(center - camera_position), cone_axis) >= cone_cutoff + radius / length(center - camera_position)
 * or an equivalent formula that doesn't have a singularity at center = camera_position:
 *   dot(center - camera_position, cone_axis) >= cone_cutoff * length(center - camera_position) + radius
 *
 * The formula that uses the apex is slightly more accurate but needs the apex; if you are already using bounding sphere
 * to do frustum/occlusion culling, the formula that doesn't use the apex may be preferable (for derivation see
 * Real-Time Rendering 4th Edition, section 19.3).
 *
 * vertex_positions should have float3 position in the first 12 bytes of each vertex
 * vertex_count should specify the number of vertices in the entire mesh, not cluster or meshlet
 * indices should have at most 256 unique vertex indices
 * index_count/3 and triangle_count must not exceed implementation limits (<= 512)
 */
NANITE_MESHOPTIMIZER_API struct nanite_meshopt_Bounds nanite_meshopt_computeClusterBounds(const unsigned int* indices, size_t index_count, const float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride);
NANITE_MESHOPTIMIZER_API struct nanite_meshopt_Bounds nanite_meshopt_computeMeshletBounds(const unsigned int* meshlet_vertices, const unsigned char* meshlet_triangles, size_t triangle_count, const float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride);

/**
 * Sphere bounds generator
 * Creates bounding sphere around a set of points or a set of spheres; returns the center and radius of the sphere, with other fields of the result set to 0.
 *
 * positions should have float3 position in the first 12 bytes of each element
 * radii can be NULL; when it's not NULL, it should have a non-negative float radius in the first 4 bytes of each element
 */
NANITE_MESHOPTIMIZER_API struct nanite_meshopt_Bounds nanite_meshopt_computeSphereBounds(const float* positions, size_t count, size_t positions_stride, const float* radii, size_t radii_stride);

/**
 * Extract meshlet-local vertex and triangle indices from absolute cluster indices.
 * Fills triangles[] and vertices[] such that vertices[triangles[i]] == indices[i], and returns the number of unique vertices.
 *
 * vertices must contain enough space for the resulting references (up to 256 elements)
 * triangles must contain enough space for local indices (index_count elements)
 * indices should have at most 256 unique vertex indices
 * index_count/3 must not exceed implementation limits (<= 512)
 */
NANITE_MESHOPTIMIZER_API size_t nanite_meshopt_extractMeshletIndices(unsigned int* vertices, unsigned char* triangles, const unsigned int* indices, size_t index_count);

/**
 * Cluster partitioner
 * Partitions clusters into groups of similar size, prioritizing grouping clusters that share vertices or are close to each other.
 * When vertex positions are not provided, only clusters that share vertices will be grouped together, which may result in small partitions for some inputs.
 *
 * destination must contain enough space for the resulting partition data (cluster_count elements)
 * destination[i] will contain the partition id for cluster i, with the total number of partitions returned by the function
 * cluster_indices should have the vertex indices referenced by each cluster, stored sequentially
 * cluster_index_counts should have the number of indices in each cluster; sum of all cluster_index_counts must be equal to total_index_count
 * vertex_positions can be NULL; when it's not NULL, it should have float3 position in the first 12 bytes of each vertex
 * target_partition_size is a target size for each partition, in clusters; the resulting partitions may be smaller or larger (up to target + target/3)
 */
NANITE_MESHOPTIMIZER_API size_t nanite_meshopt_partitionClusters(unsigned int* destination, const unsigned int* cluster_indices, size_t total_index_count, const unsigned int* cluster_index_counts, size_t cluster_count, const float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride, size_t target_partition_size);

/**
 * Spatial sorter
 * Generates a remap table that can be used to reorder points for spatial locality.
 * Resulting remap table maps old vertices to new vertices and can be used in nanite_meshopt_remapVertexBuffer.
 *
 * destination must contain enough space for the resulting remap table (vertex_count elements)
 * vertex_positions should have float3 position in the first 12 bytes of each vertex
 */
NANITE_MESHOPTIMIZER_API void nanite_meshopt_spatialSortRemap(unsigned int* destination, const float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride);

/**
 * Spatial sorter
 * Reorders triangles for spatial locality, and generates a new index buffer. The resulting index buffer can be used with other functions like optimizeVertexCache.
 *
 * destination must contain enough space for the resulting index buffer (index_count elements)
 * vertex_positions should have float3 position in the first 12 bytes of each vertex
 */
NANITE_MESHOPTIMIZER_API void nanite_meshopt_spatialSortTriangles(unsigned int* destination, const unsigned int* indices, size_t index_count, const float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride);

/**
 * Spatial clusterizer
 * Reorders points into clusters optimized for spatial locality, and generates a new index buffer.
 * Ensures the output can be split into cluster_size chunks where each chunk has good positional locality. Only the last chunk will be smaller than cluster_size.
 *
 * destination must contain enough space for the resulting index buffer (vertex_count elements)
 * vertex_positions should have float3 position in the first 12 bytes of each vertex
 */
NANITE_MESHOPTIMIZER_API void nanite_meshopt_spatialClusterPoints(unsigned int* destination, const float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride, size_t cluster_size);

/**
 * Opacity micromap generator (measure)
 * Computes a subdivision level for each input triangle, as well as deduplicating the triangles that reference the same UVs to reduce rasterization requests.
 * Returns the number of OMM entries.
 *
 * levels and sources must contain enough space for the worst case output (index_count/3 elements, one per resulting OMM entry)
 * levels[i] will contain the subdivision level for entry i, with the total number of entries returned by the function; each entry should be rasterized from triangle index sources[i]
 * omm_indices must contain enough space for the resulting OMM indices (index_count/3 elements, one per triangle)
 * vertex_uvs should have float2 texture coordinate in the first 8 bytes of each vertex
 * max_level specifies the maximum subdivision level (0..12)
 * target_edge can be 0; when >0, triangle subdivision is adaptive and targets target_edge^2 texel area
 */
NANITE_MESHOPTIMIZER_API size_t nanite_meshopt_opacityMapMeasure(unsigned char* levels, unsigned int* sources, int* omm_indices, const unsigned int* indices, size_t index_count, const float* vertex_uvs, size_t vertex_count, size_t vertex_uvs_stride, unsigned int texture_width, unsigned int texture_height, int max_level, float target_edge);

/**
 * Opacity micromap generator (rasterize)
 * Rasterizes opacity state for a single triangle entry by sampling the alpha texture, using bilinear filtering and 0.5 alpha cutoff.
 *
 * result should contain enough space for the output opacity data (which can be computed using nanite_meshopt_opacityMapEntrySize)
 * level specifies the subdivision level (0..12)
 * states should be 2 for 2-state format (opaque/transparent) and 4 for 4-state format (opaque/transparent/unknown)
 * uv0/uv1/uv2 should refer to a float2 texture coordinate for each triangle corner; note that micromap data is sensitive to the corner order
 * texture_data should point to the alpha channel of the first pixel, encoded as UNORM8
 * texture_stride specifies the distance in bytes between consecutive pixels, e.g. 4 for RGBA input
 * texture_pitch specifies the distance in bytes between consecutive rows, e.g. 4*texture_width for tightly packed RGBA input
 */
NANITE_MESHOPTIMIZER_API void nanite_meshopt_opacityMapRasterize(unsigned char* result, int level, int states, const float* uv0, const float* uv1, const float* uv2, const unsigned char* texture_data, size_t texture_stride, size_t texture_pitch, unsigned int texture_width, unsigned int texture_height);
NANITE_MESHOPTIMIZER_API size_t nanite_meshopt_opacityMapEntrySize(int level, int states);

/**
 * Opacity micromap generator (compact)
 * Compacts and deduplicates opacity data, merging identical micromap entries and replacing micromap states with special indices (-4..-1) when possible.
 * Returns the number of OMM entries after compaction; the data array should be trimmed using the last offset/size.
 *
 * data should contain opacity data for all input/output entries
 * levels should contain subdivision levels for all input/output entries
 * offsets should contain offset into data[] for each entry
 * levels[i] and offsets[i] will be updated with post-compaction level/offset for entry i, with the total number of entries returned by the function
 * omm_indices should contain indices into the original OMM data, and will be updated with a new index or a special index (-4..-1) when possible
 * states should be 2 for 2-state format (opaque/transparent) and 4 for 4-state format (opaque/transparent/unknown)
 */
NANITE_MESHOPTIMIZER_API size_t nanite_meshopt_opacityMapCompact(unsigned char* data, size_t data_size, unsigned char* levels, unsigned int* offsets, size_t omm_count, int* omm_indices, size_t triangle_count, int states);

/**
 * Tangent generation options
 */
enum
{
	/* Produce tangents compatible with MikkTSpace (same weighting and fallbacks) at the cost of reduced quality. Not recommended unless normal maps are baked. */
	nanite_meshopt_TangentCompatible = 1 << 0,
	/* For vertices only connected to degenerate triangles, output zero tangents instead of an arbitrary fallback.  */
	nanite_meshopt_TangentZeroFallback = 1 << 1,
};

/**
 * Tangent space generator
 * Computes per-corner tangent vectors; for each corner, computes normalized tangent vector (xyz) and orientation (w, +/-1).
 * Bitangent can be reconstructed via cross(normal, tangent.xyz) * tangent.w.
 * To apply tangents to the mesh, either deindex and reindex it with the tangent stream, or copy tangents to existing vertex data while duplicating
 * vertices with different tangent vectors (e.g. on UV mirror seams).
 * Input can be indexed or unindexed (indices=NULL); this does not affect the resulting tangents, but indexed inputs are faster to process.
 *
 * result must contain enough space for the output tangent data (index_count*4 elements)
 * indices can be NULL if the input is unindexed
 * vertex_positions should have float3 position in the first 12 bytes of each vertex
 * vertex_normals should have unit float3 normal in the first 12 bytes of each vertex
 * vertex_uvs should have float2 texture coordinate in the first 8 bytes of each vertex
 */
NANITE_MESHOPTIMIZER_API void nanite_meshopt_generateTangents(float* result, const unsigned int* indices, size_t index_count, const float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride, const float* vertex_normals, size_t vertex_normals_stride, const float* vertex_uvs, size_t vertex_uvs_stride, unsigned int options);

/**
 * Experimental: Normal generator
 * Computes per-corner normal vectors; normals are averaged across soft edges, using crease angle to determine which edges are hard.
 * To apply normals to the mesh, either deindex and reindex it with the normal stream, or copy normals to existing vertex data while duplicating
 * vertices with different normal vectors (on normal seams).
 * Input can be indexed or unindexed (indices=NULL); this does not affect the resulting normals, but indexed inputs are faster to process.
 *
 * result must contain enough space for the output normal data (index_count*3 elements)
 * indices can be NULL if the input is unindexed
 * vertex_positions should have float3 position in the first 12 bytes of each vertex
 * crease_angle specifies the angle in radians below which normals are averaged across edges
 * smoothing specifies the amount of smoothing to apply to resulting normals as a post-process; larger smoothing values take longer, with the recommended range being [0..5].
 */
NANITE_MESHOPTIMIZER_EXPERIMENTAL void nanite_meshopt_generateNormals(float* result, const unsigned int* indices, size_t index_count, const float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride, float crease_angle, float smoothing);

/**
 * Experimental: Remeshing flags
 */
enum
{
	/* Produce a two-sided shell that wraps around surfaces of the original mesh, instead of a solid mesh. */
	nanite_meshopt_RemeshShell = 1 << 0,
	/* Compute optimal output positions that approximate the original surface as closely as possible. */
	nanite_meshopt_RemeshSolve = 1 << 1,
	/* Smooth output positions, adhering to the original surface if solving is enabled. */
	nanite_meshopt_RemeshSmooth = 1 << 2,
	/* Thicken thin surfaces, producing unique vertex positions for each side. */
	nanite_meshopt_RemeshThicken = 1 << 3,
};

/**
 * Experimental: Voxel remesher
 * Generates a new mesh that approximates or refines the original mesh, attempting to preserve mesh appearance at a given voxel resolution.
 * The original topology is not preserved; features that are closer than the voxel size may be merged, and small gaps in the original mesh may be closed.
 * Returns the number of triangles in the new mesh, with destination containing a vertex position for each triangle corner.
 *
 * destination can be NULL; when it's not NULL, it must contain enough space for the resulting triangle buffer (max_triangle_count * 3 vertices, 3 floats per vertex)
 * max_triangle_count is the number of triangles that can be written; when destination is NULL or insufficiently large, the returned value is an upper bound on the number of triangles
 * vertex_positions should have float3 position in the first 12 bytes of each vertex
 * resolution is the dimension of the internal voxel grid and should be in the range [4, 256]
 * options must be a bitmask composed of nanite_meshopt_RemeshX options; 0 is a safe default
 */
NANITE_MESHOPTIMIZER_EXPERIMENTAL size_t nanite_meshopt_remesh(float* destination, size_t max_triangle_count, const unsigned int* indices, size_t index_count, const float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride, int resolution, unsigned int options);

/**
 * Quantize a float into half-precision (as defined by IEEE-754 fp16) floating point value
 * Generates +-inf for overflow, preserves NaN, flushes denormals to zero, rounds to nearest
 * Representable magnitude range: [6e-5; 65504]
 * Maximum relative reconstruction error: 5e-4
 */
NANITE_MESHOPTIMIZER_API unsigned short nanite_meshopt_quantizeHalf(float v);

/**
 * Quantize a float into a floating point value with a limited number of significant mantissa bits, preserving the IEEE-754 fp32 binary representation
 * Preserves infinities/NaN, flushes denormals to zero, rounds to nearest
 * Assumes N is in a valid mantissa precision range, which is 1..23
 */
NANITE_MESHOPTIMIZER_API float nanite_meshopt_quantizeFloat(float v, int N);

/**
 * Reverse quantization of a half-precision (as defined by IEEE-754 fp16) floating point value
 * Preserves Inf/NaN, flushes denormals to zero
 */
NANITE_MESHOPTIMIZER_API float nanite_meshopt_dequantizeHalf(unsigned short h);

/**
 * Compute shared exponent suitable for mesh/cluster position quantization
 * Given mesh or cluster bounds, compute a shared exponent that can be used to quantize any position inside the bounds to a 24-bit integer grid.
 * The resulting output can be stored as a compact bit-stream to be decoded directly in shaders, or to be used as an input to RT BVH builders,
 * for example via D3D12_VERTEX_FORMAT_COMPRESSED1 in DXR2 (max_bits=16).
 *
 * To quantize positions, compute:
 *   scale = pow(2, exponent)
 *   iv = int(round(v / scale))
 * The resulting integer can be stored as signed 24-bit, or as an unsigned offset from a signed 24-bit anchor value, shared between all positions.
 *
 * minv/maxv specify the axis-aligned bounding box of the mesh or cluster; each should refer to a float3 value
 * min_exp specifies the minimum value for the returned exponent, limiting precision to reduce size; e.g. min_exp = -10 limits precision to 1mm given metric units
 * max_bits specifies the maximum allowed number of bits for the quantized integer range (offset from anchor is an unsigned integer up to 2^max_bits-1)
 */
NANITE_MESHOPTIMIZER_API int nanite_meshopt_computePositionExponent(const float* minv, const float* maxv, int min_exp, int max_bits);

/**
 * Set allocation callbacks
 * These callbacks will be used instead of the default operator new/operator delete for all temporary allocations in the library.
 * Note that all algorithms only allocate memory for temporary use.
 * allocate/deallocate are always called in a stack-like order - last pointer to be allocated is deallocated first.
 * This function is not thread safe and must not be called concurrently with any other nanite_meshopt_ function.
 *
 * In shared library builds, allocations from templated index wrappers in this header will only be redirected if NANITE_MESHOPTIMIZER_ALLOC_EXPORT is defined.
 */
NANITE_MESHOPTIMIZER_API void nanite_meshopt_setAllocator(void* (NANITE_MESHOPTIMIZER_ALLOC_CALLCONV* allocate)(size_t), void (NANITE_MESHOPTIMIZER_ALLOC_CALLCONV* deallocate)(void*));

/**
 * Experimental: Enable allocation cache
 * Allocates a fixed number of memory blocks to be used for temporary allocations in the library.
 * Each thread performing temporary allocations can only use one block at a time; block count should be set according to expected concurrency.
 * Once cache is setup, using nanite_meshopt_setAllocator is prohibited; cache needs to be disabled (using block_count=0) before reconfiguring allocation callbacks.
 * This function is not thread safe and must not be called concurrently with any other nanite_meshopt_ function.
 *
 * block_count can be at most 64; when set to 0, the allocation cache is disabled.
 */
NANITE_MESHOPTIMIZER_EXPERIMENTAL void nanite_meshopt_setAllocatorCache(size_t block_count, size_t block_size);

#ifdef __cplusplus
} /* extern "C" */
#endif

/* Quantization into fixed point normalized formats; these are only available as inline C++ functions */
#ifdef __cplusplus
/**
 * Quantize a float in [0..1] range into an N-bit fixed point unorm value
 * Assumes reconstruction function (q / (2^N-1)), which is the case for fixed-function normalized fixed point conversion
 * Maximum reconstruction error: 1/2^(N+1)
 */
inline int nanite_meshopt_quantizeUnorm(float v, int N);

/**
 * Quantize a float in [-1..1] range into an N-bit fixed point snorm value
 * Assumes reconstruction function (q / (2^(N-1)-1)), which is the case for fixed-function normalized fixed point conversion (except early OpenGL versions)
 * Maximum reconstruction error: 1/2^N
 */
inline int nanite_meshopt_quantizeSnorm(float v, int N);
#endif

/**
 * C++ template interface
 *
 * These functions mirror the C interface the library provides, providing template-based overloads so that
 * the caller can use an arbitrary type for the index data, both for input and output.
 * When the supplied type is the same size as that of unsigned int, the wrappers are zero-cost; when it's not,
 * the wrappers end up allocating memory and copying index data to convert from one type to another.
 */
#if defined(__cplusplus) && !defined(NANITE_MESHOPTIMIZER_NO_WRAPPERS)
template <typename T>
inline size_t nanite_meshopt_generateVertexRemap(unsigned int* destination, const T* indices, size_t index_count, const void* vertices, size_t vertex_count, size_t vertex_size);
template <typename T>
inline size_t nanite_meshopt_generateVertexRemapMulti(unsigned int* destination, const T* indices, size_t index_count, size_t vertex_count, const nanite_meshopt_Stream* streams, size_t stream_count);
template <typename F>
inline size_t nanite_meshopt_generateVertexRemapCustom(unsigned int* destination, const unsigned int* indices, size_t index_count, const float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride, F callback);
template <typename T, typename F>
inline size_t nanite_meshopt_generateVertexRemapCustom(unsigned int* destination, const T* indices, size_t index_count, const float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride, F callback);
template <typename T>
inline void nanite_meshopt_remapIndexBuffer(T* destination, const T* indices, size_t index_count, const unsigned int* remap);
template <typename T>
inline size_t nanite_meshopt_filterIndexBuffer(T* destination, const T* indices, size_t index_count, const void* vertices, size_t vertex_count, size_t vertex_size, size_t vertex_stride);
template <typename T>
inline size_t nanite_meshopt_filterIndexBufferMulti(T* destination, const T* indices, size_t index_count, size_t vertex_count, const struct nanite_meshopt_Stream* streams, size_t stream_count);
template <typename T>
inline void nanite_meshopt_generateShadowIndexBuffer(T* destination, const T* indices, size_t index_count, const void* vertices, size_t vertex_count, size_t vertex_size, size_t vertex_stride);
template <typename T>
inline void nanite_meshopt_generateShadowIndexBufferMulti(T* destination, const T* indices, size_t index_count, size_t vertex_count, const nanite_meshopt_Stream* streams, size_t stream_count);
template <typename T>
inline void nanite_meshopt_generateAdjacencyIndexBuffer(T* destination, const T* indices, size_t index_count, const float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride);
template <typename T>
inline void nanite_meshopt_generateTessellationIndexBuffer(T* destination, const T* indices, size_t index_count, const float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride);
template <typename T>
inline size_t nanite_meshopt_generateProvokingIndexBuffer(T* destination, unsigned int* reorder, const T* indices, size_t index_count, size_t vertex_count);
template <typename T>
inline void nanite_meshopt_optimizeVertexCache(T* destination, const T* indices, size_t index_count, size_t vertex_count);
template <typename T>
inline void nanite_meshopt_optimizeVertexCacheStrip(T* destination, const T* indices, size_t index_count, size_t vertex_count);
template <typename T>
inline void nanite_meshopt_optimizeVertexCacheFifo(T* destination, const T* indices, size_t index_count, size_t vertex_count, unsigned int cache_size);
template <typename T>
inline void nanite_meshopt_optimizeOverdraw(T* destination, const T* indices, size_t index_count, const float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride, float threshold);
template <typename T>
inline size_t nanite_meshopt_optimizeVertexFetchRemap(unsigned int* destination, const T* indices, size_t index_count, size_t vertex_count);
template <typename T>
inline size_t nanite_meshopt_optimizeVertexFetch(void* destination, T* indices, size_t index_count, const void* vertices, size_t vertex_count, size_t vertex_size);
template <typename T>
inline size_t nanite_meshopt_encodeIndexBuffer(unsigned char* buffer, size_t buffer_size, const T* indices, size_t index_count);
template <typename T>
inline int nanite_meshopt_decodeIndexBuffer(T* destination, size_t index_count, const unsigned char* buffer, size_t buffer_size);
template <typename T>
inline size_t nanite_meshopt_encodeIndexSequence(unsigned char* buffer, size_t buffer_size, const T* indices, size_t index_count);
template <typename T>
inline int nanite_meshopt_decodeIndexSequence(T* destination, size_t index_count, const unsigned char* buffer, size_t buffer_size);
template <typename V, typename T>
inline int nanite_meshopt_decodeMeshlet(V* vertices, size_t vertex_count, T* triangles, size_t triangle_count, const unsigned char* buffer, size_t buffer_size);
inline size_t nanite_meshopt_encodeVertexBufferLevel(unsigned char* buffer, size_t buffer_size, const void* vertices, size_t vertex_count, size_t vertex_size, int level);
template <typename T>
inline size_t nanite_meshopt_simplify(T* destination, const T* indices, size_t index_count, const float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride, size_t target_index_count, float target_error, unsigned int options = 0, float* result_error = NULL);
template <typename T>
inline size_t nanite_meshopt_simplifyWithAttributes(T* destination, const T* indices, size_t index_count, const float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride, const float* vertex_attributes, size_t vertex_attributes_stride, const float* attribute_weights, size_t attribute_count, const unsigned char* vertex_lock, size_t target_index_count, float target_error, unsigned int options = 0, float* result_error = NULL);
template <typename T>
inline size_t nanite_meshopt_simplifyWithUpdate(T* indices, size_t index_count, float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride, float* vertex_attributes, size_t vertex_attributes_stride, const float* attribute_weights, size_t attribute_count, const unsigned char* vertex_lock, size_t target_index_count, float target_error, unsigned int options = 0, float* result_error = NULL);
template <typename T>
inline size_t nanite_meshopt_simplifySloppy(T* destination, const T* indices, size_t index_count, const float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride, size_t target_index_count, float target_error, float* result_error = NULL);
template <typename T>
inline size_t nanite_meshopt_simplifySloppy(T* destination, const T* indices, size_t index_count, const float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride, const unsigned char* vertex_lock, size_t target_index_count, float target_error, float* result_error = NULL);
template <typename T>
inline size_t nanite_meshopt_simplifyPrune(T* destination, const T* indices, size_t index_count, const float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride, float target_error);
template <typename T>
inline size_t nanite_meshopt_stripify(T* destination, const T* indices, size_t index_count, size_t vertex_count, T restart_index);
template <typename T>
inline size_t nanite_meshopt_unstripify(T* destination, const T* indices, size_t index_count, T restart_index);
template <typename T>
inline nanite_meshopt_VertexCacheStatistics nanite_meshopt_analyzeVertexCache(const T* indices, size_t index_count, size_t vertex_count, unsigned int cache_size, unsigned int warp_size, unsigned int primgroup_size);
template <typename T>
inline nanite_meshopt_VertexFetchStatistics nanite_meshopt_analyzeVertexFetch(const T* indices, size_t index_count, size_t vertex_count, size_t vertex_size);
template <typename T>
inline nanite_meshopt_OverdrawStatistics nanite_meshopt_analyzeOverdraw(const T* indices, size_t index_count, const float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride);
template <typename T>
inline nanite_meshopt_CoverageStatistics nanite_meshopt_analyzeCoverage(const T* indices, size_t index_count, const float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride);
template <typename T>
inline size_t nanite_meshopt_buildMeshlets(nanite_meshopt_Meshlet* meshlets, unsigned int* meshlet_vertices, unsigned char* meshlet_triangles, const T* indices, size_t index_count, const float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride, size_t max_vertices, size_t max_triangles, float cone_weight);
template <typename T>
inline size_t nanite_meshopt_buildMeshletsScan(nanite_meshopt_Meshlet* meshlets, unsigned int* meshlet_vertices, unsigned char* meshlet_triangles, const T* indices, size_t index_count, size_t vertex_count, size_t max_vertices, size_t max_triangles);
template <typename T>
inline size_t nanite_meshopt_buildMeshletsFlex(nanite_meshopt_Meshlet* meshlets, unsigned int* meshlet_vertices, unsigned char* meshlet_triangles, const T* indices, size_t index_count, const float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride, size_t max_vertices, size_t min_triangles, size_t max_triangles, float cone_weight, float split_factor);
template <typename T>
inline size_t nanite_meshopt_buildMeshletsSpatial(nanite_meshopt_Meshlet* meshlets, unsigned int* meshlet_vertices, unsigned char* meshlet_triangles, const T* indices, size_t index_count, const float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride, size_t max_vertices, size_t min_triangles, size_t max_triangles, float fill_weight);
template <typename T>
inline nanite_meshopt_Bounds nanite_meshopt_computeClusterBounds(const T* indices, size_t index_count, const float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride);
template <typename T>
inline size_t nanite_meshopt_partitionClusters(unsigned int* destination, const T* cluster_indices, size_t total_index_count, const unsigned int* cluster_index_counts, size_t cluster_count, const float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride, size_t target_partition_size);
template <typename T>
inline void nanite_meshopt_spatialSortTriangles(T* destination, const T* indices, size_t index_count, const float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride);
template <typename T>
inline void nanite_meshopt_generateTangents(float* result, const T* indices, size_t index_count, const float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride, const float* vertex_normals, size_t vertex_normals_stride, const float* vertex_uvs, size_t vertex_uvs_stride, unsigned int options = 0);
template <typename T>
inline void nanite_meshopt_generateNormals(float* result, const T* indices, size_t index_count, const float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride, float crease_angle, float smoothing = 0.f);
template <typename T>
inline size_t nanite_meshopt_remesh(float* destination, size_t max_triangle_count, const T* indices, size_t index_count, const float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride, int resolution, unsigned int options = 0);
#endif

/* Inline implementation */
#ifdef __cplusplus
inline int nanite_meshopt_quantizeUnorm(float v, int N)
{
	const float scale = float((1 << N) - 1);

	v = (v >= 0) ? v : 0;
	v = (v <= 1) ? v : 1;

	return int(v * scale + 0.5f);
}

inline int nanite_meshopt_quantizeSnorm(float v, int N)
{
	const float scale = float((1 << (N - 1)) - 1);

	float round = (v >= 0 ? 0.5f : -0.5f);

	v = (v >= -1) ? v : -1;
	v = (v <= +1) ? v : +1;

	return int(v * scale + round);
}
#endif

/* Internal implementation helpers */
#ifdef __cplusplus
class nanite_meshopt_Allocator
{
public:
	struct Storage
	{
		void* (NANITE_MESHOPTIMIZER_ALLOC_CALLCONV* allocate)(size_t);
		void (NANITE_MESHOPTIMIZER_ALLOC_CALLCONV* deallocate)(void*);
	};

#ifdef NANITE_MESHOPTIMIZER_ALLOC_EXPORT
	NANITE_MESHOPTIMIZER_API static Storage& storage();
#else
	static Storage& storage()
	{
		static Storage s = {::operator new, ::operator delete };
		return s;
	}
#endif

	nanite_meshopt_Allocator()
	    : blocks()
	    , count(0)
	{
	}

	~nanite_meshopt_Allocator()
	{
		for (size_t i = count; i > 0; --i)
			storage().deallocate(blocks[i - 1]);
	}

	template <typename T>
	T* allocate(size_t size)
	{
		assert(count < sizeof(blocks) / sizeof(blocks[0]));
		T* result = static_cast<T*>(storage().allocate(size > size_t(-1) / sizeof(T) ? size_t(-1) : size * sizeof(T)));
		blocks[count++] = result;
		return result;
	}

	void deallocate(void* ptr)
	{
		assert(count > 0 && blocks[count - 1] == ptr);
		storage().deallocate(ptr);
		count--;
	}

private:
	void* blocks[24];
	size_t count;
};
#endif

/* Inline implementation for C++ templated wrappers */
#if defined(__cplusplus) && !defined(NANITE_MESHOPTIMIZER_NO_WRAPPERS)
template <typename T, bool ZeroCopy = sizeof(T) == sizeof(unsigned int)>
struct nanite_meshopt_IndexAdapter;

template <typename T>
struct nanite_meshopt_IndexAdapter<T, false>
{
	T* result;
	unsigned int* data;
	size_t count;

	nanite_meshopt_IndexAdapter(T* result_, const T* input, size_t count_)
	    : result(result_)
	    , data(NULL)
	    , count(count_)
	{
		size_t size = count > size_t(-1) / sizeof(unsigned int) ? size_t(-1) : count * sizeof(unsigned int);

		data = static_cast<unsigned int*>(nanite_meshopt_Allocator::storage().allocate(size));

		if (input)
		{
			for (size_t i = 0; i < count; ++i)
				data[i] = input[i];
		}
	}

	~nanite_meshopt_IndexAdapter()
	{
		if (result)
		{
			for (size_t i = 0; i < count; ++i)
				result[i] = T(data[i]);
		}

		nanite_meshopt_Allocator::storage().deallocate(data);
	}
};

template <typename T>
struct nanite_meshopt_IndexAdapter<T, true>
{
	unsigned int* data;

	nanite_meshopt_IndexAdapter(T* result, const T* input, size_t)
	    : data(reinterpret_cast<unsigned int*>(result ? result : const_cast<T*>(input)))
	{
	}
};

template <typename T>
inline size_t nanite_meshopt_generateVertexRemap(unsigned int* destination, const T* indices, size_t index_count, const void* vertices, size_t vertex_count, size_t vertex_size)
{
	nanite_meshopt_IndexAdapter<T> in(NULL, indices, indices ? index_count : 0);

	return nanite_meshopt_generateVertexRemap(destination, indices ? in.data : NULL, index_count, vertices, vertex_count, vertex_size);
}

template <typename T>
inline size_t nanite_meshopt_generateVertexRemapMulti(unsigned int* destination, const T* indices, size_t index_count, size_t vertex_count, const nanite_meshopt_Stream* streams, size_t stream_count)
{
	nanite_meshopt_IndexAdapter<T> in(NULL, indices, indices ? index_count : 0);

	return nanite_meshopt_generateVertexRemapMulti(destination, indices ? in.data : NULL, index_count, vertex_count, streams, stream_count);
}

template <typename F>
inline size_t nanite_meshopt_generateVertexRemapCustom(unsigned int* destination, const unsigned int* indices, size_t index_count, const float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride, F callback)
{
	struct Call
	{
		static int compare(void* context, unsigned int lhs, unsigned int rhs) { return (*static_cast<F*>(context))(lhs, rhs) ? 1 : 0; }
	};

	return nanite_meshopt_generateVertexRemapCustom(destination, indices, index_count, vertex_positions, vertex_count, vertex_positions_stride, &Call::compare, &callback);
}

template <typename T, typename F>
inline size_t nanite_meshopt_generateVertexRemapCustom(unsigned int* destination, const T* indices, size_t index_count, const float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride, F callback)
{
	struct Call
	{
		static int compare(void* context, unsigned int lhs, unsigned int rhs) { return (*static_cast<F*>(context))(lhs, rhs) ? 1 : 0; }
	};

	nanite_meshopt_IndexAdapter<T> in(NULL, indices, indices ? index_count : 0);

	return nanite_meshopt_generateVertexRemapCustom(destination, indices ? in.data : NULL, index_count, vertex_positions, vertex_count, vertex_positions_stride, &Call::compare, &callback);
}

template <typename T>
inline void nanite_meshopt_remapIndexBuffer(T* destination, const T* indices, size_t index_count, const unsigned int* remap)
{
	nanite_meshopt_IndexAdapter<T> in(NULL, indices, indices ? index_count : 0);
	nanite_meshopt_IndexAdapter<T> out(destination, NULL, index_count);

	nanite_meshopt_remapIndexBuffer(out.data, indices ? in.data : NULL, index_count, remap);
}

template <typename T>
inline size_t nanite_meshopt_filterIndexBuffer(T* destination, const T* indices, size_t index_count, const void* vertices, size_t vertex_count, size_t vertex_size, size_t vertex_stride)
{
	nanite_meshopt_IndexAdapter<T> in(NULL, indices, index_count);
	nanite_meshopt_IndexAdapter<T> out(destination, NULL, index_count);

	return nanite_meshopt_filterIndexBuffer(out.data, in.data, index_count, vertices, vertex_count, vertex_size, vertex_stride);
}

template <typename T>
inline size_t nanite_meshopt_filterIndexBufferMulti(T* destination, const T* indices, size_t index_count, size_t vertex_count, const struct nanite_meshopt_Stream* streams, size_t stream_count)
{
	nanite_meshopt_IndexAdapter<T> in(NULL, indices, index_count);
	nanite_meshopt_IndexAdapter<T> out(destination, NULL, index_count);

	return nanite_meshopt_filterIndexBufferMulti(out.data, in.data, index_count, vertex_count, streams, stream_count);
}

template <typename T>
inline void nanite_meshopt_generateShadowIndexBuffer(T* destination, const T* indices, size_t index_count, const void* vertices, size_t vertex_count, size_t vertex_size, size_t vertex_stride)
{
	nanite_meshopt_IndexAdapter<T> in(NULL, indices, index_count);
	nanite_meshopt_IndexAdapter<T> out(destination, NULL, index_count);

	nanite_meshopt_generateShadowIndexBuffer(out.data, in.data, index_count, vertices, vertex_count, vertex_size, vertex_stride);
}

template <typename T>
inline void nanite_meshopt_generateShadowIndexBufferMulti(T* destination, const T* indices, size_t index_count, size_t vertex_count, const nanite_meshopt_Stream* streams, size_t stream_count)
{
	nanite_meshopt_IndexAdapter<T> in(NULL, indices, index_count);
	nanite_meshopt_IndexAdapter<T> out(destination, NULL, index_count);

	nanite_meshopt_generateShadowIndexBufferMulti(out.data, in.data, index_count, vertex_count, streams, stream_count);
}

template <typename T>
inline void nanite_meshopt_generateAdjacencyIndexBuffer(T* destination, const T* indices, size_t index_count, const float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride)
{
	nanite_meshopt_IndexAdapter<T> in(NULL, indices, index_count);
	nanite_meshopt_IndexAdapter<T> out(destination, NULL, index_count * 2);

	nanite_meshopt_generateAdjacencyIndexBuffer(out.data, in.data, index_count, vertex_positions, vertex_count, vertex_positions_stride);
}

template <typename T>
inline void nanite_meshopt_generateTessellationIndexBuffer(T* destination, const T* indices, size_t index_count, const float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride)
{
	nanite_meshopt_IndexAdapter<T> in(NULL, indices, index_count);
	nanite_meshopt_IndexAdapter<T> out(destination, NULL, index_count * 4);

	nanite_meshopt_generateTessellationIndexBuffer(out.data, in.data, index_count, vertex_positions, vertex_count, vertex_positions_stride);
}

template <typename T>
inline size_t nanite_meshopt_generateProvokingIndexBuffer(T* destination, unsigned int* reorder, const T* indices, size_t index_count, size_t vertex_count)
{
	nanite_meshopt_IndexAdapter<T> in(NULL, indices, index_count);
	nanite_meshopt_IndexAdapter<T> out(destination, NULL, index_count);

	size_t bound = vertex_count + (index_count / 3);
	assert(bound == 0 || size_t(T(bound - 1)) == bound - 1); // bound - 1 must fit in T
	(void)bound;

	return nanite_meshopt_generateProvokingIndexBuffer(out.data, reorder, in.data, index_count, vertex_count);
}

template <typename T>
inline void nanite_meshopt_optimizeVertexCache(T* destination, const T* indices, size_t index_count, size_t vertex_count)
{
	nanite_meshopt_IndexAdapter<T> in(NULL, indices, index_count);
	nanite_meshopt_IndexAdapter<T> out(destination, NULL, index_count);

	nanite_meshopt_optimizeVertexCache(out.data, in.data, index_count, vertex_count);
}

template <typename T>
inline void nanite_meshopt_optimizeVertexCacheStrip(T* destination, const T* indices, size_t index_count, size_t vertex_count)
{
	nanite_meshopt_IndexAdapter<T> in(NULL, indices, index_count);
	nanite_meshopt_IndexAdapter<T> out(destination, NULL, index_count);

	nanite_meshopt_optimizeVertexCacheStrip(out.data, in.data, index_count, vertex_count);
}

template <typename T>
inline void nanite_meshopt_optimizeVertexCacheFifo(T* destination, const T* indices, size_t index_count, size_t vertex_count, unsigned int cache_size)
{
	nanite_meshopt_IndexAdapter<T> in(NULL, indices, index_count);
	nanite_meshopt_IndexAdapter<T> out(destination, NULL, index_count);

	nanite_meshopt_optimizeVertexCacheFifo(out.data, in.data, index_count, vertex_count, cache_size);
}

template <typename T>
inline void nanite_meshopt_optimizeOverdraw(T* destination, const T* indices, size_t index_count, const float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride, float threshold)
{
	nanite_meshopt_IndexAdapter<T> in(NULL, indices, index_count);
	nanite_meshopt_IndexAdapter<T> out(destination, NULL, index_count);

	nanite_meshopt_optimizeOverdraw(out.data, in.data, index_count, vertex_positions, vertex_count, vertex_positions_stride, threshold);
}

template <typename T>
inline size_t nanite_meshopt_optimizeVertexFetchRemap(unsigned int* destination, const T* indices, size_t index_count, size_t vertex_count)
{
	nanite_meshopt_IndexAdapter<T> in(NULL, indices, index_count);

	return nanite_meshopt_optimizeVertexFetchRemap(destination, in.data, index_count, vertex_count);
}

template <typename T>
inline size_t nanite_meshopt_optimizeVertexFetch(void* destination, T* indices, size_t index_count, const void* vertices, size_t vertex_count, size_t vertex_size)
{
	nanite_meshopt_IndexAdapter<T> inout(indices, indices, index_count);

	return nanite_meshopt_optimizeVertexFetch(destination, inout.data, index_count, vertices, vertex_count, vertex_size);
}

template <typename T>
inline size_t nanite_meshopt_encodeIndexBuffer(unsigned char* buffer, size_t buffer_size, const T* indices, size_t index_count)
{
	nanite_meshopt_IndexAdapter<T> in(NULL, indices, index_count);

	return nanite_meshopt_encodeIndexBuffer(buffer, buffer_size, in.data, index_count);
}

template <typename T>
inline int nanite_meshopt_decodeIndexBuffer(T* destination, size_t index_count, const unsigned char* buffer, size_t buffer_size)
{
	char index_size_valid[sizeof(T) == 2 || sizeof(T) == 4 ? 1 : -1];
	(void)index_size_valid;

	return nanite_meshopt_decodeIndexBuffer(destination, index_count, sizeof(T), buffer, buffer_size);
}

template <typename T>
inline size_t nanite_meshopt_encodeIndexSequence(unsigned char* buffer, size_t buffer_size, const T* indices, size_t index_count)
{
	nanite_meshopt_IndexAdapter<T> in(NULL, indices, index_count);

	return nanite_meshopt_encodeIndexSequence(buffer, buffer_size, in.data, index_count);
}

template <typename T>
inline int nanite_meshopt_decodeIndexSequence(T* destination, size_t index_count, const unsigned char* buffer, size_t buffer_size)
{
	char index_size_valid[sizeof(T) == 2 || sizeof(T) == 4 ? 1 : -1];
	(void)index_size_valid;

	return nanite_meshopt_decodeIndexSequence(destination, index_count, sizeof(T), buffer, buffer_size);
}

template <typename V, typename T>
inline int nanite_meshopt_decodeMeshlet(V* vertices, size_t vertex_count, T* triangles, size_t triangle_count, const unsigned char* buffer, size_t buffer_size)
{
	char types_valid[(sizeof(V) == 2 || sizeof(V) == 4) && (sizeof(T) == 1 || sizeof(T) == 4) ? 1 : -1];
	(void)types_valid;

	return nanite_meshopt_decodeMeshlet(vertices, vertex_count, sizeof(V), triangles, triangle_count, sizeof(T) == 1 ? 3 : 4, buffer, buffer_size);
}

inline size_t nanite_meshopt_encodeVertexBufferLevel(unsigned char* buffer, size_t buffer_size, const void* vertices, size_t vertex_count, size_t vertex_size, int level)
{
	return nanite_meshopt_encodeVertexBufferLevel(buffer, buffer_size, vertices, vertex_count, vertex_size, level, -1);
}

template <typename T>
inline size_t nanite_meshopt_simplify(T* destination, const T* indices, size_t index_count, const float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride, size_t target_index_count, float target_error, unsigned int options, float* result_error)
{
	nanite_meshopt_IndexAdapter<T> in(NULL, indices, index_count);
	nanite_meshopt_IndexAdapter<T> out(destination, NULL, index_count);

	return nanite_meshopt_simplify(out.data, in.data, index_count, vertex_positions, vertex_count, vertex_positions_stride, target_index_count, target_error, options, result_error);
}

template <typename T>
inline size_t nanite_meshopt_simplifyWithAttributes(T* destination, const T* indices, size_t index_count, const float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride, const float* vertex_attributes, size_t vertex_attributes_stride, const float* attribute_weights, size_t attribute_count, const unsigned char* vertex_lock, size_t target_index_count, float target_error, unsigned int options, float* result_error)
{
	nanite_meshopt_IndexAdapter<T> in(NULL, indices, index_count);
	nanite_meshopt_IndexAdapter<T> out(destination, NULL, index_count);

	return nanite_meshopt_simplifyWithAttributes(out.data, in.data, index_count, vertex_positions, vertex_count, vertex_positions_stride, vertex_attributes, vertex_attributes_stride, attribute_weights, attribute_count, vertex_lock, target_index_count, target_error, options, result_error);
}

template <typename T>
inline size_t nanite_meshopt_simplifyWithUpdate(T* indices, size_t index_count, float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride, float* vertex_attributes, size_t vertex_attributes_stride, const float* attribute_weights, size_t attribute_count, const unsigned char* vertex_lock, size_t target_index_count, float target_error, unsigned int options, float* result_error)
{
	nanite_meshopt_IndexAdapter<T> inout(indices, indices, index_count);

	return nanite_meshopt_simplifyWithUpdate(inout.data, index_count, vertex_positions, vertex_count, vertex_positions_stride, vertex_attributes, vertex_attributes_stride, attribute_weights, attribute_count, vertex_lock, target_index_count, target_error, options, result_error);
}

template <typename T>
inline size_t nanite_meshopt_simplifySloppy(T* destination, const T* indices, size_t index_count, const float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride, size_t target_index_count, float target_error, float* result_error)
{
	nanite_meshopt_IndexAdapter<T> in(NULL, indices, index_count);
	nanite_meshopt_IndexAdapter<T> out(destination, NULL, index_count);

	return nanite_meshopt_simplifySloppy(out.data, in.data, index_count, vertex_positions, vertex_count, vertex_positions_stride, NULL, target_index_count, target_error, result_error);
}

template <typename T>
inline size_t nanite_meshopt_simplifySloppy(T* destination, const T* indices, size_t index_count, const float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride, const unsigned char* vertex_lock, size_t target_index_count, float target_error, float* result_error)
{
	nanite_meshopt_IndexAdapter<T> in(NULL, indices, index_count);
	nanite_meshopt_IndexAdapter<T> out(destination, NULL, index_count);

	return nanite_meshopt_simplifySloppy(out.data, in.data, index_count, vertex_positions, vertex_count, vertex_positions_stride, vertex_lock, target_index_count, target_error, result_error);
}

template <typename T>
inline size_t nanite_meshopt_simplifyPrune(T* destination, const T* indices, size_t index_count, const float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride, float target_error)
{
	nanite_meshopt_IndexAdapter<T> in(NULL, indices, index_count);
	nanite_meshopt_IndexAdapter<T> out(destination, NULL, index_count);

	return nanite_meshopt_simplifyPrune(out.data, in.data, index_count, vertex_positions, vertex_count, vertex_positions_stride, target_error);
}

template <typename T>
inline size_t nanite_meshopt_stripify(T* destination, const T* indices, size_t index_count, size_t vertex_count, T restart_index)
{
	nanite_meshopt_IndexAdapter<T> in(NULL, indices, index_count);
	nanite_meshopt_IndexAdapter<T> out(destination, NULL, (index_count / 3) * 5);

	return nanite_meshopt_stripify(out.data, in.data, index_count, vertex_count, unsigned(restart_index));
}

template <typename T>
inline size_t nanite_meshopt_unstripify(T* destination, const T* indices, size_t index_count, T restart_index)
{
	nanite_meshopt_IndexAdapter<T> in(NULL, indices, index_count);
	nanite_meshopt_IndexAdapter<T> out(destination, NULL, index_count == 0 ? 0 : (index_count - 2) * 3);

	return nanite_meshopt_unstripify(out.data, in.data, index_count, unsigned(restart_index));
}

template <typename T>
inline nanite_meshopt_VertexCacheStatistics nanite_meshopt_analyzeVertexCache(const T* indices, size_t index_count, size_t vertex_count, unsigned int cache_size, unsigned int warp_size, unsigned int primgroup_size)
{
	nanite_meshopt_IndexAdapter<T> in(NULL, indices, index_count);

	return nanite_meshopt_analyzeVertexCache(in.data, index_count, vertex_count, cache_size, warp_size, primgroup_size);
}

template <typename T>
inline nanite_meshopt_VertexFetchStatistics nanite_meshopt_analyzeVertexFetch(const T* indices, size_t index_count, size_t vertex_count, size_t vertex_size)
{
	nanite_meshopt_IndexAdapter<T> in(NULL, indices, index_count);

	return nanite_meshopt_analyzeVertexFetch(in.data, index_count, vertex_count, vertex_size);
}

template <typename T>
inline nanite_meshopt_OverdrawStatistics nanite_meshopt_analyzeOverdraw(const T* indices, size_t index_count, const float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride)
{
	nanite_meshopt_IndexAdapter<T> in(NULL, indices, index_count);

	return nanite_meshopt_analyzeOverdraw(in.data, index_count, vertex_positions, vertex_count, vertex_positions_stride);
}

template <typename T>
inline nanite_meshopt_CoverageStatistics nanite_meshopt_analyzeCoverage(const T* indices, size_t index_count, const float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride)
{
	nanite_meshopt_IndexAdapter<T> in(NULL, indices, index_count);

	return nanite_meshopt_analyzeCoverage(in.data, index_count, vertex_positions, vertex_count, vertex_positions_stride);
}

template <typename T>
inline size_t nanite_meshopt_buildMeshlets(nanite_meshopt_Meshlet* meshlets, unsigned int* meshlet_vertices, unsigned char* meshlet_triangles, const T* indices, size_t index_count, const float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride, size_t max_vertices, size_t max_triangles, float cone_weight)
{
	nanite_meshopt_IndexAdapter<T> in(NULL, indices, index_count);

	return nanite_meshopt_buildMeshlets(meshlets, meshlet_vertices, meshlet_triangles, in.data, index_count, vertex_positions, vertex_count, vertex_positions_stride, max_vertices, max_triangles, cone_weight);
}

template <typename T>
inline size_t nanite_meshopt_buildMeshletsScan(nanite_meshopt_Meshlet* meshlets, unsigned int* meshlet_vertices, unsigned char* meshlet_triangles, const T* indices, size_t index_count, size_t vertex_count, size_t max_vertices, size_t max_triangles)
{
	nanite_meshopt_IndexAdapter<T> in(NULL, indices, index_count);

	return nanite_meshopt_buildMeshletsScan(meshlets, meshlet_vertices, meshlet_triangles, in.data, index_count, vertex_count, max_vertices, max_triangles);
}

template <typename T>
inline size_t nanite_meshopt_buildMeshletsFlex(nanite_meshopt_Meshlet* meshlets, unsigned int* meshlet_vertices, unsigned char* meshlet_triangles, const T* indices, size_t index_count, const float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride, size_t max_vertices, size_t min_triangles, size_t max_triangles, float cone_weight, float split_factor)
{
	nanite_meshopt_IndexAdapter<T> in(NULL, indices, index_count);

	return nanite_meshopt_buildMeshletsFlex(meshlets, meshlet_vertices, meshlet_triangles, in.data, index_count, vertex_positions, vertex_count, vertex_positions_stride, max_vertices, min_triangles, max_triangles, cone_weight, split_factor);
}

template <typename T>
inline size_t nanite_meshopt_buildMeshletsSpatial(nanite_meshopt_Meshlet* meshlets, unsigned int* meshlet_vertices, unsigned char* meshlet_triangles, const T* indices, size_t index_count, const float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride, size_t max_vertices, size_t min_triangles, size_t max_triangles, float fill_weight)
{
	nanite_meshopt_IndexAdapter<T> in(NULL, indices, index_count);

	return nanite_meshopt_buildMeshletsSpatial(meshlets, meshlet_vertices, meshlet_triangles, in.data, index_count, vertex_positions, vertex_count, vertex_positions_stride, max_vertices, min_triangles, max_triangles, fill_weight);
}

template <typename T>
inline nanite_meshopt_Bounds nanite_meshopt_computeClusterBounds(const T* indices, size_t index_count, const float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride)
{
	nanite_meshopt_IndexAdapter<T> in(NULL, indices, index_count);

	return nanite_meshopt_computeClusterBounds(in.data, index_count, vertex_positions, vertex_count, vertex_positions_stride);
}

template <typename T>
inline size_t nanite_meshopt_partitionClusters(unsigned int* destination, const T* cluster_indices, size_t total_index_count, const unsigned int* cluster_index_counts, size_t cluster_count, const float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride, size_t target_partition_size)
{
	nanite_meshopt_IndexAdapter<T> in(NULL, cluster_indices, total_index_count);

	return nanite_meshopt_partitionClusters(destination, in.data, total_index_count, cluster_index_counts, cluster_count, vertex_positions, vertex_count, vertex_positions_stride, target_partition_size);
}

template <typename T>
inline void nanite_meshopt_spatialSortTriangles(T* destination, const T* indices, size_t index_count, const float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride)
{
	nanite_meshopt_IndexAdapter<T> in(NULL, indices, index_count);
	nanite_meshopt_IndexAdapter<T> out(destination, NULL, index_count);

	nanite_meshopt_spatialSortTriangles(out.data, in.data, index_count, vertex_positions, vertex_count, vertex_positions_stride);
}

template <typename T>
inline void nanite_meshopt_generateTangents(float* result, const T* indices, size_t index_count, const float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride, const float* vertex_normals, size_t vertex_normals_stride, const float* vertex_uvs, size_t vertex_uvs_stride, unsigned int options)
{
	nanite_meshopt_IndexAdapter<T> in(NULL, indices, indices ? index_count : 0);

	nanite_meshopt_generateTangents(result, indices ? in.data : NULL, index_count, vertex_positions, vertex_count, vertex_positions_stride, vertex_normals, vertex_normals_stride, vertex_uvs, vertex_uvs_stride, options);
}

template <typename T>
inline void nanite_meshopt_generateNormals(float* result, const T* indices, size_t index_count, const float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride, float crease_angle, float smoothing)
{
	nanite_meshopt_IndexAdapter<T> in(NULL, indices, indices ? index_count : 0);

	nanite_meshopt_generateNormals(result, indices ? in.data : NULL, index_count, vertex_positions, vertex_count, vertex_positions_stride, crease_angle, smoothing);
}

template <typename T>
inline size_t nanite_meshopt_remesh(float* destination, size_t max_triangle_count, const T* indices, size_t index_count, const float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride, int resolution, unsigned int options)
{
	nanite_meshopt_IndexAdapter<T> in(NULL, indices, index_count);

	return nanite_meshopt_remesh(destination, max_triangle_count, in.data, index_count, vertex_positions, vertex_count, vertex_positions_stride, resolution, options);
}
#endif

/**
 * Copyright (c) 2016-2026 Arseny Kapoulkine
 *
 * Permission is hereby granted, free of charge, to any person
 * obtaining a copy of this software and associated documentation
 * files (the "Software"), to deal in the Software without
 * restriction, including without limitation the rights to use,
 * copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following
 * conditions:
 *
 * The above copyright notice and this permission notice shall be
 * included in all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
 * EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES
 * OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
 * NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT
 * HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY,
 * WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR
 * OTHER DEALINGS IN THE SOFTWARE.
 */

#pragma push_macro("NANITE_CLUSTERLOD_IMPLEMENTATION")
#define NANITE_CLUSTERLOD_IMPLEMENTATION
/**
 * clusterlod - a small "library"/example built on top of meshoptimizer to generate cluster LOD hierarchies
 * This is intended to either be used as is, or as a reference for implementing similar functionality in your engine.
 *
 * To use this code, you need to have one source file which includes meshoptimizer.h and defines NANITE_CLUSTERLOD_IMPLEMENTATION
 * before including this file. Other source files in your project can just include this file and use the provided functions.
 *
 * Copyright (C) 2016-2026, by Arseny Kapoulkine (arseny.kapoulkine@gmail.com)
 * This code is distributed under the MIT License. See notice at the end of this file.
 */

#include <stddef.h>

struct nanite_clodConfig
{
	// configuration of each cluster; maps to nanite_meshopt_buildMeshlets* parameters
	size_t max_vertices;
	size_t min_triangles;
	size_t max_triangles;

	// partitioning setup; maps to nanite_meshopt_partitionClusters parameters (plus optional partition sorting)
	// note: partition size is the target size, not maximum; actual partitions may be up to 1/3 larger (e.g. target 24 results in maximum 32)
	bool partition_spatial;
	bool partition_sort;
	size_t partition_size;

	// clusterization setup; maps to nanite_meshopt_buildMeshletsSpatial / nanite_meshopt_buildMeshletsFlex
	bool cluster_spatial;
	float cluster_fill_weight;
	float cluster_split_factor;

	// every level aims to reduce the number of triangles by ratio, and considers clusters that don't reach the threshold stuck
	float simplify_ratio;
	float simplify_threshold;

	// to compute the error of simplified clusters, we use the formula that combines previous accumulated error as follows:
	// max(previous_error * simplify_error_merge_previous, current_error) + current_error * simplify_error_merge_additive
	float simplify_error_merge_previous;
	float simplify_error_merge_additive;

	// amplify the error of clusters that go through sloppy simplification to account for appearance degradation
	float simplify_error_factor_sloppy;

	// limit error by edge length, aiming to remove subpixel triangles even if the attribute error is high
	float simplify_error_edge_limit;

	// clamp attribute error to match position error scale and avoid overly conservative LOD selection
	bool simplify_error_clamped;

	// use permissive simplification instead of regular simplification (make sure to use attribute_protect_mask if this is set!)
	bool simplify_permissive;

	// use permissive or sloppy simplification but only if regular simplification gets stuck
	bool simplify_fallback_permissive;
	bool simplify_fallback_sloppy;

	// use regularization during simplification to make triangle density more uniform, at some cost to overall triangle count; recommended for deformable objects
	bool simplify_regularize;

	// try to preserve fold lines between opposite-facing triangles during simplification, at a small performance cost
	bool simplify_preserve_folds;

	// dilate open borders for each cluster to try to mitigate area loss; most useful for foliage, should not be enabled everywhere
	// note: this will mutate vertex_positions in place; the caller should copy positions for each cluster in the output callback as they will be overwritten by simplified clusters
	bool simplify_dilate_borders;

	// should nanite_clodCluster::bounds be computed based on the geometry of each cluster
	bool optimize_bounds;

	// should nanite_clodCluster::indices be optimized for locality; helps with rasterization performance and ray tracing performance in fast-build modes
	bool optimize_clusters;
	int optimize_clusters_level;
};

struct nanite_clodMesh
{
	// input triangle indices
	const unsigned int* indices;
	size_t index_count;

	// total vertex count
	size_t vertex_count;

	// input vertex positions; must be 3 floats per vertex
	const float* vertex_positions;
	size_t vertex_positions_stride;

	// input vertex attributes; used for attribute-aware simplification and permissive simplification
	const float* vertex_attributes;
	size_t vertex_attributes_stride;

	// input vertex locks; allows to preserve additional seams (when not using attribute_protect_mask) or lock vertices via nanite_meshopt_SimplifyVertex_* flags
	const unsigned char* vertex_lock;

	// attribute weights for attribute-aware simplification; maps to nanite_meshopt_simplifyWithAttributes parameters
	const float* attribute_weights;
	size_t attribute_count;

	// attribute mask to flag attribute discontinuities for permissive simplification; mask (1<<K) corresponds to attribute K
	unsigned int attribute_protect_mask;
};

// To compute approximate (perspective) projection error of a cluster in screen space (0..1; multiply by screen height to get pixels):
// - camera_proj is projection[1][1], or cot(fovy/2); camera_znear is *positive* near plane distance
// - for simplicity, we ignore perspective distortion and use rotationally invariant projection size estimation
// - return: bounds.error / max(distance(bounds.center, camera_position) - bounds.radius, camera_znear) * (camera_proj * 0.5f)
struct nanite_clodBounds
{
	// sphere bounds, in mesh coordinate space
	float center[3];
	float radius;

	// combined simplification error, in mesh coordinate space
	float error;
};

struct nanite_clodCluster
{
	// index of more refined group (with more triangles) that produced this cluster during simplification, or -1 for original geometry
	int refined;

	// cluster bounds; should only be used for culling, as bounds.error is not monotonic across DAG
	nanite_clodBounds bounds;

	// cluster indices; refer to the original mesh vertex buffer
	const unsigned int* indices;
	size_t index_count;

	// cluster vertex count; indices[] has vertex_count unique entries
	size_t vertex_count;
};

struct nanite_clodGroup
{
	// DAG level the group was generated at
	int depth;

	// simplified group bounds (reflects error for clusters with nanite_clodCluster::refined == group id; error is FLT_MAX for terminal groups)
	// cluster should be rendered if:
	// 1. nanite_clodGroup::simplified for the group it's in is over error threshold
	// 2. cluster.refined is -1 *or* nanite_clodGroup::simplified for groups[cluster.refined].simplified is at or under error threshold
	nanite_clodBounds simplified;
};

// gets called for each group in sequence
// returned value gets saved for clusters emitted from this group (nanite_clodCluster::refined)
typedef int (*nanite_clodOutput)(void* output_context, nanite_clodGroup group, const nanite_clodCluster* clusters, size_t cluster_count);

// when using BVH to determine cluster visibility, traverse the tree into nodes while bounds is over error threshold; for leaves,
// group clusters should be rendered if cluster.refined is -1 *or* nanite_clodGroup::simplified for groups[cluster.refined].simplified is at or under error threshold
struct nanite_clodNode
{
	// BVH node bounds, reflecting worst case error for all groups in the subtree
	nanite_clodBounds bounds;

	// leaf node: index of the group this node represents (or -1 for internal nodes)
	int group;

	// internal node: children are at nodes[child_offset..child_offset+child_count)
	unsigned int child_offset;
	unsigned int child_count;
};

#ifdef __cplusplus
extern "C"
{
#endif

// default configuration optimized for rasterization / raytracing
nanite_clodConfig nanite_clodDefaultConfig(size_t max_triangles);
nanite_clodConfig nanite_clodDefaultConfigRT(size_t max_triangles);

// build cluster LOD hierarchy, calling output callbacks as new clusters and groups are generated
void nanite_clodBuild(nanite_clodConfig config, nanite_clodMesh mesh, void* output_context, nanite_clodOutput output_callback);

// extract meshlet-local indices from cluster indices produced by nanite_clodBuild
// fills triangles[] and vertices[] such that vertices[triangles[i]] == indices[i]
// returns number of unique vertices (which will be equal to nanite_clodCluster::vertex_count)
size_t nanite_clodLocalIndices(unsigned int* vertices, unsigned char* triangles, const unsigned int* indices, size_t index_count);

// upper bound on the number of nodes nanite_clodBuildHierarchy can produce
// level_count is the number of levels in the group DAG (max(nanite_clodGroup::depth) + 1)
size_t nanite_clodBuildHierarchyBound(size_t group_count, size_t node_width, size_t level_count);

// build a spatial hierarchy over the groups produced by nanite_clodBuild for accelerating cluster visibility
// level_count is the number of levels in the group DAG (max(nanite_clodGroup::depth) + 1)
// the result is a forest with one tree per DAG level:
// - nodes 0..level_count-1 are the roots of per-level trees, each covering groups with nanite_clodGroup::depth == level
// - remaining nodes are the tree nodes; each internal node has up to node_width children, and each leaf node refers to a single group
size_t nanite_clodBuildHierarchy(nanite_clodNode* nodes, const nanite_clodGroup* groups, size_t group_count, size_t node_width, size_t level_count);

#ifdef __cplusplus
} // extern "C"

template <typename Output>
void nanite_clodBuild(nanite_clodConfig config, nanite_clodMesh mesh, Output output)
{
	struct Call
	{
		static int output(void* output_context, nanite_clodGroup group, const nanite_clodCluster* clusters, size_t cluster_count)
		{
			return (*static_cast<Output*>(output_context))(group, clusters, cluster_count);
		}
	};

	nanite_clodBuild(config, mesh, &output, &Call::output);
}
#endif

#ifdef NANITE_CLUSTERLOD_IMPLEMENTATION
// For reference, see the original Nanite paper:
// Brian Karis. Nanite: A Deep Dive. 2021
#include <float.h>
#include <math.h>
#include <string.h>

#include <algorithm>
#include <vector>

namespace clod
{

struct Cluster
{
	size_t vertices;

	// offset into indices vector in the processing loop
	size_t index_offset;
	size_t index_count;

	int refined;

	nanite_clodBounds bounds;
};

static nanite_clodBounds boundsCompute(const nanite_clodMesh& mesh, const unsigned int* indices, size_t index_count, float error)
{
	nanite_meshopt_Bounds bounds = nanite_meshopt_computeClusterBounds(indices, index_count, mesh.vertex_positions, mesh.vertex_count, mesh.vertex_positions_stride);

	return {{bounds.center[0], bounds.center[1], bounds.center[2]}, bounds.radius, error};
}

static nanite_clodBounds boundsMerge(const nanite_clodBounds* bounds, size_t count, size_t stride)
{
	nanite_meshopt_Bounds merged = nanite_meshopt_computeSphereBounds(&bounds[0].center[0], count, stride, &bounds[0].radius, stride);

	// merged bounds error must be conservative wrt cluster errors
	float error = 0.f;
	for (size_t j = 0; j < count; ++j)
		error = std::max(error, reinterpret_cast<const nanite_clodBounds*>(reinterpret_cast<const char*>(bounds) + j * stride)->error);

	return {{merged.center[0], merged.center[1], merged.center[2]}, merged.radius, error};
}

static void clusterize(std::vector<Cluster>& clusters, std::vector<unsigned int>& cluster_indices, const nanite_clodConfig& config, const nanite_clodMesh& mesh, const unsigned int* indices, size_t index_count, int refined = -1)
{
	size_t max_meshlets = nanite_meshopt_buildMeshletsBound(index_count, config.max_vertices, config.min_triangles);
	size_t buffer_size = max_meshlets * sizeof(nanite_meshopt_Meshlet) + index_count * (sizeof(unsigned int) + sizeof(unsigned char));

	// use stack buffer for small mesh subsets (should be enough for group clusterization; initial clusterization uses heap)
	alignas(nanite_meshopt_Meshlet) char buffer_stack[32768];
	std::vector<char> buffer_heap;
	char* buffer = (buffer_size <= sizeof(buffer_stack)) ? buffer_stack : (buffer_heap.resize(buffer_size), buffer_heap.data());

	nanite_meshopt_Meshlet* meshlets = reinterpret_cast<nanite_meshopt_Meshlet*>(buffer);
	unsigned int* meshlet_vertices = reinterpret_cast<unsigned int*>(meshlets + max_meshlets);
	unsigned char* meshlet_triangles = reinterpret_cast<unsigned char*>(meshlet_vertices + index_count);

	size_t meshlet_count;

	if (config.cluster_spatial)
		meshlet_count = nanite_meshopt_buildMeshletsSpatial(meshlets, meshlet_vertices, meshlet_triangles, indices, index_count,
		    mesh.vertex_positions, mesh.vertex_count, mesh.vertex_positions_stride,
		    config.max_vertices, config.min_triangles, config.max_triangles, config.cluster_fill_weight);
	else
		meshlet_count = nanite_meshopt_buildMeshletsFlex(meshlets, meshlet_vertices, meshlet_triangles, indices, index_count,
		    mesh.vertex_positions, mesh.vertex_count, mesh.vertex_positions_stride,
		    config.max_vertices, config.min_triangles, config.max_triangles, 0.f, config.cluster_split_factor);

	size_t cluster_offset = clusters.size();
	clusters.resize(cluster_offset + meshlet_count);

	size_t index_offset = cluster_indices.size();
	cluster_indices.resize(index_offset + index_count);

	for (size_t i = 0; i < meshlet_count; ++i)
	{
		const nanite_meshopt_Meshlet& meshlet = meshlets[i];
		Cluster& cluster = clusters[cluster_offset + i];

		if (config.optimize_clusters)
			nanite_meshopt_optimizeMeshletLevel(&meshlet_vertices[meshlet.vertex_offset], meshlet.vertex_count, &meshlet_triangles[meshlet.triangle_offset], meshlet.triangle_count, config.optimize_clusters_level);

		cluster.vertices = meshlet.vertex_count;

		// note: we discard meshlet-local indices; they can be recovered by the caller using nanite_clodLocalIndices
		cluster.index_offset = index_offset;
		cluster.index_count = meshlet.triangle_count * 3;
		for (size_t j = 0; j < meshlet.triangle_count * 3; ++j)
			cluster_indices[index_offset + j] = meshlet_vertices[meshlet.vertex_offset + meshlet_triangles[meshlet.triangle_offset + j]];
		index_offset += meshlet.triangle_count * 3;

		cluster.refined = refined;
	}
}

static std::vector<unsigned int> partition(std::vector<Cluster>& clusters, const nanite_clodConfig& config, const nanite_clodMesh& mesh, const std::vector<unsigned int>& indices, const std::vector<unsigned int>& remap)
{
	if (clusters.size() <= config.partition_size)
		return {0, unsigned(clusters.size())};

	// copy remapped cluster index data into a flat array for partitioning
	std::vector<unsigned int> cluster_counts(clusters.size());
	std::vector<unsigned int> cluster_indices;
	cluster_indices.reserve(indices.size());

	for (size_t i = 0; i < clusters.size(); ++i)
	{
		const Cluster& cluster = clusters[i];

		cluster_counts[i] = unsigned(cluster.index_count);

		for (size_t j = 0; j < cluster.index_count; ++j)
			cluster_indices.push_back(remap[indices[cluster.index_offset + j]]);
	}

	// partition clusters into groups; the output is a partition id per cluster
	std::vector<unsigned int> cluster_part(clusters.size());
	size_t partition_count = nanite_meshopt_partitionClusters(&cluster_part[0], &cluster_indices[0], cluster_indices.size(), &cluster_counts[0], cluster_counts.size(),
	    config.partition_spatial ? mesh.vertex_positions : NULL, remap.size(), mesh.vertex_positions_stride, config.partition_size);

	if (config.partition_sort)
	{
		// compute partition points for sorting; any representative point will do, we use last cluster center for simplicity
		std::vector<float> partition_point(partition_count * 3);
		for (size_t i = 0; i < clusters.size(); ++i)
			memcpy(&partition_point[cluster_part[i] * 3], clusters[i].bounds.center, sizeof(float) * 3);

		// sort partitions spatially; the output is a remap table from old index (partition id) to new index
		std::vector<unsigned int> partition_remap(partition_count);
		nanite_meshopt_spatialSortRemap(partition_remap.data(), partition_point.data(), partition_count, sizeof(float) * 3);

		for (size_t i = 0; i < clusters.size(); ++i)
			cluster_part[i] = partition_remap[cluster_part[i]];
	}

	// count clusters in each partition and compute offsets via prefix sum
	std::vector<unsigned int> partition_offsets(partition_count + 1);
	for (size_t i = 0; i < clusters.size(); ++i)
		partition_offsets[cluster_part[i] + 1]++;

	for (size_t i = 1; i <= partition_count; ++i)
		partition_offsets[i] += partition_offsets[i - 1];

	// distribute clusters into contiguous partitions
	std::vector<unsigned int> write = partition_offsets;
	std::vector<Cluster> result(clusters.size());
	for (size_t i = 0; i < clusters.size(); ++i)
		result[write[cluster_part[i]]++] = clusters[i];

	clusters.swap(result);
	return partition_offsets;
}

static void lockBoundary(std::vector<unsigned char>& locks, const Cluster* clusters, const unsigned int* group_offsets, size_t group_count, const std::vector<unsigned int>& cluster_indices, const std::vector<unsigned int>& remap, const unsigned char* vertex_lock)
{
	// for each remapped vertex, use bit 7 as temporary storage to indicate that the vertex has been used by a different group previously
	for (size_t i = 0; i < locks.size(); ++i)
		locks[i] &= ~((1 << 0) | (1 << 7));

	for (size_t i = 0; i < group_count; ++i)
	{
		const Cluster* group = clusters + group_offsets[i];
		size_t group_size = group_offsets[i + 1] - group_offsets[i];

		// mark all remapped vertices as locked if seen by a prior group
		for (size_t j = 0; j < group_size; ++j)
		{
			const Cluster& cluster = group[j];

			for (size_t k = 0; k < cluster.index_count; ++k)
			{
				unsigned int v = cluster_indices[cluster.index_offset + k];
				unsigned int r = remap[v];

				locks[r] |= locks[r] >> 7;
			}
		}

		// mark all remapped vertices as seen
		for (size_t j = 0; j < group_size; ++j)
		{
			const Cluster& cluster = group[j];

			for (size_t k = 0; k < cluster.index_count; ++k)
			{
				unsigned int v = cluster_indices[cluster.index_offset + k];
				unsigned int r = remap[v];

				locks[r] |= 1 << 7;
			}
		}
	}

	for (size_t i = 0; i < locks.size(); ++i)
	{
		unsigned int r = remap[i];

		// consistently lock all vertices with the same position; keep protect bit if set
		locks[i] = (locks[r] & 1) | (locks[i] & nanite_meshopt_SimplifyVertex_Protect);

		if (vertex_lock)
			locks[i] |= vertex_lock[i];
	}
}

struct SloppyVertex
{
	float x, y, z;
	unsigned int id;
};

static void simplifyFallback(std::vector<unsigned int>& lod, const nanite_clodMesh& mesh, const std::vector<unsigned int>& indices, const std::vector<unsigned char>& locks, size_t target_count, float* error)
{
	std::vector<SloppyVertex> subset(indices.size());
	std::vector<unsigned char> subset_locks(indices.size());

	lod.resize(indices.size());

	size_t positions_stride = mesh.vertex_positions_stride / sizeof(float);

	// deindex the mesh subset to avoid calling simplifySloppy on the entire vertex buffer (which is prohibitively expensive without sparsity)
	for (size_t i = 0; i < indices.size(); ++i)
	{
		unsigned int v = indices[i];
		assert(v < mesh.vertex_count);

		subset[i].x = mesh.vertex_positions[v * positions_stride + 0];
		subset[i].y = mesh.vertex_positions[v * positions_stride + 1];
		subset[i].z = mesh.vertex_positions[v * positions_stride + 2];
		subset[i].id = v;

		subset_locks[i] = locks[v];
		lod[i] = unsigned(i);
	}

	lod.resize(nanite_meshopt_simplifySloppy(&lod[0], &lod[0], lod.size(), &subset[0].x, subset.size(), sizeof(SloppyVertex), subset_locks.data(), target_count, FLT_MAX, error));

	// convert error to absolute
	*error *= nanite_meshopt_simplifyScale(&subset[0].x, subset.size(), sizeof(SloppyVertex));

	// restore original vertex indices
	for (size_t i = 0; i < lod.size(); ++i)
		lod[i] = subset[lod[i]].id;
}

static void simplify(std::vector<unsigned int>& lod, const nanite_clodConfig& config, const nanite_clodMesh& mesh, const std::vector<unsigned int>& indices, const std::vector<unsigned char>& locks, size_t target_count, float* error)
{
	assert(target_count <= indices.size());
	lod.resize(indices.size());

	unsigned int options = nanite_meshopt_SimplifySparse | nanite_meshopt_SimplifyErrorAbsolute;

	if (config.simplify_error_clamped)
		options |= nanite_meshopt_SimplifyErrorClamped;
	if (config.simplify_permissive)
		options |= nanite_meshopt_SimplifyPermissive;
	if (config.simplify_regularize)
		options |= nanite_meshopt_SimplifyRegularize;
	if (config.simplify_preserve_folds)
		options |= nanite_meshopt_SimplifyPreserveFolds;

	lod.resize(nanite_meshopt_simplifyWithAttributes(&lod[0], &indices[0], indices.size(),
	    mesh.vertex_positions, mesh.vertex_count, mesh.vertex_positions_stride,
	    mesh.vertex_attributes, mesh.vertex_attributes_stride, mesh.attribute_weights, mesh.attribute_count,
	    &locks[0], target_count, FLT_MAX, options, error));

	if (lod.size() > target_count && config.simplify_fallback_permissive && !config.simplify_permissive)
		lod.resize(nanite_meshopt_simplifyWithAttributes(&lod[0], &indices[0], indices.size(),
		    mesh.vertex_positions, mesh.vertex_count, mesh.vertex_positions_stride,
		    mesh.vertex_attributes, mesh.vertex_attributes_stride, mesh.attribute_weights, mesh.attribute_count,
		    &locks[0], target_count, FLT_MAX, options | nanite_meshopt_SimplifyPermissive, error));

	// while it's possible to call simplifySloppy directly, it doesn't support sparsity or absolute error, so we need to do some extra work
	if (lod.size() > target_count && config.simplify_fallback_sloppy)
	{
		simplifyFallback(lod, mesh, indices, locks, target_count, error);
		*error *= config.simplify_error_factor_sloppy; // scale error up to account for appearance degradation
	}

	// replace degenerate outputs with the first triangle; this ensures we do not produce empty clusters that break DAG invariants
	if (lod.empty() && !indices.empty())
		lod.assign(indices.begin(), indices.begin() + 3);

	// optionally limit error by edge length, aiming to remove subpixel triangles even if the attribute error is high
	if (config.simplify_error_edge_limit > 0)
	{
		float max_edge_sq = 0;

		for (size_t i = 0; i < indices.size(); i += 3)
		{
			unsigned int a = indices[i + 0], b = indices[i + 1], c = indices[i + 2];
			assert(a < mesh.vertex_count && b < mesh.vertex_count && c < mesh.vertex_count);

			const float* va = &mesh.vertex_positions[a * (mesh.vertex_positions_stride / sizeof(float))];
			const float* vb = &mesh.vertex_positions[b * (mesh.vertex_positions_stride / sizeof(float))];
			const float* vc = &mesh.vertex_positions[c * (mesh.vertex_positions_stride / sizeof(float))];

			// compute squared edge lengths
			float eab = (va[0] - vb[0]) * (va[0] - vb[0]) + (va[1] - vb[1]) * (va[1] - vb[1]) + (va[2] - vb[2]) * (va[2] - vb[2]);
			float eac = (va[0] - vc[0]) * (va[0] - vc[0]) + (va[1] - vc[1]) * (va[1] - vc[1]) + (va[2] - vc[2]) * (va[2] - vc[2]);
			float ebc = (vb[0] - vc[0]) * (vb[0] - vc[0]) + (vb[1] - vc[1]) * (vb[1] - vc[1]) + (vb[2] - vc[2]) * (vb[2] - vc[2]);

			float emax = std::max(std::max(eab, eac), ebc);
			float emin = std::min(std::min(eab, eac), ebc);

			// we prefer using min edge length to reduce the number of triangles <1px thick, but need some stopgap for thin and long triangles like wires
			max_edge_sq = std::max(max_edge_sq, std::max(emin, emax / 4));
		}

		// adjust the error to limit it for dense clusters based on edge lengths
		*error = std::min(*error, sqrtf(max_edge_sq) * config.simplify_error_edge_limit);
	}
}

static int outputGroup(const nanite_clodConfig& config, const nanite_clodMesh& mesh, const Cluster* group, size_t group_size, const std::vector<unsigned int>& cluster_indices, const nanite_clodBounds& simplified, int depth, void* output_context, nanite_clodOutput output_callback)
{
	// use stack buffer for small groups; should pretty much never trigger heap allocations
	nanite_clodCluster clusters_stack[32];
	std::vector<nanite_clodCluster> clusters_heap;
	nanite_clodCluster* group_clusters = (group_size <= sizeof(clusters_stack) / sizeof(clusters_stack[0])) ? clusters_stack : (clusters_heap.resize(group_size), clusters_heap.data());

	for (size_t i = 0; i < group_size; ++i)
	{
		const Cluster& cluster = group[i];
		nanite_clodCluster& result = group_clusters[i];

		result.refined = cluster.refined;
		result.bounds = (config.optimize_bounds && cluster.refined != -1) ? boundsCompute(mesh, cluster_indices.data() + cluster.index_offset, cluster.index_count, cluster.bounds.error) : cluster.bounds;
		result.indices = cluster_indices.data() + cluster.index_offset;
		result.index_count = cluster.index_count;
		result.vertex_count = cluster.vertices;
	}

	return output_callback ? output_callback(output_context, {depth, simplified}, group_clusters, group_size) : -1;
}

static unsigned long long* edgeLookup(std::vector<unsigned long long>& table, unsigned long long key)
{
	size_t mask = table.size() - 1;
	size_t h = size_t((key * 0x9E3779B97F4A7C15ull) >> 32) & mask;

	while (table[h] != ~0ull && table[h] != key)
		h = (h + 1) & mask;

	return &table[h];
}

static float boundaryArea(const nanite_clodMesh& mesh, const std::vector<unsigned int>& indices, const std::vector<unsigned char>& locks, const std::vector<unsigned int>& remap, std::vector<unsigned long long>& table)
{
	memset(table.data(), -1, sizeof(unsigned long long) * table.size());

	for (size_t i = 0; i < indices.size(); i += 3)
		for (int e = 0; e < 3; ++e)
		{
			unsigned int a = remap[indices[i + e]], b = remap[indices[i + (e == 2 ? 0 : e + 1)]];
			unsigned long long id = (unsigned long long)a << 32 | b;
			*edgeLookup(table, id) = id;
		}

	float area = 0.f;

	for (size_t i = 0; i < indices.size(); i += 3)
	{
		bool border = false;

		for (int e = 0; e < 3; ++e)
		{
			unsigned int a = remap[indices[i + e]], b = remap[indices[i + (e == 2 ? 0 : e + 1)]];
			unsigned long long id = (unsigned long long)b << 32 | a;

			// we only track border triangles - at least one edge should be unlocked and open (the reverse edge does not exist)
			border |= (locks[a] & locks[b] & 1) == 0 && *edgeLookup(table, id) == ~0ull;
		}

		if (!border)
			continue;

		const float* va = &mesh.vertex_positions[indices[i + 0] * (mesh.vertex_positions_stride / sizeof(float))];
		const float* vb = &mesh.vertex_positions[indices[i + 1] * (mesh.vertex_positions_stride / sizeof(float))];
		const float* vc = &mesh.vertex_positions[indices[i + 2] * (mesh.vertex_positions_stride / sizeof(float))];

		float ab[3] = {vb[0] - va[0], vb[1] - va[1], vb[2] - va[2]};
		float ac[3] = {vc[0] - va[0], vc[1] - va[1], vc[2] - va[2]};
		float nt[3] = {ab[1] * ac[2] - ab[2] * ac[1], ab[2] * ac[0] - ab[0] * ac[2], ab[0] * ac[1] - ab[1] * ac[0]};

		area += sqrtf(nt[0] * nt[0] + nt[1] * nt[1] + nt[2] * nt[2]) * 0.5f;
	}

	return area;
}

static void dilateBorders(const nanite_clodMesh& mesh, const std::vector<unsigned int>& merged, const std::vector<unsigned int>& simplified, const std::vector<unsigned char>& locks, const std::vector<unsigned int>& remap, nanite_clodBounds& bounds, std::vector<float>& dilate_offsets, std::vector<unsigned long long>& edge_table)
{
	// hash table is sized to be able to track all edges
	size_t table_size = 16;
	while (table_size < merged.size() + merged.size() / 2)
		table_size *= 2;

	edge_table.resize(table_size);

	float old_area = boundaryArea(mesh, merged, locks, remap, edge_table);
	if (old_area == 0.f)
		return;

	// limit expansion to cases of moderate area shrinkage; it may be unsafe to dilate otherwise
	float new_area = boundaryArea(mesh, simplified, locks, remap, edge_table);
	if (new_area >= old_area || new_area < old_area / 4)
		return;

	float perimeter = 0.f;

	for (size_t i = 0; i < simplified.size(); i += 3)
		for (int e = 0; e < 3; ++e)
		{
			unsigned int a = remap[simplified[i + e]], b = remap[simplified[i + (e == 2 ? 0 : e + 1)]];
			unsigned long long id = (unsigned long long)b << 32 | a;

			// the border check must match the one in boundaryArea (we also rely on table being filled by boundaryArea to avoid extra work)
			if ((locks[a] & locks[b] & 1) != 0 || *edgeLookup(edge_table, id) != ~0ull)
				continue;

			const float* va = &mesh.vertex_positions[simplified[i + e] * (mesh.vertex_positions_stride / sizeof(float))];
			const float* vb = &mesh.vertex_positions[simplified[i + (e == 2 ? 0 : e + 1)] * (mesh.vertex_positions_stride / sizeof(float))];
			const float* vc = &mesh.vertex_positions[simplified[i + (e + 2) % 3] * (mesh.vertex_positions_stride / sizeof(float))];

			float ev[3] = {vb[0] - va[0], vb[1] - va[1], vb[2] - va[2]};
			float el = sqrtf(ev[0] * ev[0] + ev[1] * ev[1] + ev[2] * ev[2]);

			// compute edge normal by projecting C onto AB
			float cv[3] = {va[0] - vc[0], va[1] - vc[1], va[2] - vc[2]};
			float cp = (cv[0] * ev[0] + cv[1] * ev[1] + cv[2] * ev[2]) / (el > 0.f ? el * el : 1.f);
			float nv[3] = {cv[0] - ev[0] * cp, cv[1] - ev[1] * cp, cv[2] - ev[2] * cp};
			float nl = sqrtf(nv[0] * nv[0] + nv[1] * nv[1] + nv[2] * nv[2]);

			// accumulate edge normals weighted by edge length; we will renormalize by perimeter before applying
			float ns = nl > 0.f ? el / nl : 0;

			if ((locks[a] & 1) == 0)
				dilate_offsets[a * 4 + 0] += nv[0] * ns, dilate_offsets[a * 4 + 1] += nv[1] * ns, dilate_offsets[a * 4 + 2] += nv[2] * ns, dilate_offsets[a * 4 + 3] += el;
			if ((locks[b] & 1) == 0)
				dilate_offsets[b * 4 + 0] += nv[0] * ns, dilate_offsets[b * 4 + 1] += nv[1] * ns, dilate_offsets[b * 4 + 2] += nv[2] * ns, dilate_offsets[b * 4 + 3] += el;

			perimeter += el;
		}

	float distance = perimeter > 0.f ? (old_area - new_area) / perimeter : 0.f;

	for (size_t i = 0; i < simplified.size(); ++i)
	{
		unsigned int r = remap[simplified[i]];
		if (locks[r] & 1)
			continue;

		float* vi = const_cast<float*>(&mesh.vertex_positions[simplified[i] * (mesh.vertex_positions_stride / sizeof(float))]);
		float* vr = const_cast<float*>(&mesh.vertex_positions[r * (mesh.vertex_positions_stride / sizeof(float))]);
		float* n = &dilate_offsets[r * 4];

		if (n[3] > 0.f)
		{
			// we average the normals and then divide by length twice: once to normalize, and once to extend the offset into a miter
			float nx = n[0] / n[3], ny = n[1] / n[3], nz = n[2] / n[3];
			float nn = nx * nx + ny * ny + nz * nz;
			float ns = distance / (nn > 0.15f ? nn : 0.15f);

			vr[0] += nx * ns, vr[1] += ny * ns, vr[2] += nz * ns;
			n[0] = n[1] = n[2] = n[3] = 0.f;

			// expand group bounds to accommodate the offset vertex
			float dx = vr[0] - bounds.center[0], dy = vr[1] - bounds.center[1], dz = vr[2] - bounds.center[2];
			bounds.radius = std::max(bounds.radius, sqrtf(dx * dx + dy * dy + dz * dz));
		}

		// copy dilated positions back to all referencing wedges from the canonical copy updated above; no-op for vertices that weren't dilated
		vi[0] = vr[0], vi[1] = vr[1], vi[2] = vr[2];
	}
}

static nanite_clodNode mergeNodes(const nanite_clodNode* nodes, size_t offset, size_t count)
{
	nanite_clodNode result = {};
	result.bounds = boundsMerge(&nodes[offset].bounds, count, sizeof(nanite_clodNode));
	result.group = -1;
	result.child_offset = unsigned(offset);
	result.child_count = unsigned(count);
	return result;
}

} // namespace clod

nanite_clodConfig nanite_clodDefaultConfig(size_t max_triangles)
{
	assert(max_triangles >= 4 && max_triangles <= 256);

	nanite_clodConfig config = {};
	config.max_vertices = max_triangles;
	config.min_triangles = max_triangles / 3;
	config.max_triangles = max_triangles;

	config.partition_spatial = true;
	config.partition_size = 16;

	config.cluster_spatial = false;
	config.cluster_split_factor = 2.0f;

	config.optimize_clusters = true;
	config.optimize_clusters_level = 1;

	config.simplify_ratio = 0.5f;
	config.simplify_threshold = 0.85f;
	config.simplify_error_merge_previous = 1.0f;
	config.simplify_error_factor_sloppy = 2.0f;
	config.simplify_error_clamped = true;
	config.simplify_permissive = true;
	config.simplify_fallback_permissive = false; // note: by default we run in permissive mode, but it's also possible to disable that and use it only as a fallback
	config.simplify_fallback_sloppy = true;

	return config;
}

nanite_clodConfig nanite_clodDefaultConfigRT(size_t max_triangles)
{
	nanite_clodConfig config = nanite_clodDefaultConfig(max_triangles);

	// for ray tracing, we may want smaller clusters when that improves BVH quality further; for maximum ray tracing performance this could be reduced even further
	config.min_triangles = max_triangles / 4;

	// by default, we use larger max_vertices for RT; the vertex count is not important for ray tracing performance, and this helps improve cluster utilization
	config.max_vertices = std::min(size_t(256), max_triangles * 2);

	config.cluster_spatial = true;
	config.cluster_fill_weight = 0.5f;

	return config;
}

void nanite_clodBuild(nanite_clodConfig config, nanite_clodMesh mesh, void* output_context, nanite_clodOutput output_callback)
{
	using namespace clod;

	assert(mesh.vertex_attributes_stride % sizeof(float) == 0);
	assert(mesh.attribute_count * sizeof(float) <= mesh.vertex_attributes_stride);
	assert(mesh.attribute_protect_mask < (1u << (mesh.vertex_attributes_stride / sizeof(float))));

	std::vector<unsigned char> locks(mesh.vertex_count);

	// for cluster connectivity, we need a position-only remap that maps vertices with the same position to the same index
	std::vector<unsigned int> remap(mesh.vertex_count);
	nanite_meshopt_generatePositionRemap(&remap[0], mesh.vertex_positions, mesh.vertex_count, mesh.vertex_positions_stride);

	// set up protect bits on UV seams for permissive mode
	if (mesh.attribute_protect_mask)
	{
		size_t max_attributes = mesh.vertex_attributes_stride / sizeof(float);

		for (size_t i = 0; i < mesh.vertex_count; ++i)
		{
			unsigned int r = remap[i]; // canonical vertex with the same position

			for (size_t j = 0; j < max_attributes; ++j)
				if (r != i && (mesh.attribute_protect_mask & (1u << j)) && mesh.vertex_attributes[i * max_attributes + j] != mesh.vertex_attributes[r * max_attributes + j])
					locks[i] |= nanite_meshopt_SimplifyVertex_Protect;
		}
	}

	std::vector<float> dilate_offsets(config.simplify_dilate_borders ? mesh.vertex_count * 4 : 0);
	std::vector<unsigned long long> dilate_table;

	// initial clusterization splits the original mesh
	std::vector<unsigned int> cluster_indices;
	std::vector<Cluster> clusters;
	clusterize(clusters, cluster_indices, config, mesh, mesh.indices, mesh.index_count);

	// compute initial precise bounds; subsequent bounds will be using group-merged bounds
	for (Cluster& cluster : clusters)
		cluster.bounds = boundsCompute(mesh, cluster_indices.data() + cluster.index_offset, cluster.index_count, 0.f);

	// Full-detail mode packs original clusters into pages without invoking
	// simplification or constructing any refinement edges.
	if (config.simplify_ratio >= 1.f)
	{
		for (size_t first = 0; first < clusters.size(); first += 16)
		{
			size_t count = std::min(size_t(16), clusters.size() - first);
			nanite_clodBounds bounds = boundsMerge(&clusters[first].bounds, count, sizeof(Cluster));
			bounds.error = FLT_MAX;
			outputGroup(config, mesh, clusters.data() + first, count, cluster_indices, bounds, 0, output_context, output_callback);
		}
		return;
	}

	std::vector<Cluster> pending;
	std::vector<unsigned int> pending_indices;
	pending.reserve(clusters.size());
	pending_indices.reserve(size_t(cluster_indices.size() * config.simplify_threshold));

	std::vector<unsigned int> merged, simplified;
	merged.reserve((config.partition_size + config.partition_size / 3) * config.max_triangles * 3);

	int depth = 0;

	// merge and simplify clusters until we can't merge anymore
	while (clusters.size() > 1)
	{
		std::vector<unsigned int> group_offsets = partition(clusters, config, mesh, cluster_indices, remap);

		pending.clear();
		pending_indices.clear();

		// mark boundaries between groups with a lock bit to avoid gaps in simplified result
		lockBoundary(locks, clusters.data(), group_offsets.data(), group_offsets.size() - 1, cluster_indices, remap, mesh.vertex_lock);

		// every group needs to be simplified now
		for (size_t i = 0; i + 1 < group_offsets.size(); ++i)
		{
			const Cluster* group = clusters.data() + group_offsets[i];
			size_t group_size = group_offsets[i + 1] - group_offsets[i];

			merged.clear();
			for (size_t j = 0; j < group_size; ++j)
				merged.insert(merged.end(), cluster_indices.begin() + group[j].index_offset, cluster_indices.begin() + group[j].index_offset + group[j].index_count);

			size_t target_size = size_t((merged.size() / 3) * config.simplify_ratio) * 3;

			// enforce bounds and error monotonicity
			// note: it is incorrect to use the precise bounds of the merged or simplified mesh, because this may violate monotonicity
			nanite_clodBounds bounds = boundsMerge(&group[0].bounds, group_size, sizeof(Cluster));

			float error = 0.f;
			simplify(simplified, config, mesh, merged, locks, target_size, &error);
			if (simplified.size() > merged.size() * config.simplify_threshold)
			{
				bounds.error = FLT_MAX; // terminal group, won't simplify further
				outputGroup(config, mesh, group, group_size, cluster_indices, bounds, depth, output_context, output_callback);
				continue; // simplification is stuck; abandon the merge
			}

			// enforce error monotonicity (with an optional hierarchical factor to separate transitions more)
			bounds.error = std::max(bounds.error * config.simplify_error_merge_previous, error) + error * config.simplify_error_merge_additive;

			// output the new group with all clusters; the resulting id will be recorded in new clusters as nanite_clodCluster::refined
			int refined = outputGroup(config, mesh, group, group_size, cluster_indices, bounds, depth, output_context, output_callback);

			// now that we've output the group with the original clusters, we need to dilate simplified clusters if requested
			if (config.simplify_dilate_borders)
				dilateBorders(mesh, merged, simplified, locks, remap, bounds, dilate_offsets, dilate_table);

			// enqueue new clusters for further processing
			size_t cluster_offset = pending.size();
			clusterize(pending, pending_indices, config, mesh, simplified.data(), simplified.size(), refined);

			// update cluster group bounds to the group-merged bounds; this ensures that we compute the group bounds for whatever group this cluster will be part of conservatively
			for (size_t j = cluster_offset; j < pending.size(); ++j)
				pending[j].bounds = bounds;
		}

		clusters.swap(pending);
		cluster_indices.swap(pending_indices);
		depth++;
	}

	if (clusters.size())
	{
		assert(clusters.size() == 1);
		const Cluster& cluster = clusters[0];

		nanite_clodBounds bounds = cluster.bounds;
		bounds.error = FLT_MAX; // terminal group, won't simplify further

		outputGroup(config, mesh, clusters.data(), clusters.size(), cluster_indices, bounds, depth, output_context, output_callback);
	}
}

size_t nanite_clodLocalIndices(unsigned int* vertices, unsigned char* triangles, const unsigned int* indices, size_t index_count)
{
	return nanite_meshopt_extractMeshletIndices(vertices, triangles, indices, index_count);
}

size_t nanite_clodBuildHierarchyBound(size_t group_count, size_t node_width, size_t level_count)
{
	// count nodes for each tree depth; we pad by level_count at each iteration to account for unknown level distribution in the forest
	size_t total = level_count;
	for (size_t frontier = group_count; frontier > 1; frontier = (frontier + node_width - 1) / node_width)
		total += frontier + level_count;

	return total;
}

size_t nanite_clodBuildHierarchy(nanite_clodNode* nodes, const nanite_clodGroup* groups, size_t group_count, size_t node_width, size_t level_count)
{
	using namespace clod;

	// reserve space for per-level roots
	size_t offset = level_count;

	std::vector<nanite_clodNode> row(group_count);
	std::vector<unsigned int> order(group_count);

	for (size_t level = 0; level < level_count; ++level)
	{
		// start each tree hierarchy from the groups of that level as leaves
		row.clear();
		for (size_t i = 0; i < group_count; ++i)
			if (groups[i].depth == int(level))
			{
				nanite_clodNode node = {};
				node.bounds = groups[i].simplified;
				node.group = int(i);
				row.push_back(node);
			}

		// build the tree going up one level at a time, using spatial grouping of centers as a proxy for locality
		while (row.size() > 1)
		{
			size_t count = row.size();
			nanite_meshopt_spatialClusterPoints(order.data(), row[0].bounds.center, count, sizeof(nanite_clodNode), node_width);

			for (size_t i = 0; i < count; ++i)
				nodes[offset + i] = row[order[i]];

			row.clear();
			for (size_t i = 0; i < count; i += node_width)
			{
				// spatialClusterPoints guarantees that each cluster except for last one is full
				size_t children = std::min(node_width, count - i);
				row.push_back(mergeNodes(nodes, offset + i, children));
			}

			offset += count;
		}

		// the root of the current level goes into the fixed section at the beginning
		assert(row.size() == 1);
		nodes[level] = row[0];
	}

	assert(offset <= nanite_clodBuildHierarchyBound(group_count, node_width, level_count));
	return offset;
}
#endif

/**
 * Copyright (c) 2016-2026 Arseny Kapoulkine
 *
 * Permission is hereby granted, free of charge, to any person
 * obtaining a copy of this software and associated documentation
 * files (the "Software"), to deal in the Software without
 * restriction, including without limitation the rights to use,
 * copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following
 * conditions:
 *
 * The above copyright notice and this permission notice shall be
 * included in all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
 * EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES
 * OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
 * NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT
 * HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY,
 * WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR
 * OTHER DEALINGS IN THE SOFTWARE.
 */

#undef NANITE_CLUSTERLOD_IMPLEMENTATION
#pragma pop_macro("NANITE_CLUSTERLOD_IMPLEMENTATION")

// This file is part of meshoptimizer library; see meshoptimizer.h for version/license details

#include <assert.h>
#include <float.h>
#include <math.h>
#include <string.h>

// The block below auto-detects SIMD ISA that can be used on the target platform
#pragma push_macro("SIMD_SSE")
#pragma push_macro("SIMD_NEON")
#ifndef NANITE_MESHOPTIMIZER_NO_SIMD
#if defined(__SSE2__) || (defined(_MSC_VER) && defined(_M_X64) && !defined(_M_ARM64EC))
#define SIMD_SSE
#include <emmintrin.h>
#elif defined(__aarch64__) || (defined(_MSC_VER) && (defined(_M_ARM64) || defined(_M_ARM64EC)) && _MSC_VER >= 1922)
#define SIMD_NEON
#include <arm_neon.h>
#endif
#endif // !NANITE_MESHOPTIMIZER_NO_SIMD

// This work is based on:
// Graham Wihlidal. Optimizing the Graphics Pipeline with Compute. 2016
// Ingo Wald, Vlastimil Havran. On building fast kd-Trees for Ray Tracing, and on doing that in O(N log N). 2006
namespace nanite_meshoptimizer_clusterizer
{

// We keep a limited number of seed triangles and add a few triangles per finished meshlet
const size_t kMeshletMaxSeeds = 256;
const size_t kMeshletAddSeeds = 4;

// To avoid excessive recursion for malformed inputs, we limit the maximum depth of the tree
const int kMeshletMaxTreeDepth = 50;

struct TriangleAdjacency2
{
	unsigned int* counts;
	unsigned int* offsets;
	unsigned int* data;
};

static void buildTriangleAdjacency(TriangleAdjacency2& adjacency, const unsigned int* indices, size_t index_count, size_t vertex_count, nanite_meshopt_Allocator& allocator)
{
	size_t face_count = index_count / 3;

	// allocate arrays
	adjacency.counts = allocator.allocate<unsigned int>(vertex_count);
	adjacency.offsets = allocator.allocate<unsigned int>(vertex_count);
	adjacency.data = allocator.allocate<unsigned int>(index_count);

	// fill triangle counts
	memset(adjacency.counts, 0, vertex_count * sizeof(unsigned int));

	for (size_t i = 0; i < index_count; ++i)
	{
		assert(indices[i] < vertex_count);

		adjacency.counts[indices[i]]++;
	}

	// fill offset table
	unsigned int offset = 0;

	for (size_t i = 0; i < vertex_count; ++i)
	{
		adjacency.offsets[i] = offset;
		offset += adjacency.counts[i];
	}

	assert(offset == index_count);

	// fill triangle data
	for (size_t i = 0; i < face_count; ++i)
	{
		unsigned int a = indices[i * 3 + 0], b = indices[i * 3 + 1], c = indices[i * 3 + 2];

		adjacency.data[adjacency.offsets[a]++] = unsigned(i);
		adjacency.data[adjacency.offsets[b]++] = unsigned(i);
		adjacency.data[adjacency.offsets[c]++] = unsigned(i);
	}

	// fix offsets that have been disturbed by the previous pass
	for (size_t i = 0; i < vertex_count; ++i)
	{
		assert(adjacency.offsets[i] >= adjacency.counts[i]);
		adjacency.offsets[i] -= adjacency.counts[i];
	}
}

static void buildTriangleAdjacencySparse(TriangleAdjacency2& adjacency, const unsigned int* indices, size_t index_count, size_t vertex_count, nanite_meshopt_Allocator& allocator)
{
	size_t face_count = index_count / 3;

	// sparse mode can build adjacency more quickly by ignoring unused vertices, using a bit to mark visited vertices
	const unsigned int sparse_seen = 1u << 31;
	assert(index_count < sparse_seen);

	// allocate arrays
	adjacency.counts = allocator.allocate<unsigned int>(vertex_count);
	adjacency.offsets = allocator.allocate<unsigned int>(vertex_count);
	adjacency.data = allocator.allocate<unsigned int>(index_count);

	// fill triangle counts
	for (size_t i = 0; i < index_count; ++i)
		assert(indices[i] < vertex_count);

	for (size_t i = 0; i < index_count; ++i)
		adjacency.counts[indices[i]] = 0;

	for (size_t i = 0; i < index_count; ++i)
		adjacency.counts[indices[i]]++;

	// fill offset table; uses sparse_seen bit to tag visited vertices
	unsigned int offset = 0;

	for (size_t i = 0; i < index_count; ++i)
	{
		unsigned int v = indices[i];

		if ((adjacency.counts[v] & sparse_seen) == 0)
		{
			adjacency.offsets[v] = offset;
			offset += adjacency.counts[v];
			adjacency.counts[v] |= sparse_seen;
		}
	}

	assert(offset == index_count);

	// fill triangle data
	for (size_t i = 0; i < face_count; ++i)
	{
		unsigned int a = indices[i * 3 + 0], b = indices[i * 3 + 1], c = indices[i * 3 + 2];

		adjacency.data[adjacency.offsets[a]++] = unsigned(i);
		adjacency.data[adjacency.offsets[b]++] = unsigned(i);
		adjacency.data[adjacency.offsets[c]++] = unsigned(i);
	}

	// fix offsets that have been disturbed by the previous pass
	// also fix counts (that were marked with sparse_seen by the first pass)
	for (size_t i = 0; i < index_count; ++i)
	{
		unsigned int v = indices[i];

		if (adjacency.counts[v] & sparse_seen)
		{
			adjacency.counts[v] &= ~sparse_seen;

			assert(adjacency.offsets[v] >= adjacency.counts[v]);
			adjacency.offsets[v] -= adjacency.counts[v];
		}
	}
}

static void clearUsed(short* used, size_t vertex_count, const unsigned int* indices, size_t index_count)
{
	// for sparse inputs, it's faster to only clear vertices referenced by the index buffer
	if (vertex_count <= index_count)
		memset(used, -1, vertex_count * sizeof(short));
	else
		for (size_t i = 0; i < index_count; ++i)
		{
			assert(indices[i] < vertex_count);
			used[indices[i]] = -1;
		}
}

struct Cone
{
	float px, py, pz;
	float nx, ny, nz;
};

static float getMeshletScore(float distance, float spread, float cone_weight, float expected_radius)
{
	float cone = 1.f - spread * cone_weight;
	float cone_clamped = cone < 1e-3f ? 1e-3f : cone;

	return (1 + distance / expected_radius * (1 - cone_weight)) * cone_clamped;
}

static Cone getMeshletCone(const Cone& acc, unsigned int triangle_count)
{
	Cone result = acc;

	float center_scale = triangle_count == 0 ? 0.f : 1.f / float(triangle_count);

	result.px *= center_scale;
	result.py *= center_scale;
	result.pz *= center_scale;

	float axis_length = result.nx * result.nx + result.ny * result.ny + result.nz * result.nz;
	float axis_scale = axis_length == 0.f ? 0.f : 1.f / sqrtf(axis_length);

	result.nx *= axis_scale;
	result.ny *= axis_scale;
	result.nz *= axis_scale;

	return result;
}

static float computeTriangleCones(Cone* triangles, const unsigned int* indices, size_t index_count, const float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride)
{
	(void)vertex_count;

	size_t vertex_stride_float = vertex_positions_stride / sizeof(float);
	size_t face_count = index_count / 3;

	float mesh_area = 0;

	for (size_t i = 0; i < face_count; ++i)
	{
		unsigned int a = indices[i * 3 + 0], b = indices[i * 3 + 1], c = indices[i * 3 + 2];
		assert(a < vertex_count && b < vertex_count && c < vertex_count);

		const float* p0 = vertex_positions + vertex_stride_float * a;
		const float* p1 = vertex_positions + vertex_stride_float * b;
		const float* p2 = vertex_positions + vertex_stride_float * c;

		float p10[3] = {p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]};
		float p20[3] = {p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]};

		float normalx = p10[1] * p20[2] - p10[2] * p20[1];
		float normaly = p10[2] * p20[0] - p10[0] * p20[2];
		float normalz = p10[0] * p20[1] - p10[1] * p20[0];

		float area = sqrtf(normalx * normalx + normaly * normaly + normalz * normalz);
		float invarea = (area == 0.f) ? 0.f : 1.f / area;

		triangles[i].px = (p0[0] + p1[0] + p2[0]) / 3.f;
		triangles[i].py = (p0[1] + p1[1] + p2[1]) / 3.f;
		triangles[i].pz = (p0[2] + p1[2] + p2[2]) / 3.f;

		triangles[i].nx = normalx * invarea;
		triangles[i].ny = normaly * invarea;
		triangles[i].nz = normalz * invarea;

		mesh_area += area;
	}

	return mesh_area;
}

static bool appendMeshlet(nanite_meshopt_Meshlet& meshlet, unsigned int a, unsigned int b, unsigned int c, short* used, nanite_meshopt_Meshlet* meshlets, unsigned int* meshlet_vertices, unsigned char* meshlet_triangles, size_t meshlet_offset, size_t max_vertices, size_t max_triangles, bool split = false)
{
	short& av = used[a];
	short& bv = used[b];
	short& cv = used[c];

#ifdef NANITE_MESHOPTIMIZER_CLUSTERIZER_INDEXLIMIT
	// to ensure that after adding up to 2 new vertices, the existing vertex is within span limit (32), we need to reset vertex indices that are out of range
	const int span_limit = 32 - 2;
	av = (av + span_limit < int(meshlet.vertex_count)) ? -1 : av;
	bv = (bv + span_limit < int(meshlet.vertex_count)) ? -1 : bv;
	cv = (cv + span_limit < int(meshlet.vertex_count)) ? -1 : cv;
#endif

	bool result = false;

	int used_extra = (av < 0) + (bv < 0) + (cv < 0);

	if (meshlet.vertex_count + used_extra > max_vertices || meshlet.triangle_count >= max_triangles || split)
	{
		meshlets[meshlet_offset] = meshlet;

		for (size_t j = 0; j < meshlet.vertex_count; ++j)
			used[meshlet_vertices[meshlet.vertex_offset + j]] = -1;

		meshlet.vertex_offset += meshlet.vertex_count;
		meshlet.triangle_offset += meshlet.triangle_count * 3;
		meshlet.vertex_count = 0;
		meshlet.triangle_count = 0;

		result = true;
	}

	if (av < 0)
	{
		av = short(meshlet.vertex_count);
		meshlet_vertices[meshlet.vertex_offset + meshlet.vertex_count++] = a;
	}

	if (bv < 0)
	{
		bv = short(meshlet.vertex_count);
		meshlet_vertices[meshlet.vertex_offset + meshlet.vertex_count++] = b;
	}

	if (cv < 0)
	{
		cv = short(meshlet.vertex_count);
		meshlet_vertices[meshlet.vertex_offset + meshlet.vertex_count++] = c;
	}

	meshlet_triangles[meshlet.triangle_offset + meshlet.triangle_count * 3 + 0] = (unsigned char)av;
	meshlet_triangles[meshlet.triangle_offset + meshlet.triangle_count * 3 + 1] = (unsigned char)bv;
	meshlet_triangles[meshlet.triangle_offset + meshlet.triangle_count * 3 + 2] = (unsigned char)cv;
	meshlet.triangle_count++;

	return result;
}

static unsigned int getNeighborTriangle(const nanite_meshopt_Meshlet& meshlet, const Cone& meshlet_cone, const unsigned int* meshlet_vertices, const unsigned int* indices, const TriangleAdjacency2& adjacency, const Cone* triangles, const unsigned int* live_triangles, const short* used, float meshlet_expected_radius, float cone_weight)
{
	unsigned int best_triangle = ~0u;
	int best_priority = 5;
	float best_score = FLT_MAX;

	for (size_t i = 0; i < meshlet.vertex_count; ++i)
	{
		unsigned int index = meshlet_vertices[meshlet.vertex_offset + i];

		unsigned int* neighbors = &adjacency.data[0] + adjacency.offsets[index];
		size_t neighbors_size = adjacency.counts[index];

		for (size_t j = 0; j < neighbors_size; ++j)
		{
			unsigned int triangle = neighbors[j];
			unsigned int a = indices[triangle * 3 + 0], b = indices[triangle * 3 + 1], c = indices[triangle * 3 + 2];

			int extra = (used[a] < 0) + (used[b] < 0) + (used[c] < 0);
			assert(extra <= 2);

			int priority = -1;

			// triangles that don't add new vertices to meshlets are max. priority
			if (extra == 0)
				priority = 0;
			// artificially increase the priority of dangling triangles as they're expensive to add to new meshlets
			else if (live_triangles[a] == 1 || live_triangles[b] == 1 || live_triangles[c] == 1)
				priority = 1;
			// if two vertices have live count of 2, removing this triangle will make another triangle dangling which is good for overall flow
			else if ((live_triangles[a] == 2) + (live_triangles[b] == 2) + (live_triangles[c] == 2) >= 2)
				priority = 1 + extra;
			// otherwise adjust priority to be after the above cases, 3 or 4 based on used[] count
			else
				priority = 2 + extra;

			// since topology-based priority is always more important than the score, we can skip scoring in some cases
			if (priority > best_priority)
				continue;

			const Cone& tri_cone = triangles[triangle];

			float dx = tri_cone.px - meshlet_cone.px, dy = tri_cone.py - meshlet_cone.py, dz = tri_cone.pz - meshlet_cone.pz;
			float distance = sqrtf(dx * dx + dy * dy + dz * dz);
			float spread = tri_cone.nx * meshlet_cone.nx + tri_cone.ny * meshlet_cone.ny + tri_cone.nz * meshlet_cone.nz;

			float score = getMeshletScore(distance, spread, cone_weight, meshlet_expected_radius);

			// note that topology-based priority is always more important than the score
			// this helps maintain reasonable effectiveness of meshlet data and reduces scoring cost
			if (priority < best_priority || score < best_score)
			{
				best_triangle = triangle;
				best_priority = priority;
				best_score = score;
			}
		}
	}

	return best_triangle;
}

static size_t appendSeedTriangles(unsigned int* seeds, const nanite_meshopt_Meshlet& meshlet, const unsigned int* meshlet_vertices, const unsigned int* indices, const TriangleAdjacency2& adjacency, const Cone* triangles, const unsigned int* live_triangles, float cornerx, float cornery, float cornerz)
{
	unsigned int best_seeds[kMeshletAddSeeds];
	unsigned int best_live[kMeshletAddSeeds];
	float best_score[kMeshletAddSeeds];

	for (size_t i = 0; i < kMeshletAddSeeds; ++i)
	{
		best_seeds[i] = ~0u;
		best_live[i] = ~0u;
		best_score[i] = FLT_MAX;
	}

	for (size_t i = 0; i < meshlet.vertex_count; ++i)
	{
		unsigned int index = meshlet_vertices[meshlet.vertex_offset + i];

		unsigned int best_neighbor = ~0u;
		unsigned int best_neighbor_live = ~0u;

		// find the neighbor with the smallest live metric
		unsigned int* neighbors = &adjacency.data[0] + adjacency.offsets[index];
		size_t neighbors_size = adjacency.counts[index];

		for (size_t j = 0; j < neighbors_size; ++j)
		{
			unsigned int triangle = neighbors[j];
			unsigned int a = indices[triangle * 3 + 0], b = indices[triangle * 3 + 1], c = indices[triangle * 3 + 2];

			unsigned int live = live_triangles[a] + live_triangles[b] + live_triangles[c];

			if (live < best_neighbor_live)
			{
				best_neighbor = triangle;
				best_neighbor_live = live;
			}
		}

		// add the neighbor to the list of seeds; the list is unsorted and the replacement criteria is approximate
		if (best_neighbor == ~0u)
			continue;

		float dx = triangles[best_neighbor].px - cornerx, dy = triangles[best_neighbor].py - cornery, dz = triangles[best_neighbor].pz - cornerz;
		float best_neighbor_score = sqrtf(dx * dx + dy * dy + dz * dz);

		for (size_t j = 0; j < kMeshletAddSeeds; ++j)
		{
			// non-strict comparison reduces the number of duplicate seeds (triangles adjacent to multiple vertices)
			if (best_neighbor_live < best_live[j] || (best_neighbor_live == best_live[j] && best_neighbor_score <= best_score[j]))
			{
				best_seeds[j] = best_neighbor;
				best_live[j] = best_neighbor_live;
				best_score[j] = best_neighbor_score;
				break;
			}
		}
	}

	// add surviving seeds to the meshlet
	size_t seed_count = 0;

	for (size_t i = 0; i < kMeshletAddSeeds; ++i)
		if (best_seeds[i] != ~0u)
			seeds[seed_count++] = best_seeds[i];

	return seed_count;
}

static size_t pruneSeedTriangles(unsigned int* seeds, size_t seed_count, const unsigned char* emitted_flags)
{
	size_t result = 0;

	for (size_t i = 0; i < seed_count; ++i)
	{
		unsigned int index = seeds[i];

		seeds[result] = index;
		result += emitted_flags[index] == 0;
	}

	return result;
}

static unsigned int selectSeedTriangle(const unsigned int* seeds, size_t seed_count, const unsigned int* indices, const Cone* triangles, const unsigned int* live_triangles, float cornerx, float cornery, float cornerz)
{
	unsigned int best_seed = ~0u;
	unsigned int best_live = ~0u;
	float best_score = FLT_MAX;

	for (size_t i = 0; i < seed_count; ++i)
	{
		unsigned int index = seeds[i];
		unsigned int a = indices[index * 3 + 0], b = indices[index * 3 + 1], c = indices[index * 3 + 2];

		unsigned int live = live_triangles[a] + live_triangles[b] + live_triangles[c];
		float dx = triangles[index].px - cornerx, dy = triangles[index].py - cornery, dz = triangles[index].pz - cornerz;
		float score = sqrtf(dx * dx + dy * dy + dz * dz);

		if (live < best_live || (live == best_live && score < best_score))
		{
			best_seed = index;
			best_live = live;
			best_score = score;
		}
	}

	return best_seed;
}

struct KDNode
{
	union
	{
		float split;
		unsigned int index;
	};

	// leaves: axis = 3, children = number of points including this one
	// branches: axis != 3, left subtree = skip 1, right subtree = skip 1+children
	unsigned int axis : 2;
	unsigned int children : 30;
};

static size_t kdtreePartition(unsigned int* indices, size_t count, const float* points, size_t stride, int axis, float pivot)
{
	size_t m = 0;

	// invariant: elements in range [0, m) are < pivot, elements in range [m, i) are >= pivot
	for (size_t i = 0; i < count; ++i)
	{
		float v = points[indices[i] * stride + axis];

		// swap(m, i) unconditionally
		unsigned int t = indices[m];
		indices[m] = indices[i];
		indices[i] = t;

		// when v >= pivot, we swap i with m without advancing it, preserving invariants
		m += v < pivot;
	}

	return m;
}

static size_t kdtreeBuildLeaf(size_t offset, KDNode* nodes, size_t node_count, unsigned int* indices, size_t count)
{
	assert(offset + count <= node_count);
	(void)node_count;

	KDNode& result = nodes[offset];

	result.index = indices[0];
	result.axis = 3;
	result.children = unsigned(count);

	// all remaining points are stored in nodes immediately following the leaf
	for (size_t i = 1; i < count; ++i)
	{
		KDNode& tail = nodes[offset + i];

		tail.index = indices[i];
		tail.axis = 3;
		tail.children = ~0u >> 2; // bogus value to prevent misuse
	}

	return offset + count;
}

static size_t kdtreeBuild(size_t offset, KDNode* nodes, size_t node_count, const float* points, size_t stride, unsigned int* indices, size_t count, size_t leaf_size, int depth)
{
	assert(count > 0);
	assert(offset < node_count);

	if (count <= leaf_size)
		return kdtreeBuildLeaf(offset, nodes, node_count, indices, count);

	float mean[3] = {};
	float vars[3] = {};
	float runc = 1, runs = 1;

	// gather statistics on the points in the subtree using Welford's algorithm
	for (size_t i = 0; i < count; ++i, runc += 1.f, runs = 1.f / runc)
	{
		const float* point = points + indices[i] * stride;

		for (int k = 0; k < 3; ++k)
		{
			float delta = point[k] - mean[k];
			mean[k] += delta * runs;
			vars[k] += delta * (point[k] - mean[k]);
		}
	}

	// split axis is one where the variance is largest
	int axis = (vars[0] >= vars[1] && vars[0] >= vars[2]) ? 0 : (vars[1] >= vars[2] ? 1 : 2);

	float split = mean[axis];
	size_t middle = kdtreePartition(indices, count, points, stride, axis, split);

	// when the partition is degenerate, consolidate the points into a single node; also ensure recursion depth is bounded on pathological inputs
	if (middle == 0 || middle == count || depth >= kMeshletMaxTreeDepth)
		return kdtreeBuildLeaf(offset, nodes, node_count, indices, count);

	// when the partition is unbalanced, consolidate the points into a single small node; large nodes are still split to prevent outlier points from creating very large leaves
	if ((middle <= leaf_size / 2 || middle >= count - leaf_size / 2) && count <= leaf_size * 8)
		return kdtreeBuildLeaf(offset, nodes, node_count, indices, count);

	KDNode& result = nodes[offset];

	result.split = split;
	result.axis = axis;

	// left subtree is right after our node
	size_t next_offset = kdtreeBuild(offset + 1, nodes, node_count, points, stride, indices, middle, leaf_size, depth + 1);

	// distance to the right subtree is represented explicitly
	assert(next_offset - offset > 1);
	result.children = unsigned(next_offset - offset - 1);

	return kdtreeBuild(next_offset, nodes, node_count, points, stride, indices + middle, count - middle, leaf_size, depth + 1);
}

static void kdtreeNearest(KDNode* nodes, unsigned int root, const float* points, size_t stride, const unsigned char* emitted_flags, const float* position, unsigned int& result, float& limit)
{
	const KDNode& node = nodes[root];

	if (node.children == 0)
		return;

	if (node.axis == 3)
	{
		// leaf
		bool inactive = true;

		for (unsigned int i = 0; i < node.children; ++i)
		{
			unsigned int index = nodes[root + i].index;

			if (emitted_flags[index])
				continue;

			inactive = false;

			const float* point = points + index * stride;

			float dx = point[0] - position[0], dy = point[1] - position[1], dz = point[2] - position[2];
			float distance = sqrtf(dx * dx + dy * dy + dz * dz);

			if (distance < limit)
			{
				result = index;
				limit = distance;
			}
		}

		// deactivate leaves that no longer have items to emit
		if (inactive)
			nodes[root].children = 0;
	}
	else
	{
		// branch; we order recursion to process the node that search position is in first
		float delta = position[node.axis] - node.split;
		unsigned int first = (delta <= 0) ? 0 : node.children;
		unsigned int second = first ^ node.children;

		// deactivate branches that no longer have items to emit to accelerate traversal
		// note that we do this *before* recursing which delays deactivation but keeps tail calls
		if ((nodes[root + 1 + first].children | nodes[root + 1 + second].children) == 0)
			nodes[root].children = 0;

		// recursion depth is bounded by tree depth (which is limited by construction)
		kdtreeNearest(nodes, root + 1 + first, points, stride, emitted_flags, position, result, limit);

		// only process the other node if it can have a match based on closest distance so far
		if (fabsf(delta) <= limit)
			kdtreeNearest(nodes, root + 1 + second, points, stride, emitted_flags, position, result, limit);
	}
}

struct BVHBoxT
{
	float min[4];
	float max[4];
};

struct BVHBox
{
	float min[3];
	float max[3];
};

#if defined(SIMD_SSE)
static float boxMerge(BVHBoxT& box, const BVHBox& other)
{
	__m128 min = _mm_loadu_ps(box.min);
	__m128 max = _mm_loadu_ps(box.max);

	// note: over-read is safe because BVHBox array is allocated with padding
	min = _mm_min_ps(min, _mm_loadu_ps(other.min));
	max = _mm_max_ps(max, _mm_loadu_ps(other.max));

	_mm_storeu_ps(box.min, min);
	_mm_storeu_ps(box.max, max);

	__m128 size = _mm_sub_ps(max, min);
	__m128 size_yzx = _mm_shuffle_ps(size, size, _MM_SHUFFLE(0, 0, 2, 1));
	__m128 mul = _mm_mul_ps(size, size_yzx);
	__m128 sum_xy = _mm_add_ss(mul, _mm_shuffle_ps(mul, mul, _MM_SHUFFLE(1, 1, 1, 1)));
	__m128 sum_xyz = _mm_add_ss(sum_xy, _mm_shuffle_ps(mul, mul, _MM_SHUFFLE(2, 2, 2, 2)));

	return _mm_cvtss_f32(sum_xyz);
}
#elif defined(SIMD_NEON)
static float boxMerge(BVHBoxT& box, const BVHBox& other)
{
	float32x4_t min = vld1q_f32(box.min);
	float32x4_t max = vld1q_f32(box.max);

	// note: over-read is safe because BVHBox array is allocated with padding
	min = vminq_f32(min, vld1q_f32(other.min));
	max = vmaxq_f32(max, vld1q_f32(other.max));

	vst1q_f32(box.min, min);
	vst1q_f32(box.max, max);

	float32x4_t size = vsubq_f32(max, min);
	float32x4_t size_yzx = vextq_f32(vextq_f32(size, size, 3), size, 2);
	float32x4_t mul = vmulq_f32(size, size_yzx);
	float sum_xy = vgetq_lane_f32(mul, 0) + vgetq_lane_f32(mul, 1);
	float sum_xyz = sum_xy + vgetq_lane_f32(mul, 2);

	return sum_xyz;
}
#else
static float boxMerge(BVHBoxT& box, const BVHBox& other)
{
	for (int k = 0; k < 3; ++k)
	{
		box.min[k] = other.min[k] < box.min[k] ? other.min[k] : box.min[k];
		box.max[k] = other.max[k] > box.max[k] ? other.max[k] : box.max[k];
	}

	float sx = box.max[0] - box.min[0], sy = box.max[1] - box.min[1], sz = box.max[2] - box.min[2];
	return sx * sy + sy * sz + sz * sx;
}
#endif

inline unsigned int radixFloat(unsigned int v)
{
	// if sign bit is 0, flip sign bit
	// if sign bit is 1, flip everything
	unsigned int mask = (int(v) >> 31) | 0x80000000;
	return v ^ mask;
}

static void computeHistogram(unsigned int (&hist)[1024][3], const float* data, size_t count)
{
	memset(hist, 0, sizeof(hist));

	const unsigned int* bits = reinterpret_cast<const unsigned int*>(data);

	// compute 3 10-bit histograms in parallel (dropping 2 LSB)
	for (size_t i = 0; i < count; ++i)
	{
		unsigned int id = radixFloat(bits[i]);

		hist[(id >> 2) & 1023][0]++;
		hist[(id >> 12) & 1023][1]++;
		hist[(id >> 22) & 1023][2]++;
	}

	unsigned int sum0 = 0, sum1 = 0, sum2 = 0;

	// replace histogram data with prefix histogram sums in-place
	for (int i = 0; i < 1024; ++i)
	{
		unsigned int hx = hist[i][0], hy = hist[i][1], hz = hist[i][2];

		hist[i][0] = sum0;
		hist[i][1] = sum1;
		hist[i][2] = sum2;

		sum0 += hx;
		sum1 += hy;
		sum2 += hz;
	}

	assert(sum0 == count && sum1 == count && sum2 == count);
}

static void radixPass(unsigned int* destination, const unsigned int* source, const float* keys, size_t count, unsigned int (&hist)[1024][3], int pass)
{
	const unsigned int* bits = reinterpret_cast<const unsigned int*>(keys);
	int bitoff = pass * 10 + 2; // drop 2 LSB to be able to use 3 10-bit passes

	for (size_t i = 0; i < count; ++i)
	{
		unsigned int id = (radixFloat(bits[source[i]]) >> bitoff) & 1023;

		destination[hist[id][pass]++] = source[i];
	}
}

static void bvhPrepare(BVHBox* boxes, float* centroids, const unsigned int* indices, size_t face_count, const float* vertex_positions, size_t vertex_count, size_t vertex_stride_float)
{
	(void)vertex_count;

	for (size_t i = 0; i < face_count; ++i)
	{
		unsigned int a = indices[i * 3 + 0], b = indices[i * 3 + 1], c = indices[i * 3 + 2];
		assert(a < vertex_count && b < vertex_count && c < vertex_count);

		const float* va = vertex_positions + vertex_stride_float * a;
		const float* vb = vertex_positions + vertex_stride_float * b;
		const float* vc = vertex_positions + vertex_stride_float * c;

		BVHBox& box = boxes[i];

		for (int k = 0; k < 3; ++k)
		{
			box.min[k] = va[k] < vb[k] ? va[k] : vb[k];
			box.min[k] = vc[k] < box.min[k] ? vc[k] : box.min[k];

			box.max[k] = va[k] > vb[k] ? va[k] : vb[k];
			box.max[k] = vc[k] > box.max[k] ? vc[k] : box.max[k];

			centroids[i + face_count * k] = (box.min[k] + box.max[k]) / 2.f;
		}
	}
}

static size_t bvhCountVertices(const unsigned int* order, size_t count, short* used, const unsigned int* indices, unsigned int* out = NULL)
{
	// count number of unique vertices
	size_t used_vertices = 0;
	for (size_t i = 0; i < count; ++i)
	{
		unsigned int index = order[i];
		unsigned int a = indices[index * 3 + 0], b = indices[index * 3 + 1], c = indices[index * 3 + 2];

		used_vertices += (used[a] < 0) + (used[b] < 0) + (used[c] < 0);
		used[a] = used[b] = used[c] = 1;

		if (out)
			out[i] = unsigned(used_vertices);
	}

	// reset used[] for future invocations
	for (size_t i = 0; i < count; ++i)
	{
		unsigned int index = order[i];
		unsigned int a = indices[index * 3 + 0], b = indices[index * 3 + 1], c = indices[index * 3 + 2];

		used[a] = used[b] = used[c] = -1;
	}

	return used_vertices;
}

static void bvhPackLeaf(unsigned char* boundary, size_t count)
{
	// mark meshlet boundary for future reassembly
	assert(count > 0);

	boundary[0] = 1;
	memset(boundary + 1, 0, count - 1);
}

static void bvhPackTail(unsigned char* boundary, const unsigned int* order, size_t count, short* used, const unsigned int* indices, size_t max_vertices, size_t max_triangles)
{
	for (size_t i = 0; i < count;)
	{
		size_t chunk = i + max_triangles <= count ? max_triangles : count - i;

		if (bvhCountVertices(order + i, chunk, used, indices) <= max_vertices)
		{
			bvhPackLeaf(boundary + i, chunk);
			i += chunk;
			continue;
		}

		// chunk is vertex bound, split it into smaller meshlets
		assert(chunk > max_vertices / 3);

		bvhPackLeaf(boundary + i, max_vertices / 3);
		i += max_vertices / 3;
	}
}

static bool bvhDivisible(size_t count, size_t min, size_t max)
{
	// count is representable as a sum of values in [min..max] if it is in range of [k*min..k*min+k*(max-min)]
	// equivalent to ceil(count / max) <= floor(count / min), but the form below allows using idiv (see nv_cluster_builder)
	// we avoid expensive integer divisions in the common case where min is <= max/2
	return min * 2 <= max ? count >= min : count % min <= (count / min) * (max - min);
}

static void bvhComputeArea(float* areas, const BVHBox* boxes, const unsigned int* order, size_t count)
{
	BVHBoxT accuml = {{FLT_MAX, FLT_MAX, FLT_MAX, 0}, {-FLT_MAX, -FLT_MAX, -FLT_MAX, 0}};
	BVHBoxT accumr = accuml;

	for (size_t i = 0; i < count; ++i)
	{
#ifdef SIMD_SSE
		// prefetch boxes ahead to reduce the stalls from cache misses; the loop is not load-limited so these do not hurt even on smaller inputs
		if (i + 16 < count)
		{
			_mm_prefetch(reinterpret_cast<const char*>(&boxes[order[i + 16]]), _MM_HINT_T0);
			_mm_prefetch(reinterpret_cast<const char*>(&boxes[order[count - 1 - i - 16]]), _MM_HINT_T0);
		}
#endif

		float larea = boxMerge(accuml, boxes[order[i]]);
		float rarea = boxMerge(accumr, boxes[order[count - 1 - i]]);

		areas[i] = larea;
		areas[i + count] = rarea;
	}
}

static size_t bvhPivot(const float* areas, const unsigned int* vertices, size_t count, size_t step, size_t min, size_t max, float fill, size_t maxfill, float* out_cost)
{
	bool aligned = count >= min * 2 && bvhDivisible(count, min, max);
	size_t end = aligned ? count - min : count - 1;

	float rmaxfill = 1.f / float(int(maxfill));

	// find best split that minimizes SAH
	size_t bestsplit = 0;
	float bestcost = FLT_MAX;

	for (size_t i = min - 1; i < end; i += step)
	{
		size_t lsplit = i + 1, rsplit = count - (i + 1);

		if (!bvhDivisible(lsplit, min, max))
			continue;
		if (aligned && !bvhDivisible(rsplit, min, max))
			continue;

		// areas[x] = inclusive surface area of boxes[0..x]
		// areas[count-1-x] = inclusive surface area of boxes[x..count-1]
		float larea = areas[i], rarea = areas[(count - 1 - (i + 1)) + count];
		float cost = larea * float(int(lsplit)) + rarea * float(int(rsplit));

		if (cost > bestcost)
			continue;

		// use vertex fill when splitting vertex limited clusters; note that we use the same (left->right) vertex count
		// using bidirectional vertex counts is a little more expensive to compute and produces slightly worse results in practice
		size_t lfill = vertices ? vertices[i] : lsplit;
		size_t rfill = vertices ? vertices[i] : rsplit;

		// fill cost; use floating point math to round up to maxfill to avoid expensive integer modulo
		int lrest = int(float(int(lfill + maxfill - 1)) * rmaxfill) * int(maxfill) - int(lfill);
		int rrest = int(float(int(rfill + maxfill - 1)) * rmaxfill) * int(maxfill) - int(rfill);

		cost += fill * (float(lrest) * larea + float(rrest) * rarea);

		if (cost < bestcost)
		{
			bestcost = cost;
			bestsplit = i + 1;
		}
	}

	*out_cost = bestcost;
	return bestsplit;
}

static void bvhPartition(unsigned int* target, const unsigned int* order, const unsigned char* sides, size_t split, size_t count)
{
	size_t l = 0, r = split;

	for (size_t i = 0; i < count; ++i)
	{
		unsigned char side = sides[order[i]];
		target[side ? r : l] = order[i];
		l += 1;
		l -= side;
		r += side;
	}

	assert(l == split && r == count);
}

static void bvhSplit(const BVHBox* boxes, unsigned int* orderx, unsigned int* ordery, unsigned int* orderz, unsigned char* boundary, size_t count, int depth, void* scratch, short* used, const unsigned int* indices, size_t max_vertices, size_t min_triangles, size_t max_triangles, float fill_weight)
{
	if (count <= max_triangles && bvhCountVertices(orderx, count, used, indices) <= max_vertices)
		return bvhPackLeaf(boundary, count);

	unsigned int* axes[3] = {orderx, ordery, orderz};

	// we can use step=1 unconditionally but to reduce the cost for min=max case we use step=max
	size_t step = min_triangles == max_triangles && count > max_triangles ? max_triangles : 1;

	// if we could not pack the meshlet, we must be vertex bound
	size_t mint = count <= max_triangles && max_vertices / 3 < min_triangles ? max_vertices / 3 : min_triangles;
	size_t maxfill = count <= max_triangles ? max_vertices : max_triangles;

	// find best split that minimizes SAH
	int bestk = -1;
	size_t bestsplit = 0;
	float bestcost = FLT_MAX;

	for (int k = 0; k < 3; ++k)
	{
		float* areas = static_cast<float*>(scratch);
		unsigned int* vertices = NULL;

		bvhComputeArea(areas, boxes, axes[k], count);

		if (count <= max_triangles)
		{
			// for vertex bound clusters, count number of unique vertices for each split
			vertices = reinterpret_cast<unsigned int*>(areas + 2 * count);
			bvhCountVertices(axes[k], count, used, indices, vertices);
		}

		float axiscost = FLT_MAX;
		size_t axissplit = bvhPivot(areas, vertices, count, step, mint, max_triangles, fill_weight, maxfill, &axiscost);

		if (axissplit && axiscost < bestcost)
		{
			bestk = k;
			bestcost = axiscost;
			bestsplit = axissplit;
		}
	}

	// this may happen if SAH costs along the admissible splits are NaN, or due to imbalanced splits on pathological inputs
	if (bestk < 0 || depth >= kMeshletMaxTreeDepth)
		return bvhPackTail(boundary, orderx, count, used, indices, max_vertices, max_triangles);

	// mark sides of split for partitioning
	unsigned char* sides = static_cast<unsigned char*>(scratch) + count * sizeof(unsigned int);

	for (size_t i = 0; i < bestsplit; ++i)
		sides[axes[bestk][i]] = 0;

	for (size_t i = bestsplit; i < count; ++i)
		sides[axes[bestk][i]] = 1;

	// partition all axes into two sides, maintaining order
	unsigned int* temp = static_cast<unsigned int*>(scratch);

	for (int k = 0; k < 3; ++k)
	{
		if (k == bestk)
			continue;

		unsigned int* axis = axes[k];
		memcpy(temp, axis, sizeof(unsigned int) * count);
		bvhPartition(axis, temp, sides, bestsplit, count);
	}

	// recursion depth is bounded due to max depth check above
	bvhSplit(boxes, orderx, ordery, orderz, boundary, bestsplit, depth + 1, scratch, used, indices, max_vertices, min_triangles, max_triangles, fill_weight);
	bvhSplit(boxes, orderx + bestsplit, ordery + bestsplit, orderz + bestsplit, boundary + bestsplit, count - bestsplit, depth + 1, scratch, used, indices, max_vertices, min_triangles, max_triangles, fill_weight);
}

} // namespace nanite_meshoptimizer_clusterizer

size_t nanite_meshopt_buildMeshletsBound(size_t index_count, size_t max_vertices, size_t max_triangles)
{
	using namespace nanite_meshoptimizer_clusterizer;

	assert(index_count % 3 == 0);
	assert(max_vertices >= 3 && max_vertices <= 256);
	assert(max_triangles >= 1 && max_triangles <= 512);

	// meshlet construction is limited by max vertices and max triangles per meshlet
	// the worst case is that the input is an unindexed stream since this equally stresses both limits
	// note that we assume that in the worst case, we leave 2 vertices unpacked in each meshlet - if we have space for 3 we can pack any triangle
	size_t max_vertices_conservative = max_vertices - 2;
	size_t meshlet_limit_vertices = (index_count + max_vertices_conservative - 1) / max_vertices_conservative;
	size_t meshlet_limit_triangles = (index_count / 3 + max_triangles - 1) / max_triangles;

	return meshlet_limit_vertices > meshlet_limit_triangles ? meshlet_limit_vertices : meshlet_limit_triangles;
}

size_t nanite_meshopt_buildMeshletsFlex(nanite_meshopt_Meshlet* meshlets, unsigned int* meshlet_vertices, unsigned char* meshlet_triangles, const unsigned int* indices, size_t index_count, const float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride, size_t max_vertices, size_t min_triangles, size_t max_triangles, float cone_weight, float split_factor)
{
	using namespace nanite_meshoptimizer_clusterizer;

	assert(index_count % 3 == 0);
	assert(vertex_positions_stride >= 12 && vertex_positions_stride <= 256);
	assert(vertex_positions_stride % sizeof(float) == 0);

	assert(max_vertices >= 3 && max_vertices <= 256);
	assert(min_triangles >= 1 && min_triangles <= max_triangles && max_triangles <= 512);

	assert(cone_weight >= 0 && cone_weight <= 1);
	assert(split_factor >= 0);

	if (index_count == 0)
		return 0;

	nanite_meshopt_Allocator allocator;

	TriangleAdjacency2 adjacency = {};
	if (vertex_count > index_count && index_count < (1u << 31))
		buildTriangleAdjacencySparse(adjacency, indices, index_count, vertex_count, allocator);
	else
		buildTriangleAdjacency(adjacency, indices, index_count, vertex_count, allocator);

	// live triangle counts; note, we alias adjacency.counts as we remove triangles after emitting them so the counts always match
	unsigned int* live_triangles = adjacency.counts;

	size_t face_count = index_count / 3;

	unsigned char* emitted_flags = allocator.allocate<unsigned char>(face_count);
	memset(emitted_flags, 0, face_count);

	// for each triangle, precompute centroid & normal to use for scoring
	Cone* triangles = allocator.allocate<Cone>(face_count);
	float mesh_area = computeTriangleCones(triangles, indices, index_count, vertex_positions, vertex_count, vertex_positions_stride);

	// assuming each meshlet is a square patch, expected radius is sqrt(expected area)
	float triangle_area_avg = face_count == 0 ? 0.f : mesh_area / float(face_count) * 0.5f;
	float meshlet_expected_radius = sqrtf(triangle_area_avg * max_triangles) * 0.5f;

	// build a kd-tree for nearest neighbor lookup
	unsigned int* kdindices = allocator.allocate<unsigned int>(face_count);
	for (size_t i = 0; i < face_count; ++i)
		kdindices[i] = unsigned(i);

	KDNode* nodes = allocator.allocate<KDNode>(face_count * 2);
	kdtreeBuild(0, nodes, face_count * 2, &triangles[0].px, sizeof(Cone) / sizeof(float), kdindices, face_count, /* leaf_size= */ 8, 0);

	// find a specific corner of the mesh to use as a starting point for meshlet flow
	float cornerx = FLT_MAX, cornery = FLT_MAX, cornerz = FLT_MAX;

	for (size_t i = 0; i < face_count; ++i)
	{
		const Cone& tri = triangles[i];

		cornerx = cornerx > tri.px ? tri.px : cornerx;
		cornery = cornery > tri.py ? tri.py : cornery;
		cornerz = cornerz > tri.pz ? tri.pz : cornerz;
	}

	// index of the vertex in the meshlet, -1 if the vertex isn't used
	short* used = allocator.allocate<short>(vertex_count);
	clearUsed(used, vertex_count, indices, index_count);

	// initial seed triangle is the one closest to the corner
	unsigned int initial_seed = ~0u;
	float initial_score = FLT_MAX;

	for (size_t i = 0; i < face_count; ++i)
	{
		const Cone& tri = triangles[i];

		float dx = tri.px - cornerx, dy = tri.py - cornery, dz = tri.pz - cornerz;
		float score = sqrtf(dx * dx + dy * dy + dz * dz);

		if (initial_seed == ~0u || score < initial_score)
		{
			initial_seed = unsigned(i);
			initial_score = score;
		}
	}

	// seed triangles to continue meshlet flow
	unsigned int seeds[kMeshletMaxSeeds] = {};
	size_t seed_count = 0;

	nanite_meshopt_Meshlet meshlet = {};
	size_t meshlet_offset = 0;

	Cone meshlet_cone_acc = {};

	for (;;)
	{
		Cone meshlet_cone = getMeshletCone(meshlet_cone_acc, meshlet.triangle_count);

		unsigned int best_triangle = ~0u;

		// for the first triangle, we don't have a meshlet cone yet, so we use the initial seed
		// to continue the meshlet, we select an adjacent triangle based on connectivity and spatial scoring
		if (meshlet_offset == 0 && meshlet.triangle_count == 0)
			best_triangle = initial_seed;
		else
			best_triangle = getNeighborTriangle(meshlet, meshlet_cone, meshlet_vertices, indices, adjacency, triangles, live_triangles, used, meshlet_expected_radius, cone_weight);

		bool split = false;

		// when we run out of adjacent triangles we need to switch to spatial search; we currently just pick the closest triangle irrespective of connectivity
		if (best_triangle == ~0u)
		{
			float position[3] = {meshlet_cone.px, meshlet_cone.py, meshlet_cone.pz};
			unsigned int index = ~0u;
			float distance = FLT_MAX;

			kdtreeNearest(nodes, 0, &triangles[0].px, sizeof(Cone) / sizeof(float), emitted_flags, position, index, distance);

			best_triangle = index;
			split = meshlet.triangle_count >= min_triangles && split_factor > 0 && distance > meshlet_expected_radius * split_factor;
		}

		if (best_triangle == ~0u)
			break;

		int best_extra = (used[indices[best_triangle * 3 + 0]] < 0) + (used[indices[best_triangle * 3 + 1]] < 0) + (used[indices[best_triangle * 3 + 2]] < 0);

		// if the best triangle doesn't fit into current meshlet, we re-select using seeds to maintain global flow
		if (split || (meshlet.vertex_count + best_extra > max_vertices || meshlet.triangle_count >= max_triangles))
		{
			seed_count = pruneSeedTriangles(seeds, seed_count, emitted_flags);
			seed_count = (seed_count + kMeshletAddSeeds <= kMeshletMaxSeeds) ? seed_count : kMeshletMaxSeeds - kMeshletAddSeeds;
			seed_count += appendSeedTriangles(seeds + seed_count, meshlet, meshlet_vertices, indices, adjacency, triangles, live_triangles, cornerx, cornery, cornerz);

			unsigned int best_seed = selectSeedTriangle(seeds, seed_count, indices, triangles, live_triangles, cornerx, cornery, cornerz);

			// we may not find a valid seed triangle if the mesh is disconnected as seeds are based on adjacency
			best_triangle = best_seed != ~0u ? best_seed : best_triangle;
		}

		unsigned int a = indices[best_triangle * 3 + 0], b = indices[best_triangle * 3 + 1], c = indices[best_triangle * 3 + 2];
		assert(a < vertex_count && b < vertex_count && c < vertex_count);

		// add meshlet to the output; when the current meshlet is full we reset the accumulated bounds
		if (appendMeshlet(meshlet, a, b, c, used, meshlets, meshlet_vertices, meshlet_triangles, meshlet_offset, max_vertices, max_triangles, split))
		{
			meshlet_offset++;
			memset(&meshlet_cone_acc, 0, sizeof(meshlet_cone_acc));
		}

		// remove emitted triangle from adjacency data
		// this makes sure that we spend less time traversing these lists on subsequent iterations
		// live triangle counts are updated as a byproduct of these adjustments
		for (size_t k = 0; k < 3; ++k)
		{
			unsigned int index = indices[best_triangle * 3 + k];

			unsigned int* neighbors = &adjacency.data[0] + adjacency.offsets[index];
			size_t neighbors_size = adjacency.counts[index];

			for (size_t i = 0; i < neighbors_size; ++i)
			{
				unsigned int tri = neighbors[i];

				if (tri == best_triangle)
				{
					neighbors[i] = neighbors[neighbors_size - 1];
					adjacency.counts[index]--;
					break;
				}
			}
		}

		// update aggregated meshlet cone data for scoring subsequent triangles
		meshlet_cone_acc.px += triangles[best_triangle].px;
		meshlet_cone_acc.py += triangles[best_triangle].py;
		meshlet_cone_acc.pz += triangles[best_triangle].pz;
		meshlet_cone_acc.nx += triangles[best_triangle].nx;
		meshlet_cone_acc.ny += triangles[best_triangle].ny;
		meshlet_cone_acc.nz += triangles[best_triangle].nz;

		assert(!emitted_flags[best_triangle]);
		emitted_flags[best_triangle] = 1;
	}

	if (meshlet.triangle_count)
		meshlets[meshlet_offset++] = meshlet;

	assert(meshlet_offset <= nanite_meshopt_buildMeshletsBound(index_count, max_vertices, min_triangles));
	assert(meshlet.triangle_offset + meshlet.triangle_count * 3 <= index_count && meshlet.vertex_offset + meshlet.vertex_count <= index_count);
	return meshlet_offset;
}

size_t nanite_meshopt_buildMeshlets(nanite_meshopt_Meshlet* meshlets, unsigned int* meshlet_vertices, unsigned char* meshlet_triangles, const unsigned int* indices, size_t index_count, const float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride, size_t max_vertices, size_t max_triangles, float cone_weight)
{
	return nanite_meshopt_buildMeshletsFlex(meshlets, meshlet_vertices, meshlet_triangles, indices, index_count, vertex_positions, vertex_count, vertex_positions_stride, max_vertices, max_triangles, max_triangles, cone_weight, 0.0f);
}

size_t nanite_meshopt_buildMeshletsScan(nanite_meshopt_Meshlet* meshlets, unsigned int* meshlet_vertices, unsigned char* meshlet_triangles, const unsigned int* indices, size_t index_count, size_t vertex_count, size_t max_vertices, size_t max_triangles)
{
	using namespace nanite_meshoptimizer_clusterizer;

	assert(index_count % 3 == 0);

	assert(max_vertices >= 3 && max_vertices <= 256);
	assert(max_triangles >= 1 && max_triangles <= 512);

	nanite_meshopt_Allocator allocator;

	// index of the vertex in the meshlet, -1 if the vertex isn't used
	short* used = allocator.allocate<short>(vertex_count);
	clearUsed(used, vertex_count, indices, index_count);

	nanite_meshopt_Meshlet meshlet = {};
	size_t meshlet_offset = 0;

	for (size_t i = 0; i < index_count; i += 3)
	{
		unsigned int a = indices[i + 0], b = indices[i + 1], c = indices[i + 2];
		assert(a < vertex_count && b < vertex_count && c < vertex_count);

		// appends triangle to the meshlet and writes previous meshlet to the output if full
		meshlet_offset += appendMeshlet(meshlet, a, b, c, used, meshlets, meshlet_vertices, meshlet_triangles, meshlet_offset, max_vertices, max_triangles);
	}

	if (meshlet.triangle_count)
		meshlets[meshlet_offset++] = meshlet;

	assert(meshlet_offset <= nanite_meshopt_buildMeshletsBound(index_count, max_vertices, max_triangles));
	assert(meshlet.triangle_offset + meshlet.triangle_count * 3 <= index_count && meshlet.vertex_offset + meshlet.vertex_count <= index_count);
	return meshlet_offset;
}

size_t nanite_meshopt_buildMeshletsSpatial(struct nanite_meshopt_Meshlet* meshlets, unsigned int* meshlet_vertices, unsigned char* meshlet_triangles, const unsigned int* indices, size_t index_count, const float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride, size_t max_vertices, size_t min_triangles, size_t max_triangles, float fill_weight)
{
	using namespace nanite_meshoptimizer_clusterizer;

	assert(index_count % 3 == 0);
	assert(vertex_positions_stride >= 12 && vertex_positions_stride <= 256);
	assert(vertex_positions_stride % sizeof(float) == 0);

	assert(max_vertices >= 3 && max_vertices <= 256);
	assert(min_triangles >= 1 && min_triangles <= max_triangles && max_triangles <= 512);

	assert(fill_weight >= 0);

	if (index_count == 0)
		return 0;

	size_t face_count = index_count / 3;
	size_t vertex_stride_float = vertex_positions_stride / sizeof(float);

	nanite_meshopt_Allocator allocator;

	// 3 floats plus 1 uint for sorting, or
	// 2 floats plus 1 uint for pivoting, or
	// 1 uint plus 1 byte for partitioning
	float* scratch = allocator.allocate<float>(face_count * 4);

	// compute bounding boxes and centroids for sorting
	BVHBox* boxes = allocator.allocate<BVHBox>(face_count + 1); // padding for SIMD
	bvhPrepare(boxes, scratch, indices, face_count, vertex_positions, vertex_count, vertex_stride_float);
	memset(boxes + face_count, 0, sizeof(BVHBox));

	unsigned int* axes = allocator.allocate<unsigned int>(face_count * 3);
	unsigned int* temp = reinterpret_cast<unsigned int*>(scratch) + face_count * 3;

	for (int k = 0; k < 3; ++k)
	{
		unsigned int* order = axes + k * face_count;
		const float* keys = scratch + k * face_count;

		unsigned int hist[1024][3];
		computeHistogram(hist, keys, face_count);

		// 3-pass radix sort computes the resulting order into axes
		for (size_t i = 0; i < face_count; ++i)
			temp[i] = unsigned(i);

		radixPass(order, temp, keys, face_count, hist, 0);
		radixPass(temp, order, keys, face_count, hist, 1);
		radixPass(order, temp, keys, face_count, hist, 2);
	}

	// index of the vertex in the meshlet, -1 if the vertex isn't used
	short* used = allocator.allocate<short>(vertex_count);
	clearUsed(used, vertex_count, indices, index_count);

	unsigned char* boundary = allocator.allocate<unsigned char>(face_count);

	bvhSplit(boxes, &axes[0], &axes[face_count], &axes[face_count * 2], boundary, face_count, 0, scratch, used, indices, max_vertices, min_triangles, max_triangles, fill_weight);

	// compute the desired number of meshlets; note that on some meshes with a lot of vertex bound clusters this might go over the bound
	size_t meshlet_count = 0;
	for (size_t i = 0; i < face_count; ++i)
	{
		assert(boundary[i] <= 1);
		meshlet_count += boundary[i];
	}

	size_t meshlet_bound = nanite_meshopt_buildMeshletsBound(index_count, max_vertices, min_triangles);

	// pack triangles into meshlets according to the order and boundaries marked by bvhSplit
	nanite_meshopt_Meshlet meshlet = {};
	size_t meshlet_offset = 0;
	size_t meshlet_pending = meshlet_count;

	for (size_t i = 0; i < face_count; ++i)
	{
		assert(boundary[i] <= 1);
		bool split = i > 0 && boundary[i] == 1;

		// while we are over the limit, we ignore boundary[] data and disable splits until we free up enough space
		if (split && meshlet_count > meshlet_bound && meshlet_offset + meshlet_pending >= meshlet_bound)
			split = false;

		unsigned int index = axes[i];
		assert(index < face_count);

		unsigned int a = indices[index * 3 + 0], b = indices[index * 3 + 1], c = indices[index * 3 + 2];

		// appends triangle to the meshlet and writes previous meshlet to the output if full
		meshlet_offset += appendMeshlet(meshlet, a, b, c, used, meshlets, meshlet_vertices, meshlet_triangles, meshlet_offset, max_vertices, max_triangles, split);
		meshlet_pending -= boundary[i];
	}

	if (meshlet.triangle_count)
		meshlets[meshlet_offset++] = meshlet;

	assert(meshlet_offset <= meshlet_bound);
	assert(meshlet.triangle_offset + meshlet.triangle_count * 3 <= index_count && meshlet.vertex_offset + meshlet.vertex_count <= index_count);
	return meshlet_offset;
}

#undef SIMD_SSE
#undef SIMD_NEON
#pragma pop_macro("SIMD_NEON")
#pragma pop_macro("SIMD_SSE")

// This file is part of meshoptimizer library; see meshoptimizer.h for version/license details

#include <assert.h>
#include <string.h>

// This work is based on:
// Matthias Teschner, Bruno Heidelberger, Matthias Mueller, Danat Pomeranets, Markus Gross. Optimized Spatial Hashing for Collision Detection of Deformable Objects. 2003
// John McDonald, Mark Kilgard. Crack-Free Point-Normal Triangles using Adjacent Edge Normals. 2010
// John Hable. Variable Rate Shading with Visibility Buffer Rendering. 2024
namespace nanite_meshoptimizer_indexgenerator
{

static unsigned int hashUpdate(unsigned int h, const unsigned char* key, size_t len)
{
	// MurmurHash2
	const unsigned int m = 0x5bd1e995;
	const int r = 24;

	while (len >= 4)
	{
		unsigned int k;
		memcpy(&k, key, sizeof(k));

		k *= m;
		k ^= k >> r;
		k *= m;

		h *= m;
		h ^= k;

		key += 4;
		len -= 4;
	}

	if (len > 0)
	{
		h ^= key[0] | (key[len / 2] << 8) | (key[len - 1] << 16);
		h *= m;
		h ^= h >> r;
	}

	return h;
}

struct VertexHasher
{
	const unsigned char* vertices;
	size_t vertex_size;
	size_t vertex_stride;

	size_t hash(unsigned int index) const
	{
		return hashUpdate(0, vertices + index * vertex_stride, vertex_size);
	}

	bool equal(unsigned int lhs, unsigned int rhs) const
	{
		return memcmp(vertices + lhs * vertex_stride, vertices + rhs * vertex_stride, vertex_size) == 0;
	}
};

struct VertexStreamHasher
{
	const nanite_meshopt_Stream* streams;
	size_t stream_count;

	size_t hash(unsigned int index) const
	{
		unsigned int h = 0;

		for (size_t i = 0; i < stream_count; ++i)
		{
			const nanite_meshopt_Stream& s = streams[i];
			const unsigned char* data = static_cast<const unsigned char*>(s.data);

			h = hashUpdate(h, data + index * s.stride, s.size);
		}

		return h;
	}

	bool equal(unsigned int lhs, unsigned int rhs) const
	{
		for (size_t i = 0; i < stream_count; ++i)
		{
			const nanite_meshopt_Stream& s = streams[i];
			const unsigned char* data = static_cast<const unsigned char*>(s.data);

			if (memcmp(data + lhs * s.stride, data + rhs * s.stride, s.size) != 0)
				return false;
		}

		return true;
	}
};

struct VertexCustomHasher
{
	const float* vertex_positions;
	size_t vertex_stride_float;

	int (*callback)(void*, unsigned int, unsigned int);
	void* context;

	size_t hash(unsigned int index) const
	{
		const unsigned int* key = reinterpret_cast<const unsigned int*>(vertex_positions + index * vertex_stride_float);

		unsigned int x = key[0], y = key[1], z = key[2];

		// replace negative zero with zero
		x = (x == 0x80000000) ? 0 : x;
		y = (y == 0x80000000) ? 0 : y;
		z = (z == 0x80000000) ? 0 : z;

		// scramble bits to make sure that integer coordinates have entropy in lower bits
		x ^= x >> 17;
		y ^= y >> 17;
		z ^= z >> 17;

		// Optimized Spatial Hashing for Collision Detection of Deformable Objects
		return (x * 73856093) ^ (y * 19349663) ^ (z * 83492791);
	}

	bool equal(unsigned int lhs, unsigned int rhs) const
	{
		const float* lp = vertex_positions + lhs * vertex_stride_float;
		const float* rp = vertex_positions + rhs * vertex_stride_float;

		if (lp[0] != rp[0] || lp[1] != rp[1] || lp[2] != rp[2])
			return false;

		return callback ? callback(context, lhs, rhs) : true;
	}
};

struct TriangleKey
{
	unsigned int a, b, c;

	bool operator==(const TriangleKey& other) const
	{
		return a == other.a && b == other.b && c == other.c;
	}
};

struct TriangleKeyHasher
{
	size_t hash(const TriangleKey& k) const
	{
		// Optimized Spatial Hashing for Collision Detection of Deformable Objects
		return (k.a * 73856093) ^ (k.b * 19349663) ^ (k.c * 83492791);
	}

	bool equal(const TriangleKey& lhs, const TriangleKey& rhs) const
	{
		return lhs == rhs;
	}
};

struct EdgeHasher
{
	const unsigned int* remap;

	size_t hash(unsigned long long edge) const
	{
		unsigned int e0 = unsigned(edge >> 32);
		unsigned int e1 = unsigned(edge);

		unsigned int h1 = remap[e0];
		unsigned int h2 = remap[e1];

		const unsigned int m = 0x5bd1e995;

		// MurmurHash64B finalizer
		h1 ^= h2 >> 18;
		h1 *= m;
		h2 ^= h1 >> 22;
		h2 *= m;
		h1 ^= h2 >> 17;
		h1 *= m;
		h2 ^= h1 >> 19;
		h2 *= m;

		return h2;
	}

	bool equal(unsigned long long lhs, unsigned long long rhs) const
	{
		unsigned int l0 = unsigned(lhs >> 32);
		unsigned int l1 = unsigned(lhs);

		unsigned int r0 = unsigned(rhs >> 32);
		unsigned int r1 = unsigned(rhs);

		return remap[l0] == remap[r0] && remap[l1] == remap[r1];
	}
};

static size_t hashBuckets(size_t count)
{
	size_t buckets = 1;
	while (buckets < count + count / 4)
		buckets *= 2;

	return buckets;
}

template <typename T, typename Hash>
static T* hashLookup(T* table, size_t buckets, const Hash& hash, const T& key, const T& empty)
{
	assert(buckets > 0);
	assert((buckets & (buckets - 1)) == 0);

	size_t hashmod = buckets - 1;
	size_t bucket = hash.hash(key) & hashmod;

	for (size_t probe = 0; probe <= hashmod; ++probe)
	{
		T& item = table[bucket];

		if (item == empty)
			return &item;

		if (hash.equal(item, key))
			return &item;

		// hash collision, quadratic probing
		bucket = (bucket + probe + 1) & hashmod;
	}

	assert(false && "Hash table is full"); // unreachable
	return NULL;
}

static void buildPositionRemap(unsigned int* remap, const float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride, nanite_meshopt_Allocator& allocator)
{
	VertexHasher vertex_hasher = {reinterpret_cast<const unsigned char*>(vertex_positions), 3 * sizeof(float), vertex_positions_stride};

	size_t vertex_table_size = hashBuckets(vertex_count);
	unsigned int* vertex_table = allocator.allocate<unsigned int>(vertex_table_size);
	memset(vertex_table, -1, vertex_table_size * sizeof(unsigned int));

	for (size_t i = 0; i < vertex_count; ++i)
	{
		unsigned int index = unsigned(i);
		unsigned int* entry = hashLookup(vertex_table, vertex_table_size, vertex_hasher, index, ~0u);

		if (*entry == ~0u)
			*entry = index;

		remap[index] = *entry;
	}

	allocator.deallocate(vertex_table);
}

template <typename Hash>
static size_t generateVertexRemap(unsigned int* remap, const unsigned int* indices, size_t index_count, size_t vertex_count, const Hash& hash, nanite_meshopt_Allocator& allocator)
{
	memset(remap, -1, vertex_count * sizeof(unsigned int));

	size_t table_size = hashBuckets(vertex_count);
	unsigned int* table = allocator.allocate<unsigned int>(table_size);
	memset(table, -1, table_size * sizeof(unsigned int));

	unsigned int next_vertex = 0;

	for (size_t i = 0; i < index_count; ++i)
	{
		unsigned int index = indices ? indices[i] : unsigned(i);
		assert(index < vertex_count);

		if (remap[index] != ~0u)
			continue;

		unsigned int* entry = hashLookup(table, table_size, hash, index, ~0u);

		if (*entry == ~0u)
		{
			*entry = index;
			remap[index] = next_vertex++;
		}
		else
		{
			assert(remap[*entry] != ~0u);
			remap[index] = remap[*entry];
		}
	}

	assert(next_vertex <= vertex_count);
	return next_vertex;
}

template <size_t BlockSize>
static void remapVertices(void* destination, const void* vertices, size_t vertex_count, size_t vertex_size, const unsigned int* remap)
{
	size_t block_size = BlockSize == 0 ? vertex_size : BlockSize;
	assert(block_size == vertex_size);

	for (size_t i = 0; i < vertex_count; ++i)
		if (remap[i] != ~0u)
		{
			assert(remap[i] < vertex_count);
			memcpy(static_cast<unsigned char*>(destination) + remap[i] * block_size, static_cast<const unsigned char*>(vertices) + i * block_size, block_size);
		}
}

template <typename Hash>
static void generateShadowBuffer(unsigned int* destination, const unsigned int* indices, size_t index_count, size_t vertex_count, const Hash& hash, nanite_meshopt_Allocator& allocator)
{
	unsigned int* remap = allocator.allocate<unsigned int>(vertex_count);
	memset(remap, -1, vertex_count * sizeof(unsigned int));

	size_t table_size = hashBuckets(vertex_count);
	unsigned int* table = allocator.allocate<unsigned int>(table_size);
	memset(table, -1, table_size * sizeof(unsigned int));

	for (size_t i = 0; i < index_count; ++i)
	{
		unsigned int index = indices[i];
		assert(index < vertex_count);

		if (remap[index] == ~0u)
		{
			unsigned int* entry = hashLookup(table, table_size, hash, index, ~0u);

			if (*entry == ~0u)
				*entry = index;

			remap[index] = *entry;
		}

		destination[i] = remap[index];
	}
}

static size_t filterIndexBuffer(unsigned int* destination, const unsigned int* indices, size_t index_count, const unsigned int* remap, size_t vertex_count, nanite_meshopt_Allocator& allocator)
{
	(void)vertex_count;

	TriangleKeyHasher hasher = {};
	TriangleKey empty = {~0u, ~0u, ~0u};

	size_t face_count = index_count / 3;
	size_t table_size = hashBuckets(face_count);
	TriangleKey* table = allocator.allocate<TriangleKey>(table_size);
	memset(table, -1, table_size * sizeof(TriangleKey));

	size_t write = 0;

	for (size_t i = 0; i < face_count; ++i)
	{
		unsigned int a = indices[i * 3 + 0], b = indices[i * 3 + 1], c = indices[i * 3 + 2];
		assert(a < vertex_count && b < vertex_count && c < vertex_count);

		unsigned int ra = remap[a], rb = remap[b], rc = remap[c];

		// degenerate triangle
		if (ra == rb || ra == rc || rb == rc)
			continue;

		// canonicalize triangle wrt winding preserving rotation
		if (rb < ra && rb < rc)
		{
			// abc -> bca
			unsigned int t = ra;
			ra = rb, rb = rc, rc = t;
		}
		else if (rc < ra && rc < rb)
		{
			// abc -> cab
			unsigned int t = rc;
			rc = rb, rb = ra, ra = t;
		}

		TriangleKey key = {ra, rb, rc};
		TriangleKey* entry = hashLookup(table, table_size, hasher, key, empty);

		// duplicate triangle
		if (entry->a != ~0u)
			continue;

		*entry = key;

		destination[write + 0] = a;
		destination[write + 1] = b;
		destination[write + 2] = c;
		write += 3;
	}

	return write;
}

} // namespace nanite_meshoptimizer_indexgenerator

size_t nanite_meshopt_generateVertexRemap(unsigned int* destination, const unsigned int* indices, size_t index_count, const void* vertices, size_t vertex_count, size_t vertex_size)
{
	using namespace nanite_meshoptimizer_indexgenerator;

	assert(indices || index_count == vertex_count);
	assert(vertex_size > 0 && vertex_size <= 256);

	nanite_meshopt_Allocator allocator;
	VertexHasher hasher = {static_cast<const unsigned char*>(vertices), vertex_size, vertex_size};

	return generateVertexRemap(destination, indices, index_count, vertex_count, hasher, allocator);
}

size_t nanite_meshopt_generateVertexRemapMulti(unsigned int* destination, const unsigned int* indices, size_t index_count, size_t vertex_count, const struct nanite_meshopt_Stream* streams, size_t stream_count)
{
	using namespace nanite_meshoptimizer_indexgenerator;

	assert(indices || index_count == vertex_count);
	assert(stream_count > 0 && stream_count <= 16);

	for (size_t i = 0; i < stream_count; ++i)
	{
		assert(streams[i].size > 0 && streams[i].size <= 256);
		assert(streams[i].size <= streams[i].stride);
	}

	nanite_meshopt_Allocator allocator;
	VertexStreamHasher hasher = {streams, stream_count};

	return generateVertexRemap(destination, indices, index_count, vertex_count, hasher, allocator);
}

size_t nanite_meshopt_generateVertexRemapCustom(unsigned int* destination, const unsigned int* indices, size_t index_count, const float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride, int (*callback)(void*, unsigned int, unsigned int), void* context)
{
	using namespace nanite_meshoptimizer_indexgenerator;

	assert(indices || index_count == vertex_count);
	assert(vertex_positions_stride >= 12 && vertex_positions_stride <= 256);
	assert(vertex_positions_stride % sizeof(float) == 0);

	nanite_meshopt_Allocator allocator;
	VertexCustomHasher hasher = {vertex_positions, vertex_positions_stride / sizeof(float), callback, context};

	return generateVertexRemap(destination, indices, index_count, vertex_count, hasher, allocator);
}

void nanite_meshopt_remapVertexBuffer(void* destination, const void* vertices, size_t vertex_count, size_t vertex_size, const unsigned int* remap)
{
	using namespace nanite_meshoptimizer_indexgenerator;

	assert(vertex_size > 0 && vertex_size <= 256);

	nanite_meshopt_Allocator allocator;

	// support in-place remap
	if (destination == vertices)
	{
		unsigned char* vertices_copy = allocator.allocate<unsigned char>(vertex_count * vertex_size);
		memcpy(vertices_copy, vertices, vertex_count * vertex_size);
		vertices = vertices_copy;
	}

	// specialize the loop for common vertex sizes to ensure memcpy is compiled as an inlined intrinsic
	switch (vertex_size)
	{
	case 4:
		return remapVertices<4>(destination, vertices, vertex_count, vertex_size, remap);

	case 8:
		return remapVertices<8>(destination, vertices, vertex_count, vertex_size, remap);

	case 12:
		return remapVertices<12>(destination, vertices, vertex_count, vertex_size, remap);

	case 16:
		return remapVertices<16>(destination, vertices, vertex_count, vertex_size, remap);

	default:
		return remapVertices<0>(destination, vertices, vertex_count, vertex_size, remap);
	}
}

void nanite_meshopt_remapIndexBuffer(unsigned int* destination, const unsigned int* indices, size_t index_count, const unsigned int* remap)
{
	for (size_t i = 0; i < index_count; ++i)
	{
		unsigned int index = indices ? indices[i] : unsigned(i);
		assert(remap[index] != ~0u);

		destination[i] = remap[index];
	}
}

size_t nanite_meshopt_filterIndexBuffer(unsigned int* destination, const unsigned int* indices, size_t index_count, const void* vertices, size_t vertex_count, size_t vertex_size, size_t vertex_stride)
{
	using namespace nanite_meshoptimizer_indexgenerator;

	assert(index_count % 3 == 0);
	assert(vertex_size > 0 && vertex_size <= 256);
	assert(vertex_size <= vertex_stride);

	nanite_meshopt_Allocator allocator;
	VertexHasher hasher = {static_cast<const unsigned char*>(vertices), vertex_size, vertex_stride};

	unsigned int* remap = allocator.allocate<unsigned int>(vertex_count);
	generateVertexRemap(remap, indices, index_count, vertex_count, hasher, allocator);

	return filterIndexBuffer(destination, indices, index_count, remap, vertex_count, allocator);
}

size_t nanite_meshopt_filterIndexBufferMulti(unsigned int* destination, const unsigned int* indices, size_t index_count, size_t vertex_count, const struct nanite_meshopt_Stream* streams, size_t stream_count)
{
	using namespace nanite_meshoptimizer_indexgenerator;

	assert(index_count % 3 == 0);
	assert(stream_count > 0 && stream_count <= 16);

	for (size_t i = 0; i < stream_count; ++i)
	{
		assert(streams[i].size > 0 && streams[i].size <= 256);
		assert(streams[i].size <= streams[i].stride);
	}

	nanite_meshopt_Allocator allocator;
	VertexStreamHasher hasher = {streams, stream_count};

	unsigned int* remap = allocator.allocate<unsigned int>(vertex_count);
	generateVertexRemap(remap, indices, index_count, vertex_count, hasher, allocator);

	return filterIndexBuffer(destination, indices, index_count, remap, vertex_count, allocator);
}

void nanite_meshopt_generateShadowIndexBuffer(unsigned int* destination, const unsigned int* indices, size_t index_count, const void* vertices, size_t vertex_count, size_t vertex_size, size_t vertex_stride)
{
	using namespace nanite_meshoptimizer_indexgenerator;

	assert(index_count % 3 == 0);
	assert(vertex_size > 0 && vertex_size <= 256);
	assert(vertex_size <= vertex_stride);

	nanite_meshopt_Allocator allocator;
	VertexHasher hasher = {static_cast<const unsigned char*>(vertices), vertex_size, vertex_stride};

	generateShadowBuffer(destination, indices, index_count, vertex_count, hasher, allocator);
}

void nanite_meshopt_generateShadowIndexBufferMulti(unsigned int* destination, const unsigned int* indices, size_t index_count, size_t vertex_count, const struct nanite_meshopt_Stream* streams, size_t stream_count)
{
	using namespace nanite_meshoptimizer_indexgenerator;

	assert(index_count % 3 == 0);
	assert(stream_count > 0 && stream_count <= 16);

	for (size_t i = 0; i < stream_count; ++i)
	{
		assert(streams[i].size > 0 && streams[i].size <= 256);
		assert(streams[i].size <= streams[i].stride);
	}

	nanite_meshopt_Allocator allocator;
	VertexStreamHasher hasher = {streams, stream_count};

	generateShadowBuffer(destination, indices, index_count, vertex_count, hasher, allocator);
}

void nanite_meshopt_generatePositionRemap(unsigned int* destination, const float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride)
{
	using namespace nanite_meshoptimizer_indexgenerator;

	assert(vertex_positions_stride >= 12 && vertex_positions_stride <= 256);
	assert(vertex_positions_stride % sizeof(float) == 0);

	nanite_meshopt_Allocator allocator;
	VertexCustomHasher hasher = {vertex_positions, vertex_positions_stride / sizeof(float), NULL, NULL};

	size_t table_size = hashBuckets(vertex_count);
	unsigned int* table = allocator.allocate<unsigned int>(table_size);
	memset(table, -1, table_size * sizeof(unsigned int));

	for (size_t i = 0; i < vertex_count; ++i)
	{
		unsigned int* entry = hashLookup(table, table_size, hasher, unsigned(i), ~0u);

		if (*entry == ~0u)
			*entry = unsigned(i);

		destination[i] = *entry;
	}
}

void nanite_meshopt_generateAdjacencyIndexBuffer(unsigned int* destination, const unsigned int* indices, size_t index_count, const float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride)
{
	using namespace nanite_meshoptimizer_indexgenerator;

	assert(index_count % 3 == 0);
	assert(vertex_positions_stride >= 12 && vertex_positions_stride <= 256);
	assert(vertex_positions_stride % sizeof(float) == 0);

	nanite_meshopt_Allocator allocator;

	static const int next[4] = {1, 2, 0, 1};

	// build position remap: for each vertex, which other (canonical) vertex does it map to?
	unsigned int* remap = allocator.allocate<unsigned int>(vertex_count);
	buildPositionRemap(remap, vertex_positions, vertex_count, vertex_positions_stride, allocator);

	// build edge set; this stores all triangle edges but we can look these up by any other wedge
	EdgeHasher edge_hasher = {remap};

	size_t edge_table_size = hashBuckets(index_count);
	unsigned long long* edge_table = allocator.allocate<unsigned long long>(edge_table_size);
	unsigned int* edge_vertex_table = allocator.allocate<unsigned int>(edge_table_size);

	memset(edge_table, -1, edge_table_size * sizeof(unsigned long long));
	memset(edge_vertex_table, -1, edge_table_size * sizeof(unsigned int));

	for (size_t i = 0; i < index_count; i += 3)
	{
		for (int e = 0; e < 3; ++e)
		{
			unsigned int i0 = indices[i + e];
			unsigned int i1 = indices[i + next[e]];
			unsigned int i2 = indices[i + next[e + 1]];
			assert(i0 < vertex_count && i1 < vertex_count && i2 < vertex_count);

			unsigned long long edge = ((unsigned long long)i0 << 32) | i1;
			unsigned long long* entry = hashLookup(edge_table, edge_table_size, edge_hasher, edge, ~0ull);

			if (*entry == ~0ull)
			{
				*entry = edge;

				// store vertex opposite to the edge
				edge_vertex_table[entry - edge_table] = i2;
			}
		}
	}

	// build resulting index buffer: 6 indices for each input triangle
	for (size_t i = 0; i < index_count; i += 3)
	{
		unsigned int patch[6];

		for (int e = 0; e < 3; ++e)
		{
			unsigned int i0 = indices[i + e];
			unsigned int i1 = indices[i + next[e]];
			assert(i0 < vertex_count && i1 < vertex_count);

			// note: this refers to the opposite edge!
			unsigned long long edge = ((unsigned long long)i1 << 32) | i0;
			unsigned long long* oppe = hashLookup(edge_table, edge_table_size, edge_hasher, edge, ~0ull);

			patch[e * 2 + 0] = i0;
			patch[e * 2 + 1] = (*oppe == ~0ull) ? i0 : edge_vertex_table[oppe - edge_table];
		}

		memcpy(destination + i * 2, patch, sizeof(patch));
	}
}

void nanite_meshopt_generateTessellationIndexBuffer(unsigned int* destination, const unsigned int* indices, size_t index_count, const float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride)
{
	using namespace nanite_meshoptimizer_indexgenerator;

	assert(index_count % 3 == 0);
	assert(vertex_positions_stride >= 12 && vertex_positions_stride <= 256);
	assert(vertex_positions_stride % sizeof(float) == 0);

	nanite_meshopt_Allocator allocator;

	static const int next[3] = {1, 2, 0};

	// build position remap: for each vertex, which other (canonical) vertex does it map to?
	unsigned int* remap = allocator.allocate<unsigned int>(vertex_count);
	buildPositionRemap(remap, vertex_positions, vertex_count, vertex_positions_stride, allocator);

	// build edge set; this stores all triangle edges but we can look these up by any other wedge
	EdgeHasher edge_hasher = {remap};

	size_t edge_table_size = hashBuckets(index_count);
	unsigned long long* edge_table = allocator.allocate<unsigned long long>(edge_table_size);
	memset(edge_table, -1, edge_table_size * sizeof(unsigned long long));

	for (size_t i = 0; i < index_count; i += 3)
	{
		for (int e = 0; e < 3; ++e)
		{
			unsigned int i0 = indices[i + e];
			unsigned int i1 = indices[i + next[e]];
			assert(i0 < vertex_count && i1 < vertex_count);

			unsigned long long edge = ((unsigned long long)i0 << 32) | i1;
			unsigned long long* entry = hashLookup(edge_table, edge_table_size, edge_hasher, edge, ~0ull);

			if (*entry == ~0ull)
				*entry = edge;
		}
	}

	// build resulting index buffer: 12 indices for each input triangle
	for (size_t i = 0; i < index_count; i += 3)
	{
		unsigned int patch[12];

		for (int e = 0; e < 3; ++e)
		{
			unsigned int i0 = indices[i + e];
			unsigned int i1 = indices[i + next[e]];
			assert(i0 < vertex_count && i1 < vertex_count);

			// note: this refers to the opposite edge!
			unsigned long long edge = ((unsigned long long)i1 << 32) | i0;
			unsigned long long oppe = *hashLookup(edge_table, edge_table_size, edge_hasher, edge, ~0ull);

			// use the same edge if opposite edge doesn't exist (border)
			oppe = (oppe == ~0ull) ? edge : oppe;

			// triangle index (0, 1, 2)
			patch[e] = i0;

			// opposite edge (3, 4; 5, 6; 7, 8)
			patch[3 + e * 2 + 0] = unsigned(oppe);
			patch[3 + e * 2 + 1] = unsigned(oppe >> 32);

			// dominant vertex (9, 10, 11)
			patch[9 + e] = remap[i0];
		}

		memcpy(destination + i * 4, patch, sizeof(patch));
	}
}

size_t nanite_meshopt_generateProvokingIndexBuffer(unsigned int* destination, unsigned int* reorder, const unsigned int* indices, size_t index_count, size_t vertex_count)
{
	assert(index_count % 3 == 0);

	nanite_meshopt_Allocator allocator;

	unsigned int* remap = allocator.allocate<unsigned int>(vertex_count);
	memset(remap, -1, vertex_count * sizeof(unsigned int));

	// compute vertex valence; this is used to prioritize least used corner
	// note: we use 8-bit counters for performance; for outlier vertices the valence is incorrect but that just affects the heuristic
	unsigned char* valence = allocator.allocate<unsigned char>(vertex_count);
	memset(valence, 0, vertex_count);

	for (size_t i = 0; i < index_count; ++i)
	{
		unsigned int index = indices[i];
		assert(index < vertex_count);

		valence[index]++;
	}

	unsigned int reorder_offset = 0;

	// assign provoking vertices; leave the rest for the next pass
	for (size_t i = 0; i < index_count; i += 3)
	{
		unsigned int a = indices[i + 0], b = indices[i + 1], c = indices[i + 2];
		assert(a < vertex_count && b < vertex_count && c < vertex_count);

		// try to rotate triangle such that provoking vertex hasn't been seen before
		// if multiple vertices are new, prioritize the one with least valence
		// this reduces the risk that a future triangle will have all three vertices seen
		unsigned int va = remap[a] == ~0u ? valence[a] : ~0u;
		unsigned int vb = remap[b] == ~0u ? valence[b] : ~0u;
		unsigned int vc = remap[c] == ~0u ? valence[c] : ~0u;

		if (vb != ~0u && vb <= va && vb <= vc)
		{
			// abc -> bca
			unsigned int t = a;
			a = b, b = c, c = t;
		}
		else if (vc != ~0u && vc <= va && vc <= vb)
		{
			// abc -> cab
			unsigned int t = c;
			c = b, b = a, a = t;
		}

		unsigned int newidx = reorder_offset;

		// now remap[a] = ~0u or all three vertices are old
		// recording remap[a] makes it possible to remap future references to the same index, conserving space
		if (remap[a] == ~0u)
			remap[a] = newidx;

		// we need to clone the provoking vertex to get a unique index
		// if all three are used the choice is arbitrary since no future triangle will be able to reuse any of these
		reorder[reorder_offset++] = a;

		// note: first vertex is final, the other two will be fixed up in next pass
		destination[i + 0] = newidx;
		destination[i + 1] = b;
		destination[i + 2] = c;

		// update vertex valences for corner heuristic
		valence[a]--;
		valence[b]--;
		valence[c]--;
	}

	// remap or clone non-provoking vertices (iterating to skip provoking vertices)
	int step = 1;

	for (size_t i = 1; i < index_count; i += step, step ^= 3)
	{
		unsigned int index = destination[i];

		if (remap[index] == ~0u)
		{
			// we haven't seen the vertex before as a provoking vertex
			// to maintain the reference to the original vertex we need to clone it
			unsigned int newidx = reorder_offset;

			remap[index] = newidx;
			reorder[reorder_offset++] = index;
		}

		destination[i] = remap[index];
	}

	assert(reorder_offset <= vertex_count + index_count / 3);
	return reorder_offset;
}

// This file is part of meshoptimizer library; see meshoptimizer.h for version/license details

#include <assert.h>
#include <float.h>
#include <math.h>
#include <string.h>

// This work is based on:
// Matthaeus Chajdas. GeometryFX 1.2 - Cluster Culling. 2016
// Jack Ritter. An Efficient Bounding Sphere. 1990
// Thomas Larsson. Fast and Tight Fitting Bounding Spheres. 2008
namespace nanite_meshoptimizer_meshletutils
{

// This must be <= 256 since meshlet indices are stored as bytes
const size_t kMeshletMaxVertices = 256;

// A reasonable limit is around 2*max_vertices or less
const size_t kMeshletMaxTriangles = 512;

template <int Axes>
static void computeBoundingSphere(float result[4], const float* points, size_t count, size_t points_stride, const float* radii, size_t radii_stride, const unsigned int* indices = NULL)
{
	static const float axes[7][3] = {
	    // X, Y, Z
	    {1, 0, 0},
	    {0, 1, 0},
	    {0, 0, 1},

	    // XYZ, -XYZ, X-YZ, XY-Z; normalized to unit length
	    {0.57735026f, 0.57735026f, 0.57735026f},
	    {-0.57735026f, 0.57735026f, 0.57735026f},
	    {0.57735026f, -0.57735026f, 0.57735026f},
	    {0.57735026f, 0.57735026f, -0.57735026f},
	};

	assert(count > 0);
	assert(size_t(Axes) <= sizeof(axes) / sizeof(axes[0]));

	size_t points_stride_float = points_stride / sizeof(float);
	size_t radii_stride_float = radii_stride / sizeof(float);

	// find extremum points along all axes; for each axis we get a pair of points with min/max coordinates
	unsigned int pmin[7], pmax[7];
	float tmin[7], tmax[7];

	for (int axis = 0; axis < Axes; ++axis)
	{
		pmin[axis] = pmax[axis] = 0;
		tmin[axis] = FLT_MAX;
		tmax[axis] = -FLT_MAX;
	}

	for (size_t i = 0; i < count; ++i)
	{
		unsigned int v = indices ? indices[i] : unsigned(i);
		const float* p = points + v * points_stride_float;
		float r = radii[v * radii_stride_float];

		for (int axis = 0; axis < Axes; ++axis)
		{
			const float* ax = axes[axis];

			float tp = ax[0] * p[0] + ax[1] * p[1] + ax[2] * p[2];
			float tpmin = tp - r, tpmax = tp + r;

			pmin[axis] = (tpmin < tmin[axis]) ? v : pmin[axis];
			pmax[axis] = (tpmax > tmax[axis]) ? v : pmax[axis];
			tmin[axis] = (tpmin < tmin[axis]) ? tpmin : tmin[axis];
			tmax[axis] = (tpmax > tmax[axis]) ? tpmax : tmax[axis];
		}
	}

	// find the pair of points with largest distance
	size_t paxis = 0;
	float paxisdr = 0;

	for (int axis = 0; axis < Axes; ++axis)
	{
		const float* p1 = points + pmin[axis] * points_stride_float;
		const float* p2 = points + pmax[axis] * points_stride_float;
		float r1 = radii[pmin[axis] * radii_stride_float];
		float r2 = radii[pmax[axis] * radii_stride_float];

		float d2 = (p2[0] - p1[0]) * (p2[0] - p1[0]) + (p2[1] - p1[1]) * (p2[1] - p1[1]) + (p2[2] - p1[2]) * (p2[2] - p1[2]);
		float dr = sqrtf(d2) + r1 + r2;

		if (dr > paxisdr)
		{
			paxisdr = dr;
			paxis = axis;
		}
	}

	// use the longest segment as the initial sphere diameter
	const float* p1 = points + pmin[paxis] * points_stride_float;
	const float* p2 = points + pmax[paxis] * points_stride_float;
	float r1 = radii[pmin[paxis] * radii_stride_float];
	float r2 = radii[pmax[paxis] * radii_stride_float];

	float paxisd = sqrtf((p2[0] - p1[0]) * (p2[0] - p1[0]) + (p2[1] - p1[1]) * (p2[1] - p1[1]) + (p2[2] - p1[2]) * (p2[2] - p1[2]));
	float paxisk = paxisd > 0 ? (paxisd + r2 - r1) / (2 * paxisd) : 0.f;

	float center[3] = {p1[0] + (p2[0] - p1[0]) * paxisk, p1[1] + (p2[1] - p1[1]) * paxisk, p1[2] + (p2[2] - p1[2]) * paxisk};
	float radius = paxisdr / 2;

	// iteratively adjust the sphere up until all points fit
	for (size_t i = 0; i < count; ++i)
	{
		unsigned int v = indices ? indices[i] : unsigned(i);
		const float* p = points + v * points_stride_float;
		float r = radii[v * radii_stride_float];

		float d2 = (p[0] - center[0]) * (p[0] - center[0]) + (p[1] - center[1]) * (p[1] - center[1]) + (p[2] - center[2]) * (p[2] - center[2]);
		float d = sqrtf(d2);

		if (d + r > radius)
		{
			float k = d > 0 ? (d + r - radius) / (2 * d) : 0.f;

			center[0] += k * (p[0] - center[0]);
			center[1] += k * (p[1] - center[1]);
			center[2] += k * (p[2] - center[2]);
			radius = (radius + d + r) / 2;
		}
	}

	result[0] = center[0];
	result[1] = center[1];
	result[2] = center[2];
	result[3] = radius;
}

static nanite_meshopt_Bounds computeClusterBounds(const unsigned int* indices, size_t index_count, const unsigned int* corners, size_t corner_count, const float* vertex_positions, size_t vertex_positions_stride)
{
	size_t vertex_stride_float = vertex_positions_stride / sizeof(float);

	// compute triangle normals (.w completes plane equation)
	float normals[kMeshletMaxTriangles][4];
	size_t triangles = 0;

	for (size_t i = 0; i < index_count; i += 3)
	{
		unsigned int a = indices[i + 0], b = indices[i + 1], c = indices[i + 2];

		const float* p0 = vertex_positions + vertex_stride_float * a;
		const float* p1 = vertex_positions + vertex_stride_float * b;
		const float* p2 = vertex_positions + vertex_stride_float * c;

		float p10[3] = {p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]};
		float p20[3] = {p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]};

		float normalx = p10[1] * p20[2] - p10[2] * p20[1];
		float normaly = p10[2] * p20[0] - p10[0] * p20[2];
		float normalz = p10[0] * p20[1] - p10[1] * p20[0];

		float area = sqrtf(normalx * normalx + normaly * normaly + normalz * normalz);

		// no need to include degenerate triangles - they will be invisible anyway
		if (area == 0.f)
			continue;

		normalx /= area;
		normaly /= area;
		normalz /= area;

		// record triangle normals; normal and corner 0 define a plane equation
		normals[triangles][0] = normalx;
		normals[triangles][1] = normaly;
		normals[triangles][2] = normalz;
		normals[triangles][3] = -(normalx * p0[0] + normaly * p0[1] + normalz * p0[2]);
		triangles++;
	}

	nanite_meshopt_Bounds bounds = {};

	// degenerate cluster, no valid triangles => trivial reject (cone data is 0)
	if (triangles == 0)
		return bounds;

	const float rzero = 0.f;

	// compute cluster bounding sphere; we'll use the center to determine normal cone apex as well
	float psphere[4] = {};
	computeBoundingSphere<7>(psphere, vertex_positions, corner_count, vertex_positions_stride, &rzero, 0, corners);

	float center[3] = {psphere[0], psphere[1], psphere[2]};

	// treating triangle normals as points, find the bounding sphere - the sphere center determines the optimal cone axis
	float nsphere[4] = {};
	computeBoundingSphere<3>(nsphere, normals[0], triangles, sizeof(float) * 4, &rzero, 0);

	float axis[3] = {nsphere[0], nsphere[1], nsphere[2]};
	float axislength = sqrtf(axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]);
	float invaxislength = axislength == 0.f ? 0.f : 1.f / axislength;

	axis[0] *= invaxislength;
	axis[1] *= invaxislength;
	axis[2] *= invaxislength;

	// compute a tight cone around all normals, mindp = cos(angle/2)
	float mindp = 1.f;

	for (size_t i = 0; i < triangles; ++i)
	{
		float dp = normals[i][0] * axis[0] + normals[i][1] * axis[1] + normals[i][2] * axis[2];

		mindp = (dp < mindp) ? dp : mindp;
	}

	// fill bounding sphere info; note that below we can return bounds without cone information for degenerate cones
	bounds.center[0] = center[0];
	bounds.center[1] = center[1];
	bounds.center[2] = center[2];
	bounds.radius = psphere[3];

	// degenerate cluster, normal cone is larger than a hemisphere => trivial accept
	// note that if mindp is positive but close to 0, the triangle intersection code below gets less stable
	// we arbitrarily decide that if a normal cone is ~168 degrees wide or more, the cone isn't useful
	if (mindp <= 0.1f)
	{
		bounds.cone_cutoff = 1;
		bounds.cone_cutoff_s8 = 127;
		return bounds;
	}

	float maxt = 0;

	// we need to find the point on center-t*axis ray that lies in negative half-space of all triangles
	for (size_t i = 0; i < triangles; ++i)
	{
		// dot(center-t*axis-corner, trinormal) = 0
		// dot(center-corner, trinormal) - t * dot(axis, trinormal) = 0
		float dc = center[0] * normals[i][0] + center[1] * normals[i][1] + center[2] * normals[i][2] + normals[i][3];
		float dn = axis[0] * normals[i][0] + axis[1] * normals[i][1] + axis[2] * normals[i][2];

		// dn should be larger than mindp cutoff above
		assert(dn > 0.f);
		float t = dc / dn;

		maxt = (t > maxt) ? t : maxt;
	}

	// cone apex should be in the negative half-space of all cluster triangles by construction
	bounds.cone_apex[0] = center[0] - axis[0] * maxt;
	bounds.cone_apex[1] = center[1] - axis[1] * maxt;
	bounds.cone_apex[2] = center[2] - axis[2] * maxt;

	// note: this axis is the axis of the normal cone, but our test for perspective camera effectively negates the axis
	bounds.cone_axis[0] = axis[0];
	bounds.cone_axis[1] = axis[1];
	bounds.cone_axis[2] = axis[2];

	// cos(a) for normal cone is mindp; we need to add 90 degrees on both sides and invert the cone
	// which gives us -cos(a+90) = -(-sin(a)) = sin(a) = sqrt(1 - cos^2(a))
	bounds.cone_cutoff = sqrtf(1 - mindp * mindp);

	// quantize axis & cutoff to 8-bit SNORM format
	bounds.cone_axis_s8[0] = (signed char)(nanite_meshopt_quantizeSnorm(bounds.cone_axis[0], 8));
	bounds.cone_axis_s8[1] = (signed char)(nanite_meshopt_quantizeSnorm(bounds.cone_axis[1], 8));
	bounds.cone_axis_s8[2] = (signed char)(nanite_meshopt_quantizeSnorm(bounds.cone_axis[2], 8));

	// for the 8-bit test to be conservative, we need to adjust the cutoff by measuring the max. error
	float cone_axis_s8_e0 = fabsf(bounds.cone_axis_s8[0] / 127.f - bounds.cone_axis[0]);
	float cone_axis_s8_e1 = fabsf(bounds.cone_axis_s8[1] / 127.f - bounds.cone_axis[1]);
	float cone_axis_s8_e2 = fabsf(bounds.cone_axis_s8[2] / 127.f - bounds.cone_axis[2]);

	// note that we need to round this up instead of rounding to nearest, hence +1
	int cone_cutoff_s8 = int(127 * (bounds.cone_cutoff + cone_axis_s8_e0 + cone_axis_s8_e1 + cone_axis_s8_e2) + 1);

	bounds.cone_cutoff_s8 = (cone_cutoff_s8 > 127) ? 127 : (signed char)(cone_cutoff_s8);

	return bounds;
}

} // namespace nanite_meshoptimizer_meshletutils

nanite_meshopt_Bounds nanite_meshopt_computeClusterBounds(const unsigned int* indices, size_t index_count, const float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride)
{
	using namespace nanite_meshoptimizer_meshletutils;

	assert(index_count % 3 == 0);
	assert(index_count / 3 <= kMeshletMaxTriangles);
	assert(vertex_positions_stride >= 12 && vertex_positions_stride <= 256);
	assert(vertex_positions_stride % sizeof(float) == 0);

	(void)vertex_count;

	unsigned int cache[512];
	memset(cache, -1, sizeof(cache));

	unsigned int corners[kMeshletMaxTriangles * 3 + 1]; // +1 for branchless slot
	size_t corner_count = 0;

	for (size_t i = 0; i < index_count; ++i)
	{
		unsigned int v = indices[i];
		assert(v < vertex_count);

		unsigned int& c = cache[v & (sizeof(cache) / sizeof(cache[0]) - 1)];

		// branchless append if vertex isn't in cache
		corners[corner_count] = v;
		corner_count += (c != v);
		c = v;
	}

	return computeClusterBounds(indices, index_count, corners, corner_count, vertex_positions, vertex_positions_stride);
}

nanite_meshopt_Bounds nanite_meshopt_computeMeshletBounds(const unsigned int* meshlet_vertices, const unsigned char* meshlet_triangles, size_t triangle_count, const float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride)
{
	using namespace nanite_meshoptimizer_meshletutils;

	assert(triangle_count <= kMeshletMaxTriangles);
	assert(vertex_positions_stride >= 12 && vertex_positions_stride <= 256);
	assert(vertex_positions_stride % sizeof(float) == 0);

	(void)vertex_count;

	unsigned int indices[kMeshletMaxTriangles * 3];
	size_t corner_count = 0;

	for (size_t i = 0; i < triangle_count * 3; ++i)
	{
		unsigned char t = meshlet_triangles[i];
		unsigned int index = meshlet_vertices[t];
		assert(index < vertex_count);

		indices[i] = index;

		// meshlet_vertices[] slice should only contain vertices used by triangle indices, which is the case for any well formed meshlet
		corner_count = t >= corner_count ? t + 1 : corner_count;
	}

	return computeClusterBounds(indices, triangle_count * 3, meshlet_vertices, corner_count, vertex_positions, vertex_positions_stride);
}

nanite_meshopt_Bounds nanite_meshopt_computeSphereBounds(const float* positions, size_t count, size_t positions_stride, const float* radii, size_t radii_stride)
{
	using namespace nanite_meshoptimizer_meshletutils;

	assert(positions_stride >= 12 && positions_stride <= 256);
	assert(positions_stride % sizeof(float) == 0);
	assert((radii_stride >= 4 && radii_stride <= 256) || radii == NULL);
	assert(radii_stride % sizeof(float) == 0);

	nanite_meshopt_Bounds bounds = {};

	if (count == 0)
		return bounds;

	const float rzero = 0.f;

	float psphere[4] = {};
	computeBoundingSphere<7>(psphere, positions, count, positions_stride, radii ? radii : &rzero, radii ? radii_stride : 0);

	bounds.center[0] = psphere[0];
	bounds.center[1] = psphere[1];
	bounds.center[2] = psphere[2];
	bounds.radius = psphere[3];

	return bounds;
}

void nanite_meshopt_optimizeMeshletLevel(unsigned int* meshlet_vertices, size_t vertex_count, unsigned char* meshlet_triangles, size_t triangle_count, int level)
{
	using namespace nanite_meshoptimizer_meshletutils;

	assert(triangle_count <= kMeshletMaxTriangles);
	assert(vertex_count <= kMeshletMaxVertices);
	assert(level >= 0 && level <= 9);

	unsigned char* indices = meshlet_triangles;
	unsigned int* vertices = meshlet_vertices;

	// cache tracks vertex timestamps (corresponding to triangle index! all 3 vertices are added at the same time and never removed)
	unsigned char cache[kMeshletMaxVertices];
	memset(cache, 0, vertex_count);

	// note that we start from a value that means all vertices aren't in cache
	unsigned char cache_last = 128;
	const unsigned char cache_cutoff = 3; // 3 triangles = ~5..9 vertices depending on reuse

	// vertex valence is used to prioritize triangles for level>0
	// note: we use 8-bit counters for performance; for outlier vertices the valence is incorrect but that just affects the heuristic
	unsigned char valence[kMeshletMaxVertices];
	memset(valence, 0, vertex_count);

	for (size_t i = 0; i < triangle_count; ++i)
	{
		unsigned char a = indices[i * 3 + 0], b = indices[i * 3 + 1], c = indices[i * 3 + 2];
		assert(a < vertex_count && b < vertex_count && c < vertex_count);

		valence[a]++;
		valence[b]++;
		valence[c]++;
	}

	for (size_t i = 0; i < triangle_count; ++i)
	{
		int next = -1;
		int next_score = -1;
		int edges = 0;

		for (size_t j = i; j < triangle_count; ++j)
		{
			unsigned char a = indices[j * 3 + 0], b = indices[j * 3 + 1], c = indices[j * 3 + 2];
			assert(a < vertex_count && b < vertex_count && c < vertex_count);

			// compute cache distance using unsigned 8-bit subtraction, so cache timestamp overflow is handled gracefully
			unsigned char ad = (unsigned char)(cache_last - cache[a]);
			unsigned char bd = (unsigned char)(cache_last - cache[b]);
			unsigned char cd = (unsigned char)(cache_last - cache[c]);

			int match = (ad < cache_cutoff) + (bd < cache_cutoff) + (cd < cache_cutoff);

			if (level)
			{
				// prefer low minimum valence
				int vmin = valence[a] < valence[b] ? valence[a] : valence[b];
				vmin = valence[c] < vmin ? valence[c] : vmin;

				// prefer vertices with smaller cache distance and valence to improve traversal locality
				int score = match * 1024 + (1023 - ad - bd - cd);
				score = score * 256 + (255 - vmin);

				next = (score > next_score) ? int(j) : next;
				next_score = (score > next_score) ? score : next_score;

				// terminate after finding enough edge matches
				if (match >= 2 && ++edges >= level)
					break;
			}
			else
			{
				int score = match;

				next = (score > next_score) ? int(j) : next;
				next_score = (score > next_score) ? score : next_score;

				// settle for a first edge match, which makes the function ~linear in practice
				if (match >= 2)
					break;
			}
		}

		assert(next >= 0);

		unsigned char a = indices[next * 3 + 0], b = indices[next * 3 + 1], c = indices[next * 3 + 2];

		// shift triangles before the next one forward so that we always keep an ordered partition
		// note: this could have swapped triangles [i] and [next] but that distorts the order and may skew the output sequence
		memmove(indices + (i + 1) * 3, indices + i * 3, (next - i) * 3 * sizeof(unsigned char));

		indices[i * 3 + 0] = a;
		indices[i * 3 + 1] = b;
		indices[i * 3 + 2] = c;

		// cache timestamp is the same between all vertices of each triangle to reduce overflow
		cache_last++;
		cache[a] = cache_last;
		cache[b] = cache_last;
		cache[c] = cache_last;

		// update vertex valences for scoring heuristic
		valence[a]--;
		valence[b]--;
		valence[c]--;
	}

	// rotate triangles to maximize compressibility; only done at level >= 1 for compatibility
	if (level >= 1)
	{
		memset(cache, 0, vertex_count);

		for (size_t i = 0; i < triangle_count; ++i)
		{
			unsigned char a = indices[i * 3 + 0], b = indices[i * 3 + 1], c = indices[i * 3 + 2];

			// if only the middle vertex has been used, rotate triangle to ensure new vertices are always sequential
			if (!cache[a] && cache[b] && !cache[c])
			{
				// abc -> bca
				unsigned char t = a;
				a = b, b = c, c = t;
			}
			else if (!cache[a] && !cache[b] && !cache[c])
			{
				// out of three edges, the edge ab can not be reused by subsequent triangles in some encodings
				// if subsequent triangles don't share edges ca or bc, we can rotate the triangle to fix this
				bool needab = false, needbc = false, needca = false;

				for (size_t j = i + 1; j < triangle_count && j <= i + cache_cutoff; ++j)
				{
					unsigned char oa = indices[j * 3 + 0], ob = indices[j * 3 + 1], oc = indices[j * 3 + 2];

					// note: edge comparisons are reversed as reused edges are flipped
					needab |= (oa == b && ob == a) || (ob == b && oc == a) || (oc == b && oa == a);
					needbc |= (oa == c && ob == b) || (ob == c && oc == b) || (oc == c && oa == b);
					needca |= (oa == a && ob == c) || (ob == a && oc == c) || (oc == a && oa == c);
				}

				if (needab && !needbc)
				{
					// abc -> bca
					unsigned char t = a;
					a = b, b = c, c = t;
				}
				else if (needab && !needca)
				{
					// abc -> cab
					unsigned char t = c;
					c = b, b = a, a = t;
				}
				else if (!needab && needbc && !needca)
				{
					// abc -> cab: put bc at most recent FIFO position
					unsigned char t = c;
					c = b, b = a, a = t;
				}
			}

			indices[i * 3 + 0] = a, indices[i * 3 + 1] = b, indices[i * 3 + 2] = c;

			cache[a] = cache[b] = cache[c] = 1;
		}
	}

	// reorder meshlet vertices for access locality assuming index buffer is scanned sequentially
	unsigned int order[kMeshletMaxVertices];

	short remap[kMeshletMaxVertices];
	memset(remap, -1, vertex_count * sizeof(short));

	size_t vertex_offset = 0;

	for (size_t i = 0; i < triangle_count * 3; ++i)
	{
		short& r = remap[indices[i]];

		if (r < 0)
		{
			r = short(vertex_offset);
			order[vertex_offset] = vertices[indices[i]];
			vertex_offset++;
		}

		indices[i] = (unsigned char)r;
	}

	assert(vertex_offset <= vertex_count);
	memcpy(vertices, order, vertex_offset * sizeof(unsigned int));
}

void nanite_meshopt_optimizeMeshlet(unsigned int* meshlet_vertices, unsigned char* meshlet_triangles, size_t triangle_count, size_t vertex_count)
{
	nanite_meshopt_optimizeMeshletLevel(meshlet_vertices, vertex_count, meshlet_triangles, triangle_count, 0);
}

size_t nanite_meshopt_extractMeshletIndices(unsigned int* vertices, unsigned char* triangles, const unsigned int* indices, size_t index_count)
{
	using namespace nanite_meshoptimizer_meshletutils;

	assert(index_count % 3 == 0);
	assert(index_count / 3 <= kMeshletMaxTriangles);

	size_t unique = 0;

	// direct mapped cache for fast lookups based on low index bits; inspired by vk_lod_clusters from NVIDIA
	short cache[1024];
	memset(cache, -1, sizeof(cache));

	for (size_t i = 0; i < index_count; ++i)
	{
		unsigned int v = indices[i];
		unsigned int key = v & (sizeof(cache) / sizeof(cache[0]) - 1);
		short c = cache[key];

		// fast path: vertex has been seen before
		if (c >= 0 && vertices[c] == v)
		{
			triangles[i] = (unsigned char)c;
			continue;
		}

		// fast path: vertex has never been seen before
		if (c < 0)
		{
			assert(unique < kMeshletMaxVertices);
			cache[key] = short(unique);
			triangles[i] = (unsigned char)unique;
			vertices[unique++] = v;
			continue;
		}

		// slow path: collision with a different vertex, so we need to look through all vertices
		int pos = -1;
		for (size_t j = 0; j < unique; ++j)
			if (vertices[j] == v)
			{
				pos = int(j);
				break;
			}

		if (pos < 0)
		{
			assert(unique < kMeshletMaxVertices);
			pos = int(unique);
			vertices[unique++] = v;
		}

		cache[key] = short(pos);
		triangles[i] = (unsigned char)pos;
	}

	assert(unique <= kMeshletMaxVertices);
	return unique;
}

// This file is part of meshoptimizer library; see meshoptimizer.h for version/license details

#include <assert.h>
#include <math.h>
#include <string.h>

// This work is based on:
// Takio Kurita. An efficient agglomerative clustering algorithm using a heap. 1991
namespace nanite_meshoptimizer_partition
{

// To avoid excessive recursion for malformed inputs, we switch to bisection after some depth
const int kMergeDepthCutoff = 40;

struct ClusterAdjacency
{
	unsigned int* offsets;
	unsigned int* clusters;
	unsigned int* shared;
};

static void filterClusterIndices(unsigned int* data, unsigned int* offsets, const unsigned int* cluster_indices, const unsigned int* cluster_index_counts, size_t cluster_count, unsigned char* used, size_t vertex_count, size_t total_index_count)
{
	(void)vertex_count;
	(void)total_index_count;

	size_t cluster_start = 0;
	size_t cluster_write = 0;

	for (size_t i = 0; i < cluster_count; ++i)
	{
		offsets[i] = unsigned(cluster_write);

		// copy cluster indices, skipping duplicates
		for (size_t j = 0; j < cluster_index_counts[i]; ++j)
		{
			unsigned int v = cluster_indices[cluster_start + j];
			assert(v < vertex_count);

			data[cluster_write] = v;
			cluster_write += 1 - used[v];
			used[v] = 1;
		}

		// reset used flags for the next cluster
		for (size_t j = offsets[i]; j < cluster_write; ++j)
			used[data[j]] = 0;

		cluster_start += cluster_index_counts[i];
	}

	assert(cluster_start == total_index_count);
	assert(cluster_write <= total_index_count);
	offsets[cluster_count] = unsigned(cluster_write);
}

static float computeClusterBounds(const unsigned int* indices, size_t index_count, const float* vertex_positions, size_t vertex_positions_stride, float* out_center)
{
	size_t vertex_stride_float = vertex_positions_stride / sizeof(float);

	float center[3] = {0, 0, 0};

	// approximate center of the cluster by averaging all vertex positions
	for (size_t j = 0; j < index_count; ++j)
	{
		const float* p = vertex_positions + indices[j] * vertex_stride_float;

		center[0] += p[0];
		center[1] += p[1];
		center[2] += p[2];
	}

	// note: technically clusters can't be empty per nanite_meshopt_partitionCluster but we check for a division by zero in case that changes
	if (index_count)
	{
		center[0] /= float(index_count);
		center[1] /= float(index_count);
		center[2] /= float(index_count);
	}

	// compute radius of the bounding sphere for each cluster
	float radiussq = 0;

	for (size_t j = 0; j < index_count; ++j)
	{
		const float* p = vertex_positions + indices[j] * vertex_stride_float;

		float d2 = (p[0] - center[0]) * (p[0] - center[0]) + (p[1] - center[1]) * (p[1] - center[1]) + (p[2] - center[2]) * (p[2] - center[2]);

		radiussq = radiussq < d2 ? d2 : radiussq;
	}

	memcpy(out_center, center, sizeof(center));
	return sqrtf(radiussq);
}

static void buildClusterAdjacency(ClusterAdjacency& adjacency, const unsigned int* cluster_indices, const unsigned int* cluster_offsets, size_t cluster_count, size_t vertex_count, nanite_meshopt_Allocator& allocator)
{
	unsigned int* ref_offsets = allocator.allocate<unsigned int>(vertex_count + 1);

	// compute number of clusters referenced by each vertex
	memset(ref_offsets, 0, vertex_count * sizeof(unsigned int));

	for (size_t i = 0; i < cluster_count; ++i)
	{
		for (size_t j = cluster_offsets[i]; j < cluster_offsets[i + 1]; ++j)
			ref_offsets[cluster_indices[j]]++;
	}

	// compute (worst-case) number of adjacent clusters for each cluster
	size_t total_adjacency = 0;

	for (size_t i = 0; i < cluster_count; ++i)
	{
		size_t count = 0;

		// worst case is every vertex has a disjoint cluster list
		for (size_t j = cluster_offsets[i]; j < cluster_offsets[i + 1]; ++j)
			count += ref_offsets[cluster_indices[j]] - 1;

		// ... but only every other cluster can be adjacent in the end
		total_adjacency += count < cluster_count - 1 ? count : cluster_count - 1;
	}

	// we can now allocate adjacency buffers
	adjacency.offsets = allocator.allocate<unsigned int>(cluster_count + 1);
	adjacency.clusters = allocator.allocate<unsigned int>(total_adjacency);
	adjacency.shared = allocator.allocate<unsigned int>(total_adjacency);

	// convert ref counts to offsets
	size_t total_refs = 0;

	for (size_t i = 0; i < vertex_count; ++i)
	{
		size_t count = ref_offsets[i];
		ref_offsets[i] = unsigned(total_refs);
		total_refs += count;
	}

	unsigned int* ref_data = allocator.allocate<unsigned int>(total_refs);

	// fill cluster refs for each vertex
	for (size_t i = 0; i < cluster_count; ++i)
	{
		for (size_t j = cluster_offsets[i]; j < cluster_offsets[i + 1]; ++j)
			ref_data[ref_offsets[cluster_indices[j]]++] = unsigned(i);
	}

	// after the previous pass, ref_offsets contain the end of the data for each vertex; shift it forward to get the start
	memmove(ref_offsets + 1, ref_offsets, vertex_count * sizeof(unsigned int));
	ref_offsets[0] = 0;

	unsigned int* slots = allocator.allocate<unsigned int>(cluster_count);
	memset(slots, -1, cluster_count * sizeof(unsigned int));

	// fill cluster adjacency for each cluster...
	adjacency.offsets[0] = 0;

	for (size_t i = 0; i < cluster_count; ++i)
	{
		unsigned int* adj = adjacency.clusters + adjacency.offsets[i];
		unsigned int* shd = adjacency.shared + adjacency.offsets[i];
		size_t count = 0;

		for (size_t j = cluster_offsets[i]; j < cluster_offsets[i + 1]; ++j)
		{
			unsigned int v = cluster_indices[j];

			// merge the entire cluster list of each vertex into current list
			for (size_t k = ref_offsets[v]; k < ref_offsets[v + 1]; ++k)
			{
				unsigned int c = ref_data[k];
				assert(c < cluster_count);

				if (c == unsigned(i))
					continue;

				// if the cluster is already in the list, increment the shared count
				// we do not need to clear slots across clusters due to adj[slot] confirmation check
				unsigned int slot = slots[c];
				if (slot < count && adj[slot] == c)
					shd[slot]++;
				else
				{
					slots[c] = unsigned(count);
					adj[count] = c;
					shd[count] = 1;
					count++;
				}
			}
		}

		// mark the end of the adjacency list; the next cluster will start there as well
		adjacency.offsets[i + 1] = adjacency.offsets[i] + unsigned(count);
	}

	assert(adjacency.offsets[cluster_count] <= total_adjacency);

	// ref_offsets can't be deallocated as it was allocated before adjacency
	allocator.deallocate(slots);
	allocator.deallocate(ref_data);
}

struct ClusterGroup
{
	int group;
	int next;
	unsigned int size; // 0 unless root
	unsigned int vertices;

	float center[3];
	float radius;
};

struct GroupOrder
{
	unsigned int id;
	int order;
};

static void heapPush(GroupOrder* heap, size_t size, GroupOrder item)
{
	// insert a new element at the end (breaks heap invariant)
	heap[size++] = item;

	// bubble up the new element to its correct position
	size_t i = size - 1;
	while (i > 0 && heap[i].order < heap[(i - 1) / 2].order)
	{
		size_t p = (i - 1) / 2;

		GroupOrder temp = heap[i];
		heap[i] = heap[p];
		heap[p] = temp;
		i = p;
	}
}

static GroupOrder heapPop(GroupOrder* heap, size_t size)
{
	assert(size > 0);
	GroupOrder top = heap[0];

	// move the last element to the top (breaks heap invariant)
	heap[0] = heap[--size];

	// bubble down the new top element to its correct position
	size_t i = 0;
	while (i * 2 + 1 < size)
	{
		// find the smallest child
		size_t j = i * 2 + 1;
		j += (j + 1 < size && heap[j + 1].order < heap[j].order);

		// if the parent is already smaller than both children, we're done
		if (heap[j].order >= heap[i].order)
			break;

		// otherwise, swap the parent and child and continue
		GroupOrder temp = heap[i];
		heap[i] = heap[j];
		heap[j] = temp;
		i = j;
	}

	return top;
}

static void mergeBounds(ClusterGroup& target, const ClusterGroup& source)
{
	float r1 = target.radius, r2 = source.radius;
	float dx = source.center[0] - target.center[0], dy = source.center[1] - target.center[1], dz = source.center[2] - target.center[2];
	float d = sqrtf(dx * dx + dy * dy + dz * dz);

	if (d + r1 < r2)
	{
		target.center[0] = source.center[0];
		target.center[1] = source.center[1];
		target.center[2] = source.center[2];
		target.radius = source.radius;
		return;
	}

	if (d + r2 > r1)
	{
		float k = d > 0 ? (d + r2 - r1) / (2 * d) : 0.f;

		target.center[0] += dx * k;
		target.center[1] += dy * k;
		target.center[2] += dz * k;
		target.radius = (d + r2 + r1) / 2;
	}
}

static float boundsScore(const ClusterGroup& target, const ClusterGroup& source)
{
	float r1 = target.radius, r2 = source.radius;
	float dx = source.center[0] - target.center[0], dy = source.center[1] - target.center[1], dz = source.center[2] - target.center[2];
	float d = sqrtf(dx * dx + dy * dy + dz * dz);

	float mr = d + r1 < r2 ? r2 : (d + r2 < r1 ? r1 : (d + r2 + r1) / 2);

	return mr > 0 ? r1 / mr : 0.f;
}

static int pickGroupToMerge(const ClusterGroup* groups, int id, const ClusterAdjacency& adjacency, size_t max_partition_size, bool use_bounds, unsigned int* shared_acc, unsigned int& out_shared)
{
	assert(groups[id].size > 0);

	float group_rsqrt = 1.f / sqrtf(float(int(groups[id].vertices)));

	int best_group = -1;
	float best_score = 0;
	unsigned int best_shared = 0;

	// compute shared count based on underlying clusters for every adjacent group
	// note: we assume shared_acc only contains zeros on input
	for (int ci = id; ci >= 0; ci = groups[ci].next)
		for (unsigned int adj = adjacency.offsets[ci]; adj != adjacency.offsets[ci + 1]; ++adj)
		{
			int other = groups[adjacency.clusters[adj]].group;
			if (other >= 0)
				shared_acc[other] += adjacency.shared[adj];
		}

	// score each adjacent group and pick the best one; resets shared_acc in the process
	for (int ci = id; ci >= 0; ci = groups[ci].next)
		for (unsigned int adj = adjacency.offsets[ci]; adj != adjacency.offsets[ci + 1]; ++adj)
		{
			int other = groups[adjacency.clusters[adj]].group;
			if (other < 0 || shared_acc[other] == 0)
				continue;

			// note: we reset shared_acc here to make sure the next invocation sees zero inputs; it's important that this is done before any early outs
			unsigned int shared = shared_acc[other];
			shared_acc[other] = 0;

			assert(groups[other].size > 0);
			if (groups[id].size + groups[other].size > max_partition_size)
				continue;

			float other_rsqrt = 1.f / sqrtf(float(int(groups[other].vertices)));

			// normalize shared count by the expected boundary of each group (+ keeps scoring symmetric)
			float score = float(int(shared)) * (group_rsqrt + other_rsqrt);

			// incorporate spatial score to favor merging nearby groups
			if (use_bounds)
				score *= 1.f + 0.4f * boundsScore(groups[id], groups[other]);

			if (score > best_score)
			{
				best_group = other;
				best_score = score;
				best_shared = shared;
			}
		}

	out_shared = best_shared;
	return best_group;
}

static void mergeLeaf(ClusterGroup* groups, unsigned int* order, size_t count, size_t target_partition_size, size_t max_partition_size)
{
	for (size_t i = 0; i < count; ++i)
	{
		unsigned int id = order[i];
		if (groups[id].size == 0 || groups[id].size >= target_partition_size)
			continue;

		float best_score = -1.f;
		int best_group = -1;

		for (size_t j = 0; j < count; ++j)
		{
			unsigned int other = order[j];
			if (id == other || groups[other].size == 0)
				continue;

			if (groups[id].size + groups[other].size > max_partition_size)
				continue;

			// favor merging nearby groups
			float score = boundsScore(groups[id], groups[other]);

			if (score > best_score)
			{
				best_score = score;
				best_group = other;
			}
		}

		// merge id *into* best_group; that way, we may merge more groups into the same best_group, maximizing the chance of reaching target
		if (best_group != -1)
		{
			// combine groups by linking them together
			unsigned int tail = best_group;
			while (groups[tail].next >= 0)
				tail = groups[tail].next;

			groups[tail].next = id;

			// update group sizes; note, we omit vertices update for simplicity as it's not used for spatial merge
			groups[best_group].size += groups[id].size;
			groups[id].size = 0;

			// merge bounding spheres
			mergeBounds(groups[best_group], groups[id]);
			groups[id].radius = 0.f;
		}
	}
}

static size_t mergePartition(unsigned int* order, size_t count, const ClusterGroup* groups, int axis, float pivot)
{
	size_t m = 0;

	// invariant: elements in range [0, m) are < pivot, elements in range [m, i) are >= pivot
	for (size_t i = 0; i < count; ++i)
	{
		float v = groups[order[i]].center[axis];

		// swap(m, i) unconditionally
		unsigned int t = order[m];
		order[m] = order[i];
		order[i] = t;

		// when v >= pivot, we swap i with m without advancing it, preserving invariants
		m += v < pivot;
	}

	return m;
}

static void mergeSpatial(ClusterGroup* groups, unsigned int* order, size_t count, size_t target_partition_size, size_t max_partition_size, size_t leaf_size, int depth)
{
	size_t total = 0;
	for (size_t i = 0; i < count; ++i)
		total += groups[order[i]].size;

	if (total <= max_partition_size || count <= leaf_size)
		return mergeLeaf(groups, order, count, target_partition_size, max_partition_size);

	float mean[3] = {};
	float vars[3] = {};
	float runc = 1, runs = 1;

	// gather statistics on the points in the subtree using Welford's algorithm
	for (size_t i = 0; i < count; ++i, runc += 1.f, runs = 1.f / runc)
	{
		const float* point = groups[order[i]].center;

		for (int k = 0; k < 3; ++k)
		{
			float delta = point[k] - mean[k];
			mean[k] += delta * runs;
			vars[k] += delta * (point[k] - mean[k]);
		}
	}

	// split axis is one where the variance is largest
	int axis = (vars[0] >= vars[1] && vars[0] >= vars[2]) ? 0 : (vars[1] >= vars[2] ? 1 : 2);

	float split = mean[axis];
	size_t middle = mergePartition(order, count, groups, axis, split);

	// enforce balance for degenerate partitions
	// this also ensures recursion depth is bounded on pathological inputs
	if (middle <= leaf_size / 2 || count - middle <= leaf_size / 2 || depth >= kMergeDepthCutoff)
		middle = count / 2;

	// recursion depth is logarithmic and bounded due to max depth check above
	mergeSpatial(groups, order, middle, target_partition_size, max_partition_size, leaf_size, depth + 1);
	mergeSpatial(groups, order + middle, count - middle, target_partition_size, max_partition_size, leaf_size, depth + 1);
}

} // namespace nanite_meshoptimizer_partition

size_t nanite_meshopt_partitionClusters(unsigned int* destination, const unsigned int* cluster_indices, size_t total_index_count, const unsigned int* cluster_index_counts, size_t cluster_count, const float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride, size_t target_partition_size)
{
	using namespace nanite_meshoptimizer_partition;

	assert((vertex_positions == NULL || vertex_positions_stride >= 12) && vertex_positions_stride <= 256);
	assert(vertex_positions_stride % sizeof(float) == 0);
	assert(target_partition_size > 0);

	size_t max_partition_size = target_partition_size + target_partition_size / 3;

	nanite_meshopt_Allocator allocator;

	unsigned char* used = allocator.allocate<unsigned char>(vertex_count);
	memset(used, 0, vertex_count);

	unsigned int* cluster_newindices = allocator.allocate<unsigned int>(total_index_count);
	unsigned int* cluster_offsets = allocator.allocate<unsigned int>(cluster_count + 1);

	// make new cluster index list that filters out duplicate indices
	filterClusterIndices(cluster_newindices, cluster_offsets, cluster_indices, cluster_index_counts, cluster_count, used, vertex_count, total_index_count);
	cluster_indices = cluster_newindices;

	// build cluster adjacency along with edge weights (shared vertex count)
	ClusterAdjacency adjacency = {};
	buildClusterAdjacency(adjacency, cluster_indices, cluster_offsets, cluster_count, vertex_count, allocator);

	ClusterGroup* groups = allocator.allocate<ClusterGroup>(cluster_count);
	memset(groups, 0, sizeof(ClusterGroup) * cluster_count);

	GroupOrder* order = allocator.allocate<GroupOrder>(cluster_count);
	size_t pending = 0;

	unsigned int* shared_acc = allocator.allocate<unsigned int>(cluster_count);
	memset(shared_acc, 0, cluster_count * sizeof(unsigned int));

	// create a singleton group for each cluster and order them by priority
	for (size_t i = 0; i < cluster_count; ++i)
	{
		groups[i].group = int(i);
		groups[i].next = -1;
		groups[i].size = 1;
		groups[i].vertices = cluster_offsets[i + 1] - cluster_offsets[i];
		assert(groups[i].vertices > 0);

		// compute bounding sphere for each cluster if positions are provided
		if (vertex_positions)
			groups[i].radius = computeClusterBounds(cluster_indices + cluster_offsets[i], cluster_offsets[i + 1] - cluster_offsets[i], vertex_positions, vertex_positions_stride, groups[i].center);

		GroupOrder item = {};
		item.id = unsigned(i);
		item.order = groups[i].vertices;

		heapPush(order, pending++, item);
	}

	// iteratively merge the smallest group with the best group
	while (pending)
	{
		GroupOrder top = heapPop(order, pending--);

		// this group was merged into another group earlier
		if (groups[top.id].size == 0)
			continue;

		// disassociate clusters from the group to prevent them from being merged again; we will re-associate them if the group is reinserted
		for (int i = top.id; i >= 0; i = groups[i].next)
		{
			assert(groups[i].group == int(top.id));
			groups[i].group = -1;
		}

		// the group is large enough, emit as is
		if (groups[top.id].size >= target_partition_size)
			continue;

		unsigned int best_shared = 0;
		int best_group = pickGroupToMerge(groups, top.id, adjacency, max_partition_size, /* use_bounds= */ vertex_positions, shared_acc, best_shared);

		// we can't grow the group any more, emit as is
		if (best_group == -1)
			continue;

		// combine groups by linking them together
		unsigned int tail = top.id;
		while (groups[tail].next >= 0)
			tail = groups[tail].next;

		groups[tail].next = best_group;

		// update group sizes; note, the vertex update is a O(1) approximation which avoids recomputing the true size
		groups[top.id].size += groups[best_group].size;
		groups[top.id].vertices += groups[best_group].vertices;
		groups[top.id].vertices = (groups[top.id].vertices > best_shared) ? groups[top.id].vertices - best_shared : 1;

		groups[best_group].size = 0;
		groups[best_group].vertices = 0;

		// merge bounding spheres if bounds are available
		if (vertex_positions)
		{
			mergeBounds(groups[top.id], groups[best_group]);
			groups[best_group].radius = 0;
		}

		// re-associate all clusters back to the merged group
		for (int i = top.id; i >= 0; i = groups[i].next)
			groups[i].group = int(top.id);

		top.order = groups[top.id].vertices;
		heapPush(order, pending++, top);
	}

	// if vertex positions are provided, we do a final pass to see if we can merge small groups based on spatial locality alone
	if (vertex_positions)
	{
		unsigned int* merge_order = reinterpret_cast<unsigned int*>(order);
		size_t merge_offset = 0;

		for (size_t i = 0; i < cluster_count; ++i)
			if (groups[i].size)
				merge_order[merge_offset++] = unsigned(i);

		mergeSpatial(groups, merge_order, merge_offset, target_partition_size, max_partition_size, /* leaf_size= */ 8, 0);
	}

	// output each remaining group
	size_t next_group = 0;

	for (size_t i = 0; i < cluster_count; ++i)
	{
		if (groups[i].size == 0)
			continue;

		for (int j = int(i); j >= 0; j = groups[j].next)
			destination[j] = unsigned(next_group);

		next_group++;
	}

	assert(next_group <= cluster_count);
	return next_group;
}

// This file is part of meshoptimizer library; see meshoptimizer.h for version/license details

#include <assert.h>
#include <float.h>
#include <math.h>
#include <string.h>

#pragma push_macro("TRACE")
#pragma push_macro("TRACESTATS")
#ifndef TRACE
#define TRACE 0
#endif

#if TRACE
#include <stdio.h>
#endif

#if TRACE
#define TRACESTATS(i) stats[i]++;
#else
#define TRACESTATS(i) (void)0
#endif

// This work is based on:
// Michael Garland and Paul S. Heckbert. Surface simplification using quadric error metrics. 1997
// Michael Garland. Quadric-based polygonal surface simplification. 1999
// Peter Lindstrom. Out-of-Core Simplification of Large Polygonal Models. 2000
// Matthias Teschner, Bruno Heidelberger, Matthias Mueller, Danat Pomeranets, Markus Gross. Optimized Spatial Hashing for Collision Detection of Deformable Objects. 2003
// Peter Van Sandt, Yannis Chronis, Jignesh M. Patel. Efficiently Searching In-Memory Sorted Arrays: Revenge of the Interpolation Search? 2019
// Hugues Hoppe. New Quadric Metric for Simplifying Meshes with Appearance Attributes. 1999
// Hugues Hoppe, Steve Marschner. Efficient Minimization of New Quadric Metric for Simplifying Meshes with Appearance Attributes. 2000
namespace nanite_meshoptimizer_simplifier
{

struct EdgeAdjacency
{
	struct Edge
	{
		unsigned int next;
		unsigned int prev;
	};

	unsigned int* offsets;
	Edge* data;
};

static void prepareEdgeAdjacency(EdgeAdjacency& adjacency, size_t index_count, size_t vertex_count, nanite_meshopt_Allocator& allocator)
{
	adjacency.offsets = allocator.allocate<unsigned int>(vertex_count + 1);
	adjacency.data = allocator.allocate<EdgeAdjacency::Edge>(index_count);
}

static void updateEdgeAdjacency(EdgeAdjacency& adjacency, const unsigned int* indices, size_t index_count, size_t vertex_count, const unsigned int* remap)
{
	size_t face_count = index_count / 3;
	unsigned int* offsets = adjacency.offsets + 1;
	EdgeAdjacency::Edge* data = adjacency.data;

	// fill edge counts
	memset(offsets, 0, vertex_count * sizeof(unsigned int));

	for (size_t i = 0; i < index_count; ++i)
	{
		unsigned int v = remap ? remap[indices[i]] : indices[i];
		assert(v < vertex_count);

		offsets[v]++;
	}

	// fill offset table
	unsigned int offset = 0;

	for (size_t i = 0; i < vertex_count; ++i)
	{
		unsigned int count = offsets[i];
		offsets[i] = offset;
		offset += count;
	}

	assert(offset == index_count);

	// fill edge data
	for (size_t i = 0; i < face_count; ++i)
	{
		unsigned int a = indices[i * 3 + 0], b = indices[i * 3 + 1], c = indices[i * 3 + 2];

		if (remap)
		{
			a = remap[a];
			b = remap[b];
			c = remap[c];
		}

		data[offsets[a]].next = b;
		data[offsets[a]].prev = c;
		offsets[a]++;

		data[offsets[b]].next = c;
		data[offsets[b]].prev = a;
		offsets[b]++;

		data[offsets[c]].next = a;
		data[offsets[c]].prev = b;
		offsets[c]++;
	}

	// finalize offsets
	adjacency.offsets[0] = 0;
	assert(adjacency.offsets[vertex_count] == index_count);
}

struct PositionHasher
{
	const float* vertex_positions;
	size_t vertex_stride_float;
	const unsigned int* sparse_remap;

	size_t hash(unsigned int index) const
	{
		unsigned int ri = sparse_remap ? sparse_remap[index] : index;
		const unsigned int* key = reinterpret_cast<const unsigned int*>(vertex_positions + ri * vertex_stride_float);

		unsigned int x = key[0], y = key[1], z = key[2];

		// replace negative zero with zero
		x = (x == 0x80000000) ? 0 : x;
		y = (y == 0x80000000) ? 0 : y;
		z = (z == 0x80000000) ? 0 : z;

		// scramble bits to make sure that integer coordinates have entropy in lower bits
		x ^= x >> 17;
		y ^= y >> 17;
		z ^= z >> 17;

		// Optimized Spatial Hashing for Collision Detection of Deformable Objects
		return (x * 73856093) ^ (y * 19349663) ^ (z * 83492791);
	}

	bool equal(unsigned int lhs, unsigned int rhs) const
	{
		unsigned int li = sparse_remap ? sparse_remap[lhs] : lhs;
		unsigned int ri = sparse_remap ? sparse_remap[rhs] : rhs;

		const float* lv = vertex_positions + li * vertex_stride_float;
		const float* rv = vertex_positions + ri * vertex_stride_float;

		return lv[0] == rv[0] && lv[1] == rv[1] && lv[2] == rv[2];
	}
};

struct RemapHasher
{
	unsigned int* remap;

	size_t hash(unsigned int id) const
	{
		return id * 0x5bd1e995;
	}

	bool equal(unsigned int lhs, unsigned int rhs) const
	{
		return remap[lhs] == rhs;
	}
};

static size_t hashBuckets2(size_t count)
{
	size_t buckets = 1;
	while (buckets < count + count / 4)
		buckets *= 2;

	return buckets;
}

template <typename T, typename Hash>
static T* hashLookup2(T* table, size_t buckets, const Hash& hash, const T& key, const T& empty)
{
	assert(buckets > 0);
	assert((buckets & (buckets - 1)) == 0);

	size_t hashmod = buckets - 1;
	size_t bucket = hash.hash(key) & hashmod;

	for (size_t probe = 0; probe <= hashmod; ++probe)
	{
		T& item = table[bucket];

		if (item == empty)
			return &item;

		if (hash.equal(item, key))
			return &item;

		// hash collision, quadratic probing
		bucket = (bucket + probe + 1) & hashmod;
	}

	assert(false && "Hash table is full"); // unreachable
	return NULL;
}

static void buildPositionRemap(unsigned int* remap, unsigned int* wedge, const float* vertex_positions_data, size_t vertex_count, size_t vertex_positions_stride, const unsigned int* sparse_remap, nanite_meshopt_Allocator& allocator)
{
	PositionHasher hasher = {vertex_positions_data, vertex_positions_stride / sizeof(float), sparse_remap};

	size_t table_size = hashBuckets2(vertex_count);
	unsigned int* table = allocator.allocate<unsigned int>(table_size);
	memset(table, -1, table_size * sizeof(unsigned int));

	// build forward remap: for each vertex, which other (canonical) vertex does it map to?
	// we use position equivalence for this, and remap vertices to other existing vertices
	for (size_t i = 0; i < vertex_count; ++i)
	{
		unsigned int index = unsigned(i);
		unsigned int* entry = hashLookup2(table, table_size, hasher, index, ~0u);

		if (*entry == ~0u)
			*entry = index;

		remap[index] = *entry;
	}

	allocator.deallocate(table);

	if (!wedge)
		return;

	// build wedge table: for each vertex, which other vertex is the next wedge that also maps to the same vertex?
	// entries in table form a (cyclic) wedge loop per vertex; for manifold vertices, wedge[i] == remap[i] == i
	for (size_t i = 0; i < vertex_count; ++i)
		wedge[i] = unsigned(i);

	for (size_t i = 0; i < vertex_count; ++i)
		if (remap[i] != i)
		{
			unsigned int r = remap[i];

			wedge[i] = wedge[r];
			wedge[r] = unsigned(i);
		}
}

static unsigned int* buildSparseRemap(unsigned int* indices, size_t index_count, size_t vertex_count, size_t* out_vertex_count, nanite_meshopt_Allocator& allocator)
{
	// use a bit set to compute the precise number of unique vertices
	unsigned char* filter = allocator.allocate<unsigned char>((vertex_count + 7) / 8);

	for (size_t i = 0; i < index_count; ++i)
	{
		unsigned int index = indices[i];
		assert(index < vertex_count);
		filter[index / 8] = 0;
	}

	size_t unique = 0;
	for (size_t i = 0; i < index_count; ++i)
	{
		unsigned int index = indices[i];
		unique += (filter[index / 8] & (1 << (index % 8))) == 0;
		filter[index / 8] |= 1 << (index % 8);
	}

	unsigned int* remap = allocator.allocate<unsigned int>(unique);
	size_t offset = 0;

	// temporary map dense => sparse; we allocate it last so that we can deallocate it
	size_t revremap_size = hashBuckets2(unique);
	unsigned int* revremap = allocator.allocate<unsigned int>(revremap_size);
	memset(revremap, -1, revremap_size * sizeof(unsigned int));

	// fill remap, using revremap as a helper, and rewrite indices in the same pass
	RemapHasher hasher = {remap};

	for (size_t i = 0; i < index_count; ++i)
	{
		unsigned int index = indices[i];
		unsigned int* entry = hashLookup2(revremap, revremap_size, hasher, index, ~0u);

		if (*entry == ~0u)
		{
			remap[offset] = index;
			*entry = unsigned(offset);
			offset++;
		}

		indices[i] = *entry;
	}

	allocator.deallocate(revremap);

	assert(offset == unique);
	*out_vertex_count = unique;

	return remap;
}

enum VertexKind
{
	Kind_Manifold, // not on an attribute seam, not on any boundary
	Kind_Border,   // not on an attribute seam, has exactly two open edges
	Kind_Seam,     // on an attribute seam with exactly two attribute seam edges
	Kind_Complex,  // none of the above; these vertices can move as long as all wedges move to the target vertex
	Kind_Fringe,   // complex vertex on a geometric border; can only move to another fringe vertex
	Kind_Locked,   // none of the above; these vertices can't move

	Kind_Count
};

// manifold vertices can collapse onto anything
// border/seam vertices can collapse onto border/seam respectively, or locked
// complex vertices can collapse onto complex/locked
// fringe vertices can only collapse onto fringe vertices; border, manifold and complex vertices can collapse onto them
// a rule of thumb is that collapsing kind A into kind B preserves the kind B in the target vertex
// for example, while we could collapse Complex into Manifold, this would mean the target vertex isn't Manifold anymore
const unsigned char kCanCollapse[Kind_Count][Kind_Count] = {
    {1, 1, 1, 1, 1, 1},
    {0, 1, 0, 0, 1, 1},
    {0, 0, 1, 0, 0, 1},
    {0, 0, 0, 1, 1, 1},
    {0, 0, 0, 0, 1, 0},
    {0, 0, 0, 0, 0, 0},
};

// if a vertex is manifold or seam, adjoining edges are guaranteed to have an opposite edge
// note that for seam edges, the opposite edge isn't present in the attribute-based topology
// but is present if you consider a position-only mesh variant
// while many complex collapses have the opposite edge, since complex vertices collapse to the
// same wedge, keeping opposite edges separate improves the quality by considering both targets
const unsigned char kHasOpposite[Kind_Count][Kind_Count] = {
    {1, 1, 1, 1, 1, 1},
    {1, 0, 1, 0, 0, 0},
    {1, 1, 1, 0, 0, 1},
    {1, 0, 0, 0, 0, 0},
    {1, 0, 0, 0, 0, 0},
    {1, 0, 1, 0, 0, 0},
};

static bool hasEdge(const EdgeAdjacency& adjacency, unsigned int a, unsigned int b)
{
	unsigned int count = adjacency.offsets[a + 1] - adjacency.offsets[a];
	const EdgeAdjacency::Edge* edges = adjacency.data + adjacency.offsets[a];

	for (size_t i = 0; i < count; ++i)
		if (edges[i].next == b)
			return true;

	return false;
}

static bool hasEdge(const EdgeAdjacency& adjacency, unsigned int a, unsigned int b, const unsigned int* remap, const unsigned int* wedge)
{
	unsigned int v = a;

	do
	{
		unsigned int count = adjacency.offsets[v + 1] - adjacency.offsets[v];
		const EdgeAdjacency::Edge* edges = adjacency.data + adjacency.offsets[v];

		for (size_t i = 0; i < count; ++i)
			if (remap[edges[i].next] == remap[b])
				return true;

		v = wedge[v];
	} while (v != a);

	return false;
}

static void classifyVertices(unsigned char* result, unsigned int* loop, unsigned int* loopback, size_t vertex_count, const EdgeAdjacency& adjacency, const unsigned int* remap, const unsigned int* wedge, const unsigned char* vertex_lock, const unsigned int* sparse_remap, unsigned int options)
{
	memset(loop, -1, vertex_count * sizeof(unsigned int));
	memset(loopback, -1, vertex_count * sizeof(unsigned int));

	// incoming & outgoing open edges: ~0u if no open edges, i if there are more than 1
	// note that this is the same data as required in loop[] arrays; loop[] data is only used for border/seam by default
	// in permissive mode we also use it to guide complex-complex collapses, so we fill it for all vertices
	unsigned int* openinc = loopback;
	unsigned int* openout = loop;

	for (size_t i = 0; i < vertex_count; ++i)
	{
		unsigned int vertex = unsigned(i);

		unsigned int count = adjacency.offsets[vertex + 1] - adjacency.offsets[vertex];
		const EdgeAdjacency::Edge* edges = adjacency.data + adjacency.offsets[vertex];

		for (size_t j = 0; j < count; ++j)
		{
			unsigned int target = edges[j].next;

			if (target == vertex)
			{
				// degenerate triangles have two distinct edges instead of three, and the self edge
				// is bi-directional by definition; this can break border/seam classification by "closing"
				// the open edge from another triangle and falsely marking the vertex as manifold
				// instead we mark the vertex as having >1 open edges which turns it into locked/complex
				openinc[vertex] = openout[vertex] = vertex;
			}
			else if (!hasEdge(adjacency, target, vertex))
			{
				openinc[target] = (openinc[target] == ~0u) ? vertex : target;
				openout[vertex] = (openout[vertex] == ~0u) ? target : vertex;
			}
		}
	}

	for (size_t i = 0; i < vertex_count; ++i)
	{
		if (remap[i] == i)
		{
			if (wedge[i] == i)
			{
				// no attribute seam, need to check if it's manifold
				unsigned int openi = openinc[i], openo = openout[i];

				// note: we classify any vertices with no open edges as manifold
				// this is technically incorrect - if 4 triangles share an edge, we'll classify vertices as manifold
				// it's unclear if this is a problem in practice
				if (openi == ~0u && openo == ~0u)
				{
					result[i] = Kind_Manifold;
				}
				else if (openi != ~0u && openo != ~0u && remap[openi] == remap[openo] && openi != i)
				{
					// classify half-seams as seams (the branch below would mis-classify them as borders)
					// half-seam is a single vertex that connects to both vertices of a potential seam
					// treating these as seams allows collapsing the "full" seam vertex onto them
					result[i] = Kind_Seam;
				}
				else if (openi != i && openo != i)
				{
					result[i] = Kind_Border;
				}
				else
				{
					result[i] = Kind_Locked;
				}
			}
			else if (wedge[wedge[i]] == i)
			{
				// attribute seam; need to distinguish between Seam and Locked
				unsigned int w = wedge[i];
				unsigned int openiv = openinc[i], openov = openout[i];
				unsigned int openiw = openinc[w], openow = openout[w];

				// seam should have one open half-edge for each vertex, and the edges need to "connect" - point to the same vertex post-remap
				if (openiv != ~0u && openiv != i && openov != ~0u && openov != i &&
				    openiw != ~0u && openiw != w && openow != ~0u && openow != w &&
				    remap[openiv] == remap[openow] && remap[openov] == remap[openiw] && remap[openiv] != remap[openov])
				{
					result[i] = Kind_Seam;
				}
				else
				{
					// mismatched seam endpoints or disconnected seam; we don't have classification available
					result[i] = Kind_Locked;
				}
			}
			else
			{
				// more than one vertex maps to this one; we don't have classification available
				result[i] = Kind_Locked;
			}
		}
		else
		{
			assert(remap[i] < i);

			result[i] = result[remap[i]];
		}
	}

	if (options & nanite_meshopt_SimplifyPermissive)
		for (size_t i = 0; i < vertex_count; ++i)
			if (result[i] == Kind_Seam || result[i] == Kind_Locked)
			{
				if (remap[i] != i)
				{
					// only process primary vertices; wedges will be updated to match the primary vertex
					result[i] = result[remap[i]];
					continue;
				}

				unsigned int v = unsigned(i);

				// vertex_lock may protect any wedge, not just the primary vertex, so we switch to complex only if no wedges are protected
				bool protect = false;
				do
				{
					unsigned int rv = sparse_remap ? sparse_remap[v] : v;
					protect |= vertex_lock && (vertex_lock[rv] & nanite_meshopt_SimplifyVertex_Protect) != 0;
					v = wedge[v];
				} while (v != i);

				// check if any adjoining edge doesn't have an opposite edge (indicating vertex is on the border)
				bool border = false;
				do
				{
					const EdgeAdjacency::Edge* edges = &adjacency.data[adjacency.offsets[v]];
					size_t count = adjacency.offsets[v + 1] - adjacency.offsets[v];

					for (size_t j = 0; j < count; ++j)
						border |= !hasEdge(adjacency, edges[j].next, v, remap, wedge);
					v = wedge[v];
				} while (v != i);

				// border vertices with attribute discontinuities can only collapse along the border, so they need a separate tagging
				result[i] = protect ? result[i] : (unsigned char)(border ? Kind_Fringe : Kind_Complex);
			}

	if (vertex_lock)
	{
		// vertex_lock may lock any wedge, not just the primary vertex, so we need to lock the primary vertex and relock any wedges
		for (size_t i = 0; i < vertex_count; ++i)
		{
			unsigned int ri = sparse_remap ? sparse_remap[i] : unsigned(i);

			if (vertex_lock[ri] & nanite_meshopt_SimplifyVertex_Lock)
				result[remap[i]] = Kind_Locked;
		}

		for (size_t i = 0; i < vertex_count; ++i)
			if (result[remap[i]] == Kind_Locked)
				result[i] = Kind_Locked;
	}

	if (options & nanite_meshopt_SimplifyLockBorder)
		for (size_t i = 0; i < vertex_count; ++i)
			if (result[i] == Kind_Border || result[i] == Kind_Fringe)
				result[i] = Kind_Locked;
}

struct Vector3
{
	float x, y, z;
};

static float rescalePositions(Vector3* result, const float* vertex_positions_data, size_t vertex_count, size_t vertex_positions_stride, const unsigned int* sparse_remap = NULL, float* out_offset = NULL)
{
	size_t vertex_stride_float = vertex_positions_stride / sizeof(float);

	float minv[3] = {FLT_MAX, FLT_MAX, FLT_MAX};
	float maxv[3] = {-FLT_MAX, -FLT_MAX, -FLT_MAX};

	for (size_t i = 0; i < vertex_count; ++i)
	{
		unsigned int ri = sparse_remap ? sparse_remap[i] : unsigned(i);
		const float* v = vertex_positions_data + ri * vertex_stride_float;

		if (result)
		{
			result[i].x = v[0];
			result[i].y = v[1];
			result[i].z = v[2];
		}

		for (int j = 0; j < 3; ++j)
		{
			float vj = v[j];

			minv[j] = minv[j] > vj ? vj : minv[j];
			maxv[j] = maxv[j] < vj ? vj : maxv[j];
		}
	}

	float extent = 0.f;

	extent = (maxv[0] - minv[0]) < extent ? extent : (maxv[0] - minv[0]);
	extent = (maxv[1] - minv[1]) < extent ? extent : (maxv[1] - minv[1]);
	extent = (maxv[2] - minv[2]) < extent ? extent : (maxv[2] - minv[2]);

	if (result)
	{
		float scale = extent == 0 ? 0.f : 1.f / extent;

		for (size_t i = 0; i < vertex_count; ++i)
		{
			result[i].x = (result[i].x - minv[0]) * scale;
			result[i].y = (result[i].y - minv[1]) * scale;
			result[i].z = (result[i].z - minv[2]) * scale;
		}
	}

	if (out_offset)
	{
		out_offset[0] = minv[0];
		out_offset[1] = minv[1];
		out_offset[2] = minv[2];
	}

	return extent;
}

static void rescaleAttributes(float* result, const float* vertex_attributes_data, size_t vertex_count, size_t vertex_attributes_stride, const float* attribute_weights, size_t attribute_count, const unsigned int* attribute_remap, const unsigned int* sparse_remap)
{
	size_t vertex_attributes_stride_float = vertex_attributes_stride / sizeof(float);

	for (size_t i = 0; i < vertex_count; ++i)
	{
		unsigned int ri = sparse_remap ? sparse_remap[i] : unsigned(i);

		for (size_t k = 0; k < attribute_count; ++k)
		{
			unsigned int rk = attribute_remap[k];
			float a = vertex_attributes_data[ri * vertex_attributes_stride_float + rk];

			result[i * attribute_count + k] = a * attribute_weights[rk];
		}
	}
}

static void finalizeVertices(float* vertex_positions_data, size_t vertex_positions_stride, float* vertex_attributes_data, size_t vertex_attributes_stride, const float* attribute_weights, size_t attribute_count, size_t vertex_count, const Vector3* vertex_positions, const float* vertex_attributes, const unsigned int* sparse_remap, const unsigned int* attribute_remap, float vertex_scale, const float* vertex_offset, const unsigned char* vertex_kind, const unsigned char* vertex_update, const unsigned char* vertex_lock)
{
	size_t vertex_positions_stride_float = vertex_positions_stride / sizeof(float);
	size_t vertex_attributes_stride_float = vertex_attributes_stride / sizeof(float);

	for (size_t i = 0; i < vertex_count; ++i)
	{
		if (!vertex_update[i])
			continue;

		unsigned int ri = sparse_remap ? sparse_remap[i] : unsigned(i);

		// updating externally locked vertices is not allowed
		if (vertex_lock && (vertex_lock[ri] & nanite_meshopt_SimplifyVertex_Lock) != 0)
			continue;

		// moving locked vertices may result in floating point drift
		if (vertex_kind[i] != Kind_Locked)
		{
			const Vector3& p = vertex_positions[i];
			float* v = vertex_positions_data + ri * vertex_positions_stride_float;

			v[0] = p.x * vertex_scale + vertex_offset[0];
			v[1] = p.y * vertex_scale + vertex_offset[1];
			v[2] = p.z * vertex_scale + vertex_offset[2];
		}

		if (attribute_count)
		{
			const float* sa = vertex_attributes + i * attribute_count;
			float* va = vertex_attributes_data + ri * vertex_attributes_stride_float;

			for (size_t k = 0; k < attribute_count; ++k)
			{
				unsigned int rk = attribute_remap[k];

				va[rk] = sa[k] / attribute_weights[rk];
			}
		}
	}
}

static const size_t kMaxAttributes = 32;

struct Quadric
{
	// a00*x^2 + a11*y^2 + a22*z^2 + 2*a10*xy + 2*a20*xz + 2*a21*yz + 2*b0*x + 2*b1*y + 2*b2*z + c
	float a00, a11, a22;
	float a10, a20, a21;
	float b0, b1, b2, c;
	float w;
};

struct QuadricGrad
{
	// gx*x + gy*y + gz*z + gw
	float gx, gy, gz, gw;
};

struct Reservoir
{
	float x, y, z;
	float r, g, b;
	float w;
};

struct Collapse
{
	unsigned int v0;
	unsigned int v1;

	union
	{
		unsigned int bidi;
		float error;
		unsigned int errorui;
	};
};

static float normalize(Vector3& v)
{
	float length = sqrtf(v.x * v.x + v.y * v.y + v.z * v.z);

	if (length > 0)
	{
		v.x /= length;
		v.y /= length;
		v.z /= length;
	}

	return length;
}

static void quadricAdd(Quadric& Q, const Quadric& R)
{
	Q.a00 += R.a00;
	Q.a11 += R.a11;
	Q.a22 += R.a22;
	Q.a10 += R.a10;
	Q.a20 += R.a20;
	Q.a21 += R.a21;
	Q.b0 += R.b0;
	Q.b1 += R.b1;
	Q.b2 += R.b2;
	Q.c += R.c;
	Q.w += R.w;
}

static void quadricAdd(QuadricGrad& G, const QuadricGrad& R)
{
	G.gx += R.gx;
	G.gy += R.gy;
	G.gz += R.gz;
	G.gw += R.gw;
}

static void quadricAdd(QuadricGrad* G, const QuadricGrad* R, size_t attribute_count)
{
	for (size_t k = 0; k < attribute_count; ++k)
	{
		G[k].gx += R[k].gx;
		G[k].gy += R[k].gy;
		G[k].gz += R[k].gz;
		G[k].gw += R[k].gw;
	}
}

static float quadricEval(const Quadric& Q, const Vector3& v)
{
	float rx = (Q.b0 + Q.a10 * v.y) * 2.f;
	float ry = (Q.b1 + Q.a21 * v.z) * 2.f;
	float rz = (Q.b2 + Q.a20 * v.x) * 2.f;

	rx += Q.a00 * v.x;
	ry += Q.a11 * v.y;
	rz += Q.a22 * v.z;

	return Q.c + rx * v.x + ry * v.y + rz * v.z;
}

static float quadricError(const Quadric& Q, const Vector3& v)
{
	float r = quadricEval(Q, v);
	float s = Q.w == 0.f ? 0.f : 1.f / Q.w;

	return fabsf(r) * s;
}

static float quadricError(const Quadric& Q, const QuadricGrad* G, size_t attribute_count, const Vector3& v, const float* va, bool clamped)
{
	float r = quadricEval(Q, v);

	// see quadricFromAttributes for general derivation; here we need to add the parts of (eval(pos) - attr)^2 that depend on attr
	for (size_t k = 0; k < attribute_count; ++k)
	{
		float a = va[k];
		float g = v.x * G[k].gx + v.y * G[k].gy + v.z * G[k].gz + G[k].gw;

		r += a * (a * Q.w - 2 * g);
	}

	// note: unlike position error, we do not normalize by Q.w to retain edge scaling as described in quadricFromAttributes
	// we do support clamping, with the error limited to the cumulative weight (= area), which makes perceptual error map to position error more closely
	float e = fabsf(r);
	return clamped ? (e < Q.w ? e : Q.w) : e;
}

static void quadricFromPlane(Quadric& Q, float a, float b, float c, float d, float w)
{
	float aw = a * w;
	float bw = b * w;
	float cw = c * w;
	float dw = d * w;

	Q.a00 = a * aw;
	Q.a11 = b * bw;
	Q.a22 = c * cw;
	Q.a10 = a * bw;
	Q.a20 = a * cw;
	Q.a21 = b * cw;
	Q.b0 = a * dw;
	Q.b1 = b * dw;
	Q.b2 = c * dw;
	Q.c = d * dw;
	Q.w = w;
}

static void quadricFromPoint(Quadric& Q, float x, float y, float z, float w)
{
	Q.a00 = Q.a11 = Q.a22 = w;
	Q.a10 = Q.a20 = Q.a21 = 0;
	Q.b0 = -x * w;
	Q.b1 = -y * w;
	Q.b2 = -z * w;
	Q.c = (x * x + y * y + z * z) * w;
	Q.w = w;
}

static void quadricFromTriangle(Quadric& Q, const Vector3& p0, const Vector3& p1, const Vector3& p2, float weight)
{
	Vector3 p10 = {p1.x - p0.x, p1.y - p0.y, p1.z - p0.z};
	Vector3 p20 = {p2.x - p0.x, p2.y - p0.y, p2.z - p0.z};

	// normal = cross(p1 - p0, p2 - p0)
	Vector3 normal = {p10.y * p20.z - p10.z * p20.y, p10.z * p20.x - p10.x * p20.z, p10.x * p20.y - p10.y * p20.x};
	float area = normalize(normal);

	float distance = normal.x * p0.x + normal.y * p0.y + normal.z * p0.z;

	// we use sqrtf(area) so that the error is scaled linearly; this tends to improve silhouettes
	quadricFromPlane(Q, normal.x, normal.y, normal.z, -distance, sqrtf(area) * weight);
}

static void quadricFromTriangleEdge(Quadric& Q, const Vector3& p0, const Vector3& p1, const Vector3& p2, float weight)
{
	Vector3 p10 = {p1.x - p0.x, p1.y - p0.y, p1.z - p0.z};

	// edge length; keep squared length around for projection correction
	float lengthsq = p10.x * p10.x + p10.y * p10.y + p10.z * p10.z;
	float length = sqrtf(lengthsq);

	// p20p = length of projection of p2-p0 onto p1-p0; note that p10 is unnormalized so we need to correct it later
	Vector3 p20 = {p2.x - p0.x, p2.y - p0.y, p2.z - p0.z};
	float p20p = p20.x * p10.x + p20.y * p10.y + p20.z * p10.z;

	// perp = perpendicular vector from p2 to line segment p1-p0
	// note: since p10 is unnormalized we need to correct the projection; we scale p20 instead to take advantage of normalize below
	Vector3 perp = {p20.x * lengthsq - p10.x * p20p, p20.y * lengthsq - p10.y * p20p, p20.z * lengthsq - p10.z * p20p};
	normalize(perp);

	float distance = perp.x * p0.x + perp.y * p0.y + perp.z * p0.z;

	// note: the weight is scaled linearly with edge length; this has to match the triangle weight
	quadricFromPlane(Q, perp.x, perp.y, perp.z, -distance, length * weight);
}

static void quadricFromAttributes(Quadric& Q, QuadricGrad* G, const Vector3& p0, const Vector3& p1, const Vector3& p2, const float* va0, const float* va1, const float* va2, size_t attribute_count)
{
	// for each attribute we want to encode the following function into the quadric:
	// (eval(pos) - attr)^2
	// where eval(pos) interpolates attribute across the triangle like so:
	// eval(pos) = pos.x * gx + pos.y * gy + pos.z * gz + gw
	// where gx/gy/gz/gw are gradients
	Vector3 p10 = {p1.x - p0.x, p1.y - p0.y, p1.z - p0.z};
	Vector3 p20 = {p2.x - p0.x, p2.y - p0.y, p2.z - p0.z};

	// normal = cross(p1 - p0, p2 - p0)
	Vector3 normal = {p10.y * p20.z - p10.z * p20.y, p10.z * p20.x - p10.x * p20.z, p10.x * p20.y - p10.y * p20.x};
	float area = sqrtf(normal.x * normal.x + normal.y * normal.y + normal.z * normal.z) * 0.5f;

	// quadric is weighted with the square of edge length (= area)
	// this equalizes the units with the positional error (which, after normalization, is a square of distance)
	// as a result, a change in weighted attribute of 1 along distance d is approximately equivalent to a change in position of d
	float w = area;

	// we compute gradients using barycentric coordinates; barycentric coordinates can be computed as follows:
	// v = (d11 * d20 - d01 * d21) / denom
	// w = (d00 * d21 - d01 * d20) / denom
	// u = 1 - v - w
	// here v0, v1 are triangle edge vectors, v2 is a vector from point to triangle corner, and dij = dot(vi, vj)
	// note: v2 and d20/d21 can not be evaluated here as v2 is effectively an unknown variable; we need these only as variables for derivation of gradients
	const Vector3& v0 = p10;
	const Vector3& v1 = p20;
	float d00 = v0.x * v0.x + v0.y * v0.y + v0.z * v0.z;
	float d01 = v0.x * v1.x + v0.y * v1.y + v0.z * v1.z;
	float d11 = v1.x * v1.x + v1.y * v1.y + v1.z * v1.z;
	float denom = d00 * d11 - d01 * d01;
	float denomr = denom == 0 ? 0.f : 1.f / denom;

	// precompute gradient factors
	// these are derived by directly computing derivative of eval(pos) = a0 * u + a1 * v + a2 * w and factoring out expressions that are shared between attributes
	float gx1 = (d11 * v0.x - d01 * v1.x) * denomr;
	float gx2 = (d00 * v1.x - d01 * v0.x) * denomr;
	float gy1 = (d11 * v0.y - d01 * v1.y) * denomr;
	float gy2 = (d00 * v1.y - d01 * v0.y) * denomr;
	float gz1 = (d11 * v0.z - d01 * v1.z) * denomr;
	float gz2 = (d00 * v1.z - d01 * v0.z) * denomr;

	memset(&Q, 0, sizeof(Quadric));

	Q.w = w;

	for (size_t k = 0; k < attribute_count; ++k)
	{
		float a0 = va0[k], a1 = va1[k], a2 = va2[k];

		// compute gradient of eval(pos) for x/y/z/w
		// the formulas below are obtained by directly computing derivative of eval(pos) = a0 * u + a1 * v + a2 * w
		float gx = gx1 * (a1 - a0) + gx2 * (a2 - a0);
		float gy = gy1 * (a1 - a0) + gy2 * (a2 - a0);
		float gz = gz1 * (a1 - a0) + gz2 * (a2 - a0);
		float gw = a0 - p0.x * gx - p0.y * gy - p0.z * gz;

		// quadric encodes (eval(pos)-attr)^2; this means that the resulting expansion needs to compute, for example, pos.x * pos.y * K
		// since quadrics already encode factors for pos.x * pos.y, we can accumulate almost everything in basic quadric fields
		// note: for simplicity we scale all factors by weight here instead of outside the loop
		Q.a00 += w * (gx * gx);
		Q.a11 += w * (gy * gy);
		Q.a22 += w * (gz * gz);

		Q.a10 += w * (gy * gx);
		Q.a20 += w * (gz * gx);
		Q.a21 += w * (gz * gy);

		Q.b0 += w * (gx * gw);
		Q.b1 += w * (gy * gw);
		Q.b2 += w * (gz * gw);

		Q.c += w * (gw * gw);

		// the only remaining sum components are ones that depend on attr; these will be added during error evaluation, see quadricError
		G[k].gx = w * gx;
		G[k].gy = w * gy;
		G[k].gz = w * gz;
		G[k].gw = w * gw;
	}
}

static void quadricVolumeGradient(QuadricGrad& G, const Vector3& p0, const Vector3& p1, const Vector3& p2)
{
	Vector3 p10 = {p1.x - p0.x, p1.y - p0.y, p1.z - p0.z};
	Vector3 p20 = {p2.x - p0.x, p2.y - p0.y, p2.z - p0.z};

	// normal = cross(p1 - p0, p2 - p0)
	Vector3 normal = {p10.y * p20.z - p10.z * p20.y, p10.z * p20.x - p10.x * p20.z, p10.x * p20.y - p10.y * p20.x};
	float area = normalize(normal) * 0.5f;

	G.gx = normal.x * area;
	G.gy = normal.y * area;
	G.gz = normal.z * area;
	G.gw = (-p0.x * normal.x - p0.y * normal.y - p0.z * normal.z) * area;
}

static bool quadricSolve(Vector3& p, const Quadric& Q, const QuadricGrad& GV)
{
	// solve A*p = -b where A is the quadric matrix and b is the linear term
	float a00 = Q.a00, a11 = Q.a11, a22 = Q.a22;
	float a10 = Q.a10, a20 = Q.a20, a21 = Q.a21;
	float x0 = -Q.b0, x1 = -Q.b1, x2 = -Q.b2;

	float eps = 1e-6f * Q.w;

	// LDL decomposition: A = LDL^T
	float d0 = a00;
	float l10 = a10 / d0;
	float l20 = a20 / d0;

	float d1 = a11 - a10 * l10;
	float dl21 = a21 - a20 * l10;
	float l21 = dl21 / d1;

	float d2 = a22 - a20 * l20 - dl21 * l21;

	// solve L*y = x
	float y0 = x0;
	float y1 = x1 - l10 * y0;
	float y2 = x2 - l20 * y0 - l21 * y1;

	// solve D*z = y
	float z0 = y0 / d0;
	float z1 = y1 / d1;
	float z2 = y2 / d2;

	// augment system with linear constraint GV using Lagrange multiplier
	float a30 = GV.gx, a31 = GV.gy, a32 = GV.gz;
	float x3 = -GV.gw;

	float l30 = a30 / d0;
	float dl31 = a31 - a30 * l10;
	float l31 = dl31 / d1;
	float dl32 = a32 - a30 * l20 - dl31 * l21;
	float l32 = dl32 / d2;
	float d3 = 0.f - a30 * l30 - dl31 * l31 - dl32 * l32;

	float y3 = x3 - l30 * y0 - l31 * y1 - l32 * y2;
	float z3 = fabsf(d3) > eps ? y3 / d3 : 0.f; // if d3 is zero, we can ignore the constraint

	// substitute L^T*p = z
	float lambda = z3;
	float pz = z2 - l32 * lambda;
	float py = z1 - l21 * pz - l31 * lambda;
	float px = z0 - l10 * py - l20 * pz - l30 * lambda;

	p.x = px;
	p.y = py;
	p.z = pz;

	return fabsf(d0) > eps && fabsf(d1) > eps && fabsf(d2) > eps;
}

static void quadricReduceAttributes(Quadric& Q, const Quadric& A, const QuadricGrad* G, size_t attribute_count)
{
	// update vertex quadric with attribute quadric; multiply by vertex weight to minimize normalized error
	Q.a00 += A.a00 * Q.w;
	Q.a11 += A.a11 * Q.w;
	Q.a22 += A.a22 * Q.w;
	Q.a10 += A.a10 * Q.w;
	Q.a20 += A.a20 * Q.w;
	Q.a21 += A.a21 * Q.w;
	Q.b0 += A.b0 * Q.w;
	Q.b1 += A.b1 * Q.w;
	Q.b2 += A.b2 * Q.w;

	float iaw = A.w == 0 ? 0.f : Q.w / A.w;

	// update linear system based on attribute gradients (BB^T/a)
	for (size_t k = 0; k < attribute_count; ++k)
	{
		const QuadricGrad& g = G[k];

		Q.a00 -= (g.gx * g.gx) * iaw;
		Q.a11 -= (g.gy * g.gy) * iaw;
		Q.a22 -= (g.gz * g.gz) * iaw;
		Q.a10 -= (g.gx * g.gy) * iaw;
		Q.a20 -= (g.gx * g.gz) * iaw;
		Q.a21 -= (g.gy * g.gz) * iaw;

		Q.b0 -= (g.gx * g.gw) * iaw;
		Q.b1 -= (g.gy * g.gw) * iaw;
		Q.b2 -= (g.gz * g.gw) * iaw;
	}
}

static void fillFaceQuadrics(Quadric* vertex_quadrics, QuadricGrad* volume_gradients, const unsigned int* indices, size_t index_count, const Vector3* vertex_positions, const unsigned int* remap)
{
	for (size_t i = 0; i < index_count; i += 3)
	{
		unsigned int i0 = indices[i + 0];
		unsigned int i1 = indices[i + 1];
		unsigned int i2 = indices[i + 2];

		Quadric Q;
		quadricFromTriangle(Q, vertex_positions[i0], vertex_positions[i1], vertex_positions[i2], 1.f);

		quadricAdd(vertex_quadrics[remap[i0]], Q);
		quadricAdd(vertex_quadrics[remap[i1]], Q);
		quadricAdd(vertex_quadrics[remap[i2]], Q);

		if (volume_gradients)
		{
			QuadricGrad GV;
			quadricVolumeGradient(GV, vertex_positions[i0], vertex_positions[i1], vertex_positions[i2]);

			quadricAdd(volume_gradients[remap[i0]], GV);
			quadricAdd(volume_gradients[remap[i1]], GV);
			quadricAdd(volume_gradients[remap[i2]], GV);
		}
	}
}

static void fillVertexQuadrics(Quadric* vertex_quadrics, const Vector3* vertex_positions, size_t vertex_count, const unsigned int* remap, const unsigned char* vertex_lock, const unsigned int* sparse_remap, unsigned int options)
{
	// by default, we use a very small weight to improve triangulation and numerical stability without affecting the shape or error
	float factor = (options & nanite_meshopt_SimplifyRegularizeLight) ? 1e-2f : ((options & nanite_meshopt_SimplifyRegularize) ? 1e-1f : 1e-7f);

	for (size_t i = 0; i < vertex_count; ++i)
	{
		if (remap[i] != i)
			continue;

		// increase regularization weight for vertices marked as priority; for now we only examine the primary vertex
		unsigned int ri = sparse_remap ? sparse_remap[i] : unsigned(i);
		bool priority = vertex_lock && (vertex_lock[ri] & nanite_meshopt_SimplifyVertex_Priority) != 0;

		const Vector3& p = vertex_positions[i];
		float w = vertex_quadrics[i].w * (priority ? 1.0f : factor);

		Quadric Q;
		quadricFromPoint(Q, p.x, p.y, p.z, w);

		quadricAdd(vertex_quadrics[i], Q);
	}
}

static void fillEdgeQuadrics(Quadric* vertex_quadrics, const unsigned int* indices, size_t index_count, const Vector3* vertex_positions, const unsigned int* remap, const unsigned char* vertex_kind, const unsigned int* loop, const unsigned int* loopback)
{
	for (size_t i = 0; i < index_count; i += 3)
	{
		static const int next[4] = {1, 2, 0, 1};

		for (int e = 0; e < 3; ++e)
		{
			unsigned int i0 = indices[i + e];
			unsigned int i1 = indices[i + next[e]];

			unsigned char k0 = vertex_kind[i0];
			unsigned char k1 = vertex_kind[i1];

			// early out: manifold vertices never lie on a border
			if (k0 == Kind_Manifold || k1 == Kind_Manifold)
				continue;

			// one of the vertices must be border/seam/fringe; additional checks help validate the border
			if (k0 != Kind_Border && k0 != Kind_Seam && k0 != Kind_Fringe && k1 != Kind_Border && k1 != Kind_Seam && k1 != Kind_Fringe)
				continue;

			// if i0/i1 are border/seam we check if they are on the same edge loop
			// note that we need to add the error even for edges that connect e.g. border & locked
			// if we don't do that, the adjacent border->border edge won't have correct errors for corners
			if ((k0 == Kind_Border || k0 == Kind_Seam) && loop[i0] != i1)
				continue;

			if ((k1 == Kind_Border || k1 == Kind_Seam) && loopback[i1] != i0)
				continue;

			// fringe vertices don't have proper edge loops, so we need to add edge quadrics to fringe-fringe or fringe-locked edges
			// note that border-fringe edges are still processed, guarded by the loop check above
			if ((k0 == Kind_Fringe || k1 == Kind_Fringe) && (k0 == Kind_Complex || k1 == Kind_Complex))
				continue;

			unsigned int i2 = indices[i + next[e + 1]];

			// we try hard to maintain border edge geometry; seam edges can move more freely
			// due to topological restrictions on collapses, seam quadrics slightly improve collapse structure but aren't critical
			const float kEdgeWeightSeam = 0.5f; // applied twice due to opposite edges
			const float kEdgeWeightBorder = 10.f;

			float edgeWeight = (k0 == Kind_Seam || k1 == Kind_Seam) ? kEdgeWeightSeam : kEdgeWeightBorder;

			Quadric Q;
			quadricFromTriangleEdge(Q, vertex_positions[i0], vertex_positions[i1], vertex_positions[i2], edgeWeight);

			Quadric QT;
			quadricFromTriangle(QT, vertex_positions[i0], vertex_positions[i1], vertex_positions[i2], edgeWeight);

			// mix edge quadric with triangle quadric to stabilize collapses in both directions; both quadrics inherit edge weight so that their error is added
			QT.w = 0;
			quadricAdd(Q, QT);

			quadricAdd(vertex_quadrics[remap[i0]], Q);
			quadricAdd(vertex_quadrics[remap[i1]], Q);
		}
	}
}

static unsigned int oppositeVertex(const EdgeAdjacency& adjacency, unsigned int a, unsigned int b, const unsigned int* remap, const unsigned int* wedge)
{
	unsigned int v = a;
	unsigned int r = ~0u;

	do
	{
		unsigned int count = adjacency.offsets[v + 1] - adjacency.offsets[v];
		const EdgeAdjacency::Edge* edges = adjacency.data + adjacency.offsets[v];

		for (size_t i = 0; i < count; ++i)
			if (remap[edges[i].next] == remap[b])
				r = (r == ~0u) ? edges[i].prev : a;

		v = wedge[v];
	} while (v != a);

	// we only return the opposite vertex if it's unique
	return r == a ? ~0u : r;
}

static void fillFoldQuadrics(Quadric* vertex_quadrics, const EdgeAdjacency& adjacency, const Vector3* vertex_positions, size_t vertex_count, const unsigned int* remap, const unsigned int* wedge)
{
	for (size_t i0 = 0; i0 < vertex_count; ++i0)
		for (unsigned int i = adjacency.offsets[i0]; i < adjacency.offsets[i0 + 1]; ++i)
		{
			unsigned int i1 = adjacency.data[i].next;
			unsigned int i2 = adjacency.data[i].prev;

			// since we only process paired edges each edge should occur twice; skip redundant edges
			if (remap[i1] > remap[i0])
				continue;

			unsigned int i3 = oppositeVertex(adjacency, i1, unsigned(i0), remap, wedge);

			if (i3 == ~0u)
				continue;

			Vector3 p10 = {vertex_positions[i1].x - vertex_positions[i0].x, vertex_positions[i1].y - vertex_positions[i0].y, vertex_positions[i1].z - vertex_positions[i0].z};
			Vector3 p20 = {vertex_positions[i2].x - vertex_positions[i0].x, vertex_positions[i2].y - vertex_positions[i0].y, vertex_positions[i2].z - vertex_positions[i0].z};
			Vector3 p30 = {vertex_positions[i3].x - vertex_positions[i0].x, vertex_positions[i3].y - vertex_positions[i0].y, vertex_positions[i3].z - vertex_positions[i0].z};

			Vector3 normal = {p10.y * p20.z - p10.z * p20.y, p10.z * p20.x - p10.x * p20.z, p10.x * p20.y - p10.y * p20.x};
			Vector3 opposite = {p30.y * p10.z - p30.z * p10.y, p30.z * p10.x - p30.x * p10.z, p30.x * p10.y - p30.y * p10.x};
			float nl = sqrtf(normal.x * normal.x + normal.y * normal.y + normal.z * normal.z);
			float ol = sqrtf(opposite.x * opposite.x + opposite.y * opposite.y + opposite.z * opposite.z);

			// identify folds by checking dihedral angle against a somewhat arbitrary ~30 degree cutoff
			if (normal.x * opposite.x + normal.y * opposite.y + normal.z * opposite.z >= -0.85f * nl * ol)
				continue;

			// use both triangles for symmetry since we won't visit this edge again
			Quadric Q, QO;
			quadricFromTriangleEdge(Q, vertex_positions[i0], vertex_positions[i1], vertex_positions[i2], 1.f);
			quadricFromTriangleEdge(QO, vertex_positions[i0], vertex_positions[i1], vertex_positions[i3], 1.f);
			quadricAdd(Q, QO);

			quadricAdd(vertex_quadrics[remap[i0]], Q);
			quadricAdd(vertex_quadrics[remap[i1]], Q);
		}
}

static void fillAttributeQuadrics(Quadric* attribute_quadrics, QuadricGrad* attribute_gradients, const unsigned int* indices, size_t index_count, const Vector3* vertex_positions, const float* vertex_attributes, size_t attribute_count)
{
	for (size_t i = 0; i < index_count; i += 3)
	{
		unsigned int i0 = indices[i + 0];
		unsigned int i1 = indices[i + 1];
		unsigned int i2 = indices[i + 2];

		Quadric QA;
		QuadricGrad G[kMaxAttributes];
		quadricFromAttributes(QA, G, vertex_positions[i0], vertex_positions[i1], vertex_positions[i2], &vertex_attributes[i0 * attribute_count], &vertex_attributes[i1 * attribute_count], &vertex_attributes[i2 * attribute_count], attribute_count);

		quadricAdd(attribute_quadrics[i0], QA);
		quadricAdd(attribute_quadrics[i1], QA);
		quadricAdd(attribute_quadrics[i2], QA);

		quadricAdd(&attribute_gradients[i0 * attribute_count], G, attribute_count);
		quadricAdd(&attribute_gradients[i1 * attribute_count], G, attribute_count);
		quadricAdd(&attribute_gradients[i2 * attribute_count], G, attribute_count);
	}
}

// does triangle ABC flip when C is replaced with D?
static bool hasTriangleFlip(const Vector3& a, const Vector3& b, const Vector3& c, const Vector3& d)
{
	Vector3 eb = {b.x - a.x, b.y - a.y, b.z - a.z};
	Vector3 ec = {c.x - a.x, c.y - a.y, c.z - a.z};
	Vector3 ed = {d.x - a.x, d.y - a.y, d.z - a.z};

	Vector3 nbc = {eb.y * ec.z - eb.z * ec.y, eb.z * ec.x - eb.x * ec.z, eb.x * ec.y - eb.y * ec.x};
	Vector3 nbd = {eb.y * ed.z - eb.z * ed.y, eb.z * ed.x - eb.x * ed.z, eb.x * ed.y - eb.y * ed.x};

	float ndp = nbc.x * nbd.x + nbc.y * nbd.y + nbc.z * nbd.z;
	float abc = nbc.x * nbc.x + nbc.y * nbc.y + nbc.z * nbc.z;
	float abd = nbd.x * nbd.x + nbd.y * nbd.y + nbd.z * nbd.z;

	// scale is cos(angle); somewhat arbitrarily set to ~75 degrees
	// note that the "pure" check is ndp <= 0 (90 degree cutoff) but that allows flipping through a series of close-to-90 collapses
	return ndp <= 0.25f * sqrtf(abc * abd);
}

static bool hasTriangleFlips(const EdgeAdjacency& adjacency, const Vector3* vertex_positions, const unsigned int* collapse_remap, unsigned int i0, unsigned int i1)
{
	assert(collapse_remap[i0] == i0);
	assert(collapse_remap[i1] == i1);

	const Vector3& v0 = vertex_positions[i0];
	const Vector3& v1 = vertex_positions[i1];

	const EdgeAdjacency::Edge* edges = &adjacency.data[adjacency.offsets[i0]];
	size_t count = adjacency.offsets[i0 + 1] - adjacency.offsets[i0];

	for (size_t i = 0; i < count; ++i)
	{
		unsigned int a = collapse_remap[edges[i].next];
		unsigned int b = collapse_remap[edges[i].prev];

		// skip triangles that will get collapsed by i0->i1 collapse or already got collapsed previously
		if (a == i1 || b == i1 || a == b)
			continue;

		// early-out when at least one triangle flips due to a collapse
		if (hasTriangleFlip(vertex_positions[a], vertex_positions[b], v0, v1))
			return true;
	}

	return false;
}

static bool hasTriangleFlips(const EdgeAdjacency& adjacency, const Vector3* vertex_positions, unsigned int i0, const Vector3& v1)
{
	const Vector3& v0 = vertex_positions[i0];

	const EdgeAdjacency::Edge* edges = &adjacency.data[adjacency.offsets[i0]];
	size_t count = adjacency.offsets[i0 + 1] - adjacency.offsets[i0];

	for (size_t i = 0; i < count; ++i)
	{
		unsigned int a = edges[i].next, b = edges[i].prev;

		if (hasTriangleFlip(vertex_positions[a], vertex_positions[b], v0, v1))
			return true;
	}

	return false;
}

static float getNeighborhoodRadius(const EdgeAdjacency& adjacency, const Vector3* vertex_positions, unsigned int i0)
{
	const Vector3& v0 = vertex_positions[i0];

	const EdgeAdjacency::Edge* edges = &adjacency.data[adjacency.offsets[i0]];
	size_t count = adjacency.offsets[i0 + 1] - adjacency.offsets[i0];

	float result = 0.f;

	for (size_t i = 0; i < count; ++i)
	{
		unsigned int a = edges[i].next, b = edges[i].prev;

		const Vector3& va = vertex_positions[a];
		const Vector3& vb = vertex_positions[b];

		float da = (va.x - v0.x) * (va.x - v0.x) + (va.y - v0.y) * (va.y - v0.y) + (va.z - v0.z) * (va.z - v0.z);
		float db = (vb.x - v0.x) * (vb.x - v0.x) + (vb.y - v0.y) * (vb.y - v0.y) + (vb.z - v0.z) * (vb.z - v0.z);

		result = result < da ? da : result;
		result = result < db ? db : result;
	}

	return sqrtf(result);
}

static unsigned int getComplexTarget(unsigned int v, unsigned int target, const unsigned int* remap, const unsigned int* loop, const unsigned int* loopback)
{
	unsigned int r = remap[target];

	// use loop metadata to guide complex collapses towards the correct wedge
	// this works for edges on attribute discontinuities because loop/loopback track the single half-edge without a pair, similar to seams
	if (loop[v] != ~0u && remap[loop[v]] == r)
		return loop[v];
	else if (loopback[v] != ~0u && remap[loopback[v]] == r)
		return loopback[v];
	else
		return target;
}

static size_t boundEdgeCollapses(const EdgeAdjacency& adjacency, size_t vertex_count, size_t index_count, unsigned char* vertex_kind)
{
	size_t dual_count = 0;

	for (size_t i = 0; i < vertex_count; ++i)
	{
		unsigned char k = vertex_kind[i];
		unsigned int e = adjacency.offsets[i + 1] - adjacency.offsets[i];

		dual_count += (k == Kind_Manifold || k == Kind_Seam) ? e : 0;
	}

	assert(dual_count <= index_count);

	// pad capacity by 3 so that we can check for overflow once per triangle instead of once per edge
	return (index_count - dual_count / 2) + 3;
}

static size_t pickEdgeCollapses(Collapse* collapses, size_t collapse_capacity, const unsigned int* indices, size_t index_count, const unsigned int* remap, const unsigned char* vertex_kind, const unsigned int* loop, const unsigned int* loopback)
{
	size_t collapse_count = 0;

	for (size_t i = 0; i < index_count; i += 3)
	{
		static const int next[3] = {1, 2, 0};

		// this should never happen as boundEdgeCollapses should give an upper bound for the collapse count, but in an unlikely event it does we can just drop extra collapses
		if (collapse_count + 3 > collapse_capacity)
			break;

		for (int e = 0; e < 3; ++e)
		{
			unsigned int i0 = indices[i + e];
			unsigned int i1 = indices[i + next[e]];

			// this can happen either when input has a zero-length edge, or when we perform collapses for complex
			// topology w/seams and collapse a manifold vertex that connects to both wedges onto one of them
			// we leave edges like this alone since they may be important for preserving mesh integrity
			if (remap[i0] == remap[i1])
				continue;

			unsigned char k0 = vertex_kind[i0];
			unsigned char k1 = vertex_kind[i1];

			// the edge has to be collapsible in at least one direction
			if (!(kCanCollapse[k0][k1] | kCanCollapse[k1][k0]))
				continue;

			// manifold and seam edges should occur twice (i0->i1 and i1->i0) - skip redundant edges
			if (kHasOpposite[k0][k1] && remap[i1] > remap[i0])
				continue;

			// two vertices are on a border or a seam, but there's no direct edge between them
			// this indicates that they belong to two different edge loops and we should not collapse this edge
			// loop[] and loopback[] track half edges so we only need to check one of them
			if ((k0 == Kind_Border || k0 == Kind_Seam) && k1 != Kind_Manifold && loop[i0] != i1)
				continue;
			if ((k1 == Kind_Border || k1 == Kind_Seam) && k0 != Kind_Manifold && loopback[i1] != i0)
				continue;

			// edge can be collapsed in either direction - we will pick the one with minimum error
			// note: we evaluate error later during collapse ranking, here we just tag the edge as bidirectional
			if (kCanCollapse[k0][k1] & kCanCollapse[k1][k0])
			{
				Collapse c = {i0, i1, {/* bidi= */ 1}};
				collapses[collapse_count++] = c;
			}
			else
			{
				// edge can only be collapsed in one direction
				unsigned int e0 = kCanCollapse[k0][k1] ? i0 : i1;
				unsigned int e1 = kCanCollapse[k0][k1] ? i1 : i0;

				Collapse c = {e0, e1, {/* bidi= */ 0}};
				collapses[collapse_count++] = c;
			}
		}
	}

	return collapse_count;
}

static void rankEdgeCollapses(Collapse* collapses, size_t collapse_count, const Vector3* vertex_positions, const float* vertex_attributes, const Quadric* vertex_quadrics, const Quadric* attribute_quadrics, const QuadricGrad* attribute_gradients, size_t attribute_count, const unsigned int* remap, const unsigned int* wedge, const unsigned char* vertex_kind, const unsigned int* loop, const unsigned int* loopback, bool clamped)
{
	for (size_t i = 0; i < collapse_count; ++i)
	{
		Collapse& c = collapses[i];

		unsigned int i0 = c.v0;
		unsigned int i1 = c.v1;
		bool bidi = c.bidi;

		float ei = quadricError(vertex_quadrics[remap[i0]], vertex_positions[i1]);
		float ej = bidi ? quadricError(vertex_quadrics[remap[i1]], vertex_positions[i0]) : FLT_MAX;

		if (attribute_count)
		{
			ei += quadricError(attribute_quadrics[i0], &attribute_gradients[i0 * attribute_count], attribute_count, vertex_positions[i1], &vertex_attributes[i1 * attribute_count], clamped);
			ej += bidi ? quadricError(attribute_quadrics[i1], &attribute_gradients[i1 * attribute_count], attribute_count, vertex_positions[i0], &vertex_attributes[i0 * attribute_count], clamped) : 0;

			// seam edges need to aggregate attribute errors between primary and secondary edges, as attribute quadrics are separate
			if (vertex_kind[i0] == Kind_Seam)
			{
				// for seam collapses we need to find the seam pair; this is a bit tricky since we need to rely on edge loops as target vertex may be locked (and thus have more than two wedges)
				unsigned int s0 = wedge[i0];
				unsigned int s1 = loop[i0] == i1 ? loopback[s0] : loop[s0];

				assert(wedge[s0] == i0); // s0 may be equal to i0 for half-seams
				assert(s1 != ~0u && remap[s1] == remap[i1]);

				// note: this should never happen due to the assertion above, but when disabled if we ever hit this case we'll get a memory safety issue; for now play it safe
				s1 = (s1 != ~0u) ? s1 : wedge[i1];

				ei += quadricError(attribute_quadrics[s0], &attribute_gradients[s0 * attribute_count], attribute_count, vertex_positions[s1], &vertex_attributes[s1 * attribute_count], clamped);
				ej += bidi ? quadricError(attribute_quadrics[s1], &attribute_gradients[s1 * attribute_count], attribute_count, vertex_positions[s0], &vertex_attributes[s0 * attribute_count], clamped) : 0;
			}
			else
			{
				// complex edges can have multiple wedges, so we need to aggregate errors for all wedges based on the selected target
				if (vertex_kind[i0] == Kind_Complex || vertex_kind[i0] == Kind_Fringe)
					for (unsigned int v = wedge[i0]; v != i0; v = wedge[v])
					{
						unsigned int t = getComplexTarget(v, i1, remap, loop, loopback);

						ei += quadricError(attribute_quadrics[v], &attribute_gradients[v * attribute_count], attribute_count, vertex_positions[t], &vertex_attributes[t * attribute_count], clamped);
					}

				if ((vertex_kind[i1] == Kind_Complex || vertex_kind[i1] == Kind_Fringe) && bidi)
					for (unsigned int v = wedge[i1]; v != i1; v = wedge[v])
					{
						unsigned int t = getComplexTarget(v, i0, remap, loop, loopback);

						ej += quadricError(attribute_quadrics[v], &attribute_gradients[v * attribute_count], attribute_count, vertex_positions[t], &vertex_attributes[t * attribute_count], clamped);
					}
			}
		}

		// pick edge direction with minimal error (branchless)
		bool rev = bidi & (ej < ei);

		c.v0 = rev ? i1 : i0;
		c.v1 = rev ? i0 : i1;
		c.error = ej < ei ? ej : ei;
	}
}

static void sortEdgeCollapses(unsigned int* sort_order, const Collapse* collapses, size_t collapse_count)
{
	// we use counting sort to order collapses by error; since the exact sort order is not as critical,
	// only top 12 bits of exponent+mantissa (8 bits of exponent and 4 bits of mantissa) are used.
	// to avoid excessive stack usage, we clamp the exponent range as collapses with errors much higher than 1 are not useful.
	const unsigned int sort_bits = 12;
	const unsigned int sort_bins = 2048 + 512; // exponent range [-127, 32)

	// fill histogram for counting sort
	unsigned int histogram[sort_bins];
	memset(histogram, 0, sizeof(histogram));

	for (size_t i = 0; i < collapse_count; ++i)
	{
		// skip sign bit since error is non-negative
		unsigned int error = collapses[i].errorui;
		unsigned int key = (error << 1) >> (32 - sort_bits);
		key = key < sort_bins ? key : sort_bins - 1;

		histogram[key]++;
	}

	// compute offsets based on histogram data
	size_t histogram_sum = 0;

	for (size_t i = 0; i < sort_bins; ++i)
	{
		size_t count = histogram[i];
		histogram[i] = unsigned(histogram_sum);
		histogram_sum += count;
	}

	assert(histogram_sum == collapse_count);

	// compute sort order based on offsets
	for (size_t i = 0; i < collapse_count; ++i)
	{
		// skip sign bit since error is non-negative
		unsigned int error = collapses[i].errorui;
		unsigned int key = (error << 1) >> (32 - sort_bits);
		key = key < sort_bins ? key : sort_bins - 1;

		sort_order[histogram[key]++] = unsigned(i);
	}
}

static size_t performEdgeCollapses(unsigned int* collapse_remap, unsigned char* collapse_locked, const Collapse* collapses, size_t collapse_count, const unsigned int* collapse_order, const unsigned int* remap, const unsigned int* wedge, const unsigned char* vertex_kind, const unsigned int* loop, const unsigned int* loopback, const Vector3* vertex_positions, const EdgeAdjacency& adjacency, size_t triangle_collapse_goal, float error_limit, float& result_error)
{
	size_t edge_collapses = 0;
	size_t triangle_collapses = 0;

	// most collapses remove 2 triangles; use this to establish a bound on the pass in terms of error limit
	// note that edge_collapse_goal is an estimate; triangle_collapse_goal will be used to actually limit collapses
	size_t edge_collapse_goal = triangle_collapse_goal / 2;

#if TRACE
	size_t stats[7] = {};
#endif

	for (size_t i = 0; i < collapse_count; ++i)
	{
		const Collapse& c = collapses[collapse_order[i]];

		TRACESTATS(0);

		if (c.error > error_limit)
		{
			TRACESTATS(4);
			break;
		}

		if (triangle_collapses >= triangle_collapse_goal)
		{
			TRACESTATS(5);
			break;
		}

		// we limit the error in each pass based on the error of optimal last collapse; since many collapses will be locked
		// as they will share vertices with other successful collapses, we need to increase the acceptable error by some factor
		float error_goal = edge_collapse_goal < collapse_count ? 1.5f * collapses[collapse_order[edge_collapse_goal]].error : FLT_MAX;

		// on average, each collapse is expected to lock 6 other collapses; to avoid degenerate passes on meshes with odd
		// topology, we only abort if we got over 1/6 collapses accordingly.
		if (c.error > error_goal && c.error > result_error && triangle_collapses > triangle_collapse_goal / 6)
		{
			TRACESTATS(6);
			break;
		}

		unsigned int i0 = c.v0;
		unsigned int i1 = c.v1;

		unsigned int r0 = remap[i0];
		unsigned int r1 = remap[i1];

		unsigned char kind = vertex_kind[i0];

		// we don't collapse vertices that had source or target vertex involved in a collapse
		// it's important to not move the vertices twice since it complicates the tracking/remapping logic
		// it's important to not move other vertices towards a moved vertex to preserve error since we don't re-rank collapses mid-pass
		if (collapse_locked[r0] | collapse_locked[r1])
		{
			TRACESTATS(1);
			continue;
		}

		if (hasTriangleFlips(adjacency, vertex_positions, collapse_remap, r0, r1))
		{
			// adjust collapse goal since this collapse is invalid and shouldn't factor into error goal
			edge_collapse_goal++;

			TRACESTATS(2);
			continue;
		}

		assert(collapse_remap[r0] == r0);
		assert(collapse_remap[r1] == r1);

		if (kind == Kind_Complex || kind == Kind_Fringe)
		{
			collapse_remap[i0] = i1;

			// remap all vertices in the complex to the target vertex, using the same ranking that we used to evaluate the collapses
			for (unsigned int v = wedge[i0]; v != i0; v = wedge[v])
				collapse_remap[v] = getComplexTarget(v, i1, remap, loop, loopback);
		}
		else if (kind == Kind_Seam)
		{
			// for seam collapses we need to move the seam pair together; this is a bit tricky since we need to rely on edge loops as target vertex may be locked (and thus have more than two wedges)
			unsigned int s0 = wedge[i0];
			unsigned int s1 = loop[i0] == i1 ? loopback[s0] : loop[s0];
			assert(wedge[s0] == i0); // s0 may be equal to i0 for half-seams
			assert(s1 != ~0u && remap[s1] == r1);

			// additional asserts to verify that the seam pair is consistent
			assert(kind != vertex_kind[i1] || s1 == wedge[i1]);
			assert(loop[i0] == i1 || loopback[i0] == i1);
			assert(loop[s0] == s1 || loopback[s0] == s1);

			// note: this should never happen due to the assertion above, but when disabled if we ever hit this case we'll get a memory safety issue; for now play it safe
			s1 = (s1 != ~0u) ? s1 : wedge[i1];

			collapse_remap[i0] = i1;
			collapse_remap[s0] = s1;
		}
		else
		{
			assert(wedge[i0] == i0);

			collapse_remap[i0] = i1;
		}

		// note: we technically don't need to lock r1 if it's a locked vertex, as it can't move and its quadric won't be used
		// however, this results in slightly worse error on some meshes because the locked collapses get an unfair advantage wrt scheduling
		collapse_locked[r0] = 1;
		collapse_locked[r1] = 1;

		// border edges collapse 1 triangle, other edges collapse 2 or more
		// fringe edges often collapse 1 but may also collapse 2 because they don't respect loops, so we conservatively assume 2
		triangle_collapses += (kind == Kind_Border) ? 1 : 2;
		edge_collapses++;

		result_error = result_error < c.error ? c.error : result_error;
	}

#if TRACE
	float error_goal_last = edge_collapse_goal < collapse_count ? 1.5f * collapses[collapse_order[edge_collapse_goal]].error : FLT_MAX;
	float error_goal_limit = error_goal_last < error_limit ? error_goal_last : error_limit;

	printf("removed %d triangles, error %e (goal %e); evaluated %d/%d collapses (done %d, skipped %d, invalid %d); %s\n",
	    int(triangle_collapses), sqrtf(result_error), sqrtf(error_goal_limit),
	    int(stats[0]), int(collapse_count), int(edge_collapses), int(stats[1]), int(stats[2]),
	    stats[4] ? "error limit" : (stats[5] ? "count limit" : (stats[6] ? "error goal" : "out of collapses")));
#endif

	return edge_collapses;
}

static void updateQuadrics(const unsigned int* collapse_remap, size_t vertex_count, Quadric* vertex_quadrics, QuadricGrad* volume_gradients, Quadric* attribute_quadrics, QuadricGrad* attribute_gradients, size_t attribute_count, const Vector3* vertex_positions, const unsigned int* remap, float& vertex_error)
{
	for (size_t i = 0; i < vertex_count; ++i)
	{
		if (collapse_remap[i] == i)
			continue;

		unsigned int i0 = unsigned(i);
		unsigned int i1 = collapse_remap[i];

		unsigned int r0 = remap[i0];
		unsigned int r1 = remap[i1];

		// ensure we only update vertex_quadrics once: primary vertex must be moved if any wedge is moved
		if (i0 == r0)
		{
			quadricAdd(vertex_quadrics[r1], vertex_quadrics[r0]);

			if (volume_gradients)
				quadricAdd(volume_gradients[r1], volume_gradients[r0]);
		}

		if (attribute_count)
		{
			quadricAdd(attribute_quadrics[i1], attribute_quadrics[i0]);
			quadricAdd(&attribute_gradients[i1 * attribute_count], &attribute_gradients[i0 * attribute_count], attribute_count);

			if (i0 == r0)
			{
				// when attributes are used, distance error needs to be recomputed as collapses don't track it; it is safe to do this after the quadric adjustment
				float derr = quadricError(vertex_quadrics[r0], vertex_positions[r1]);
				vertex_error = vertex_error < derr ? derr : vertex_error;
			}
		}
	}
}

static void solvePositions(Vector3* vertex_positions, size_t vertex_count, const Quadric* vertex_quadrics, const QuadricGrad* volume_gradients, const Quadric* attribute_quadrics, const QuadricGrad* attribute_gradients, size_t attribute_count, const unsigned int* remap, const unsigned int* wedge, const EdgeAdjacency& adjacency, const unsigned char* vertex_kind, const unsigned char* vertex_update)
{
#if TRACE
	size_t stats[6] = {};
#endif

	for (size_t i = 0; i < vertex_count; ++i)
	{
		if (!vertex_update[i])
			continue;

		// moving vertices on an attribute discontinuity may result in extrapolating UV outside of the chart bounds
		// moving vertices on a border requires a stronger edge quadric to preserve the border geometry
		if (vertex_kind[i] != Kind_Manifold && vertex_kind[i] != Kind_Complex)
			continue;

		if (remap[i] != i)
		{
			vertex_positions[i] = vertex_positions[remap[i]];
			continue;
		}

		TRACESTATS(0);

		const Vector3& vp = vertex_positions[i];

		Quadric Q = vertex_quadrics[i];
		QuadricGrad GV = {};

		// add a point quadric for regularization to stabilize the solution
		Quadric R;
		quadricFromPoint(R, vp.x, vp.y, vp.z, Q.w * 1e-4f);
		quadricAdd(Q, R);

		if (attribute_count)
		{
			// optimal point simultaneously minimizes attribute quadrics for all wedges
			unsigned int v = unsigned(i);
			do
			{
				quadricReduceAttributes(Q, attribute_quadrics[v], &attribute_gradients[v * attribute_count], attribute_count);
				v = wedge[v];
			} while (v != i);

			// minimizing attribute quadrics results in volume loss so we incorporate volume gradient as a constraint
			if (volume_gradients)
				GV = volume_gradients[i];
		}

		Vector3 p;
		if (!quadricSolve(p, Q, GV))
		{
			TRACESTATS(2);
			continue;
		}

		// reject updates that move the vertex too far from its neighborhood
		// this detects and fixes most cases when the quadric is not well-defined
		float nr = getNeighborhoodRadius(adjacency, vertex_positions, unsigned(i));
		float dp = (p.x - vp.x) * (p.x - vp.x) + (p.y - vp.y) * (p.y - vp.y) + (p.z - vp.z) * (p.z - vp.z);

		if (dp > nr * nr)
		{
			TRACESTATS(3);
			continue;
		}

		// reject updates that would flip a neighboring triangle, as we do for edge collapse
		if (hasTriangleFlips(adjacency, vertex_positions, unsigned(i), p))
		{
			TRACESTATS(4);
			continue;
		}

		// reject updates that increase positional error too much; allow some tolerance to improve attribute quality
		if (quadricError(vertex_quadrics[i], p) > quadricError(vertex_quadrics[i], vp) * 1.5f + 1e-6f)
		{
			TRACESTATS(5);
			continue;
		}

		TRACESTATS(1);
		vertex_positions[i] = p;
	}

#if TRACE
	printf("updated %d/%d positions; failed solve %d bounds %d flip %d error %d\n", int(stats[1]), int(stats[0]), int(stats[2]), int(stats[3]), int(stats[4]), int(stats[5]));
#endif
}

static void solveAttributes(Vector3* vertex_positions, float* vertex_attributes, size_t vertex_count, const Quadric* attribute_quadrics, const QuadricGrad* attribute_gradients, size_t attribute_count, const unsigned int* remap, const unsigned int* wedge, const unsigned char* vertex_kind, const unsigned char* vertex_update)
{
	for (size_t i = 0; i < vertex_count; ++i)
	{
		if (!vertex_update[i])
			continue;

		if (remap[i] != i)
			continue;

		for (size_t k = 0; k < attribute_count; ++k)
		{
			unsigned int shared = ~0u;

			// for complex vertices, preserve attribute continuity and use highest weight wedge if values were shared
			if (vertex_kind[i] == Kind_Complex || vertex_kind[i] == Kind_Fringe)
			{
				shared = unsigned(i);

				for (unsigned int v = wedge[i]; v != i; v = wedge[v])
					if (vertex_attributes[v * attribute_count + k] != vertex_attributes[i * attribute_count + k])
						shared = ~0u;
					else if (shared != ~0u && attribute_quadrics[v].w > attribute_quadrics[shared].w)
						shared = v;
			}

			// update attributes for all wedges
			unsigned int v = unsigned(i);
			do
			{
				unsigned int r = (shared == ~0u) ? v : shared;

				const Vector3& p = vertex_positions[i]; // same for all wedges
				const Quadric& A = attribute_quadrics[r];
				const QuadricGrad& G = attribute_gradients[r * attribute_count + k];

				float iw = A.w == 0 ? 0.f : 1.f / A.w;
				float av = (G.gx * p.x + G.gy * p.y + G.gz * p.z + G.gw) * iw;

				vertex_attributes[v * attribute_count + k] = av;
				v = wedge[v];
			} while (v != i);
		}
	}
}

static size_t remapIndexBuffer(unsigned int* indices, size_t index_count, const unsigned int* collapse_remap, const unsigned int* remap)
{
	size_t write = 0;

	for (size_t i = 0; i < index_count; i += 3)
	{
		unsigned int v0 = collapse_remap[indices[i + 0]];
		unsigned int v1 = collapse_remap[indices[i + 1]];
		unsigned int v2 = collapse_remap[indices[i + 2]];

		// we never move the vertex twice during a single pass
		assert(collapse_remap[v0] == v0);
		assert(collapse_remap[v1] == v1);
		assert(collapse_remap[v2] == v2);

		// collapse zero area triangles even if they are not topologically degenerate
		// this is required to cleanup manifold->seam collapses when a vertex is collapsed onto a seam pair
		// as well as complex collapses and some other cases where cross wedge collapses are performed
		unsigned int r0 = remap[v0];
		unsigned int r1 = remap[v1];
		unsigned int r2 = remap[v2];

		if (r0 != r1 && r0 != r2 && r1 != r2)
		{
			indices[write + 0] = v0;
			indices[write + 1] = v1;
			indices[write + 2] = v2;
			write += 3;
		}
	}

	return write;
}

static void remapEdgeLoops(unsigned int* loop, size_t vertex_count, const unsigned int* collapse_remap)
{
	for (size_t i = 0; i < vertex_count; ++i)
	{
		// note: this is a no-op for vertices that were remapped
		// ideally we would clear the loop entries for those for consistency, even though they aren't going to be used
		// however, the remapping process needs loop information for remapped vertices, so this would require a separate pass
		if (loop[i] != ~0u)
		{
			unsigned int l = loop[i];
			unsigned int r = collapse_remap[l];

			// i == r is a special case when the seam edge is collapsed in a direction opposite to where loop goes
			if (i == r)
				loop[i] = (loop[l] != ~0u) ? collapse_remap[loop[l]] : ~0u;
			else
				loop[i] = r;
		}
	}
}

static unsigned int follow(unsigned int* parents, unsigned int index)
{
	while (index != parents[index])
	{
		unsigned int parent = parents[index];
		parents[index] = parents[parent];
		index = parent;
	}

	return index;
}

static size_t buildComponents(unsigned int* components, size_t vertex_count, const unsigned int* indices, size_t index_count, const unsigned int* remap)
{
	for (size_t i = 0; i < vertex_count; ++i)
		components[i] = unsigned(i);

	// compute a unique (but not sequential!) index for each component via union-find
	for (size_t i = 0; i < index_count; i += 3)
	{
		static const int next[4] = {1, 2, 0, 1};

		for (int e = 0; e < 3; ++e)
		{
			unsigned int i0 = indices[i + e];
			unsigned int i1 = indices[i + next[e]];

			unsigned int r0 = remap[i0];
			unsigned int r1 = remap[i1];

			r0 = follow(components, r0);
			r1 = follow(components, r1);

			// merge components with larger indices into components with smaller indices
			// this guarantees that the root of the component is always the one with the smallest index
			if (r0 != r1)
				components[r0 < r1 ? r1 : r0] = r0 < r1 ? r0 : r1;
		}
	}

	// make sure each element points to the component root *before* we renumber the components
	for (size_t i = 0; i < vertex_count; ++i)
		if (remap[i] == i)
			components[i] = follow(components, unsigned(i));

	unsigned int next_component = 0;

	// renumber components using sequential indices
	// a sequential pass is sufficient because component root always has the smallest index
	// note: it is unsafe to use follow() in this pass because we're replacing component links with sequential indices inplace
	for (size_t i = 0; i < vertex_count; ++i)
	{
		if (remap[i] == i)
		{
			unsigned int root = components[i];
			assert(root <= i); // make sure we already computed the component for non-roots
			components[i] = (root == i) ? next_component++ : components[root];
		}
		else
		{
			assert(remap[i] < i); // make sure we already computed the component
			components[i] = components[remap[i]];
		}
	}

	return next_component;
}

static void measureComponents(float* component_errors, size_t component_count, const unsigned int* components, const Vector3* vertex_positions, size_t vertex_count)
{
	memset(component_errors, 0, component_count * 4 * sizeof(float));

	// compute approximate sphere center for each component as an average
	for (size_t i = 0; i < vertex_count; ++i)
	{
		unsigned int c = components[i];
		assert(components[i] < component_count);

		Vector3 v = vertex_positions[i]; // copy avoids aliasing issues

		component_errors[c * 4 + 0] += v.x;
		component_errors[c * 4 + 1] += v.y;
		component_errors[c * 4 + 2] += v.z;
		component_errors[c * 4 + 3] += 1; // weight
	}

	// complete the center computation, and reinitialize [3] as a radius
	for (size_t i = 0; i < component_count; ++i)
	{
		float w = component_errors[i * 4 + 3];
		float iw = w == 0.f ? 0.f : 1.f / w;

		component_errors[i * 4 + 0] *= iw;
		component_errors[i * 4 + 1] *= iw;
		component_errors[i * 4 + 2] *= iw;
		component_errors[i * 4 + 3] = 0; // radius
	}

	// compute squared radius for each component
	for (size_t i = 0; i < vertex_count; ++i)
	{
		unsigned int c = components[i];

		float dx = vertex_positions[i].x - component_errors[c * 4 + 0];
		float dy = vertex_positions[i].y - component_errors[c * 4 + 1];
		float dz = vertex_positions[i].z - component_errors[c * 4 + 2];
		float r = dx * dx + dy * dy + dz * dz;

		component_errors[c * 4 + 3] = component_errors[c * 4 + 3] < r ? r : component_errors[c * 4 + 3];
	}

	// we've used the output buffer as scratch space, so we need to move the results to proper indices
	// note: we keep the squared error to make it match quadric error metric
	for (size_t i = 0; i < component_count; ++i)
		component_errors[i] = component_errors[i * 4 + 3];
}

static size_t pruneComponents(unsigned int* indices, size_t index_count, const unsigned int* components, const float* component_errors, size_t component_count, float error_cutoff, float& nexterror)
{
	(void)component_count;

	size_t write = 0;
	float min_error = FLT_MAX;

	for (size_t i = 0; i < index_count; i += 3)
	{
		unsigned int v0 = indices[i + 0], v1 = indices[i + 1], v2 = indices[i + 2];
		unsigned int c = components[v0];
		assert(c == components[v1] && c == components[v2]);

		if (component_errors[c] > error_cutoff)
		{
			min_error = min_error > component_errors[c] ? component_errors[c] : min_error;

			indices[write + 0] = v0;
			indices[write + 1] = v1;
			indices[write + 2] = v2;
			write += 3;
		}
	}

#if TRACE
	size_t pruned_components = 0;
	for (size_t i = 0; i < component_count; ++i)
		pruned_components += (component_errors[i] >= nexterror && component_errors[i] <= error_cutoff);

	printf("pruned %d triangles in %d components (goal %e); next %e\n", int((index_count - write) / 3), int(pruned_components), sqrtf(error_cutoff), min_error < FLT_MAX ? sqrtf(min_error) : min_error * 2);
#endif

	// update next error with the smallest error of the remaining components
	nexterror = min_error;
	return write;
}

struct CellHasher
{
	const unsigned int* vertex_ids;

	size_t hash(unsigned int i) const
	{
		unsigned int h = vertex_ids ? vertex_ids[i] : unsigned(i);

		// MurmurHash2 finalizer
		h ^= h >> 13;
		h *= 0x5bd1e995;
		h ^= h >> 15;
		return h;
	}

	bool equal(unsigned int lhs, unsigned int rhs) const
	{
		return vertex_ids ? vertex_ids[lhs] == vertex_ids[rhs] : lhs == rhs;
	}
};

struct TriangleHasher
{
	const unsigned int* indices;

	size_t hash(unsigned int i) const
	{
		const unsigned int* tri = indices + i * 3;

		// Optimized Spatial Hashing for Collision Detection of Deformable Objects
		return (tri[0] * 73856093) ^ (tri[1] * 19349663) ^ (tri[2] * 83492791);
	}

	bool equal(unsigned int lhs, unsigned int rhs) const
	{
		const unsigned int* lt = indices + lhs * 3;
		const unsigned int* rt = indices + rhs * 3;

		return lt[0] == rt[0] && lt[1] == rt[1] && lt[2] == rt[2];
	}
};

static void computeVertexIds(unsigned int* vertex_ids, const Vector3* vertex_positions, const unsigned char* vertex_lock, size_t vertex_count, int grid_size)
{
	assert(grid_size >= 1 && grid_size <= 1024);
	float cell_scale = float(grid_size - 1);

	for (size_t i = 0; i < vertex_count; ++i)
	{
		const Vector3& v = vertex_positions[i];

		int xi = int(v.x * cell_scale + 0.5f);
		int yi = int(v.y * cell_scale + 0.5f);
		int zi = int(v.z * cell_scale + 0.5f);

		if (vertex_lock && (vertex_lock[i] & nanite_meshopt_SimplifyVertex_Lock))
			vertex_ids[i] = (1 << 30) | unsigned(i);
		else
			vertex_ids[i] = (xi << 20) | (yi << 10) | zi;
	}
}

static size_t countTriangles(const unsigned int* vertex_ids, const unsigned int* indices, size_t index_count)
{
	size_t result = 0;

	for (size_t i = 0; i < index_count; i += 3)
	{
		unsigned int id0 = vertex_ids[indices[i + 0]];
		unsigned int id1 = vertex_ids[indices[i + 1]];
		unsigned int id2 = vertex_ids[indices[i + 2]];

		result += (id0 != id1) & (id0 != id2) & (id1 != id2);
	}

	return result;
}

static size_t fillVertexCells(unsigned int* table, size_t table_size, unsigned int* vertex_cells, const unsigned int* vertex_ids, size_t vertex_count)
{
	CellHasher hasher = {vertex_ids};

	memset(table, -1, table_size * sizeof(unsigned int));

	size_t result = 0;

	for (size_t i = 0; i < vertex_count; ++i)
	{
		unsigned int* entry = hashLookup2(table, table_size, hasher, unsigned(i), ~0u);

		if (*entry == ~0u)
		{
			*entry = unsigned(i);
			vertex_cells[i] = unsigned(result++);
		}
		else
		{
			vertex_cells[i] = vertex_cells[*entry];
		}
	}

	return result;
}

static size_t countVertexCells(unsigned int* table, size_t table_size, const unsigned int* vertex_ids, size_t vertex_count)
{
	CellHasher hasher = {NULL};

	memset(table, -1, table_size * sizeof(unsigned int));

	size_t result = 0;

	for (size_t i = 0; i < vertex_count; ++i)
	{
		unsigned int id = vertex_ids[i];
		unsigned int* entry = hashLookup2(table, table_size, hasher, id, ~0u);

		result += (*entry == ~0u);
		*entry = id;
	}

	return result;
}

static void fillCellQuadrics(Quadric* cell_quadrics, const unsigned int* indices, size_t index_count, const Vector3* vertex_positions, const unsigned int* vertex_cells)
{
	for (size_t i = 0; i < index_count; i += 3)
	{
		unsigned int i0 = indices[i + 0];
		unsigned int i1 = indices[i + 1];
		unsigned int i2 = indices[i + 2];

		unsigned int c0 = vertex_cells[i0];
		unsigned int c1 = vertex_cells[i1];
		unsigned int c2 = vertex_cells[i2];

		int single_cell = (c0 == c1) & (c0 == c2);

		Quadric Q;
		quadricFromTriangle(Q, vertex_positions[i0], vertex_positions[i1], vertex_positions[i2], single_cell ? 3.f : 1.f);

		if (single_cell)
		{
			quadricAdd(cell_quadrics[c0], Q);
		}
		else
		{
			quadricAdd(cell_quadrics[c0], Q);
			quadricAdd(cell_quadrics[c1], Q);
			quadricAdd(cell_quadrics[c2], Q);
		}
	}
}

static void fillCellReservoirs(Reservoir* cell_reservoirs, size_t cell_count, const Vector3* vertex_positions, const float* vertex_colors, size_t vertex_colors_stride, size_t vertex_count, const unsigned int* vertex_cells)
{
	static const float dummy_color[] = {0.f, 0.f, 0.f};

	size_t vertex_colors_stride_float = vertex_colors_stride / sizeof(float);

	for (size_t i = 0; i < vertex_count; ++i)
	{
		unsigned int cell = vertex_cells[i];
		const Vector3& v = vertex_positions[i];
		Reservoir& r = cell_reservoirs[cell];

		const float* color = vertex_colors ? &vertex_colors[i * vertex_colors_stride_float] : dummy_color;

		r.x += v.x;
		r.y += v.y;
		r.z += v.z;
		r.r += color[0];
		r.g += color[1];
		r.b += color[2];
		r.w += 1.f;
	}

	for (size_t i = 0; i < cell_count; ++i)
	{
		Reservoir& r = cell_reservoirs[i];

		float iw = r.w == 0.f ? 0.f : 1.f / r.w;

		r.x *= iw;
		r.y *= iw;
		r.z *= iw;
		r.r *= iw;
		r.g *= iw;
		r.b *= iw;
	}
}

static void fillCellRemap(unsigned int* cell_remap, float* cell_errors, size_t cell_count, const unsigned int* vertex_cells, const Quadric* cell_quadrics, const Vector3* vertex_positions, size_t vertex_count)
{
	memset(cell_remap, -1, cell_count * sizeof(unsigned int));

	for (size_t i = 0; i < vertex_count; ++i)
	{
		unsigned int cell = vertex_cells[i];
		float error = quadricError(cell_quadrics[cell], vertex_positions[i]);

		if (cell_remap[cell] == ~0u || cell_errors[cell] > error)
		{
			cell_remap[cell] = unsigned(i);
			cell_errors[cell] = error;
		}
	}
}

static void fillCellRemap(unsigned int* cell_remap, float* cell_errors, size_t cell_count, const unsigned int* vertex_cells, const Reservoir* cell_reservoirs, const Vector3* vertex_positions, const float* vertex_colors, size_t vertex_colors_stride, float color_weight, size_t vertex_count)
{
	static const float dummy_color[] = {0.f, 0.f, 0.f};

	size_t vertex_colors_stride_float = vertex_colors_stride / sizeof(float);

	memset(cell_remap, -1, cell_count * sizeof(unsigned int));

	for (size_t i = 0; i < vertex_count; ++i)
	{
		unsigned int cell = vertex_cells[i];
		const Vector3& v = vertex_positions[i];
		const Reservoir& r = cell_reservoirs[cell];

		const float* color = vertex_colors ? &vertex_colors[i * vertex_colors_stride_float] : dummy_color;

		float pos_error = (v.x - r.x) * (v.x - r.x) + (v.y - r.y) * (v.y - r.y) + (v.z - r.z) * (v.z - r.z);
		float col_error = (color[0] - r.r) * (color[0] - r.r) + (color[1] - r.g) * (color[1] - r.g) + (color[2] - r.b) * (color[2] - r.b);
		float error = pos_error + color_weight * col_error;

		if (cell_remap[cell] == ~0u || cell_errors[cell] > error)
		{
			cell_remap[cell] = unsigned(i);
			cell_errors[cell] = error;
		}
	}
}

static size_t filterTriangles(unsigned int* destination, unsigned int* tritable, size_t tritable_size, const unsigned int* indices, size_t index_count, const unsigned int* vertex_cells, const unsigned int* cell_remap)
{
	TriangleHasher hasher = {destination};

	memset(tritable, -1, tritable_size * sizeof(unsigned int));

	size_t result = 0;

	for (size_t i = 0; i < index_count; i += 3)
	{
		unsigned int c0 = vertex_cells[indices[i + 0]];
		unsigned int c1 = vertex_cells[indices[i + 1]];
		unsigned int c2 = vertex_cells[indices[i + 2]];

		if (c0 != c1 && c0 != c2 && c1 != c2)
		{
			unsigned int a = cell_remap[c0];
			unsigned int b = cell_remap[c1];
			unsigned int c = cell_remap[c2];

			if (b < a && b < c)
			{
				unsigned int t = a;
				a = b, b = c, c = t;
			}
			else if (c < a && c < b)
			{
				unsigned int t = c;
				c = b, b = a, a = t;
			}

			destination[result * 3 + 0] = a;
			destination[result * 3 + 1] = b;
			destination[result * 3 + 2] = c;

			unsigned int* entry = hashLookup2(tritable, tritable_size, hasher, unsigned(result), ~0u);

			if (*entry == ~0u)
				*entry = unsigned(result++);
		}
	}

	return result * 3;
}

static float interpolate(float y, float x0, float y0, float x1, float y1, float x2, float y2)
{
	// three point interpolation from "revenge of interpolation search" paper
	float num = (y1 - y) * (x1 - x2) * (x1 - x0) * (y2 - y0);
	float den = (y2 - y) * (x1 - x2) * (y0 - y1) + (y0 - y) * (x1 - x0) * (y1 - y2);
	return x1 + (den == 0.f ? 0.f : num / den);
}

} // namespace nanite_meshoptimizer_simplifier

// Note: this is only exposed for development purposes; do *not* use
enum
{
	nanite_meshopt_SimplifyInternalSolve = 1 << 29,
	nanite_meshopt_SimplifyInternalDebug = 1 << 30
};

size_t nanite_meshopt_simplifyEdge(unsigned int* destination, const unsigned int* indices, size_t index_count, const float* vertex_positions_data, size_t vertex_count, size_t vertex_positions_stride, const float* vertex_attributes_data, size_t vertex_attributes_stride, const float* attribute_weights, size_t attribute_count, const unsigned char* vertex_lock, size_t target_index_count, float target_error, unsigned int options, float* out_result_error)
{
	using namespace nanite_meshoptimizer_simplifier;

	assert(index_count % 3 == 0);
	assert(vertex_positions_stride >= 12 && vertex_positions_stride <= 256);
	assert(vertex_positions_stride % sizeof(float) == 0);
	assert(target_index_count <= index_count);
	assert(target_error >= 0);
	assert(vertex_attributes_stride >= attribute_count * sizeof(float) && vertex_attributes_stride <= 256);
	assert(vertex_attributes_stride % sizeof(float) == 0);
	assert(attribute_count <= kMaxAttributes);
	for (size_t i = 0; i < attribute_count; ++i)
		assert(attribute_weights[i] >= 0);

	nanite_meshopt_Allocator allocator;

	unsigned int* result = destination;
	if (result != indices)
		memcpy(result, indices, index_count * sizeof(unsigned int));

	// build an index remap and update indices/vertex_count to minimize the subsequent work
	// note: as a consequence, errors will be computed relative to the subset extent
	unsigned int* sparse_remap = NULL;
	if (options & nanite_meshopt_SimplifySparse)
		sparse_remap = buildSparseRemap(result, index_count, vertex_count, &vertex_count, allocator);

	// build adjacency information
	EdgeAdjacency adjacency = {};
	prepareEdgeAdjacency(adjacency, index_count, vertex_count, allocator);
	updateEdgeAdjacency(adjacency, result, index_count, vertex_count, NULL);

	// build position remap that maps each vertex to the one with identical position
	// wedge table stores next vertex with identical position for each vertex
	unsigned int* remap = allocator.allocate<unsigned int>(vertex_count);
	unsigned int* wedge = allocator.allocate<unsigned int>(vertex_count);
	buildPositionRemap(remap, wedge, vertex_positions_data, vertex_count, vertex_positions_stride, sparse_remap, allocator);

	// classify vertices; vertex kind determines collapse rules, see kCanCollapse
	unsigned char* vertex_kind = allocator.allocate<unsigned char>(vertex_count);
	unsigned int* loop = allocator.allocate<unsigned int>(vertex_count);
	unsigned int* loopback = allocator.allocate<unsigned int>(vertex_count);
	classifyVertices(vertex_kind, loop, loopback, vertex_count, adjacency, remap, wedge, vertex_lock, sparse_remap, options);

#if TRACE
	size_t unique_positions = 0;
	for (size_t i = 0; i < vertex_count; ++i)
		unique_positions += remap[i] == i;

	printf("position remap: %d vertices => %d positions\n", int(vertex_count), int(unique_positions));

	size_t kinds[Kind_Count] = {};
	for (size_t i = 0; i < vertex_count; ++i)
		kinds[vertex_kind[i]] += remap[i] == i;

	printf("kinds: manifold %d, border %d, seam %d, complex %d, fringe %d, locked %d\n",
	    int(kinds[Kind_Manifold]), int(kinds[Kind_Border]), int(kinds[Kind_Seam]), int(kinds[Kind_Complex]), int(kinds[Kind_Fringe]), int(kinds[Kind_Locked]));
#endif

	Vector3* vertex_positions = allocator.allocate<Vector3>(vertex_count);
	float vertex_offset[3] = {};
	float vertex_scale = rescalePositions(vertex_positions, vertex_positions_data, vertex_count, vertex_positions_stride, sparse_remap, vertex_offset);

	float* vertex_attributes = NULL;
	unsigned int attribute_remap[kMaxAttributes];

	if (attribute_count)
	{
		// remap attributes to only include ones with weight > 0 to minimize memory/compute overhead for quadrics
		size_t attributes_used = 0;
		for (size_t i = 0; i < attribute_count; ++i)
			if (attribute_weights[i] > 0)
				attribute_remap[attributes_used++] = unsigned(i);

		attribute_count = attributes_used;
		vertex_attributes = allocator.allocate<float>(vertex_count * attribute_count);
		rescaleAttributes(vertex_attributes, vertex_attributes_data, vertex_count, vertex_attributes_stride, attribute_weights, attribute_count, attribute_remap, sparse_remap);
	}

	Quadric* vertex_quadrics = allocator.allocate<Quadric>(vertex_count);
	memset(vertex_quadrics, 0, vertex_count * sizeof(Quadric));

	Quadric* attribute_quadrics = NULL;
	QuadricGrad* attribute_gradients = NULL;
	QuadricGrad* volume_gradients = NULL;

	if (attribute_count)
	{
		attribute_quadrics = allocator.allocate<Quadric>(vertex_count);
		memset(attribute_quadrics, 0, vertex_count * sizeof(Quadric));

		attribute_gradients = allocator.allocate<QuadricGrad>(vertex_count * attribute_count);
		memset(attribute_gradients, 0, vertex_count * attribute_count * sizeof(QuadricGrad));

		if (options & nanite_meshopt_SimplifyInternalSolve)
		{
			volume_gradients = allocator.allocate<QuadricGrad>(vertex_count);
			memset(volume_gradients, 0, vertex_count * sizeof(QuadricGrad));
		}
	}

	fillFaceQuadrics(vertex_quadrics, volume_gradients, result, index_count, vertex_positions, remap);
	fillVertexQuadrics(vertex_quadrics, vertex_positions, vertex_count, remap, vertex_lock, sparse_remap, options);
	fillEdgeQuadrics(vertex_quadrics, result, index_count, vertex_positions, remap, vertex_kind, loop, loopback);

	if (options & nanite_meshopt_SimplifyPreserveFolds)
		fillFoldQuadrics(vertex_quadrics, adjacency, vertex_positions, vertex_count, remap, wedge);

	if (attribute_count)
		fillAttributeQuadrics(attribute_quadrics, attribute_gradients, result, index_count, vertex_positions, vertex_attributes, attribute_count);

	unsigned int* components = NULL;
	float* component_errors = NULL;
	size_t component_count = 0;
	float component_nexterror = 0;

	if (options & nanite_meshopt_SimplifyPrune)
	{
		components = allocator.allocate<unsigned int>(vertex_count);
		component_count = buildComponents(components, vertex_count, result, index_count, remap);

		component_errors = allocator.allocate<float>(component_count * 4); // overallocate for temporary use inside measureComponents
		measureComponents(component_errors, component_count, components, vertex_positions, vertex_count);

		component_nexterror = FLT_MAX;
		for (size_t i = 0; i < component_count; ++i)
			component_nexterror = component_nexterror > component_errors[i] ? component_errors[i] : component_nexterror;

#if TRACE
		printf("components: %d (min error %e)\n", int(component_count), sqrtf(component_nexterror));
#endif
	}

#if TRACE
	size_t pass_count = 0;
#endif

	size_t collapse_capacity = boundEdgeCollapses(adjacency, vertex_count, index_count, vertex_kind);

	Collapse* edge_collapses = allocator.allocate<Collapse>(collapse_capacity);
	unsigned int* collapse_order = allocator.allocate<unsigned int>(collapse_capacity);
	unsigned int* collapse_remap = allocator.allocate<unsigned int>(vertex_count);
	unsigned char* collapse_locked = allocator.allocate<unsigned char>(vertex_count);

	size_t result_count = index_count;
	float result_error = 0;
	float vertex_error = 0;

	// target_error input is linear; we need to adjust it to match quadricError units
	float error_scale = (options & nanite_meshopt_SimplifyErrorAbsolute) ? vertex_scale : 1.f;
	float error_limit = (target_error * target_error) / (error_scale * error_scale);

	while (result_count > target_index_count)
	{
		// note: throughout the simplification process adjacency structure reflects welded topology for result-in-progress
		updateEdgeAdjacency(adjacency, result, result_count, vertex_count, remap);

		size_t edge_collapse_count = pickEdgeCollapses(edge_collapses, collapse_capacity, result, result_count, remap, vertex_kind, loop, loopback);
		assert(edge_collapse_count <= collapse_capacity);

		// no edges can be collapsed any more due to topology restrictions
		if (edge_collapse_count == 0)
			break;

#if TRACE
		printf("pass %d: ", int(pass_count++));
#endif

		rankEdgeCollapses(edge_collapses, edge_collapse_count, vertex_positions, vertex_attributes, vertex_quadrics, attribute_quadrics, attribute_gradients, attribute_count, remap, wedge, vertex_kind, loop, loopback, (options & nanite_meshopt_SimplifyErrorClamped) != 0);

		sortEdgeCollapses(collapse_order, edge_collapses, edge_collapse_count);

		size_t triangle_collapse_goal = (result_count - target_index_count) / 3;

		for (size_t i = 0; i < vertex_count; ++i)
			collapse_remap[i] = unsigned(i);

		memset(collapse_locked, 0, vertex_count);

		size_t collapses = performEdgeCollapses(collapse_remap, collapse_locked, edge_collapses, edge_collapse_count, collapse_order, remap, wedge, vertex_kind, loop, loopback, vertex_positions, adjacency, triangle_collapse_goal, error_limit, result_error);

		// no edges can be collapsed any more due to hitting the error limit or triangle collapse limit
		if (collapses == 0)
			break;

		updateQuadrics(collapse_remap, vertex_count, vertex_quadrics, volume_gradients, attribute_quadrics, attribute_gradients, attribute_count, vertex_positions, remap, vertex_error);

		// updateQuadrics will update vertex error if we use attributes, but if we don't then result_error and vertex_error are equivalent
		vertex_error = attribute_count == 0 ? result_error : vertex_error;

		// note: we update loops following edge collapses, but after this we might still have stale loop data
		// this can happen when a triangle with a loop edge gets collapsed along a non-loop edge
		// that works since a loop that points to a vertex that is no longer connected is not affecting collapse logic
		remapEdgeLoops(loop, vertex_count, collapse_remap);
		remapEdgeLoops(loopback, vertex_count, collapse_remap);

		result_count = remapIndexBuffer(result, result_count, collapse_remap, remap);

		if ((options & nanite_meshopt_SimplifyPrune) && result_count > target_index_count && component_nexterror <= vertex_error)
			result_count = pruneComponents(result, result_count, components, component_errors, component_count, vertex_error, component_nexterror);
	}

	// at this point, component_nexterror might be stale: component it references may have been removed through a series of edge collapses
	bool component_nextstale = true;

	// we're done with the regular simplification but we're still short of the target; try pruning more aggressively towards error_limit
	while ((options & nanite_meshopt_SimplifyPrune) && result_count > target_index_count && component_nexterror <= error_limit)
	{
#if TRACE
		printf("pass %d: cleanup; ", int(pass_count++));
#endif

		float component_cutoff = component_nexterror * 1.5f < error_limit ? component_nexterror * 1.5f : error_limit;

		// track maximum error in eligible components as we are increasing resulting error
		float component_maxerror = 0;
		for (size_t i = 0; i < component_count; ++i)
			if (component_errors[i] > component_maxerror && component_errors[i] <= component_cutoff)
				component_maxerror = component_errors[i];

		size_t new_count = pruneComponents(result, result_count, components, component_errors, component_count, component_cutoff, component_nexterror);
		if (new_count == result_count && !component_nextstale)
			break;

		component_nextstale = false; // pruneComponents guarantees next error is up to date
		result_count = new_count;
		result_error = result_error < component_maxerror ? component_maxerror : result_error;
		vertex_error = vertex_error < component_maxerror ? component_maxerror : vertex_error;
	}

#if TRACE
	printf("result: %d triangles, error: %e (pos %.3e); total %d passes\n", int(result_count / 3), sqrtf(result_error), sqrtf(vertex_error), int(pass_count));
#endif

	// if solve is requested, update input buffers destructively from internal data
	if (options & nanite_meshopt_SimplifyInternalSolve)
	{
		unsigned char* vertex_update = collapse_locked; // reuse as scratch space
		memset(vertex_update, 0, vertex_count);

		// limit quadric solve to vertices that are still used in the result
		for (size_t i = 0; i < result_count; ++i)
		{
			unsigned int v = result[i];

			// mark the vertex for finalizeVertices and root vertex for solve*
			vertex_update[remap[v]] = vertex_update[v] = 1;
		}

		// edge adjacency may be stale as we haven't updated it after last series of edge collapses
		updateEdgeAdjacency(adjacency, result, result_count, vertex_count, remap);

		solvePositions(vertex_positions, vertex_count, vertex_quadrics, volume_gradients, attribute_quadrics, attribute_gradients, attribute_count, remap, wedge, adjacency, vertex_kind, vertex_update);

		if (attribute_count)
			solveAttributes(vertex_positions, vertex_attributes, vertex_count, attribute_quadrics, attribute_gradients, attribute_count, remap, wedge, vertex_kind, vertex_update);

		finalizeVertices(const_cast<float*>(vertex_positions_data), vertex_positions_stride, const_cast<float*>(vertex_attributes_data), vertex_attributes_stride, attribute_weights, attribute_count, vertex_count, vertex_positions, vertex_attributes, sparse_remap, attribute_remap, vertex_scale, vertex_offset, vertex_kind, vertex_update, vertex_lock);
	}

	// if debug visualization data is requested, fill it instead of index data; for simplicity, this doesn't work with sparsity
	if ((options & nanite_meshopt_SimplifyInternalDebug) && !sparse_remap)
	{
		assert(Kind_Count <= 8 && vertex_count < (1 << 28)); // 3 bit kind, 1 bit loop

		for (size_t i = 0; i < result_count; i += 3)
		{
			unsigned int a = result[i + 0], b = result[i + 1], c = result[i + 2];

			result[i + 0] |= (vertex_kind[a] << 28) | (unsigned(loop[a] == b || loopback[b] == a) << 31);
			result[i + 1] |= (vertex_kind[b] << 28) | (unsigned(loop[b] == c || loopback[c] == b) << 31);
			result[i + 2] |= (vertex_kind[c] << 28) | (unsigned(loop[c] == a || loopback[a] == c) << 31);
		}
	}

	// convert resulting indices back into the dense space of the larger mesh
	if (sparse_remap)
		for (size_t i = 0; i < result_count; ++i)
			result[i] = sparse_remap[result[i]];

	// result_error is quadratic; we need to remap it back to linear
	if (out_result_error)
		*out_result_error = sqrtf(result_error) * error_scale;

	return result_count;
}

size_t nanite_meshopt_simplify(unsigned int* destination, const unsigned int* indices, size_t index_count, const float* vertex_positions_data, size_t vertex_count, size_t vertex_positions_stride, size_t target_index_count, float target_error, unsigned int options, float* out_result_error)
{
	assert((options & nanite_meshopt_SimplifyInternalSolve) == 0); // use nanite_meshopt_simplifyWithUpdate instead

	return nanite_meshopt_simplifyEdge(destination, indices, index_count, vertex_positions_data, vertex_count, vertex_positions_stride, NULL, 0, NULL, 0, NULL, target_index_count, target_error, options, out_result_error);
}

size_t nanite_meshopt_simplifyWithAttributes(unsigned int* destination, const unsigned int* indices, size_t index_count, const float* vertex_positions_data, size_t vertex_count, size_t vertex_positions_stride, const float* vertex_attributes_data, size_t vertex_attributes_stride, const float* attribute_weights, size_t attribute_count, const unsigned char* vertex_lock, size_t target_index_count, float target_error, unsigned int options, float* out_result_error)
{
	assert((options & nanite_meshopt_SimplifyInternalSolve) == 0); // use nanite_meshopt_simplifyWithUpdate instead

	return nanite_meshopt_simplifyEdge(destination, indices, index_count, vertex_positions_data, vertex_count, vertex_positions_stride, vertex_attributes_data, vertex_attributes_stride, attribute_weights, attribute_count, vertex_lock, target_index_count, target_error, options, out_result_error);
}

size_t nanite_meshopt_simplifyWithUpdate(unsigned int* indices, size_t index_count, float* vertex_positions_data, size_t vertex_count, size_t vertex_positions_stride, float* vertex_attributes_data, size_t vertex_attributes_stride, const float* attribute_weights, size_t attribute_count, const unsigned char* vertex_lock, size_t target_index_count, float target_error, unsigned int options, float* out_result_error)
{
	return nanite_meshopt_simplifyEdge(indices, indices, index_count, vertex_positions_data, vertex_count, vertex_positions_stride, vertex_attributes_data, vertex_attributes_stride, attribute_weights, attribute_count, vertex_lock, target_index_count, target_error, options | nanite_meshopt_SimplifyInternalSolve, out_result_error);
}

size_t nanite_meshopt_simplifySloppy(unsigned int* destination, const unsigned int* indices, size_t index_count, const float* vertex_positions_data, size_t vertex_count, size_t vertex_positions_stride, const unsigned char* vertex_lock, size_t target_index_count, float target_error, float* out_result_error)
{
	using namespace nanite_meshoptimizer_simplifier;

	assert(index_count % 3 == 0);
	assert(vertex_positions_stride >= 12 && vertex_positions_stride <= 256);
	assert(vertex_positions_stride % sizeof(float) == 0);
	assert(target_index_count <= index_count);
	assert(target_error >= 0);

	// we expect to get ~2 triangles/vertex in the output
	size_t target_cell_count = target_index_count / 6;

	nanite_meshopt_Allocator allocator;

	Vector3* vertex_positions = allocator.allocate<Vector3>(vertex_count);
	rescalePositions(vertex_positions, vertex_positions_data, vertex_count, vertex_positions_stride);

	// find the optimal grid size using guided binary search
#if TRACE
	printf("source: %d vertices, %d triangles\n", int(vertex_count), int(index_count / 3));
	printf("target: %d cells, %d triangles\n", int(target_cell_count), int(target_index_count / 3));
#endif

	unsigned int* vertex_ids = allocator.allocate<unsigned int>(vertex_count);

	const int kInterpolationPasses = 5;

	// invariant: # of triangles in min_grid <= target_count
	int min_grid = int(1.f / (target_error < 1e-3f ? 1e-3f : (target_error < 1.f ? target_error : 1.f)));
	int max_grid = 1025;
	size_t min_triangles = 0;
	size_t max_triangles = index_count / 3;

	// when we're error-limited, we compute the triangle count for the min. size; this accelerates convergence and provides the correct answer when we can't use a larger grid
	if (min_grid > 1 || vertex_lock)
	{
		computeVertexIds(vertex_ids, vertex_positions, vertex_lock, vertex_count, min_grid);
		min_triangles = countTriangles(vertex_ids, indices, index_count);
	}

	// instead of starting in the middle, let's guess as to what the answer might be! triangle count usually grows as a square of grid size...
	int next_grid_size = int(sqrtf(float(target_cell_count)) + 0.5f);

	for (int pass = 0; pass < 10 + kInterpolationPasses; ++pass)
	{
		if (min_triangles >= target_index_count / 3 || max_grid - min_grid <= 1)
			break;

		// we clamp the prediction of the grid size to make sure that the search converges
		int grid_size = next_grid_size;
		grid_size = (grid_size <= min_grid) ? min_grid + 1 : (grid_size >= max_grid ? max_grid - 1 : grid_size);

		computeVertexIds(vertex_ids, vertex_positions, vertex_lock, vertex_count, grid_size);
		size_t triangles = countTriangles(vertex_ids, indices, index_count);

#if TRACE
		printf("pass %d (%s): grid size %d, triangles %d, %s\n",
		    pass, (pass == 0) ? "guess" : (pass <= kInterpolationPasses ? "lerp" : "binary"),
		    grid_size, int(triangles),
		    (triangles <= target_index_count / 3) ? "under" : "over");
#endif

		float tip = interpolate(float(size_t(target_index_count / 3)), float(min_grid), float(min_triangles), float(grid_size), float(triangles), float(max_grid), float(max_triangles));

		if (triangles <= target_index_count / 3)
		{
			min_grid = grid_size;
			min_triangles = triangles;
		}
		else
		{
			max_grid = grid_size;
			max_triangles = triangles;
		}

		// we start by using interpolation search - it usually converges faster
		// however, interpolation search has a worst case of O(N) so we switch to binary search after a few iterations which converges in O(logN)
		next_grid_size = (pass < kInterpolationPasses) ? int(tip + 0.5f) : (min_grid + max_grid) / 2;
	}

	if (min_triangles == 0)
	{
		if (out_result_error)
			*out_result_error = 1.f;

		return 0;
	}

	// build vertex->cell association by mapping all vertices with the same quantized position to the same cell
	size_t table_size = hashBuckets2(vertex_count);
	unsigned int* table = allocator.allocate<unsigned int>(table_size);

	unsigned int* vertex_cells = allocator.allocate<unsigned int>(vertex_count);

	computeVertexIds(vertex_ids, vertex_positions, vertex_lock, vertex_count, min_grid);
	size_t cell_count = fillVertexCells(table, table_size, vertex_cells, vertex_ids, vertex_count);

	// build a quadric for each target cell
	Quadric* cell_quadrics = allocator.allocate<Quadric>(cell_count);
	memset(cell_quadrics, 0, cell_count * sizeof(Quadric));

	fillCellQuadrics(cell_quadrics, indices, index_count, vertex_positions, vertex_cells);

	// for each target cell, find the vertex with the minimal error
	unsigned int* cell_remap = allocator.allocate<unsigned int>(cell_count);
	float* cell_errors = allocator.allocate<float>(cell_count);

	fillCellRemap(cell_remap, cell_errors, cell_count, vertex_cells, cell_quadrics, vertex_positions, vertex_count);

	// compute error
	float result_error = 0.f;

	for (size_t i = 0; i < cell_count; ++i)
		result_error = result_error < cell_errors[i] ? cell_errors[i] : result_error;

	// vertex collapses often result in duplicate triangles; we need a table to filter them out
	size_t tritable_size = hashBuckets2(min_triangles);
	unsigned int* tritable = allocator.allocate<unsigned int>(tritable_size);

	// note: this is the first and last write to destination, which allows aliasing destination with indices
	size_t write = filterTriangles(destination, tritable, tritable_size, indices, index_count, vertex_cells, cell_remap);

#if TRACE
	printf("result: grid size %d, %d cells, %d triangles (%d unfiltered), error %e\n", min_grid, int(cell_count), int(write / 3), int(min_triangles), sqrtf(result_error));
#endif

	if (out_result_error)
		*out_result_error = sqrtf(result_error);

	return write;
}

size_t nanite_meshopt_simplifyPrune(unsigned int* destination, const unsigned int* indices, size_t index_count, const float* vertex_positions_data, size_t vertex_count, size_t vertex_positions_stride, float target_error)
{
	using namespace nanite_meshoptimizer_simplifier;

	assert(index_count % 3 == 0);
	assert(vertex_positions_stride >= 12 && vertex_positions_stride <= 256);
	assert(vertex_positions_stride % sizeof(float) == 0);
	assert(target_error >= 0);

	nanite_meshopt_Allocator allocator;

	unsigned int* result = destination;
	if (result != indices)
		memcpy(result, indices, index_count * sizeof(unsigned int));

	// build position remap that maps each vertex to the one with identical position
	unsigned int* remap = allocator.allocate<unsigned int>(vertex_count);
	buildPositionRemap(remap, NULL, vertex_positions_data, vertex_count, vertex_positions_stride, NULL, allocator);

	Vector3* vertex_positions = allocator.allocate<Vector3>(vertex_count);
	rescalePositions(vertex_positions, vertex_positions_data, vertex_count, vertex_positions_stride, NULL);

	unsigned int* components = allocator.allocate<unsigned int>(vertex_count);
	size_t component_count = buildComponents(components, vertex_count, indices, index_count, remap);

	float* component_errors = allocator.allocate<float>(component_count * 4); // overallocate for temporary use inside measureComponents
	measureComponents(component_errors, component_count, components, vertex_positions, vertex_count);

	float component_nexterror = 0;
	size_t result_count = pruneComponents(result, index_count, components, component_errors, component_count, target_error * target_error, component_nexterror);

	return result_count;
}

size_t nanite_meshopt_simplifyPoints(unsigned int* destination, const float* vertex_positions_data, size_t vertex_count, size_t vertex_positions_stride, const float* vertex_colors, size_t vertex_colors_stride, float color_weight, size_t target_vertex_count)
{
	using namespace nanite_meshoptimizer_simplifier;

	assert(vertex_positions_stride >= 12 && vertex_positions_stride <= 256);
	assert(vertex_positions_stride % sizeof(float) == 0);
	assert(vertex_colors_stride == 0 || (vertex_colors_stride >= 12 && vertex_colors_stride <= 256));
	assert(vertex_colors_stride % sizeof(float) == 0);
	assert(vertex_colors == NULL || vertex_colors_stride != 0);
	assert(target_vertex_count <= vertex_count);

	size_t target_cell_count = target_vertex_count;

	if (target_cell_count == 0)
		return 0;

	nanite_meshopt_Allocator allocator;

	Vector3* vertex_positions = allocator.allocate<Vector3>(vertex_count);
	rescalePositions(vertex_positions, vertex_positions_data, vertex_count, vertex_positions_stride);

	// find the optimal grid size using guided binary search
#if TRACE
	printf("source: %d vertices\n", int(vertex_count));
	printf("target: %d cells\n", int(target_cell_count));
#endif

	unsigned int* vertex_ids = allocator.allocate<unsigned int>(vertex_count);

	size_t table_size = hashBuckets2(vertex_count);
	unsigned int* table = allocator.allocate<unsigned int>(table_size);

	const int kInterpolationPasses = 5;

	// invariant: # of vertices in min_grid <= target_count
	int min_grid = 0;
	int max_grid = 1025;
	size_t min_vertices = 0;
	size_t max_vertices = vertex_count;

	// instead of starting in the middle, let's guess as to what the answer might be! surface point count usually grows as a square of grid size...
	int next_grid_size = int(sqrtf(float(target_cell_count)) + 0.5f);

	for (int pass = 0; pass < 10 + kInterpolationPasses; ++pass)
	{
		assert(min_vertices < target_vertex_count);
		assert(max_grid - min_grid > 1);

		// we clamp the prediction of the grid size to make sure that the search converges
		int grid_size = next_grid_size;
		grid_size = (grid_size <= min_grid) ? min_grid + 1 : (grid_size >= max_grid ? max_grid - 1 : grid_size);

		computeVertexIds(vertex_ids, vertex_positions, NULL, vertex_count, grid_size);
		size_t vertices = countVertexCells(table, table_size, vertex_ids, vertex_count);

#if TRACE
		printf("pass %d (%s): grid size %d, vertices %d, %s\n",
		    pass, (pass == 0) ? "guess" : (pass <= kInterpolationPasses ? "lerp" : "binary"),
		    grid_size, int(vertices),
		    (vertices <= target_vertex_count) ? "under" : "over");
#endif

		float tip = interpolate(float(target_vertex_count), float(min_grid), float(min_vertices), float(grid_size), float(vertices), float(max_grid), float(max_vertices));

		if (vertices <= target_vertex_count)
		{
			min_grid = grid_size;
			min_vertices = vertices;
		}
		else
		{
			max_grid = grid_size;
			max_vertices = vertices;
		}

		if (vertices == target_vertex_count || max_grid - min_grid <= 1)
			break;

		// we start by using interpolation search - it usually converges faster
		// however, interpolation search has a worst case of O(N) so we switch to binary search after a few iterations which converges in O(logN)
		next_grid_size = (pass < kInterpolationPasses) ? int(tip + 0.5f) : (min_grid + max_grid) / 2;
	}

	if (min_vertices == 0)
		return 0;

	// build vertex->cell association by mapping all vertices with the same quantized position to the same cell
	unsigned int* vertex_cells = allocator.allocate<unsigned int>(vertex_count);

	computeVertexIds(vertex_ids, vertex_positions, NULL, vertex_count, min_grid);
	size_t cell_count = fillVertexCells(table, table_size, vertex_cells, vertex_ids, vertex_count);

	// accumulate points into a reservoir for each target cell
	Reservoir* cell_reservoirs = allocator.allocate<Reservoir>(cell_count);
	memset(cell_reservoirs, 0, cell_count * sizeof(Reservoir));

	fillCellReservoirs(cell_reservoirs, cell_count, vertex_positions, vertex_colors, vertex_colors_stride, vertex_count, vertex_cells);

	// for each target cell, find the vertex with the minimal error
	unsigned int* cell_remap = allocator.allocate<unsigned int>(cell_count);
	float* cell_errors = allocator.allocate<float>(cell_count);

	// we scale the color weight to bring it to the same scale as position so that error addition makes sense
	float color_weight_scaled = color_weight * (min_grid == 1 ? 1.f : 1.f / (min_grid - 1));

	fillCellRemap(cell_remap, cell_errors, cell_count, vertex_cells, cell_reservoirs, vertex_positions, vertex_colors, vertex_colors_stride, color_weight_scaled * color_weight_scaled, vertex_count);

	// copy results to the output
	assert(cell_count <= target_vertex_count);
	memcpy(destination, cell_remap, sizeof(unsigned int) * cell_count);

#if TRACE
	// compute error
	float result_error = 0.f;

	for (size_t i = 0; i < cell_count; ++i)
		result_error = result_error < cell_errors[i] ? cell_errors[i] : result_error;

	printf("result: %d cells, %e error\n", int(cell_count), sqrtf(result_error));
#endif

	return cell_count;
}

float nanite_meshopt_simplifyScale(const float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride)
{
	using namespace nanite_meshoptimizer_simplifier;

	assert(vertex_positions_stride >= 12 && vertex_positions_stride <= 256);
	assert(vertex_positions_stride % sizeof(float) == 0);

	float extent = rescalePositions(NULL, vertex_positions, vertex_count, vertex_positions_stride);

	return extent;
}

// Keep implementation-only tracing macros local to the copied source unit.
#undef TRACESTATS
#undef TRACE
#pragma pop_macro("TRACESTATS")
#pragma pop_macro("TRACE")

// This file is part of meshoptimizer library; see meshoptimizer.h for version/license details

#include <assert.h>
#include <float.h>
#include <string.h>

// This work is based on:
// Fabian Giesen. Decoding Morton codes. 2009
namespace nanite_meshoptimizer_spatialorder
{

// "Insert" two 0 bits after each of the 20 low bits of x
inline unsigned long long part1By2(unsigned long long x)
{
	x &= 0x000fffffull;                          // x = ---- ---- ---- ---- ---- ---- ---- ---- ---- ---- ---- jihg fedc ba98 7654 3210
	x = (x ^ (x << 32)) & 0x000f00000000ffffull; // x = ---- ---- ---- jihg ---- ---- ---- ---- ---- ---- ---- ---- fedc ba98 7654 3210
	x = (x ^ (x << 16)) & 0x000f0000ff0000ffull; // x = ---- ---- ---- jihg ---- ---- ---- ---- fedc ba98 ---- ---- ---- ---- 7654 3210
	x = (x ^ (x << 8)) & 0x000f00f00f00f00full;  // x = ---- ---- ---- jihg ---- ---- fedc ---- ---- ba98 ---- ---- 7654 ---- ---- 3210
	x = (x ^ (x << 4)) & 0x00c30c30c30c30c3ull;  // x = ---- ---- ji-- --hg ---- fe-- --dc ---- ba-- --98 ---- 76-- --54 ---- 32-- --10
	x = (x ^ (x << 2)) & 0x0249249249249249ull;  // x = ---- --j- -i-- h--g --f- -e-- d--c --b- -a-- 9--8 --7- -6-- 5--4 --3- -2-- 1--0
	return x;
}

static void computeOrder(unsigned long long* result, const float* vertex_positions_data, size_t vertex_count, size_t vertex_positions_stride, bool morton)
{
	size_t vertex_stride_float = vertex_positions_stride / sizeof(float);

	float minv[3] = {FLT_MAX, FLT_MAX, FLT_MAX};
	float maxv[3] = {-FLT_MAX, -FLT_MAX, -FLT_MAX};

	for (size_t i = 0; i < vertex_count; ++i)
	{
		const float* v = vertex_positions_data + i * vertex_stride_float;

		for (int j = 0; j < 3; ++j)
		{
			float vj = v[j];

			minv[j] = minv[j] > vj ? vj : minv[j];
			maxv[j] = maxv[j] < vj ? vj : maxv[j];
		}
	}

	float extent = 0.f;

	extent = (maxv[0] - minv[0]) < extent ? extent : (maxv[0] - minv[0]);
	extent = (maxv[1] - minv[1]) < extent ? extent : (maxv[1] - minv[1]);
	extent = (maxv[2] - minv[2]) < extent ? extent : (maxv[2] - minv[2]);

	// rescale each axis to 16 bits to get 48-bit Morton codes
	float scale = extent == 0 ? 0.f : 65535.f / extent;

	// generate Morton order based on the position inside a unit cube
	for (size_t i = 0; i < vertex_count; ++i)
	{
		const float* v = vertex_positions_data + i * vertex_stride_float;

		int x = int((v[0] - minv[0]) * scale + 0.5f);
		int y = int((v[1] - minv[1]) * scale + 0.5f);
		int z = int((v[2] - minv[2]) * scale + 0.5f);

		if (morton)
			result[i] = part1By2(x) | (part1By2(y) << 1) | (part1By2(z) << 2);
		else
			result[i] = ((unsigned long long)x << 0) | ((unsigned long long)y << 20) | ((unsigned long long)z << 40);
	}
}

static void radixSort10(unsigned int* destination, const unsigned int* source, const unsigned short* keys, size_t count)
{
	unsigned int hist[1024];
	memset(hist, 0, sizeof(hist));

	// compute histogram (assume keys are 10-bit)
	for (size_t i = 0; i < count; ++i)
		hist[keys[i]]++;

	unsigned int sum = 0;

	// replace histogram data with prefix histogram sums in-place
	for (int i = 0; i < 1024; ++i)
	{
		unsigned int h = hist[i];
		hist[i] = sum;
		sum += h;
	}

	assert(sum == count);

	// reorder values
	for (size_t i = 0; i < count; ++i)
	{
		unsigned int id = keys[source[i]];

		destination[hist[id]++] = source[i];
	}
}

static void computeHistogram(unsigned int (&hist)[256][2], const unsigned short* data, size_t count)
{
	memset(hist, 0, sizeof(hist));

	// compute 2 8-bit histograms in parallel
	for (size_t i = 0; i < count; ++i)
	{
		unsigned long long id = data[i];

		hist[(id >> 0) & 255][0]++;
		hist[(id >> 8) & 255][1]++;
	}

	unsigned int sum0 = 0, sum1 = 0;

	// replace histogram data with prefix histogram sums in-place
	for (int i = 0; i < 256; ++i)
	{
		unsigned int h0 = hist[i][0], h1 = hist[i][1];

		hist[i][0] = sum0;
		hist[i][1] = sum1;

		sum0 += h0;
		sum1 += h1;
	}

	assert(sum0 == count && sum1 == count);
}

static void radixPass(unsigned int* destination, const unsigned int* source, const unsigned short* keys, size_t count, unsigned int (&hist)[256][2], int pass)
{
	int bitoff = pass * 8;

	for (size_t i = 0; i < count; ++i)
	{
		unsigned int id = unsigned(keys[source[i]] >> bitoff) & 255;

		destination[hist[id][pass]++] = source[i];
	}
}

static void partitionPoints(unsigned int* target, const unsigned int* order, const unsigned char* sides, size_t split, size_t count)
{
	size_t l = 0, r = split;

	for (size_t i = 0; i < count; ++i)
	{
		unsigned char side = sides[order[i]];
		target[side ? r : l] = order[i];
		l += 1;
		l -= side;
		r += side;
	}

	assert(l == split && r == count);
}

static void splitPoints(unsigned int* destination, unsigned int* orderx, unsigned int* ordery, unsigned int* orderz, const unsigned long long* keys, size_t count, void* scratch, size_t cluster_size)
{
	if (count <= cluster_size)
	{
		memcpy(destination, orderx, count * sizeof(unsigned int));
		return;
	}

	unsigned int* axes[3] = {orderx, ordery, orderz};

	int bestk = -1;
	unsigned int bestdim = 0;

	for (int k = 0; k < 3; ++k)
	{
		const unsigned int mask = (1 << 20) - 1;
		unsigned int dim = (unsigned(keys[axes[k][count - 1]] >> (k * 20)) & mask) - (unsigned(keys[axes[k][0]] >> (k * 20)) & mask);

		if (dim >= bestdim)
		{
			bestk = k;
			bestdim = dim;
		}
	}

	assert(bestk >= 0);

	// split roughly in half, with the left split always being aligned to cluster size
	size_t split = ((count / 2) + cluster_size - 1) / cluster_size * cluster_size;
	assert(split > 0 && split < count);

	// mark sides of split for partitioning
	unsigned char* sides = static_cast<unsigned char*>(scratch) + count * sizeof(unsigned int);

	for (size_t i = 0; i < split; ++i)
		sides[axes[bestk][i]] = 0;

	for (size_t i = split; i < count; ++i)
		sides[axes[bestk][i]] = 1;

	// partition all axes into two sides, maintaining order
	unsigned int* temp = static_cast<unsigned int*>(scratch);

	for (int k = 0; k < 3; ++k)
	{
		if (k == bestk)
			continue;

		unsigned int* axis = axes[k];
		memcpy(temp, axis, sizeof(unsigned int) * count);
		partitionPoints(axis, temp, sides, split, count);
	}

	// recursion depth is logarithmic and bounded as we always split in approximately half
	splitPoints(destination, orderx, ordery, orderz, keys, split, scratch, cluster_size);
	splitPoints(destination + split, orderx + split, ordery + split, orderz + split, keys, count - split, scratch, cluster_size);
}

} // namespace nanite_meshoptimizer_spatialorder

void nanite_meshopt_spatialSortRemap(unsigned int* destination, const float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride)
{
	using namespace nanite_meshoptimizer_spatialorder;

	assert(vertex_positions_stride >= 12 && vertex_positions_stride <= 256);
	assert(vertex_positions_stride % sizeof(float) == 0);

	nanite_meshopt_Allocator allocator;

	unsigned long long* keys = allocator.allocate<unsigned long long>(vertex_count);
	computeOrder(keys, vertex_positions, vertex_count, vertex_positions_stride, /* morton= */ true);

	unsigned int* scratch = allocator.allocate<unsigned int>(vertex_count * 2); // 4b for order + 2b for keys
	unsigned short* keyk = (unsigned short*)(scratch + vertex_count);

	for (size_t i = 0; i < vertex_count; ++i)
		destination[i] = unsigned(i);

	unsigned int* order[] = {scratch, destination};

	// 5-pass radix sort computes the resulting order into scratch
	for (int k = 0; k < 5; ++k)
	{
		// copy 10-bit key segments into keyk to reduce cache pressure during radix pass
		for (size_t i = 0; i < vertex_count; ++i)
			keyk[i] = (unsigned short)((keys[i] >> (k * 10)) & 1023);

		radixSort10(order[k % 2], order[(k + 1) % 2], keyk, vertex_count);
	}

	// since our remap table is mapping old=>new, we need to reverse it
	for (size_t i = 0; i < vertex_count; ++i)
		destination[scratch[i]] = unsigned(i);
}

void nanite_meshopt_spatialSortTriangles(unsigned int* destination, const unsigned int* indices, size_t index_count, const float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride)
{
	using namespace nanite_meshoptimizer_spatialorder;

	assert(index_count % 3 == 0);
	assert(vertex_positions_stride >= 12 && vertex_positions_stride <= 256);
	assert(vertex_positions_stride % sizeof(float) == 0);

	(void)vertex_count;

	size_t face_count = index_count / 3;
	size_t vertex_stride_float = vertex_positions_stride / sizeof(float);

	nanite_meshopt_Allocator allocator;

	float* centroids = allocator.allocate<float>(face_count * 3);

	for (size_t i = 0; i < face_count; ++i)
	{
		unsigned int a = indices[i * 3 + 0], b = indices[i * 3 + 1], c = indices[i * 3 + 2];
		assert(a < vertex_count && b < vertex_count && c < vertex_count);

		const float* va = vertex_positions + a * vertex_stride_float;
		const float* vb = vertex_positions + b * vertex_stride_float;
		const float* vc = vertex_positions + c * vertex_stride_float;

		centroids[i * 3 + 0] = (va[0] + vb[0] + vc[0]) / 3.f;
		centroids[i * 3 + 1] = (va[1] + vb[1] + vc[1]) / 3.f;
		centroids[i * 3 + 2] = (va[2] + vb[2] + vc[2]) / 3.f;
	}

	unsigned int* remap = allocator.allocate<unsigned int>(face_count);

	nanite_meshopt_spatialSortRemap(remap, centroids, face_count, sizeof(float) * 3);

	// support in-order remap
	if (destination == indices)
	{
		unsigned int* indices_copy = allocator.allocate<unsigned int>(index_count);
		memcpy(indices_copy, indices, index_count * sizeof(unsigned int));
		indices = indices_copy;
	}

	for (size_t i = 0; i < face_count; ++i)
	{
		unsigned int a = indices[i * 3 + 0], b = indices[i * 3 + 1], c = indices[i * 3 + 2];
		unsigned int r = remap[i];

		destination[r * 3 + 0] = a;
		destination[r * 3 + 1] = b;
		destination[r * 3 + 2] = c;
	}
}

void nanite_meshopt_spatialClusterPoints(unsigned int* destination, const float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride, size_t cluster_size)
{
	using namespace nanite_meshoptimizer_spatialorder;

	assert(vertex_positions_stride >= 12 && vertex_positions_stride <= 256);
	assert(vertex_positions_stride % sizeof(float) == 0);
	assert(cluster_size > 0);

	nanite_meshopt_Allocator allocator;

	unsigned long long* keys = allocator.allocate<unsigned long long>(vertex_count);
	computeOrder(keys, vertex_positions, vertex_count, vertex_positions_stride, /* morton= */ false);

	unsigned int* order = allocator.allocate<unsigned int>(vertex_count * 3);
	unsigned int* scratch = allocator.allocate<unsigned int>(vertex_count * 2); // 4b for order + 1b for side or 2b for keys
	unsigned short* keyk = reinterpret_cast<unsigned short*>(scratch + vertex_count);

	for (int k = 0; k < 3; ++k)
	{
		// copy 16-bit key segments into keyk to reduce cache pressure during radix pass
		for (size_t i = 0; i < vertex_count; ++i)
			keyk[i] = (unsigned short)(keys[i] >> (k * 20));

		unsigned int hist[256][2];
		computeHistogram(hist, keyk, vertex_count);

		for (size_t i = 0; i < vertex_count; ++i)
			order[k * vertex_count + i] = unsigned(i);

		radixPass(scratch, order + k * vertex_count, keyk, vertex_count, hist, 0);
		radixPass(order + k * vertex_count, scratch, keyk, vertex_count, hist, 1);
	}

	splitPoints(destination, order, order + vertex_count, order + 2 * vertex_count, keys, vertex_count, scratch, cluster_size);
}

// This file is part of meshoptimizer library; see meshoptimizer.h for version/license details

#include <assert.h>
#include <string.h>

#pragma push_macro("NANITE_MESHOPTIMIZER_NO_SIMD")
#pragma push_macro("SIMD_SSE")
#pragma push_macro("SIMD_AVX")
#pragma push_macro("SIMD_NEON")
#pragma push_macro("SIMD_WASM")
#pragma push_macro("SIMD_FALLBACK")
#pragma push_macro("SIMD_TARGET")
#pragma push_macro("SIMD_LATENCYOPT")
#pragma push_macro("SIMD_UNREACHABLE")
#pragma push_macro("TRACE")
#pragma push_macro("wasmx_splat_v32x4")
#pragma push_macro("wasmx_unpacklo_v8x16")
#pragma push_macro("wasmx_unpackhi_v8x16")
#pragma push_macro("wasmx_unpacklo_v16x8")
#pragma push_macro("wasmx_unpackhi_v16x8")
#pragma push_macro("wasmx_unpacklo_v64x2")
#pragma push_macro("wasmx_unpackhi_v64x2")
// The block below auto-detects SIMD ISA that can be used on the target platform
#ifndef NANITE_MESHOPTIMIZER_NO_SIMD

// The SIMD implementation requires SSSE3+POPCNT, which can be enabled unconditionally through compiler settings
#if defined(__AVX__) || (defined(__SSSE3__) && defined(__POPCNT__))
#define SIMD_SSE
#endif

// An experimental implementation using AVX512 instructions; it's only enabled when AVX512 is enabled through compiler settings
#if defined(__AVX512VBMI2__) && defined(__AVX512VBMI__) && defined(__AVX512VL__)
#undef SIMD_SSE
#define SIMD_AVX
#endif

// MSVC supports compiling SSSE3+POPCNT code regardless of compile options; we use a cpuid-based scalar fallback
#if !defined(SIMD_SSE) && !defined(SIMD_AVX) && defined(_MSC_VER) && !defined(__clang__) && (defined(_M_IX86) || (defined(_M_X64) && !defined(_M_ARM64EC)))
#define SIMD_SSE
#define SIMD_FALLBACK
#endif

// GCC 4.9+ and clang 3.8+ support targeting SIMD ISA from individual functions; we use a cpuid-based scalar fallback
#if !defined(SIMD_SSE) && !defined(SIMD_AVX) && ((defined(__clang__) && __clang_major__ * 100 + __clang_minor__ >= 308) || (defined(__GNUC__) && __GNUC__ * 100 + __GNUC_MINOR__ >= 409)) && (defined(__i386__) || defined(__x86_64__))
#define SIMD_SSE
#define SIMD_FALLBACK
#define SIMD_TARGET __attribute__((target("ssse3,popcnt")))
#endif

// GCC/clang define these when NEON support is available
#if defined(__ARM_NEON__) || defined(__ARM_NEON)
#define SIMD_NEON
#endif

// On MSVC, we assume that ARM builds always target NEON-capable devices
#if !defined(SIMD_NEON) && defined(_MSC_VER) && (defined(_M_ARM) || defined(_M_ARM64) || defined(_M_ARM64EC))
#define SIMD_NEON
#endif

// When targeting Wasm SIMD we can't use runtime cpuid checks so we unconditionally enable SIMD
#if defined(__wasm_simd128__)
#define SIMD_WASM
// Prevent compiling other variant when wasm simd compilation is active
#undef SIMD_NEON
#undef SIMD_SSE
#undef SIMD_AVX
#endif

#ifndef SIMD_TARGET
#define SIMD_TARGET
#endif

// When targeting AArch64/x64, optimize for latency to allow decoding of individual 16-byte groups to overlap
// We don't do this for 32-bit systems because we need 64-bit math for this and this will hurt in-order CPUs
#if (defined(__x86_64__) || defined(_M_X64) || defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC)) && !defined(NANITE_MESHOPTIMIZER_VERTEXCODEC_SIMDNOLOPT)
#define SIMD_LATENCYOPT
#endif

// In switch dispatch, marking default case as unreachable allows to remove redundant bounds checks
#if defined(__GNUC__)
#define SIMD_UNREACHABLE() __builtin_unreachable()
#elif defined(_MSC_VER)
#define SIMD_UNREACHABLE() __assume(false)
#else
#define SIMD_UNREACHABLE() assert(!"Unreachable")
#endif

#endif // !NANITE_MESHOPTIMIZER_NO_SIMD

#ifdef SIMD_SSE
#include <nmmintrin.h>
#endif

#if defined(SIMD_SSE) && defined(SIMD_FALLBACK)
#ifdef _MSC_VER
#include <intrin.h> // __cpuid
#else
#include <cpuid.h> // __cpuid
#endif
#endif

#ifdef SIMD_AVX
#include <immintrin.h>
#endif

#ifdef SIMD_NEON
#if defined(_MSC_VER) && !defined(__clang__) && defined(_M_ARM64)
#include <arm64_neon.h>
#else
#include <arm_neon.h>
#endif
#endif

#ifdef SIMD_WASM
#include <wasm_simd128.h>
#endif

#ifndef TRACE
#define TRACE 0
#endif

#if TRACE
#include <stdio.h>
#endif

#ifdef SIMD_WASM
#define wasmx_splat_v32x4(v, i) wasm_i32x4_shuffle(v, v, i, i, i, i)
#define wasmx_unpacklo_v8x16(a, b) wasm_i8x16_shuffle(a, b, 0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23)
#define wasmx_unpackhi_v8x16(a, b) wasm_i8x16_shuffle(a, b, 8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31)
#define wasmx_unpacklo_v16x8(a, b) wasm_i16x8_shuffle(a, b, 0, 8, 1, 9, 2, 10, 3, 11)
#define wasmx_unpackhi_v16x8(a, b) wasm_i16x8_shuffle(a, b, 4, 12, 5, 13, 6, 14, 7, 15)
#define wasmx_unpacklo_v64x2(a, b) wasm_i64x2_shuffle(a, b, 0, 2)
#define wasmx_unpackhi_v64x2(a, b) wasm_i64x2_shuffle(a, b, 1, 3)
#endif

namespace nanite_meshoptimizer_vertexcodec
{

const unsigned char kVertexHeader = 0xa0;

static int gEncodeVertexVersion = 1;
const int kDecodeVertexVersion = 1;

const size_t kVertexBlockSizeBytes = 8192;
const size_t kVertexBlockMaxSize = 256;
const size_t kByteGroupSize = 16;
const size_t kByteGroupDecodeLimit = 24;
const size_t kTailMinSizeV0 = 32;
const size_t kTailMinSizeV1 = 24;

static const int kBitsV0[4] = {0, 2, 4, 8};
static const int kBitsV1[5] = {0, 1, 2, 4, 8};

const int kEncodeDefaultLevel = 2;

static size_t getVertexBlockSize(size_t vertex_size)
{
	// make sure the entire block fits into the scratch buffer and is aligned to byte group size
	// note: the block size is implicitly part of the format, so we can't change it without breaking compatibility
	size_t result = (kVertexBlockSizeBytes / vertex_size) & ~(kByteGroupSize - 1);

	return (result < kVertexBlockMaxSize) ? result : kVertexBlockMaxSize;
}

inline unsigned int rotate(unsigned int v, int r)
{
	return (v << r) | (v >> ((32 - r) & 31));
}

template <typename T>
inline T zigzag(T v)
{
	return (0 - (v >> (sizeof(T) * 8 - 1))) ^ (v << 1);
}

template <typename T>
inline T unzigzag(T v)
{
	return (0 - (v & 1)) ^ (v >> 1);
}

#if TRACE
struct Stats
{
	size_t size;
	size_t header;  // bytes for header
	size_t bitg[9]; // bytes for bit groups
	size_t bitc[8]; // bit consistency: how many bits are shared between all bytes in a group
	size_t ctrl[4]; // number of control groups
};

static Stats* bytestats = NULL;
static Stats vertexstats[256];
#endif

static bool encodeBytesGroupZero(const unsigned char* buffer)
{
	assert(kByteGroupSize == sizeof(unsigned long long) * 2);

	unsigned long long v[2];
	memcpy(v, buffer, sizeof(v));

	return (v[0] | v[1]) == 0;
}

static size_t encodeBytesGroupMeasure(const unsigned char* buffer, int bits)
{
	assert(bits >= 0 && bits <= 8);
	assert(kByteGroupSize == sizeof(unsigned long long) * 2);

	if (bits == 0)
		return encodeBytesGroupZero(buffer) ? 0 : size_t(-1);

	if (bits == 8)
		return kByteGroupSize;

	unsigned long long v[2];
	memcpy(v, buffer, sizeof(v));

	unsigned long long sent = ((1ull << bits) - 1) * 0x0101010101010101ull;
	unsigned long long mask = 0x8080808080808080ull;

	// each byte gets high bit 1 iff x >= sentinel; subtraction borrows high bit, so we need to reset high bit to 1 for all bytes that already had it as 1
	unsigned long long m0 = (((v[0] | mask) - sent) | v[0]) & mask;
	unsigned long long m1 = (((v[1] | mask) - sent) | v[1]) & mask;

	// adds all bytes together to get the number of bytes that were >= sentinel
	size_t rest = size_t((((m0 >> 7) + (m1 >> 7)) * 0x0101010101010101ull) >> 56);

	return kByteGroupSize / 8 * bits + rest;
}

static unsigned char* encodeBytesGroup(unsigned char* data, const unsigned char* buffer, int bits)
{
	assert(bits >= 0 && bits <= 8);
	assert(kByteGroupSize % 8 == 0);

	if (bits == 0)
		return data;

	if (bits == 8)
	{
		memcpy(data, buffer, kByteGroupSize);
		return data + kByteGroupSize;
	}

	assert(8 % bits == 0);
	size_t byte_size = size_t(8) >> (bits >> 1); // 8 / bits for bits 1/2/4

	// fixed portion: bits bits for each value
	// variable portion: full byte for each out-of-range value (using 1...1 as sentinel)
	unsigned char sentinel = (1 << bits) - 1;

	for (size_t i = 0; i < kByteGroupSize; i += byte_size)
	{
		unsigned char byte = 0;

		for (size_t k = 0; k < byte_size; ++k)
		{
			unsigned char enc = (buffer[i + k] >= sentinel) ? sentinel : buffer[i + k];

			byte <<= bits;
			byte |= enc;
		}

		// encode 1-bit groups in reverse bit order
		// this makes them faster to decode alongside other groups
		if (bits == 1)
			byte = (unsigned char)(((byte * 0x80200802ull) & 0x0884422110ull) * 0x0101010101ull >> 32);

		*data++ = byte;
	}

	for (size_t i = 0; i < kByteGroupSize; ++i)
	{
		unsigned char v = buffer[i];

		// branchless append of out-of-range values
		*data = v;
		data += v >= sentinel;
	}

	return data;
}

static unsigned char* encodeBytes(unsigned char* data, unsigned char* data_end, const unsigned char* buffer, size_t buffer_size, const int bits[4])
{
	assert(buffer_size % kByteGroupSize == 0);

	unsigned char* header = data;

	// round number of groups to 4 to get number of header bytes
	size_t header_size = (buffer_size / kByteGroupSize + 3) / 4;

	if (size_t(data_end - data) < header_size)
		return NULL;

	data += header_size;

	memset(header, 0, header_size);

	int last_bits = -1;

	for (size_t i = 0; i < buffer_size; i += kByteGroupSize)
	{
		if (size_t(data_end - data) < kByteGroupDecodeLimit)
			return NULL;

		int best_bitk = 3;
		size_t best_size = encodeBytesGroupMeasure(buffer + i, bits[best_bitk]);

		for (int bitk = 0; bitk < 3; ++bitk)
		{
			size_t size = encodeBytesGroupMeasure(buffer + i, bits[bitk]);

			// favor consistent bit selection across groups, but never replace literals
			if (size < best_size || (size == best_size && bits[bitk] == last_bits && bits[best_bitk] != 8))
			{
				best_bitk = bitk;
				best_size = size;
			}
		}

		size_t header_offset = i / kByteGroupSize;
		header[header_offset / 4] |= best_bitk << ((header_offset % 4) * 2);

		int best_bits = bits[best_bitk];
		unsigned char* next = encodeBytesGroup(data, buffer + i, best_bits);

		assert(data + best_size == next);
		data = next;
		last_bits = best_bits;

#if TRACE
		bytestats->bitg[best_bits] += best_size;
#endif
	}

#if TRACE
	bytestats->header += header_size;
#endif

	return data;
}

template <typename T, bool Xor>
static void encodeDeltas4(unsigned char* buffer, const unsigned char* vertex, size_t vertex_count, size_t vertex_size, const unsigned char* last_vertex, int rot)
{
	for (size_t i = 0; i < vertex_count; ++i)
	{
		for (size_t k = 0; k < 4; k += sizeof(T))
		{
			T p = last_vertex[k];
			for (size_t j = 1; j < sizeof(T); ++j)
				p |= last_vertex[k + j] << (j * 8);

			T v = vertex[k];
			for (size_t j = 1; j < sizeof(T); ++j)
				v |= vertex[k + j] << (j * 8);

			T d = Xor ? T(rotate(v ^ p, rot)) : zigzag(T(v - p));

			for (size_t j = 0; j < sizeof(T); ++j)
				buffer[(k + j) * kVertexBlockMaxSize + i] = (unsigned char)(d >> (j * 8));
		}

		last_vertex = vertex;
		vertex += vertex_size;
	}
}

static void encodeDeltas(unsigned char* buffer, const unsigned char* vertex_data, size_t vertex_count, size_t vertex_size, const unsigned char last_vertex[256], size_t k, int channel)
{
	// encode deltas for a single channel (4 bytes per vertex) into [buffer + 0..3 * kVertexBlockMaxSize]
	switch (channel & 3)
	{
	case 0:
		return encodeDeltas4<unsigned char, false>(buffer, vertex_data + k, vertex_count, vertex_size, last_vertex + k, 0);
	case 1:
		return encodeDeltas4<unsigned short, false>(buffer, vertex_data + k, vertex_count, vertex_size, last_vertex + k, 0);
	case 2:
		return encodeDeltas4<unsigned int, true>(buffer, vertex_data + k, vertex_count, vertex_size, last_vertex + k, channel >> 4);
	default:
		assert(!"Unsupported channel encoding"); // unreachable
	}
}

static int estimateBits(unsigned char v)
{
	return v <= 15 ? (v <= 3 ? (v == 0 ? 0 : 2) : 4) : 8;
}

static int estimateRotate(const unsigned char* vertex_data, size_t vertex_count, size_t vertex_size, size_t k, size_t group_size)
{
	size_t sizes[8] = {};

	const unsigned char* vertex = vertex_data + k;
	unsigned int last = vertex[0] | (vertex[1] << 8) | (vertex[2] << 16) | (vertex[3] << 24);

	for (size_t i = 0; i < vertex_count; i += group_size)
	{
		unsigned int bitg = 0;

		// calculate bit consistency mask for the group
		for (size_t j = 0; j < group_size && i + j < vertex_count; ++j)
		{
			unsigned int v = vertex[0] | (vertex[1] << 8) | (vertex[2] << 16) | (vertex[3] << 24);
			unsigned int d = v ^ last;

			bitg |= d;
			last = v;
			vertex += vertex_size;
		}

#if TRACE
		for (int j = 0; j < 32; ++j)
			vertexstats[k + (j / 8)].bitc[j % 8] += (i + group_size < vertex_count ? group_size : vertex_count - i) * (1 - ((bitg >> j) & 1));
#endif

		for (int j = 0; j < 8; ++j)
		{
			unsigned int bitr = rotate(bitg, j);

			sizes[j] += estimateBits((unsigned char)(bitr >> 0)) + estimateBits((unsigned char)(bitr >> 8));
			sizes[j] += estimateBits((unsigned char)(bitr >> 16)) + estimateBits((unsigned char)(bitr >> 24));
		}
	}

	int best_rot = 0;
	for (int rot = 1; rot < 8; ++rot)
		best_rot = (sizes[rot] < sizes[best_rot]) ? rot : best_rot;

	return best_rot;
}

static int estimateChannel(const unsigned char* vertex_data, size_t vertex_count, size_t vertex_size, size_t k, size_t vertex_block_size, size_t block_skip, int max_channel, int xor_rot)
{
	unsigned char blocks[kVertexBlockMaxSize * 4];
	assert(vertex_block_size <= kVertexBlockMaxSize);

	unsigned char last_vertex[256] = {};

	size_t sizes[3] = {};
	assert(max_channel <= 3);

	for (size_t i = 0; i < vertex_count; i += vertex_block_size * block_skip)
	{
		size_t block_size = i + vertex_block_size < vertex_count ? vertex_block_size : vertex_count - i;
		size_t block_size_aligned = (block_size + kByteGroupSize - 1) & ~(kByteGroupSize - 1);

		memcpy(last_vertex, vertex_data + (i == 0 ? 0 : i - 1) * vertex_size, vertex_size);

		// we sometimes encode elements we didn't fill when rounding to kByteGroupSize
		if (block_size < block_size_aligned)
			for (size_t j = 0; j < 4; ++j)
				memset(blocks + j * kVertexBlockMaxSize + block_size, 0, block_size_aligned - block_size);

		for (int channel = 0; channel < max_channel; ++channel)
			for (size_t j = 0; j < 4; ++j)
			{
				// fill blocks with deltas for 4 bytes per vertex (current channel) at once
				if (j == 0)
					encodeDeltas(blocks, vertex_data + i * vertex_size, block_size, vertex_size, last_vertex, k, channel | (xor_rot << 4));

				const unsigned char* block = blocks + j * kVertexBlockMaxSize;

				for (size_t ig = 0; ig < block_size; ig += kByteGroupSize)
				{
					// to maximize encoding performance we only evaluate 1/2/4/8 bit groups
					size_t size1 = encodeBytesGroupMeasure(block + ig, 1);
					size_t size2 = encodeBytesGroupMeasure(block + ig, 2);
					size_t size4 = encodeBytesGroupMeasure(block + ig, 4);
					size_t size8 = encodeBytesGroupMeasure(block + ig, 8);

					size_t best_size = size1 < size2 ? size1 : size2;
					best_size = best_size < size4 ? best_size : size4;
					best_size = best_size < size8 ? best_size : size8;

					sizes[channel] += best_size;
				}
			}
	}

	int best_channel = 0;
	for (int channel = 1; channel < max_channel; ++channel)
		best_channel = (sizes[channel] < sizes[best_channel]) ? channel : best_channel;

	return best_channel == 2 ? best_channel | (xor_rot << 4) : best_channel;
}

static bool estimateControlZero(const unsigned char* buffer, size_t vertex_count_aligned)
{
	for (size_t i = 0; i < vertex_count_aligned; i += kByteGroupSize)
		if (!encodeBytesGroupZero(buffer + i))
			return false;

	return true;
}

static int estimateControl(const unsigned char* buffer, size_t vertex_count, size_t vertex_count_aligned, int level)
{
	if (estimateControlZero(buffer, vertex_count_aligned))
		return 2; // zero encoding

	if (level == 0)
		return 1; // 1248 encoding in level 0 for encoding speed

	// round number of groups to 4 to get number of header bytes
	size_t header_size = (vertex_count_aligned / kByteGroupSize + 3) / 4;

	size_t est_bytes0 = header_size, est_bytes1 = header_size;

	for (size_t i = 0; i < vertex_count_aligned; i += kByteGroupSize)
	{
		// assumes kBitsV1[] = {0, 1, 2, 4, 8} for performance
		size_t size0 = encodeBytesGroupMeasure(buffer + i, 0);
		size_t size1 = encodeBytesGroupMeasure(buffer + i, 1);
		size_t size2 = encodeBytesGroupMeasure(buffer + i, 2);
		size_t size4 = encodeBytesGroupMeasure(buffer + i, 4);
		size_t size8 = encodeBytesGroupMeasure(buffer + i, 8);

		// both control modes have access to 1/2/4 bit encoding
		size_t size12 = size1 < size2 ? size1 : size2;
		size_t size124 = size12 < size4 ? size12 : size4;

		// each control mode has access to 0/8 bit encoding respectively
		est_bytes0 += size124 < size0 ? size124 : size0;
		est_bytes1 += size124 < size8 ? size124 : size8;
	}

	// pick shortest control entry but prefer literal encoding
	if (est_bytes0 < vertex_count || est_bytes1 < vertex_count)
		return est_bytes0 < est_bytes1 ? 0 : 1;
	else
		return 3; // literal encoding
}

static unsigned char* encodeVertexBlock(unsigned char* data, unsigned char* data_end, const unsigned char* vertex_data, size_t vertex_count, size_t vertex_size, unsigned char last_vertex[256], const unsigned char* channels, int version, int level)
{
	assert(vertex_count > 0 && vertex_count <= kVertexBlockMaxSize);
	assert(vertex_size % 4 == 0);

	unsigned char buffers[kVertexBlockMaxSize * 4];
	assert(kVertexBlockMaxSize % kByteGroupSize == 0);

	size_t vertex_count_aligned = (vertex_count + kByteGroupSize - 1) & ~(kByteGroupSize - 1);

	// we sometimes encode elements we didn't fill when rounding to kByteGroupSize
	memset(buffers, 0, sizeof(buffers));

	size_t control_size = version == 0 ? 0 : vertex_size / 4;
	if (size_t(data_end - data) < control_size)
		return NULL;

	unsigned char* control = data;
	data += control_size;

	memset(control, 0, control_size);

	for (size_t k = 0; k < vertex_size; ++k)
	{
		// fill buffers with deltas for 4 bytes per vertex (current channel) at once
		if (k % 4 == 0)
			encodeDeltas(buffers, vertex_data, vertex_count, vertex_size, last_vertex, k, version == 0 ? 0 : channels[k / 4]);

		const unsigned char* buffer = buffers + (k % 4) * kVertexBlockMaxSize;

#if TRACE
		const unsigned char* olddata = data;
		bytestats = &vertexstats[k];
#endif

		int ctrl = 0;

		if (version != 0)
		{
			ctrl = estimateControl(buffer, vertex_count, vertex_count_aligned, level);

			assert(unsigned(ctrl) < 4);
			control[k / 4] |= ctrl << ((k % 4) * 2);

#if TRACE
			vertexstats[k].ctrl[ctrl]++;
#endif
		}

		if (ctrl == 3)
		{
			// literal encoding
			if (size_t(data_end - data) < vertex_count)
				return NULL;

			memcpy(data, buffer, vertex_count);
			data += vertex_count;
		}
		else if (ctrl != 2) // non-zero encoding
		{
			data = encodeBytes(data, data_end, buffer, vertex_count_aligned, version == 0 ? kBitsV0 : kBitsV1 + ctrl);
			if (!data)
				return NULL;
		}

#if TRACE
		bytestats = NULL;
		vertexstats[k].size += data - olddata;
#endif
	}

	memcpy(last_vertex, &vertex_data[vertex_size * (vertex_count - 1)], vertex_size);

	return data;
}

#if defined(SIMD_FALLBACK) || (!defined(SIMD_SSE) && !defined(SIMD_NEON) && !defined(SIMD_AVX) && !defined(SIMD_WASM))
static const unsigned char* decodeBytesGroup(const unsigned char* data, unsigned char* buffer, int bits)
{
#define READ() byte = *data++
#define NEXT(bits) enc = byte >> (8 - bits), byte <<= bits, encv = *data_var, *buffer++ = (enc == (1 << bits) - 1) ? encv : enc, data_var += (enc == (1 << bits) - 1)

	unsigned char byte, enc, encv;
	const unsigned char* data_var;

	switch (bits)
	{
	case 0:
		memset(buffer, 0, kByteGroupSize);
		return data;
	case 1:
		data_var = data + 2;

		// 2 groups with 8 1-bit values in each byte (reversed from the order in other groups)
		READ();
		byte = (unsigned char)(((byte * 0x80200802ull) & 0x0884422110ull) * 0x0101010101ull >> 32);
		NEXT(1), NEXT(1), NEXT(1), NEXT(1), NEXT(1), NEXT(1), NEXT(1), NEXT(1);
		READ();
		byte = (unsigned char)(((byte * 0x80200802ull) & 0x0884422110ull) * 0x0101010101ull >> 32);
		NEXT(1), NEXT(1), NEXT(1), NEXT(1), NEXT(1), NEXT(1), NEXT(1), NEXT(1);

		return data_var;
	case 2:
		data_var = data + 4;

		// 4 groups with 4 2-bit values in each byte
		READ(), NEXT(2), NEXT(2), NEXT(2), NEXT(2);
		READ(), NEXT(2), NEXT(2), NEXT(2), NEXT(2);
		READ(), NEXT(2), NEXT(2), NEXT(2), NEXT(2);
		READ(), NEXT(2), NEXT(2), NEXT(2), NEXT(2);

		return data_var;
	case 4:
		data_var = data + 8;

		// 8 groups with 2 4-bit values in each byte
		READ(), NEXT(4), NEXT(4);
		READ(), NEXT(4), NEXT(4);
		READ(), NEXT(4), NEXT(4);
		READ(), NEXT(4), NEXT(4);
		READ(), NEXT(4), NEXT(4);
		READ(), NEXT(4), NEXT(4);
		READ(), NEXT(4), NEXT(4);
		READ(), NEXT(4), NEXT(4);

		return data_var;
	case 8:
		memcpy(buffer, data, kByteGroupSize);
		return data + kByteGroupSize;
	default:
		assert(!"Unexpected bit length"); // unreachable
		return data;
	}

#undef READ
#undef NEXT
}

static const unsigned char* decodeBytes(const unsigned char* data, const unsigned char* data_end, unsigned char* buffer, size_t buffer_size, const int* bits)
{
	assert(buffer_size % kByteGroupSize == 0);

	// round number of groups to 4 to get number of header bytes
	size_t header_size = (buffer_size / kByteGroupSize + 3) / 4;
	if (size_t(data_end - data) < header_size)
		return NULL;

	const unsigned char* header = data;
	data += header_size;

	for (size_t i = 0; i < buffer_size; i += kByteGroupSize)
	{
		if (size_t(data_end - data) < kByteGroupDecodeLimit)
			return NULL;

		size_t header_offset = i / kByteGroupSize;
		int bitsk = (header[header_offset / 4] >> ((header_offset % 4) * 2)) & 3;

		data = decodeBytesGroup(data, buffer + i, bits[bitsk]);
	}

	return data;
}

template <typename T, bool Xor>
static void decodeDeltas4(const unsigned char* buffer, unsigned char* transposed, size_t vertex_count, size_t vertex_size, const unsigned char* last_vertex, int rot)
{
	for (size_t k = 0; k < 4; k += sizeof(T))
	{
		size_t vertex_offset = k;

		T p = last_vertex[0];
		for (size_t j = 1; j < sizeof(T); ++j)
			p |= last_vertex[j] << (8 * j);

		for (size_t i = 0; i < vertex_count; ++i)
		{
			T v = buffer[i];
			for (size_t j = 1; j < sizeof(T); ++j)
				v |= buffer[i + vertex_count * j] << (8 * j);

			v = Xor ? T(rotate(v, rot)) ^ p : unzigzag(v) + p;

			for (size_t j = 0; j < sizeof(T); ++j)
				transposed[vertex_offset + j] = (unsigned char)(v >> (j * 8));

			p = v;

			vertex_offset += vertex_size;
		}

		buffer += vertex_count * sizeof(T);
		last_vertex += sizeof(T);
	}
}

static const unsigned char* decodeVertexBlock(const unsigned char* data, const unsigned char* data_end, unsigned char* vertex_data, size_t vertex_count, size_t vertex_size, unsigned char last_vertex[256], const unsigned char* channels, int version)
{
	assert(vertex_count > 0 && vertex_count <= kVertexBlockMaxSize);

	unsigned char buffer[kVertexBlockMaxSize * 4];
	unsigned char transposed[kVertexBlockSizeBytes];

	size_t vertex_count_aligned = (vertex_count + kByteGroupSize - 1) & ~(kByteGroupSize - 1);
	assert(vertex_count <= vertex_count_aligned);

	// we can decode directly into the output buffer
	// this uses strided writes and also reads the last vertex once, which is bad for performance for write-combined memory so we only enable this if configured
#ifdef NANITE_MESHOPTIMIZER_VERTEXCODEC_ZEROCOPY
	unsigned char* target = vertex_data;
#else
	unsigned char* target = transposed;
#endif

	size_t control_size = version == 0 ? 0 : vertex_size / 4;
	if (size_t(data_end - data) < control_size)
		return NULL;

	const unsigned char* control = data;
	data += control_size;

	for (size_t k = 0; k < vertex_size; k += 4)
	{
		unsigned char ctrl_byte = version == 0 ? 0 : control[k / 4];

		for (size_t j = 0; j < 4; ++j)
		{
			int ctrl = (ctrl_byte >> (j * 2)) & 3;

			if (ctrl == 3)
			{
				// literal encoding
				if (size_t(data_end - data) < vertex_count)
					return NULL;

				memcpy(buffer + j * vertex_count, data, vertex_count);
				data += vertex_count;
			}
			else if (ctrl == 2)
			{
				// zero encoding
				memset(buffer + j * vertex_count, 0, vertex_count);
			}
			else
			{
				data = decodeBytes(data, data_end, buffer + j * vertex_count, vertex_count_aligned, version == 0 ? kBitsV0 : kBitsV1 + ctrl);
				if (!data)
					return NULL;
			}
		}

		int channel = version == 0 ? 0 : channels[k / 4];

		switch (channel & 3)
		{
		case 0:
			decodeDeltas4<unsigned char, false>(buffer, target + k, vertex_count, vertex_size, last_vertex + k, 0);
			break;
		case 1:
			decodeDeltas4<unsigned short, false>(buffer, target + k, vertex_count, vertex_size, last_vertex + k, 0);
			break;
		case 2:
			decodeDeltas4<unsigned int, true>(buffer, target + k, vertex_count, vertex_size, last_vertex + k, (32 - (channel >> 4)) & 31);
			break;
		default:
			return NULL; // invalid channel type
		}
	}

	if (target == transposed)
		memcpy(vertex_data, transposed, vertex_count * vertex_size);

	memcpy(last_vertex, &target[vertex_size * (vertex_count - 1)], vertex_size);

	return data;
}
#endif

#if defined(SIMD_SSE) || defined(SIMD_NEON) || defined(SIMD_WASM)
static unsigned char kDecodeBytesGroupShuffle[256][8];
static unsigned char kDecodeBytesGroupCount[256];

#ifdef __wasm__
__attribute__((cold)) // this saves 500 bytes in the output binary - we don't need to vectorize this loop!
#endif
static bool
decodeBytesGroupBuildTables()
{
	for (int mask = 0; mask < 256; ++mask)
	{
		unsigned char shuffle[8];
		unsigned char count = 0;

		for (int i = 0; i < 8; ++i)
		{
			int maski = (mask >> i) & 1;
			shuffle[i] = maski ? count : 0x80;
			count += (unsigned char)(maski);
		}

		memcpy(kDecodeBytesGroupShuffle[mask], shuffle, 8);
		kDecodeBytesGroupCount[mask] = count;
	}

	return true;
}

static bool gDecodeBytesGroupInitialized = decodeBytesGroupBuildTables();
#endif

#ifdef SIMD_SSE
// sent mask, replicating shuffle, and two multipliers (even/odd) for multishift emulation
static const unsigned char kDecodeBytesGroupConfig[9][4][16] = {
    {{1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1}, {128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128}, {0}, {0}},
    {{3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3}, {0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3}, {4, 0, 64, 0, 4, 0, 64, 0, 4, 0, 64, 0, 4, 0, 64, 0}, {16, 0, 0, 1, 16, 0, 0, 1, 16, 0, 0, 1, 16, 0, 0, 1}},
    {{15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15}, {0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7}, {16, 0, 16, 0, 16, 0, 16, 0, 16, 0, 16, 0, 16, 0, 16, 0}, {0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1}},
    {{0}, {128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128}, {0}, {0}},
    {{1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1}, {128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128}, {0}, {0}},
    {{1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1}, {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1}, {0, 1, 64, 0, 16, 0, 4, 0, 0, 1, 64, 0, 16, 0, 4, 0}, {128, 0, 32, 0, 8, 0, 2, 0, 128, 0, 32, 0, 8, 0, 2, 0}},
    {{3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3}, {0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3}, {4, 0, 64, 0, 4, 0, 64, 0, 4, 0, 64, 0, 4, 0, 64, 0}, {16, 0, 0, 1, 16, 0, 0, 1, 16, 0, 0, 1, 16, 0, 0, 1}},
    {{15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15}, {0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7}, {16, 0, 16, 0, 16, 0, 16, 0, 16, 0, 16, 0, 16, 0, 16, 0}, {0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1}},
    {{0}, {128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128}, {0}, {0}},
};

SIMD_TARGET
static inline const unsigned char* decodeBytesGroupSimd(const unsigned char* data, unsigned char* buffer, int hbits)
{
	// 0 for 1-bit, 1 for 2-bit, 2 for 4-bit, 3 for 8-bit, and 4 for 0-bit as it makes some of the uses easier
	static const int hbtn[9] = {4, 1, 2, 3, 4, 0, 1, 2, 3};

	int n = hbtn[hbits];

#ifdef SIMD_LATENCYOPT
	unsigned long long data64;
	memcpy(&data64, data, 8);
	data64 &= data64 >> n;
	data64 &= data64 >> (n >> 1);

	// mask out one bit per group that is set if all group bits were 1
	static const unsigned long long lanes[9] = {0, 0x55555555, 0x1111111111111111ull, 0, 0, 0xffff, 0x55555555, 0x1111111111111111ull, 0};
	int datacnt = int(_mm_popcnt_u64(data64 & lanes[hbits]));
#endif

	// for 8-bit groups, instead of loading the bytes through 'data', we load them through 'skip' as they are easier to preserve
	// for 0-bit groups, the load results get discarded because mask is always 0; in both cases the shift wraps to zero
	const unsigned char* skip = data + ((2 << n) & 15);

	__m128i selb = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(data));
	__m128i rest = _mm_loadu_si128(reinterpret_cast<const __m128i*>(skip));

	// unpack 1, 2 or 4-bit values: shuffle replicates each source byte into both halves of a 16-bit lane
	// mulhi extracts even and odd fields into the low byte; the results are interleaved back with shift/or
	__m128i selw = _mm_shuffle_epi8(selb, _mm_loadu_si128(reinterpret_cast<const __m128i*>(kDecodeBytesGroupConfig[hbits][1])));
	__m128i sel0 = _mm_mulhi_epu16(selw, _mm_loadu_si128(reinterpret_cast<const __m128i*>(kDecodeBytesGroupConfig[hbits][2])));
	__m128i sel1 = _mm_mulhi_epu16(selw, _mm_loadu_si128(reinterpret_cast<const __m128i*>(kDecodeBytesGroupConfig[hbits][3])));
	__m128i seli = _mm_or_si128(sel0, _mm_slli_epi16(sel1, 8));

	// the interleaved fields are masked by the bit count (special handling: for 0/8-bit values, mul produces 0)
	__m128i sent = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kDecodeBytesGroupConfig[hbits][0]));
	__m128i sel = _mm_and_si128(seli, sent);

	// compare sel to sentinel; returns 0 for 0-bit (mul produces 0, sent is 1), 1 for 8-bit (mul produces 0, sent is 0)
	__m128i mask = _mm_cmpeq_epi8(sel, sent);
	int mask16 = _mm_movemask_epi8(mask);
	unsigned char mask0 = (unsigned char)(mask16 & 255);
	unsigned char mask1 = (unsigned char)(mask16 >> 8);

	// decode shuffle mask from two halves; second half needs to be shifted by popcount(mask0)
	__m128i sm0 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(&kDecodeBytesGroupShuffle[mask0]));
	__m128i sm1 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(&kDecodeBytesGroupShuffle[mask1]));

	// each lane of mask is 0x00 or 0xff; sad yields 255*popcount(mask0) in low word => low byte is -popcount(mask0)
	__m128i npops = _mm_sad_epu8(mask, _mm_setzero_si128());
	__m128i sm1r = _mm_sub_epi8(sm1, _mm_shuffle_epi8(npops, _mm_setzero_si128()));
	__m128i shuf = _mm_unpacklo_epi64(sm0, sm1r);

	// expand rest via shuffle mask and combine with sel; shuffle mask zeroes out bytes that are replaced by sel
	__m128i result = _mm_or_si128(_mm_shuffle_epi8(rest, shuf), _mm_andnot_si128(mask, sel));

	_mm_storeu_si128(reinterpret_cast<__m128i*>(buffer), result);

#ifdef SIMD_LATENCYOPT
	// datacnt is 0 for 8-bit groups so we can't use skip to advance; 0-bit groups wrap the shift to zero
	return data + ((2 << n) & 31) + datacnt;
#else
	return skip + _mm_popcnt_u32(mask16);
#endif
}
#endif

#ifdef SIMD_AVX
// sent mask, multishift control
static const unsigned char kDecodeBytesGroupConfig[9][2][16] = {
    {{0}, {0}},
    {{3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3}, {6, 4, 2, 0, 14, 12, 10, 8, 22, 20, 18, 16, 30, 28, 26, 24}},
    {{15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15}, {4, 0, 12, 8, 20, 16, 28, 24, 36, 32, 44, 40, 52, 48, 60, 56}},
    {{0}, {0}},
    {{0}, {0}},
    {{1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1}, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}},
    {{3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3}, {6, 4, 2, 0, 14, 12, 10, 8, 22, 20, 18, 16, 30, 28, 26, 24}},
    {{15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15}, {4, 0, 12, 8, 20, 16, 28, 24, 36, 32, 44, 40, 52, 48, 60, 56}},
    {{0}, {0}},
};

SIMD_TARGET
static inline const unsigned char* decodeBytesGroupSimd(const unsigned char* data, unsigned char* buffer, int hbits)
{
	// 0 for 1-bit, 1 for 2-bit, 2 for 4-bit, 3 for 8-bit, and 4 for 0-bit as it makes some of the uses easier
	static const int hbtn[9] = {4, 1, 2, 3, 4, 0, 1, 2, 3};

	int n = hbtn[hbits];

#ifdef SIMD_LATENCYOPT
	unsigned long long data64;
	memcpy(&data64, data, 8);
	data64 &= data64 >> n;
	data64 &= data64 >> (n >> 1);

	// mask out one bit per group that is set if all group bits were 1
	static const unsigned long long lanes[9] = {0, 0x55555555, 0x1111111111111111ull, 0, 0, 0xffff, 0x55555555, 0x1111111111111111ull, 0};
	int datacnt = int(_mm_popcnt_u64(data64 & lanes[hbits]));
#endif

	// for 8-bit groups, instead of loading the bytes through 'data', we load them through 'skip' as they are easier to preserve
	// for 0-bit groups, we use a masked load so that we load zero bytes; in both cases the shift wraps to zero
	const unsigned char* skip = data + ((2 << n) & 15);

	__m128i selb = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(data));
	__m128i rest = _mm_maskz_loadu_epi8(__mmask16((n >> 2) - 1), skip);

	__m128i sent = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kDecodeBytesGroupConfig[hbits][0]));
	__m128i ctrl = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kDecodeBytesGroupConfig[hbits][1]));

	// unpack 1, 2 or 4-bit values using multishift and mask the result; for 0/8-bit values, sel is always 0
	__m128i selw = _mm_shuffle_epi32(selb, 0x44);
	__m128i sel = _mm_and_si128(sent, _mm_multishift_epi64_epi8(ctrl, selw));

	// compare sel to sentinel and combine; mask is 0 for 0/8-bit as sent is 0
	__mmask16 mask16 = _mm_cmp_epi8_mask(sel, sent, _MM_CMPINT_EQ);
	__m128i result = _mm_mask_expand_epi8(sel, mask16, rest);

	_mm_storeu_si128(reinterpret_cast<__m128i*>(buffer), result);

#ifdef SIMD_LATENCYOPT
	// datacnt is 0 for 8-bit groups so we can't use skip to advance; 0-bit groups wrap the shift to zero
	return data + ((2 << n) & 31) + datacnt;
#else
	// mask16 is all 1s for 0-bit groups and we need to use zero instead
	return skip + _mm_popcnt_u32(n == 4 ? 0 : mask16);
#endif
}
#endif

#ifdef SIMD_NEON
SIMD_TARGET
inline uint8x16_t shuffleBytes(unsigned char mask0, unsigned char mask1, uint8x8_t rest0, uint8x8_t rest1)
{
	uint8x8_t sm0 = vld1_u8(kDecodeBytesGroupShuffle[mask0]);
	uint8x8_t sm1 = vld1_u8(kDecodeBytesGroupShuffle[mask1]);

	uint8x8_t r0 = vtbl1_u8(rest0, sm0);
	uint8x8_t r1 = vtbl1_u8(rest1, sm1);

	return vcombine_u8(r0, r1);
}

SIMD_TARGET
inline void neonMoveMask(uint8x16_t mask, unsigned char& mask0, unsigned char& mask1)
{
	// magic constant found using z3 SMT assuming mask has 8 groups of 0xff or 0x00
	const uint64_t magic = 0x000103070f1f3f80ull;

	uint64x2_t mask2 = vreinterpretq_u64_u8(mask);

	mask0 = uint8_t((vgetq_lane_u64(mask2, 0) * magic) >> 56);
	mask1 = uint8_t((vgetq_lane_u64(mask2, 1) * magic) >> 56);
}

SIMD_TARGET
static inline const unsigned char* decodeBytesGroupSimd(const unsigned char* data, unsigned char* buffer, int hbits)
{
	switch (hbits)
	{
	case 0:
	case 4:
	{
		uint8x16_t result = vdupq_n_u8(0);

		vst1q_u8(buffer, result);

		return data;
	}

	case 1:
	case 6:
	{
#ifdef SIMD_LATENCYOPT
		unsigned int data32;
		memcpy(&data32, data, 4);
		data32 &= data32 >> 1;

		// arrange bits such that low bits of nibbles of data64 contain all 2-bit elements of data32
		unsigned long long data64 = ((unsigned long long)data32 << 30) | data32;

		// adds all 1-bit nibbles together; the sum fits in 4 bits because datacnt=16 would have used a cheaper mode
		int datacnt = int(((data64 & 0x1111111111111111ull) * 0x1111111111111111ull) >> 60);
#endif

		uint8x8_t sel2 = vld1_u8(data);
		uint8x8_t sel22 = vzip_u8(vshr_n_u8(sel2, 4), sel2).val[0];
		uint8x8x2_t sel2222 = vzip_u8(vshr_n_u8(sel22, 2), sel22);
		uint8x16_t sel = vandq_u8(vcombine_u8(sel2222.val[0], sel2222.val[1]), vdupq_n_u8(3));

		uint8x16_t mask = vceqq_u8(sel, vdupq_n_u8(3));
		unsigned char mask0, mask1;
		neonMoveMask(mask, mask0, mask1);

		uint8x8_t rest0 = vld1_u8(data + 4);
		uint8x8_t rest1 = vld1_u8(data + 4 + kDecodeBytesGroupCount[mask0]);

		uint8x16_t result = vbslq_u8(mask, shuffleBytes(mask0, mask1, rest0, rest1), sel);

		vst1q_u8(buffer, result);

#ifdef SIMD_LATENCYOPT
		return data + 4 + datacnt;
#else
		return data + 4 + kDecodeBytesGroupCount[mask0] + kDecodeBytesGroupCount[mask1];
#endif
	}

	case 2:
	case 7:
	{
#ifdef SIMD_LATENCYOPT
		unsigned long long data64;
		memcpy(&data64, data, 8);
		data64 &= data64 >> 1;
		data64 &= data64 >> 2;

		// adds all 1-bit nibbles together; the sum fits in 4 bits because datacnt=16 would have used a cheaper mode
		int datacnt = int(((data64 & 0x1111111111111111ull) * 0x1111111111111111ull) >> 60);
#endif

		uint8x8_t sel4 = vld1_u8(data);
		uint8x8x2_t sel44 = vzip_u8(vshr_n_u8(sel4, 4), vand_u8(sel4, vdup_n_u8(15)));
		uint8x16_t sel = vcombine_u8(sel44.val[0], sel44.val[1]);

		uint8x16_t mask = vceqq_u8(sel, vdupq_n_u8(15));
		unsigned char mask0, mask1;
		neonMoveMask(mask, mask0, mask1);

		uint8x8_t rest0 = vld1_u8(data + 8);
		uint8x8_t rest1 = vld1_u8(data + 8 + kDecodeBytesGroupCount[mask0]);

		uint8x16_t result = vbslq_u8(mask, shuffleBytes(mask0, mask1, rest0, rest1), sel);

		vst1q_u8(buffer, result);

#ifdef SIMD_LATENCYOPT
		return data + 8 + datacnt;
#else
		return data + 8 + kDecodeBytesGroupCount[mask0] + kDecodeBytesGroupCount[mask1];
#endif
	}

	case 3:
	case 8:
	{
		uint8x16_t result = vld1q_u8(data);

		vst1q_u8(buffer, result);

		return data + 16;
	}

	case 5:
	{
		unsigned char mask0 = data[0];
		unsigned char mask1 = data[1];

		uint8x8_t rest0 = vld1_u8(data + 2);
		uint8x8_t rest1 = vld1_u8(data + 2 + kDecodeBytesGroupCount[mask0]);

		uint8x16_t result = shuffleBytes(mask0, mask1, rest0, rest1);

		vst1q_u8(buffer, result);

		return data + 2 + kDecodeBytesGroupCount[mask0] + kDecodeBytesGroupCount[mask1];
	}

	default:
		SIMD_UNREACHABLE(); // unreachable
	}
}
#endif

#ifdef SIMD_WASM
SIMD_TARGET
inline v128_t decodeShuffleMask(unsigned char mask0, unsigned char mask1)
{
	v128_t sm0 = wasm_v128_load(&kDecodeBytesGroupShuffle[mask0]);
	v128_t sm1 = wasm_v128_load(&kDecodeBytesGroupShuffle[mask1]);

	v128_t sm1off = wasm_v128_load8_splat(&kDecodeBytesGroupCount[mask0]);
	v128_t sm1r = wasm_i8x16_add(sm1, sm1off);

	return wasmx_unpacklo_v64x2(sm0, sm1r);
}

SIMD_TARGET
inline void wasmMoveMask(v128_t mask, unsigned char& mask0, unsigned char& mask1)
{
	// magic constant found using z3 SMT assuming mask has 8 groups of 0xff or 0x00
	const uint64_t magic = 0x000103070f1f3f80ull;

	mask0 = uint8_t((wasm_i64x2_extract_lane(mask, 0) * magic) >> 56);
	mask1 = uint8_t((wasm_i64x2_extract_lane(mask, 1) * magic) >> 56);
}

SIMD_TARGET
static inline const unsigned char* decodeBytesGroupSimd(const unsigned char* data, unsigned char* buffer, int hbits)
{
	switch (hbits)
	{
	case 0:
	case 4:
	{
		v128_t result = wasm_i8x16_splat(0);

		wasm_v128_store(buffer, result);

		return data;
	}

	case 1:
	case 6:
	{
		v128_t sel2 = wasm_v128_load(data);
		v128_t rest = wasm_v128_load(data + 4);

		v128_t sel22 = wasmx_unpacklo_v8x16(wasm_i16x8_shr(sel2, 4), sel2);
		v128_t sel2222 = wasmx_unpacklo_v8x16(wasm_i16x8_shr(sel22, 2), sel22);
		v128_t sel = wasm_v128_and(sel2222, wasm_i8x16_splat(3));

		v128_t mask = wasm_i8x16_eq(sel, wasm_i8x16_splat(3));

		unsigned char mask0, mask1;
		wasmMoveMask(mask, mask0, mask1);

		v128_t shuf = decodeShuffleMask(mask0, mask1);
		v128_t result = wasm_v128_bitselect(wasm_i8x16_swizzle(rest, shuf), sel, mask);

		wasm_v128_store(buffer, result);

		return data + 4 + kDecodeBytesGroupCount[mask0] + kDecodeBytesGroupCount[mask1];
	}

	case 2:
	case 7:
	{
		v128_t sel4 = wasm_v128_load(data);
		v128_t rest = wasm_v128_load(data + 8);

		v128_t sel44 = wasmx_unpacklo_v8x16(wasm_i16x8_shr(sel4, 4), sel4);
		v128_t sel = wasm_v128_and(sel44, wasm_i8x16_splat(15));

		v128_t mask = wasm_i8x16_eq(sel, wasm_i8x16_splat(15));

		unsigned char mask0, mask1;
		wasmMoveMask(mask, mask0, mask1);

		v128_t shuf = decodeShuffleMask(mask0, mask1);
		v128_t result = wasm_v128_bitselect(wasm_i8x16_swizzle(rest, shuf), sel, mask);

		wasm_v128_store(buffer, result);

		return data + 8 + kDecodeBytesGroupCount[mask0] + kDecodeBytesGroupCount[mask1];
	}

	case 3:
	case 8:
	{
		v128_t result = wasm_v128_load(data);

		wasm_v128_store(buffer, result);

		return data + 16;
	}

	case 5:
	{
		v128_t rest = wasm_v128_load(data + 2);

		unsigned char mask0 = data[0];
		unsigned char mask1 = data[1];

		v128_t shuf = decodeShuffleMask(mask0, mask1);
		v128_t result = wasm_i8x16_swizzle(rest, shuf);

		wasm_v128_store(buffer, result);

		return data + 2 + kDecodeBytesGroupCount[mask0] + kDecodeBytesGroupCount[mask1];
	}

	default:
		SIMD_UNREACHABLE(); // unreachable
	}
}
#endif

#if defined(SIMD_SSE) || defined(SIMD_AVX)
SIMD_TARGET
inline void transpose8(__m128i& x0, __m128i& x1, __m128i& x2, __m128i& x3)
{
	__m128i t0 = _mm_unpacklo_epi8(x0, x1);
	__m128i t1 = _mm_unpackhi_epi8(x0, x1);
	__m128i t2 = _mm_unpacklo_epi8(x2, x3);
	__m128i t3 = _mm_unpackhi_epi8(x2, x3);

	x0 = _mm_unpacklo_epi16(t0, t2);
	x1 = _mm_unpackhi_epi16(t0, t2);
	x2 = _mm_unpacklo_epi16(t1, t3);
	x3 = _mm_unpackhi_epi16(t1, t3);
}

SIMD_TARGET
inline __m128i unzigzag8(__m128i v)
{
	__m128i xl = _mm_sub_epi8(_mm_setzero_si128(), _mm_and_si128(v, _mm_set1_epi8(1)));
	__m128i xr = _mm_and_si128(_mm_srli_epi16(v, 1), _mm_set1_epi8(127));

	return _mm_xor_si128(xl, xr);
}

SIMD_TARGET
inline __m128i unzigzag16(__m128i v)
{
	__m128i xl = _mm_sub_epi16(_mm_setzero_si128(), _mm_and_si128(v, _mm_set1_epi16(1)));
	__m128i xr = _mm_srli_epi16(v, 1);

	return _mm_xor_si128(xl, xr);
}

SIMD_TARGET
inline __m128i rotate32(__m128i v, int r)
{
	return _mm_or_si128(_mm_slli_epi32(v, r), _mm_srli_epi32(v, 32 - r));
}
#endif

#ifdef SIMD_NEON
SIMD_TARGET
inline void transpose8(uint8x16_t& x0, uint8x16_t& x1, uint8x16_t& x2, uint8x16_t& x3)
{
	uint8x16x2_t t01 = vzipq_u8(x0, x1);
	uint8x16x2_t t23 = vzipq_u8(x2, x3);

	uint16x8x2_t x01 = vzipq_u16(vreinterpretq_u16_u8(t01.val[0]), vreinterpretq_u16_u8(t23.val[0]));
	uint16x8x2_t x23 = vzipq_u16(vreinterpretq_u16_u8(t01.val[1]), vreinterpretq_u16_u8(t23.val[1]));

	x0 = vreinterpretq_u8_u16(x01.val[0]);
	x1 = vreinterpretq_u8_u16(x01.val[1]);
	x2 = vreinterpretq_u8_u16(x23.val[0]);
	x3 = vreinterpretq_u8_u16(x23.val[1]);
}

SIMD_TARGET
inline uint8x16_t unzigzag8(uint8x16_t v)
{
	uint8x16_t xl = vreinterpretq_u8_s8(vnegq_s8(vreinterpretq_s8_u8(vandq_u8(v, vdupq_n_u8(1)))));
	uint8x16_t xr = vshrq_n_u8(v, 1);

	return veorq_u8(xl, xr);
}

SIMD_TARGET
inline uint8x16_t unzigzag16(uint8x16_t v)
{
	uint16x8_t vv = vreinterpretq_u16_u8(v);
	uint8x16_t xl = vreinterpretq_u8_s16(vnegq_s16(vreinterpretq_s16_u16(vandq_u16(vv, vdupq_n_u16(1)))));
	uint8x16_t xr = vreinterpretq_u8_u16(vshrq_n_u16(vv, 1));

	return veorq_u8(xl, xr);
}

SIMD_TARGET
inline uint8x16_t rotate32(uint8x16_t v, int r)
{
	uint32x4_t v32 = vreinterpretq_u32_u8(v);
	return vreinterpretq_u8_u32(vorrq_u32(vshlq_u32(v32, vdupq_n_s32(r)), vshlq_u32(v32, vdupq_n_s32(r - 32))));
}

template <int Channel>
SIMD_TARGET inline uint8x8_t rebase(uint8x8_t npi, uint8x16_t r0, uint8x16_t r1, uint8x16_t r2, uint8x16_t r3)
{
	switch (Channel)
	{
	case 0:
	{
		uint8x16_t rsum = vaddq_u8(vaddq_u8(r0, r1), vaddq_u8(r2, r3));
		uint8x8_t rsumx = vadd_u8(vget_low_u8(rsum), vget_high_u8(rsum));
		return vadd_u8(vadd_u8(npi, rsumx), vext_u8(rsumx, rsumx, 4));
	}
	case 1:
	{
		uint16x8_t rsum = vaddq_u16(vaddq_u16(vreinterpretq_u16_u8(r0), vreinterpretq_u16_u8(r1)), vaddq_u16(vreinterpretq_u16_u8(r2), vreinterpretq_u16_u8(r3)));
		uint16x4_t rsumx = vadd_u16(vget_low_u16(rsum), vget_high_u16(rsum));
		return vreinterpret_u8_u16(vadd_u16(vadd_u16(vreinterpret_u16_u8(npi), rsumx), vext_u16(rsumx, rsumx, 2)));
	}
	case 2:
	{
		uint8x16_t rsum = veorq_u8(veorq_u8(r0, r1), veorq_u8(r2, r3));
		uint8x8_t rsumx = veor_u8(vget_low_u8(rsum), vget_high_u8(rsum));
		return veor_u8(veor_u8(npi, rsumx), vext_u8(rsumx, rsumx, 4));
	}
	default:
		return npi;
	}
}
#endif

#ifdef SIMD_WASM
SIMD_TARGET
inline void transpose8(v128_t& x0, v128_t& x1, v128_t& x2, v128_t& x3)
{
	v128_t t0 = wasmx_unpacklo_v8x16(x0, x1);
	v128_t t1 = wasmx_unpackhi_v8x16(x0, x1);
	v128_t t2 = wasmx_unpacklo_v8x16(x2, x3);
	v128_t t3 = wasmx_unpackhi_v8x16(x2, x3);

	x0 = wasmx_unpacklo_v16x8(t0, t2);
	x1 = wasmx_unpackhi_v16x8(t0, t2);
	x2 = wasmx_unpacklo_v16x8(t1, t3);
	x3 = wasmx_unpackhi_v16x8(t1, t3);
}

SIMD_TARGET
inline v128_t unzigzag8(v128_t v)
{
	v128_t xl = wasm_i8x16_neg(wasm_v128_and(v, wasm_i8x16_splat(1)));
	v128_t xr = wasm_u8x16_shr(v, 1);

	return wasm_v128_xor(xl, xr);
}

SIMD_TARGET
inline v128_t unzigzag16(v128_t v)
{
	v128_t xl = wasm_i16x8_neg(wasm_v128_and(v, wasm_i16x8_splat(1)));
	v128_t xr = wasm_u16x8_shr(v, 1);

	return wasm_v128_xor(xl, xr);
}

SIMD_TARGET
inline v128_t rotate32(v128_t v, int r)
{
	return wasm_v128_or(wasm_i32x4_shl(v, r), wasm_u32x4_shr(v, 32 - r));
}
#endif

#if defined(SIMD_SSE) || defined(SIMD_AVX) || defined(SIMD_NEON) || defined(SIMD_WASM)
SIMD_TARGET
static const unsigned char* decodeBytesSimd(const unsigned char* data, const unsigned char* data_end, unsigned char* buffer, size_t buffer_size, int hshift)
{
	assert(buffer_size % kByteGroupSize == 0);
	assert(kByteGroupSize == 16);

	// round number of groups to 4 to get number of header bytes
	size_t header_size = (buffer_size / kByteGroupSize + 3) / 4;
	if (size_t(data_end - data) < header_size)
		return NULL;

	const unsigned char* header = data;
	data += header_size;

	size_t i = 0;

	// fast-path: process 4 groups at a time, do a shared bounds check
	for (; i + kByteGroupSize * 4 <= buffer_size && size_t(data_end - data) >= kByteGroupDecodeLimit * 4; i += kByteGroupSize * 4)
	{
		size_t header_offset = i / kByteGroupSize;
		unsigned char header_byte = header[header_offset / 4];

#if defined(SIMD_SSE) || defined(SIMD_AVX)
		// very-fast-path: for consecutive 4 groups that are all 0-bit (v0/0, v1/0/0000) or 8-bit (v0/3333, v1/1/3333),
		// the branchless decoders are slower than branching over the decoding of 4 groups and issuing a few load/store ops
		if (hshift != 5 && header_byte == 0)
		{
			memset(buffer + i, 0, kByteGroupSize * 4);
			continue;
		}
		else if (hshift != 4 && header_byte == 255)
		{
			memcpy(buffer + i, data, kByteGroupSize * 4);
			data += kByteGroupSize * 4;
			continue;
		}
#endif

		data = decodeBytesGroupSimd(data, buffer + i + kByteGroupSize * 0, hshift + ((header_byte >> 0) & 3));
		data = decodeBytesGroupSimd(data, buffer + i + kByteGroupSize * 1, hshift + ((header_byte >> 2) & 3));
		data = decodeBytesGroupSimd(data, buffer + i + kByteGroupSize * 2, hshift + ((header_byte >> 4) & 3));
		data = decodeBytesGroupSimd(data, buffer + i + kByteGroupSize * 3, hshift + ((header_byte >> 6) & 3));
	}

	// slow-path: process remaining groups
	for (; i < buffer_size; i += kByteGroupSize)
	{
		if (size_t(data_end - data) < kByteGroupDecodeLimit)
			return NULL;

		size_t header_offset = i / kByteGroupSize;
		unsigned char header_byte = header[header_offset / 4];

		data = decodeBytesGroupSimd(data, buffer + i, hshift + ((header_byte >> ((header_offset % 4) * 2)) & 3));
	}

	return data;
}

template <int Channel>
SIMD_TARGET static void
decodeDeltas4Simd(const unsigned char* buffer, unsigned char* transposed, size_t vertex_count_aligned, size_t vertex_size, unsigned char last_vertex[4], int rot)
{
#if defined(SIMD_SSE) || defined(SIMD_AVX)
#define TEMP __m128i
#define PREP() __m128i pi = _mm_cvtsi32_si128(*reinterpret_cast<const int*>(last_vertex))
#define LOAD(i) __m128i r##i = _mm_loadu_si128(reinterpret_cast<const __m128i*>(buffer + j + i * vertex_count_aligned))
#define GRP4(i) t0 = r##i, t1 = _mm_shuffle_epi32(r##i, 1), t2 = _mm_shuffle_epi32(r##i, 2), t3 = _mm_shuffle_epi32(r##i, 3)
#define FIXD(i) t##i = pi = Channel == 0 ? _mm_add_epi8(pi, t##i) : (Channel == 1 ? _mm_add_epi16(pi, t##i) : _mm_xor_si128(pi, t##i))
#define SAVE(i) *reinterpret_cast<int*>(savep) = _mm_cvtsi128_si32(t##i), savep += vertex_size
#endif

#ifdef SIMD_NEON
#define TEMP uint8x8_t
#define PREP() uint8x8_t pi = vreinterpret_u8_u32(vld1_lane_u32(reinterpret_cast<uint32_t*>(last_vertex), vdup_n_u32(0), 0))
#define LOAD(i) uint8x16_t r##i = vld1q_u8(buffer + j + i * vertex_count_aligned)
#define GRP4(i) t0 = vget_low_u8(r##i), t1 = vreinterpret_u8_u32(vdup_lane_u32(vreinterpret_u32_u8(t0), 1)), t2 = vget_high_u8(r##i), t3 = vreinterpret_u8_u32(vdup_lane_u32(vreinterpret_u32_u8(t2), 1))
#define FIXD(i) t##i = pi = Channel == 0 ? vadd_u8(pi, t##i) : (Channel == 1 ? vreinterpret_u8_u16(vadd_u16(vreinterpret_u16_u8(pi), vreinterpret_u16_u8(t##i))) : veor_u8(pi, t##i))
#define SAVE(i) vst1_lane_u32(reinterpret_cast<uint32_t*>(savep), vreinterpret_u32_u8(t##i), 0), savep += vertex_size
#endif

#ifdef SIMD_WASM
#define TEMP v128_t
#define PREP() v128_t pi = wasm_v128_load(last_vertex)
#define LOAD(i) v128_t r##i = wasm_v128_load(buffer + j + i * vertex_count_aligned)
#define GRP4(i) t0 = r##i, t1 = wasmx_splat_v32x4(r##i, 1), t2 = wasmx_splat_v32x4(r##i, 2), t3 = wasmx_splat_v32x4(r##i, 3)
#define FIXD(i) t##i = pi = Channel == 0 ? wasm_i8x16_add(pi, t##i) : (Channel == 1 ? wasm_i16x8_add(pi, t##i) : wasm_v128_xor(pi, t##i))
#define SAVE(i) wasm_v128_store32_lane(savep, t##i, 0), savep += vertex_size
#endif

#define UNZR(i) r##i = Channel == 0 ? unzigzag8(r##i) : (Channel == 1 ? unzigzag16(r##i) : rotate32(r##i, rot))

	PREP();

	unsigned char* savep = transposed;

	for (size_t j = 0; j < vertex_count_aligned; j += 16)
	{
		LOAD(0);
		LOAD(1);
		LOAD(2);
		LOAD(3);

		transpose8(r0, r1, r2, r3);

		TEMP t0, t1, t2, t3;
		TEMP npi = pi;

		UNZR(0);
		GRP4(0);
		FIXD(0), FIXD(1), FIXD(2), FIXD(3);
		SAVE(0), SAVE(1), SAVE(2), SAVE(3);

		UNZR(1);
		GRP4(1);
		FIXD(0), FIXD(1), FIXD(2), FIXD(3);
		SAVE(0), SAVE(1), SAVE(2), SAVE(3);

		UNZR(2);
		GRP4(2);
		FIXD(0), FIXD(1), FIXD(2), FIXD(3);
		SAVE(0), SAVE(1), SAVE(2), SAVE(3);

		UNZR(3);
		GRP4(3);
		FIXD(0), FIXD(1), FIXD(2), FIXD(3);
		SAVE(0), SAVE(1), SAVE(2), SAVE(3);

#if defined(SIMD_LATENCYOPT) && defined(SIMD_NEON) && (defined(__APPLE__) || defined(_WIN32))
		// instead of relying on accumulated pi, recompute it from scratch from r0..r3; this shortens dependency between loop iterations
		pi = rebase<Channel>(npi, r0, r1, r2, r3);
#else
		(void)npi;
#endif

#undef UNZR
#undef TEMP
#undef PREP
#undef LOAD
#undef GRP4
#undef FIXD
#undef SAVE
	}
}

SIMD_TARGET
static const unsigned char* decodeVertexBlockSimd(const unsigned char* data, const unsigned char* data_end, unsigned char* vertex_data, size_t vertex_count, size_t vertex_size, unsigned char last_vertex[256], const unsigned char* channels, int version)
{
	assert(vertex_count > 0 && vertex_count <= kVertexBlockMaxSize);

	unsigned char buffer[kVertexBlockMaxSize * 4];
	unsigned char transposed[kVertexBlockSizeBytes];

	size_t vertex_count_aligned = (vertex_count + kByteGroupSize - 1) & ~(kByteGroupSize - 1);

	// we can decode directly into the output buffer if vertex count is aligned to 16 (delta decode works 16 vertices at a time)
	// this uses strided writes and also reads the last vertex once, which is bad for performance for write-combined memory so we only enable this if configured
#ifdef NANITE_MESHOPTIMIZER_VERTEXCODEC_ZEROCOPY
	unsigned char* target = vertex_count == vertex_count_aligned ? vertex_data : transposed;
#else
	unsigned char* target = transposed;
#endif

	size_t control_size = version == 0 ? 0 : vertex_size / 4;
	if (size_t(data_end - data) < control_size)
		return NULL;

	const unsigned char* control = data;
	data += control_size;

	for (size_t k = 0; k < vertex_size; k += 4)
	{
		unsigned char ctrl_byte = version == 0 ? 0 : control[k / 4];

		for (size_t j = 0; j < 4; ++j)
		{
			int ctrl = (ctrl_byte >> (j * 2)) & 3;

			if (ctrl == 3)
			{
				// literal encoding; safe to over-copy due to tail
				if (size_t(data_end - data) < vertex_count_aligned)
					return NULL;

				memcpy(buffer + j * vertex_count_aligned, data, vertex_count_aligned);
				data += vertex_count;
			}
			else if (ctrl == 2)
			{
				// zero encoding
				memset(buffer + j * vertex_count_aligned, 0, vertex_count_aligned);
			}
			else
			{
				// for v0, headers are mapped to 0..3; for v1, headers are mapped to 4..8
				int hshift = version == 0 ? 0 : 4 + ctrl;

				data = decodeBytesSimd(data, data_end, buffer + j * vertex_count_aligned, vertex_count_aligned, hshift);
				if (!data)
					return NULL;
			}
		}

		int channel = version == 0 ? 0 : channels[k / 4];

		switch (channel & 3)
		{
		case 0:
			decodeDeltas4Simd<0>(buffer, target + k, vertex_count_aligned, vertex_size, last_vertex + k, 0);
			break;
		case 1:
			decodeDeltas4Simd<1>(buffer, target + k, vertex_count_aligned, vertex_size, last_vertex + k, 0);
			break;
		case 2:
			decodeDeltas4Simd<2>(buffer, target + k, vertex_count_aligned, vertex_size, last_vertex + k, (32 - (channel >> 4)) & 31);
			break;
		default:
			return NULL; // invalid channel type
		}
	}

	if (target == transposed)
		memcpy(vertex_data, transposed, vertex_count * vertex_size);

	memcpy(last_vertex, &target[vertex_size * (vertex_count - 1)], vertex_size);

	return data;
}
#endif

#if defined(SIMD_SSE) && defined(SIMD_FALLBACK)
static unsigned int getCpuFeatures()
{
	int cpuinfo[4] = {};
#ifdef _MSC_VER
	__cpuid(cpuinfo, 1);
#else
	__cpuid(1, cpuinfo[0], cpuinfo[1], cpuinfo[2], cpuinfo[3]);
#endif
	return cpuinfo[2];
}

static unsigned int cpuid = getCpuFeatures();
#endif

} // namespace nanite_meshoptimizer_vertexcodec

size_t nanite_meshopt_encodeVertexBufferLevel(unsigned char* buffer, size_t buffer_size, const void* vertices, size_t vertex_count, size_t vertex_size, int level, int version)
{
	using namespace nanite_meshoptimizer_vertexcodec;

	assert(vertex_size > 0 && vertex_size <= 256);
	assert(vertex_size % 4 == 0);
	assert(level >= 0 && level <= 9); // only a subset of this range is used right now
	assert(version < 0 || unsigned(version) <= kDecodeVertexVersion);

	version = version < 0 ? gEncodeVertexVersion : version;

#if TRACE
	memset(vertexstats, 0, sizeof(vertexstats));
#endif

	const unsigned char* vertex_data = static_cast<const unsigned char*>(vertices);

	unsigned char* data = buffer;
	unsigned char* data_end = buffer + buffer_size;

	if (size_t(data_end - data) < 1)
		return 0;

	*data++ = (unsigned char)(kVertexHeader | version);

	unsigned char first_vertex[256] = {};
	if (vertex_count > 0)
		memcpy(first_vertex, vertex_data, vertex_size);

	unsigned char last_vertex[256] = {};
	memcpy(last_vertex, first_vertex, vertex_size);

	size_t vertex_block_size = getVertexBlockSize(vertex_size);

	unsigned char channels[64] = {};
	if (version != 0 && level > 1 && vertex_count > 1)
		for (size_t k = 0; k < vertex_size; k += 4)
		{
			int rot = level >= 3 ? estimateRotate(vertex_data, vertex_count, vertex_size, k, /* group_size= */ 16) : 0;
			int channel = estimateChannel(vertex_data, vertex_count, vertex_size, k, vertex_block_size, /* block_skip= */ 3, /* max_channel= */ level >= 3 ? 3 : 2, rot);

			assert(unsigned(channel) < 2 || ((channel & 3) == 2 && unsigned(channel >> 4) < 8));
			channels[k / 4] = (unsigned char)channel;
		}

	size_t vertex_offset = 0;

	while (vertex_offset < vertex_count)
	{
		size_t block_size = (vertex_offset + vertex_block_size < vertex_count) ? vertex_block_size : vertex_count - vertex_offset;

		data = encodeVertexBlock(data, data_end, vertex_data + vertex_offset * vertex_size, block_size, vertex_size, last_vertex, channels, version, level);
		if (!data)
			return 0;

		vertex_offset += block_size;
	}

	size_t tail_size = vertex_size + (version == 0 ? 0 : vertex_size / 4);
	size_t tail_size_min = version == 0 ? kTailMinSizeV0 : kTailMinSizeV1;
	size_t tail_size_pad = tail_size < tail_size_min ? tail_size_min : tail_size;

	if (size_t(data_end - data) < tail_size_pad)
		return 0;

	if (tail_size < tail_size_pad)
	{
		memset(data, 0, tail_size_pad - tail_size);
		data += tail_size_pad - tail_size;
	}

	memcpy(data, first_vertex, vertex_size);
	data += vertex_size;

	if (version != 0)
	{
		memcpy(data, channels, vertex_size / 4);
		data += vertex_size / 4;
	}

	assert(data >= buffer + tail_size);
	assert(data <= buffer + buffer_size);

#if TRACE
	size_t total_size = data - buffer;

	for (size_t k = 0; k < vertex_size; ++k)
	{
		const Stats& vsk = vertexstats[k];

		printf("%2d: %7d bytes [%4.1f%%] %.1f bpv", int(k), int(vsk.size), double(vsk.size) / double(total_size) * 100, double(vsk.size) / double(vertex_count) * 8);

		size_t total_k = vsk.header + vsk.bitg[1] + vsk.bitg[2] + vsk.bitg[4] + vsk.bitg[8];
		double total_kr = total_k ? 1.0 / double(total_k) : 0;

		if (version != 0)
		{
			int channel = channels[k / 4];

			if ((channel & 3) == 2 && k % 4 == 0)
				printf(" | ^%d", channel >> 4);
			else
				printf(" | %2s", channel == 0 ? "1" : (channel == 1 && k % 2 == 0 ? "2" : "."));
		}

		printf(" | hdr [%5.1f%%] bitg [1 %4.1f%% 2 %4.1f%% 4 %4.1f%% 8 %4.1f%%]",
		    double(vsk.header) * total_kr * 100,
		    double(vsk.bitg[1]) * total_kr * 100, double(vsk.bitg[2]) * total_kr * 100,
		    double(vsk.bitg[4]) * total_kr * 100, double(vsk.bitg[8]) * total_kr * 100);

		size_t total_ctrl = vsk.ctrl[0] + vsk.ctrl[1] + vsk.ctrl[2] + vsk.ctrl[3];

		if (total_ctrl)
		{
			printf(" | ctrl %3.0f%% %3.0f%% %3.0f%% %3.0f%%",
			    double(vsk.ctrl[0]) / double(total_ctrl) * 100, double(vsk.ctrl[1]) / double(total_ctrl) * 100,
			    double(vsk.ctrl[2]) / double(total_ctrl) * 100, double(vsk.ctrl[3]) / double(total_ctrl) * 100);
		}

		if (level >= 3)
			printf(" | bitc [%3.0f%% %3.0f%% %3.0f%% %3.0f%% %3.0f%% %3.0f%% %3.0f%% %3.0f%%]",
			    double(vsk.bitc[0]) / double(vertex_count) * 100, double(vsk.bitc[1]) / double(vertex_count) * 100,
			    double(vsk.bitc[2]) / double(vertex_count) * 100, double(vsk.bitc[3]) / double(vertex_count) * 100,
			    double(vsk.bitc[4]) / double(vertex_count) * 100, double(vsk.bitc[5]) / double(vertex_count) * 100,
			    double(vsk.bitc[6]) / double(vertex_count) * 100, double(vsk.bitc[7]) / double(vertex_count) * 100);

		printf("\n");
	}
#endif

	return data - buffer;
}

size_t nanite_meshopt_encodeVertexBuffer(unsigned char* buffer, size_t buffer_size, const void* vertices, size_t vertex_count, size_t vertex_size)
{
	return nanite_meshopt_encodeVertexBufferLevel(buffer, buffer_size, vertices, vertex_count, vertex_size, nanite_meshoptimizer_vertexcodec::kEncodeDefaultLevel, nanite_meshoptimizer_vertexcodec::gEncodeVertexVersion);
}

size_t nanite_meshopt_encodeVertexBufferBound(size_t vertex_count, size_t vertex_size)
{
	using namespace nanite_meshoptimizer_vertexcodec;

	assert(vertex_size > 0 && vertex_size <= 256);
	assert(vertex_size % 4 == 0);

	size_t vertex_block_size = getVertexBlockSize(vertex_size);
	size_t vertex_block_count = (vertex_count + vertex_block_size - 1) / vertex_block_size;

	size_t vertex_block_control_size = vertex_size / 4;
	size_t vertex_byte_header_size = (vertex_block_size / kByteGroupSize + 3) / 4;
	size_t vertex_byte_data_size = vertex_block_size;

	size_t tail_size = vertex_size + (vertex_size / 4);
	size_t tail_size_min = kTailMinSizeV0 > kTailMinSizeV1 ? kTailMinSizeV0 : kTailMinSizeV1;
	size_t tail_size_pad = tail_size < tail_size_min ? tail_size_min : tail_size;
	assert(tail_size_pad >= kByteGroupDecodeLimit);

	return 1 + vertex_block_count * (vertex_block_control_size + vertex_size * (vertex_byte_header_size + vertex_byte_data_size)) + tail_size_pad;
}

void nanite_meshopt_encodeVertexVersion(int version)
{
	assert(unsigned(version) <= unsigned(nanite_meshoptimizer_vertexcodec::kDecodeVertexVersion));

	nanite_meshoptimizer_vertexcodec::gEncodeVertexVersion = version;
}

int nanite_meshopt_decodeVertexVersion(const unsigned char* buffer, size_t buffer_size)
{
	if (buffer_size < 1)
		return -1;

	unsigned char header = buffer[0];

	if ((header & 0xf0) != nanite_meshoptimizer_vertexcodec::kVertexHeader)
		return -1;

	int version = header & 0x0f;
	if (version > nanite_meshoptimizer_vertexcodec::kDecodeVertexVersion)
		return -1;

	return version;
}

int nanite_meshopt_decodeVertexBuffer(void* destination, size_t vertex_count, size_t vertex_size, const unsigned char* buffer, size_t buffer_size)
{
	using namespace nanite_meshoptimizer_vertexcodec;

	assert(vertex_size > 0 && vertex_size <= 256);
	assert(vertex_size % 4 == 0);

	const unsigned char* (*decode)(const unsigned char*, const unsigned char*, unsigned char*, size_t, size_t, unsigned char[256], const unsigned char*, int) = NULL;

#if defined(SIMD_SSE) && defined(SIMD_FALLBACK)
	const unsigned int cpumask = (1 << 9) | (1 << 23); // SSSE3+POPCNT
	decode = (cpuid & cpumask) == cpumask ? decodeVertexBlockSimd : decodeVertexBlock;
#elif defined(SIMD_SSE) || defined(SIMD_AVX) || defined(SIMD_NEON) || defined(SIMD_WASM)
	decode = decodeVertexBlockSimd;
#else
	decode = decodeVertexBlock;
#endif

#if defined(SIMD_SSE) || defined(SIMD_NEON) || defined(SIMD_WASM)
	assert(gDecodeBytesGroupInitialized);
	(void)gDecodeBytesGroupInitialized;
#endif

	unsigned char* vertex_data = static_cast<unsigned char*>(destination);

	const unsigned char* data = buffer;
	const unsigned char* data_end = buffer + buffer_size;

	if (size_t(data_end - data) < 1)
		return -2;

	unsigned char data_header = *data++;

	if ((data_header & 0xf0) != kVertexHeader)
		return -1;

	int version = data_header & 0x0f;
	if (version > kDecodeVertexVersion)
		return -1;

	size_t tail_size = vertex_size + (version == 0 ? 0 : vertex_size / 4);
	size_t tail_size_min = version == 0 ? kTailMinSizeV0 : kTailMinSizeV1;
	size_t tail_size_pad = tail_size < tail_size_min ? tail_size_min : tail_size;

	if (size_t(data_end - data) < tail_size_pad)
		return -2;

	const unsigned char* tail = data_end - tail_size;

	unsigned char last_vertex[256];
	memcpy(last_vertex, tail, vertex_size);

	const unsigned char* channels = version == 0 ? NULL : tail + vertex_size;

	size_t vertex_block_size = getVertexBlockSize(vertex_size);

	size_t vertex_offset = 0;

	while (vertex_offset < vertex_count)
	{
		size_t block_size = (vertex_offset + vertex_block_size < vertex_count) ? vertex_block_size : vertex_count - vertex_offset;

		data = decode(data, data_end, vertex_data + vertex_offset * vertex_size, block_size, vertex_size, last_vertex, channels, version);
		if (!data)
			return -2;

		vertex_offset += block_size;
	}

	if (size_t(data_end - data) != tail_size_pad)
		return -3;

	return 0;
}

#undef SIMD_NEON
#undef SIMD_SSE
#undef SIMD_AVX
#undef SIMD_WASM
#undef SIMD_FALLBACK
#undef SIMD_TARGET
#undef SIMD_LATENCYOPT
#undef SIMD_UNREACHABLE
#undef TRACE
#undef wasmx_splat_v32x4
#undef wasmx_unpacklo_v8x16
#undef wasmx_unpackhi_v8x16
#undef wasmx_unpacklo_v16x8
#undef wasmx_unpackhi_v16x8
#undef wasmx_unpacklo_v64x2
#undef wasmx_unpackhi_v64x2
#pragma pop_macro("wasmx_unpackhi_v64x2")
#pragma pop_macro("wasmx_unpacklo_v64x2")
#pragma pop_macro("wasmx_unpackhi_v16x8")
#pragma pop_macro("wasmx_unpacklo_v16x8")
#pragma pop_macro("wasmx_unpackhi_v8x16")
#pragma pop_macro("wasmx_unpacklo_v8x16")
#pragma pop_macro("wasmx_splat_v32x4")
#pragma pop_macro("TRACE")
#pragma pop_macro("SIMD_UNREACHABLE")
#pragma pop_macro("SIMD_LATENCYOPT")
#pragma pop_macro("SIMD_TARGET")
#pragma pop_macro("SIMD_FALLBACK")
#pragma pop_macro("SIMD_WASM")
#pragma pop_macro("SIMD_NEON")
#pragma pop_macro("SIMD_AVX")
#pragma pop_macro("SIMD_SSE")
#pragma pop_macro("NANITE_MESHOPTIMIZER_NO_SIMD")

#pragma pop_macro("NANITE_MESHOPTIMIZER_NO_SIMD")
#pragma pop_macro("NANITE_MESHOPTIMIZER_EXPERIMENTAL")
#pragma pop_macro("NANITE_MESHOPTIMIZER_ALLOC_CALLCONV")
#pragma pop_macro("NANITE_MESHOPTIMIZER_API")
#pragma pop_macro("NANITE_MESHOPTIMIZER_VERSION")
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <future>
#include <iterator>
#include <limits>
#include <mutex>
#include <map>
#include <memory>
#include <numeric>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>
#include "nanite-packed-page.h"

namespace nanite_detail
{
namespace lcompute = luisa::compute;
using luisa::float2;
using luisa::float3;
using luisa::float4;
using luisa::uint2;
using luisa::uint4;
using luisa::uint;

#if NANITE_DEBUG_TIMING
using debug_clock = std::chrono::steady_clock;

struct PageServiceCpuTimings {
    double event_poll_ms{};
    double upload_ms{};
    double request_ms{};
    double decode_ms{};
    double submit_ms{};
};

static double debug_elapsed_ms(debug_clock::time_point begin) noexcept
{
    return std::chrono::duration<double, std::milli>(
        debug_clock::now() - begin).count();
}
#endif

// Geometry configuration and CPU-side scene data
struct CapacityExceeded : std::runtime_error {
    using std::runtime_error::runtime_error;
};
constexpr uint INVALID = NANITE_INVALID_ID;
constexpr uint LANES = NANITE_CLUSTER_TRIANGLES;
constexpr uint FAR_DEPTH = 0x7f800000u;
constexpr uint WORDS_PER_CLUSTER = NANITE_WORDS_PER_CLUSTER;
// Transient shared-instance selection state is bounded independently of total
// scene size. Three bitsets at this limit consume 24 MiB and only the
// active prefix is cleared each frame.
constexpr uint64_t MAX_SHARED_GROUP_STATES = 64ull * 1024ull * 1024ull;
constexpr uint MAX_SHARED_STATE_WORDS =
    static_cast<uint>(MAX_SHARED_GROUP_STATES / 32ull);
constexpr uint MAX_SHARED_GROUP_QUEUE_ENTRIES = 4'194'240u;
constexpr uint MAX_PAGE_REQUESTS_PER_FRAME = 32768u;
constexpr uint SHARED_CANDIDATE_BLOCK_SIZE = 64u;
// Four-triangle buckets keep tail padding bounded while reducing the number
// of indirect records submitted through MoltenVK. The count was benchmarked on
// Jungle Ruins; exact per-triangle buckets were slower on the M2.
constexpr uint RASTER_TRIANGLE_BUCKET_COUNT = 32u;
constexpr uint RASTER_TRIANGLES_PER_BUCKET =
    LANES / RASTER_TRIANGLE_BUCKET_COUNT;

struct Page {
    std::vector<unsigned char> compressed;
    // Runtime world archives map compressed detail pages directly from disk.
    // The owning Scene retains the mapping for every asynchronous decode.
    const unsigned char *mapped_bytes{};
    size_t mapped_size{};
    // Immutable source identity, independent of renderer-local page slots.
    uint64_t archive_id{},archive_offset{};
    const unsigned char *bytes_data() const noexcept {
        return mapped_bytes ? mapped_bytes : compressed.data();
    }
    size_t bytes_size() const noexcept {
        return mapped_bytes ? mapped_size : compressed.size();
    }

    uint count = 0;
    uint depth = 0;
    bool pinned = false;
    bool world_pinned = false; // bounded HLOD roots available before refinement
};

struct Cluster {
    nanite_clodBounds bounds;
    float4 cone;

    uint refined;
    uint page;
    uint local;
    uint triangles;
};

struct BasicVoxelBrick { std::array<float,4> origin_size{}; std::array<uint,64> coverage{}; };
struct Asset {
    std::vector<nanite_clodGroup> groups;
    std::vector<std::vector<uint>> group_levels;
    std::vector<std::vector<uint>> root_group_levels;
    std::vector<std::vector<uint>> parents;
    std::vector<Cluster> clusters;
    std::vector<nanite_clodNode> nodes;

    uint levels = 0;
    uint page_base = 0;
    uint material = INVALID;
    bool double_sided = false;
    bool voxel_proxy = false;

    float4 color = luisa::make_float4(.7f, .7f, .7f, 1.f);
    float3 bounds_min = luisa::make_float3(std::numeric_limits<float>::max());
    float3 bounds_max = luisa::make_float3(-std::numeric_limits<float>::max());
    float3 bounds_center{};
    float3 bounds_extent{};

    // Compact coarse geometry retained for prototype-level aggregation.
    // This contains only terminal/root triangles, not the source mesh.
    bool root_has_normals{};
    bool root_has_uvs{};
    std::vector<float> root_positions;
    std::vector<float> root_normals;
    std::vector<float> root_uvs;
    std::vector<uint> root_indices;
    float root_error{};
    uint basic_voxel_first=INVALID;
    float basic_voxel_error{};
    std::vector<BasicVoxelBrick> basic_voxels;
#if NANITE_DEBUG_TIMING
    std::vector<float4> benchmark_positions;
    std::vector<uint> benchmark_indices;
#endif
};

struct ChunkInstance {
    uint mesh;
    uint cone_valid;
    float scale;
    std::array<float, 12> transform;
};

struct AssemblyPart {
    uint mesh;
    uint gpu_index;
    uint cone_valid;
    std::array<float, 12> transform;
    float3 bounds_center;
    float3 bounds_extent;
};

static void require(bool condition, const char *message);

struct Assembly {
    std::vector<AssemblyPart> parts;
    std::vector<AssemblyPart> proxy_parts;
    float3 bounds_center{};
    float3 bounds_extent{};
    uint group_state_count{};
    uint proxy_group_state_count{};
    uint64_t root_work_count{};
    uint64_t proxy_root_work_count{};
    float proxy_source_error{};
    bool proxy_only{};
};

static uint64_t asset_root_work_count(const Asset &asset)
{
    uint64_t count = 0u;
    for (const auto &roots_at_depth : asset.root_group_levels) {
        require(roots_at_depth.size() <=
                    std::numeric_limits<uint64_t>::max() - count,
                "Root group work count overflow");
        count += roots_at_depth.size();
    }
    return count;
}

static uint64_t assembly_root_work_bound(const Assembly &assembly) noexcept
{
    if (assembly.proxy_only) return assembly.proxy_root_work_count;
    return std::max(assembly.root_work_count,
                    assembly.proxy_root_work_count);
}

struct AssemblyInstance {
    uint assembly;
    uint cone_valid;
    std::array<float, 12> transform;
};
static void require(bool condition, const char *message);
static_assert(sizeof(AssemblyInstance) == 56u);
static_assert(offsetof(AssemblyInstance, transform) == 8u);
static_assert(std::is_trivially_copyable_v<AssemblyInstance>);

struct CandidateUpload {
    uint record_offset;
    uint record_count;
    const AssemblyInstance *source;
};

struct AssemblyCandidateCache {
    struct Entry {
        uint record_offset;
        uint record_count;
        uint64_t last_used;
    };
    struct FreeRange {
        uint record_offset;
        uint record_count;
    };

    uint capacity{};
    uint64_t frame{};
    std::map<uint64_t, Entry> entries;
    std::vector<FreeRange> free_ranges;

    explicit AssemblyCandidateCache(uint capacity_value) :
        capacity(capacity_value) {
        if (capacity) free_ranges.push_back({0u, capacity});
    }

    void begin_frame() {
        if (frame == std::numeric_limits<uint64_t>::max()) {
            for (auto &[chunk, entry] : entries) {
                (void)chunk;
                entry.last_used = 0u;
            }
            frame = 1u;
        } else {
            ++frame;
        }
    }

    void touch(uint64_t chunk, uint count) {
        auto it = entries.find(chunk);
        if (it == entries.end()) return;
        require(it->second.record_count == count,
                "Cached assembly chunk changed after scene creation");
        it->second.last_used = frame;
    }

    void release(uint offset, uint count) {
        if (!count) return;
        free_ranges.push_back({offset, count});
        std::sort(free_ranges.begin(), free_ranges.end(),
            [](const FreeRange &a, const FreeRange &b) {
                return a.record_offset < b.record_offset;
            });
        size_t write = 0u;
        for (const auto range : free_ranges) {
            if (write &&
                free_ranges[write - 1u].record_offset +
                    free_ranges[write - 1u].record_count ==
                        range.record_offset) {
                free_ranges[write - 1u].record_count += range.record_count;
            } else {
                free_ranges[write++] = range;
            }
        }
        free_ranges.resize(write);
    }

    uint allocate(uint count) {
        require(count <= capacity,
                "Assembly chunk exceeds the bounded GPU transform cache");
        for (;;) {
            auto range = std::find_if(free_ranges.begin(), free_ranges.end(),
                [&](const FreeRange &candidate) {
                    return candidate.record_count >= count;
                });
            if (range != free_ranges.end()) {
                const uint offset = range->record_offset;
                range->record_offset += count;
                range->record_count -= count;
                if (!range->record_count)
                    free_ranges.erase(range);
                return offset;
            }

            auto victim = entries.end();
            for (auto it = entries.begin(); it != entries.end(); ++it) {
                if (it->second.last_used == frame) continue;
                if (victim == entries.end() ||
                    it->second.last_used < victim->second.last_used)
                    victim = it;
            }
            // Total free space can be sufficient while live ranges split
            // it into pieces. Let the caller repack before issuing uploads.
            if (victim == entries.end()) return INVALID;
            const uint offset = victim->second.record_offset;
            const uint released_count = victim->second.record_count;
            entries.erase(victim);
            release(offset, released_count);
        }
    }

    std::pair<uint, bool> reserve(uint64_t chunk, uint count) {
        auto it = entries.find(chunk);
        if (it != entries.end()) {
            require(it->second.record_count == count,
                    "Cached assembly chunk changed after scene creation");
            it->second.last_used = frame;
            return {it->second.record_offset, false};
        }
        const uint offset = allocate(count);
        if (offset == INVALID) return {INVALID, false};
        entries.emplace(chunk, Entry{offset, count, frame});
        return {offset, true};
    }

    void reset_layout() {
        entries.clear();
        free_ranges.clear();
        if (capacity) free_ranges.push_back({0u, capacity});
    }
};

// Regression: a live middle range prevents a seven-record allocation even
// though exactly seven records are free. Repacking the whole visible set
// must succeed without growing the buffer or dropping any candidates.
static void validate_candidate_cache()
{
    AssemblyCandidateCache cache(10u);
    cache.begin_frame();
    require(cache.reserve(1u, 3u).first == 0u, "Cache fixture A");
    require(cache.reserve(2u, 3u).first == 3u, "Cache fixture B");
    require(cache.reserve(3u, 4u).first == 6u, "Cache fixture C");
    cache.begin_frame();
    cache.touch(2u, 3u);
    require(cache.reserve(4u, 7u).first == INVALID,
            "Expected fragmented candidate cache");
    cache.reset_layout();
    require(cache.reserve(2u, 3u).first == 0u, "Cache repack B");
    require(cache.reserve(4u, 7u).first == 3u, "Cache repack D");
    cache.begin_frame();
    cache.touch(2u, 3u);
    cache.touch(4u, 7u);
    require(!cache.reserve(2u, 3u).second &&
            !cache.reserve(4u, 7u).second, "Cache should reuse packed ranges");
}

static void transform_box(
    float3 center, float3 extent, const std::array<float, 12> &m,
    float3 &world_center, float3 &world_extent)
{
    world_center = luisa::make_float3(
        m[0] * center.x + m[1] * center.y + m[2] * center.z + m[3],
        m[4] * center.x + m[5] * center.y + m[6] * center.z + m[7],
        m[8] * center.x + m[9] * center.y + m[10] * center.z + m[11]);
    world_extent = luisa::make_float3(
        std::abs(m[0]) * extent.x + std::abs(m[1]) * extent.y +
            std::abs(m[2]) * extent.z,
        std::abs(m[4]) * extent.x + std::abs(m[5]) * extent.y +
            std::abs(m[6]) * extent.z,
        std::abs(m[8]) * extent.x + std::abs(m[9]) * extent.y +
            std::abs(m[10]) * extent.z);
}

static void compose_transform(
    const std::array<float, 12> &parent,
    const std::array<float, 12> &child,
    std::array<float, 12> &result)
{
    for (uint row = 0u; row < 3u; ++row) {
        for (uint column = 0u; column < 3u; ++column) {
            result[row * 4u + column] =
                parent[row * 4u + 0u] * child[0u * 4u + column] +
                parent[row * 4u + 1u] * child[1u * 4u + column] +
                parent[row * 4u + 2u] * child[2u * 4u + column];
        }
        result[row * 4u + 3u] =
            parent[row * 4u + 0u] * child[3u] +
            parent[row * 4u + 1u] * child[7u] +
            parent[row * 4u + 2u] * child[11u] +
            parent[row * 4u + 3u];
    }
}

static void row_transform_to_column_major(
    const std::array<float, 12> &source, float destination[16])
{
    for (uint row = 0u; row < 3u; ++row) {
        for (uint column = 0u; column < 3u; ++column)
            destination[column * 4u + row] = source[row * 4u + column];
        destination[12u + row] = source[row * 4u + 3u];
    }
    destination[3] = destination[7] = destination[11] = 0.f;
    destination[15] = 1.f;
}

static float4 transformed_instance_sphere(
    const Asset &asset, const ChunkInstance &instance)
{
    float3 center, extent;
    transform_box(asset.bounds_center, asset.bounds_extent,
                  instance.transform, center, extent);
    return luisa::make_float4(center.x, center.y, center.z,
        std::sqrt(extent.x * extent.x + extent.y * extent.y +
                  extent.z * extent.z));
}

struct CandidateCost {
    uint64_t parts{}, states{}, candidates{}, roots{};
    void add(const CandidateCost &other) {
        parts += other.parts; states += other.states;
        candidates += other.candidates; roots += other.roots;
    }
};

struct Chunk {
    std::vector<ChunkInstance> instances;
    std::vector<AssemblyInstance> assemblies;
    // Archive chunks keep placement arrays on disk until accessed. Only
    // their headers and precomputed culling bounds are resident on startup.
    std::span<const ChunkInstance> mapped_instances;
    std::span<const AssemblyInstance> mapped_assemblies;
    std::vector<float4> archive_candidate_bounds;
    std::vector<CandidateCost> archive_candidate_costs;
    std::span<const float4> mapped_candidate_bounds;
    std::span<const CandidateCost> mapped_candidate_costs;
    std::span<const float4> candidate_bounds_view() const noexcept {
        return mapped_candidate_bounds.empty() ? std::span<const float4>{archive_candidate_bounds} : mapped_candidate_bounds;
    }
    std::span<const CandidateCost> candidate_costs_view() const noexcept {
        return mapped_candidate_costs.empty() ? std::span<const CandidateCost>{archive_candidate_costs} : mapped_candidate_costs;
    }
    float4 archive_aggregate_bounds{};
    // Nonempty only for synthetic HLOD parents. Leaf chunks remain the
    // authoritative placement records; a parent is never drawn with its children.
    std::vector<uint> world_children;
    std::vector<uint> archive_root_meshes;
    std::span<const uint> mapped_root_meshes;
    std::span<const uint> root_meshes_view() const noexcept {
        return mapped_root_meshes.empty() ? std::span<const uint>{archive_root_meshes} : mapped_root_meshes;
    }
    std::span<const ChunkInstance> instances_view() const noexcept {
        return mapped_instances.empty() ? std::span<const ChunkInstance>{instances} : mapped_instances;
    }
    std::span<const AssemblyInstance> assemblies_view() const noexcept {
        return mapped_assemblies.empty() ? std::span<const AssemblyInstance>{assemblies} : mapped_assemblies;
    }
    AssemblyInstance aggregate_instance{};
    uint aggregate_assembly{INVALID};
    float aggregate_error{};
    size_t aggregate_proxy_bytes{};
    uint64_t output_part_bound{};
    uint64_t group_state_bound{};
    uint64_t root_work_bound{};
    uint aggregate_output_part_bound{};
    uint aggregate_group_state_bound{};
    uint64_t aggregate_root_work_bound{};
    float3 lo = luisa::make_float3(std::numeric_limits<float>::max());
    float3 hi = luisa::make_float3(-std::numeric_limits<float>::max());
    bool has_bounds = false;
};

struct SpatialChunkRef {
    std::array<int64_t, 3> cell;
    uint id;
};

struct Range {
    uint offset;
    uint count;
};

#if NANITE_DEBUG_TIMING
struct DebugMeshInstance {
    uint mesh;
    uint instance;
};
#endif

struct Scene {
    std::shared_ptr<void> archive_backing;
    bool archive_cook = false;
    bool basic_flat = false; // resident source triangles, no streaming or LOD at draw time
    std::array<int32_t,4> basic_cell_center_radius{}; // immutable loader selection
    struct BasicDraw {
        uint first_cluster{},cluster_count{};
        uint64_t triangles{};
        std::vector<uint> instances; // only source cut owns placements
        float error{};
        uint cut_count=1u;
        uint source_draw=INVALID;
        uint kind{}; // triangle or directional-coverage brick cut
        uint dag_group=INVALID,dag_child=INVALID;
        bool adaptive_source=false;
    };
    struct BasicDagGroup {
        float4 bounds;
        float error{};
        uint page{},source{},depth{},parent_first{},parent_count{},state_base{};
    };
    std::vector<BasicDagGroup> basic_dag_groups;
    std::vector<uint> basic_dag_parents;
    uint basic_dag_state_count{};
    std::vector<BasicDraw> basic_draws;
    std::vector<float4> basic_instance_bounds;
    std::vector<float4> basic_local_cluster_bounds;
    std::vector<std::array<int64_t,3>> basic_occupied_cells;
    std::vector<std::array<int64_t,4>> basic_hlod_cells;
    std::vector<uint64_t> basic_hlod_archives;
    std::vector<float> basic_instance_scales;
    std::vector<uint> basic_voxel_cluster_base;
    std::vector<uint4> basic_voxel_words;
    bool basic_hierarchy_cook=false;
    bool basic_virtual_pages=false;
    float basic_lock_cell=0.f;
    // The cooker owns these callbacks only until the placement and page
    // streams are finalized. Bounds and capacity accounting stay unchanged.
    std::function<void(uint, const ChunkInstance &)> spool_instance;
    std::function<void(uint, const AssemblyInstance &)> spool_assembly;
    std::shared_ptr<void> cook_backing;
    std::function<void(const char *, uint64_t, uint64_t)> load_progress;
    // Runtime aggregates are optional; source instancing remains authoritative.
    size_t spatial_proxy_bytes = 0u;
    std::vector<Asset> assets;
    std::vector<Assembly> assemblies;
    size_t shared_assembly_part_count{};
    std::vector<Chunk> chunks;
    std::vector<uint8_t> shared_mesh_usage;
    size_t shared_instance_count{};
    std::map<std::array<int64_t, 3>, uint> spatial_chunks;
    std::vector<uint> world_roots;
    float spatial_chunk_size = 0.f;

    std::vector<Page> pages;

    std::vector<uint4> clusters;
    std::vector<uint4> cluster_info;
    std::vector<float4> cluster_bounds;
    std::vector<float4> cluster_cones;

    std::vector<uint4> groups;
    std::vector<float4> group_bounds;
    std::vector<float> group_errors;
    std::vector<uint> parents;

    std::vector<uint4> nodes;
    std::vector<float4> node_bounds;

    std::vector<std::vector<uint>> node_levels;
    std::vector<std::vector<uint>> group_levels;

    std::vector<float4> transforms;
    std::vector<uint> transform_cone_valid;
    std::vector<float4> colors;

    float3 lo = luisa::make_float3(1.e30f);
    float3 hi = luisa::make_float3(-1.e30f);

    size_t source_triangles = 0;
    size_t stored_triangles = 0;
#if NANITE_DEBUG_TIMING
    std::vector<DebugMeshInstance> benchmark_instances;
#endif
};

static float4 transformed_assembly_sphere(
    const Scene &scene, const AssemblyInstance &instance)
{
    require(instance.assembly < scene.assemblies.size(),
            "Assembly instance references an invalid assembly");
    const auto &assembly = scene.assemblies[instance.assembly];
    float3 center, extent;
    transform_box(assembly.bounds_center, assembly.bounds_extent,
                  instance.transform, center, extent);
    return luisa::make_float4(center.x, center.y, center.z,
        std::sqrt(extent.x * extent.x + extent.y * extent.y +
                  extent.z * extent.z));
}

static uint narrow(size_t n)
{
    if (n >= INVALID)
        throw std::runtime_error("Geometry address overflow");

    return static_cast<uint>(n);
}

static uint bits(float f)
{
    return std::bit_cast<uint>(f);
}

static float4 f4(float x, float y, float z, float w = 0.f)
{
    return luisa::make_float4(x, y, z, w);
}

static bool env_enabled(const char *name) noexcept
{
    const char *value = std::getenv(name);
    return value && value[0] != '\0' && value[0] != '0';
}

#if NANITE_DEBUG_TIMING
static bool indexed_benchmark_requested() noexcept
{
    const char *value = std::getenv("NANITE_DEBUG_INDEXED_BENCHMARK");
    return value && value[0] != '\0' && value[0] != '0';
}

static FILE *debug_mesh_stats_file() noexcept
{
    static FILE *file = [] {
        const char *path = std::getenv("NANITE_DEBUG_MESH_STATS");
        if (!path || !*path) return static_cast<FILE *>(nullptr);
        FILE *output = std::fopen(path, "w");
        if (output)
            std::fprintf(output,
                "mesh_id,vertices,source_triangles,clusters,groups,pages,levels,"
                "root_groups,root_triangles,terminal_groups,root_terminal_groups,"
                "max_finite_group_error,max_group_error\n");
        return output;
    }();
    return file;
}

static FILE *debug_assembly_stats_file() noexcept
{
    static FILE *file = [] {
        const char *path = std::getenv("NANITE_DEBUG_ASSEMBLY_STATS");
        if (!path || !*path) return static_cast<FILE *>(nullptr);
        FILE *output = std::fopen(path, "w");
        if (output)
            std::fprintf(output,
                "assembly_id,source_parts,proxy_parts,source_root_triangles,"
                "proxy_root_triangles,proxy_source_error,proxy_groups\n");
        return output;
    }();
    return file;
}

static FILE *debug_chunk_proxy_stats_file() noexcept
{
    static FILE *file = [] {
        const char *path = std::getenv("NANITE_DEBUG_CHUNK_PROXY_STATS");
        if (!path || !*path) return static_cast<FILE *>(nullptr);
        FILE *output = std::fopen(path, "w");
        if (output)
            std::fprintf(output,
                "chunk_id,source_placements,source_parts,proxy_parts,"
                "source_root_triangles,proxy_root_triangles,proxy_error,"
                "proxy_groups\n");
        return output;
    }();
    return file;
}
#endif

static uint4 u4(uint x, uint y = 0, uint z = 0, uint w = 0)
{
    return luisa::make_uint4(x, y, z, w);
}

static uint2 u2(uint x, uint y)
{
    return luisa::make_uint2(x, y);
}

static uint pack_normal(float x, float y, float z)
{
    float l = std::abs(x) + std::abs(y) + std::abs(z);

    if (l < 1.e-20f)
        return 0;

    x /= l;
    y /= l;
    z /= l;

    if (z < 0.f)
    {
        float old = x;

        x = (1.f - std::abs(y)) * std::copysign(1.f, old);
        y = (1.f - std::abs(old)) * std::copysign(1.f, y);
    }

    auto pack = [](float v) {
        return uint(std::lround(
            (std::clamp(v, -1.f, 1.f) * .5f + .5f) * 65535.f
        ));
    };

    return pack(x) | (pack(y) << 16);
}

#include "nanite-basic-voxels.inl"

// Cluster DAG and compressed pages
static Asset cluster(
    const nanite_mesh &p, Scene &scene, bool count_source_triangles = true)
{
    Asset a;
    a.page_base = narrow(scene.pages.size());
    a.material = p.material_id;
    a.double_sided = p.double_sided != 0u;
    a.color = f4(p.base_color[0], p.base_color[1], p.base_color[2], p.base_color[3]);

    if (!p.positions || !p.vertex_count || p.vertex_count >= INVALID ||
        p.vertex_count > std::numeric_limits<size_t>::max() / 5)
        throw std::runtime_error("Invalid positions");

    const float *positions = p.positions;
    size_t index_count = p.indices ? p.index_count : p.vertex_count;
    if (!index_count || index_count % 3 || index_count >= INVALID)
        throw std::runtime_error("Invalid triangle indices");

    std::vector<uint> sequential;
    const uint *indices = p.indices;
    if (!indices)
    {
        sequential.resize(index_count);
        std::iota(sequential.begin(), sequential.end(), 0u);
        indices = sequential.data();
    }

    if (*std::max_element(indices, indices + index_count) >= p.vertex_count)
        throw std::runtime_error("Invalid triangle indices");

#if NANITE_DEBUG_TIMING
    if (indexed_benchmark_requested()) {
        a.benchmark_positions.reserve(p.vertex_count);
        for (size_t i = 0u; i < p.vertex_count; ++i)
            a.benchmark_positions.push_back(f4(
                positions[i * 3u + 0u],
                positions[i * 3u + 1u],
                positions[i * 3u + 2u], 1.f));
        a.benchmark_indices.assign(indices, indices + index_count);
    }
#endif

    for (size_t i = 0; i < p.vertex_count; ++i)
    {
        float x = positions[i * 3 + 0];
        float y = positions[i * 3 + 1];
        float z = positions[i * 3 + 2];
        if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z))
            throw std::runtime_error("Nonfinite position");

        a.bounds_min = luisa::make_float3(
            std::min(a.bounds_min.x, x),
            std::min(a.bounds_min.y, y),
            std::min(a.bounds_min.z, z)
        );
        a.bounds_max = luisa::make_float3(
            std::max(a.bounds_max.x, x),
            std::max(a.bounds_max.y, y),
            std::max(a.bounds_max.z, z)
        );
    }

    a.bounds_center = (a.bounds_min + a.bounds_max) * .5f;
    a.bounds_extent = (a.bounds_max - a.bounds_min) * .5f;

    if (count_source_triangles)
        scene.source_triangles += index_count / 3;

    const float *normal = p.normals;
    const float *uv = p.uvs;
    std::vector<float> attrs(p.vertex_count * 5, 0.f);

    auto read_attribute = [&](const float *values, size_t components, size_t offset)
    {
        if (!values) return;
        for (size_t i = 0; i < p.vertex_count; ++i)
            for (size_t k = 0; k < components; ++k)
            {
                float v = values[i * components + k];
                if (!std::isfinite(v))
                    throw std::runtime_error("Nonfinite attribute");
                attrs[i * 5 + offset + k] = v;
            }
    };

    read_attribute(normal, 3, 0);
    read_attribute(uv, 2, 3);
    a.root_has_normals = normal != nullptr;
    a.root_has_uvs = uv != nullptr;

    const float weights[5] = {
        .25f, .25f, .25f, 1.f, 1.f
    };

    nanite_clodMesh mesh{};

    mesh.indices = indices;
    mesh.index_count = index_count;

    mesh.vertex_count = p.vertex_count;
    mesh.vertex_positions = positions;
    mesh.vertex_positions_stride = 3 * sizeof(float);

    mesh.vertex_attributes = attrs.data();
    mesh.vertex_attributes_stride = 5 * sizeof(float);

    mesh.attribute_weights = weights;
    mesh.attribute_count = 5;
    // Attribute-aware error already penalizes normal and UV changes. Locking
    // every duplicated seam vertex prevents the hierarchy builder from
    // simplifying most authored meshes, since UV seams are ubiquitous.
    mesh.attribute_protect_mask = 0u;

    auto config = nanite_clodDefaultConfig(LANES);

    config.simplify_ratio = scene.basic_hierarchy_cook ? .5f : 1.f;
    config.simplify_permissive = false;
    config.simplify_fallback_sloppy = false;
    if (const char *sloppy = std::getenv(
            "NANITE_DEBUG_SLOPPY_FALLBACK"))
        config.simplify_fallback_sloppy = std::strcmp(sloppy, "1") == 0;
    config.optimize_bounds = true;
    std::vector<unsigned char> border_locks;
    if(scene.basic_hierarchy_cook&&scene.basic_lock_cell>0.f) {
        border_locks.resize(p.vertex_count,0u);
        const float epsilon=std::max(1.e-5f,scene.basic_lock_cell*1.e-6f);
        for(size_t i=0;i<p.vertex_count;++i)
            for(unsigned k=0;k<3;++k) {
                const float v=positions[i*3u+k];
                if(std::abs(v)<=epsilon||std::abs(v-scene.basic_lock_cell)<=epsilon)
                    border_locks[i]|=nanite_meshopt_SimplifyVertex_Lock;
            }
        mesh.vertex_lock=border_locks.data();
    }

    std::vector<uint> root_vertex_remap(p.vertex_count, INVALID);

    nanite_clodBuild(config, mesh, [&](
        nanite_clodGroup group,
        const nanite_clodCluster *cs,
        size_t count)
    {
        uint id = narrow(a.groups.size());

        // A terminal group is a root representation in this DAG. Retain its
        // compact triangle soup so assemblies can build a shared, coarser
        // hierarchy across their mesh parts without keeping source meshes.
        if (scene.basic_hierarchy_cook ? group.depth==0 : group.simplified.error == FLT_MAX) {
            for (size_t j = 0u; j < count; ++j) {
                const auto &cluster = cs[j];
                for (size_t k = 0u; k < cluster.index_count; ++k) {
                    const uint vertex = cluster.indices[k];
                    uint &root_vertex = root_vertex_remap[vertex];
                    if (root_vertex == INVALID) {
                        root_vertex = narrow(a.root_positions.size() / 3u);
                        a.root_positions.insert(
                            a.root_positions.end(),
                            positions + size_t(vertex) * 3u,
                            positions + size_t(vertex) * 3u + 3u);
                        if (normal) {
                            const float *value =
                                attrs.data() + size_t(vertex) * 5u;
                            a.root_normals.insert(
                                a.root_normals.end(), value, value + 3u);
                        }
                        if (uv) {
                            const float *value =
                                attrs.data() + size_t(vertex) * 5u + 3u;
                            a.root_uvs.insert(
                                a.root_uvs.end(), value, value + 2u);
                        }
                    }
                    a.root_indices.push_back(root_vertex);
                }
            }
        }

        a.groups.push_back(group);
        a.levels = std::max(a.levels, uint(group.depth + 1));

        Page page;

        page.count = narrow(count);
        page.depth = uint(group.depth);

        std::vector<uint4> words(
            count * WORDS_PER_CLUSTER, u4(0)
        );

        for (size_t j = 0; j < count; ++j)
        {
            const auto &c = cs[j];

            if (c.vertex_count > LANES ||
                c.index_count > 3 * LANES)
                throw std::runtime_error("Invalid cluster size");

            uint vertices[LANES]{};
            unsigned char tris[3 * LANES]{};

            size_t nv = nanite_clodLocalIndices(
                vertices, tris, c.indices, c.index_count
            );

            size_t base = j * WORDS_PER_CLUSTER;

            for (size_t k = 0; k < nv; ++k)
            {
                const float *v = positions + 3 * vertices[k];
                const float *attr = attrs.data() + 5 * vertices[k];

                words[base + k] = u4(
                    bits(v[0]),
                    bits(v[1]),
                    bits(v[2])
                );

                words[base + LANES + k] = u4(
                    pack_normal(attr[0], attr[1], attr[2]),
                    bits(attr[3]),
                    bits(attr[4]),
                    (normal ? 1u : 0u) | (uv ? 2u : 0u)
                );
            }

            for (size_t k = 0; k < c.index_count / 3; ++k)
            {
                words[base + k].w =
                    uint(tris[3*k]) |
                    uint(tris[3*k+1]) << 8 |
                    uint(tris[3*k+2]) << 16;
            }

            auto cone = nanite_meshopt_computeClusterBounds(
                c.indices, c.index_count, positions, p.vertex_count,
                3u * sizeof(float));
            a.clusters.push_back({
                c.bounds,
                f4(cone.cone_axis[0], cone.cone_axis[1],
                   cone.cone_axis[2], a.double_sided ? 1.f : cone.cone_cutoff),
                c.refined < 0 ? INVALID : uint(c.refined),
                id,
                uint(j),
                uint(c.index_count / 3)
            });

            scene.stored_triangles += c.index_count / 3;
        }

        static_assert(sizeof(uint4) == 16);

        page.compressed.resize(
            nanite_meshopt_encodeVertexBufferBound(
                words.size(), sizeof(uint4)
            )
        );

        size_t bytes = nanite_meshopt_encodeVertexBuffer(
            page.compressed.data(),
            page.compressed.size(),
            words.data(),
            words.size(),
            sizeof(uint4)
        );

        if (!bytes)
            throw std::runtime_error("Page encoding failed");

        page.compressed.resize(bytes);
        scene.pages.push_back(std::move(page));

        return int(id);
    });

    if (a.groups.empty())
        throw std::runtime_error("Empty cluster hierarchy");

    a.parents.resize(a.groups.size());

    for (const auto &c : a.clusters)
    {
        if (c.refined != INVALID)
        {
            if (c.refined >= a.groups.size() ||
                a.groups[c.refined].depth >= a.groups[c.page].depth)
                throw std::runtime_error("Invalid DAG edge");
            if (a.groups[c.page].depth !=
                a.groups[c.refined].depth + 1u)
                throw std::runtime_error(
                    "Cluster LOD refinement edge skips a hierarchy level");

            a.parents[c.refined].push_back(c.page);
        }
    }

    for (uint child = 0u; child < a.parents.size(); ++child) {
        const float error = a.groups[child].simplified.error;
        if (!std::isfinite(error)) continue;
        for (uint parent : a.parents[child])
            if (a.parents[parent].empty())
                a.root_error = std::max(a.root_error, error);
    }

    for (uint i = 0; i < a.groups.size(); ++i)
    {
        auto &v = a.parents[i];

        std::sort(v.begin(), v.end());
        v.erase(std::unique(v.begin(), v.end()), v.end());

        scene.pages[a.page_base + i].pinned = v.empty();
    }

    a.group_levels.resize(a.levels);
    for (uint i = 0; i < a.groups.size(); ++i)
        a.group_levels[a.groups[i].depth].push_back(i);
    a.root_group_levels.resize(a.levels);
    for (uint i = 0; i < a.groups.size(); ++i)
        if (a.parents[i].empty())
            a.root_group_levels[a.groups[i].depth].push_back(i);

    a.nodes.resize(
        nanite_clodBuildHierarchyBound(
            a.groups.size(), 4, a.levels
        )
    );

    a.nodes.resize(
        nanite_clodBuildHierarchy(
            a.nodes.data(),
            a.groups.data(),
            a.groups.size(),
            4,
            a.levels
        )
    );

    if(scene.basic_hierarchy_cook&&scene.basic_lock_cell<=0.f)build_basic_voxel_cut(a,scene,positions,p.vertex_count,indices,index_count);
    return a;
}

// Instance transforms and scene construction
static float transform_scale(const float *m)
{
    float row = 0.f;
    float col = 0.f;

    for (int i = 0; i < 3; ++i)
    {
        float r = 0.f;
        float c = 0.f;

        for (int j = 0; j < 3; ++j)
        {
            r += std::abs(m[j*4+i]);
            c += std::abs(m[i*4+j]);
        }

        row = std::max(row, r);
        col = std::max(col, c);
    }

    return std::sqrt(row * col);
}

static bool transform_supports_cone_culling(const float *m)
{
    float3 x = luisa::make_float3(m[0], m[1], m[2]);
    float3 y = luisa::make_float3(m[4], m[5], m[6]);
    float3 z = luisa::make_float3(m[8], m[9], m[10]);
    float lx = luisa::dot(x, x);
    float ly = luisa::dot(y, y);
    float lz = luisa::dot(z, z);
    float scale = std::max({lx, ly, lz, 1.e-20f});
    float determinant = luisa::dot(x, luisa::cross(y, z));
    constexpr float tolerance = 1.e-4f;
    return determinant > 0.f &&
        std::abs(lx - ly) <= scale * tolerance &&
        std::abs(lx - lz) <= scale * tolerance &&
        std::abs(luisa::dot(x, y)) <= scale * tolerance &&
        std::abs(luisa::dot(x, z)) <= scale * tolerance &&
        std::abs(luisa::dot(y, z)) <= scale * tolerance;
}

static float4 world_sphere(
    const nanite_clodBounds &b,
    const float *m,
    float scale)
{
    float x = b.center[0];
    float y = b.center[1];
    float z = b.center[2];

    return f4(
        m[0]*x + m[4]*y + m[8]*z + m[12],
        m[1]*x + m[5]*y + m[9]*z + m[13],
        m[2]*x + m[6]*y + m[10]*z + m[14],
        b.radius * scale
    );
}

static float world_error(float e, float scale)
{
    return e >= std::numeric_limits<float>::max() / 2
        ? std::numeric_limits<float>::max()
        : e * scale;
}

static void instance(Scene &s, const Asset &a, const float *m)
{
    uint inst = narrow(s.colors.size());
    uint base = narrow(s.groups.size());

    float scale = transform_scale(m);

    if (!std::isfinite(scale))
        throw std::runtime_error("Invalid transform");

    if (scale <= 0.f)
        return;

    for (int i = 0; i < 3; ++i)
        s.transforms.push_back(
            f4(m[i], m[i+4], m[i+8], m[i+12])
        );

    s.transform_cone_valid.push_back(
        uint(transform_supports_cone_culling(m)));

    s.colors.push_back(a.color);

    if (s.group_levels.size() < a.levels)
        s.group_levels.resize(a.levels);

    for (uint i = 0; i < a.groups.size(); ++i)
    {
        const auto &g = a.groups[i];

        uint off = narrow(s.parents.size());

        for (uint p : a.parents[i])
            s.parents.push_back(base + p);

        s.groups.push_back(u4(
            a.page_base + i,
            off,
            narrow(a.parents[i].size()),
            uint(g.depth)
        ));

        s.group_bounds.push_back(
            world_sphere(g.simplified, m, scale)
        );

        s.group_errors.push_back(
            world_error(g.simplified.error, scale)
        );

        s.group_levels[g.depth].push_back(base + i);
    }

    for (const auto &c : a.clusters)
    {
        s.clusters.push_back(u4(
            a.page_base + c.page,
            c.local,
            base + c.page,
            c.refined == INVALID ? INVALID : base + c.refined
        ));

        s.cluster_info.push_back(u4(
            c.triangles,
            inst,
            uint(a.groups[c.page].depth),
            a.material
        ));

        auto b = world_sphere(c.bounds, m, scale);

        s.cluster_bounds.push_back(b);
        s.cluster_cones.push_back(c.cone);

        if (c.refined == INVALID)
        {
            s.lo = luisa::make_float3(
                std::min(s.lo.x, b.x - b.w),
                std::min(s.lo.y, b.y - b.w),
                std::min(s.lo.z, b.z - b.w)
            );

            s.hi = luisa::make_float3(
                std::max(s.hi.x, b.x + b.w),
                std::max(s.hi.y, b.y + b.w),
                std::max(s.hi.z, b.z + b.w)
            );
        }
    }

    auto add = [&](
        auto &&self,
        uint idx,
        uint parent,
        uint depth) -> void
    {
        const auto &n = a.nodes.at(idx);

        uint id = narrow(s.nodes.size());

        s.nodes.push_back(u4(
            parent,
            n.group < 0 ? INVALID : base + uint(n.group)
        ));

        s.node_bounds.push_back(
            world_sphere(n.bounds, m, scale)
        );

        if (s.node_levels.size() <= depth)
            s.node_levels.resize(depth + 1);

        s.node_levels[depth].push_back(id);

        if (n.group < 0)
        {
            for (uint j = 0; j < n.child_count; ++j)
                self(self, n.child_offset + j, id, depth + 1);
        }
    };

    for (uint root = 0; root < a.levels; ++root)
        add(add, root, INVALID, 0);
}

static void transformed_bounds(
    const Asset &asset, const float *transform, float3 &lo, float3 &hi)
{
    lo = luisa::make_float3(std::numeric_limits<float>::max());
    hi = luisa::make_float3(-std::numeric_limits<float>::max());

    for (uint corner = 0; corner < 8; ++corner)
    {
        float x = (corner & 1u) ? asset.bounds_max.x : asset.bounds_min.x;
        float y = (corner & 2u) ? asset.bounds_max.y : asset.bounds_min.y;
        float z = (corner & 4u) ? asset.bounds_max.z : asset.bounds_min.z;

        float3 p = luisa::make_float3(
            transform[0] * x + transform[4] * y + transform[8] * z + transform[12],
            transform[1] * x + transform[5] * y + transform[9] * z + transform[13],
            transform[2] * x + transform[6] * y + transform[10] * z + transform[14]
        );

        lo = luisa::make_float3(
            std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)
        );
        hi = luisa::make_float3(
            std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)
        );
    }
}

// GPU resources and page residency
template<typename T>
static lcompute::Buffer<T> upload(lcompute::Device &gpu, lcompute::Stream &stream, const std::vector<T> &v)
{
    auto buffer = gpu.create_buffer<T>(
        std::max<size_t>(1, v.size())
    );

    if (!v.empty())
        stream << buffer.copy_from(v.data())
                     << lcompute::synchronize();

    return buffer;
}

template<typename T>
static lcompute::Buffer<T> upload_async(
    lcompute::Device &gpu, lcompute::Stream &stream,
    const std::vector<T> &values)
{
    auto buffer = gpu.create_buffer<T>(std::max<size_t>(1u, values.size()));
    if (!values.empty()) stream << buffer.copy_from(values.data());
    return buffer;
}

template<typename T>
static void append_upload_chunks(
    lcompute::CommandList &commands, const lcompute::Buffer<T> &buffer,
    const T *source, size_t count)
{
    if (count == 0u) return;
    if (!source)
        throw std::runtime_error("Missing source for GPU buffer upload");
    constexpr size_t upload_chunk_bytes = 8u * 1024u * 1024u;
    constexpr size_t values_per_chunk = std::max<size_t>(
        1u, upload_chunk_bytes / sizeof(T));
    for (size_t first = 0u; first < count; first += values_per_chunk) {
        const size_t chunk_count = std::min(values_per_chunk, count - first);
        commands << buffer.view(first, chunk_count).copy_from(source + first);
    }
}

template<typename T>
static lcompute::Buffer<T> upload_async_chunked(
    lcompute::Device &gpu, lcompute::Stream &stream,
    const std::vector<T> &values)
{
    auto buffer = gpu.create_buffer<T>(std::max<size_t>(1u, values.size()));
    if (!values.empty()) {
        lcompute::CommandList commands;
        append_upload_chunks(commands, buffer, values.data(), values.size());
        stream << commands.commit();
    }
    return buffer;
}

static std::vector<uint> flatten(
    const std::vector<std::vector<uint>> &levels,
    std::vector<Range> &ranges)
{
    std::vector<uint> flat;

    for (const auto &level : levels)
    {
        ranges.push_back({
            narrow(flat.size()),
            narrow(level.size())
        });

        flat.insert(
            flat.end(), level.begin(), level.end()
        );
    }

    return flat;
}

#include "nanite-basic-pool.inl"
#include "nanite-basic-virtual-pool.inl"

static std::vector<uint4> decode_geometry_page(const Page &p,bool packed) {
    std::vector<uint4> raw(size_t(p.count)*WORDS_PER_CLUSTER);
    require(nanite_meshopt_decodeVertexBuffer(raw.data(),raw.size(),sizeof(uint4),
        p.bytes_data(),p.bytes_size())==0,"Page decode failed");
    if(!packed)return raw;
    static_assert(sizeof(uint4)==16u&&WORDS_PER_CLUSTER*4u==nanite_packed::raw_words);
    std::vector<uint32_t> words(raw.size()*4u);
    std::memcpy(words.data(),raw.data(),words.size()*sizeof(uint32_t));
    auto encoded=nanite_packed::encode(words,p.count);
    std::vector<uint4> result(encoded.size()/4u);
    std::memcpy(result.data(),encoded.data(),encoded.size()*sizeof(uint32_t));
    return result;
}

#include "nanite-basic-page-dependencies.inl"

struct Residency {
    struct Run {
        uint begin;
        uint count;
    };

    struct TableUpdate {
        uint page;
        uint slot;
    };

    struct DecodedPage {
        uint page;
        uint priority;
        std::vector<uint4> words;
    };

    struct DecodedBatch {
        std::vector<DecodedPage> pages;
    };

    struct EvictionKey {
        uint priority;
        uint depth;
        uint page;
    };

    struct EvictionKeyLess {
        bool operator()(const EvictionKey &a,
                        const EvictionKey &b) const noexcept {
            if (a.priority != b.priority) return a.priority < b.priority;
            if (a.depth != b.depth) return a.depth > b.depth;
            return a.page < b.page;
        }
    };

    const Scene &scene;
    lcompute::Stream &stream;

    const bool packed_geometry;
    uint capacity;
    uint slot_words() const noexcept {return packed_geometry?1u:WORDS_PER_CLUSTER;}
    uint estimated_slots(uint page) const noexcept {
        const auto count=scene.pages[page].count;
        if(!packed_geometry)return count;
        // A newly requested page has not been transcoded yet. Use a
        // lower bound until its actual encoded size is known.
        if(encoded_sizes[page])return encoded_sizes[page];
        return uint(std::min<uint64_t>((uint64_t(count)*(nanite_packed::packed_header+1u)+4u)/4u,INVALID));
    }

    std::shared_ptr<BasicPoolLease> basic_lease;
    std::unique_ptr<BasicVirtualLease> virtual_lease;
    lcompute::Buffer<uint4> pool;
    lcompute::Buffer<uint> table;
    lcompute::Buffer<uint> requests;
    lcompute::Buffer<uint> request_epochs;
    lcompute::Buffer<uint> request_queue;
    lcompute::Buffer<uint> request_queue_count;
    lcompute::Buffer<uint> request_queue_overflow;
    lcompute::Buffer<uint2> compact_requests;
    uint request_queue_capacity;
    lcompute::Event request_readback_event;
    uint64_t request_readback_fence{};
    uint64_t request_readback_frame{};
    uint64_t debug_count_readback_frame{};
    uint64_t revision = 1u;
    bool request_readback_pending{};

    std::vector<uint> offsets;
    std::vector<uint> resident_sizes;
    std::vector<uint> encoded_sizes;
    std::vector<uint> priority;
    std::vector<uint> view_priority, near_priority, world_priority;
    std::vector<uint> last_view_requests, last_near_requests, last_world_requests;
    // Keep requests monotonic for one unchanged archive view. Camera
    // movement or a LOD/radius change invalidates the accumulated set.
    bool reset_view_priorities = true;
    std::vector<uint> resident_pages;
    std::vector<uint> resident_positions;
    std::set<EvictionKey, EvictionKeyLess> evictable_pages;
    std::vector<std::vector<uint4>> upload_staging;
    std::vector<TableUpdate> table_updates;
    std::vector<uint> pending_page_requests;
    // One queued or decoding request per page, independent of its eviction priority.
    std::vector<uint8_t> request_state; // 0=idle, 1=queued, 2=decoding
    std::future<DecodedBatch> decode_future;
    // At most one decode batch is waiting for fence-protected space.
    // Keep the decoded payload instead of reading/decompressing it again.
    DecodedBatch deferred_decoded;
    uint64_t decoded_retry_pages{},decoded_stale_pages{},decoded_admitted_pages{},transition_evictions{};
    BasicPageDependencies basic_dependencies;
    uint64_t basic_dependency_promotions{};
    std::vector<uint> basic_prefetch_source;
    // Source draw -> unique adaptive pages, coarse depth first.
    std::map<uint,std::vector<std::pair<uint,uint>>> basic_prefetch_dag;
    size_t basic_prefetch_cursor{};
    uint64_t basic_prefetch_frames{},basic_prefetch_requests{};
    std::array<float,3> basic_prefetch_center{};
    std::vector<uint2> request_readback;
    uint request_count_readback{};
    uint request_overflow_readback{};
    std::array<uint, 4> debug_count_readback{};
    std::array<uint, 38> group_debug_count_readback{};
    std::vector<Run> free;

    // Raw imports keep all roots pinned as before. Archived worlds start
    // with an empty bounded pool; roots stream and evict just like detail,
    // with higher priority so children never starve their parent cut.
    uint decode_depth(uint page) const noexcept {
        return basic_dependencies.nodes.empty()?scene.pages[page].depth:basic_dependencies.depth(page);
    }
    uint eviction_depth(uint page) const noexcept {
        return basic_dependencies.nodes.empty()?scene.pages[page].depth:INVALID-basic_dependencies.depth(page);
    }
    bool can_replace(uint page,uint rank) const noexcept {
        if(evictable_pages.empty())return false;
        const auto &victim=*evictable_pages.begin();
        if(victim.priority!=rank)return victim.priority<rank;
        // Only dependency-aware basic pages may replace equally ranked
        // finer detail; legacy admission retains its strict priority test.
        return !basic_dependencies.nodes.empty()&&
            decode_depth(page)>decode_depth(victim.page);
    }
    void initialize_basic_dependencies() {
        if(!scene.basic_flat||!scene.basic_virtual_pages||
           !env_enabled("NANITE_BASIC_DEPENDENCY_STREAMING")||scene.basic_dag_groups.empty())return;
        BasicPageDependencies graph;
        const auto &groups=scene.basic_dag_groups;
        for(const auto &g:groups) {
            require(g.page<scene.pages.size(),"Invalid dependency page");
            if(!graph.add(g.page,g.depth))return;
        }
        for(const auto &g:groups) {
            require(uint64_t(g.parent_first)+g.parent_count<=scene.basic_dag_parents.size(),
                "Invalid dependency parent range");
            for(uint i=0u;i<g.parent_count;++i) {
                const uint parent=scene.basic_dag_parents[g.parent_first+i];
                require(parent<groups.size(),"Invalid dependency group");
                if(!graph.link(g.page,groups[parent].page))return;
            }
        }
        if(!graph.finalize())return; // preserve the ordinary scheduler
        basic_dependencies=std::move(graph);
        std::fprintf(stderr,"[basic-stream] %zu dependency pages, %zu links\n",
            basic_dependencies.nodes.size(),basic_dependencies.links);
    }

    bool pinned(uint page) const noexcept {
        return scene.archive_backing ? scene.pages[page].world_pinned : scene.pages[page].pinned;
    }

    Residency(const Scene &s, lcompute::Device &gpu, lcompute::Stream &runtime_stream,
              lcompute::Stream &stream, uint pool_mib,
              const Residency *previous=nullptr) :
        scene(s),
        stream(runtime_stream),
        packed_geometry(s.basic_flat&&s.basic_virtual_pages&&env_enabled("NANITE_BASIC_PACKED_GEOMETRY")),
        capacity(
            size_t(pool_mib) * 1024u * 1024u /
            ((packed_geometry?1u:WORDS_PER_CLUSTER) * sizeof(uint4))
        ),
        basic_lease(s.basic_flat && !s.basic_virtual_pages ? make_basic_pool_lease(s,gpu,stream,capacity,
            previous&&previous->basic_lease?previous->basic_lease->pool:nullptr) : nullptr),
        virtual_lease(packed_geometry&&env_enabled("NANITE_BASIC_SHARED_VIRTUAL_POOL")?
            std::make_unique<BasicVirtualLease>(
                previous&&previous->virtual_lease&&previous->capacity==capacity?
                previous->virtual_lease->arena:std::make_shared<BasicVirtualPool>(gpu,capacity)):nullptr),
        pool(basic_lease ? basic_lease->pool->buffer : virtual_lease?virtual_lease->arena->buffer:
            gpu.create_buffer<uint4>(size_t(capacity) * slot_words())),
        table(gpu.create_buffer<uint>(s.pages.size())),
        requests(gpu.create_buffer<uint>(s.pages.size())),
        request_epochs(gpu.create_buffer<uint>(
            std::max<size_t>(1u, s.pages.size()))),
        request_queue(gpu.create_buffer<uint>(std::max<size_t>(1u,
            std::min<size_t>(s.pages.size(), MAX_PAGE_REQUESTS_PER_FRAME)))),
        request_queue_count(gpu.create_buffer<uint>(1u)),
        request_queue_overflow(gpu.create_buffer<uint>(1u)),
        compact_requests(gpu.create_buffer<uint2>(std::max<size_t>(1u,
            std::min<size_t>(s.pages.size(), MAX_PAGE_REQUESTS_PER_FRAME)))),
        request_queue_capacity(narrow(std::max<size_t>(1u,
            std::min<size_t>(s.pages.size(), MAX_PAGE_REQUESTS_PER_FRAME)))),
        request_readback_event(gpu.create_event()),
        offsets(s.pages.size(), INVALID),
        resident_sizes(s.pages.size(),0u),
        encoded_sizes(packed_geometry?s.pages.size():0u,0u),
        priority(s.pages.size(), 0u),
        view_priority(s.pages.size(), 0u), near_priority(s.pages.size(), 0u),
        world_priority(s.pages.size(), 0u),
        resident_positions(s.pages.size(), INVALID),
        upload_staging(),
        table_updates(),
        pending_page_requests(),
        request_state(s.pages.size(), 0u),
        decode_future(),
        request_readback(request_queue_capacity, u2(0u, 0u)),
        free{{0, capacity}}
    {
        resident_pages.reserve(std::min<size_t>(s.pages.size(), capacity));
        initialize_basic_dependencies();
        if(s.basic_flat&&s.basic_virtual_pages&&env_enabled("NANITE_BASIC_PREDICTIVE_PREFETCH")&&
           s.basic_instance_bounds.size()<=1048576u&&
           !env_enabled("NANITE_BASIC_REFERENCE")&&!env_enabled("NANITE_BASIC_NO_LOD")) {
            basic_prefetch_source.resize(s.basic_instance_bounds.size(),INVALID);
            for(uint draw=0u;draw<s.basic_draws.size();++draw) {
                const auto &d=s.basic_draws[draw];
                if(d.source_draw!=draw)continue;
                for(uint id:d.instances) {
                    require(id<basic_prefetch_source.size(),"Invalid prefetch instance");
                    basic_prefetch_source[id]=draw;
                }
            }
            // Bound index overhead even for very large archives.
            if(s.basic_dag_groups.size()<=65536u) {
                for(const auto &g:s.basic_dag_groups) {
                    require(g.source<s.basic_draws.size()&&g.page<s.pages.size(),
                        "Invalid predictive DAG group");
                    basic_prefetch_dag[g.source].emplace_back(g.depth,g.page);
                }
                for(auto &[source,list]:basic_prefetch_dag) {
                    (void)source;
                    std::sort(list.begin(),list.end(),[](auto a,auto b){
                        return a.first==b.first?a.second<b.second:a.first>b.first;
                    });
                    list.erase(std::unique(list.begin(),list.end()),list.end());
                }
            }
        }
        if(basic_lease) {
            require(basic_lease->entries.size()==s.pages.size(),"Basic page lease mismatch");
            for(uint i=0u;i<s.pages.size();++i)
                mark_resident(i,basic_lease->entries[i]->slot);
            free.clear(); // the shared pool, not legacy residency, owns slots
            std::vector<uint> zeros(std::max<size_t>(1u,s.pages.size()),0u);
            stream << table.copy_from(offsets.data())
                   << requests.copy_from(zeros.data())
                   << request_epochs.copy_from(zeros.data())
                   << lcompute::synchronize();
            return;
        }
        last_view_requests.reserve(MAX_PAGE_REQUESTS_PER_FRAME);
        upload_staging.reserve(1024u);
        table_updates.reserve(8192u);
        pending_page_requests.reserve(request_queue_capacity);
        if(packed_geometry) {
            if(virtual_lease) {
                free.clear();
                std::fprintf(stderr,"[packed-pool] shared virtual arena %u MiB; transition reserve %.2f MiB\n",
                    pool_mib,double(virtual_lease->arena->transition_reserve)*sizeof(uint4)/1048576.);
            }
            uint64_t raw_bytes=0u,packed_bytes=0u;
            size_t roots=0u,reused_roots=0u;
            std::vector<std::pair<uint,uint>> publish_roots;
            constexpr size_t batch_units=4u*1024u*1024u/sizeof(uint4);
            std::vector<uint4> staging;staging.reserve(batch_units);
            uint batch_slot=0u;
            auto flush=[&] {
                if(staging.empty())return;
                stream << pool.view(batch_slot,staging.size()).copy_from(staging.data()) << lcompute::synchronize();
                staging.clear();
            };
            for(uint page=0u;page<s.pages.size();++page) {
                if(!pinned(page))continue;
                if(virtual_lease) {
                    const auto [slot,count]=virtual_lease->acquire_root(s.pages[page]);
                    if(slot!=INVALID) {
                        encoded_sizes[page]=count;
                        mark_resident(page,slot,count);
                        ++reused_roots;
                        continue;
                    }
                }
                auto payload=decode_geometry_page(s.pages[page],true);
                const uint count=narrow(payload.size());
                const bool wait_for_old=previous&&previous->virtual_lease&&
                    virtual_lease&&previous->virtual_lease->arena==virtual_lease->arena&&
                    &stream!=&runtime_stream;
                const uint slot=virtual_lease?virtual_lease->allocate_root(count,wait_for_old):allocate(count);
                require(slot!=INVALID,"Packed root geometry exceeds available page pool (including transition overlap)");
                encoded_sizes[page]=count;
                mark_resident(page,slot,count);
                if(virtual_lease&&s.pages[page].archive_id)publish_roots.emplace_back(page,slot);
                if(!staging.empty()&&(staging.size()+payload.size()>batch_units||
                    size_t(batch_slot)+staging.size()!=slot))flush();
                if(staging.empty())batch_slot=slot;
                staging.insert(staging.end(),payload.begin(),payload.end());
                raw_bytes+=uint64_t(s.pages[page].count)*WORDS_PER_CLUSTER*sizeof(uint4);
                packed_bytes+=uint64_t(payload.size())*sizeof(uint4);
                ++roots;
            }
            flush();
            // The final flush is synchronized on the upload stream, so
            // subsequent regions may safely retain these immutable ranges.
            if(virtual_lease)for(const auto &[page,slot]:publish_roots)
                virtual_lease->publish_root(s.pages[page],slot);
            std::vector<uint> zeros(std::max<size_t>(1u,s.pages.size()),0u);
            stream << table.copy_from(offsets.data())
                   << requests.copy_from(zeros.data())
                   << request_epochs.copy_from(zeros.data()) << lcompute::synchronize();
            std::fprintf(stderr,"[packed-pool] %zu new roots, %zu retained roots: %.2f MiB encoded vs %.2f MiB decoded; pool %u MiB\n",
                roots,reused_roots,double(packed_bytes)/1048576.,double(raw_bytes)/1048576.,pool_mib);
            return;
        }
        size_t root_slots = 0;

        for (const auto &p : s.pages)
            if (s.archive_backing ? p.world_pinned : p.pinned)
                root_slots += p.count;

        if (root_slots > capacity)
            throw std::runtime_error("Root geometry exceeds GPU pool");

        // Roots occupy one contiguous prefix of the pool. Decode batches
        // directly into their final packed layout instead of allocating and
        // submitting one upload command per pinned page.
        const auto root_begin = std::chrono::steady_clock::now();
        std::vector<uint> roots;
        for (uint i = 0; i < s.pages.size(); ++i) {
            if (!pinned(i)) continue;
            const uint slot = allocate(s.pages[i].count);
            require(slot != INVALID, "Root allocation failed");
            mark_resident(i, slot);
            roots.push_back(i);
        }
        if (s.load_progress) s.load_progress("Uploading root geometry", 0u, roots.size());
        constexpr size_t batch_words = (32u * 1024u * 1024u) / sizeof(uint4);
        for (size_t first = 0; first < roots.size();) {
            size_t end = first, count = 0u;
            while (end < roots.size()) {
                const size_t words = size_t(s.pages[roots[end]].count) * WORDS_PER_CLUSTER;
                if (end != first && words > batch_words - std::min(count, batch_words)) break;
                count += words;
                ++end;
            }
            const uint first_slot = offsets[roots[first]];
            std::vector<uint4> staging(count);
            auto decode = [&](size_t i) {
                const uint page = roots[i];
                const auto &p = s.pages[page];
                const size_t offset = size_t(offsets[page] - first_slot) * WORDS_PER_CLUSTER;
                const size_t words = size_t(p.count) * WORDS_PER_CLUSTER;
                require(offset <= staging.size() && words <= staging.size() - offset,
                        "Root staging range is invalid");
                if (nanite_meshopt_decodeVertexBuffer(staging.data() + offset,
                    words, sizeof(uint4), p.bytes_data(), p.bytes_size()) != 0)
                    throw std::runtime_error("Page decode failed");
            };
            const unsigned workers = count >= 262144u && end - first >= 8u
                ? std::clamp(std::thread::hardware_concurrency(), 1u, 4u) : 1u;
            if (workers == 1u) {
                for (size_t i = first; i < end; ++i) decode(i);
            } else {
                std::atomic<size_t> cursor{first};
                std::vector<std::future<void>> jobs;
                jobs.reserve(workers);
                for (unsigned w = 0; w < workers; ++w)
                    jobs.push_back(std::async(std::launch::async, [&] {
                        for (;;) {
                            const size_t i = cursor.fetch_add(1u, std::memory_order_relaxed);
                            if (i >= end) break;
                            decode(i);
                        }
                    }));
                std::exception_ptr failure;
                for (auto &job : jobs) {
                    try { job.get(); }
                    catch (...) { if (!failure) failure = std::current_exception(); }
                }
                if (failure) std::rethrow_exception(failure);
            }
            if (!staging.empty())
                stream << pool.view(size_t(first_slot) * WORDS_PER_CLUSTER,
                                    staging.size()).copy_from(staging.data())
                       << lcompute::synchronize();
            first = end;
            if (s.load_progress) s.load_progress("Uploading root geometry", first, roots.size());
        }
        std::vector<uint> zero_requests(
            std::max<size_t>(1u, s.pages.size()), 0u);
        stream << table.copy_from(offsets.data())
               << requests.copy_from(zero_requests.data())
               << request_epochs.copy_from(zero_requests.data())
               << lcompute::synchronize();
        std::fprintf(stderr, "[nanite] root upload %zu pages (%.1f MiB), pool %u MiB, %.1f ms\n",
            roots.size(), double(root_slots) * WORDS_PER_CLUSTER * sizeof(uint4) / (1024.0 * 1024.0),
            pool_mib, std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - root_begin).count());
    }

    uint allocate(uint n,bool detail=false)
    {
        if(virtual_lease)return virtual_lease->allocate(n,detail);
        for (size_t i = 0; i < free.size(); ++i)
        {
            if (free[i].count < n)
                continue;

            uint start = free[i].begin;

            free[i].begin += n;
            free[i].count -= n;

            if (!free[i].count)
                free.erase(free.begin() + i);

            return start;
        }

        return INVALID;
    }

    void release(uint page)
    {
        if (!pinned(page)) {
            const size_t erased = evictable_pages.erase(EvictionKey{
                priority[page], eviction_depth(page), page});
            require(erased == 1u,
                    "Resident page is missing from the eviction set");
        }
        const uint start = offsets[page];
        const uint count = resident_sizes[page];
        resident_sizes[page]=0u;
        if(virtual_lease)virtual_lease->retire(start);
        else {
        auto position = std::lower_bound(
            free.begin(), free.end(), start,
            [](const Run &run, uint value) { return run.begin < value; });
        size_t merged = size_t(position - free.begin());
        free.insert(position, Run{start, count});

        if (merged > 0u &&
            free[merged - 1u].begin + free[merged - 1u].count ==
                free[merged].begin) {
            free[merged - 1u].count += free[merged].count;
            free.erase(free.begin() + merged);
            --merged;
        }
        if (merged + 1u < free.size() &&
            free[merged].begin + free[merged].count ==
                free[merged + 1u].begin) {
            free[merged].count += free[merged + 1u].count;
            free.erase(free.begin() + merged + 1u);
        }

        }
        const uint resident_index = resident_positions[page];
        require(resident_index != INVALID &&
                    resident_index < resident_pages.size(),
                "Page residency index is inconsistent");
        const uint moved_page = resident_pages.back();
        resident_pages[resident_index] = moved_page;
        resident_positions[moved_page] = resident_index;
        resident_pages.pop_back();
        resident_positions[page] = INVALID;
        table_updates.push_back({page, INVALID});
        offsets[page] = INVALID;
    }

    bool can_admit(uint page, uint rank) const noexcept {
        const uint count = estimated_slots(page);
        if (count > capacity) return false;
        // A stable full pool with no lower-priority victim cannot admit
        // this page. Do not repeatedly decompress it just to discard it.
        if(virtual_lease) {
            if(virtual_lease->arena->can_allocate(count,true))return true;
            if(count>capacity-virtual_lease->arena->transition_reserve)return false;
        } else for (const auto &run : free)
            if (run.count >= count) return true;
        return can_replace(page,rank);
    }

    void refresh_priority(uint page)
    {
        uint next = std::max({view_priority[page], near_priority[page], world_priority[page]});
        if (next && scene.archive_backing && scene.pages[page].pinned)
            next |= 0x80000000u;
        const bool evictable = offsets[page] != INVALID && !pinned(page);
        if (evictable && priority[page] != next) {
            require(evictable_pages.erase({priority[page], eviction_depth(page), page}) == 1u,
                    "Resident page priority is inconsistent");
            evictable_pages.emplace(EvictionKey{next, eviction_depth(page), page});
        }
        priority[page] = next;
        if (next != 0u && offsets[page] == INVALID && request_state[page] == 0u &&
            can_admit(page, next)) {
            request_state[page] = 1u;
            pending_page_requests.push_back(page);
        }
    }

    void set_world_requests(std::vector<std::pair<uint, uint>> requested) {
        // Deduplicate shared pages and retain the strongest visible request.
        std::sort(requested.begin(), requested.end(), [](const auto &a, const auto &b) {
            return a.first == b.first ? a.second > b.second : a.first < b.first;
        });
        requested.erase(std::unique(requested.begin(), requested.end(),
            [](const auto &a, const auto &b) { return a.first == b.first; }), requested.end());
        bool unchanged = requested.size() == last_world_requests.size();
        if (unchanged) {
            for (size_t i = 0; i < requested.size(); ++i)
                if (requested[i].first != last_world_requests[i] ||
                    requested[i].second != world_priority[requested[i].first]) {
                    unchanged = false;
                    break;
                }
        }
        if (unchanged) {
            for (const auto &[page, rank] : requested) {
                (void)rank;
                if (offsets[page] == INVALID && request_state[page] == 0u)
                    refresh_priority(page);
            }
            return;
        }
        auto old = std::move(last_world_requests);
        last_world_requests.clear();
        last_world_requests.reserve(requested.size());
        for (uint page : old) world_priority[page] = 0u;
        for (const auto &[page, rank] : requested) {
            last_world_requests.push_back(page);
            world_priority[page] = rank;
        }
        for (uint page : old) refresh_priority(page);
        for (uint page : last_world_requests) refresh_priority(page);
    }
    void prefetch_basic(const nanite_camera &camera) {
        if(basic_prefetch_source.empty())return;
        if(++basic_prefetch_frames%8u!=1u)return;
        if(virtual_lease&&virtual_lease->arena->root_pressure()) {
            set_world_requests({});return;
        }
        const float chunk=scene.spatial_chunk_size;
        if(!(chunk>0.f)||!std::isfinite(chunk))return;
        const bool explicit_volume=camera.render_axes[0]>0.f&&camera.render_axes[1]>0.f&&camera.render_axes[2]>0.f;
        std::array<double,3> predicted{},motion{};
        double motion2=0.;
        for(unsigned k=0;k<3;++k) {
            const float p=explicit_volume?camera.render_center[k]:camera.position[k];
            if(!std::isfinite(p))return;
            predicted[k]=p;
            motion[k]=basic_prefetch_frames==1u?0.:double(p)-basic_prefetch_center[k];
            motion2+=motion[k]*motion[k];
            basic_prefetch_center[k]=p;
        }
        const double factor=motion2>0.?std::min(2.,double(chunk)/std::sqrt(motion2)):0.;
        for(unsigned k=0;k<3;++k)predicted[k]+=motion[k]*factor;
        // Walk a rotating bounded slice of the existing resident instance
        // directory. Never request data outside the active archive window.
        constexpr size_t scan_limit=4096u,source_limit=64u,page_limit=128u;
        constexpr uint64_t byte_limit=2u*1024u*1024u;
        std::map<uint,uint> candidates;
        const size_t count=basic_prefetch_source.size();
        for(size_t j=0u;j<std::min(count,scan_limit);++j) {
            const size_t id=basic_prefetch_cursor;
            basic_prefetch_cursor=(basic_prefetch_cursor+1u)%count;
            const uint source=basic_prefetch_source[id];
            if(source==INVALID)continue;
            const auto &b=scene.basic_instance_bounds[id];
            if(!std::isfinite(b.w)||b.w<0.f)continue;
            const double dx=double(b.x)-predicted[0],dy=double(b.y)-predicted[1],dz=double(b.z)-predicted[2];
            const double distance=std::max(0.,std::sqrt(dx*dx+dy*dy+dz*dz)-b.w);
            if(!std::isfinite(distance)||distance>2.*chunk)continue;
            const uint rank=distance<.5*chunk?3u:distance<chunk?2u:1u;
            if(auto it=candidates.find(source);it!=candidates.end())it->second=std::max(it->second,rank);
            else if(candidates.size()<source_limit)candidates.emplace(source,rank);
        }
        std::vector<std::pair<uint,uint>> ordered(candidates.begin(),candidates.end());
        std::sort(ordered.begin(),ordered.end(),[](auto a,auto b){
            return a.second==b.second?a.first<b.first:a.second>b.second;
        });
        std::map<uint,uint> requested;
        uint64_t bytes=0u;
        size_t examined=0u;
        auto exhausted=[&] {
            return examined>=32768u||requested.size()>=page_limit||bytes>=byte_limit;
        };
        auto request_missing=[&](uint page,uint rank) {
            ++examined;
            if(offsets[page]!=INVALID||pinned(page))return false;
            if(auto it=requested.find(page);it!=requested.end()) {
                it->second=std::max(it->second,rank);return true;
            }
            const uint64_t cost=uint64_t(scene.pages[page].count)*WORDS_PER_CLUSTER*sizeof(uint4);
            if(cost<=byte_limit-bytes) {
                requested.emplace(page,rank);bytes+=cost;
            }
            return true;
        };
        for(const auto &[source,rank]:ordered) {
            if(exhausted())break;
            const auto &d=scene.basic_draws[source];
            if(d.adaptive_source) {
                // Request complete coarser levels first. A fine page is
                // speculative only once all preceding levels are resident.
                auto found=basic_prefetch_dag.find(source);
                if(found==basic_prefetch_dag.end())continue;
                const auto &list=found->second;
                for(size_t begin=0u;begin<list.size()&&!exhausted();) {
                    const uint depth=list[begin].first;
                    bool missing=false;
                    size_t end=begin;
                    while(end<list.size()&&list[end].first==depth&&!exhausted()) {
                        missing=request_missing(list[end].second,rank)||missing;
                        ++end;
                    }
                    if(missing||exhausted())break;
                    begin=end;
                }
                continue;
            }
            if(d.cut_count<=1u)continue;
            for(uint cut=d.cut_count;cut-- >0u;) {
                const auto &level=scene.basic_draws[source+cut];
                if(level.kind!=0u)continue;
                bool missing=false;
                for(uint j=level.first_cluster;j<level.first_cluster+level.cluster_count;++j) {
                    if(exhausted())break;
                    missing=request_missing(scene.clusters[j].x,rank)||missing;
                }
                // Refine from coarse to fine and don't speculate on
                // descendants until this complete cut has arrived.
                if(missing||exhausted())break;
            }
            if(exhausted())break;
        }
        basic_prefetch_requests+=requested.size();
        set_world_requests(std::vector<std::pair<uint,uint>>(requested.begin(),requested.end()));
    }
    bool world_mesh_ready(uint mesh) const {
        const auto &a = scene.assets[mesh];
        for (const auto &level : a.root_group_levels)
            for (uint group : level)
                if (offsets[a.page_base + group] == INVALID) return false;
        return true;
    }
    void append_world_mesh_requests(uint mesh, uint rank,
                                    std::vector<std::pair<uint, uint>> &requested) const {
        const auto &a = scene.assets[mesh];
        for (const auto &level : a.root_group_levels)
            for (uint group : level) {
                const uint page = a.page_base + group;
                if (!pinned(page)) requested.emplace_back(page, rank);
            }
    }

    void prefetch_near(double x, double y, double z, float size)
    {
        // Prefetch a 3D sphere, not an infinitely tall column. Shared mesh
        // pages are requested once; visible screen-error requests win.
        std::vector<uint> mesh_priority(scene.assets.size(), 0u);
        auto request_mesh = [&](uint mesh, uint rank) {
            mesh_priority[mesh] = std::max(mesh_priority[mesh], rank);
        };
        auto box_rank = [&](float3 center,float3 extent) -> uint {
            const double dx=std::max(0.,std::abs(double(center.x)-x)-extent.x);
            const double dy=std::max(0.,std::abs(double(center.y)-y)-extent.y);
            const double dz=std::max(0.,std::abs(double(center.z)-z)-extent.z);
            const double d2=dx*dx+dy*dy+dz*dz;
            if (d2>4.*size*size) return 0u;
            return d2<.25*size*size ? 3u : d2<size*size ? 2u : 1u;
        };
        auto prefetch_part = [&](uint mesh,const std::array<float,12> &transform) {
            const auto &asset=scene.assets[mesh];
            float3 center,extent;
            transform_box(asset.bounds_center,asset.bounds_extent,transform,center,extent);
            const uint rank=box_rank(center,extent);
            if(rank)request_mesh(mesh,rank);
        };
        auto visit = [&](auto &self, uint id) -> void {
            const auto &chunk = scene.chunks[id];
            if (!chunk.has_bounds) return;
            const double dx = std::max({double(chunk.lo.x)-x, x-double(chunk.hi.x), 0.0});
            const double dy = std::max({double(chunk.lo.y)-y, y-double(chunk.hi.y), 0.0});
            const double dz = std::max({double(chunk.lo.z)-z, z-double(chunk.hi.z), 0.0});
            if (dx*dx+dy*dy+dz*dz > 4.*size*size) return;
            if (!chunk.world_children.empty()) {
                for (uint child : chunk.world_children) self(self, child);
                return;
            }
            if (scene.archive_backing && !scene.world_roots.empty()) {
                // In a cooked world the local cell's unique asset IDs are
                // sufficient to prefetch roots. Do not iterate millions of
                // individual foliage transforms on camera movement.
                const double distance2 = dx*dx+dy*dy+dz*dz;
                const uint rank = distance2 < .25*size*size ? 3u :
                    distance2 < size*size ? 2u : 1u;
                for (uint mesh : chunk.root_meshes_view()) request_mesh(mesh, rank);
                return;
            }
            for (const auto &instance : chunk.instances_view())
                prefetch_part(instance.mesh,instance.transform);
            for (const auto &instance : chunk.assemblies_view()) {
                const auto &assembly=scene.assemblies[instance.assembly];
                float3 center,extent;
                transform_box(assembly.bounds_center,assembly.bounds_extent,instance.transform,center,extent);
                if (!box_rank(center,extent)) continue;
                for (const auto &part : assembly.parts) {
                    std::array<float,12> transform;
                    compose_transform(instance.transform,part.transform,transform);
                    prefetch_part(part.mesh,transform);
                }
            }
        };
        if (scene.world_roots.empty()) {
            for (uint id = 0u; id < scene.chunks.size(); ++id) visit(visit, id);
        } else {
            for (uint root : scene.world_roots) visit(visit, root);
        }
        auto old = std::move(last_near_requests);
        last_near_requests.clear();
        for (uint page : old) near_priority[page] = 0u;
        for (size_t mesh = 0; mesh < mesh_priority.size(); ++mesh) {
            const uint rank = mesh_priority[mesh];
            if (!rank) continue;
            const auto &asset = scene.assets[mesh];
            for (size_t i = 0; i < asset.groups.size(); ++i) {
                const uint page = asset.page_base + uint(i);
                const auto &p = scene.pages[page];
                if (pinned(page) ||
                    (scene.archive_backing ? !p.pinned :
                     (!p.pinned && rank < 3u && p.depth == 0u))) continue;
                near_priority[page] = rank == 3u ? 0x40000000u :
                    rank == 2u ? 0x3f800000u : 0x3f000000u;
                last_near_requests.push_back(page);
            }
        }
        for (uint page : old) refresh_priority(page);
        for (uint page : last_near_requests) refresh_priority(page);
    }

    void mark_resident(uint page, uint slot,uint allocated=0u)
    {
        require(offsets[page] == INVALID &&
                    resident_positions[page] == INVALID,
                "Page is already marked resident");
        require(resident_pages.size() <
                    std::numeric_limits<uint>::max(),
                "Resident page list exceeds GPU indexing");
        offsets[page] = slot;
        resident_sizes[page]=allocated?allocated:scene.pages[page].count;
        resident_positions[page] = narrow(resident_pages.size());
        resident_pages.push_back(page);
        if (!pinned(page)) {
            const bool inserted = evictable_pages.emplace(EvictionKey{
                priority[page], eviction_depth(page), page}).second;
            require(inserted,
                    "Resident page is already in the eviction set");
        }
    }

    void queue_page_upload(uint page, uint slot, std::vector<uint4> &&words,
                           std::vector<uint> &upload_slots)
    {
        require(packed_geometry?(!words.empty()&&words.size()<=nanite_packed::worst_units(scene.pages[page].count)):
                    words.size()==size_t(scene.pages[page].count)*WORDS_PER_CLUSTER,
                "Decoded page has an invalid word count");
        const uint allocated=packed_geometry?narrow(words.size()):scene.pages[page].count;
        upload_staging.emplace_back(std::move(words));
        upload_slots.push_back(slot);
        mark_resident(page, slot,allocated);
        table_updates.push_back({page, slot});
    }

    void enqueue_requests(const uint2 *compact, uint compact_count)
    {
        if (scene.archive_backing && !reset_view_priorities) {
            for (uint i = 0u; i < compact_count; ++i) {
                const uint page = compact[i].x, requested = compact[i].y;
                if (page >= scene.pages.size() || requested == 0u) continue;
                if (view_priority[page] == 0u) last_view_requests.push_back(page);
                view_priority[page] = std::max(view_priority[page], requested);
                refresh_priority(page);
            }
            // Archive requests normally accumulate between priority resets.
            // Promote ancestors here as well, not only in the reset branch.
            if(!basic_dependencies.nodes.empty()) {
                const size_t promoted=basic_dependencies.propagate(view_priority,last_view_requests);
                basic_dependency_promotions+=promoted;
                if(promoted)for(uint page:last_view_requests)refresh_priority(page);
            }
            return;
        }
        reset_view_priorities = false;
        auto old = std::move(last_view_requests);
        last_view_requests.clear();
        for (uint page : old) view_priority[page] = 0u;
        for (uint i = 0u; i < compact_count; ++i) {
            const uint page = compact[i].x;
            if (page >= scene.pages.size() || compact[i].y == 0u) continue;
            if (view_priority[page] == 0u) last_view_requests.push_back(page);
            view_priority[page] = std::max(view_priority[page], compact[i].y);
        }
        // A visible fine-page request keeps its complete ancestor chain
        // at least equally important. Propagate before eviction bookkeeping.
        basic_dependency_promotions+=basic_dependencies.propagate(view_priority,last_view_requests);
        // Update only after the new priority set is complete, avoiding
        // transient zero priorities for pages requested in successive frames.
        for (uint page : old) refresh_priority(page);
        for (uint page : last_view_requests) refresh_priority(page);
    }

    void start_decode_job()
    {
        if (decode_future.valid() || !deferred_decoded.pages.empty() ||
            pending_page_requests.empty() || (virtual_lease&&virtual_lease->arena->root_pressure())) return;

        std::sort(pending_page_requests.begin(), pending_page_requests.end(),
            [&](uint a, uint b) {
                if (priority[a] != priority[b])
                    return priority[a] > priority[b];
                if(decode_depth(a)!=decode_depth(b))
                    return decode_depth(a)>decode_depth(b);
                return a<b;
            });

        constexpr size_t budget = 4u * 1024u * 1024u;
        size_t bytes = 0u;
        std::vector<uint2> decode_requests;
        std::vector<uint> deferred_requests;
        decode_requests.reserve(pending_page_requests.size());
        deferred_requests.reserve(pending_page_requests.size());
        for (uint page : pending_page_requests) {
            if (offsets[page] != INVALID || priority[page] == 0u ||
                !can_admit(page, priority[page])) {
                // Never change a resident priority without updating EvictionKey.
                request_state[page] = 0u;
                continue;
            }
            const uint count = scene.pages[page].count;
            const size_t size = size_t(count) * WORDS_PER_CLUSTER *
                                sizeof(uint4);
            if (estimated_slots(page) > capacity) {
                request_state[page] = 0u;
                priority[page] = 0u;
                continue;
            }
            if (bytes != 0u && bytes + size > budget) {
                deferred_requests.push_back(page);
                continue;
            }
            decode_requests.push_back(u2(page, priority[page]));
            request_state[page] = 2u;
            bytes += size;
        }
        pending_page_requests.swap(deferred_requests);
        if (decode_requests.empty()) return;

        const Scene *source = &scene;
        decode_future = std::async(std::launch::async,
            [source, packed=packed_geometry, requests = std::move(decode_requests)]() mutable {
                DecodedBatch batch;
                batch.pages.reserve(requests.size());
                for (uint2 request : requests) {
                    const auto &page = source->pages[request.x];
                    DecodedPage decoded{request.x,request.y,decode_geometry_page(page,packed)};
                    batch.pages.push_back(std::move(decoded));
                }
                return batch;
            });
    }

    void upload_decoded_pages(lcompute::CommandList &commands)
    {
        DecodedBatch batch;
        if(!deferred_decoded.pages.empty())
            batch.pages.swap(deferred_decoded.pages);
        else {
            if (!decode_future.valid() ||
                decode_future.wait_for(std::chrono::seconds(0)) !=
                    std::future_status::ready)
                return;
            batch=decode_future.get();
        }
        // Re-evaluate the current priorities after any fence wait or
        // camera movement, not the ranking from the old decode job.
        std::sort(batch.pages.begin(),batch.pages.end(),[&](const DecodedPage &a,const DecodedPage &b){
            if(priority[a.page]!=priority[b.page])return priority[a.page]>priority[b.page];
            if(decode_depth(a.page)!=decode_depth(b.page))
                return decode_depth(a.page)>decode_depth(b.page);
            return a.page<b.page;
        });
        std::vector<uint> upload_slots;
        upload_slots.reserve(batch.pages.size());
        for (auto &decoded : batch.pages) {
            const uint page = decoded.page;
            request_state[page] = 0u;
            if (offsets[page] != INVALID) continue;
            // A decode may finish after the player left its region.
            // Do not let stale work evict pages from the current view.
            if (priority[page] == 0u) {++decoded_stale_pages;continue;}
            decoded.priority = priority[page];
            const uint count = packed_geometry?narrow(decoded.words.size()):scene.pages[page].count;
            if(packed_geometry)encoded_sizes[page]=count;
            uint slot = allocate(count,true);
            while (slot == INVALID && can_replace(page,decoded.priority)) {
                release(evictable_pages.begin()->page);
                // Shared ranges cannot return to the global free list until
                // the stream fence completes; retry on subsequent requests.
                if(virtual_lease)break;
                slot = allocate(count,true);
            }
            if (slot != INVALID) {
                queue_page_upload(page,slot,std::move(decoded.words),upload_slots);
                ++decoded_admitted_pages;
            } else if(virtual_lease&&!virtual_lease->retired.empty()&&
                      count<=capacity-virtual_lease->arena->transition_reserve) {
                // A shared interval becomes reusable only after this
                // service batch's fence. Defer exactly this decoded page,
                // holding its request state so no duplicate decode starts.
                request_state[page]=2u;
                deferred_decoded.pages.push_back(std::move(decoded));
                ++decoded_retry_pages;
            }
            // No lower-priority victim or pending retirements: discard
            // the payload. A later visibility request may reconsider it.
        }

        // Finish potentially throwing CPU bookkeeping before recording GPU work.
        commands.reserve(commands.commands().size() + upload_slots.size() +
                         table_updates.size(), commands.callbacks().size());
        for (size_t i = 0; i < upload_slots.size(); ++i) {
            const auto &staged = upload_staging[i];
            commands << pool.view(size_t(upload_slots[i]) * slot_words(),
                                  staged.size()).copy_from(staged.data());
        }
        for (const auto &update : table_updates)
            commands << table.view(update.page, 1u)
                .copy_from(&update.slot);
        if (!table_updates.empty()) ++revision;
    }

    bool service_transition_pressure(lcompute::CommandList &commands) {
        if(!virtual_lease)return false;
        const uint needed=virtual_lease->arena->root_pressure();
        if(!needed)return false;
        // Never evict mandatory coarse cuts. Bound eviction work per
        // service call and let the existing readback fence retire ranges.
        uint64_t released=0u;
        size_t victims=0u;
        constexpr uint64_t budget=4u*1024u*1024u/sizeof(uint4);
        while(!evictable_pages.empty()&&victims<64u&&
              released<std::min<uint64_t>(needed,budget)&&
              virtual_lease->arena->root_pressure()) {
            const uint page=evictable_pages.begin()->page;
            released+=resident_sizes[page];
            release(page);++victims;
        }
        transition_evictions+=victims;
        commands.reserve(commands.commands().size()+table_updates.size(),commands.callbacks().size());
        for(const auto &update:table_updates)
            commands << table.view(update.page,1u).copy_from(&update.slot);
        if(!table_updates.empty())++revision;
        // Retain a completed decode batch until pressure clears. No new
        // decode job starts and no root allocation waits on the render thread.
        return true;
    }

    // The request copy is ordered on the render stream and polled on the next
    // service call. This keeps normal page servicing from synchronizing the
    // GPU just to read back the per-page priority array.
    bool service_async(
        const lcompute::Buffer<uint> *debug_counts = nullptr,
        const lcompute::Buffer<uint> *group_debug_counts = nullptr,
#if NANITE_DEBUG_TIMING
        PageServiceCpuTimings *cpu_timings = nullptr,
#endif
        uint64_t frame = 0u)
    {
        lcompute::CommandList service_commands;
        bool readback_ready = false;
        if (request_readback_pending)
        {
            const auto event_poll_begin =
#if NANITE_DEBUG_TIMING
                debug_clock::now();
#else
                std::chrono::steady_clock::time_point{};
#endif
            const bool completed = request_readback_event.is_completed(
                request_readback_fence);
#if NANITE_DEBUG_TIMING
            if (cpu_timings)
                cpu_timings->event_poll_ms =
                    debug_elapsed_ms(event_poll_begin);
#endif
            if (!completed)
                return false;
            request_readback_pending = false;
            debug_count_readback_frame = request_readback_frame;
            // This fence follows both the page uploads and their table
            // updates, so their host staging can now be reused safely.
            upload_staging.clear();
            table_updates.clear();
            if(virtual_lease)virtual_lease->reclaim();
#if NANITE_DEBUG_TIMING
            const auto upload_begin = debug_clock::now();
#endif
            // Consume request priorities before recording commands. A thrown
            // CPU invariant must not destroy a non-empty CommandList.
#if NANITE_DEBUG_TIMING
            const auto request_begin = debug_clock::now();
#endif
            enqueue_requests(
                request_readback.data(),
                std::min(request_count_readback, request_queue_capacity));
 #if NANITE_DEBUG_TIMING
            if (cpu_timings)
                cpu_timings->request_ms = debug_elapsed_ms(request_begin);
#endif
            if(!service_transition_pressure(service_commands))
                upload_decoded_pages(service_commands);
#if NANITE_DEBUG_TIMING
            if (cpu_timings)
                cpu_timings->upload_ms = debug_elapsed_ms(upload_begin);
#endif
            readback_ready = true;
        }

#if NANITE_DEBUG_TIMING
        const auto submit_begin = debug_clock::now();
#endif
        auto signal = request_readback_event.signal();
        auto fence = signal.fence;
        service_commands
            << compact_requests.view(0u, request_queue_capacity)
                   .copy_to(request_readback.data())
            << request_queue_count.copy_to(&request_count_readback)
            << request_queue_overflow.copy_to(&request_overflow_readback);
        if (debug_counts)
            service_commands << debug_counts->copy_to(
                debug_count_readback.data());
        if (group_debug_counts)
            service_commands << group_debug_counts->copy_to(
                group_debug_count_readback.data());
        stream << std::move(service_commands.commit()) << std::move(signal);
#if NANITE_DEBUG_TIMING
        if (cpu_timings)
            cpu_timings->submit_ms = debug_elapsed_ms(submit_begin);
#endif
        request_readback_fence = fence;
        request_readback_frame = frame;
        request_readback_pending = true;
        // The list is committed before scheduling the next CPU decode job.
#if NANITE_DEBUG_TIMING
        const auto decode_begin = debug_clock::now();
#endif
        start_decode_job();
#if NANITE_DEBUG_TIMING
        if (cpu_timings)
            cpu_timings->decode_ms = debug_elapsed_ms(decode_begin);
#endif
        return readback_ready;
    }

};

#include "nanite-basic-instances.inl"

// Resolution-dependent resources do not belong to an individual chunk
// snapshot. Only the published renderer writes them on the runtime stream.
struct BasicFrameTargets {
    const uint width,height,hzb_words;
    lcompute::Buffer<uint> depth,id,hzb;
    lcompute::Buffer<uint4> mip_info;
    lcompute::Image<uint> target;
    lcompute::DepthBuffer attachment;
    lcompute::Shader1D<> clear_shader,resolve_shader;
    lcompute::Shader2D<> hzb_base_shader;
    lcompute::Shader2D<uint> hzb_reduce_shader;
    static uint mip_words(uint w,uint h) {
        uint result=0u;
        do {
            w=(w+1u)/2u;h=(h+1u)/2u;
            result+=w*h;
        } while(w!=1u||h!=1u);
        return result;
    }
    BasicFrameTargets(lcompute::Device &gpu,lcompute::Stream &upload_stream,uint w,uint h):
        width(w),height(h),hzb_words(mip_words(w,h)),
        depth(gpu.create_buffer<uint>(size_t(w)*h)),
        id(gpu.create_buffer<uint>(size_t(w)*h)),
        hzb(gpu.create_buffer<uint>(hzb_words)),
        target(gpu.create_image<uint>(lcompute::PixelStorage::INT2,luisa::make_uint2(w,h),1u,false,true)),
        attachment(gpu.create_depth_buffer(lcompute::DepthFormat::D32,luisa::make_uint2(w,h))) {
        using namespace lcompute;
        std::vector<uint4> layout;
        uint offset=0u,mw=(width+1u)/2u,mh=(height+1u)/2u,scale=2u;
        for(;;) {
            layout.push_back(u4(offset,mw,mh,scale));offset+=mw*mh;
            if(mw==1u&&mh==1u)break;
            mw=(mw+1u)/2u;mh=(mh+1u)/2u;scale*=2u;
        }
        require(offset==hzb_words,"Invalid persistent HZB layout");
        mip_info=upload(gpu,upload_stream,layout);
        // All captured buffers and constants are frame-owned, never
        // renderer-local. Compile once per target size.
        clear_shader=gpu.compile<1>([&] {
            UInt i=dispatch_id().x;
            target->write(make_uint2(i%width,i/width),make_uint4(INVALID,FAR_DEPTH,0u,0u));
        });
        resolve_shader=gpu.compile<1>([&] {
            UInt i=dispatch_id().x;
            UInt4 value=target->read(make_uint2(i%width,i/width));
            id->write(i,value.x);depth->write(i,value.y);
        });
        hzb_base_shader=gpu.compile<2>([&] {
            UInt2 xy=dispatch_id().xy();
            UInt4 dst=mip_info->read(0u);
            if_((xy.x>=dst.y)|(xy.y>=dst.z),[&]{return_();});
            UInt value=0u;
            for(uint y=0;y<2u;++y)for(uint x=0;x<2u;++x) {
                UInt2 p=xy*2u+make_uint2(x,y);
                if_((p.x<width)&(p.y<height),[&]{value=max(value,target->read(p).y);});
            }
            hzb->write(xy.y*dst.y+xy.x,value);
        });
        hzb_reduce_shader=gpu.compile<2>([&](UInt level) {
            UInt4 src=mip_info->read(level-1u),dst=mip_info->read(level);
            UInt2 xy=dispatch_id().xy();
            if_((xy.x>=dst.y)|(xy.y>=dst.z),[&]{return_();});
            UInt value=0u;
            for(uint y=0;y<2u;++y)for(uint x=0;x<2u;++x) {
                UInt2 p=xy*2u+make_uint2(x,y);
                if_((p.x<src.y)&(p.y<src.z),[&]{
                    value=max(value,hzb->read(src.x+p.y*src.y+p.x));
                });
            }
            hzb->write(dst.x+xy.y*dst.y+xy.x,value);
        });
    }
};

#include "nanite-basic-setup-uploads.inl"
#include "nanite-basic-metadata.inl"
#include "nanite-basic-scratch.inl"
#include "nanite-basic-memory.inl"
#include "nanite-basic-bvh-slots.inl"
#include "nanite-basic-bvh-cache.inl"
#include "nanite-basic-bvh-topology.inl"

// Shared per-pixel visibility data
struct Visibility {
    BasicGpuInventory inventory;
    std::shared_ptr<const BasicBvhSlots> bvh_slots,previous_bvh_slots;
    std::shared_ptr<const BasicBvhTopology> bvh_topology,previous_bvh_topology;
    std::shared_ptr<const BasicBvhBoundsCache<float4>> bvh_bounds_cache,previous_bvh_bounds_cache;
    std::shared_ptr<BasicMetadataCache> metadata;
    std::shared_ptr<const BasicMetadataCache> previous_metadata;
    bool retain_visibility_tables{};
    std::shared_ptr<BasicScratch> scratch;
    std::shared_ptr<const BasicScratch> previous_scratch;
    std::shared_ptr<BasicFrameTargets> basic_frame;
    lcompute::Buffer<uint> depth;
    lcompute::Buffer<uint> id;
    lcompute::Buffer<uint> counts;
    lcompute::Buffer<uint> debug_counts;

    lcompute::Buffer<uint4> clusters;
    lcompute::Buffer<uint4> cluster_info;
    lcompute::Buffer<float4> cluster_bounds;

    std::shared_ptr<BasicInstanceLease> instance_lease;
    lcompute::Buffer<float4> transforms;
    lcompute::Buffer<float4> colors;
    uint capacity;
    uint64_t basic_submitted_triangles{},basic_visible_instances{};
    bool basic_stats_valid=false;
    std::vector<std::array<int64_t,3>> basic_visible_cells;

    Visibility(const Scene &s, lcompute::Device &gpu, lcompute::Stream &stream,
               uint pixels, uint shared_capacity = 0u,
               uint shared_transform_count = 0u,const Visibility *previous=nullptr,
               uint width=0u,uint height=0u) :
        previous_bvh_slots(s.basic_flat&&previous?previous->bvh_slots:nullptr),
        previous_bvh_topology(s.basic_flat&&previous?previous->bvh_topology:nullptr),
        previous_bvh_bounds_cache(s.basic_flat&&previous?previous->bvh_bounds_cache:nullptr),
        metadata(s.basic_flat&&(env_enabled("NANITE_BASIC_RETAIN_METADATA")||
            env_enabled("NANITE_BASIC_INCREMENTAL_GPU_TABLES"))?
            std::make_shared<BasicMetadataCache>():nullptr),
        previous_metadata(metadata&&previous?previous->metadata:nullptr),
        retain_visibility_tables(metadata&&!shared_capacity&&env_enabled("NANITE_BASIC_RETAIN_VISIBILITY_TABLES")),
        scratch(s.basic_flat&&env_enabled("NANITE_BASIC_RETAIN_SCRATCH")?std::make_shared<BasicScratch>():nullptr),
        previous_scratch(scratch&&previous?previous->scratch:nullptr),
        basic_frame(s.basic_flat&&width&&height&&
            (env_enabled("NANITE_BASIC_SHARED_FRAME_TARGETS")||env_enabled("NANITE_BASIC_SHARED_VIRTUAL_POOL"))?
            (previous&&previous->basic_frame&&previous->basic_frame->width==width&&previous->basic_frame->height==height?
                previous->basic_frame:std::make_shared<BasicFrameTargets>(gpu,stream,width,height)):nullptr),
        depth(basic_frame?basic_frame->depth:gpu.create_buffer<uint>(pixels)),
        id(basic_frame?basic_frame->id:gpu.create_buffer<uint>(pixels)),
        counts(gpu.create_buffer<uint>(4u)),
        debug_counts(gpu.create_buffer<uint>(38u)),
        clusters(retain_visibility_tables?lcompute::Buffer<uint4>{}:gpu.create_buffer<uint4>(std::max<size_t>(1u,
            shared_capacity ? shared_capacity : s.clusters.size()))),
        cluster_info(retain_visibility_tables?lcompute::Buffer<uint4>{}:gpu.create_buffer<uint4>(std::max<size_t>(1u,
            shared_capacity ? shared_capacity : s.cluster_info.size()))),
        cluster_bounds(retain_visibility_tables?lcompute::Buffer<float4>{}:gpu.create_buffer<float4>(std::max<size_t>(1u,
            shared_capacity ? shared_capacity : s.cluster_bounds.size()))),
        instance_lease(s.basic_flat&&env_enabled("NANITE_BASIC_PERSISTENT_INSTANCES")?
            make_basic_instance_lease(s,gpu,stream,previous&&previous->instance_lease?previous->instance_lease->pool:nullptr):nullptr),
        transforms(instance_lease?instance_lease->pool->transforms:gpu.create_buffer<float4>(std::max<size_t>(3u,
            shared_capacity ? size_t(shared_transform_count) * 3u :
                              s.transforms.size()))),
        colors(instance_lease?instance_lease->pool->colors:gpu.create_buffer<float4>(std::max<size_t>(1u,
            shared_capacity ? shared_transform_count : s.colors.size()))),
        capacity(shared_capacity ? shared_capacity :
            narrow(std::max<size_t>(1u, s.clusters.size())))
    {
        if(basic_frame&&previous&&basic_frame==previous->basic_frame)
            std::fprintf(stderr,"[basic] retained %ux%u frame targets and HZB storage\n",width,height);
        if (shared_capacity) return;
        std::vector<uint4> remapped_info;
        if(instance_lease&&!s.cluster_info.empty()) {
            remapped_info=s.cluster_info;
            for(auto &info:remapped_info) {
                require(info.y<instance_lease->slots.size(),"Invalid basic transform index");
                info.y=instance_lease->slots[info.y];
            }
        }
        const auto &info=instance_lease?remapped_info:s.cluster_info;
        if(retain_visibility_tables) {
            BasicSetupUploads batch(gpu,stream,env_enabled("NANITE_BASIC_BATCH_SETUP_UPLOADS"));
            auto table=[&]<class T>(const char *name,const std::vector<T> &values) {
                // Preserve exact capacity: the preview API exposes these
                // buffers directly. Only patch equal-sized allocations.
                return metadata->get(name,gpu,stream,values,previous_metadata.get(),
                    env_enabled("NANITE_BASIC_INCREMENTAL_GPU_TABLES"),&batch,false);
            };
            clusters=table("visibility_clusters",s.clusters);
            cluster_info=table("visibility_cluster_info",info);
            cluster_bounds=table("visibility_cluster_bounds",s.cluster_bounds);
            batch.flush();
        } else {
            if(!s.clusters.empty())stream << clusters.copy_from(s.clusters.data());
            if(!info.empty())stream << cluster_info.copy_from(info.data());
            if(!s.cluster_bounds.empty())stream << cluster_bounds.copy_from(s.cluster_bounds.data());
        }
        if (!instance_lease&&!s.transforms.empty())
            stream << transforms.copy_from(s.transforms.data());
        if (!instance_lease&&!s.colors.empty())
            stream << colors.copy_from(s.colors.data());
        stream << lcompute::synchronize();
    }
};

static lcompute::Float3 view_point(
    lcompute::Float3 p,
    lcompute::Float4 eye,
    lcompute::Float4 fwd,
    lcompute::Float4 right,
    lcompute::Float4 up)
{
    using namespace lcompute;

    Float3 d = p - eye.xyz();

    return make_float3(
        dot(d, right.xyz()),
        dot(d, up.xyz()),
        dot(d, fwd.xyz())
    );
}

static lcompute::Bool in_frustum(
    lcompute::Float4 b,
    lcompute::Float4 eye,
    lcompute::Float4 fwd,
    lcompute::Float4 right,
    lcompute::Float4 up)
{
    using namespace lcompute;

    Float3 p = view_point(b.xyz(), eye, fwd, right, up);
    Float r = b.w;

    return
        (p.z + r >= eye.w) &
        (abs(p.x) <= p.z*right.w + r*sqrt(1.f + right.w*right.w)) &
        (abs(p.y) <= p.z*up.w + r*sqrt(1.f + up.w*up.w));
}

struct CpuFrustum {
    const nanite_camera *camera;
    float tan_x;
    float tan_y;
    float radius_x;
    float radius_y;
    float streaming_radius;
};

static CpuFrustum make_cpu_frustum(
    const nanite_camera &camera, uint width, uint height,
    float streaming_radius)
{
    const float tan_x = camera.tan_half_fov_y *
                        float(width) / float(height);
    const float tan_y = camera.tan_half_fov_y;
    return {
        &camera,
        tan_x,
        tan_y,
        std::sqrt(1.f + tan_x * tan_x),
        std::sqrt(1.f + tan_y * tan_y),
        streaming_radius};
}

static bool sphere_in_frustum_cpu(const CpuFrustum &frustum, float4 sphere)
{
    const auto &camera = *frustum.camera;
    const float dx = sphere.x - camera.position[0];
    const float dy = sphere.y - camera.position[1];
    const float dz = sphere.z - camera.position[2];
    const float x = dx * camera.right[0] + dy * camera.right[1] +
                    dz * camera.right[2];
    const float y = dx * camera.up[0] + dy * camera.up[1] +
                    dz * camera.up[2];
    const float z = dx * camera.forward[0] + dy * camera.forward[1] +
                    dz * camera.forward[2];
    const float radius = sphere.w;
    if (z + radius < camera.near_plane ||
        std::abs(x) > z * frustum.tan_x + radius * frustum.radius_x ||
        std::abs(y) > z * frustum.tan_y + radius * frustum.radius_y)
        return false;
    if (frustum.streaming_radius > 0.f) {
        const float reach = frustum.streaming_radius + radius;
        if (dx * dx + dy * dy + dz * dz > reach * reach)
            return false;
    }
    return true;
}

static float projected_error_cpu(
    float4 sphere, float error, const nanite_camera &camera, uint height)
{
    const float dx = sphere.x - camera.position[0];
    const float dy = sphere.y - camera.position[1];
    const float dz = sphere.z - camera.position[2];
    const float distance = std::sqrt(dx * dx + dy * dy + dz * dz);
    const float denominator = std::max(
        distance - sphere.w, camera.near_plane);
    return std::min(error / denominator, 1.e30f) *
           (float(height) * .5f / camera.tan_half_fov_y);
}

static lcompute::Float projected_error(
    lcompute::Float4 b,
    lcompute::Float error,
    lcompute::Float4 eye,
    lcompute::Float4 up,
    uint height)
{
    using namespace lcompute;

    return min(
        error / max(length(b.xyz()-eye.xyz())-b.w, eye.w),
        1.e30f
    ) * (float(height) * .5f / up.w);
}

static lcompute::Float4 transformed_sphere(
    lcompute::Float4 sphere,
    lcompute::Float4 row0,
    lcompute::Float4 row1,
    lcompute::Float4 row2,
    lcompute::Float scale)
{
    using namespace lcompute;
    Float3 center = sphere.xyz();
    return make_float4(
        dot(row0.xyz(), center) + row0.w,
        dot(row1.xyz(), center) + row1.w,
        dot(row2.xyz(), center) + row2.w,
        sphere.w * scale);
}

static lcompute::Float3 transformed_axis(
    lcompute::Float3 axis,
    lcompute::Float4 row0,
    lcompute::Float4 row1,
    lcompute::Float4 row2)
{
    using namespace lcompute;
    Float3 world_axis = make_float3(
        dot(row0.xyz(), axis),
        dot(row1.xyz(), axis),
        dot(row2.xyz(), axis));
    return normalize(world_axis);
}

static lcompute::Bool backface_cone_culled(
    lcompute::Float4 sphere,
    lcompute::Float4 cone,
    lcompute::Float3 eye,
    lcompute::Float3 axis,
    lcompute::Bool transform_valid)
{
    using namespace lcompute;
    Float3 to_center = sphere.xyz() - eye;
    Float distance = length(to_center);
    Bool useful = cone.w < 1.f;
    Bool backface = dot(to_center, axis) >=
        cone.w * distance + sphere.w;
    return transform_valid & useful & backface & (distance > sphere.w);
}

struct RasterCameraConstants {
    float eye[4];
    float forward[4];
    float right[4];
    float up[4];
    uint32_t width;
    uint32_t height;
    uint32_t padding[2];
};

struct BasicRasterCameraConstants {
    RasterCameraConstants camera;
    float render_center[4];
    float render_inv_axes[4];
};
static_assert(sizeof(BasicRasterCameraConstants)==112u);

static std::shared_ptr<lcompute::NativeRasterShader>
create_hardware_raster_shader(
    lcompute::Device &gpu, bool indirect_base_instance, bool basic_cells=false,bool basic_voxels=false,bool compact_basic=false,bool packed_basic=false,bool instance_slots=false)
{
    using namespace lcompute;
    // The native raster programs bind all scene buffers at launch time.
    // Share an immutable program while any region still owns it; a weak
    // cache never keeps a shader (or its device) alive after shutdown.
    using ShaderKey=std::pair<lcompute::Device *,uint>;
    static std::mutex shader_mutex;
    static std::map<ShaderKey,std::weak_ptr<NativeRasterShader>> shader_cache;
    const uint variant=uint(indirect_base_instance)|(uint(basic_cells)<<1u)|
        (uint(basic_voxels)<<2u)|(uint(compact_basic)<<3u)|
        (uint(packed_basic)<<4u)|(uint(instance_slots)<<5u);
    std::unique_lock lock(shader_mutex);
    for(auto it=shader_cache.begin();it!=shader_cache.end();) {
        if(it->second.expired())it=shader_cache.erase(it);
        else ++it;
    }
    const ShaderKey key{&gpu,variant};
    if(auto it=shader_cache.find(key);it!=shader_cache.end())
        if(auto program=it->second.lock()) {
            std::fprintf(stderr,"[nanite] retained native raster shader variant %u\n",variant);
            return program;
        }
    std::string vertex_source = "#version 450\n#define NANITE_INDIRECT_BASE_INSTANCE ";
    vertex_source += indirect_base_instance ? "1\n" : "0\n";
    vertex_source += basic_cells ? "#define NANITE_BASIC_CELLS 1\n" : "#define NANITE_BASIC_CELLS 0\n";
    vertex_source += basic_voxels ? "#define NANITE_BASIC_VOXELS 1\n" : "#define NANITE_BASIC_VOXELS 0\n";
    vertex_source += compact_basic ? "#define NANITE_COMPACT_BASIC 1\n" : "#define NANITE_COMPACT_BASIC 0\n";
    vertex_source += packed_basic ? "#define NANITE_PACKED_BASIC 1\n" : "#define NANITE_PACKED_BASIC 0\n";
    vertex_source += instance_slots ? "#define NANITE_INSTANCE_SLOTS 1\n" : "#define NANITE_INSTANCE_SLOTS 0\n";
    vertex_source += R"(
layout(push_constant) uniform Camera {
    vec4 eye;
    vec4 forward;
    vec4 right;
    vec4 up;
    uint width;
    uint height;
    uvec2 padding;
#if NANITE_BASIC_CELLS
    vec4 render_center;
    vec4 render_inv_axes;
#endif
} camera;
layout(set = 0, binding = 0, std430) readonly buffer RasterClusters { uvec4 values[]; } raster_clusters;
layout(set = 0, binding = 4, std430) readonly buffer PagePool { uvec4 values[]; } page_pool;
layout(set = 0, binding = 5, std430) readonly buffer Transforms { vec4 values[]; } transforms;
#if NANITE_BASIC_CELLS
layout(set = 0, binding = 9, std430) readonly buffer BasicPageTable { uint values[]; } basic_pages;
#endif
#if NANITE_INSTANCE_SLOTS
layout(set = 0, binding = 12, std430) readonly buffer InstanceSlots { uint values[]; } instance_slots; 
#endif
#if !NANITE_INDIRECT_BASE_INSTANCE
layout(set = 0, binding = 8, std430) readonly buffer BucketOffsets { uint values[]; } bucket_offsets;
#endif
layout(location = 0) flat out uint visibility_id;
layout(location = 1) out float camera_z;
#if NANITE_BASIC_CELLS
layout(location = 2) out vec3 fragment_world;
#endif
#if NANITE_BASIC_VOXELS
layout(set=0,binding=10,std430) readonly buffer VoxelMeta { uint values[]; } voxel_meta;
layout(location=3) flat out uint brick_id;
layout(location=4) flat out vec3 brick_eye;
layout(location=5) out vec3 brick_point;
layout(location=6) flat out uint brick_transform;
#endif

#if NANITE_PACKED_BASIC
uint pool_word(uint address) {
    return page_pool.values[address >> 2u][address & 3u];
}
uint cluster_channel(uint start,uint channel,uint index) {
    if(pool_word(start)==0u)
        return pool_word(start+1u+(channel/4u*128u+index)*4u+channel%4u);
    uint header=start+1u+channel*3u;
    uint base=pool_word(header);
    uint width=pool_word(header+1u);
    if(width==0u)return base;
    uint bit=index*width;
    uint address=start+pool_word(header+2u)+(bit>>5u);
    uint shift=bit&31u;
    uint v=pool_word(address)>>shift;
    if(shift+width>32u)v|=pool_word(address+1u)<<(32u-shift);
    if(width<32u)v&=(1u<<width)-1u;
    return base+v;
}
#endif
void main() {
    uint triangle = uint(gl_VertexIndex) / 3u;
    uint corner = uint(gl_VertexIndex) % 3u;
#if NANITE_BASIC_CELLS
#if NANITE_COMPACT_BASIC
    uint bucket = triangle / 128u;
    triangle %= 128u;
    uint ref_index = 32u + 2u * (bucket_offsets.values[bucket] + uint(gl_InstanceIndex));
    uint raster_index = bucket_offsets.values[ref_index];
#else
    // Resolve the exact triangle stream from a compact run directory.
    // One run per cluster, one directory entry per 64 triangles. The
    // second directory entry bounds the search, even for tiny clusters.
    uint block = triangle >> 6u;
    uint lo = bucket_offsets.values[camera.padding.y + block];
    uint hi = bucket_offsets.values[camera.padding.y + block + 1u];
    while (lo < hi) {
        uint mid = lo + ((hi - lo + 1u) >> 1u);
        uint start = bucket_offsets.values[camera.padding.x + mid * 2u];
        if (start <= triangle) lo = mid;
        else hi = mid - 1u;
    }
    uint run = camera.padding.x + lo * 2u;
    uint raster_index = bucket_offsets.values[run + 1u];
    triangle -= bucket_offsets.values[run];
#endif
#else
#if NANITE_INDIRECT_BASE_INSTANCE
    uint raster_index = uint(gl_InstanceIndex);
#else
    uint raster_index = bucket_offsets.values[camera.padding.x] + uint(gl_InstanceIndex);
#endif
#endif
    uvec4 raster_cluster = raster_clusters.values[raster_index];
#if NANITE_BASIC_CELLS
#if NANITE_COMPACT_BASIC
    uint transform_index = bucket_offsets.values[ref_index + 1u];
#else
    uint transform_index = bucket_offsets.values[raster_cluster.y + uint(gl_InstanceIndex)];
#endif
#else
    uint transform_index = raster_cluster.y;
#endif
#if NANITE_BASIC_CELLS
    uint page_slot = basic_pages.values[raster_cluster.x];
#if NANITE_PACKED_BASIC
    uint page_address = page_slot * 4u;
#else
    uint page_address = (page_slot + raster_cluster.w) * 256u;
#endif
    bool missing = page_slot == 0xffffffffu;
#else
    uint page_address = raster_cluster.x;
    bool missing = raster_cluster.x == 0xffffffffu;
#endif
    if (missing || triangle >= raster_cluster.z) {
        gl_Position = vec4(0.0, 0.0, 2.0, 1.0);
        camera_z = 0.0;
        visibility_id = 0xffffffffu;
#if NANITE_BASIC_CELLS
        fragment_world = vec3(0.0);
#endif
#if NANITE_BASIC_VOXELS
        brick_id=0xffffffffu;brick_eye=vec3(0.0);brick_point=vec3(0.0);brick_transform=0u;
#endif
        return;
    }
#if NANITE_PACKED_BASIC
    uint cluster_address=page_address+pool_word(page_address+1u+raster_cluster.w);
    uint packed=cluster_channel(cluster_address,3u,triangle);
    uint vertex_index=(packed>>(corner*8u))&255u;
    vec3 local_position=uintBitsToFloat(uvec3(
        cluster_channel(cluster_address,0u,vertex_index),
        cluster_channel(cluster_address,1u,vertex_index),
        cluster_channel(cluster_address,2u,vertex_index)));
#else
    uint packed = page_pool.values[page_address + triangle].w;
    uint vertex_index = (packed >> (corner * 8u)) & 255u;
    vec3 local_position = uintBitsToFloat(
        page_pool.values[page_address + vertex_index].xyz);
#endif
#if NANITE_INSTANCE_SLOTS
    transform_index=instance_slots.values[transform_index];
#endif
    vec4 r0 = transforms.values[transform_index * 3u + 0u];
    vec4 r1 = transforms.values[transform_index * 3u + 1u];
    vec4 r2 = transforms.values[transform_index * 3u + 2u];
    vec3 world_position = vec3(
        dot(r0.xyz, local_position) + r0.w,
        dot(r1.xyz, local_position) + r1.w,
        dot(r2.xyz, local_position) + r2.w);
#if NANITE_BASIC_CELLS
    fragment_world = world_position;
#endif
#if NANITE_BASIC_VOXELS
    uint brick_base=voxel_meta.values[raster_index];
    brick_id=0xffffffffu;
    brick_eye=vec3(0.0);
    brick_point=local_position;
    brick_transform=transform_index;
    if(brick_base!=0xffffffffu) {
#if NANITE_PACKED_BASIC
        brick_id=brick_base+uint(uintBitsToFloat(cluster_channel(cluster_address,5u,vertex_index)));
#else
        brick_id=brick_base+uint(uintBitsToFloat(page_pool.values[page_address+128u+vertex_index].y));
#endif
        mat3 linear=transpose(mat3(r0.xyz,r1.xyz,r2.xyz));
        brick_eye=inverse(linear)*(camera.eye.xyz-vec3(r0.w,r1.w,r2.w));
    }
#endif
    vec3 delta = world_position - camera.eye.xyz;
    vec3 view_position = vec3(
        dot(delta, camera.right.xyz),
        dot(delta, camera.up.xyz),
        dot(delta, camera.forward.xyz));
    float z = view_position.z;
    camera_z = z;
#if NANITE_BASIC_CELLS
    visibility_id = raster_index * 128u + triangle;
#else
    visibility_id = raster_cluster.w + triangle;
#endif
    gl_Position = vec4(
        view_position.x / camera.right.w,
        -view_position.y / camera.up.w,
        z - camera.eye.w,
        z);
}
)";
    std::string pixel_source = "#version 450\n";
    pixel_source += basic_cells ? "#define NANITE_BASIC_CELLS 1\n" : "#define NANITE_BASIC_CELLS 0\n";
    pixel_source += basic_voxels ? "#define NANITE_BASIC_VOXELS 1\n" : "#define NANITE_BASIC_VOXELS 0\n";
    pixel_source += R"(
layout(push_constant) uniform Camera {
    vec4 eye;
    vec4 forward;
    vec4 right;
    vec4 up;
    uint width;
    uint height;
    uvec2 padding;
#if NANITE_BASIC_CELLS
    vec4 render_center;
    vec4 render_inv_axes;
#endif
} camera;
layout(location = 0) flat in uint visibility_id;
layout(location = 1) in float camera_z;
layout(location = 0) out uvec2 output_visibility;
#if NANITE_BASIC_CELLS
layout(location = 2) in vec3 fragment_world;
#else
layout(early_fragment_tests) in;
#endif
#if NANITE_BASIC_VOXELS
layout(set=0,binding=11,std430) readonly buffer VoxelBricks { uvec4 values[]; } voxel_bricks;
layout(set=0,binding=5,std430) readonly buffer Transforms { vec4 values[]; } transforms;
layout(location=3) flat in uint brick_id;
layout(location=4) flat in vec3 brick_eye;
layout(location=5) in vec3 brick_point;
layout(location=6) flat in uint brick_transform;

// Intersect three directional coverage patches in each visited voxel.
// No solid box surface is ever written to the visibility buffer.
bool trace_brick(out vec3 world_hit) {
    vec4 box=uintBitsToFloat(voxel_bricks.values[brick_id*17u]);
    vec3 lo=box.xyz,hi=lo+vec3(box.w*4.0);
    vec3 ray=brick_eye,dir=normalize(brick_point-brick_eye);
    float t0=0.0,t1=1.0e30;
    for(int k=0;k<3;++k) {
        if(abs(dir[k])<1.0e-8) {
            if(ray[k]<lo[k]||ray[k]>hi[k])return false;
        } else {
            float a=(lo[k]-ray[k])/dir[k],b=(hi[k]-ray[k])/dir[k];
            t0=max(t0,min(a,b));t1=min(t1,max(a,b));
        }
    }
    if(t1<=t0)return false;
    float epsilon=box.w*1.0e-5;
    ivec3 c=clamp(ivec3(floor((ray+dir*min(t0+epsilon,(t0+t1)*0.5)-lo)/box.w)),ivec3(0),ivec3(3));
    ivec3 step=ivec3(sign(dir));
    vec3 next=vec3(1.0e30),stride=vec3(1.0e30);
    for(int k=0;k<3;++k)if(abs(dir[k])>=1.0e-8) {
        float plane=lo[k]+float(c[k]+(step[k]>0?1:0))*box.w;
        next[k]=(plane-ray[k])/dir[k];stride[k]=abs(box.w/dir[k]);
    }
    float enter=t0;
    for(int iter=0;iter<13;++iter) {
        if(any(lessThan(c,ivec3(0)))||any(greaterThan(c,ivec3(3))))break;
        float exit=min(t1,min(next.x,min(next.y,next.z)));
        uint i=uint((c.z*4+c.y)*4+c.x);
        uint cov=voxel_bricks.values[brick_id*17u+1u+i/4u][i%4u];
        if(cov!=0u) {
            vec3 center=lo+(vec3(c)+0.5)*box.w;
            float best=1.0e30;
            for(int axis=0;axis<3;++axis) {
                uint coverage=(cov>>uint(axis*8))&255u;
                if(coverage==0u||abs(dir[axis])<1.0e-8)continue;
                float t=(center[axis]-ray[axis])/dir[axis];
                if(t<enter-epsilon||t>exit+epsilon)continue;
                vec3 delta=abs(ray+dir*t-center);
                float half_width=0.5*box.w*sqrt(float(coverage)/255.0);
                if(delta[(axis+1)%3]<=half_width&&delta[(axis+2)%3]<=half_width)best=min(best,t);
            }
            if(best<1.0e29) {
                vec3 hit=ray+dir*best;
                vec4 r0=transforms.values[brick_transform*3u];
                vec4 r1=transforms.values[brick_transform*3u+1u];
                vec4 r2=transforms.values[brick_transform*3u+2u];
                world_hit=vec3(dot(r0.xyz,hit)+r0.w,dot(r1.xyz,hit)+r1.w,dot(r2.xyz,hit)+r2.w);
                return true;
            }
        }
        if(exit>=t1)break;
        for(int k=0;k<3;++k)if(next[k]<=exit+epsilon){c[k]+=step[k];next[k]+=stride[k];}
        enter=exit;
    }
    return false;
}
#endif

void main() {
    float z=camera_z;
#if NANITE_BASIC_CELLS
    vec3 world=fragment_world;
#endif
#if NANITE_BASIC_VOXELS
    gl_FragDepth=gl_FragCoord.z;
    if(brick_id!=0xffffffffu) {
        if(!trace_brick(world))discard;
        z=dot(world-camera.eye.xyz,camera.forward.xyz);
        if(z<=camera.eye.w)discard;
        gl_FragDepth=clamp(1.0-camera.eye.w/z,0.0,1.0);
    }
#endif
#if NANITE_BASIC_CELLS
    // Clip the actual triangle/voxel surface in continuous world space.
    // The streamed cell halo never becomes visible merely by being resident.
    vec3 q = (world - camera.render_center.xyz) * camera.render_inv_axes.xyz;
    if (dot(q,q) > 1.0) discard;
#endif
    output_visibility = uvec2(visibility_id, floatBitsToUint(z));
}
)";

    auto ext = gpu.extension<NativeShaderExt>();
    if (!ext)
        throw std::runtime_error(
            "The selected LuisaCompute backend has no native graphics shader extension");

    NativeRasterShaderCompileInfo info;
    info.vertex.language = NativeShaderLanguage::GLSL;
    info.vertex.source = vertex_source;
    info.vertex.entry_point = "main";
    info.vertex.push_constant_size = basic_cells ? sizeof(BasicRasterCameraConstants) : sizeof(RasterCameraConstants);
    info.pixel.language = NativeShaderLanguage::GLSL;
    info.pixel.source = pixel_source;
    info.pixel.entry_point = "main";
    info.pixel.push_constant_size = basic_cells ? sizeof(BasicRasterCameraConstants) : sizeof(RasterCameraConstants);

    auto compiled = ext->compile_raster(info);
    if (!compiled.ok())
        throw std::runtime_error(std::string(
            "Nanite hardware raster shader compilation failed: ") +
            compiled.error.c_str());

    auto metadata = ext->load_raster(compiled);
    if (!metadata.valid())
        throw std::runtime_error(
            "Nanite hardware raster shader could not be loaded");
    auto program=std::make_shared<NativeRasterShader>(*ext,std::move(metadata));
    shader_cache[key]=program;
    return program;
}

#if NANITE_DEBUG_TIMING
struct IndexedBenchmarkInstance {
    uint mesh;
    uint instance;
};

struct IndexedBenchmarkResources {
    std::shared_ptr<lcompute::NativeRasterShader> shader;
    std::vector<lcompute::Buffer<float4>> positions;
    std::vector<lcompute::Buffer<uint>> indices;
    std::vector<IndexedBenchmarkInstance> instances;
    lcompute::Buffer<float4> transforms;
    lcompute::Buffer<uint> depth;
    lcompute::Buffer<uint> id;
    lcompute::DepthBuffer depth_attachment;
    lcompute::MeshFormat mesh_format;
};

static std::shared_ptr<lcompute::NativeRasterShader>
create_indexed_benchmark_shader(lcompute::Device &gpu)
{
    using namespace lcompute;
    constexpr char vertex_source[] = R"(
#version 450
layout(push_constant) uniform Camera {
    vec4 eye;
    vec4 forward;
    vec4 right;
    vec4 up;
    uint width;
    uint height;
    uvec2 padding;
} camera;
layout(set = 0, binding = 0, std430) readonly buffer Transforms { vec4 values[]; } transforms;
layout(location = 0) in vec4 local_position;
layout(location = 1) out float camera_z;

void main() {
    uint instance_id = uint(gl_InstanceIndex);
    vec4 r0 = transforms.values[instance_id * 3u + 0u];
    vec4 r1 = transforms.values[instance_id * 3u + 1u];
    vec4 r2 = transforms.values[instance_id * 3u + 2u];
    vec3 world_position = vec3(
        dot(r0.xyz, local_position.xyz) + r0.w,
        dot(r1.xyz, local_position.xyz) + r1.w,
        dot(r2.xyz, local_position.xyz) + r2.w);
    vec3 delta = world_position - camera.eye.xyz;
    vec3 view_position = vec3(
        dot(delta, camera.right.xyz),
        dot(delta, camera.up.xyz),
        dot(delta, camera.forward.xyz));
    camera_z = view_position.z;
    gl_Position = vec4(
        view_position.x / camera.right.w,
        -view_position.y / camera.up.w,
        view_position.z - camera.eye.w,
        view_position.z);
}
)";
    constexpr char pixel_source[] = R"(
#version 450
layout(push_constant) uniform Camera {
    vec4 eye;
    vec4 forward;
    vec4 right;
    vec4 up;
    uint width;
    uint height;
    uvec2 padding;
} camera;
layout(set = 0, binding = 1, std430) buffer OutputDepth { uint values[]; } output_depth;
layout(set = 0, binding = 2, std430) buffer OutputId { uint values[]; } output_id;
layout(location = 0) flat in uint primitive_id;
layout(location = 1) in float camera_z;
layout(early_fragment_tests) in;

void main() {
    uvec2 pixel_xy = uvec2(gl_FragCoord.xy);
    uint pixel = pixel_xy.y * camera.width + pixel_xy.x;
    output_depth.values[pixel] = floatBitsToUint(camera_z);
    output_id.values[pixel] = uint(gl_PrimitiveID);
}
)";

    auto ext = gpu.extension<NativeShaderExt>();
    if (!ext)
        throw std::runtime_error(
            "The selected backend has no native graphics shader extension");

    NativeRasterShaderCompileInfo info;
    info.vertex.language = NativeShaderLanguage::GLSL;
    info.vertex.source = vertex_source;
    info.vertex.entry_point = "main";
    info.vertex.push_constant_size = sizeof(RasterCameraConstants);
    info.pixel.language = NativeShaderLanguage::GLSL;
    info.pixel.source = pixel_source;
    info.pixel.entry_point = "main";
    info.pixel.push_constant_size = sizeof(RasterCameraConstants);
    auto compiled = ext->compile_raster(info);
    if (!compiled.ok())
        throw std::runtime_error(std::string(
            "Conventional indexed benchmark shader compilation failed: ") +
            compiled.error.c_str());
    auto metadata = ext->load_raster(compiled);
    if (!metadata.valid())
        throw std::runtime_error(
            "Conventional indexed benchmark shader could not be loaded");
    return std::make_shared<NativeRasterShader>(*ext, std::move(metadata));
}
#endif

struct SharedGpuData {
    std::vector<uint4> mesh_info;
    std::vector<float4> mesh_colors;
    std::vector<uint2> mesh_root_group_ranges;
    std::vector<uint2> mesh_root_cut_sizes;
    std::vector<uint> mesh_root_groups;
#if NANITE_DEBUG_TIMING
    std::vector<uint4> instances;
#endif
    std::vector<uint4> groups;
    std::vector<float4> group_bounds;
    std::vector<float> group_errors;
    std::vector<uint> parents;
    std::vector<uint> group_children;
    std::vector<uint2> group_children_ranges;
    std::vector<uint2> group_cluster_ranges;
    std::vector<uint4> clusters;
    std::vector<uint4> cluster_info;
    std::vector<float4> cluster_bounds;
    std::vector<float4> cluster_cones;
    std::vector<float4> assembly_part_transforms;
    std::vector<float4> assembly_part_bounds;
    std::vector<uint4> assembly_part_info;
    std::vector<uint4> assembly_info;
    std::vector<uint2> assembly_group_state_counts;
    std::vector<uint> assembly_proxy_only;
    std::vector<float4> assembly_bounds;
    std::vector<float> assembly_proxy_source_errors;
#if NANITE_DEBUG_TIMING
    std::vector<float4> transforms;
#endif
    std::vector<float4> chunk_bounds;
    std::vector<SpatialChunkRef> spatial_chunk_index;
    float spatial_chunk_size{};
    uint instance_count{};
    uint chunk_count{};
    uint max_levels{};
};

static void require(bool condition, const char *message);
static void unpack_transform(const ChunkInstance &instance, float m[16]);

static SharedGpuData build_shared_gpu_data(const Scene &scene)
{
    SharedGpuData data;
    uint max_levels = 0u;

    for (uint mesh = 0u; mesh < scene.assets.size(); ++mesh) {
        const auto &asset = scene.assets[mesh];
        uint group_base = narrow(data.groups.size());
        uint cluster_base = narrow(data.clusters.size());
        max_levels = std::max(max_levels, narrow(asset.group_levels.size()));

        for (uint local = 0u; local < asset.groups.size(); ++local) {
            const auto &group = asset.groups[local];
            uint parent_offset = narrow(data.parents.size());
            for (uint parent : asset.parents[local])
                data.parents.push_back(group_base + parent);
            data.groups.push_back(u4(
                asset.page_base + local, parent_offset,
                narrow(asset.parents[local].size()), uint(group.depth)));
            data.group_bounds.push_back(f4(
                group.simplified.center[0], group.simplified.center[1],
                group.simplified.center[2], group.simplified.radius));
            data.group_errors.push_back(group.simplified.error);
        }

        for (const auto &cluster : asset.clusters) {
            uint group = group_base + cluster.page;
            uint refined = cluster.refined == INVALID ? INVALID :
                group_base + cluster.refined;
            data.clusters.push_back(u4(
                asset.page_base + cluster.page, cluster.local,
                group, refined));
            data.cluster_info.push_back(u4(
                cluster.triangles, asset.material,
                uint(asset.groups[cluster.page].depth), 0u));
            data.cluster_bounds.push_back(f4(
                cluster.bounds.center[0], cluster.bounds.center[1],
                cluster.bounds.center[2], cluster.bounds.radius));
            data.cluster_cones.push_back(cluster.cone);
        }

        std::vector<uint> cluster_counts(asset.groups.size(), 0u);
        for (const auto &cluster : asset.clusters) {
            require(cluster.page < cluster_counts.size(),
                    "Cluster references an invalid shared group");
            ++cluster_counts[cluster.page];
        }
        uint64_t root_clusters = 0u, root_groups = 0u;
        for (const auto &roots : asset.root_group_levels)
            for (uint root : roots) { root_clusters += cluster_counts.at(root); ++root_groups; }
        data.mesh_root_cut_sizes.push_back(u2(narrow(root_clusters), narrow(root_groups)));
        uint cluster_offset = cluster_base;
        for (uint local = 0u; local < asset.groups.size(); ++local) {
            data.group_cluster_ranges.push_back(
                u2(cluster_offset, cluster_counts[local]));
            cluster_offset += cluster_counts[local];
        }
        require(cluster_offset == data.clusters.size(),
                "Shared cluster groups are not contiguous");

        std::vector<std::vector<uint>> local_children(asset.groups.size());
        for (uint child = 0u; child < asset.parents.size(); ++child)
            for (uint parent : asset.parents[child])
                local_children[parent].push_back(child);
        for (uint parent = 0u; parent < local_children.size(); ++parent) {
            uint begin = narrow(data.group_children.size());
            for (uint child : local_children[parent])
                data.group_children.push_back(group_base + child);
            data.group_children_ranges.push_back(u2(
                begin, narrow(data.group_children.size()) - begin));
        }

        data.mesh_info.push_back(u4(
            group_base, narrow(asset.groups.size()),
            cluster_base, narrow(asset.clusters.size())));
        data.mesh_colors.push_back(asset.color);

    }

    for (const auto &assembly : scene.assemblies) {
        auto append_parts = [&](const std::vector<AssemblyPart> &parts) {
            const uint part_begin = narrow(data.assembly_part_info.size());
            uint group_offset = 0u;
            for (const auto &part : parts) {
                require(part.gpu_index ==
                            data.assembly_part_transforms.size() / 3u,
                        "Shared assembly part IDs are not dense");
                data.assembly_part_info.push_back(u4(
                    part.mesh, part.cone_valid, group_offset, 0u));
                const uint part_group_count = narrow(
                    scene.assets[part.mesh].groups.size());
                require(part_group_count <=
                            std::numeric_limits<uint>::max() - group_offset,
                        "Assembly hierarchy state count overflow");
                group_offset += part_group_count;
                for (uint row = 0u; row < 3u; ++row)
                    data.assembly_part_transforms.push_back(f4(
                        part.transform[row * 4u + 0u],
                        part.transform[row * 4u + 1u],
                        part.transform[row * 4u + 2u],
                        part.transform[row * 4u + 3u]));
                data.assembly_part_bounds.push_back(f4(
                    part.bounds_center.x, part.bounds_center.y,
                    part.bounds_center.z,
                    std::sqrt(part.bounds_extent.x * part.bounds_extent.x +
                              part.bounds_extent.y * part.bounds_extent.y +
                              part.bounds_extent.z * part.bounds_extent.z)));
            }
            return std::pair{part_begin, group_offset};
        };
        const auto [part_begin, group_offset] = append_parts(assembly.parts);
        const auto [proxy_begin, proxy_group_offset] =
            append_parts(assembly.proxy_parts);
        require(group_offset == assembly.group_state_count,
                "Assembly hierarchy state count is inconsistent");
        require(proxy_group_offset == assembly.proxy_group_state_count,
                "Assembly proxy state count is inconsistent");
        data.assembly_info.push_back(u4(
            part_begin, narrow(assembly.parts.size()),
            proxy_begin, narrow(assembly.proxy_parts.size())));
        data.assembly_group_state_counts.push_back(u2(
            assembly.group_state_count, assembly.proxy_group_state_count));
        data.assembly_proxy_only.push_back(uint(assembly.proxy_only));
        data.assembly_bounds.push_back(f4(
            assembly.bounds_center.x, assembly.bounds_center.y,
            assembly.bounds_center.z,
            std::sqrt(assembly.bounds_extent.x * assembly.bounds_extent.x +
                      assembly.bounds_extent.y * assembly.bounds_extent.y +
                      assembly.bounds_extent.z * assembly.bounds_extent.z)));
        data.assembly_proxy_source_errors.push_back(
            assembly.proxy_source_error);
    }
    require(data.assembly_part_transforms.size() / 3u ==
                scene.shared_assembly_part_count,
            "Shared assembly part table has an inconsistent size");

    data.max_levels = max_levels;
    data.mesh_root_group_ranges.resize(
        scene.assets.size() * size_t(max_levels), u2(0u, 0u));
    for (uint mesh = 0u; mesh < scene.assets.size(); ++mesh) {
        const auto &asset = scene.assets[mesh];
        for (uint depth = 0u;
             depth < std::min<uint>(max_levels,
                                    narrow(asset.root_group_levels.size()));
             ++depth) {
            const uint begin = narrow(data.mesh_root_groups.size());
            for (uint local_group : asset.root_group_levels[depth])
                data.mesh_root_groups.push_back(local_group);
            data.mesh_root_group_ranges[size_t(mesh) * max_levels + depth] =
                u2(begin, narrow(data.mesh_root_groups.size()) - begin);
        }
    }
    data.spatial_chunk_size = scene.spatial_chunk_size;
    data.spatial_chunk_index.reserve(scene.spatial_chunks.size());
    for (const auto &[cell, id] : scene.spatial_chunks)
        data.spatial_chunk_index.push_back({cell, id});
    require(scene.shared_instance_count <=
                std::numeric_limits<size_t>::max() / 3u,
            "Shared transform table size overflow");
    data.instance_count = narrow(scene.shared_instance_count);

    for (uint chunk_id = 0u; chunk_id < scene.chunks.size(); ++chunk_id) {
        const auto &chunk = scene.chunks[chunk_id];
        float4 bounds = f4(0.f, 0.f, 0.f, 0.f);
        if (chunk.has_bounds) {
            float3 center = (chunk.lo + chunk.hi) * .5f;
            float3 extent = (chunk.hi - chunk.lo) * .5f;
            bounds = f4(center.x, center.y, center.z,
                std::sqrt(extent.x * extent.x + extent.y * extent.y +
                          extent.z * extent.z));
        }
        data.chunk_bounds.push_back(bounds);
        ++data.chunk_count;
    }

#if NANITE_DEBUG_TIMING
    if (indexed_benchmark_requested()) {
        for (uint chunk_id = 0u; chunk_id < scene.chunks.size(); ++chunk_id) {
            const auto &chunk = scene.chunks[chunk_id];
            for (const auto &instance : chunk.instances_view()) {
                float transform[16];
                unpack_transform(instance, transform);
                data.instances.push_back(u4(
                    instance.mesh, 0u,
                    uint(transform_supports_cone_culling(transform)), chunk_id));
                for (uint row = 0u; row < 3u; ++row)
                    data.transforms.push_back(f4(
                        transform[row], transform[row + 4u],
                        transform[row + 8u], transform[row + 12u]));
            }
        }
    }
#endif
    return data;
}

static void unpack_transform(const ChunkInstance &instance, float m[16])
{
    for (int row = 0; row < 3; ++row) {
        m[row] = instance.transform[row * 4 + 0];
        m[row + 4] = instance.transform[row * 4 + 1];
        m[row + 8] = instance.transform[row * 4 + 2];
        m[row + 12] = instance.transform[row * 4 + 3];
    }
    m[3] = m[7] = m[11] = 0.f;
    m[15] = 1.f;
}

static bool has_shared_instances(const Scene &scene)
{
    for (const auto &chunk : scene.chunks)
        if (!chunk.instances_view().empty() || !chunk.assemblies_view().empty()) return true;
    return false;
}

static bool inverse_transpose_normal_matrix(
    const std::array<float, 12> &m, float result[9]) noexcept {
    const float a = m[0], b = m[1], c = m[2];
    const float d = m[4], e = m[5], f = m[6];
    const float g = m[8], h = m[9], i = m[10];
    const float c00 = e * i - f * h;
    const float c01 = f * g - d * i;
    const float c02 = d * h - e * g;
    const float c10 = c * h - b * i;
    const float c11 = a * i - c * g;
    const float c12 = b * g - a * h;
    const float c20 = b * f - c * e;
    const float c21 = c * d - a * f;
    const float c22 = a * e - b * d;
    const float determinant = a * c00 + b * c01 + c * c02;
    if (!std::isfinite(determinant) || std::abs(determinant) < 1.e-20f)
        return false;
    const float orientation = std::copysign(1.f, determinant) / determinant;
    const float values[9] = {
        c00, c01, c02,
        c10, c11, c12,
        c20, c21, c22};
    for (uint j = 0u; j < 9u; ++j) {
        result[j] = values[j] * orientation;
        if (!std::isfinite(result[j])) return false;
    }
    return true;
}

// Sloppy simplification can erase disconnected foliage even when its
// positional error is small. Check projected area along all principal
// axes and referenced bounds, separately for every material group.
// This is a conservative screening heuristic, not a visibility proof.
struct ProxyCoverage {
    std::array<double, 3> area{};
    std::array<double, 3> lo{
        std::numeric_limits<double>::infinity(),
        std::numeric_limits<double>::infinity(),
        std::numeric_limits<double>::infinity()};
    std::array<double, 3> hi{
        -std::numeric_limits<double>::infinity(),
        -std::numeric_limits<double>::infinity(),
        -std::numeric_limits<double>::infinity()};
};

static ProxyCoverage proxy_coverage(const std::vector<float> &positions,
                                    const uint *indices, size_t count)
{
    ProxyCoverage result;
    for (size_t i = 0u; i + 2u < count; i += 3u) {
        double p[3][3];
        for (uint j = 0u; j < 3u; ++j) {
            const size_t base = size_t(indices[i + j]) * 3u;
            for (uint axis = 0u; axis < 3u; ++axis) {
                const double v = positions[base + axis];
                p[j][axis] = v;
                result.lo[axis] = std::min(result.lo[axis], v);
                result.hi[axis] = std::max(result.hi[axis], v);
            }
        }
        for (uint axis = 0u; axis < 3u; ++axis) {
            const uint u = (axis + 1u) % 3u, v = (axis + 2u) % 3u;
            result.area[axis] += std::abs(
                (p[1][u] - p[0][u]) * (p[2][v] - p[0][v]) -
                (p[1][v] - p[0][v]) * (p[2][u] - p[0][u]));
        }
    }
    return result;
}

static bool proxy_coverage_matches(const ProxyCoverage &source,
                                   const ProxyCoverage &candidate)
{
    double max_extent = 0.0, max_area = 0.0;
    for (uint axis = 0u; axis < 3u; ++axis) {
        max_extent = std::max(max_extent, source.hi[axis] - source.lo[axis]);
        max_area = std::max(max_area, source.area[axis]);
    }
    const double bound_tolerance = std::max(1.e-7, max_extent * .02);
    for (uint axis = 0u; axis < 3u; ++axis) {
        if (candidate.lo[axis] > source.lo[axis] + bound_tolerance ||
            candidate.hi[axis] < source.hi[axis] - bound_tolerance)
            return false;
        // Ignore numerical noise on near-zero projected axes.
        const double area_tolerance = max_area * .005;
        if (candidate.area[axis] + area_tolerance < source.area[axis] * .85 ||
            candidate.area[axis] > source.area[axis] * 1.15 + area_tolerance)
            return false;
    }
    return true;
}

// Conservative surface voxelization: rasterize triangle/box overlap into a
// bounded grid, OR-reduce the occupancy pyramid, and greedily mesh exposed
// faces. This runs on unique prototypes, never on every world placement.
// The resulting geometry uses the same Nanite pages/rasterizer as meshes.
struct VoxelSurface {
    std::vector<float> positions;
    std::vector<uint> indices;
    float error{};
};
struct VoxelGrid {
    int resolution{};
    std::array<double,3> lo{};
    double cell{};
    std::vector<uint8_t> cells;
};
static bool rasterize_voxel_grid(const std::vector<float> &positions,
                                 const std::vector<uint> &indices,
                                 int fine, VoxelGrid &grid) {
    constexpr size_t max_tests = 1000000u;
    if (indices.empty() || positions.empty() || indices.size()%3u || positions.size()%3u ||
        (fine!=4 && fine!=8 && fine!=16)) return false;
    using V = std::array<double,3>;
    const double limit=std::numeric_limits<double>::max();
    V lo{limit,limit,limit}, hi{-limit,-limit,-limit};
    for (uint id : indices) {
        if (id>=positions.size()/3u) return false;
        for (int a=0;a<3;++a) {
            const double v = positions[size_t(id)*3u+a];
            if (!std::isfinite(v)) return false;
            lo[a]=std::min(lo[a],v); hi[a]=std::max(hi[a],v);
        }
    }
    const double cell = std::max({hi[0]-lo[0],hi[1]-lo[1],hi[2]-lo[2]})/(fine-1);
    if (!(cell>1.e-10) || !std::isfinite(cell)) return false;
    for (double &v : lo) v-=cell*.5;
    auto idx=[](int n,int x,int y,int z){return size_t((z*n+y)*n+x);};
    auto dot=[](V a,V b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];};
    auto sub=[](V a,V b){return V{a[0]-b[0],a[1]-b[1],a[2]-b[2]};};
    auto cross=[](V a,V b){return V{a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]};};
    std::vector<uint8_t> voxels(fine*fine*fine,0u);
    size_t tests=0;
    for (size_t t=0;t<indices.size();t+=3u) {
        V p[3];
        for (int j=0;j<3;++j) for (int a=0;a<3;++a)
            p[j][a]=(double(positions[size_t(indices[t+j])*3u+a])-lo[a])/cell;
        int mn[3],mx[3];
        for (int a=0;a<3;++a) {
            mn[a]=std::clamp(int(std::floor(std::min({p[0][a],p[1][a],p[2][a]})-1.e-8)),0,fine-1);
            mx[a]=std::clamp(int(std::floor(std::max({p[0][a],p[1][a],p[2][a]})+1.e-8)),0,fine-1);
        }
        // Three coordinate axes are covered by the triangle AABB.
        // Test the plane normal and the nine edge-cross-box axes.
        const V e[3]={sub(p[1],p[0]),sub(p[2],p[1]),sub(p[0],p[2])};
        V axes[10]; axes[0]=cross(e[0],e[1]);
        for(int j=0;j<3;++j) for(int a=0;a<3;++a) {
            V basis{}; basis[a]=1.;
            axes[1+j*3+a]=cross(e[j],basis);
        }
        struct Interval{V axis;double low,high,r;};
        Interval intervals[10]; int used=0;
        for(const auto &a:axes) {
            const double norm=std::abs(a[0])+std::abs(a[1])+std::abs(a[2]);
            if(norm<1.e-14) continue;
            const double x=dot(a,p[0]),y=dot(a,p[1]),z=dot(a,p[2]);
            intervals[used++]={a,std::min({x,y,z}),std::max({x,y,z}),norm*(.5+1.e-8)};
        }
        for(int z=mn[2];z<=mx[2];++z) for(int y=mn[1];y<=mx[1];++y) for(int x=mn[0];x<=mx[0];++x) {
            if(++tests>max_tests) return false;
            auto &occupied=voxels[idx(fine,x,y,z)];
            if(occupied) continue;
            const V c{double(x)+.5,double(y)+.5,double(z)+.5};
            bool hit=true;
            for(int i=0;i<used;++i) {
                const auto &v=intervals[i];
                const double middle=dot(v.axis,c);
                if(v.low>middle+v.r || v.high<middle-v.r){hit=false;break;}
            }
            if(hit) occupied=1u;
        }
    }
    grid={fine,lo,cell,std::move(voxels)};
    return true;
}
static VoxelSurface mesh_voxel_grid(VoxelGrid grid,size_t target) {
    const int fine=grid.resolution;
    if ((fine!=4 && fine!=8 && fine!=16 && fine!=32) || grid.cells.size()!=size_t(fine*fine*fine) ||
        !(grid.cell>0.) || !std::isfinite(grid.cell)) return {};
    const auto &lo=grid.lo;
    const double cell=grid.cell;
    auto &voxels=grid.cells;
    auto idx=[](int n,int x,int y,int z){return size_t((z*n+y)*n+x);};
    // Try fine-to-coarse occupancy levels. Never remove an occupied child
    // during reduction. Choose the finest level that earns its memory cost.
    for(int n=fine;n>=4;n/=2) {
        const double step=cell*double(fine/n);
        auto solid=[&](int x,int y,int z) {
            return x>=0&&y>=0&&z>=0&&x<n&&y<n&&z<n&&voxels[idx(n,x,y,z)]!=0;
        };
        // Distance from an occupied cell to the exposed boundary. Needed
        // because an occupied interior cell may not have an exposed face.
        std::vector<int> depth(voxels.size(),-1);
        std::vector<size_t> queue;
        queue.reserve(voxels.size());
        for(int z=0;z<n;++z) for(int y=0;y<n;++y) for(int x=0;x<n;++x) if(solid(x,y,z)) {
            if(!solid(x-1,y,z)||!solid(x+1,y,z)||!solid(x,y-1,z)||!solid(x,y+1,z)||!solid(x,y,z-1)||!solid(x,y,z+1)) {
                const auto i=idx(n,x,y,z);depth[i]=0;queue.push_back(i);
            }
        }
        int max_depth=0;
        for(size_t h=0;h<queue.size();++h) {
            const size_t i=queue[h]; const int x=int(i%n),y=int(i/n%n),z=int(i/(n*n));
            for(int axis=0;axis<3;++axis) for(int sign:{-1,1}) {
                int p[3]={x,y,z};p[axis]+=sign;
                if(!solid(p[0],p[1],p[2])) continue;
                const size_t j=idx(n,p[0],p[1],p[2]);
                if(depth[j]>=0) continue;
                depth[j]=depth[i]+1;max_depth=std::max(max_depth,depth[j]);queue.push_back(j);
            }
        }
        VoxelSurface out;
        out.error=float((double(max_depth)+2.)*std::sqrt(3.)*step);
        std::vector<uint> vertices(size_t(n+1)*(n+1)*(n+1),INVALID);
        auto vertex=[&](const std::array<int,3> &p) {
            uint &id=vertices[idx(n+1,p[0],p[1],p[2])];
            if(id==INVALID) {
                id=uint(out.positions.size()/3u);
                for(int a=0;a<3;++a) out.positions.push_back(float(lo[a]+p[a]*step));
            }
            return id;
        };
        bool over=false;
        for(int axis=0;axis<3&&!over;++axis) for(int sign:{-1,1}) {
            const int u=(axis+1)%3,v=(axis+2)%3;
            for(int layer=0;layer<n&&!over;++layer) {
                std::vector<uint8_t> mask(size_t(n)*n,0u);
                for(int j=0;j<n;++j) for(int i=0;i<n;++i) {
                    int p[3]{};p[axis]=layer;p[u]=i;p[v]=j;
                    if(!solid(p[0],p[1],p[2]))continue;
                    p[axis]+=sign;
                    if(!solid(p[0],p[1],p[2]))mask[size_t(j)*n+i]=1u;
                }
                for(int j=0;j<n&&!over;++j) for(int i=0;i<n;++i) {
                    if(!mask[size_t(j)*n+i])continue;
                    int w=1,h=1;
                    while(i+w<n&&mask[size_t(j)*n+i+w])++w;
                    while(j+h<n) {
                        bool ok=true;for(int k=0;k<w;++k)if(!mask[size_t(j+h)*n+i+k]){ok=false;break;}
                        if(!ok)break;
                        ++h;
                    }
                    for(int a=0;a<h;++a)for(int b=0;b<w;++b)mask[size_t(j+a)*n+i+b]=0u;
                    if(out.indices.size()/3u+2u>target){over=true;break;}
                    std::array<int,3> p{};p[axis]=layer+(sign>0);p[u]=i;p[v]=j;
                    const uint a=vertex(p);p[u]+=w;const uint b=vertex(p);
                    p[v]+=h;const uint c=vertex(p);p[u]-=w;const uint d=vertex(p);
                    if(sign>0)out.indices.insert(out.indices.end(),{a,b,c,a,c,d});
                    else out.indices.insert(out.indices.end(),{a,c,b,a,d,c});
                }
            }
            if(over)break;
        }
        if(!over&&!out.indices.empty())return out;
        if(n==4)break;
        const int half=n/2;
        std::vector<uint8_t> coarse(size_t(half)*half*half,0u);
        for(int z=0;z<n;++z)for(int y=0;y<n;++y)for(int x=0;x<n;++x)
            if(solid(x,y,z))coarse[idx(half,x/2,y/2,z/2)]=1u;
        voxels.swap(coarse);
    }
    return {};
}

static VoxelSurface build_voxel_surface(const std::vector<float> &positions,
                                        const std::vector<uint> &indices) {
    const size_t triangles=indices.size()/3u;
    if (triangles<128u) return {};
    VoxelGrid grid;
    if (!rasterize_voxel_grid(positions,indices,16,grid)) return {};
    return mesh_voxel_grid(std::move(grid),std::min<size_t>(2048u,triangles/2u));
}

static void build_assembly_proxy(Scene &scene, Assembly &assembly, const Scene *input = nullptr) {
    // Source asset IDs are global; newly compiled proxy IDs belong to the
    // output scene. Isolating these lets each chunk build independently.
    const Scene &source_scene = input ? *input : scene;
    if (assembly.parts.empty()) return;

    assembly.root_work_count = 0u;
    assembly.proxy_root_work_count = 0u;
    for (const auto &part : assembly.parts) {
        const uint64_t part_root_work =
            asset_root_work_count(source_scene.assets[part.mesh]);
        require(part_root_work <= std::numeric_limits<uint64_t>::max() -
                    assembly.root_work_count,
                "Assembly root work count overflow");
        assembly.root_work_count += part_root_work;
    }

    // One-part prototypes may benefit from a voxel shell, but never
    // duplicate their original triangle hierarchy as a triangle proxy.
    const bool single_part = assembly.parts.size() == 1u;
    if (single_part && (input || env_enabled("NANITE_DISABLE_VOXEL_LOD"))) return;
    size_t input_triangles = 0u;
    constexpr size_t max_prototype_triangles = 65536u;
    for (const auto &part : assembly.parts) {
        const size_t count = source_scene.assets[part.mesh].root_indices.size()/3u;
        if (count > max_prototype_triangles - input_triangles) return;
        input_triangles += count;
    }

    struct ProxyMeshInput {
        uint material{};
        float color[4]{};
        bool has_normals{};
        bool has_uvs{};
        bool double_sided{};
        float source_error{};
        std::vector<float> positions;
        std::vector<float> normals;
        std::vector<float> uvs;
        std::vector<uint> indices;
    };
    using ProxyKey = std::array<uint, 8>;
    std::map<ProxyKey, ProxyMeshInput> inputs;
    float source_error = 0.f;

    for (const auto &part : assembly.parts) {
        const auto &asset = source_scene.assets[part.mesh];
        if (asset.root_indices.empty() ||
            asset.root_positions.empty() ||
            asset.root_positions.size() % 3u != 0u)
            return;

        float part_matrix[16];
        row_transform_to_column_major(part.transform, part_matrix);
        const float part_source_error =
            asset.root_error * transform_scale(part_matrix);
        source_error = std::max(source_error, part_source_error);

        float normal_matrix[9]{};
        const size_t root_vertex_count = asset.root_positions.size() / 3u;
        const bool has_normals = asset.root_has_normals &&
            asset.root_normals.size() == root_vertex_count * 3u &&
            inverse_transpose_normal_matrix(part.transform, normal_matrix);
        const bool has_uvs = asset.root_has_uvs &&
            asset.root_uvs.size() == root_vertex_count * 2u;
        ProxyKey key{
            asset.material,
            bits(asset.color.x), bits(asset.color.y),
            bits(asset.color.z), bits(asset.color.w),
            uint(has_normals), uint(has_uvs), uint(asset.double_sided)};
        auto [it, inserted] = inputs.try_emplace(key);
        auto &input = it->second;
        if (inserted) {
            input.material = asset.material;
            input.color[0] = asset.color.x;
            input.color[1] = asset.color.y;
            input.color[2] = asset.color.z;
            input.color[3] = asset.color.w;
            input.has_normals = has_normals;
            input.has_uvs = has_uvs;
            input.double_sided = asset.double_sided;
        }
        input.source_error = std::max(input.source_error, part_source_error);

        const auto &m = part.transform;
        const double determinant =
            double(m[0]) * (double(m[5]) * m[10] - double(m[6]) * m[9]) -
            double(m[1]) * (double(m[4]) * m[10] - double(m[6]) * m[8]) +
            double(m[2]) * (double(m[4]) * m[9] - double(m[5]) * m[8]);
        std::vector<uint> part_vertex_remap(root_vertex_count, INVALID);
        for (size_t corner = 0u; corner < asset.root_indices.size(); ++corner) {
            const size_t lane = corner % 3u;
            const size_t source_corner = determinant < 0.0 && lane != 0u
                ? corner - lane + (3u - lane) : corner;
            const uint source_index = asset.root_indices[source_corner];
            require(source_index < asset.root_positions.size() / 3u,
                    "Assembly proxy root index is out of range");
            uint &proxy_vertex = part_vertex_remap[source_index];
            if (proxy_vertex == INVALID) {
                proxy_vertex = narrow(input.positions.size() / 3u);
                const size_t source = size_t(source_index) * 3u;
                const float x = asset.root_positions[source + 0u];
                const float y = asset.root_positions[source + 1u];
                const float z = asset.root_positions[source + 2u];
                input.positions.push_back(
                    part.transform[0] * x + part.transform[1] * y +
                    part.transform[2] * z + part.transform[3]);
                input.positions.push_back(
                    part.transform[4] * x + part.transform[5] * y +
                    part.transform[6] * z + part.transform[7]);
                input.positions.push_back(
                    part.transform[8] * x + part.transform[9] * y +
                    part.transform[10] * z + part.transform[11]);

                if (has_normals) {
                    const float nx = asset.root_normals[source + 0u];
                    const float ny = asset.root_normals[source + 1u];
                    const float nz = asset.root_normals[source + 2u];
                    float tx = normal_matrix[0] * nx +
                               normal_matrix[1] * ny +
                               normal_matrix[2] * nz;
                    float ty = normal_matrix[3] * nx +
                               normal_matrix[4] * ny +
                               normal_matrix[5] * nz;
                    float tz = normal_matrix[6] * nx +
                               normal_matrix[7] * ny +
                               normal_matrix[8] * nz;
                    const float length = std::sqrt(tx * tx + ty * ty + tz * tz);
                    if (length > 1.e-20f) {
                        tx /= length;
                        ty /= length;
                        tz /= length;
                    }
                    input.normals.push_back(tx);
                    input.normals.push_back(ty);
                    input.normals.push_back(tz);
                }
                if (has_uvs) {
                    const size_t uv = size_t(source_index) * 2u;
                    input.uvs.push_back(asset.root_uvs[uv + 0u]);
                    input.uvs.push_back(asset.root_uvs[uv + 1u]);
                }
            }
            input.indices.push_back(proxy_vertex);
        }
    }

    if (inputs.empty()) return;
    for (auto &[key, input] : inputs) {
        (void)key;
        if (input.indices.empty()) continue;
        VoxelSurface voxel;
        if (!env_enabled("NANITE_DISABLE_VOXEL_LOD"))
            voxel = build_voxel_surface(input.positions, input.indices);
        const bool voxelized = !voxel.indices.empty();
        if (single_part && !voxelized) return;
        if (voxelized) {
            input.positions = std::move(voxel.positions);
            input.indices = std::move(voxel.indices);
            input.has_normals = input.has_uvs = false;
            input.normals.clear(); input.uvs.clear();
        }

        const size_t source_triangle_count = input.indices.size() / 3u;
        const float simplification_error_scale =
            nanite_meshopt_simplifyScale(
                input.positions.data(), input.positions.size() / 3u,
                3u * sizeof(float));
        require(std::isfinite(simplification_error_scale) &&
                    simplification_error_scale >= 0.f,
                "Assembly proxy simplification scale is invalid");
        std::vector<uint> simplified_indices(input.indices.size());
        float simplification_error_relative = 0.f;
        size_t simplified_index_count = 0u;
        if (voxelized) {
            simplified_indices = input.indices;
            simplified_index_count = simplified_indices.size();
        } else {
        const bool guard_coverage = !env_enabled("NANITE_PROXY_LEGACY");
        const auto source_coverage = guard_coverage
            ? proxy_coverage(input.positions, input.indices.data(), input.indices.size())
            : ProxyCoverage{};
        auto accept = [&](size_t count, float error) {
            return count >= 3u && count < input.indices.size() &&
                count % 3u == 0u && std::isfinite(error) &&
                (!guard_coverage || proxy_coverage_matches(source_coverage,
                    proxy_coverage(input.positions, simplified_indices.data(), count)));
        };
        // Try the existing inexpensive half-size proxy first. If it loses
        // coverage, try a milder topology-aware reduction without pruning
        // disconnected components. Keep the complete group if neither works.
        const size_t target_triangle_count = std::max<size_t>(1u, source_triangle_count / 2u);
        float candidate_error = 0.f;
        size_t candidate_index_count = nanite_meshopt_simplifySloppy(
            simplified_indices.data(), input.indices.data(), input.indices.size(),
            input.positions.data(), input.positions.size() / 3u,
            3u * sizeof(float), target_triangle_count * 3u, FLT_MAX,
            &candidate_error);
        if (!accept(candidate_index_count, candidate_error) &&
            guard_coverage && source_triangle_count > 1u) {
            const size_t mild_target = std::max<size_t>(1u, source_triangle_count -
                std::max<size_t>(1u, source_triangle_count / 4u));
            candidate_error = 0.f;
            candidate_index_count = nanite_meshopt_simplify(
                simplified_indices.data(), input.indices.data(), input.indices.size(),
                input.positions.data(), input.positions.size() / 3u,
                3u * sizeof(float), mild_target * 3u, .01f,
                nanite_meshopt_SimplifyPermissive |
                    nanite_meshopt_SimplifyPreserveFolds, &candidate_error);
        }
        if (accept(candidate_index_count, candidate_error)) {
            simplified_index_count = candidate_index_count;
            simplification_error_relative = candidate_error;
        }
        // A proxy must cover every source material group, even when the
        // simplifier cannot reduce that group.
        if (simplified_index_count == 0u) {
            simplified_indices = input.indices;
            simplified_index_count = input.indices.size();
            simplification_error_relative = 0.f;
        }
        }
        simplified_indices.resize(simplified_index_count);
        const float simplification_error_world = voxelized ? voxel.error :
            simplification_error_relative * simplification_error_scale;
        require(std::isfinite(simplification_error_world) &&
                    simplification_error_world >= 0.f,
                "Assembly proxy simplification error is invalid");

        // Compact unused source vertices before constructing the new
        // hierarchy; otherwise simplification still pays for source-sized
        // remap arrays, bounds and attribute scans.
        std::vector<uint> remap(input.positions.size() / 3u, INVALID);
        std::vector<float> positions, normals, uvs;
        positions.reserve(std::min(input.positions.size(), simplified_indices.size() * 3u));
        for (auto &index : simplified_indices) {
            uint &mapped = remap[index];
            if (mapped == INVALID) {
                mapped = narrow(positions.size() / 3u);
                positions.insert(positions.end(), input.positions.begin() + size_t(index) * 3u,
                    input.positions.begin() + size_t(index) * 3u + 3u);
                if (input.has_normals)
                    normals.insert(normals.end(), input.normals.begin() + size_t(index) * 3u,
                        input.normals.begin() + size_t(index) * 3u + 3u);
                if (input.has_uvs)
                    uvs.insert(uvs.end(), input.uvs.begin() + size_t(index) * 2u,
                        input.uvs.begin() + size_t(index) * 2u + 2u);
            }
            index = mapped;
        }
        nanite_mesh mesh{};
        mesh.vertex_count = positions.size() / 3u;
        mesh.positions = positions.data();
        mesh.normals = input.has_normals ? normals.data() : nullptr;
        mesh.uvs = input.has_uvs ? uvs.data() : nullptr;
        mesh.index_count = simplified_indices.size();
        mesh.indices = simplified_indices.data();
        mesh.material_id = input.material;
        mesh.double_sided = uint(input.double_sided);
        std::copy_n(input.color, 4u, mesh.base_color);

        Asset proxy = cluster(mesh, scene, false);
        proxy.voxel_proxy = voxelized;
        assembly.proxy_source_error = std::max(
            assembly.proxy_source_error, input.source_error +
                simplification_error_world + proxy.root_error);
        const uint mesh_id = narrow(scene.assets.size());
        scene.assets.push_back(std::move(proxy));
        scene.shared_mesh_usage.push_back(1u);

        AssemblyPart proxy_part{};
        proxy_part.mesh = mesh_id;
        proxy_part.gpu_index = narrow(scene.shared_assembly_part_count++);
        proxy_part.cone_valid = 1u;
        proxy_part.transform = {
            1.f, 0.f, 0.f, 0.f,
            0.f, 1.f, 0.f, 0.f,
            0.f, 0.f, 1.f, 0.f};
        const auto &proxy_asset = scene.assets.back();
        proxy_part.bounds_center = proxy_asset.bounds_center;
        proxy_part.bounds_extent = proxy_asset.bounds_extent;
        const uint group_count = narrow(proxy_asset.groups.size());
        require(group_count <= std::numeric_limits<uint>::max() -
                                   assembly.proxy_group_state_count,
                "Assembly proxy hierarchy state count overflow");
        assembly.proxy_group_state_count += group_count;
        assembly.proxy_parts.push_back(proxy_part);
    }
    for (const auto &part : assembly.proxy_parts) {
        const uint64_t part_root_work =
            asset_root_work_count(scene.assets[part.mesh]);
        require(part_root_work <=
                    std::numeric_limits<uint64_t>::max() -
                        assembly.proxy_root_work_count,
                "Assembly proxy root work count overflow");
        assembly.proxy_root_work_count += part_root_work;
    }
    assembly.proxy_source_error = std::max(
        assembly.proxy_source_error, source_error);
}

// Results contain only newly compiled proxy geometry. No source geometry
// is cloned for worker threads. Merge in spatial chunk order so all IDs
// and page layouts stay deterministic irrespective of completion order.
struct ChunkProxyBuild {
    Scene output;
    Assembly aggregate;
#if NANITE_DEBUG_TIMING
    uint64_t source_root_triangles{};
    uint64_t proxy_root_triangles{};
    uint64_t proxy_groups{};
#endif
};

// Coarse occupancy for each shared asset is built at most once per scene
// preparation, even when thousands of foliage placements reference it.
class VoxelPrototypeCache {
    const Scene &scene;
    std::mutex mutex;
    std::map<uint,VoxelGrid> grids;
public:
    explicit VoxelPrototypeCache(const Scene &s):scene(s){}
    const VoxelGrid *get(uint id) {
        std::lock_guard lock(mutex);
        auto it=grids.find(id);
        if(it!=grids.end()) return it->second.resolution ? &it->second : nullptr;
        if(grids.size()>=4096u) return nullptr;
        VoxelGrid grid;
        const auto &a=scene.assets[id];
        if(a.root_indices.size()/3u<=65536u)
            // Four cells per axis turn even a single tree into a solid
            // block when stamped repeatedly. Keep more prototype silhouette.
            rasterize_voxel_grid(a.root_positions,a.root_indices,8,grid);
        auto &stored=grids.emplace(id,std::move(grid)).first->second;
        return stored.resolution ? &stored : nullptr;
    }
};

// Dense spatial foliage: transform occupied prototype cells, not triangles.
// Union them directly into one bounded world-space occupancy grid. The
// geometry error includes the source root, transformed source voxel and
// destination voxel errors, so close views still choose the original meshes.
static bool prepare_dense_voxel_proxy(const Scene &scene,uint chunk_id,
                                      ChunkProxyBuild &result,VoxelPrototypeCache &cache) {
    if(env_enabled("NANITE_DISABLE_VOXEL_LOD"))return false;
    const auto &chunk=scene.chunks[chunk_id];
    constexpr int n=32;
    constexpr size_t max_work = 4000000u;
    if(chunk.world_children.empty() &&
       chunk.instances_view().size()+chunk.assemblies_view().size()>32768u)return false;
    const double extent=std::max({double(chunk.hi.x)-chunk.lo.x,
        double(chunk.hi.y)-chunk.lo.y,double(chunk.hi.z)-chunk.lo.z});
    const double cell=extent/(n-2);
    if(!(cell>1.e-10)||!std::isfinite(cell))return false;
    VoxelGrid grid{n,{double(chunk.lo.x)-cell*.5,double(chunk.lo.y)-cell*.5,
                     double(chunk.lo.z)-cell*.5},cell,std::vector<uint8_t>(n*n*n,0u)};
    // A destination occupancy stamp is an axis-aligned voxel box.
    // Difference-grid updates cost eight writes regardless of box size,
    // instead of visiting thousands of cells for each dense foliage part.
    constexpr int stride = n + 1;
    std::array<int64_t, stride * stride * stride> difference{};
    auto offset = [](int x, int y, int z) { return size_t((z*stride+y)*stride+x); };
    size_t work=0u;
    float source_error=0.f;
    double color[4]{}, weight=0.;
    std::map<uint,double> material_weights;
    auto stamp=[&](uint mesh,const std::array<float,12> &transform) {
        const auto *source=cache.get(mesh);
        if(!source)return false;
        const auto &asset=scene.assets[mesh];
        const int sn=source->resolution;
        const float h=float(source->cell*.5);
        float matrix[16];row_transform_to_column_major(transform,matrix);
        const float asset_error=asset.root_error*transform_scale(matrix);
        double part_weight=0.;
        for(int z=0;z<sn;++z)for(int y=0;y<sn;++y)for(int x=0;x<sn;++x) {
            if(!source->cells[size_t((z*sn+y)*sn+x)])continue;
            if(++work>max_work)return false;
            const auto center=luisa::make_float3(
                float(source->lo[0]+(x+.5)*source->cell),
                float(source->lo[1]+(y+.5)*source->cell),
                float(source->lo[2]+(z+.5)*source->cell));
            float3 wc,we;
            transform_box(center,luisa::make_float3(h),transform,wc,we);
            const float diagonal=2.f*std::sqrt(we.x*we.x+we.y*we.y+we.z*we.z);
            source_error=std::max(source_error,asset_error+diagonal);
            const double lower[3]={double(wc.x)-we.x,double(wc.y)-we.y,double(wc.z)-we.z};
            const double upper[3]={double(wc.x)+we.x,double(wc.y)+we.y,double(wc.z)+we.z};
            int mn[3],mx[3];
            bool outside=false;
            for(int a=0;a<3;++a) {
                if(!std::isfinite(lower[a])||!std::isfinite(upper[a]))return false;
                const double l=(lower[a]-grid.lo[a])/cell;
                const double u=(upper[a]-grid.lo[a])/cell;
                if(u<0.||l>n){outside=true;break;}
                mn[a]=int(std::clamp(std::floor(l-1.e-7),0.,double(n-1)));
                mx[a]=int(std::clamp(std::floor(u+1.e-7),0.,double(n-1)));
            }
            if(outside)continue;
            for (int z=0;z<2;++z) for (int y=0;y<2;++y) for (int x=0;x<2;++x)
                difference[offset(x ? mx[0]+1 : mn[0], y ? mx[1]+1 : mn[1],
                                  z ? mx[2]+1 : mn[2])] += ((x+y+z)&1) ? -1 : 1;
            part_weight += double(mx[0]-mn[0]+1) * (mx[1]-mn[1]+1) * (mx[2]-mn[2]+1);
        }
        color[0]+=asset.color.x*part_weight;color[1]+=asset.color.y*part_weight;
        color[2]+=asset.color.z*part_weight;color[3]+=asset.color.w*part_weight;
        weight+=part_weight;
        material_weights[asset.material]+=part_weight;
        return true;
    };
    // A parent is built from complete child representations where available,
    // otherwise from original source placements. A failure anywhere rejects
    // the whole parent, never a partial proxy with missing subregions.
    float inherited_error = 0.f;
    auto visit = [&](auto &self, uint id, bool allow_proxy) -> bool {
        const auto &source = scene.chunks[id];
        if (allow_proxy && source.aggregate_assembly != INVALID) {
            const auto &a = scene.assemblies[source.aggregate_assembly];
            inherited_error = std::max(inherited_error, source.aggregate_error);
            for (const auto &part : a.proxy_parts) {
                std::array<float,12> transform;
                compose_transform(source.aggregate_instance.transform, part.transform, transform);
                if (!stamp(part.mesh, transform)) return false;
            }
            return !a.proxy_parts.empty();
        }
        if (!source.world_children.empty()) {
            for (uint child : source.world_children)
                if (!self(self, child, true)) return false;
            return true;
        }
        for(const auto &instance:source.instances_view())
            if(!stamp(instance.mesh,instance.transform))return false;
        for(const auto &instance:source.assemblies_view())
            for(const auto &part:scene.assemblies[instance.assembly].parts) {
                std::array<float,12> transform;
                compose_transform(instance.transform,part.transform,transform);
                if(!stamp(part.mesh,transform))return false;
            }
        return true;
    };
    if (!visit(visit, chunk_id, false)) return false;
    if(weight<=0.||!std::isfinite(source_error))return false;
    for (int z=0;z<n;++z) for (int y=0;y<n;++y) for (int x=0;x<n;++x) {
        auto &value = difference[offset(x,y,z)];
        if (x) value += difference[offset(x-1,y,z)];
        if (y) value += difference[offset(x,y-1,z)];
        if (z) value += difference[offset(x,y,z-1)];
        if (x && y) value -= difference[offset(x-1,y-1,z)];
        if (x && z) value -= difference[offset(x-1,y,z-1)];
        if (y && z) value -= difference[offset(x,y-1,z-1)];
        if (x && y && z) value += difference[offset(x-1,y-1,z-1)];
        grid.cells[size_t((z*n+y)*n+x)] = uint8_t(value > 0);
    }
    // Retain finer exposed surfaces when the proxy still saves root work.
    // The existing proxy budget and reduction checks bound retained memory.
    auto surface=mesh_voxel_grid(std::move(grid),4096u);
    if(surface.indices.empty())return false;
    const auto material=std::max_element(material_weights.begin(),material_weights.end(),
        [](const auto &a,const auto &b){return a.second<b.second;})->first;
    nanite_mesh mesh{};
    mesh.positions=surface.positions.data();mesh.vertex_count=surface.positions.size()/3u;
    mesh.indices=surface.indices.data();mesh.index_count=surface.indices.size();
    mesh.material_id=material;
    // Aggregate shells are coverage geometry, not authored one-sided
    // surfaces. In particular a camera inside the shell must not lose it.
    mesh.double_sided=1u;
    for(int i=0;i<4;++i)mesh.base_color[i]=float(color[i]/weight);
    Asset asset=cluster(mesh,result.output,false);
    asset.voxel_proxy=true;
    const auto root_work=asset_root_work_count(asset);
    const bool reduces = root_work < chunk.root_work_bound ||
        asset.groups.size() < chunk.group_state_bound || chunk.output_part_bound > 1u;
    if(root_work>chunk.root_work_bound || asset.groups.size()>chunk.group_state_bound ||
       !reduces || (!scene.archive_cook &&
        (root_work==chunk.root_work_bound || asset.groups.size()==chunk.group_state_bound))) {
        result.output=Scene{};return false;
    }
    auto &aggregate=result.aggregate;
    aggregate.bounds_center=(chunk.lo+chunk.hi)*.5f;
    aggregate.bounds_extent=(chunk.hi-chunk.lo)*.5f;
    aggregate.root_work_count=chunk.root_work_bound;
    aggregate.proxy_root_work_count=root_work;
    aggregate.proxy_group_state_count=narrow(asset.groups.size());
    aggregate.proxy_source_error=inherited_error+source_error+surface.error+asset.root_error;
    AssemblyPart part{};
    part.mesh=0u;part.cone_valid=1u;
    part.transform={1,0,0,0,0,1,0,0,0,0,1,0};
    part.bounds_center=asset.bounds_center;part.bounds_extent=asset.bounds_extent;
    aggregate.proxy_parts.push_back(part);
#if NANITE_DEBUG_TIMING
    result.proxy_root_triangles=asset.root_indices.size()/3u;
    result.proxy_groups=asset.groups.size();
#endif
    result.output.assets.push_back(std::move(asset));
    result.output.shared_mesh_usage.push_back(1u);
    return true;
}

static void prepare_chunk_proxy(const Scene &scene, uint chunk_id, ChunkProxyBuild &result, VoxelPrototypeCache &cache) {
    const auto &chunk = scene.chunks[chunk_id];
    const size_t placement_count = chunk.instances_view().size() + chunk.assemblies_view().size();
    const size_t minimum_placements = scene.archive_cook ? 32u : 64u;
    if (chunk.aggregate_assembly != INVALID || !chunk.has_bounds ||
        (placement_count < minimum_placements &&
         (!scene.archive_cook ||
          (chunk.output_part_bound < 64u && chunk.group_state_bound < 4096u)))) return;

    // Dense foliage uses the occupancy union above rather than expanded
    // triangle soup. If bounded voxel work fails, keep source instancing.
    auto dense_fallback = [&] { (void)prepare_dense_voxel_proxy(scene, chunk_id, result, cache); };
    constexpr size_t max_input_triangles = 8192u;
    constexpr size_t max_input_parts = 2048u;
    size_t input_triangles = 0u;
    auto account = [&](uint mesh) {
        const size_t triangles = scene.assets[mesh].root_indices.size() / 3u;
        if (triangles > max_input_triangles - input_triangles) return false;
        input_triangles += triangles;
        return true;
    };
    size_t part_count = chunk.instances_view().size();
    if (part_count > max_input_parts) { dense_fallback(); return; }
    for (const auto &instance : chunk.instances_view())
        if (!account(instance.mesh)) { dense_fallback(); return; }
    float represented_assembly_error = 0.f;
    for (const auto &instance : chunk.assemblies_view()) {
        const auto &assembly = scene.assemblies[instance.assembly];
        const auto &parts = assembly.proxy_parts.empty()
            ? assembly.parts : assembly.proxy_parts;
        require(parts.size() <= std::numeric_limits<size_t>::max() - part_count,
                "Spatial aggregate source part count overflow");
        part_count += parts.size();
        if (part_count > max_input_parts) { dense_fallback(); return; }
        for (const auto &part : parts) if (!account(part.mesh)) { dense_fallback(); return; }
        if (!assembly.proxy_parts.empty()) {
            float matrix[16];
            row_transform_to_column_major(instance.transform, matrix);
            represented_assembly_error = std::max(represented_assembly_error,
                assembly.proxy_source_error * transform_scale(matrix));
        }
    }
    if (part_count < minimum_placements) {
        if (scene.archive_cook) dense_fallback();
        return;
    }

    auto &aggregate = result.aggregate;
    aggregate.bounds_center = (chunk.lo + chunk.hi) * .5f;
    aggregate.bounds_extent = (chunk.hi - chunk.lo) * .5f;
    aggregate.parts.reserve(part_count);
    for (const auto &instance : chunk.instances_view()) {
        AssemblyPart part{};
        part.mesh = instance.mesh;
        part.transform = instance.transform;
        part.cone_valid = 1u;
        aggregate.parts.push_back(part);
    }
    for (const auto &instance : chunk.assemblies_view()) {
        const auto &source = scene.assemblies[instance.assembly];
        const auto &parts = source.proxy_parts.empty() ? source.parts : source.proxy_parts;
        for (const auto &source_part : parts) {
            AssemblyPart part{};
            part.mesh = source_part.mesh;
            part.cone_valid = source_part.cone_valid & instance.cone_valid;
            compose_transform(instance.transform, source_part.transform, part.transform);
            aggregate.parts.push_back(part);
        }
    }

    build_assembly_proxy(result.output, aggregate, &scene);
    aggregate.proxy_source_error += represented_assembly_error;
    // Reject aggregates that do not materially reduce geometry. The original
    // placements remain intact and use their ordinary shared mesh hierarchy.
    if (aggregate.proxy_root_work_count >= aggregate.root_work_count ||
        result.output.stored_triangles > input_triangles ||
        aggregate.proxy_parts.size() >= aggregate.parts.size()) {
        result = ChunkProxyBuild{};
        dense_fallback();
        return;
    }
#if NANITE_DEBUG_TIMING
    for (const auto &part : aggregate.parts)
        result.source_root_triangles += scene.assets[part.mesh].root_indices.size() / 3u;
    for (const auto &part : aggregate.proxy_parts) {
        const auto &asset = result.output.assets[part.mesh];
        result.proxy_root_triangles += asset.root_indices.size() / 3u;
        result.proxy_groups += asset.groups.size();
    }
#endif
}

static void publish_chunk_proxy(Scene &scene, uint chunk_id, ChunkProxyBuild &result) {
    auto &chunk = scene.chunks[chunk_id];
    auto &aggregate = result.aggregate;
#if NANITE_DEBUG_TIMING
    if (!aggregate.parts.empty())
        if (FILE *stats = debug_chunk_proxy_stats_file()) {
            std::fprintf(stats, "%u,%zu,%zu,%zu,%llu,%llu,%.9g,%llu\n",
                chunk_id, chunk.instances_view().size() + chunk.assemblies_view().size(),
                aggregate.parts.size(), aggregate.proxy_parts.size(),
                static_cast<unsigned long long>(result.source_root_triangles),
                static_cast<unsigned long long>(result.proxy_root_triangles),
                aggregate.proxy_source_error,
                static_cast<unsigned long long>(result.proxy_groups));
            std::fflush(stats);
        }
#endif
    if (aggregate.proxy_parts.empty()) return;
    auto &output = result.output;
    // Charge compressed pages, metadata, and retained construction arrays.
    // This is a conservative accounting estimate, not the process RSS.
    size_t bytes = 0u;
    for (const auto &p : output.pages) bytes += sizeof(p) + p.compressed.capacity();
    for (const auto &a : output.assets) {
        bytes += sizeof(a) + a.clusters.capacity()*sizeof(Cluster)
            + a.groups.capacity()*sizeof(nanite_clodGroup)
            + a.nodes.capacity()*sizeof(nanite_clodNode)
            + (a.root_positions.capacity()+a.root_normals.capacity()+a.root_uvs.capacity())*sizeof(float)
            + a.root_indices.capacity()*sizeof(uint);
        for (const auto &v : a.parents) bytes += sizeof(v)+v.capacity()*sizeof(uint);
        for (const auto &v : a.group_levels) bytes += sizeof(v)+v.capacity()*sizeof(uint);
        for (const auto &v : a.root_group_levels) bytes += sizeof(v)+v.capacity()*sizeof(uint);
    }
    // The cooker constructs proxies in RAM before serialization. Disk
    // backing does not make an unlimited in-memory build safe.
    const size_t budget = (scene.archive_cook ? 64u : 32u)*1024u*1024u;
    if (bytes > budget - std::min(budget, scene.spatial_proxy_bytes)) return;
    scene.spatial_proxy_bytes += bytes;
    chunk.aggregate_proxy_bytes = bytes;
    const uint mesh_base = narrow(scene.assets.size());
    const uint page_base = narrow(scene.pages.size());
    narrow(scene.assets.size() + output.assets.size());
    narrow(scene.pages.size() + output.pages.size());
    require(output.stored_triangles <= std::numeric_limits<size_t>::max() - scene.stored_triangles,
            "Spatial proxy triangle count overflow");

    for (auto &asset : output.assets) asset.page_base += page_base;
    scene.pages.insert(scene.pages.end(),
        std::make_move_iterator(output.pages.begin()), std::make_move_iterator(output.pages.end()));
    scene.assets.insert(scene.assets.end(),
        std::make_move_iterator(output.assets.begin()), std::make_move_iterator(output.assets.end()));
    scene.shared_mesh_usage.insert(scene.shared_mesh_usage.end(), output.assets.size(), uint8_t(1u));
    scene.stored_triangles += output.stored_triangles;
    for (auto &part : aggregate.proxy_parts) {
        part.mesh += mesh_base;
        part.gpu_index = narrow(scene.shared_assembly_part_count++);
    }

    aggregate.parts.clear();
    std::vector<AssemblyPart>().swap(aggregate.parts);
    aggregate.group_state_count = 0u;
    aggregate.proxy_only = true;
    chunk.aggregate_output_part_bound = narrow(aggregate.proxy_parts.size());
    chunk.aggregate_group_state_bound = aggregate.proxy_group_state_count;
    chunk.aggregate_root_work_bound = aggregate.proxy_root_work_count;
    chunk.aggregate_assembly = narrow(scene.assemblies.size());
    chunk.aggregate_error = aggregate.proxy_source_error;
    chunk.aggregate_instance = AssemblyInstance{};
    chunk.aggregate_instance.assembly = chunk.aggregate_assembly;
    chunk.aggregate_instance.cone_valid = 1u;
    chunk.aggregate_instance.transform = {
        1.f, 0.f, 0.f, 0.f,
        0.f, 1.f, 0.f, 0.f,
        0.f, 0.f, 1.f, 0.f};
    scene.assemblies.push_back(std::move(aggregate));
}

// Construct a sparse 4x spatial hierarchy without cloning placement arrays.
// Nodes with no complete proxy are traversal-only and always descend.
static void build_world_hlod(Scene &scene) {
    if (!scene.archive_cook || scene.spatial_chunks.empty()) return;
    using Cell = std::array<int64_t, 3>;
    std::map<Cell, std::vector<uint>> level;
    for (const auto &[cell, id] : scene.spatial_chunks) level[cell].push_back(id);
    auto floor4 = [](int64_t n) {
        return n / 4 - int64_t(n % 4 < 0);
    };
    VoxelPrototypeCache cache(scene);
    const auto begin = std::chrono::steady_clock::now();
    size_t attempted = 0u, published = 0u, pinned_bytes = 0u;
    constexpr size_t root_budget = 8u*1024u*1024u;
    constexpr size_t max_attempts = 384u;
    constexpr size_t max_hlod_bytes = 48u*1024u*1024u;
    // 64m -> 256m -> 1024m -> 4096m with default archive cells.
    for (unsigned depth = 0u; depth < 3u && level.size() > 1u; ++depth) {
        std::map<Cell, std::vector<uint>> grouped;
        for (auto &[cell, ids] : level) {
            Cell parent{floor4(cell[0]), floor4(cell[1]), floor4(cell[2])};
            auto &dst = grouped[parent];
            dst.insert(dst.end(), ids.begin(), ids.end());
        }
        std::vector<uint> parents;
        parents.reserve(grouped.size());
        for (auto &[cell, children] : grouped) {
            if (children.size() < 2u) continue;
            Chunk node;
            node.world_children = std::move(children);
            for (uint id : node.world_children) {
                const auto &child = scene.chunks[id];
                node.lo = luisa::make_float3(std::min(node.lo.x, child.lo.x),
                    std::min(node.lo.y, child.lo.y), std::min(node.lo.z, child.lo.z));
                node.hi = luisa::make_float3(std::max(node.hi.x, child.hi.x),
                    std::max(node.hi.y, child.hi.y), std::max(node.hi.z, child.hi.z));
                node.output_part_bound += child.output_part_bound;
                node.group_state_bound += child.group_state_bound;
                node.root_work_bound += child.root_work_bound;
                node.has_bounds = node.has_bounds || child.has_bounds;
            }
            const uint id = narrow(scene.chunks.size());
            scene.chunks.push_back(std::move(node));
            children = {id};
            parents.push_back(id);
        }
        // Spend a bounded share of the cook on the most expensive regions.
        std::sort(parents.begin(), parents.end(), [&](uint a, uint b) {
            const auto x = scene.chunks[a].output_part_bound;
            const auto y = scene.chunks[b].output_part_bound;
            return x == y ? a < b : x > y;
        });
        const size_t level_attempt_limit = max_attempts * (depth + 1u) / 3u;
        for (uint id : parents) {
            if (attempted >= level_attempt_limit ||
                scene.spatial_proxy_bytes >= max_hlod_bytes ||
                std::chrono::steady_clock::now() - begin > std::chrono::seconds(6)) break;
            ++attempted;
            if (scene.load_progress) scene.load_progress("Cooking world HLOD hierarchy", attempted, max_attempts);
            ChunkProxyBuild result;
            if (prepare_dense_voxel_proxy(scene, id, result, cache)) {
                size_t bytes = 0u;
                for (auto &page : result.output.pages) {
                    if (!page.pinned) continue;
                    bytes += size_t(page.count) * WORDS_PER_CLUSTER * sizeof(uint4);
                    page.world_pinned = true;
                }
                if (bytes > root_budget - pinned_bytes) continue;
                publish_chunk_proxy(scene, id, result);
                if (scene.chunks[id].aggregate_assembly != INVALID) {
                    pinned_bytes += bytes;
                    ++published;
                }
            }
        }
        level = std::move(grouped);
    }
    for (const auto &[cell, ids] : level) {
        (void)cell;
        scene.world_roots.insert(scene.world_roots.end(), ids.begin(), ids.end());
    }
    std::fprintf(stderr, "[world] HLOD hierarchy: %zu roots, %zu/%zu parent proxies, %.2f MiB resident coarse roots\n",
        scene.world_roots.size(), published, attempted, double(pinned_bytes)/1048576.);
}

static void build_spatial_chunk_proxies(Scene &scene) {
    // Limit temporary memory and CPU contention with the active renderer.
    // The source scene is immutable until every worker in a batch has joined.
    unsigned workers = std::clamp(std::thread::hardware_concurrency(), 1u, 2u);
    if (const char *value = std::getenv("NANITE_PROXY_WORKERS")) {
        char *end = nullptr;
        const unsigned long n = std::strtoul(value, &end, 10);
        if (end == value || *end != '\0' || n == 0u || n > 16u)
            throw std::runtime_error("NANITE_PROXY_WORKERS must be 1..16");
        workers = unsigned(n);
    }
    std::vector<uint> candidates;
    for (uint id = 0; id < scene.chunks.size(); ++id) {
        const auto &chunk = scene.chunks[id];
        const size_t placements = chunk.instances_view().size() + chunk.assemblies_view().size();
        if (chunk.world_children.empty() && chunk.aggregate_assembly == INVALID && chunk.has_bounds &&
            (scene.archive_cook ? (placements >= 32u || chunk.output_part_bound >= 64u ||
                chunk.group_state_bound >= 4096u) : placements >= 64u))
            candidates.push_back(id);
    }
    workers = std::min(workers, std::max(1u, narrow(candidates.size())));
    const size_t batch_size = size_t(workers);
    size_t processed = 0u;
    // Bound preparation work as well as retained memory. Skipped chunks
    // use source/prototype Nanite LOD and are never omitted from the scene.
    constexpr size_t max_proxy_candidates = 256u;
    // Select only the highest-impact candidates. Sorting the entire world
    // to process a bounded prefix is unnecessary work and temporary memory.
    const size_t candidate_limit = std::min(candidates.size(),
        scene.archive_cook ? size_t(1024u) : max_proxy_candidates);
    std::partial_sort(candidates.begin(), candidates.begin() + candidate_limit,
        candidates.end(), [&](uint a, uint b) {
            const auto &left = scene.chunks[a], &right = scene.chunks[b];
            if (left.output_part_bound != right.output_part_bound)
                return left.output_part_bound > right.output_part_bound;
            if (left.group_state_bound != right.group_state_bound)
                return left.group_state_bound > right.group_state_bound;
            return a < b;
        });
    const auto proxy_begin = std::chrono::steady_clock::now();
    const size_t proxy_budget = (scene.archive_cook ? 64u : 32u)*1024u*1024u;
    VoxelPrototypeCache cache(scene);
    if (scene.load_progress) scene.load_progress("Compiling bounded spatial proxies", 0u, candidate_limit);
    for (size_t first = 0; first < candidate_limit; first += batch_size) {
        if (scene.spatial_proxy_bytes >= proxy_budget - 64u*1024u ||
            (scene.archive_cook && std::chrono::steady_clock::now() - proxy_begin >
                std::chrono::seconds(8))) break;
        const size_t count = std::min(batch_size, candidate_limit - first);
        std::vector<ChunkProxyBuild> results(count);
        if (workers == 1u || count == 1u) {
            for (size_t i = 0; i < count; ++i)
                prepare_chunk_proxy(scene, candidates[first + i], results[i], cache);
        } else {
            std::atomic<size_t> cursor{0u};
            std::vector<std::future<void>> jobs;
            jobs.reserve(workers);
            for (unsigned w = 0u; w < workers; ++w) {
                jobs.push_back(std::async(std::launch::async, [&] {
                    for (;;) {
                        const size_t i = cursor.fetch_add(1u, std::memory_order_relaxed);
                        if (i >= count) break;
                        prepare_chunk_proxy(scene, candidates[first + i], results[i], cache);
                    }
                }));
            }
            // Every future must be joined before touching the source scene
            // or destroying result storage, including the exception path.
            std::exception_ptr failure;
            for (auto &job : jobs) {
                try { job.get(); }
                catch (...) { if (!failure) failure = std::current_exception(); }
            }
            if (failure) std::rethrow_exception(failure);
        }
        for (size_t i = 0; i < count; ++i)
            publish_chunk_proxy(scene, candidates[first + i], results[i]);
        processed = first + count;
        if (scene.load_progress) scene.load_progress("Compiling bounded spatial proxies", processed, candidate_limit);
    }
    if (!candidates.empty()) {
        size_t published = 0u;
        for (const auto &chunk : scene.chunks)
            published += chunk.aggregate_assembly != INVALID;
        std::fprintf(stderr, "[nanite] spatial proxies: %zu/%zu selected (%zu eligible), %zu/%zu chunks covered, %.2f MiB accounted, %u workers\n",
            processed, candidate_limit, candidates.size(), published, scene.chunks.size(),
            double(scene.spatial_proxy_bytes)/1048576.0, workers);
    }
}

#if NANITE_DEBUG_TIMING
static std::shared_ptr<IndexedBenchmarkResources> create_indexed_benchmark(
    lcompute::Device &gpu, lcompute::Stream &stream,
    const Scene &scene, const SharedGpuData &shared_data, bool shared,
    uint width, uint height)
{
    using namespace lcompute;
    auto resources = std::make_shared<IndexedBenchmarkResources>();
    resources->shader = create_indexed_benchmark_shader(gpu);
    resources->depth = gpu.create_buffer<uint>(size_t(width) * height);
    resources->id = gpu.create_buffer<uint>(size_t(width) * height);
    resources->depth_attachment = gpu.create_depth_buffer(
        DepthFormat::D32, make_uint2(width, height));
    const VertexAttribute attributes[] = {
        {VertexAttributeType::Position, PixelFormat::RGBA32F}};
    resources->mesh_format.emplace_vertex_stream(attributes);

    const auto &source_transforms = shared ? shared_data.transforms : scene.transforms;
    resources->transforms = gpu.create_buffer<float4>(
        std::max<size_t>(3u, source_transforms.size()));
    if (!source_transforms.empty())
        stream << resources->transforms.copy_from(source_transforms.data());

    if (shared) {
        resources->instances.reserve(shared_data.instances.size());
        for (uint instance = 0u; instance < shared_data.instances.size(); ++instance)
            resources->instances.push_back({shared_data.instances[instance].x, instance});
    } else {
        resources->instances.reserve(scene.benchmark_instances.size());
        for (auto instance : scene.benchmark_instances)
            resources->instances.push_back({instance.mesh, instance.instance});
    }
    if (resources->instances.empty())
        throw std::runtime_error("Indexed benchmark has no source mesh instances");

    std::vector<uint8_t> referenced(scene.assets.size(), 0u);
    for (auto instance : resources->instances) {
        if (instance.mesh >= scene.assets.size())
            throw std::runtime_error("Indexed benchmark references an invalid mesh");
        referenced[instance.mesh] = 1u;
    }

    resources->positions.resize(scene.assets.size());
    resources->indices.resize(scene.assets.size());
    for (uint mesh = 0u; mesh < scene.assets.size(); ++mesh) {
        if (!referenced[mesh]) continue;
        const auto &asset = scene.assets[mesh];
        if (asset.benchmark_positions.empty() || asset.benchmark_indices.empty())
            throw std::runtime_error(
                "Indexed benchmark source geometry was not retained; set "
                "NANITE_DEBUG_INDEXED_BENCHMARK=1 before loading the scene");
        auto &positions = resources->positions[mesh];
        positions = gpu.create_buffer<float4>(asset.benchmark_positions.size());
        stream << positions.copy_from(asset.benchmark_positions.data());
        auto &indices = resources->indices[mesh];
        indices = gpu.create_buffer<uint>(asset.benchmark_indices.size());
        stream << indices.copy_from(asset.benchmark_indices.data());
    }
    return resources;
}
#endif

static uint shared_instance_count(const Scene &scene)
{
    return narrow(scene.shared_instance_count);
}

static size_t required_root_pool_mib(const Scene &scene)
{
    size_t root_clusters = 0u;
    for (const auto &page : scene.pages) {
        if (!(scene.archive_backing ? page.world_pinned : page.pinned)) continue;
        if (page.count > std::numeric_limits<size_t>::max() - root_clusters)
            throw std::runtime_error("Root geometry size overflow");
        root_clusters += page.count;
    }

    constexpr size_t mib = 1024u * 1024u;
    constexpr size_t bytes_per_cluster = WORDS_PER_CLUSTER * sizeof(uint4);
    if (root_clusters > std::numeric_limits<size_t>::max() / bytes_per_cluster)
        throw std::runtime_error("Root geometry size overflow");
    size_t bytes = root_clusters * bytes_per_cluster;
    return bytes / mib + size_t(bytes % mib != 0u);
}

static void insert_chunk_instance(
    Scene &scene, uint chunk_id, uint mesh_id, const float transform[16])
{
    require(chunk_id < scene.chunks.size(), "Invalid chunk ID");
    require(mesh_id < scene.assets.size(), "Invalid mesh ID");
    for (int i = 0; i < 16; ++i)
        require(std::isfinite(transform[i]), "Nonfinite transform");
    require(transform[3] == 0.f && transform[7] == 0.f &&
            transform[11] == 0.f && transform[15] == 1.f,
            "Expected affine transform");

    auto &chunk = scene.chunks[chunk_id];
    const auto &asset = scene.assets[mesh_id];
    float3 lo, hi;
    transformed_bounds(asset, transform, lo, hi);

    ChunkInstance instance{};
    instance.mesh = mesh_id;
    narrow(scene.shared_instance_count);
    ++scene.shared_instance_count;
    instance.cone_valid = uint(transform_supports_cone_culling(transform));
    instance.scale = transform_scale(transform);
    for (int row = 0; row < 3; ++row) {
        instance.transform[row * 4 + 0] = transform[row];
        instance.transform[row * 4 + 1] = transform[row + 4];
        instance.transform[row * 4 + 2] = transform[row + 8];
        instance.transform[row * 4 + 3] = transform[row + 12];
    }
    if (scene.spool_instance) scene.spool_instance(chunk_id, instance);
    else chunk.instances.push_back(instance);
    require(chunk.output_part_bound !=
                std::numeric_limits<uint64_t>::max(),
            "Chunk output part accounting overflow");
    ++chunk.output_part_bound;
    require(asset.groups.size() <=
                std::numeric_limits<uint64_t>::max() -
                    chunk.group_state_bound,
            "Chunk group-state accounting overflow");
    chunk.group_state_bound += asset.groups.size();
    const uint64_t root_work = asset_root_work_count(asset);
    require(root_work <=
                std::numeric_limits<uint64_t>::max() - chunk.root_work_bound,
            "Chunk root work count overflow");
    chunk.root_work_bound += root_work;
    scene.shared_mesh_usage[mesh_id] = 1u;

    if (!chunk.has_bounds) {
        chunk.lo = lo;
        chunk.hi = hi;
        chunk.has_bounds = true;
    } else {
        chunk.lo = luisa::make_float3(
            std::min(chunk.lo.x, lo.x),
            std::min(chunk.lo.y, lo.y),
            std::min(chunk.lo.z, lo.z));
        chunk.hi = luisa::make_float3(
            std::max(chunk.hi.x, hi.x),
            std::max(chunk.hi.y, hi.y),
            std::max(chunk.hi.z, hi.z));
    }

    scene.lo = luisa::make_float3(
        std::min(scene.lo.x, lo.x),
        std::min(scene.lo.y, lo.y),
        std::min(scene.lo.z, lo.z));
    scene.hi = luisa::make_float3(
        std::max(scene.hi.x, hi.x),
        std::max(scene.hi.y, hi.y),
        std::max(scene.hi.z, hi.z));
}

static void insert_chunk_assembly_instance(
    Scene &scene, uint chunk_id, uint assembly_id, const float transform[16])
{
    require(chunk_id < scene.chunks.size(), "Invalid chunk ID");
    require(assembly_id < scene.assemblies.size(), "Invalid assembly ID");
    for (int i = 0; i < 16; ++i)
        require(std::isfinite(transform[i]), "Nonfinite assembly transform");
    require(transform[3] == 0.f && transform[7] == 0.f &&
            transform[11] == 0.f && transform[15] == 1.f,
            "Expected affine assembly transform");

    auto &chunk = scene.chunks[chunk_id];
    const auto &assembly = scene.assemblies[assembly_id];
    AssemblyInstance instance{};
    instance.assembly = assembly_id;
    instance.cone_valid = uint(transform_supports_cone_culling(transform));
    for (int row = 0; row < 3; ++row) {
        instance.transform[row * 4 + 0] = transform[row];
        instance.transform[row * 4 + 1] = transform[row + 4];
        instance.transform[row * 4 + 2] = transform[row + 8];
        instance.transform[row * 4 + 3] = transform[row + 12];
    }

    const size_t output_parts = std::max(
        assembly.parts.size(), assembly.proxy_parts.size());
    require(output_parts <=
                std::numeric_limits<size_t>::max() - scene.shared_instance_count,
            "Shared instance count overflow");
    narrow(scene.shared_instance_count + output_parts);
    scene.shared_instance_count += output_parts;
    require(output_parts <=
                std::numeric_limits<uint64_t>::max() -
                    chunk.output_part_bound,
            "Chunk output part accounting overflow");
    chunk.output_part_bound += output_parts;
    const uint64_t group_state_bound = std::max(
        assembly.group_state_count, assembly.proxy_group_state_count);
    require(group_state_bound <=
                std::numeric_limits<uint64_t>::max() -
                    chunk.group_state_bound,
            "Chunk group-state accounting overflow");
    chunk.group_state_bound += group_state_bound;
    const uint64_t root_work = assembly_root_work_bound(assembly);
    require(root_work <=
                std::numeric_limits<uint64_t>::max() - chunk.root_work_bound,
            "Chunk root work count overflow");
    chunk.root_work_bound += root_work;
    for (const auto &part : assembly.parts)
        scene.shared_mesh_usage[part.mesh] = 1u;
    if (scene.spool_assembly) scene.spool_assembly(chunk_id, instance);
    else chunk.assemblies.push_back(instance);

    float3 center, extent;
    transform_box(assembly.bounds_center, assembly.bounds_extent,
                  instance.transform, center, extent);
    const float3 lo = center - extent;
    const float3 hi = center + extent;
    if (!chunk.has_bounds) {
        chunk.lo = lo;
        chunk.hi = hi;
        chunk.has_bounds = true;
    } else {
        chunk.lo = luisa::make_float3(
            std::min(chunk.lo.x, lo.x),
            std::min(chunk.lo.y, lo.y),
            std::min(chunk.lo.z, lo.z));
        chunk.hi = luisa::make_float3(
            std::max(chunk.hi.x, hi.x),
            std::max(chunk.hi.y, hi.y),
            std::max(chunk.hi.z, hi.z));
    }
    scene.lo = luisa::make_float3(
        std::min(scene.lo.x, lo.x),
        std::min(scene.lo.y, lo.y),
        std::min(scene.lo.z, lo.z));
    scene.hi = luisa::make_float3(
        std::max(scene.hi.x, hi.x),
        std::max(scene.hi.y, hi.y),
        std::max(scene.hi.z, hi.z));
}

static uint spatial_chunk_for(
    Scene &scene, const float transform[16], float chunk_size)
{
    require(transform != nullptr, "Invalid transform");
    require(std::isfinite(chunk_size) && chunk_size > 0.f,
            "Invalid chunk size");
    if (scene.spatial_chunk_size == 0.f)
        scene.spatial_chunk_size = chunk_size;
    require(scene.spatial_chunk_size == chunk_size,
            "All spatial chunks in a scene must use the same chunk size");

    const long double limit = std::ldexp(1.0L, 63);
    std::array<int64_t, 3> cell{};
    for (int axis = 0; axis < 3; ++axis) {
        require(std::isfinite(transform[12 + axis]), "Nonfinite transform");
        long double coordinate = std::floor(
            static_cast<long double>(transform[12 + axis]) / chunk_size);
        require(coordinate >= -limit && coordinate < limit,
                "Spatial chunk coordinate is out of range");
        cell[axis] = static_cast<int64_t>(coordinate);
    }

    auto it = scene.spatial_chunks.find(cell);
    if (it != scene.spatial_chunks.end()) return it->second;

    uint id = narrow(scene.chunks.size());
    scene.chunks.emplace_back();
    scene.spatial_chunks.emplace(cell, id);
    return id;
}

static uint spread_morton_10(uint value) noexcept
{
    value &= 0x3ffu;
    value = (value | (value << 16u)) & 0x030000ffu;
    value = (value | (value << 8u)) & 0x0300f00fu;
    value = (value | (value << 4u)) & 0x030c30c3u;
    value = (value | (value << 2u)) & 0x09249249u;
    return value;
}

static uint assembly_instance_morton_key(
    const AssemblyInstance &instance, float chunk_size) noexcept
{
    uint quantized[3]{};
    for (uint axis = 0u; axis < 3u; ++axis) {
        const double cell_position =
            double(instance.transform[axis * 4u + 3u]) / chunk_size;
        const double fraction = cell_position - std::floor(cell_position);
        quantized[axis] = std::min(
            1023u, static_cast<uint>(std::max(0.0, fraction) * 1024.0));
    }
    return spread_morton_10(quantized[0]) |
           (spread_morton_10(quantized[1]) << 1u) |
           (spread_morton_10(quantized[2]) << 2u);
}

static void sort_chunk_assembly_instances_spatially(Scene &scene)
{
    if (!(scene.spatial_chunk_size > 0.f)) return;
    struct SortEntry {
        uint key;
        uint original_index;
    };
    std::vector<SortEntry> order;
    std::vector<AssemblyInstance> sorted;
    for (auto &chunk : scene.chunks) {
        if (!chunk.mapped_assemblies.empty() || chunk.assemblies_view().size() < 2u) continue;
        require(chunk.assemblies_view().size() < INVALID,
                "Chunk assembly count exceeds GPU indexing");
        order.clear();
        order.reserve(chunk.assemblies_view().size());
        for (uint i = 0u; i < chunk.assemblies_view().size(); ++i)
            order.push_back({assembly_instance_morton_key(
                chunk.assemblies_view()[i], scene.spatial_chunk_size), i});
        std::sort(order.begin(), order.end(), [](const auto &a, const auto &b) {
            if (a.key != b.key) return a.key < b.key;
            return a.original_index < b.original_index;
        });
        sorted.clear();
        sorted.reserve(chunk.assemblies_view().size());
        for (const auto &entry : order)
            sorted.push_back(std::move(chunk.assemblies[entry.original_index]));
        chunk.assemblies.swap(sorted);
    }
}

// GPU geometry pipeline
// The LuisaCompute ABI accepts logical invocation dimensions; the backend
// derives native workgroup counts. Keep production and validation on the
// same helpers to prevent a workgroup/thread-count regression.
static void set_indirect_linear64(const lcompute::IndirectDispatchBufferVar &args,
                                 lcompute::UInt count, bool padded = false)
{
    using namespace lcompute;
    UInt logical = max(count, 1u);
    if (padded) logical = max(((count + 63u) / 64u) * 64u, 64u);
    args.set_dispatch_count(1u);
    args.set_kernel(0u, make_uint3(64u, 1u, 1u),
                    make_uint3(logical, 1u, 1u));
}

static void set_indirect_candidate_blocks64(
    const lcompute::IndirectDispatchBufferVar &args, lcompute::UInt blocks)
{
    using namespace lcompute;
    UInt columns = min(max(blocks, 1u), 65535u);
    UInt rows = max(1u, blocks / 65535u +
        cast<uint>((blocks % 65535u) != 0u));
    args.set_dispatch_count(1u);
    args.set_kernel(0u, make_uint3(64u, 1u, 1u),
                    make_uint3(columns * 64u, rows, 1u));
}

static void validate_indirect_dispatch_contract(
    lcompute::Device &gpu, lcompute::Stream &stream)
{
    using namespace lcompute;
    constexpr uint max_count = 65536u * 64u;
    auto hits = gpu.create_buffer<uint>(max_count);
    auto indirect = gpu.create_indirect_dispatch_buffer(1u);
    auto prepare_linear = gpu.compile<1>([&](IndirectDispatchBufferVar args, UInt n) {
        set_indirect_linear64(args, n);
    });
    auto prepare_padded = gpu.compile<1>([&](IndirectDispatchBufferVar args, UInt n) {
        set_indirect_linear64(args, n, true);
    });
    auto prepare_blocks = gpu.compile<1>([&](IndirectDispatchBufferVar args, UInt n) {
        set_indirect_candidate_blocks64(args, n);
    });
    auto mark_linear = gpu.compile<1>([&](UInt n) {
        set_block_size(64u, 1u, 1u);
        UInt i = dispatch_id().x;
        if_(i < n, [&] { hits->atomic(i).fetch_add(1u); });
    });
    auto mark_blocks = gpu.compile<2>([&](UInt n) {
        set_block_size(64u, 1u, 1u);
        UInt i = dispatch_id().x + dispatch_id().y * (65535u * 64u);
        if_(i < n, [&] { hits->atomic(i).fetch_add(1u); });
    });
    auto verify = [&](uint n, uint mode) {
        uint len = std::max(n, 1u);
        std::vector<uint> zero(len, 0u), result(len, INVALID);
        stream << hits.view(0u, len).copy_from(zero.data());
        if (mode == 0u)
            stream << prepare_linear(indirect, n).dispatch(1u);
        else if (mode == 1u)
            stream << prepare_padded(indirect, n).dispatch(1u);
        else
            stream << prepare_blocks(indirect, n / 64u).dispatch(1u);
        if (mode == 2u)
            stream << mark_blocks(n).dispatch(indirect, 0u, 1u);
        else
            stream << mark_linear(n).dispatch(indirect, 0u, 1u);
        stream << hits.view(0u, len).copy_to(result.data()) << synchronize();
        const uint expected = n ? 1u : 0u;
        for (uint i = 0u; i < len; ++i)
            if (result[i] != expected)
                throw std::runtime_error(
                    "Nanite indirect dispatch validation failed: mode=" +
                    std::to_string(mode) + ", count=" + std::to_string(n) +
                    ", index=" + std::to_string(i) + ", hits=" +
                    std::to_string(result[i]));
    };
    for (uint count : {0u, 1u, 63u, 64u, 65u, 1000u, 4'194'240u}) {
        verify(count, 0u);
        verify(count, 1u);
    }
    for (uint blocks : {0u, 1u, 2u, 65u, 65535u, 65536u})
        verify(blocks * 64u, 2u);
    std::fprintf(stderr, "[nanite] indirect dispatch validation PASS (20 cases)\n");
}

static CandidateCost candidate_block_cost(const Scene &scene, const Chunk &chunk, size_t block) {
    CandidateCost entry{};
    const size_t first = block * SHARED_CANDIDATE_BLOCK_SIZE;
    const size_t end = std::min(first + SHARED_CANDIDATE_BLOCK_SIZE, chunk.assemblies_view().size());
    require(first < end, "Invalid candidate block");
    for (size_t i = first; i < end; ++i) {
        const auto &a = scene.assemblies[chunk.assemblies_view()[i].assembly];
        entry.parts += std::max(a.parts.size(), a.proxy_parts.size());
        entry.states += std::max(a.group_state_count, a.proxy_group_state_count);
        entry.roots += assembly_root_work_bound(a);
    }
    entry.candidates = end - first;
    return entry;
}

static void build_candidate_block_bounds(const Scene &scene, const Chunk &chunk,
                                        std::vector<float4> &blocks, float4 &aggregate)
{
    aggregate = f4(0.f, 0.f, 0.f, 0.f);
    blocks.resize((chunk.assemblies_view().size() +
        SHARED_CANDIDATE_BLOCK_SIZE - 1u) /
        SHARED_CANDIDATE_BLOCK_SIZE);
    if (chunk.aggregate_assembly != INVALID)
        aggregate =
            transformed_assembly_sphere(
                scene, chunk.aggregate_instance);
    for (size_t block = 0u; block < blocks.size(); ++block) {
        const size_t first = block * SHARED_CANDIDATE_BLOCK_SIZE;
        const size_t end = std::min(
            first + SHARED_CANDIDATE_BLOCK_SIZE,
            chunk.assemblies_view().size());
        float3 lo = luisa::make_float3(
            std::numeric_limits<float>::max());
        float3 hi = luisa::make_float3(
            -std::numeric_limits<float>::max());
        for (size_t i = first; i < end; ++i) {
            const float4 sphere = transformed_assembly_sphere(
                scene, chunk.assemblies_view()[i]);
            const float3 radius = luisa::make_float3(
                sphere.w, sphere.w, sphere.w);
            lo = luisa::make_float3(
                std::min(lo.x, sphere.x - radius.x),
                std::min(lo.y, sphere.y - radius.y),
                std::min(lo.z, sphere.z - radius.z));
            hi = luisa::make_float3(
                std::max(hi.x, sphere.x + radius.x),
                std::max(hi.y, sphere.y + radius.y),
                std::max(hi.z, sphere.z + radius.z));
        }
        const float3 center = (lo + hi) * 0.5f;
        const float3 extent = (hi - lo) * 0.5f;
        blocks[block] = f4(center.x, center.y, center.z,
            std::sqrt(extent.x * extent.x +
                      extent.y * extent.y +
                      extent.z * extent.z));
    }
}


#include "nanite-basic-hierarchy-programs.inl"
#include "nanite-basic-visibility-programs.inl"
#include "nanite-basic-raster-programs.inl"
#include "nanite-basic-spatial.inl"

/* Exact source geometry, with conservative visibility independent of chunk membership. */
static std::function<void(const nanite_camera &, float, float, uint32_t, float)>
setup_basic(const Scene &scene, lcompute::Device &gpu,
            lcompute::Stream &upload_stream, lcompute::Stream &runtime_stream,
            const nanite_config &config, Residency &pages, Visibility &vis)
{
    using namespace lcompute;
    const uint width = config.width, height = config.height;
    const uint pixels = width * height;
    using MemoryClass=BasicGpuInventory::Class;
    using MemoryKind=BasicGpuInventory::Kind;
    auto account=[&]<class T>(Buffer<T> buffer,MemoryClass category) {
        vis.inventory.buffer(buffer,category);
        return buffer;
    };
    vis.inventory.buffer(pages.pool,MemoryClass::geometry);
    vis.inventory.buffer(pages.table,MemoryClass::streaming);
    vis.inventory.buffer(pages.requests,MemoryClass::streaming);
    vis.inventory.buffer(pages.request_epochs,MemoryClass::streaming);
    vis.inventory.buffer(pages.request_queue,MemoryClass::streaming);
    vis.inventory.buffer(pages.request_queue_count,MemoryClass::streaming);
    vis.inventory.buffer(pages.request_queue_overflow,MemoryClass::streaming);
    vis.inventory.buffer(pages.compact_requests,MemoryClass::streaming);
    vis.inventory.buffer(vis.depth,MemoryClass::frame);
    vis.inventory.buffer(vis.id,MemoryClass::frame);
    vis.inventory.buffer(vis.counts,MemoryClass::metadata);
    vis.inventory.buffer(vis.debug_counts,MemoryClass::metadata);
    vis.inventory.buffer(vis.clusters,MemoryClass::metadata);
    vis.inventory.buffer(vis.cluster_info,MemoryClass::metadata);
    vis.inventory.buffer(vis.cluster_bounds,MemoryClass::metadata);
    vis.inventory.buffer(vis.transforms,MemoryClass::instances);
    vis.inventory.buffer(vis.colors,MemoryClass::instances);
    BasicSetupUploads setup_uploads(gpu,upload_stream,env_enabled("NANITE_BASIC_BATCH_SETUP_UPLOADS"));
    auto immutable_upload=[&]<class T>(const char *name,const std::vector<T> &values) {
        auto buffer=vis.metadata?vis.metadata->get(name,gpu,upload_stream,values,vis.previous_metadata.get(),
            env_enabled("NANITE_BASIC_INCREMENTAL_GPU_TABLES"),&setup_uploads,
            env_enabled("NANITE_BASIC_GROWABLE_GPU_TABLES")):
            setup_uploads.get(values);
        return account(std::move(buffer),MemoryClass::metadata);
    };
    auto scratch_buffer=[&]<class T>(const char *name,size_t count) {
        auto create=[&](size_t capacity){return gpu.create_buffer<T>(capacity);};
        auto buffer=vis.scratch?vis.scratch->get<Buffer<T>>(name,count,sizeof(T),vis.previous_scratch.get(),create,
            env_enabled("NANITE_BASIC_GROWABLE_SCRATCH")):create(count);
        return account(std::move(buffer),MemoryClass::scratch);
    };
    auto scratch_indirect=[&](const char *name) {
        auto create=[&](size_t){return gpu.create_indirect_dispatch_buffer(1u);};
        using Resource=decltype(create(1u));
        auto resource=vis.scratch?vis.scratch->get<Resource>(name,1u,0u,vis.previous_scratch.get(),create):create(1u);
        vis.inventory.add(MemoryKind::indirect,resource.handle(),0u,MemoryClass::scratch);
        return resource;
    };
    require(scene.clusters.size() == scene.cluster_info.size(), "Invalid basic raster list");
    require(scene.clusters.size() < size_t(INVALID) / LANES, "Basic visibility ID capacity exceeded");

    std::vector<uint4> records;
    records.reserve(scene.clusters.size());
    for (uint id = 0u; id < scene.clusters.size(); ++id) {
        const auto &c=scene.clusters[id];
        const auto &info=scene.cluster_info[id];
        require(c.x<pages.offsets.size(),"Invalid virtual geometry page");
        require(info.x>0u&&info.x<=LANES,"Invalid source cluster size");
        records.push_back(u4(c.x,0u,info.x,c.y));
    }
    std::vector<uint> instances,source_cpu,args,draw_base_cpu,cut_count_cpu,cut_kind_cpu;
    std::vector<uint2> triangle_runs;
    uint64_t triangle_count=0u;
    std::vector<float> cut_error_cpu;
    std::vector<uint2> instance_meta;
    std::vector<float4> block_bounds;
    std::vector<uint2> block_ranges_cpu;
    require(scene.basic_instance_bounds.size()==scene.colors.size()&&
        scene.basic_instance_scales.size()==scene.colors.size(),"Missing instance bounds or scales");
    instances.reserve(scene.colors.size());
    auto raster_cut_enabled=[&](const Scene::BasicDraw &d) {
        // Adaptive sources are visibility lists. Their unused uniform
        // triangle cuts must not duplicate the active DAG's triangle IDs.
        return !scene.basic_draws[d.source_draw].adaptive_source||
            d.dag_group!=INVALID||d.kind==1u;
    };
    uint64_t raster_triangle_capacity=0u;
    for(const auto &d:scene.basic_draws)if(raster_cut_enabled(d))
        raster_triangle_capacity+=d.triangles;
    require(raster_triangle_capacity<=uint64_t(INVALID)/3u,"Basic raster triangle range exceeded");
    triangle_runs.reserve(records.size());
    uint64_t submitted_triangles=0u,padded_triangles=0u;
    const bool stable_bvh=env_enabled("NANITE_BASIC_STABLE_BVH")&&
        !env_enabled("NANITE_BASIC_REFERENCE")&&
        std::isfinite(scene.spatial_chunk_size)&&scene.spatial_chunk_size>0.f;
    for(uint draw=0u;draw<scene.basic_draws.size();++draw) {
        const auto &d=scene.basic_draws[draw];
        require(d.source_draw<=draw,"Invalid source cut");
        const auto &source=scene.basic_draws[d.source_draw];
        const bool original=d.source_draw==draw;
        require(d.cluster_count && !source.instances.empty(),"Empty basic draw");
        cut_count_cpu.push_back(d.cut_count);
        cut_error_cpu.push_back(d.error);
        cut_kind_cpu.push_back(d.kind);
        require(uint64_t(d.first_cluster)+d.cluster_count<=records.size(),"Invalid basic draw range");
        const bool raster_enabled=raster_cut_enabled(d);
        require(!raster_enabled||(triangle_count+d.triangles)*3u<=INVALID,"Basic draw vertex range exceeded");
        const uint first_vertex=narrow(triangle_count*3u);
        const uint instance_offset=narrow(instances.size());
        for(uint i=d.first_cluster;i<d.first_cluster+d.cluster_count;++i) {
            records[i].y=instance_offset;
            if(raster_enabled) {
                triangle_runs.push_back(u2(narrow(triangle_count),i));
                triangle_count+=records[i].z;
            }
        }
        args.push_back(narrow(triangle_count*3u-first_vertex));
        args.push_back(original?narrow(source.instances.size()):0u);
        args.push_back(first_vertex);args.push_back(0u);
        draw_base_cpu.push_back(instance_offset);
        if(!original) {
            if(raster_enabled)instances.resize(instances.size()+source.instances.size(),0u);
            continue;
        }
        auto ordered=source.instances;
        auto key=[&](uint id) {
            const auto &b=scene.basic_instance_bounds[id];
            return std::array<double,3>{std::floor(double(b.x)/scene.spatial_chunk_size),
                std::floor(double(b.y)/scene.spatial_chunk_size),std::floor(double(b.z)/scene.spatial_chunk_size)};
        };
        auto tile_key=[&](uint id) {
            const auto &b=scene.basic_instance_bounds[id];
            const double size=double(scene.spatial_chunk_size)*4.;
            return std::array<double,3>{std::floor(double(b.x)/size),
                std::floor(double(b.y)/size),std::floor(double(b.z)/size)};
        };
        std::sort(ordered.begin(),ordered.end(),[&](uint a,uint b){
            if(stable_bvh) {
                const auto ta=tile_key(a),tb=tile_key(b);
                if(ta!=tb)return ta<tb;
            }
            const auto ka=key(a),kb=key(b);
            if(ka!=kb)return ka<kb;
            if(stable_bvh&&vis.instance_lease) {
                const auto sa=vis.instance_lease->slots[a],sb=vis.instance_lease->slots[b];
                if(sa!=sb)return sa<sb;
            }
            return a<b;
        });
        const auto ranges=basic_tile_blocks(ordered.size(),
            [&](size_t i){return tile_key(ordered[i]);},stable_bvh);
        for(const auto &[begin,end]:ranges) {
            const uint block=narrow(block_bounds.size());
            block_ranges_cpu.push_back(u2(narrow(source_cpu.size()),narrow(end-begin)));
            std::array<double,3> lo,hi;
            lo.fill(std::numeric_limits<double>::infinity());
            hi.fill(-std::numeric_limits<double>::infinity());
            for(size_t j=begin;j<end;++j) {
                const uint id=ordered[j];const auto b=scene.basic_instance_bounds[id];
                const float c[3]={b.x,b.y,b.z};
                for(unsigned k=0;k<3;++k) {
                    lo[k]=std::min(lo[k],double(c[k])-b.w);
                    hi[k]=std::max(hi[k],double(c[k])+b.w);
                }
                instances.push_back(id);
                source_cpu.push_back(id);
                instance_meta.push_back(u2(draw,block));
            }
            const double x=(lo[0]+hi[0])*.5,y=(lo[1]+hi[1])*.5,z=(lo[2]+hi[2])*.5;
            const double dx=hi[0]-x,dy=hi[1]-y,dz=hi[2]-z;
            const double pad=1.e-4+1.e-6*std::max({std::abs(x),std::abs(y),std::abs(z)});
            block_bounds.push_back(f4(float(x),float(y),float(z),float(std::sqrt(dx*dx+dy*dy+dz*dz)+pad)));
        }
        submitted_triangles+=d.triangles*d.instances.size();
        padded_triangles+=uint64_t(d.cluster_count)*LANES*d.instances.size();
    }
    // Keep LOD selection on complete prototype cuts. For large cuts,
    // subdivide only the raster submission, never the selected topology.
    // Extra instance-list storage and draw fanout are strictly bounded.
    const bool cluster_batching=!env_enabled("NANITE_BASIC_REFERENCE")&&
        !env_enabled("NANITE_BASIC_NO_CLUSTER_CULL")&&
        scene.basic_local_cluster_bounds.size()==records.size();
    constexpr uint extra_draw_limit=2048u;
    constexpr uint extra_slot_limit=4u*1024u*1024u;
    uint extra_draws=0u,extra_slots=0u;
    std::vector<uint> raster_args_cpu,split_batch_ids;
    std::vector<uint4> raster_batch_meta_cpu;
    std::vector<uint2> raster_batch_ranges_cpu;
    uint64_t max_compact_candidates=0u;
    std::vector<float4> raster_batch_bounds_cpu;
    std::vector<uint64_t> raster_triangle_cost;
    for(uint draw=0u;draw<scene.basic_draws.size();++draw) {
        const auto &d=scene.basic_draws[draw];
        if(!raster_cut_enabled(d))continue;
        const uint n=narrow(scene.basic_draws[d.source_draw].instances.size());
        const uint original_base=draw_base_cpu[draw];
        uint batches=1u;
        if(cluster_batching&&!d.adaptive_source&&d.dag_group==INVALID&&d.cluster_count>16u) {
            const uint desired=1u+(d.cluster_count-1u)/8u;
            const uint slots_left=extra_slot_limit-extra_slots;
            const uint by_memory=n?slots_left/n:0u;
            batches=std::max(1u,std::min({desired,1u+extra_draw_limit-extra_draws,by_memory}));
        }
        if(batches>1u) {
            extra_draws+=batches-1u;
            extra_slots+=batches*n;
        }
        uint vertex=args[draw*4u+2u];
        uint consumed=0u;
        for(uint b=0u;b<batches;++b) {
            const uint count=d.cluster_count/batches+uint(b<d.cluster_count%batches);
            const uint begin=d.first_cluster+consumed;
            consumed+=count;
            uint base=original_base;
            if(batches>1u) {
                base=narrow(instances.size());
                require(uint64_t(base)+n<=INVALID,"Basic raster batch instance range exceeded");
                instances.resize(size_t(base)+n,0u);
            }
            uint verts=0u;
            std::array<double,3> lo,hi;
            lo.fill(std::numeric_limits<double>::infinity());
            hi.fill(-std::numeric_limits<double>::infinity());
            for(uint j=begin;j<begin+count;++j) {
                records[j].y=base;
                verts+=records[j].z*3u;
                if(batches>1u) {
                    const auto sphere=scene.basic_local_cluster_bounds[j];
                    const double c[3]={sphere.x,sphere.y,sphere.z};
                    for(unsigned k=0;k<3;++k) {
                        lo[k]=std::min(lo[k],c[k]-double(sphere.w));
                        hi[k]=std::max(hi[k],c[k]+double(sphere.w));
                    }
                }
            }
            float4 bound=f4(0.f,0.f,0.f,0.f);
            if(batches>1u) {
                const float x=float((lo[0]+hi[0])*.5),y=float((lo[1]+hi[1])*.5),z=float((lo[2]+hi[2])*.5);
                double radius=0.;
                for(uint j=begin;j<begin+count;++j) {
                    const auto sphere=scene.basic_local_cluster_bounds[j];
                    const double dx=double(sphere.x)-x,dy=double(sphere.y)-y,dz=double(sphere.z)-z;
                    radius=std::max(radius,std::sqrt(dx*dx+dy*dy+dz*dz)+double(sphere.w));
                }
                const double pad=1.e-4+1.e-6*std::max({radius,std::abs(double(x)),std::abs(double(y)),std::abs(double(z))});
                bound=f4(x,y,z,float(radius+pad));
                split_batch_ids.push_back(narrow(raster_batch_meta_cpu.size()));
            }
            raster_batch_bounds_cpu.push_back(bound);
            raster_batch_meta_cpu.push_back(u4(draw,base,original_base,uint(batches>1u)));
            raster_batch_ranges_cpu.push_back(u2(begin,count));
            max_compact_candidates+=uint64_t(count)*n;
            raster_args_cpu.insert(raster_args_cpu.end(),{verts,batches>1u?0u:args[draw*4u+1u],vertex,0u});
            raster_triangle_cost.push_back(verts/3u);
            vertex+=verts;
        }
        require(consumed==d.cluster_count&&vertex==args[draw*4u+2u]+args[draw*4u],"Invalid basic raster partition");
    }
    const uint raster_batch_count=narrow(raster_batch_meta_cpu.size());
    const uint split_batch_count=narrow(split_batch_ids.size());
    require(triangle_count==raster_triangle_capacity&&!triangle_runs.empty(),"Invalid compact triangle stream");
    const uint64_t directory_count=(triangle_count+63u)/64u+1u;
    require(uint64_t(instances.size())+uint64_t(triangle_runs.size())*2u+directory_count<=INVALID,
            "Basic raster address range exceeded");
    const uint triangle_offset=narrow(instances.size());
    const uint input_count=narrow(source_cpu.size());
    auto source_instances=immutable_upload("source_instances",source_cpu);
    instances.reserve(instances.size()+triangle_runs.size()*2u+size_t(directory_count));
    for(auto run:triangle_runs) {
        instances.push_back(run.x);instances.push_back(run.y);
    }
    const uint directory_offset=narrow(instances.size());
    size_t cursor=0u;
    for(uint64_t block=0u;block<directory_count;++block) {
        const uint64_t t=block*64u;
        while(cursor+1u<triangle_runs.size()&&triangle_runs[cursor+1u].x<=t)++cursor;
        instances.push_back(narrow(cursor));
    }
    const uint64_t compact_words=uint64_t(triangle_runs.size())*2u+directory_count;
    std::fprintf(stderr,"[basic] triangle directory: %llu words instead of %llu (%.2f MiB vs %.2f MiB)\n",
        (unsigned long long)compact_words,(unsigned long long)triangle_count,
        double(compact_words)*4./1048576.,double(triangle_count)*4./1048576.);
    const uint draw_count=narrow(args.size()/4u);
    auto raster_list=immutable_upload("raster_list",records);
    auto instance_ids=account(setup_uploads.get(instances),MemoryClass::metadata);
    auto draw_args=account(setup_uploads.get(args),MemoryClass::metadata);
    auto raster_args=account(setup_uploads.get(raster_args_cpu),MemoryClass::metadata);
    auto raster_batch_meta=immutable_upload("raster_batch_meta",raster_batch_meta_cpu);
    auto raster_batch_bounds=immutable_upload("raster_batch_bounds",raster_batch_bounds_cpu);
    auto split_batches=immutable_upload("split_batches",split_batch_ids);
    std::fprintf(stderr,"[basic] %u raster batches (%u spatially culled), %.2f MiB extra instance lists\n",
        raster_batch_count,split_batch_count,double(extra_slots)*sizeof(uint)/1048576.);
    std::fprintf(stderr,"[basic] %u draws in one render pass; %llu source triangles/frame; %llu padded triangles eliminated; %zu unique triangle IDs\n",
        draw_count,(unsigned long long)submitted_triangles,
        (unsigned long long)(padded_triangles-submitted_triangles),size_t(triangle_count));
    std::array<uint,4> count_values{narrow(records.size()),narrow(records.size()),0u,0u};
    std::array<uint,38> debug_values{};
    setup_uploads.flush();
    upload_stream << vis.counts.copy_from(count_values.data())
                  << vis.debug_counts.copy_from(debug_values.data())
                  << synchronize();

    const bool voxel_selection=!scene.basic_voxel_words.empty()&&!env_enabled("NANITE_BASIC_NO_VOXELS");
    require(scene.basic_voxel_cluster_base.size()==scene.clusters.size(),"Missing voxel cluster metadata");
    auto voxel_meta=immutable_upload("voxel_meta",scene.basic_voxel_cluster_base);
    auto voxel_bricks=immutable_upload("voxel_bricks",scene.basic_voxel_words);
    const bool persistent_instances=bool(vis.instance_lease);
    auto transform_slots=immutable_upload("transform_slots",persistent_instances?vis.instance_lease->slots:std::vector<uint>{});
    auto physical_instance=[&](UInt id) -> UInt {
        if(persistent_instances)return transform_slots->read(id);
        return id;
    };
    auto raster_shader = create_hardware_raster_shader(gpu,false,true,voxel_selection,false,pages.packed_geometry,persistent_instances);
    const auto cell_center_radius=scene.basic_cell_center_radius;
    const float chunk_size=scene.spatial_chunk_size;
    auto target = vis.basic_frame?vis.basic_frame->target:
        gpu.create_image<uint>(PixelStorage::INT2,make_uint2(width,height),1u,false,true);
    auto depth = vis.basic_frame?vis.basic_frame->attachment:
        gpu.create_depth_buffer(DepthFormat::D32,make_uint2(width,height));
    vis.inventory.add(MemoryKind::image,target.handle(),uint64_t(pixels)*8u,MemoryClass::frame);
    vis.inventory.add(MemoryKind::depth,depth.handle(),uint64_t(pixels)*4u,MemoryClass::frame);
    auto clear = vis.basic_frame?vis.basic_frame->clear_shader:gpu.compile<1>([&] {
        UInt i = dispatch_id().x;
        target->write(make_uint2(i % width, i / width), make_uint4(INVALID, FAR_DEPTH, 0u, 0u));
    });
    auto copy = vis.basic_frame?vis.basic_frame->resolve_shader:gpu.compile<1>([&] {
        UInt i = dispatch_id().x;
        UInt4 value = target->read(make_uint2(i % width, i / width));
        vis.id->write(i, value.x);
        vis.depth->write(i, value.y);
    });
    #include "nanite-basic-visibility.inl"
    #include "nanite-basic-compact.inl"
#if NANITE_DEBUG_TIMING
    auto label_basic=[&](const char *name,uint64_t handle) {
        const std::string query="vk_timeline_label:shader:"+std::to_string(handle)+":"+name;
        (void)gpu.query(luisa::string_view{query});
    };
    label_basic("BasicClear",clear.handle());
    label_basic("BasicVisibilityResolve",copy.handle());
    label_basic("BasicPrepareCuts",prepare_cuts.handle());
    label_basic("BasicBVHDispatch",prepare_hierarchy.handle());
    label_basic("BasicBVHTraverse",cull_blocks.handle());
    label_basic("BasicInstanceCull",cull_first.handle());
    label_basic("BasicInstanceRecovery",recover.handle());
    label_basic("BasicAdaptiveLOD",select_dag_groups.handle());
    label_basic("BasicAdaptiveDraws",select_dag_draws.handle());
    label_basic("BasicRasterBatchCull",cull_raster_batches.handle());
    label_basic("BasicRaster",raster_shader->handle());
    label_basic("BasicHZBBase",hzb_base.handle());
    label_basic("BasicHZBReduce",hzb_reduce.handle());
    label_basic("BasicPageRequests",request_cut_pages.handle());
    label_basic("BasicCompactRequests",compact_page_requests.handle());
    label_basic("BasicOverflowRankClear",clear_overflow_ranks.handle());
    if(compact_enabled) {
        label_basic("BasicClusterEmit",compact_emit.handle());
        label_basic("BasicClusterBin",compact_scatter.handle());
        label_basic("BasicClusterDraw",compact_shader->handle());
        label_basic("BasicClusterArgs",compact_prepare.handle());
        label_basic("BasicClusterHZBRecovery",compact_recover.handle());
    }
#endif
    const bool profile=env_enabled("NANITE_BASIC_PROFILE");
    // Sparse screen samples are strictly diagnostic. The render path never
    // waits for them and no dense world-space occupancy buffer is needed.
    constexpr uint sample_side=128u;
    auto sample_depth=scratch_buffer.operator()<uint>("sample_depth",sample_side*sample_side);
    auto gather_depth=gpu.compile<1>([&] {
        UInt i=dispatch_id().x;
        UInt x=min(((i%sample_side)*2u+1u)*width/(2u*sample_side),width-1u);
        UInt y=min(((i/sample_side)*2u+1u)*height/(2u*sample_side),height-1u);
        sample_depth->write(i,vis.depth->read(y*width+x));
    });
    struct DiagnosticReadback {
        lcompute::Event event;
        uint64_t fence{};
        bool pending=false,has_depth=false;
        nanite_camera camera{};
        std::vector<uint> counts,batches,depth;
        DiagnosticReadback(lcompute::Device &gpu,uint draws,uint batches_count,uint samples):
            event(gpu.create_event()),counts(draws),batches(batches_count),depth(samples) {}
    };
    auto diagnostic=std::make_shared<DiagnosticReadback>(gpu,draw_count,raster_batch_count,sample_side*sample_side);
    setup_uploads.flush();
    if(setup_uploads.enabled)
        std::fprintf(stderr,"[basic-setup] %zu table uploads in %zu synchronized batches; peak staging %.2f MiB\n",
            setup_uploads.commands_count,setup_uploads.batches,double(setup_uploads.peak_bytes)/1048576.);
    if(vis.metadata) {
        const auto &m=*vis.metadata;
        std::fprintf(stderr,"[basic-metadata] retained %zu tables (%.2f MiB), patched %zu (%.2f MiB in %zu ranges), resized %zu, total upload %.2f MiB, CPU mirror %.2f MiB, GPU spare %.2f MiB\n",
            m.retained_tables,double(m.retained_bytes)/1048576.,m.patched_tables,double(m.patched_bytes)/1048576.,
            m.patch_commands,m.resized_tables,double(m.uploaded_bytes)/1048576.,double(m.bytes)/1048576.,double(m.slack_bytes)/1048576.);
    }
    if(vis.scratch) {
        const auto &r=*vis.scratch;
        std::fprintf(stderr,"[basic-scratch] reused %zu resources (%.2f MiB), allocated %zu (%.2f MiB), spare %.2f MiB\n",
            r.retained_resources,double(r.retained_bytes)/1048576.,
            r.allocated_resources,double(r.allocated_bytes)/1048576.,double(r.spare_bytes)/1048576.);
    }
    std::fprintf(stderr,"[basic-memory] nominal GPU %.2f MiB across %zu resources (%zu unpriced indirect buffers)\n",
        double(vis.inventory.total)/1048576.,vis.inventory.resources.size(),vis.inventory.unknown);
    vis.previous_scratch.reset();
    vis.previous_bvh_slots.reset();
    vis.previous_bvh_topology.reset();
    vis.previous_bvh_bounds_cache.reset();
    vis.previous_metadata.reset(); // no chain of retired metadata directories
    return [=, &stream = runtime_stream, &pages, &vis, sample_count=0u, sum_ms=0., max_ms=0.,
            history_valid=false,previous=nanite_camera{},request_epoch=0u,diagnostic_frame=0u]
           (const nanite_camera &camera, float lod_pixels, float, uint32_t, float) mutable {
        (void)visibility_resources;
        (void)compact_resources;
        (void)hierarchy_programs; // keep the shared executable directory alive
        (void)visibility_programs;
        (void)streaming_programs;
        (void)raster_maintenance_programs;
        (void)compact_programs;
        (void)hybrid_resources;
        (void)hybrid_programs;
        (void)compact_visibility_programs;
        ++diagnostic_frame;
        if(diagnostic->pending&&diagnostic->event.is_completed(diagnostic->fence)) {
            vis.basic_submitted_triangles=0u;vis.basic_visible_instances=0u;
            for(uint j=0;j<draw_count;++j)vis.basic_visible_instances+=diagnostic->counts[j];
            for(uint j=0;j<raster_batch_count;++j)vis.basic_submitted_triangles+=raster_triangle_cost[j]*diagnostic->batches[j];
            vis.basic_stats_valid=true;
            if(diagnostic->has_depth) {
                const auto &c=diagnostic->camera;
                auto &cells=vis.basic_visible_cells;cells.clear();
                for(uint j=0;j<sample_side*sample_side;++j) {
                    const float z=std::bit_cast<float>(diagnostic->depth[j]);
                    if(!std::isfinite(z)||z<=0.f)continue;
                    const uint px=std::min(((j%sample_side)*2u+1u)*width/(2u*sample_side),width-1u);
                    const uint py=std::min(((j/sample_side)*2u+1u)*height/(2u*sample_side),height-1u);
                    const double x=(2.*(double(px)+.5)/width-1.)*c.tan_half_fov_y*double(width)/height*z;
                    const double y=(1.-2.*(double(py)+.5)/height)*c.tan_half_fov_y*z;
                    std::array<int64_t,3> cell{};bool valid=true;
                    for(unsigned k=0;k<3;++k) {
                        const double v=std::floor((double(c.position[k])+double(c.forward[k])*z+
                            double(c.right[k])*x+double(c.up[k])*y)/chunk_size);
                        if(!std::isfinite(v)||std::abs(v)>1073741824.){valid=false;break;}
                        cell[k]=int64_t(v);
                    }
                    if(valid)cells.push_back(cell);
                }
                std::sort(cells.begin(),cells.end());cells.erase(std::unique(cells.begin(),cells.end()),cells.end());
            }
            diagnostic->pending=false;
        }
        const bool async_measure=!diagnostic->pending&&
            (diagnostic_frame==1u||diagnostic_frame%(camera.debug_render_cells?15u:60u)==0u);
        if(profile)stream << synchronize();
        const auto started=std::chrono::steady_clock::now();
        CommandList commands;
        commands << depth.clear(1.f);
        commands << clear().dispatch(pixels);
        if(hybrid_enabled)commands << hybrid_clear(hybrid_count,hybrid_depth,hybrid_id).dispatch(pixels);
        RasterState state{.cull_mode = CullMode::None,
                          .depth_state = DepthState{true, Comparison::Less, true}};
        MeshFormat format;
        auto eye=f4(camera.position[0],camera.position[1],camera.position[2],camera.near_plane);
        auto fwd=f4(camera.forward[0],camera.forward[1],camera.forward[2]);
        auto right=f4(camera.right[0],camera.right[1],camera.right[2],camera.tan_half_fov_y*float(width)/float(height));
        auto up=f4(camera.up[0],camera.up[1],camera.up[2],camera.tan_half_fov_y);
        const bool explicit_volume=camera.render_axes[0]>0.f&&camera.render_axes[1]>0.f&&camera.render_axes[2]>0.f;
        const float default_radius=std::max(.5f,float(cell_center_radius[3]))*chunk_size;
        const auto volume_center=explicit_volume?
            f4(camera.render_center[0],camera.render_center[1],camera.render_center[2],0.f):
            f4((float(cell_center_radius[0])+.5f)*chunk_size,
               (float(cell_center_radius[1])+.5f)*chunk_size,
               (float(cell_center_radius[2])+.5f)*chunk_size,0.f);
        const auto volume_inv=explicit_volume?
            f4(1.f/camera.render_axes[0],1.f/camera.render_axes[1],1.f/camera.render_axes[2],0.f):
            f4(1.f/default_radius,1.f/default_radius,1.f/default_radius,0.f);
        auto prev_eye=f4(previous.position[0],previous.position[1],previous.position[2],previous.near_plane);
        auto prev_fwd=f4(previous.forward[0],previous.forward[1],previous.forward[2]);
        auto prev_right=f4(previous.right[0],previous.right[1],previous.right[2],previous.tan_half_fov_y*float(width)/float(height));
        auto prev_up=f4(previous.up[0],previous.up[1],previous.up[2],previous.tan_half_fov_y);
        auto draw=[&](bool compact) {
            BasicRasterCameraConstants uniform{};
            auto &constants=uniform.camera;
            uniform.render_center[0]=volume_center.x;
            uniform.render_center[1]=volume_center.y;
            uniform.render_center[2]=volume_center.z;
            uniform.render_inv_axes[0]=volume_inv.x;
            uniform.render_inv_axes[1]=volume_inv.y;
            uniform.render_inv_axes[2]=volume_inv.z;
            std::copy_n(camera.position, 3u, constants.eye);
            constants.eye[3] = camera.near_plane;
            std::copy_n(camera.forward, 3u, constants.forward);
            std::copy_n(camera.right, 3u, constants.right);
            constants.right[3] = camera.tan_half_fov_y * float(width) / float(height);
            std::copy_n(camera.up, 3u, constants.up);
            constants.up[3] = camera.tan_half_fov_y;
            constants.width = width;
            constants.height = height;
            constants.padding[0] = triangle_offset;
            constants.padding[1] = directory_offset;
            const auto &shader=compact?compact_shader:raster_shader;
            auto launcher = shader->launcher();
            auto bindings = shader->bindings();
            for (uint i = 0u; i < bindings.size(); ++i) {
                const auto &binding = bindings[i];
                if (binding.kind == NativeShaderResourceKind::StructuredBuffer) {
                    switch (binding.register_index) {
                        case 0u: launcher.add_buffer_by_index(i, raster_list.view(), Usage::READ); break;
                        case 4u: launcher.add_buffer_by_index(i, pages.pool.view(), Usage::READ); break;
                        case 5u: launcher.add_buffer_by_index(i, vis.transforms.view(), Usage::READ); break;
                        case 8u:
                            if(compact)launcher.add_buffer_by_index(i,compact_work.view(),Usage::READ);
                            else launcher.add_buffer_by_index(i,instance_ids.view(),Usage::READ);
                            break;
                        case 9u: launcher.add_buffer_by_index(i, pages.table.view(), Usage::READ); break;
                        case 10u: launcher.add_buffer_by_index(i, voxel_meta.view(), Usage::READ); break;
                        case 11u: launcher.add_buffer_by_index(i, voxel_bricks.view(), Usage::READ); break;
                        case 12u: launcher.add_buffer_by_index(i, transform_slots.view(), Usage::READ); break;
                        default: throw std::runtime_error("Unexpected basic raster SRV");
                    }
                } else if (binding.kind == NativeShaderResourceKind::RWStructuredBuffer && binding.register_index == 6u) {
                    launcher.add_buffer_by_index(i, vis.depth.view(), Usage::READ_WRITE);
                } else throw std::runtime_error("Unexpected basic raster resource");
            }
            launcher.add_uniform(uniform);
            luisa::vector<RasterMesh> meshes;
            meshes.emplace_back(luisa::span<VertexBufferView const>{}, LANES * 3u, 1u, 0u);
            auto selected_args=compact?compact_args.view():(compact_enabled?compact_fallback.view():raster_args.view());
            commands << std::move(launcher).draw_indirect_batch(std::move(meshes),
                selected_args, compact?32u:raster_batch_count, 4u*sizeof(uint32_t), format,
                Viewport{0u, 0u, width, height}, state, &depth, target.view());
        };
        auto draw_selected=[&](bool current_hzb) {
            if(compact_enabled) {
                commands << compact_reset(compact_count,compact_deferred_count,compact_recovery_count,compact_histogram,compact_cursor,!current_hzb).dispatch(32u);
                commands << compact_emit(compact_count,compact_queue,compact_histogram,hybrid_count,hybrid_queue,hybrid_flags,voxel_meta,transform_slots,vis.transforms,instance_scales,mip_info,hzb,raster_list,compact_bounds,compact_capacity,hybrid_capacity,raster_args,compact_ranges,raster_batch_meta,instance_ids,compact_deferred_count,compact_deferred,raster_batch_count,eye,fwd,right,up,volume_center,volume_inv,current_hzb,
                    !current_hzb&&occlusion&&history_valid,prev_eye,prev_fwd,prev_right,prev_up)
                    .dispatch(raster_batch_count*64u);
                commands << compact_prepare(compact_dispatch,compact_count,compact_deferred_count,compact_recovery_count,compact_overflow,compact_histogram,compact_work,compact_cursor,compact_args,compact_capacity,!current_hzb).dispatch(1u);
                commands << compact_scatter(compact_count,compact_overflow,compact_queue,raster_list,compact_work,compact_cursor,hybrid_flags,hybrid_enabled).dispatch(compact_dispatch,0u,1u);
                commands << compact_fallback_args(compact_overflow,raster_args,compact_fallback,raster_batch_count).dispatch(raster_batch_count);
                draw(true);
            }
            draw(false);
        };
        auto pyramid=[&]{
            commands << hzb_base().dispatch(mip_cpu[0].y,mip_cpu[0].z);
            for(uint i=1u;i<mip_count;++i)
                commands << hzb_reduce(i).dispatch(mip_cpu[i].y,mip_cpu[i].z);
        };
        auto refine_dag=[&] {
            if(!dag_draw_count)return;
            for(auto it=dag_levels_cpu.rbegin();it!=dag_levels_cpu.rend();++it) {
                if(it->y)commands << select_dag_groups(dag_group_order,dag_group_meta,draw_args,dag_group_bounds,instance_ids,draw_base,dag_parents,dag_state,dag_group_bases,vis.transforms,instance_scales,transform_slots,dag_group_errors,pages.table,pages.request_epochs,pages.requests,pages.request_queue_count,pages.request_queue,pages.request_queue_overflow,pages.request_queue_capacity,it->x,it->y,eye,fwd,right,up,
                    detail_selection?lod_pixels:0.f,request_epoch,volume_center,volume_inv).dispatch(it->y*64u);
            }
            commands << select_dag_draws(dag_draw_meta,draw_args,dag_draw_bounds,dag_state,dag_group_bases,instance_ids,draw_base,vis.transforms,instance_scales,transform_slots,dag_draw_count,eye,fwd,right,up,volume_center,volume_inv).dispatch(dag_draw_count*64u);
        };
        const bool measure=async_measure||(profile&&sample_count==119u);
        if(virtual_pages) {
            if(request_epoch==std::numeric_limits<uint>::max()) {
                commands << clear_epochs(pages.request_epochs,page_count).dispatch(page_count);
                request_epoch=0u;
            }
            ++request_epoch;
            commands << clear_page_queue(pages.request_queue_count,pages.request_queue_overflow).dispatch(1u);
            commands << prepare_cuts(dag_kind,cut_ready,cut_priority,cut_ranges,cut_pages,pages.table,draw_count).dispatch(draw_count);
        }
        if(culling) {
            commands << reset_draws(draw_args,draw_count).dispatch(draw_count);
            commands << reset_blocks(active_block_count,hierarchy_counts,hierarchy_queue,hierarchy_level_count,hierarchy_root,hierarchy_root_node).dispatch(hierarchy_level_count);
            for(uint level=hierarchy_level_count;level-- >0u;) {
                const uint next_first=level?hierarchy_levels[level-1u].x:0u;
                commands << prepare_hierarchy(hierarchy_dispatch,hierarchy_counts,level).dispatch(1u);
                commands << cull_blocks(hierarchy_counts,hierarchy_queue,coarse_bounds,node_meta,node_children,active_block_count,active_blocks,
                    indexed_bvh,level,hierarchy_levels[level].x,next_first,eye,fwd,right,up,volume_center,volume_inv)
                    .dispatch(hierarchy_dispatch,0u,1u);
            }
            commands << prepare_visible_blocks(visible_dispatch,active_block_count).dispatch(1u);
            commands << cull_first(active_block_count,block_ranges,active_blocks,deferred,instance_metadata,source_instances,instance_bounds,transform_slots,mip_info,hzb,draw_args,instance_ids,draw_base,dag_kind,cut_counts,cut_kinds,instance_scales,cut_errors,cut_priority,cut_ready,occlusion&&history_valid,eye,fwd,right,up,
                prev_eye,prev_fwd,prev_right,prev_up,detail_selection?lod_pixels:0.f,volume_center,volume_inv).dispatch(visible_dispatch,0u,1u);
        }
        if(culling) {
            refine_dag();
            commands << prepare_raster_batches(raster_batch_meta,draw_args,raster_args,dag_kind,raster_batch_count).dispatch(raster_batch_count);
            if(split_batch_count)commands << cull_raster_batches(split_batches,raster_batch_meta,draw_args,raster_batch_bounds,instance_ids,instance_scales,transform_slots,vis.transforms,raster_args,split_batch_count,eye,fwd,right,up,volume_center,volume_inv).dispatch(split_batch_count*64u);
        }
        draw_selected(false);
        if(measure)commands << snapshot_counts(dag_kind,draw_args,raster_args,profile_counts,raster_profile_counts,draw_count,raster_batch_count,false).dispatch(std::max(draw_count,raster_batch_count));
        if(occlusion) {
            if(history_valid) {
                pyramid();
                if(compact_enabled) {
                    // Retest clusters hidden by historical depth against the
                    // current first-pass depth before recovering instances.
                    // Keep the deferred pass separate so its bounded output
                    // can never overflow due to unrelated recovery work.
                    commands << compact_reset(compact_count,compact_deferred_count,compact_recovery_count,compact_histogram,compact_cursor,false).dispatch(32u);
                    commands << compact_recovery_args(compact_recovery_dispatch,compact_recovery_count).dispatch(1u);
                    commands << compact_recover(compact_count,compact_queue,compact_histogram,hybrid_count,hybrid_queue,hybrid_flags,voxel_meta,transform_slots,vis.transforms,instance_scales,mip_info,hzb,raster_list,compact_bounds,compact_capacity,hybrid_capacity,compact_recovery_count,compact_deferred,eye,fwd,right,up).dispatch(compact_recovery_dispatch,0u,1u);
                    commands << compact_prepare(compact_dispatch,compact_count,compact_deferred_count,compact_recovery_count,compact_overflow,compact_histogram,compact_work,compact_cursor,compact_args,compact_capacity,false).dispatch(1u);
                    commands << compact_scatter(compact_count,compact_overflow,compact_queue,raster_list,compact_work,compact_cursor,hybrid_flags,hybrid_enabled).dispatch(compact_dispatch,0u,1u);
                    draw(true);
                }
                commands << reset_draws(draw_args,draw_count).dispatch(draw_count);
                commands << recover(active_block_count,block_ranges,active_blocks,deferred,instance_metadata,source_instances,instance_bounds,transform_slots,mip_info,hzb,draw_args,instance_ids,draw_base,dag_kind,cut_counts,cut_kinds,instance_scales,cut_errors,cut_priority,cut_ready,eye,fwd,right,up,detail_selection?lod_pixels:0.f,volume_center,volume_inv).dispatch(visible_dispatch,0u,1u);
                refine_dag();
                commands << prepare_raster_batches(raster_batch_meta,draw_args,raster_args,dag_kind,raster_batch_count).dispatch(raster_batch_count);
                if(split_batch_count)commands << cull_raster_batches(split_batches,raster_batch_meta,draw_args,raster_batch_bounds,instance_ids,instance_scales,transform_slots,vis.transforms,raster_args,split_batch_count,eye,fwd,right,up,volume_center,volume_inv).dispatch(split_batch_count*64u);
                draw_selected(true);
                if(measure)commands << snapshot_counts(dag_kind,draw_args,raster_args,profile_counts,raster_profile_counts,draw_count,raster_batch_count,true).dispatch(std::max(draw_count,raster_batch_count));
            }
            pyramid();
            history_valid=true;previous=camera;
        }
        if(virtual_pages) {
            commands << request_cut_pages(cut_priority,cut_ranges,cut_pages,pages.request_epochs,pages.requests,
                pages.request_queue_count,pages.request_queue,pages.request_queue_overflow,pages.request_queue_capacity,draw_count,request_epoch).dispatch(draw_count);
            commands << compact_page_requests(pages.request_queue_count,pages.request_queue,pages.compact_requests,pages.requests,pages.request_queue_capacity).dispatch(pages.request_queue_capacity);
            if(page_count>pages.request_queue_capacity) {
                commands << prepare_overflow_rank_clear(overflow_rank_dispatch,pages.request_queue_overflow,page_count).dispatch(1u);
                commands << clear_overflow_ranks(pages.request_queue_overflow,pages.requests,page_count).dispatch(overflow_rank_dispatch,0u,1u);
            }
        }
        if(hybrid_enabled) {
            commands << hybrid_prepare(hybrid_count,hybrid_capacity,hybrid_dispatch).dispatch(1u);
            commands << hybrid_raster(hybrid_count,hybrid_queue,raster_list,pages.table,pages.pool,transform_slots,vis.transforms,hybrid_depth,hybrid_id,hybrid_capacity,true,eye,fwd,right,up,volume_center,volume_inv).dispatch(hybrid_dispatch,0u,1u);
            commands << hybrid_raster(hybrid_count,hybrid_queue,raster_list,pages.table,pages.pool,transform_slots,vis.transforms,hybrid_depth,hybrid_id,hybrid_capacity,false,eye,fwd,right,up,volume_center,volume_inv).dispatch(hybrid_dispatch,0u,1u);
            commands << hybrid_resolve(target,hybrid_depth,hybrid_id).dispatch(pixels);
        } else commands << copy().dispatch(pixels);
        if(async_measure) {
            diagnostic->camera=camera;
            diagnostic->has_depth=camera.debug_render_cells!=0u;
            if(diagnostic->has_depth) {
                commands << gather_depth().dispatch(sample_side*sample_side);
                commands << sample_depth.view(0u,sample_side*sample_side).copy_to(diagnostic->depth.data());
            }
            commands << profile_counts.view(0u,draw_count).copy_to(diagnostic->counts.data())
                     << raster_profile_counts.view(0u,raster_batch_count).copy_to(diagnostic->batches.data());
        }
        stream << std::move(commands.commit());
        if(async_measure) {
            auto signal=diagnostic->event.signal();
            diagnostic->fence=signal.fence;diagnostic->pending=true;
            stream << std::move(signal);
        }
        if(profile) {
            stream << synchronize();
            const double ms=std::chrono::duration<double,std::milli>(
                std::chrono::steady_clock::now()-started).count();
            sum_ms+=ms;max_ms=std::max(max_ms,ms);
            if(++sample_count==120u) {
                std::vector<uint> counts(draw_count),batch_counts(raster_batch_count);
                stream << profile_counts.view(0u,draw_count).copy_to(counts.data())
                       << raster_profile_counts.view(0u,raster_batch_count).copy_to(batch_counts.data()) << synchronize();
                uint64_t drawn=0u,visible_instances=0u;
                for(uint i=0u;i<draw_count;++i)visible_instances+=counts[i];
                for(uint i=0u;i<raster_batch_count;++i)drawn+=raster_triangle_cost[i]*batch_counts[i];
                std::fprintf(stderr,"[basic-profile] mean %.3f ms, max %.3f ms, submitted %llu / %llu resident triangles; %llu / %u instances\n",
                    sum_ms/sample_count,max_ms,(unsigned long long)drawn,(unsigned long long)submitted_triangles,
                    (unsigned long long)visible_instances,input_count);
                sample_count=0u;sum_ms=max_ms=0.;
            }
        }
    };
}

static auto setup(
    const Scene &scene,
    lcompute::Device &gpu,
    lcompute::Stream &stream,
    lcompute::Stream &runtime_stream,
    const nanite_config &config,
    Residency &pages,
    Visibility &vis
#if NANITE_DEBUG_TIMING
    , nanite_debug_timings *timings
#endif
)
{
    using namespace lcompute;

    if (scene.load_progress) scene.load_progress("Preparing GPU metadata and pipelines", 0u, 0u);
    const uint width = config.width, height = config.height;
    const uint pixels = width * height;
    const bool raster_unbucketed = env_enabled("NANITE_RASTER_UNBUCKETED");
    const bool disable_occlusion = env_enabled("NANITE_DISABLE_OCCLUSION");
    const bool disable_cones = env_enabled("NANITE_DISABLE_CONE_CULLING");
    const bool disable_assembly_proxies = env_enabled("NANITE_DISABLE_ASSEMBLY_PROXIES");
    const bool strict_lod = env_enabled("NANITE_STRICT_LOD");
    const float world_chunk_size = config.world_chunk_size;
    // Independent metric distance scale. Changing the chunk dimensions
    // must not change the visual LOD policy.
    auto distance_band = [world_chunk_size](Float4 bounds, Float4 eye) -> Float {
        if (world_chunk_size <= 0.f) return 2.f;
        Float3 delta = make_float3(bounds.x-eye.x, bounds.y-eye.y, bounds.z-eye.z);
        return max(length(delta) - bounds.w, 0.f) / 8.f;
    };
    auto distance_threshold = [](Float, Float pixels) -> Float {
        // Projection already accounts for distance. Applying a second
        // distance multiplier permits visibly oversized geometric error.
        return pixels;
    };
    // Cooperative expansion; retain scalar scheduling for matched A/B tests.
    const uint assembly_lanes = env_enabled("NANITE_ASSEMBLY_SCALAR") ? 1u : 8u;
    if (env_enabled("NANITE_VALIDATE_INDIRECT")) {
        validate_candidate_cache();
        validate_indirect_dispatch_contract(gpu, stream);
    }

    uint nc = narrow(scene.clusters.size());
    uint ng = narrow(scene.groups.size());
    uint nn = narrow(scene.nodes.size());
    uint np = narrow(scene.pages.size());
    const bool shared = has_shared_instances(scene);
    SharedGpuData shared_cpu;
    if (shared) shared_cpu = build_shared_gpu_data(scene);
    const uint shared_instance_count_value = shared_cpu.instance_count;
    const uint shared_instance_capacity_value = std::min(
        shared_instance_count_value, config.visible_cluster_capacity);
    uint64_t total_assembly_candidate_count = 0u;
    for (const auto &chunk : scene.chunks) {
        require(chunk.assemblies_view().size() <=
                    std::numeric_limits<uint64_t>::max() -
                        total_assembly_candidate_count,
                "Scene assembly candidate count overflow");
        total_assembly_candidate_count += chunk.assemblies_view().size();
    }
    require(scene.chunks.size() <=
                std::numeric_limits<uint64_t>::max() -
                    total_assembly_candidate_count,
            "Scene aggregate candidate count overflow");
    total_assembly_candidate_count += scene.chunks.size();
    const uint shared_assembly_candidate_capacity = shared
        ? narrow(std::min<uint64_t>(total_assembly_candidate_count,
              std::min<uint64_t>(MAX_SHARED_GROUP_QUEUE_ENTRIES,
                  uint64_t(config.visible_cluster_capacity) + 262144u)))
        : 1u;
    const uint64_t shared_candidate_block_capacity_64 = shared
        ? (uint64_t(shared_assembly_candidate_capacity) +
              SHARED_CANDIDATE_BLOCK_SIZE - 1u) /
                  SHARED_CANDIDATE_BLOCK_SIZE +
              scene.chunks.size()
        : 1u;
    require(shared_assembly_candidate_capacity == 0u ||
                size_t(shared_assembly_candidate_capacity) <=
                    std::numeric_limits<size_t>::max() / 14u,
            "Shared assembly candidate buffer size overflow");
    require(shared_candidate_block_capacity_64 <=
                std::numeric_limits<uint>::max(),
            "Shared assembly candidate block map exceeds GPU indexing");
    const uint shared_candidate_block_capacity = std::max(
        1u, static_cast<uint>(shared_candidate_block_capacity_64));
    const uint shared_max_levels = shared_cpu.max_levels;
    require(!shared || shared_max_levels <= MAX_SHARED_GROUP_QUEUE_ENTRIES,
            "Shared hierarchy has more levels than the bounded group queue supports");
    // The per-frame visible cut is checked against this queue after spatial
    // chunks are known. Do not multiply renderer capacity by the largest
    // hierarchy in the whole scene: that rejects valid scenes even when their
    // visible roots fit the bounded queue.
    // Small resident regions do not need world-sized queues. These are
    // conservative upper bounds over every possible chunk representation.
    uint64_t total_group_states = 0u, total_root_work = 0u;
    auto capped_add = [](uint64_t total, uint64_t value, uint64_t cap) {
        return total + std::min(value, cap - total);
    };
    if (shared) {
        for (const auto &chunk : scene.chunks) {
            // Synthetic parents reuse their children's source accounting.
            // Only count their additional proxy representation, not every
            // descendant again at each HLOD level.
            const uint64_t states = chunk.world_children.empty() ?
                std::max(chunk.group_state_bound, uint64_t(chunk.aggregate_group_state_bound)) :
                chunk.aggregate_group_state_bound;
            const uint64_t roots = chunk.world_children.empty() ?
                std::max(chunk.root_work_bound, chunk.aggregate_root_work_bound) :
                chunk.aggregate_root_work_bound;
            total_group_states = capped_add(total_group_states, states, MAX_SHARED_GROUP_STATES);
            total_root_work = capped_add(total_root_work, roots, MAX_SHARED_GROUP_QUEUE_ENTRIES);
        }
    }
    const uint shared_root_work_capacity = static_cast<uint>(
        std::max<uint64_t>(1u, total_root_work));
    const uint shared_state_capacity_words = static_cast<uint>(
        std::max<uint64_t>(1u, (total_group_states + 31u) / 32u));
    const uint64_t shared_state_limit = uint64_t(shared_state_capacity_words) * 32u;
    const uint shared_group_queue_entries = static_cast<uint>(
        std::max<uint64_t>(1u, std::min<uint64_t>(total_group_states,
            MAX_SHARED_GROUP_QUEUE_ENTRIES)));
    const auto shared_chunk_bounds_cpu = shared_cpu.chunk_bounds;
    // Cull full-frustum views without scanning every chunk each frame.
    struct ChunkCullNode {
        float4 bounds;
        uint begin, count, left, right;
    };
    std::vector<uint> chunk_cull_ids;
    std::vector<ChunkCullNode> chunk_cull_nodes;
    if (shared && scene.world_roots.empty() && !env_enabled("NANITE_CHUNK_LINEAR")) {
        for (uint id = 0u; id < scene.chunks.size(); ++id)
            if (scene.chunks[id].has_bounds) chunk_cull_ids.push_back(id);
        auto build_chunk_node = [&](auto &self, uint begin, uint end) -> uint {
            float lo[3] = {FLT_MAX, FLT_MAX, FLT_MAX};
            float hi[3] = {-FLT_MAX, -FLT_MAX, -FLT_MAX};
            for (uint i = begin; i < end; ++i) {
                const auto &b = shared_chunk_bounds_cpu[chunk_cull_ids[i]];
                const float center[3] = {b.x, b.y, b.z};
                for (uint axis = 0u; axis < 3u; ++axis) {
                    lo[axis] = std::min(lo[axis], center[axis] - b.w);
                    hi[axis] = std::max(hi[axis], center[axis] + b.w);
                }
            }
            float center[3], extent[3];
            uint axis = 0u;
            for (uint a = 0u; a < 3u; ++a) {
                center[a] = (lo[a] + hi[a]) * .5f;
                extent[a] = (hi[a] - lo[a]) * .5f;
                if (extent[a] > extent[axis]) axis = a;
            }
            const float radius = std::sqrt(extent[0] * extent[0] +
                extent[1] * extent[1] + extent[2] * extent[2]);
            const float padding = std::max(1.e-5f, 4.f * std::numeric_limits<float>::epsilon() *
                std::max({std::abs(center[0]), std::abs(center[1]),
                          std::abs(center[2]), radius}));
            const uint index = narrow(chunk_cull_nodes.size());
            chunk_cull_nodes.push_back({f4(center[0], center[1], center[2],
                radius + padding), begin, end - begin, INVALID, INVALID});
            if (end - begin > 8u) {
                const uint mid = begin + (end - begin) / 2u;
                auto coordinate = [&](uint id) {
                    const auto &v = shared_chunk_bounds_cpu[id];
                    return axis == 0u ? v.x : axis == 1u ? v.y : v.z;
                };
                std::nth_element(chunk_cull_ids.begin() + begin,
                    chunk_cull_ids.begin() + mid, chunk_cull_ids.begin() + end,
                    [&](uint a, uint b) {
                        const float x = coordinate(a), y = coordinate(b);
                        return x == y ? a < b : x < y;
                    });
                const uint left = self(self, begin, mid);
                const uint right = self(self, mid, end);
                chunk_cull_nodes[index].count = 0u;
                chunk_cull_nodes[index].left = left;
                chunk_cull_nodes[index].right = right;
            }
            return index;
        };
        if (!chunk_cull_ids.empty())
            build_chunk_node(build_chunk_node, 0u, narrow(chunk_cull_ids.size()));
    }
    std::vector<std::vector<float4>> shared_chunk_candidate_block_bounds;
    std::vector<float4> shared_chunk_aggregate_bounds;
    if (shared) {
        if (!scene.archive_backing) shared_chunk_candidate_block_bounds.resize(scene.chunks.size());
        shared_chunk_aggregate_bounds.resize(
            scene.chunks.size(), f4(0.f, 0.f, 0.f, 0.f));
        for (uint chunk_id = 0u; chunk_id < scene.chunks.size(); ++chunk_id) {
            const auto &chunk = scene.chunks[chunk_id];
            auto &aggregate = shared_chunk_aggregate_bounds[chunk_id];
            if (scene.archive_backing) {
                aggregate = chunk.archive_aggregate_bounds;
                require(chunk.candidate_bounds_view().size() == (chunk.assemblies_view().size() +
                    SHARED_CANDIDATE_BLOCK_SIZE - 1u) / SHARED_CANDIDATE_BLOCK_SIZE &&
                    chunk.candidate_costs_view().size() == chunk.candidate_bounds_view().size(),
                    "Invalid archive candidate blocks");
            } else {
                build_candidate_block_bounds(scene, chunk, shared_chunk_candidate_block_bounds[chunk_id], aggregate);
            }
        }
    }
    auto shared_spatial_chunk_index =
        std::move(shared_cpu.spatial_chunk_index);
    const float shared_spatial_chunk_size = shared_cpu.spatial_chunk_size;
    std::vector<uint8_t> spatial_indexed_chunks(scene.chunks.size(), 0u);
    std::vector<uint8_t> spatial_large_chunk_flags(scene.chunks.size(), 0u);
    std::vector<uint> spatial_large_chunks;
    std::vector<uint> unindexed_chunks;
    float spatial_query_margin = 0.f;
    if (shared && shared_spatial_chunk_size > 0.f &&
        !shared_spatial_chunk_index.empty()) {
        constexpr float max_indexed_chunk_reach = 64.f;
        for (const auto &ref : shared_spatial_chunk_index) {
            require(ref.id < scene.chunks.size(),
                    "Spatial chunk index contains an invalid chunk ID");
            spatial_indexed_chunks[ref.id] = 1u;
            const auto &bounds = shared_chunk_bounds_cpu[ref.id];
            const float size = shared_spatial_chunk_size;
            const float reach = std::max({
                std::abs(bounds.x - float(ref.cell[0]) * size) + bounds.w,
                std::abs(bounds.y - float(ref.cell[1]) * size) + bounds.w,
                std::abs(bounds.z - float(ref.cell[2]) * size) + bounds.w});
            if (reach > max_indexed_chunk_reach) {
                spatial_large_chunk_flags[ref.id] = 1u;
                spatial_large_chunks.push_back(ref.id);
            } else {
                spatial_query_margin = std::max(spatial_query_margin, reach);
            }
        }
        for (uint chunk_id = 0u; chunk_id < scene.chunks.size(); ++chunk_id)
            if (!spatial_indexed_chunks[chunk_id])
                unindexed_chunks.push_back(chunk_id);
    }
    constexpr uint64_t max_dispatch_work = 64ull * 65535ull;

    auto raster_extension = gpu.extension<NativeShaderExt>();
    const bool raster_indirect_base_instance = raster_extension &&
        raster_extension->supports_indirect_base_instance();
    auto raster_shader = create_hardware_raster_shader(
        gpu, raster_indirect_base_instance);
    auto visibility_id_target = gpu.create_image<uint>(
        PixelStorage::INT2, make_uint2(width, height), 1u, false, true);
    auto depth_attachment = gpu.create_depth_buffer(
        DepthFormat::D32, make_uint2(width, height));
    RasterState raster_state{
        .cull_mode = CullMode::None,
        .depth_state = DepthState{true, Comparison::Less, true}};
    MeshFormat mesh_format;

#if NANITE_DEBUG_TIMING
    std::shared_ptr<IndexedBenchmarkResources> indexed_benchmark;
    uint64_t indexed_benchmark_clear_handle = 0u;
    std::function<void(CommandList &, const nanite_camera &)> append_indexed_benchmark;
    if (indexed_benchmark_requested()) {
        indexed_benchmark = create_indexed_benchmark(
            gpu, stream, scene, shared_cpu, shared, width, height);
        auto benchmark_depth = indexed_benchmark->depth;
        auto benchmark_id = indexed_benchmark->id;
        auto benchmark_clear = gpu.compile<1>([=] {
            UInt i = dispatch_id().x;
            if_(i < pixels, [&] {
                benchmark_depth->write(i, FAR_DEPTH);
                benchmark_id->write(i, INVALID);
            });
        });
        indexed_benchmark_clear_handle = benchmark_clear.handle();
        append_indexed_benchmark = [
            indexed_benchmark, benchmark_clear, raster_state,
            width, height, pixels](CommandList &commands,
                                   const nanite_camera &camera) mutable {
            commands << indexed_benchmark->depth_attachment.clear(1.f);
            commands << benchmark_clear().dispatch(pixels);

            RasterCameraConstants constants{};
            std::copy_n(camera.position, 3u, constants.eye);
            constants.eye[3] = camera.near_plane;
            std::copy_n(camera.forward, 3u, constants.forward);
            std::copy_n(camera.right, 3u, constants.right);
            constants.right[3] = camera.tan_half_fov_y *
                float(width) / float(height);
            std::copy_n(camera.up, 3u, constants.up);
            constants.up[3] = camera.tan_half_fov_y;
            constants.width = width;
            constants.height = height;

            auto launcher = indexed_benchmark->shader->launcher();
            auto bindings = indexed_benchmark->shader->bindings();
            for (uint i = 0u; i < bindings.size(); ++i) {
                const auto &binding = bindings[i];
                if (binding.kind == NativeShaderResourceKind::StructuredBuffer) {
                    if (binding.register_index != 0u)
                        throw std::runtime_error(
                            "Unexpected conventional benchmark SRV binding");
                    launcher.add_buffer_by_index(
                        i, indexed_benchmark->transforms.view(), Usage::READ);
                } else if (binding.kind == NativeShaderResourceKind::RWStructuredBuffer) {
                    switch (binding.register_index) {
                        case 1u:
                            launcher.add_buffer_by_index(
                                i, indexed_benchmark->depth.view(), Usage::READ_WRITE);
                            break;
                        case 2u:
                            launcher.add_buffer_by_index(
                                i, indexed_benchmark->id.view(), Usage::READ_WRITE);
                            break;
                        default:
                            throw std::runtime_error(
                                "Unexpected conventional benchmark UAV binding");
                    }
                } else {
                    throw std::runtime_error(
                        "Unexpected conventional benchmark shader resource type");
                }
            }
            launcher.add_uniform(constants);

            luisa::vector<RasterMesh> scene;
            scene.reserve(indexed_benchmark->instances.size());
            for (const auto &instance : indexed_benchmark->instances) {
                VertexBufferView position_view{
                    indexed_benchmark->positions[instance.mesh].view()};
                scene.emplace_back(
                    luisa::span<VertexBufferView const>{&position_view, 1u},
                    indexed_benchmark->indices[instance.mesh].view(),
                    1u, 0u, 0, instance.instance);
            }
            commands << std::move(launcher).draw(
                std::move(scene), indexed_benchmark->mesh_format,
                Viewport{0u, 0u, width, height}, raster_state,
                &indexed_benchmark->depth_attachment);
        };
    }
#endif

    if (!shared && nc > max_dispatch_work)
        throw std::runtime_error(
            "Nanite cluster selection dispatch requires " +
            std::to_string(nc) +
            " work items, exceeding the " + std::to_string(max_dispatch_work) +
            "-item dispatch limit");

    auto cluster_bounds = vis.cluster_bounds;
    auto cluster_cones = upload(gpu, stream, scene.cluster_cones);
    auto transform_cone_valid = upload(gpu, stream, scene.transform_cone_valid);

    auto groups = upload(gpu, stream, scene.groups);
    auto group_bounds = upload(gpu, stream, scene.group_bounds);
    auto group_errors = upload(gpu, stream, scene.group_errors);
    auto parents = upload(gpu, stream, scene.parents);

    auto nodes = upload(gpu, stream, scene.nodes);
    auto node_bounds = upload(gpu, stream, scene.node_bounds);

    std::vector<Range> node_ranges;
    std::vector<Range> group_ranges;

    auto node_order = upload(gpu, stream, 
        flatten(scene.node_levels, node_ranges)
    );

    auto group_order = upload(gpu, stream, 
        flatten(scene.group_levels, group_ranges)
    );

    auto node_visible = gpu.create_buffer<uint>(std::max(1u, nn));
    auto group_visible = gpu.create_buffer<uint>(std::max(1u, ng));
    auto active = gpu.create_buffer<uint>(std::max(1u, ng));
    auto shared_mesh_info = upload_async(gpu, stream, shared_cpu.mesh_info);
    auto shared_mesh_colors = upload_async(gpu, stream, shared_cpu.mesh_colors);
    auto shared_mesh_root_group_ranges = upload_async(
        gpu, stream, shared_cpu.mesh_root_group_ranges);
    auto shared_mesh_root_groups = upload_async(
        gpu, stream, shared_cpu.mesh_root_groups);
    auto shared_mesh_root_cut_sizes = upload_async(gpu, stream, shared_cpu.mesh_root_cut_sizes);
    auto shared_instances = gpu.create_buffer<uint4>(
        std::max(1u, shared_instance_capacity_value));
    auto shared_groups = upload_async(gpu, stream, shared_cpu.groups);
    auto shared_group_bounds = upload_async(gpu, stream, shared_cpu.group_bounds);
    auto shared_group_errors = upload_async(gpu, stream, shared_cpu.group_errors);
    auto shared_parents = upload_async(gpu, stream, shared_cpu.parents);
    auto shared_clusters = upload_async(gpu, stream, shared_cpu.clusters);
    auto shared_cluster_info = upload_async(gpu, stream, shared_cpu.cluster_info);
    auto shared_cluster_bounds = upload_async(gpu, stream, shared_cpu.cluster_bounds);
    auto shared_cluster_cones = upload_async(gpu, stream, shared_cpu.cluster_cones);
    auto shared_part_transforms = upload_async(
        gpu, stream, shared_cpu.assembly_part_transforms);
    auto shared_assembly_part_bounds = upload_async(
        gpu, stream, shared_cpu.assembly_part_bounds);
    auto shared_assembly_part_info = upload_async(
        gpu, stream, shared_cpu.assembly_part_info);
    auto shared_assembly_info = upload_async(
        gpu, stream, shared_cpu.assembly_info);
    auto shared_assembly_group_state_counts = upload_async(
        gpu, stream, shared_cpu.assembly_group_state_counts);
    auto shared_assembly_proxy_only = upload_async(
        gpu, stream, shared_cpu.assembly_proxy_only);
    auto shared_assembly_bounds = upload_async(
        gpu, stream, shared_cpu.assembly_bounds);
    auto shared_assembly_proxy_source_errors = upload_async(
        gpu, stream, shared_cpu.assembly_proxy_source_errors);
    auto shared_assembly_instances = gpu.create_buffer<uint4>(
        std::max(1u, shared_instance_capacity_value));
    auto shared_assembly_candidate_words = gpu.create_buffer<uint>(
        std::max<size_t>(14u,
            size_t(shared_assembly_candidate_capacity) * 14u));
    auto shared_candidate_block_map = gpu.create_buffer<uint2>(
        shared_candidate_block_capacity);
    auto shared_candidate_block_bounds = gpu.create_buffer<float4>(
        shared_candidate_block_capacity);
    auto shared_candidate_block_queue = gpu.create_buffer<uint>(
        shared_candidate_block_capacity);
    auto shared_candidate_block_count = gpu.create_buffer<uint>(1u);
    auto shared_instance_counts = gpu.create_buffer<uint>(6u);
    auto shared_assembly_instance_cone_valid = gpu.create_buffer<uint>(
        std::max(1u, shared_instance_capacity_value));
    auto shared_instance_scales = gpu.create_buffer<float>(
        std::max(1u, shared_instance_capacity_value));
    auto shared_instance_parts = gpu.create_buffer<uint2>(
        std::max(1u, shared_instance_capacity_value));
    auto shared_instance_lod_bias = gpu.create_buffer<float>(
        std::max(1u, shared_instance_capacity_value));
    auto shared_base_transforms = gpu.create_buffer<float4>(
        std::max<size_t>(3u,
            size_t(shared_instance_capacity_value) * 3u));
    auto shared_base_scales = gpu.create_buffer<float>(
        std::max(1u, shared_instance_capacity_value));
    auto shared_group_children = upload_async(
        gpu, stream, shared_cpu.group_children);
    auto shared_group_children_ranges = upload_async(
        gpu, stream, shared_cpu.group_children_ranges);
    auto shared_group_cluster_ranges = upload_async(
        gpu, stream, shared_cpu.group_cluster_ranges);

    stream << synchronize();

    auto shared_active = gpu.create_buffer<uint>(shared_state_capacity_words);
    auto shared_group_visible = gpu.create_buffer<uint>(shared_state_capacity_words);
    // Scheduling is not acceptance: a queued child is not a valid refinement
    // until its dependencies and residency have been evaluated.
    auto shared_scheduled = gpu.create_buffer<uint>(shared_state_capacity_words);
    std::vector<uint2> shared_group_queue_layout_cpu(
        std::max(1u, shared_max_levels), u2(0u, 0u));
    if (shared) {
        for (uint depth = 0u; depth < shared_max_levels; ++depth) {
            shared_group_queue_layout_cpu[depth] = u2(
                (depth & 1u) * shared_group_queue_entries,
                shared_group_queue_entries);
        }
    }
    auto shared_group_queue = gpu.create_buffer<uint2>(
        shared ? size_t(shared_group_queue_entries) * 2u : 1u);
    auto shared_group_queue_layout = upload_async(
        gpu, stream, shared_group_queue_layout_cpu);
    auto shared_root_work = gpu.create_buffer<uint2>(
        shared_root_work_capacity);
    auto shared_root_count = gpu.create_buffer<uint>(1u);
    auto shared_draw_group_queue = gpu.create_buffer<uint2>(
        shared_group_queue_entries);
    auto shared_draw_group_count = gpu.create_buffer<uint>(1u);
    auto shared_cut_reserved = gpu.create_buffer<uint>(2u);
    auto shared_group_queue_counts = gpu.create_buffer<uint>(
        std::max(1u, shared_max_levels * 2u));
    auto shared_selection_indirect = gpu.create_indirect_dispatch_buffer(1u);
    auto shared_root_indirect = gpu.create_indirect_dispatch_buffer(1u);
    auto shared_cluster_indirect = gpu.create_indirect_dispatch_buffer(1u);
    auto shared_candidate_indirect = gpu.create_indirect_dispatch_buffer(1u);

    auto selected = gpu.create_buffer<uint>(vis.capacity);
    auto visible = gpu.create_buffer<uint>(vis.capacity);
    auto recovery = gpu.create_buffer<uint>(vis.capacity);
    auto visible_flags = gpu.create_buffer<uint>(vis.capacity);
    auto raster_bucket_clusters = gpu.create_buffer<uint4>(
        vis.capacity);
    auto raster_bucket_counts = gpu.create_buffer<uint>(
        RASTER_TRIANGLE_BUCKET_COUNT);
    auto raster_bucket_offsets = gpu.create_buffer<uint>(
        RASTER_TRIANGLE_BUCKET_COUNT);
    auto raster_bucket_write_counts = gpu.create_buffer<uint>(
        RASTER_TRIANGLE_BUCKET_COUNT);

    auto counts = vis.counts;
    auto raster_draw_args = gpu.create_buffer<uint>(
        RASTER_TRIANGLE_BUCKET_COUNT * 4u);
    auto indirect = gpu.create_indirect_dispatch_buffer(1u);

    std::vector<uint4> mip_cpu;

    uint offset = 0;
    uint mw = width;
    uint mh = height;
    uint scale = 1;

    for (;;)
    {
        mip_cpu.push_back(u4(offset, mw, mh, scale));

        offset += mw * mh;

        if (mw == 1 && mh == 1)
            break;

        mw = (mw+1) / 2;
        mh = (mh+1) / 2;

        scale *= 2;
    }

    uint mip_count = narrow(mip_cpu.size());

    auto mip_info = upload(gpu, stream, mip_cpu);
    auto hzb_previous = gpu.create_buffer<uint>(offset);
    auto hzb_current = gpu.create_buffer<uint>(offset);


    auto hzb_occludes_bounds = [&](auto &pyramid, Float4 b,
        Float4 eye, Float4 fwd, Float4 right, Float4 up)
    {
        Float3 p = view_point(b.xyz(), eye, fwd, right, up);
        Float nearz = p.z - b.w;
        Float farz = p.z + b.w;
        Bool hidden = false;

        if_(nearz > eye.w, [&] {
            Float xmin = p.x - b.w;
            Float xmax = p.x + b.w;
            Float ymin = p.y - b.w;
            Float ymax = p.y + b.w;
            Float l = min(xmin / nearz, xmin / farz) / right.w;
            Float r = max(xmax / nearz, xmax / farz) / right.w;
            Float bottom = min(ymin / nearz, ymin / farz) / up.w;
            Float top = max(ymax / nearz, ymax / farz) / up.w;

            Float2 lo = make_float2(
                (l * .5f + .5f) * float(width),
                (.5f - top * .5f) * float(height));
            Float2 hi = make_float2(
                (r * .5f + .5f) * float(width),
                (.5f - bottom * .5f) * float(height));
            // Off-screen or partially clipped historical bounds cannot be
            // proven occluded by clamping their rectangle to edge pixels.
            Bool inside = (lo.x >= 0.f) & (lo.y >= 0.f) &
                (hi.x <= float(width)) & (hi.y <= float(height));
            if_(inside, [&] {
            UInt2 a = cast<uint2>(clamp(
                floor(lo) - 1.f, make_float2(0.f),
                make_float2(float(width - 1u), float(height - 1u))));
            UInt2 z = cast<uint2>(clamp(
                ceil(hi) + 1.f, make_float2(0.f),
                make_float2(float(width - 1u), float(height - 1u))));

            UInt extent = max(z.x - a.x, z.y - a.y) + 1u;
            UInt level = 0u;
            for (auto j : dynamic_range(1u, mip_count)) {
                if_(mip_info->read(level).w < extent, [&] { level = j; });
            }
            UInt4 mip = mip_info->read(level);
            UInt2 lo_mip = a / mip.w;
            UInt2 hi_mip = z / mip.w;
            UInt farthest = 0u;
            for (auto y : dynamic_range(lo_mip.y, hi_mip.y + 1u)) {
                for (auto x : dynamic_range(lo_mip.x, hi_mip.x + 1u)) {
                    farthest = max(farthest,
                        pyramid->read(mip.x + y * mip.y + x));
                }
            }

            Float margin = max(nearz * 1.e-4f, eye.w * 1.e-3f);
            hidden = nearz > as<float>(farthest) + margin;
            });
        });
        return hidden;
    };

    auto cull_shared_candidate_blocks = gpu.compile<1>([&](
        UInt first, UInt count,
        Float4 eye, Float4 fwd, Float4 right, Float4 up,
        Float streaming_radius, Bool has_previous_hzb,
        Float4 previous_eye, Float4 previous_fwd,
        Float4 previous_right, Float4 previous_up) {
        set_block_size(64u, 1u, 1u);
        UInt id = first + dispatch_id().x;
        if_(id >= count, [&] { return_(); });
        Float4 bounds = shared_candidate_block_bounds->read(id);
        Float3 delta = bounds.xyz() - eye.xyz();
        Bool within_streaming_radius = (streaming_radius <= 0.f) |
            (length(delta) <= streaming_radius + bounds.w);
        Bool visible = in_frustum(bounds, eye, fwd, right, up) &
                       within_streaming_radius;
        Bool hidden = false;
        if_(visible & has_previous_hzb, [&] {
            hidden = hzb_occludes_bounds(
                hzb_previous, bounds, previous_eye, previous_fwd,
                previous_right, previous_up);
#if NANITE_DEBUG_TIMING
            if_(hidden, [&] {
                vis.debug_counts->atomic(35u).fetch_add(1u);
            });
#endif
        });
        if_(visible & !hidden, [&] {
            UInt slot = shared_candidate_block_count->atomic(0u)
                .fetch_add(1u);
            if_(slot < uint(shared_candidate_block_capacity), [&] {
                shared_candidate_block_queue->write(slot, id);
#if NANITE_DEBUG_TIMING
                vis.debug_counts->atomic(36u).fetch_add(1u);
#endif
            }).else_([&] {
#if NANITE_DEBUG_TIMING
                vis.debug_counts->atomic(37u).fetch_add(1u);
#endif
            });
        });
    });

    auto build_shared_candidate_args = gpu.compile<1>([&](
        IndirectDispatchBufferVar dispatch_args) {
        UInt blocks = min(shared_candidate_block_count->read(0u),
                          uint(shared_candidate_block_capacity));
        set_indirect_candidate_blocks64(dispatch_args, blocks);
    });

    auto cull_shared_assembly_candidates = gpu.compile<2>([&](
        UInt first,
        Float4 eye, Float4 fwd, Float4 right, Float4 up,
        Float streaming_radius, UInt direct_instance_count, Float lod_pixels,
        Bool has_previous_hzb, Float4 previous_eye, Float4 previous_fwd,
        Float4 previous_right, Float4 previous_up) {
        set_block_size(64u, 1u, 1u);
        UInt local_id = first + dispatch_id().x;
        UInt block_count = min(shared_candidate_block_count->read(0u),
                               uint(shared_candidate_block_capacity));
        UInt block_slot = (local_id >> 6u) + dispatch_id().y * 65535u;
        if_(block_slot >= block_count, [&] { return_(); });
        UInt block_id = shared_candidate_block_queue->read(block_slot);
        UInt2 candidate_block = shared_candidate_block_map->read(block_id);
        UInt candidate_local = local_id & 63u;
        if_(candidate_local >= candidate_block.y, [&] { return_(); });
        UInt word = (candidate_block.x + candidate_local) * 14u;
        UInt assembly_id = shared_assembly_candidate_words->read(word + 0u);
        UInt cone_valid = shared_assembly_candidate_words->read(word + 1u);
        Float4 base0 = make_float4(
            as<float>(shared_assembly_candidate_words->read(word + 2u)),
            as<float>(shared_assembly_candidate_words->read(word + 3u)),
            as<float>(shared_assembly_candidate_words->read(word + 4u)),
            as<float>(shared_assembly_candidate_words->read(word + 5u)));
        Float4 base1 = make_float4(
            as<float>(shared_assembly_candidate_words->read(word + 6u)),
            as<float>(shared_assembly_candidate_words->read(word + 7u)),
            as<float>(shared_assembly_candidate_words->read(word + 8u)),
            as<float>(shared_assembly_candidate_words->read(word + 9u)));
        Float4 base2 = make_float4(
            as<float>(shared_assembly_candidate_words->read(word + 10u)),
            as<float>(shared_assembly_candidate_words->read(word + 11u)),
            as<float>(shared_assembly_candidate_words->read(word + 12u)),
            as<float>(shared_assembly_candidate_words->read(word + 13u)));
        Float row_scale = max(
            max(abs(base0.x) + abs(base0.y) + abs(base0.z),
                abs(base1.x) + abs(base1.y) + abs(base1.z)),
            abs(base2.x) + abs(base2.y) + abs(base2.z));
        Float column_scale = max(
            max(abs(base0.x) + abs(base1.x) + abs(base2.x),
                abs(base0.y) + abs(base1.y) + abs(base2.y)),
            abs(base0.z) + abs(base1.z) + abs(base2.z));
        Float base_scale = sqrt(row_scale * column_scale);
        Float4 bounds = transformed_sphere(
            shared_assembly_bounds->read(assembly_id),
            base0, base1, base2, base_scale);
        Float3 delta = bounds.xyz() - eye.xyz();
        Bool within_streaming_radius = (streaming_radius <= 0.f) |
            (length(delta) <= streaming_radius + bounds.w);
        Bool visible = in_frustum(bounds, eye, fwd, right, up) &
                       within_streaming_radius;
        Bool candidate_visible = visible;
        if_(visible & has_previous_hzb, [&] {
            Bool hidden = hzb_occludes_bounds(
                hzb_previous, bounds, previous_eye, previous_fwd,
                previous_right, previous_up);
#if NANITE_DEBUG_TIMING
            if_(hidden, [&] {
                vis.debug_counts->atomic(34u).fetch_add(1u);
            });
#endif
            candidate_visible = !hidden;
        });
        if_(candidate_visible, [&] {
            UInt4 assembly = shared_assembly_info->read(assembly_id);
            UInt2 group_states =
                shared_assembly_group_state_counts->read(assembly_id);
            // Reserve only the chosen representation, not the maximum of
            // detailed and proxy workloads. Expansion uses the same test.
            Float proxy_error = projected_error(
                bounds, shared_assembly_proxy_source_errors->read(assembly_id) *
                    base_scale, eye, up, height);
            Bool proxy_only = shared_assembly_proxy_only->read(assembly_id) != 0u;
            Bool use_proxy = proxy_only;
            if (!disable_assembly_proxies) {
                Float ring = distance_band(bounds, eye);
                Float threshold = world_chunk_size > 0.f
                    ? distance_threshold(ring, lod_pixels) : lod_pixels;
                use_proxy = use_proxy | ((ring >= 1.f) & (proxy_error <= threshold));
            }
            use_proxy = (assembly.w > 0u) & use_proxy;
            // Do not replace source geometry with a proxy whose root pages
            // have not arrived. CPU preflight reserves the maximum of both.
            if (scene.archive_backing) {
                if_(use_proxy & !proxy_only, [&] {
                    Bool ready = true;
                    for (auto part : dynamic_range(assembly.w)) {
                        UInt mesh_id = shared_assembly_part_info->read(assembly.z + part).x;
                        for (auto depth : dynamic_range(shared_max_levels)) {
                            UInt2 roots = shared_mesh_root_group_ranges->read(
                                mesh_id * shared_max_levels + depth);
                            for (auto root : dynamic_range(roots.y)) {
                                UInt group_id = shared_mesh_info->read(mesh_id).x +
                                    shared_mesh_root_groups->read(roots.x + root);
                                UInt page = shared_groups->read(group_id).x;
                                ready = ready & (pages.table->read(page) != INVALID);
                            }
                        }
                    }
                    use_proxy = ready;
                });
            }
            UInt output_part_count = ite(use_proxy, assembly.w, assembly.y);
            UInt group_state_count = ite(use_proxy, group_states.y, group_states.x);
            UInt state_base = shared_instance_counts->atomic(2u)
                .fetch_add(group_state_count);
            if_(state_base + group_state_count >
                    shared_state_capacity_words * 32u, [&] {
                shared_instance_counts->atomic(3u).fetch_add(1u);
                vis.debug_counts->atomic(23u).fetch_add(1u);
            }).else_([&] {
                UInt output_base = shared_instance_counts->atomic(1u)
                    .fetch_add(output_part_count);
                if_(output_base + output_part_count >
                        shared_instance_capacity_value, [&] {
                    shared_instance_counts->atomic(3u).fetch_add(1u);
                    vis.debug_counts->atomic(23u).fetch_add(1u);
                }).else_([&] {
                    UInt slot = shared_instance_counts->atomic(0u)
                        .fetch_add(1u);
                    UInt base_index = direct_instance_count + slot;
                    if_(slot < shared_instance_capacity_value, [&] {
                        shared_assembly_instances->write(slot, make_uint4(
                            assembly_id, output_base, state_base,
                            base_index | ite(use_proxy, 0x80000000u, 0u)));
                        shared_assembly_instance_cone_valid->write(
                            base_index, cone_valid);
                        shared_base_transforms->write(
                            base_index * 3u + 0u, base0);
                        shared_base_transforms->write(
                            base_index * 3u + 1u, base1);
                        shared_base_transforms->write(
                            base_index * 3u + 2u, base2);
                        shared_base_scales->write(base_index, base_scale);
                        shared_instance_counts->atomic(4u)
                            .fetch_max(output_base + output_part_count);
                        shared_instance_counts->atomic(5u)
                            .fetch_max(state_base + group_state_count);
                        vis.debug_counts->atomic(22u).fetch_add(1u);
                        vis.debug_counts->atomic(24u)
                            .fetch_add(output_part_count);
                    }).else_([&] {
                        shared_instance_counts->atomic(3u).fetch_add(1u);
                        vis.debug_counts->atomic(23u).fetch_add(1u);
                    });
                });
            });
        });
    });

    auto build_shared_assembly_args = gpu.compile<1>([&](
        IndirectDispatchBufferVar dispatch_args) {
        UInt count = min(shared_instance_counts->read(0u),
                         shared_instance_capacity_value);
        UInt invocations = count * assembly_lanes;
        constexpr uint row_width = 65535u * 64u;
        UInt columns = min(max(invocations, 1u), row_width);
        UInt rows = max(1u, invocations / row_width +
            cast<uint>((invocations % row_width) != 0u));
        dispatch_args.set_dispatch_count(1u);
        dispatch_args.set_kernel(0u, make_uint3(64u, 1u, 1u),
                                 make_uint3(columns, rows, 1u));
    });

    auto build_shared_seed_args = gpu.compile<1>([&](
        IndirectDispatchBufferVar dispatch_args) {
        UInt count = min(shared_instance_counts->read(4u),
                         shared_instance_capacity_value);
        set_indirect_linear64(dispatch_args, count);
    });

    // Reserve a conservative complete root cut before admitting any detail.
    // Otherwise an overflowing final cluster queue can discard arbitrary
    // surfaces after the parent has already been retired.
    auto reserve_shared_root_cut = gpu.compile<1>([&]() {
        set_block_size(64u, 1u, 1u);
        UInt i = dispatch_id().x;
        if_(i >= min(shared_instance_counts->read(4u), shared_instance_capacity_value), [&] { return_(); });
        UInt mesh = shared_instances->read(i).x;
        if_(mesh != INVALID, [&] {
            UInt2 cut = shared_mesh_root_cut_sizes->read(mesh);
            shared_cut_reserved->atomic(0u).fetch_add(cut.x);
            shared_cut_reserved->atomic(1u).fetch_add(cut.y);
        });
    });

    auto build_shared_state_clear_args = gpu.compile<1>([&](
        IndirectDispatchBufferVar dispatch_args) {
        UInt words = min(
            (shared_instance_counts->read(5u) + 31u) / 32u,
            shared_state_capacity_words);
        set_indirect_linear64(dispatch_args, words);
    });

    auto clear_shared_state = gpu.compile<1>([&](UInt first) {
        set_block_size(64u, 1u, 1u);
        UInt word = first + dispatch_id().x;
        UInt words = min(
            (shared_instance_counts->read(5u) + 31u) / 32u,
            shared_state_capacity_words);
        if_(word < words, [&] {
            shared_active->write(word, 0u);
            shared_group_visible->write(word, 0u);
            shared_scheduled->write(word, 0u);
        });
    });

    auto expand_shared_assembly_instances = gpu.compile<2>([&](
        UInt first,
        Float4 eye, Float4 fwd, Float4 right, Float4 up,
        Float streaming_radius, Float lod_pixels) {
        set_block_size(64u, 1u, 1u);
        UInt invocation = dispatch_id().x + dispatch_id().y * (65535u * 64u);
        UInt id = first + invocation / assembly_lanes;
        UInt lane = invocation % assembly_lanes;
        if_(id >= min(shared_instance_counts->read(0u),
                      shared_instance_capacity_value), [&] { return_(); });
        UInt4 assembly_instance = shared_assembly_instances->read(id);
        UInt base_index = assembly_instance.w & 0x7fffffffu;
        UInt4 assembly = shared_assembly_info->read(assembly_instance.x);
        Float4 base0 = shared_base_transforms->read(
            base_index * 3u + 0u);
        Float4 base1 = shared_base_transforms->read(
            base_index * 3u + 1u);
        Float4 base2 = shared_base_transforms->read(
            base_index * 3u + 2u);
        Float base_scale = shared_base_scales->read(base_index);
        Float4 world_assembly_bounds = transformed_sphere(
            shared_assembly_bounds->read(assembly_instance.x),
            base0, base1, base2, base_scale);
        Float source_error_pixels = projected_error(
            world_assembly_bounds,
            shared_assembly_proxy_source_errors->read(
                assembly_instance.x) * base_scale,
            eye, up, height);
        UInt proxy_only = shared_assembly_proxy_only->read(
            assembly_instance.x);
        // Use the exact same representation that reserved the output slots.
        Bool use_proxy = (assembly_instance.w & 0x80000000u) != 0u;
#if NANITE_DEBUG_TIMING
        if_((lane == 0u) & (assembly.w > 0u), [&] {
            if_(use_proxy, [&] {
                vis.debug_counts->atomic(20u).fetch_add(1u);
            }).else_([&] {
                vis.debug_counts->atomic(21u).fetch_add(1u);
            });
            UInt error_bin = ite(source_error_pixels < 0.5f, 0u,
                ite(source_error_pixels < 1.f, 1u,
                ite(source_error_pixels < 2.f, 2u,
                ite(source_error_pixels < 4.f, 3u,
                ite(source_error_pixels < 8.f, 4u,
                ite(source_error_pixels < 16.f, 5u,
                ite(source_error_pixels < 64.f, 6u, 7u)))))));
            vis.debug_counts->atomic(25u + error_bin).fetch_add(1u);
        });
#endif
        UInt selected_part_begin = assembly.x;
        UInt selected_part_count = assembly.y;
        Float selected_lod_bias = 0.f;
        if_(use_proxy, [&] {
            selected_part_begin = assembly.z;
            selected_part_count = assembly.w;
            selected_lod_bias = ite(
                proxy_only != 0u, 0.f, source_error_pixels);
        });
        // Each lane owns disjoint slots in the selected representation.
        UInt iterations = (selected_part_count + assembly_lanes - 1u) / assembly_lanes;
        for (auto j : dynamic_range(iterations)) {
            UInt i = j * assembly_lanes + lane;
            UInt output_id = assembly_instance.y + i;
            if_(i < selected_part_count, [&] {
                UInt part_id = selected_part_begin + i;
                UInt4 part = shared_assembly_part_info->read(part_id);
                Float4 part_bounds = transformed_sphere(
                    shared_assembly_part_bounds->read(part_id),
                    base0, base1, base2, base_scale);
                Float3 camera_delta = part_bounds.xyz() - eye.xyz();
                Bool within_streaming_radius = (streaming_radius <= 0.f) |
                    (length(camera_delta) <= streaming_radius + part_bounds.w);
                Bool part_visible = in_frustum(
                    part_bounds, eye, fwd, right, up) &
                    within_streaming_radius;
                if_(part_visible, [&] {
                    shared_instances->write(output_id, make_uint4(
                        part.x, assembly_instance.z + part.z,
                        base_index, output_id));
                    shared_instance_parts->write(
                        output_id, make_uint2(
                            part_id, part.y &
                                shared_assembly_instance_cone_valid->read(
                                    base_index)));
                    shared_instance_lod_bias->write(
                        output_id, selected_lod_bias);
                    vis.colors->write(
                        output_id, shared_mesh_colors->read(part.x));
                    Float4 part0 = shared_part_transforms->read(
                        part_id * 3u + 0u);
                    Float4 part1 = shared_part_transforms->read(
                        part_id * 3u + 1u);
                    Float4 part2 = shared_part_transforms->read(
                        part_id * 3u + 2u);
                    Float3 c0 = make_float3(part0.x, part1.x, part2.x);
                    Float3 c1 = make_float3(part0.y, part1.y, part2.y);
                    Float3 c2 = make_float3(part0.z, part1.z, part2.z);
                    Float3 ct = make_float3(part0.w, part1.w, part2.w);
                    Float4 out0 = make_float4(
                        dot(base0.xyz(), c0), dot(base0.xyz(), c1),
                        dot(base0.xyz(), c2), dot(base0.xyz(), ct) + base0.w);
                    Float4 out1 = make_float4(
                        dot(base1.xyz(), c0), dot(base1.xyz(), c1),
                        dot(base1.xyz(), c2), dot(base1.xyz(), ct) + base1.w);
                    Float4 out2 = make_float4(
                        dot(base2.xyz(), c0), dot(base2.xyz(), c1),
                        dot(base2.xyz(), c2), dot(base2.xyz(), ct) + base2.w);
                    vis.transforms->write(output_id * 3u + 0u, out0);
                    vis.transforms->write(output_id * 3u + 1u, out1);
                    vis.transforms->write(output_id * 3u + 2u, out2);
                    Float row_scale = max(
                        max(abs(out0.x) + abs(out0.y) + abs(out0.z),
                            abs(out1.x) + abs(out1.y) + abs(out1.z)),
                        abs(out2.x) + abs(out2.y) + abs(out2.z));
                    Float column_scale = max(
                        max(abs(out0.x) + abs(out1.x) + abs(out2.x),
                            abs(out0.y) + abs(out1.y) + abs(out2.y)),
                        abs(out0.z) + abs(out1.z) + abs(out2.z));
                    shared_instance_scales->write(
                        output_id, sqrt(row_scale * column_scale));
                }).else_([&] {
                    shared_instances->write(output_id, make_uint4(
                        INVALID, assembly_instance.z + part.z,
                        base_index, output_id));
                    shared_instance_parts->write(
                        output_id, make_uint2(INVALID, 0u));
                    shared_instance_lod_bias->write(output_id, 0.f);
                });
            });
        }
    });

    auto clear = gpu.compile<1>([&](UInt first, Bool reset_request_epochs,
                                    UInt direct_instance_count,
                                    UInt direct_group_state_count) {
        set_block_size(64u, 1u, 1u);
        UInt i = first + dispatch_id().x;

        if_(i < pixels, [&] {
            vis.depth->write(i, FAR_DEPTH);
            vis.id->write(i, INVALID);
            visibility_id_target->write(
                make_uint2(i % width, i / width),
                make_uint4(INVALID, FAR_DEPTH, 0u, 0u));
        });

        if_(reset_request_epochs & (i < np), [&] {
            pages.requests->write(i, 0u);
            pages.request_epochs->write(i, 0u);
        });

        if_(i < 4u, [&] {
            counts->write(i, 0u);
        });
        if_(i < 38u, [&] {
            vis.debug_counts->write(i, 0u);
        });
        if_(i == 0u, [&] {
            shared_instance_counts->write(0u, 0u);
            shared_instance_counts->write(1u, direct_instance_count);
            shared_instance_counts->write(2u, direct_group_state_count);
            shared_instance_counts->write(3u, 0u);
            shared_instance_counts->write(4u, direct_instance_count);
            shared_instance_counts->write(5u, direct_group_state_count);
            shared_candidate_block_count->write(0u, 0u);
            vis.debug_counts->write(24u, direct_instance_count);
            shared_root_count->write(0u, 0u);
            shared_draw_group_count->write(0u, 0u);
            shared_cut_reserved->write(0u, 0u);
            shared_cut_reserved->write(1u, 0u);
            pages.request_queue_count->write(0u, 0u);
            pages.request_queue_overflow->write(0u, 0u);
        });
        if_(i < shared_max_levels * 2u, [&] {
            shared_group_queue_counts->write(i, 0u);
        });
    });

    auto copy_visibility_ids = gpu.compile<1>([&](UInt first) {
        set_block_size(64u, 1u, 1u);
        UInt i = first + dispatch_id().x;
        if_(i < pixels, [&] {
            UInt2 xy = make_uint2(i % width, i / width);
            UInt4 visibility = visibility_id_target->read(xy);
            vis.id->write(i, visibility.x);
            vis.depth->write(i, visibility.y);
        });
    });

    auto enqueue_page_request = [&](UInt page, UInt priority, UInt epoch) {
        // Per-page epochs deduplicate the sparse queue without clearing or
        // reading back a scene-sized request array every frame.
        UInt previous_epoch = pages.request_epochs->atomic(page).exchange(epoch);
        pages.requests->atomic(page).fetch_max(priority);
        if_(previous_epoch != epoch, [&] {
            UInt slot = pages.request_queue_count->atomic(0u).fetch_add(1u);
            if_(slot < pages.request_queue_capacity, [&] {
                pages.request_queue->write(slot, page);
            }).else_([&] {
                pages.request_queue_overflow->atomic(0u).fetch_add(1u);
            });
        });
    };

    auto compact_page_requests = gpu.compile<1>([&](UInt capacity) {
        set_block_size(64u, 1u, 1u);
        UInt id = dispatch_id().x;
        UInt count = min(pages.request_queue_count->read(0u), capacity);
        if_(id >= count, [&] { return_(); });
        UInt page = pages.request_queue->read(id);
        pages.compact_requests->write(
            id, make_uint2(page, pages.requests->read(page)));
        pages.requests->write(page, 0u);
    });

    auto traverse = gpu.compile<1>([&](
        UInt first,
        Float4 eye,
        Float4 fwd,
        Float4 right,
        Float4 up)
    {
        UInt id = node_order->read(first + dispatch_id().x);
        UInt4 n = nodes->read(id);

        Bool ok = true;

        if_(n.x != INVALID, [&] {
            ok = node_visible->read(n.x) != 0u;
        });

        if_(ok, [&] {
            ok = in_frustum(
                node_bounds->read(id),
                eye, fwd, right, up
            );
        });

        node_visible->write(id, cast<uint>(ok));

        if_(n.y != INVALID, [&] {
            group_visible->write(n.y, cast<uint>(ok));
        });
    });

    auto select_groups = gpu.compile<1>([&](
        UInt first,
        Float4 eye,
        Float4 up,
        Float lod_pixels,
        UInt request_epoch)
    {
        UInt id = group_order->read(first + dispatch_id().x);

        UInt4 g = groups->read(id);

        Float error = projected_error(
            group_bounds->read(id),
            group_errors->read(id),
            eye, up, height
        );

        Bool want = (g.z == 0u) | (error > lod_pixels);

        for (auto i : dynamic_range(g.z))
        {
            if_(active->read(parents->read(g.y+i)) == 0u, [&] {
                want = false;
            });
        }

        Bool resident = pages.table->read(g.x) != INVALID;

        active->write(id, cast<uint>(want & resident));

        if_(want & (group_visible->read(id) != 0u), [&] {
            enqueue_page_request(
                g.x, as<uint>(max(error, 1.f)), request_epoch);
        });
    });

    auto select_shared_groups = gpu.compile<1>([&](
        UInt first, UInt depth, UInt total_work,
        UInt from_queue,
        Float4 eye, Float4 fwd, Float4 right, Float4 up,
        Float lod_pixels, UInt request_epoch)
    {
        set_block_size(64u, 1u, 1u);
        UInt work = first + dispatch_id().x;
        UInt work_count = total_work;
        if_(from_queue == 1u, [&] {
            UInt2 queue_layout = shared_group_queue_layout->read(depth);
            work_count = min(shared_group_queue_counts->read(depth),
                             queue_layout.y);
            if_(work >= work_count, [&] { return_(); });
        }).else_([&] {
            if_(from_queue == 2u, [&] {
                work_count = min(shared_root_count->read(0u),
                                 shared_root_work_capacity);
                if_(work >= work_count, [&] { return_(); });
            }).else_([&] {
                if_(work >= first + total_work, [&] { return_(); });
            });
        });
        UInt instance_id = 0u;
        UInt local_group = 0u;
        if_(from_queue == 0u, [&] {
            UInt2 root = shared_root_work->read(work);
            instance_id = root.x;
            local_group = root.y;
        }).else_([&] {
            if_(from_queue == 1u, [&] {
                UInt2 queue_layout = shared_group_queue_layout->read(depth);
                UInt2 queued = shared_group_queue->read(
                    queue_layout.x + work);
                instance_id = queued.x;
                local_group = queued.y;
            }).else_([&] {
                UInt2 root = shared_root_work->read(work);
                instance_id = root.x;
                local_group = root.y;
            });
        });

        UInt4 instance = shared_instances->read(instance_id);
        UInt4 mesh = shared_mesh_info->read(instance.x);
        UInt group_id = mesh.x + local_group;
        UInt4 group = shared_groups->read(group_id);
        UInt group_depth = group.w;
        if_(from_queue == 1u, [&] { group_depth = depth; });
#if NANITE_DEBUG_TIMING
        vis.debug_counts->atomic(0u).fetch_add(1u);
#endif
        Float4 row0 = vis.transforms->read(instance.w * 3u + 0u);
        Float4 row1 = vis.transforms->read(instance.w * 3u + 1u);
        Float4 row2 = vis.transforms->read(instance.w * 3u + 2u);
        Float scale = shared_instance_scales->read(instance.w);
        Float4 bounds = transformed_sphere(
            shared_group_bounds->read(group_id), row0, row1, row2, scale);
        Bool visible_group = in_frustum(bounds, eye, fwd, right, up);
        Float error = projected_error(
            bounds, shared_group_errors->read(group_id) * scale,
            eye, up, height);
        Float ring = distance_band(bounds, eye);
        Float group_threshold = world_chunk_size > 0.f
            ? distance_threshold(ring, lod_pixels) : lod_pixels;
        Float instance_lod_threshold = max(
            group_threshold - shared_instance_lod_bias->read(instance.w), 0.f);
#if NANITE_DEBUG_TIMING
        if_(group.z == 0u, [&] {
            vis.debug_counts->atomic(7u).fetch_add(1u);
        });
#endif

        Bool parents_active = true;
        for (auto i : dynamic_range(group.z)) {
            UInt parent = shared_parents->read(group.y + i);
            UInt parent_local = parent - mesh.x;
            UInt parent_state = instance.y + parent_local;
            UInt parent_bit = 1u << (parent_state & 31u);
            if_((shared_active->read(parent_state >> 5u) & parent_bit) == 0u,
                [&] {
                parents_active = false;
            });
        }
        Bool want = ((group.z == 0u) |
                     (error > instance_lod_threshold)) & parents_active;

        // Request only the groups that survive the hierarchy selection. Asking
        // for every independently desirable level floods the page pool with
        // pages that cannot be drawn while their parent is inactive.
        Bool request = want & visible_group;
        Bool resident = pages.table->read(group.x) != INVALID;
        UInt state_index = instance.y + local_group;
        UInt state_bit = 1u << (state_index & 31u);
        // A group that will not submit a draw must not retire its parent.
        Bool group_active = want & resident & visible_group;
        UInt2 children = shared_group_children_ranges->read(group_id);
        UInt2 group_clusters = shared_group_cluster_ranges->read(group_id);
        if_(group_active & (group.z != 0u), [&] {
            UInt prior_clusters = shared_cut_reserved->atomic(0u).fetch_add(group_clusters.y);
            UInt prior_groups = shared_cut_reserved->atomic(1u).fetch_add(1u);
            // Count all admitted groups, including their ancestors. This is
            // conservative but guarantees the final cut fits whenever the
            // root cut itself fits. Do not retire a parent on rejection.
            if_((prior_clusters > uint(vis.capacity)) |
                (group_clusters.y > uint(vis.capacity) - min(prior_clusters, uint(vis.capacity))) |
                (prior_groups >= shared_group_queue_entries), [&] {
                group_active = false;
            });
        });
        Bool should_refine = group_active & (children.y > 0u);
        UInt draw_group_slot = INVALID;
        if_(group_active & visible_group & (group_clusters.y > 0u), [&] {
            draw_group_slot = shared_draw_group_count->atomic(0u).fetch_add(1u);
            if_(draw_group_slot >= shared_group_queue_entries, [&] {
                // Keep the nearest available parent representation active if
                // the final cut queue fills. Descendants are not traversed.
                group_active = false;
                should_refine = false;
#if NANITE_DEBUG_TIMING
                vis.debug_counts->atomic(2u).fetch_add(1u);
#endif
            });
        });
#if NANITE_DEBUG_TIMING
        if_(visible_group, [&] {
            if_(group_active, [&] {
                vis.debug_counts->atomic(3u).fetch_add(1u);
            });
            if_(want & !resident, [&] {
                vis.debug_counts->atomic(6u).fetch_add(1u);
            });
            if_(parents_active & resident &
                (error > instance_lod_threshold) &
                (children.y == 0u), [&] {
                vis.debug_counts->atomic(8u).fetch_add(1u);
            });
        });
#endif
        if_(group_active, [&] {
            shared_active->atomic(state_index >> 5u).fetch_or(state_bit);
        }).else_([&] {
            shared_active->atomic(state_index >> 5u).fetch_and(~state_bit);
        });
        if_(visible_group, [&] {
            shared_group_visible->atomic(state_index >> 5u).fetch_or(state_bit);
        });
        if_(draw_group_slot < shared_group_queue_entries, [&] {
            shared_draw_group_queue->write(draw_group_slot,
                make_uint2(instance_id, local_group));
        });
        if_(request, [&] {
            UInt priority = as<uint>(max(error, 1.f));
            // Roots have an artificial terminal error. In archive mode
            // use their actual projected size to prioritize nearby roots.
            if (scene.archive_backing) {
                if_(group.z == 0u, [&] {
                    Float size_error = projected_error(bounds, bounds.w, eye, up, height);
                    priority = as<uint>(max(size_error, 1.f));
                });
            }
            enqueue_page_request(group.x, priority, request_epoch);
        });

        // Descend only into children whose projected error exceeds the
        // requested threshold. Terminal roots use FLT_MAX as a marker for
        // "no coarser parent", so the root's own error cannot decide whether
        // any of its refinements are needed.
        if_(should_refine, [&] {
            for (auto i : dynamic_range(children.y)) {
                UInt child_id = shared_group_children->read(children.x + i);
                UInt4 child = shared_groups->read(child_id);
                Float4 child_bounds = transformed_sphere(
                    shared_group_bounds->read(child_id),
                    row0, row1, row2, scale);
                Float child_error = projected_error(
                    child_bounds,
                    shared_group_errors->read(child_id) * scale,
                    eye, up, height);
                Bool child_visible = in_frustum(
                    child_bounds, eye, fwd, right, up);
#if NANITE_DEBUG_TIMING
                if_(child_visible, [&] {
                    UInt error_bin = 0u;
                    if_(child_error >= 0.5f, [&] { error_bin = 1u; });
                    if_(child_error >= 1.f, [&] { error_bin = 2u; });
                    if_(child_error >= 2.f, [&] { error_bin = 3u; });
                    if_(child_error >= 4.f, [&] { error_bin = 4u; });
                    if_(child_error >= 8.f, [&] { error_bin = 5u; });
                    if_(child_error >= 16.f, [&] { error_bin = 6u; });
                    vis.debug_counts->atomic(13u + error_bin).fetch_add(1u);
                    if_(child_error <= lod_pixels, [&] {
                        vis.debug_counts->atomic(5u).fetch_add(1u);
                    });
                });
#endif
                Float child_ring = distance_band(child_bounds, eye);
                Float child_threshold = world_chunk_size > 0.f
                    ? distance_threshold(child_ring, lod_pixels) : lod_pixels;
                child_threshold = max(child_threshold -
                    shared_instance_lod_bias->read(instance.w), 0.f);
                if_((child.w + 1u == group_depth) & child_visible &
                    (child_error > child_threshold), [&] {
                    UInt child_local = child_id - mesh.x;
                    UInt child_state = instance.y + child_local;
                    UInt child_bit = 1u << (child_state & 31u);
                    UInt previous = shared_scheduled->atomic(
                        child_state >> 5u).fetch_or(child_bit);
                    if_((previous & child_bit) == 0u, [&] {
                        UInt2 queue_layout = shared_group_queue_layout->read(
                            child.w);
                        UInt slot = shared_group_queue_counts->atomic(
                            child.w).fetch_add(1u);
                        if_(slot < queue_layout.y, [&] {
                            shared_group_queue->write(
                                queue_layout.x + slot,
                                make_uint2(instance_id, child_local));
#if NANITE_DEBUG_TIMING
                            vis.debug_counts->atomic(4u).fetch_add(1u);
#endif
                        }).else_([&] {
                            shared_scheduled->atomic(
                                child_state >> 5u).fetch_and(~child_bit);
                            shared_group_queue_counts->atomic(
                                shared_max_levels + child.w).fetch_add(1u);
#if NANITE_DEBUG_TIMING
                            vis.debug_counts->atomic(2u).fetch_add(1u);
#endif
                        });
                    });
                });
            }
        });
    });

    auto reset_shared_root_work = gpu.compile<1>([&] {
        shared_root_count->write(0u, 0u);
    });
    auto seed_shared_root_work = gpu.compile<1>([&](UInt depth) {
        set_block_size(64u, 1u, 1u);
        UInt instance_id = dispatch_id().x;
        UInt visible_count = min(shared_instance_counts->read(4u),
                                 shared_instance_capacity_value);
        if_(instance_id >= visible_count, [&] { return_(); });
        UInt4 instance = shared_instances->read(instance_id);
        if_(instance.x == INVALID, [&] { return_(); });
        {
            UInt2 roots = shared_mesh_root_group_ranges->read(
                instance.x * shared_max_levels + depth);
            for (auto i : dynamic_range(roots.y)) {
                UInt slot = shared_root_count->atomic(0u).fetch_add(1u);
                if_(slot < shared_root_work_capacity, [&] {
                    shared_root_work->write(slot, make_uint2(
                        instance_id, shared_mesh_root_groups->read(roots.x + i)));
                }).else_([&] {
#if NANITE_DEBUG_TIMING
                    vis.debug_counts->atomic(33u).fetch_add(1u);
#endif
                });
            }
        }
    });

    auto build_shared_root_args = gpu.compile<1>([&](
        IndirectDispatchBufferVar dispatch_args) {
        UInt count = min(shared_root_count->read(0u),
                         shared_root_work_capacity);
        set_indirect_linear64(dispatch_args, count);
    });

    auto build_shared_group_queue_args = gpu.compile<1>([&](
        IndirectDispatchBufferVar dispatch_args, UInt depth)
    {
        UInt count = min(
            shared_group_queue_counts->read(depth),
            shared_group_queue_layout->read(depth).y);
        set_indirect_linear64(dispatch_args, count);
    });

    auto build_shared_cluster_args = gpu.compile<1>([&](
        IndirectDispatchBufferVar dispatch_args)
    {
        UInt total = min(shared_draw_group_count->read(0u),
                         shared_group_queue_entries);
        set_indirect_linear64(dispatch_args, total);
    });

    auto select_shared_group_clusters = gpu.compile<1>([&](
        UInt first,
        Float4 eye, Float4 fwd, Float4 right, Float4 up)
    {
        set_block_size(64u, 1u, 1u);
        UInt work = first + dispatch_id().x;
        UInt queue_work_count = min(shared_draw_group_count->read(0u),
                                    shared_group_queue_entries);
        if_(work >= queue_work_count, [&] { return_(); });
        UInt2 queued = shared_draw_group_queue->read(work);
        UInt instance_id = queued.x;
        UInt local_group = queued.y;

        UInt4 instance = shared_instances->read(instance_id);
        UInt4 mesh = shared_mesh_info->read(instance.x);
        UInt group_id = mesh.x + local_group;
        UInt state_index = instance.y + local_group;
        UInt state_bit = 1u << (state_index & 31u);
        if_(((shared_active->read(state_index >> 5u) & state_bit) == 0u) |
            ((shared_group_visible->read(state_index >> 5u) & state_bit) == 0u),
            [&] { return_(); });

        Float4 row0 = vis.transforms->read(instance.w * 3u + 0u);
        Float4 row1 = vis.transforms->read(instance.w * 3u + 1u);
        Float4 row2 = vis.transforms->read(instance.w * 3u + 2u);
        Float scale = shared_instance_scales->read(instance.w);
        UInt2 cluster_range = shared_group_cluster_ranges->read(group_id);
        for (auto i : dynamic_range(cluster_range.y)) {
            UInt cluster_id = cluster_range.x + i;
            UInt4 cluster = shared_clusters->read(cluster_id);
#if NANITE_DEBUG_TIMING
            vis.debug_counts->atomic(1u).fetch_add(1u);
#endif
            Bool keep_cluster = true;
            if_(cluster.w != INVALID, [&] {
                UInt refined_local = cluster.w - mesh.x;
                UInt refined_index = instance.y + refined_local;
                UInt refined_bit = 1u << (refined_index & 31u);
                keep_cluster =
                    (shared_active->read(refined_index >> 5u) & refined_bit) == 0u;
            });

            Float4 bounds = transformed_sphere(
                shared_cluster_bounds->read(cluster_id), row0, row1, row2, scale);
            keep_cluster = keep_cluster & in_frustum(bounds, eye, fwd, right, up);
            Float4 cone = shared_cluster_cones->read(cluster_id);
            Float3 axis = transformed_axis(cone.xyz(), row0, row1, row2);
            Bool cone_culled = backface_cone_culled(
                bounds, cone, eye.xyz(), axis,
                shared_instance_parts->read(instance.w).y != 0u);
            if (!disable_cones)
                keep_cluster = keep_cluster & !cone_culled;
            keep_cluster = keep_cluster &
                (pages.table->read(cluster.x) != INVALID);

            if_(keep_cluster, [&] {
                UInt dst = counts->atomic(0u).fetch_add(1u);
                if_(dst < uint(vis.capacity), [&] {
                    UInt4 info = shared_cluster_info->read(cluster_id);
#if NANITE_DEBUG_TIMING
                    vis.debug_counts->atomic(9u).fetch_add(info.x);
#endif
                    vis.clusters->write(dst, cluster);
                    vis.cluster_info->write(dst,
                        make_uint4(info.x, instance.w, info.z, info.y));
                    vis.cluster_bounds->write(dst, bounds);
                    selected->write(dst, dst);
                }).else_([&] {
                    counts->atomic(3u).fetch_add(1u);
                });
            });
        }
    });

    auto select_clusters = gpu.compile<1>([&](
        Float4 eye, Float4 fwd, Float4 right, Float4 up)
    {
        UInt id = dispatch_id().x;
        UInt4 cluster = vis.clusters->read(id);
        if_((active->read(cluster.z) == 0u) |
            (group_visible->read(cluster.z) == 0u), [&] { return_(); });
        if_(cluster.w != INVALID, [&] {
            if_(active->read(cluster.w) != 0u, [&] { return_(); });
        });

        Float4 bounds = cluster_bounds->read(id);
        if_(!in_frustum(bounds, eye, fwd, right, up), [&] { return_(); });
        UInt4 info = vis.cluster_info->read(id);
        Float4 cone = cluster_cones->read(id);
        Float4 row0 = vis.transforms->read(info.y * 3u + 0u);
        Float4 row1 = vis.transforms->read(info.y * 3u + 1u);
        Float4 row2 = vis.transforms->read(info.y * 3u + 2u);
        Bool cone_culled = backface_cone_culled(
            bounds, cone, eye.xyz(), transformed_axis(cone.xyz(), row0, row1, row2),
            transform_cone_valid->read(info.y) != 0u);
        if (!disable_cones)
            if_(cone_culled, [&] { return_(); });

        UInt dst = counts->atomic(0u).fetch_add(1u);
        if_(dst < uint(vis.capacity), [&] {
            selected->write(dst, id);
        }).else_([&] {
            counts->atomic(3u).fetch_add(1u);
        });
    });

    auto args = gpu.compile<1>([&](
        IndirectDispatchBufferVar dispatch_args, UInt count_index)
    {
        UInt count = min(counts->read(count_index), uint(vis.capacity));
        set_indirect_linear64(dispatch_args, count);
    });

    auto hzb_occludes = [&](auto &pyramid, UInt cid,
        Float4 eye, Float4 fwd, Float4 right, Float4 up)
    {
        return hzb_occludes_bounds(
            pyramid, vis.cluster_bounds->read(cid), eye, fwd, right, up);
    };

    auto clear_raster_buckets = gpu.compile<1>([&]() {
        UInt bucket = dispatch_id().x;
        if_(bucket < RASTER_TRIANGLE_BUCKET_COUNT, [&] {
            raster_bucket_counts->write(bucket, 0u);
            raster_bucket_write_counts->write(bucket, 0u);
        });
    });

    auto build_raster_bucket_offsets = gpu.compile<1>([&]() {
        UInt offset = 0u;
        for (auto bucket : range(RASTER_TRIANGLE_BUCKET_COUNT)) {
            raster_bucket_offsets->write(bucket, offset);
            raster_bucket_write_counts->write(bucket, 0u);
            offset += raster_bucket_counts->read(bucket);
        }
    });

    auto build_raster_scatter_args = gpu.compile<1>([&](
        IndirectDispatchBufferVar dispatch_args, UInt count_index)
    {
        UInt count = min(counts->read(count_index), uint(vis.capacity));
        // Round up so every lane reaches the shared-memory barriers.
        set_indirect_linear64(dispatch_args, count, true);
    });

    auto scatter_raster_buckets = gpu.compile<1>([&](UInt source_index) {
        set_block_size(64u, 1u, 1u);
        UInt i = dispatch_id().x;
        UInt count_index = ite(source_index == 0u, 1u, 2u);
        UInt count = min(counts->read(count_index), uint(vis.capacity));
        Bool active = i < count;
        UInt cid = INVALID;
        UInt triangle_count = 1u;
        UInt bucket = 0u;
        UInt page_base = INVALID;
        UInt first_triangle = 0u;
        if_(active, [&] {
            if_(source_index == 0u, [&] {
                cid = visible->read(i);
            }).else_([&] {
                cid = recovery->read(i);
            });
            UInt4 cluster = vis.clusters->read(cid);
            UInt4 info = vis.cluster_info->read(cid);
            triangle_count = max(info.x, 1u);
            bucket = min(
                (triangle_count - 1u) / RASTER_TRIANGLES_PER_BUCKET,
                RASTER_TRIANGLE_BUCKET_COUNT - 1u);
            UInt page_slot = pages.table->read(cluster.x);
            page_base = ite(page_slot == INVALID, INVALID,
                (page_slot + cluster.y) * 256u);
            first_triangle = info.y;
        });

        if (raster_unbucketed) {
            // Diagnostic/reference path: one fixed-width draw, no bucket
            // histogram or shared-memory prefix scan.
            if_(active, [&] {
                raster_bucket_clusters->write(i,
                    make_uint4(page_base, first_triangle, triangle_count,
                               cid * LANES));
            });
            return;
        }

        UInt lane = thread_x();
        Shared<uint> local_buckets{64u};
        Shared<uint> local_bucket_bases{RASTER_TRIANGLE_BUCKET_COUNT};
        local_buckets[lane] = ite(active, bucket, INVALID);
        sync_block();

        // Count each of the 32 buckets from the workgroup's lane values. This
        // avoids serializing a shared-memory atomic on the common tiny-cluster
        // bucket, which is especially costly for foliage-heavy views.
        if_(lane < RASTER_TRIANGLE_BUCKET_COUNT, [&] {
            UInt local_count = 0u;
            for (auto j : range(64u)) {
                local_count += cast<uint>(local_buckets.read(j) == lane);
            }
            if_(local_count > 0u, [&] {
                UInt base = raster_bucket_write_counts->atomic(lane)
                    .fetch_add(local_count);
                local_bucket_bases[lane] = base;
            });
        });
        sync_block();

        if_(active, [&] {
            UInt local_index = 0u;
            for (auto j : range(64u)) {
                local_index += cast<uint>((j < lane) &
                    (local_buckets.read(j) == bucket));
            }
            UInt bucket_index = local_bucket_bases.read(bucket) + local_index;
            raster_bucket_clusters->write(
                raster_bucket_offsets->read(bucket) + bucket_index,
                make_uint4(page_base, first_triangle, triangle_count,
                           cid * LANES));
        });
    });

    auto build_raster_draw_args = gpu.compile<1>([&]() {
        UInt record = dispatch_id().x;
        if_(record < RASTER_TRIANGLE_BUCKET_COUNT, [&] {
            UInt base = record * 4u;
            UInt vertex_count =
                min((record + 1u) * RASTER_TRIANGLES_PER_BUCKET, LANES) * 3u;
            UInt instance_count = min(
                raster_bucket_counts->read(record), uint(vis.capacity));
            raster_draw_args->write(base + 0u, vertex_count);
            raster_draw_args->write(base + 1u, instance_count);
            raster_draw_args->write(base + 2u, 0u);
            UInt first_instance = raster_indirect_base_instance
                ? raster_bucket_offsets->read(record)
                : 0u;
            raster_draw_args->write(base + 3u, first_instance);
#if NANITE_DEBUG_TIMING
            vis.debug_counts->atomic(12u).fetch_add(
                vertex_count * instance_count);
#endif
        });
    });

    auto hzb_base = gpu.compile<1>([&]() {
        UInt i = dispatch_id().x;
        UInt2 xy = make_uint2(i % width, i / width);
        hzb_current->write(i, visibility_id_target->read(xy).y);
    });

    auto hzb_reduce = gpu.compile<2>([&](UInt level) {
        UInt4 src = mip_info->read(level - 1u);
        UInt4 dst = mip_info->read(level);
        UInt2 xy = dispatch_id().xy();
        UInt value = 0u;

        for (uint y = 0u; y < 2u; ++y) {
            for (uint x = 0u; x < 2u; ++x) {
                UInt2 p = xy * 2u + make_uint2(x, y);
                if_((p.x < src.y) & (p.y < src.z), [&] {
                    value = max(value,
                        hzb_current->read(src.x + p.y * src.y + p.x));
                });
            }
        }
        hzb_current->write(dst.x + xy.y * dst.y + xy.x, value);
    });

    auto hzb_cull = gpu.compile<1>([&](
        Bool has_previous, Float4 previous_eye, Float4 previous_fwd,
        Float4 previous_right, Float4 previous_up)
    {
        UInt i = dispatch_id().x;
        if_(i >= min(counts->read(0u), uint(vis.capacity)), [&] { return_(); });
        UInt cid = selected->read(i);
        Bool hidden = false;
        if_(has_previous, [&] {
            hidden = hzb_occludes(hzb_previous, cid,
                previous_eye, previous_fwd, previous_right, previous_up);
        });
        visible_flags->write(i, cast<uint>(hidden));
        if_(!hidden, [&] {
            UInt dst = counts->atomic(1u).fetch_add(1u);
            visible->write(dst, cid);
            UInt triangle_count = max(vis.cluster_info->read(cid).x, 1u);
            UInt bucket = min(
                (triangle_count - 1u) / RASTER_TRIANGLES_PER_BUCKET,
                RASTER_TRIANGLE_BUCKET_COUNT - 1u);
            if (raster_unbucketed) bucket = RASTER_TRIANGLE_BUCKET_COUNT - 1u;
            raster_bucket_counts->atomic(bucket).fetch_add(1u);
#if NANITE_DEBUG_TIMING
            vis.debug_counts->atomic(10u).fetch_add(triangle_count);
#endif
        });
    });

    auto hzb_recovery = gpu.compile<1>([&](
        Float4 eye, Float4 fwd, Float4 right, Float4 up)
    {
        UInt i = dispatch_id().x;
        if_(i >= min(counts->read(0u), uint(vis.capacity)), [&] { return_(); });
        if_(visible_flags->read(i) == 0u, [&] { return_(); });
        UInt cid = selected->read(i);
        Bool hidden = hzb_occludes(hzb_current, cid, eye, fwd, right, up);
        if_(!hidden, [&] {
            UInt dst = counts->atomic(2u).fetch_add(1u);
            recovery->write(dst, cid);
            UInt triangle_count = max(vis.cluster_info->read(cid).x, 1u);
            UInt bucket = min(
                (triangle_count - 1u) / RASTER_TRIANGLES_PER_BUCKET,
                RASTER_TRIANGLE_BUCKET_COUNT - 1u);
            if (raster_unbucketed) bucket = RASTER_TRIANGLE_BUCKET_COUNT - 1u;
            raster_bucket_counts->atomic(bucket).fetch_add(1u);
#if NANITE_DEBUG_TIMING
            vis.debug_counts->atomic(11u).fetch_add(triangle_count);
#endif
        });
    });

    auto make_hardware_draw = [
      raster_shader, &pages, &vis, raster_draw_args, raster_bucket_offsets,
        raster_indirect_base_instance, raster_unbucketed,
        visibility_id_target, depth_attachment, mesh_format, raster_state,
        width, height
    ](const Buffer<uint4> &list, uint args_record,
      const nanite_camera &camera) mutable {
        RasterCameraConstants constants{};
        std::copy_n(camera.position, 3u, constants.eye);
        constants.eye[3] = camera.near_plane;
        std::copy_n(camera.forward, 3u, constants.forward);
        std::copy_n(camera.right, 3u, constants.right);
        constants.right[3] = camera.tan_half_fov_y *
            float(width) / float(height);
        std::copy_n(camera.up, 3u, constants.up);
        constants.up[3] = camera.tan_half_fov_y;
        constants.width = width;
        constants.height = height;
        constants.padding[0] = args_record;

        auto launcher = raster_shader->launcher();
        auto bindings = raster_shader->bindings();
        for (uint i = 0u; i < bindings.size(); ++i) {
            const auto &binding = bindings[i];
            if (binding.kind == NativeShaderResourceKind::StructuredBuffer) {
                switch (binding.register_index) {
                    case 0u:
                        launcher.add_buffer_by_index(i, list.view(), Usage::READ);
                        break;
                    case 4u:
                        launcher.add_buffer_by_index(i, pages.pool.view(), Usage::READ);
                        break;
                    case 5u:
                        launcher.add_buffer_by_index(i, vis.transforms.view(), Usage::READ);
                        break;
                    case 8u:
                        if (!raster_indirect_base_instance)
                            launcher.add_buffer_by_index(
                                i, raster_bucket_offsets.view(), Usage::READ);
                        break;
                    default:
                        throw std::runtime_error(
                            "Unexpected Nanite hardware raster SRV binding");
                }
            } else if (binding.kind == NativeShaderResourceKind::RWStructuredBuffer) {
                switch (binding.register_index) {
                    case 6u:
                        launcher.add_buffer_by_index(i, vis.depth.view(), Usage::READ_WRITE);
                        break;
                    default:
                        throw std::runtime_error(
                            "Unexpected Nanite hardware raster UAV binding");
                }
            } else {
                throw std::runtime_error(
                    "Unexpected resource type in Nanite hardware raster shader");
            }
        }
        launcher.add_uniform(constants);

        luisa::vector<RasterMesh> scene;
        scene.emplace_back(
            luisa::span<VertexBufferView const>{}, LANES * 3u, 1u, 0u);
        if (raster_indirect_base_instance && !raster_unbucketed) {
            return std::move(launcher).draw_indirect_batch(
                std::move(scene), raster_draw_args.view(),
                RASTER_TRIANGLE_BUCKET_COUNT,
                4u * sizeof(uint32_t), mesh_format,
                Viewport{0u, 0u, width, height}, raster_state,
                &depth_attachment, visibility_id_target.view());
        }
        return std::move(launcher).draw_indirect(
            std::move(scene), raster_draw_args.view(size_t(args_record) * 4u, 4u),
            mesh_format, Viewport{0u, 0u, width, height}, raster_state,
            &depth_attachment, visibility_id_target.view());
    };

#if NANITE_DEBUG_TIMING
    auto label_shader = [&](const char *name, uint64_t handle) {
        std::string query = "vk_timeline_label:shader:" +
            std::to_string(handle) + ":" + name;
        (void)gpu.query(luisa::string_view{query});
    };
    label_shader("NaniteCullSharedAssemblies",
                 cull_shared_assembly_candidates.handle());
    label_shader("NaniteCullSharedCandidateBlocks",
                 cull_shared_candidate_blocks.handle());
    label_shader("NaniteBuildSharedCandidateArgs",
                 build_shared_candidate_args.handle());
    label_shader("NaniteClearSharedState", clear_shared_state.handle());
    label_shader("NaniteClear", clear.handle());
    label_shader("NanitePackVisibilityIds", copy_visibility_ids.handle());
    label_shader("NaniteTraverse", traverse.handle());
    label_shader("NaniteSelectGroups", select_groups.handle());
    label_shader("NaniteSelectClusters", select_clusters.handle());
    label_shader("NaniteSelectSharedGroups", select_shared_groups.handle());
    label_shader("NaniteSelectSharedGroupClusters",
                 select_shared_group_clusters.handle());
    label_shader("NaniteExpandSharedAssemblies",
                 expand_shared_assembly_instances.handle());
    label_shader("NaniteSeedSharedRoots", seed_shared_root_work.handle());
    label_shader("NaniteBuildSharedRootArgs", build_shared_root_args.handle());
    label_shader("NaniteBuildSharedAssemblyArgs",
                 build_shared_assembly_args.handle());
    label_shader("NaniteBuildSharedSeedArgs", build_shared_seed_args.handle());
    label_shader("NaniteBuildSharedStateClearArgs",
                 build_shared_state_clear_args.handle());
    label_shader("NaniteBuildSharedGroupQueueArgs",
                 build_shared_group_queue_args.handle());
    label_shader("NaniteClearRasterBuckets", clear_raster_buckets.handle());
    label_shader("NaniteCompactPageRequests",
                 compact_page_requests.handle());
    label_shader("NaniteRasterBucketOffsets",
                 build_raster_bucket_offsets.handle());
    label_shader("NaniteBuildRasterScatterArgs",
                 build_raster_scatter_args.handle());
    label_shader("NaniteScatterRasterBuckets",
                 scatter_raster_buckets.handle());
    label_shader("NaniteArgs", args.handle());
    label_shader("NaniteRasterDrawArgs", build_raster_draw_args.handle());
    label_shader("NaniteHardwareRaster", raster_shader->handle());
#if NANITE_DEBUG_TIMING
    if (indexed_benchmark) {
        label_shader("ConventionalIndexedBenchmark",
                     indexed_benchmark->shader->handle());
        label_shader("ConventionalIndexedBenchmarkClear",
                     indexed_benchmark_clear_handle);
    }
#endif
    label_shader("NaniteHzbBase", hzb_base.handle());
    label_shader("NaniteHzbReduce", hzb_reduce.handle());
    label_shader("NaniteHZBCull", hzb_cull.handle());
    label_shader("NaniteHZBRecovery", hzb_recovery.handle());
#endif

    auto keep_alive = std::tuple{
        cluster_bounds,
        cluster_cones,
        transform_cone_valid,
        groups,
        group_bounds,
        group_errors,
        parents,
        nodes,
        node_bounds,
        node_order,
        group_order,
        node_visible,
        group_visible,
        active,
        shared_mesh_info,
        shared_mesh_colors,
        shared_instances,
        shared_assembly_part_info,
        shared_assembly_info,
        shared_assembly_group_state_counts,
        shared_assembly_proxy_only,
        shared_assembly_bounds,
        shared_assembly_proxy_source_errors,
        shared_assembly_instances,
        shared_assembly_instance_cone_valid,
        shared_assembly_candidate_words,
        shared_candidate_block_map,
        shared_candidate_block_bounds,
        shared_candidate_block_queue,
        shared_candidate_block_count,
        shared_candidate_indirect,
        shared_instance_counts,
        shared_groups,
        shared_group_bounds,
        shared_group_errors,
        shared_parents,
        shared_clusters,
        shared_cluster_info,
        shared_cluster_bounds,
        shared_cluster_cones,
        shared_part_transforms,
        shared_assembly_part_bounds,
        shared_instance_scales,
        shared_instance_parts,
        shared_instance_lod_bias,
        shared_base_transforms,
        shared_base_scales,
        cull_shared_assembly_candidates,
        build_shared_assembly_args,
        build_shared_seed_args,
        build_shared_state_clear_args,
        clear_shared_state,
        expand_shared_assembly_instances,
        shared_mesh_root_group_ranges,
        shared_mesh_root_groups,
        shared_mesh_root_cut_sizes,
        reserve_shared_root_cut,
        shared_root_work,
        shared_root_count,
        shared_root_indirect,
        reset_shared_root_work,
        seed_shared_root_work,
        build_shared_root_args,
        shared_group_children,
        shared_group_children_ranges,
        shared_group_cluster_ranges,
        shared_active,
        shared_group_visible,
        shared_scheduled,
        shared_group_queue,
        shared_group_queue_layout,
        shared_group_queue_counts,
        shared_draw_group_queue,
        shared_draw_group_count,
        shared_cut_reserved,
        shared_selection_indirect,
        shared_cluster_indirect,
        selected,
        visible,
        recovery,
        visible_flags,
        raster_bucket_clusters,
        raster_bucket_counts,
        raster_bucket_offsets,
        raster_bucket_write_counts,
        counts,
        vis.debug_counts,
        raster_draw_args,
        indirect,
        mip_info,
        hzb_previous,
        hzb_current
#if NANITE_DEBUG_TIMING
        , indexed_benchmark,
        append_indexed_benchmark
#endif
    };

    std::vector<uint4> frame_shared_instances;
    frame_shared_instances.reserve(std::min<size_t>(
        shared_instance_capacity_value, 4096u));
    std::vector<uint2> frame_candidate_block_map;
    std::vector<float4> frame_candidate_block_bounds;
    std::vector<CandidateUpload> frame_candidate_uploads;
    AssemblyCandidateCache assembly_candidate_cache(
        shared_assembly_candidate_capacity);
    std::vector<uint2> frame_shared_parts;
    std::vector<float> frame_shared_lod_bias;
    std::vector<float4> frame_shared_transforms;
    frame_shared_transforms.reserve(std::min<size_t>(
        shared_instance_capacity_value, 4096u) * 3u);
    std::vector<float> frame_shared_scales;
    std::vector<float4> frame_shared_colors;
    std::vector<uint8_t> chunk_proxy_state(scene.chunks.size(), 0u);
    std::vector<std::vector<CandidateCost>> block_costs(scene.archive_backing ? 0u : scene.chunks.size());

    return [=, &stream = runtime_stream, &scene, &pages, &vis,
            frame_shared_instances = std::move(frame_shared_instances),
            frame_candidate_block_map = std::move(frame_candidate_block_map),
            frame_candidate_block_bounds =
                std::move(frame_candidate_block_bounds),
            frame_candidate_uploads = std::move(frame_candidate_uploads),
            assembly_candidate_cache = std::move(assembly_candidate_cache),
            frame_shared_parts = std::move(frame_shared_parts),
            frame_shared_lod_bias = std::move(frame_shared_lod_bias),
            frame_shared_transforms = std::move(frame_shared_transforms),
            frame_shared_scales = std::move(frame_shared_scales),
            frame_shared_colors = std::move(frame_shared_colors),
            shared_spatial_chunk_index = std::move(shared_spatial_chunk_index),
            spatial_large_chunk_flags = std::move(spatial_large_chunk_flags),
            spatial_large_chunks = std::move(spatial_large_chunks),
            unindexed_chunks = std::move(unindexed_chunks),
            chunk_proxy_state = std::move(chunk_proxy_state),
            block_costs = std::move(block_costs),
            chunk_cull_ids = std::move(chunk_cull_ids),
            chunk_cull_nodes = std::move(chunk_cull_nodes),
            shared_spatial_chunk_size = shared_spatial_chunk_size,
            spatial_query_margin = spatial_query_margin,
            history_valid = false,
            capacity_fallback_warned = false,
            previous_camera = nanite_camera{},
            previous_lod_pixels = std::numeric_limits<float>::quiet_NaN(),
            previous_streaming_radius = std::numeric_limits<float>::quiet_NaN(),
            previous_residency_revision = pages.revision,
            request_epoch = 0u](
        const nanite_camera &camera, float lod_pixels, float streaming_radius,
        uint world_chunk_radius, float world_lod_scale) mutable {
        (void)keep_alive;

        auto eye = f4(camera.position[0], camera.position[1], camera.position[2], camera.near_plane);
        auto fwd = f4(camera.forward[0], camera.forward[1], camera.forward[2]);
        auto right = f4(camera.right[0], camera.right[1], camera.right[2],
                        camera.tan_half_fov_y * float(width) / float(height));
        auto up = f4(camera.up[0], camera.up[1], camera.up[2], camera.tan_half_fov_y);
        auto previous_eye = f4(previous_camera.position[0],
            previous_camera.position[1], previous_camera.position[2],
            previous_camera.near_plane);
        auto previous_fwd = f4(previous_camera.forward[0],
            previous_camera.forward[1], previous_camera.forward[2]);
        auto previous_right = f4(previous_camera.right[0],
            previous_camera.right[1], previous_camera.right[2],
            previous_camera.tan_half_fov_y * float(width) / float(height));
        auto previous_up = f4(previous_camera.up[0], previous_camera.up[1],
            previous_camera.up[2], previous_camera.tan_half_fov_y);
        auto same3 = [](const float *a, const float *b) {
            return a[0] == b[0] && a[1] == b[1] && a[2] == b[2];
        };
        const bool same_camera = history_valid &&
            same3(camera.position, previous_camera.position) &&
            same3(camera.forward, previous_camera.forward) &&
            same3(camera.right, previous_camera.right) &&
            same3(camera.up, previous_camera.up) &&
            camera.near_plane == previous_camera.near_plane &&
            camera.tan_half_fov_y == previous_camera.tan_half_fov_y;
        // Early assembly rejection currently has no same-level recovery.
        // Keep the correct cluster-level two-pass path until it does.
        const bool early_hzb_valid = false;
        const bool reset_request_epochs =
            request_epoch == std::numeric_limits<uint>::max();
        request_epoch = reset_request_epochs ? 1u : request_epoch + 1u;

        uint visible_chunk_count = 0u;
        uint visible_instance_overflow = 0u;
        uint aggregate_chunk_count = 0u;
        uint aggregate_proxy_candidates = 0u;
        uint aggregate_proxy_rejected = 0u;
        uint aggregate_proxy_error_bins[8]{};
        uint capacity_fallback_chunks = 0u;
        float capacity_fallback_error_pixels_max = 0.f;
        bool capacity_overflow_predicted = false;
        uint64_t visible_root_work_bound = 0u;
        uint frame_output_instance_count = 0u;
        uint64_t frame_group_state_count = 0u;
        uint64_t visible_assembly_candidate_count = 0u;
        uint64_t frame_assembly_candidate_count = 0u;
        const CpuFrustum camera_frustum = make_cpu_frustum(
            camera, width, height, streaming_radius);
        frame_shared_instances.clear();
        frame_candidate_block_map.clear();
        frame_candidate_block_bounds.clear();
        frame_candidate_uploads.clear();
        frame_shared_parts.clear();
        frame_shared_lod_bias.clear();
        frame_shared_transforms.clear();
        frame_shared_scales.clear();
        frame_shared_colors.clear();
        if (shared) {
            assembly_candidate_cache.begin_frame();
#if NANITE_DEBUG_TIMING
            const auto chunk_cull_begin = debug_clock::now();
#endif
            struct VisibleChunk {
                float distance_squared;
                uint id;
                bool aggregate;
                float aggregate_error_pixels;
                float ring;
                CandidateCost source_cost{};
                uint block_begin{}, block_end{};
            };
            std::vector<uint> visible_blocks;
            std::vector<VisibleChunk> visible_chunks;
            visible_chunks.reserve(4096u);
            // Render coverage is centered on the current cell every frame,
            // even while a new CPU/GPU snapshot is being prepared. Use AABB
            // overlap so large authored objects crossing a cell are retained.
            const bool limit_square = world_chunk_size > 0.f && world_chunk_radius > 0u;
            const double half = (double(world_chunk_radius) + .5) * world_chunk_size;
            const double center_x = limit_square ? (std::floor(double(camera.position[0])/world_chunk_size)+.5)*world_chunk_size : 0.;
            const double center_z = limit_square ? (std::floor(double(camera.position[2])/world_chunk_size)+.5)*world_chunk_size : 0.;
            auto consider_chunk = [&](uint chunk_id, bool force_proxy = false,
                                      bool force_source = false,
                                      bool allow_outside = false) {
                if (!scene.chunks[chunk_id].has_bounds)
                    return;
                const auto &bounds = shared_chunk_bounds_cpu[chunk_id];
                const float dx = bounds.x - camera.position[0];
                const float dy = bounds.y - camera.position[1];
                const float dz = bounds.z - camera.position[2];
                const float distance_squared = dx * dx + dy * dy + dz * dz;
                if (!sphere_in_frustum_cpu(camera_frustum, bounds))
                    return;
                const auto &chunk = scene.chunks[chunk_id];
                if (!force_proxy && !allow_outside && limit_square &&
                    (chunk.hi.x < center_x-half || chunk.lo.x > center_x+half ||
                     chunk.hi.z < center_z-half || chunk.lo.z > center_z+half)) return;
                float ring = 2.f;
                if (world_chunk_size > 0.f) {
                    const float x = camera.position[0], y = camera.position[1], z = camera.position[2];
                    const float dx = std::max({chunk.lo.x-x, x-chunk.hi.x, 0.f});
                    const float dy = std::max({chunk.lo.y-y, y-chunk.hi.y, 0.f});
                    const float dz = std::max({chunk.lo.z-z, z-chunk.hi.z, 0.f});
                    ring = std::sqrt(dx*dx+dy*dy+dz*dz) / 8.f;
                }
                bool use_aggregate = false;
                float aggregate_error_pixels =
                    std::numeric_limits<float>::infinity();
                if (chunk.aggregate_assembly != INVALID) {
                    aggregate_error_pixels = projected_error_cpu(
                        bounds, chunk.aggregate_error, camera, height);
                    const float base_threshold = lod_pixels;
                    // An archive uses deterministic screen-error cuts. A
                    // failed preflight must not alter the next frame's cut.
                    const float threshold = scene.archive_backing ? base_threshold :
                        (chunk_proxy_state[chunk_id] ? base_threshold : base_threshold * .9f);
                    use_aggregate = !force_source &&
                        (force_proxy || (ring >= 1.f && aggregate_error_pixels <= threshold));
                    ++aggregate_proxy_candidates;
                    const uint error_bin = aggregate_error_pixels < 0.5f ? 0u :
                        aggregate_error_pixels < 1.f ? 1u :
                        aggregate_error_pixels < 2.f ? 2u :
                        aggregate_error_pixels < 4.f ? 3u :
                        aggregate_error_pixels < 8.f ? 4u :
                        aggregate_error_pixels < 16.f ? 5u :
                        aggregate_error_pixels < 64.f ? 6u : 7u;
                    ++aggregate_proxy_error_bins[error_bin];
                    if (!use_aggregate) ++aggregate_proxy_rejected;
                }
                chunk_proxy_state[chunk_id] = uint8_t(use_aggregate);
                visible_chunks.push_back({
                    distance_squared, chunk_id, use_aggregate,
                    aggregate_error_pixels, ring});
            };

            const double query_radius = double(streaming_radius) +
                                        double(spatial_query_margin);
            const bool use_spatial_index =
                streaming_radius > 0.f && shared_spatial_chunk_size > 0.f &&
                !shared_spatial_chunk_index.empty() &&
                std::isfinite(query_radius) && query_radius < 1.e12;
            struct WorldRootRequest { bool ready{}; uint rank{}; };
            std::map<uint, WorldRootRequest> root_requests;
            auto root_rank = [&](uint id) {
                const auto &bounds = shared_chunk_bounds_cpu[id];
                const float pixels = projected_error_cpu(bounds, bounds.w, camera, height);
                // Root coverage outranks optional refinements, but roots
                // compete by projected size instead of arbitrary page ID.
                return 0x7e000000u | uint(std::clamp(pixels, 0.f, 65535.f));
            };
            auto request_mesh = [&](uint mesh, uint rank) {
                auto [it, inserted] = root_requests.try_emplace(mesh);
                if (inserted) it->second.ready = pages.world_mesh_ready(mesh);
                it->second.rank = std::max(it->second.rank, rank);
                return it->second.ready;
            };
            auto request_proxy = [&](const Chunk &node, uint rank) {
                if (node.aggregate_assembly == INVALID) return false;
                const auto &parts = scene.assemblies[node.aggregate_assembly].proxy_parts;
                bool ready = !parts.empty();
                for (const auto &part : parts)
                    if (!request_mesh(part.mesh, rank)) ready = false;
                return ready;
            };
            if (!scene.world_roots.empty()) {
                auto traverse_world = [&](auto &self, uint id) -> bool {
                    const auto &node = scene.chunks[id];
                    const auto &bounds = shared_chunk_bounds_cpu[id];
                    if (!node.has_bounds || !sphere_in_frustum_cpu(camera_frustum, bounds)) return true;
                    const bool outside_detail = limit_square &&
                        (node.hi.x < center_x-half || node.lo.x > center_x+half ||
                         node.hi.z < center_z-half || node.lo.z > center_z+half);
                    if (node.world_children.empty()) {
                        // A detail-radius boundary is not a coverage boundary.
                        // A visible leaf may lack a cooked aggregate, or its
                        // aggregate pages may still be in flight. In either
                        // case request and submit its source roots instead of
                        // reporting a successful but empty hierarchy cut.
                        // A radius alone cannot justify a high-error proxy.
                        // Use the ordinary screen-space cut even outside it.
                        const size_t before = visible_chunks.size();
                        consider_chunk(id, false, false, outside_detail);
                        if (visible_chunks.size() == before) return true;
                        if (visible_chunks.back().aggregate) {
                            if (request_proxy(node, root_rank(id))) return true;
                            visible_chunks.resize(before);
                            consider_chunk(id, false, true, outside_detail);
                        }
                        bool ready = true;
                        for (uint mesh : node.root_meshes_view())
                            if (!request_mesh(mesh, root_rank(id))) ready = false;
                        return ready;
                    }
                    const float x = camera.position[0], y = camera.position[1], z = camera.position[2];
                    const float dx = std::max({node.lo.x-x, x-node.hi.x, 0.f});
                    const float dy = std::max({node.lo.y-y, y-node.hi.y, 0.f});
                    const float dz = std::max({node.lo.z-z, z-node.hi.z, 0.f});
                    const float distance = std::sqrt(dx*dx+dy*dy+dz*dz);
                    const bool has_proxy = node.aggregate_assembly != INVALID;
                    const bool eligible = has_proxy &&
                        distance >= std::max(8.f, scene.spatial_chunk_size * .5f) &&
                        projected_error_cpu(bounds, node.aggregate_error, camera, height) <=
                            lod_pixels * world_lod_scale;
                    if (eligible && request_proxy(node, root_rank(id))) {
                        consider_chunk(id, true);
                        return true;
                    }
                    const auto begin = visible_chunks.size();
                    bool children_ready = true;
                    for (uint child : node.world_children)
                        if (!self(self, child)) children_ready = false;
                    // Keep a complete coarse cut while the replacement roots
                    // arrive. Never submit the parent and descendants together.
                    if (!children_ready && has_proxy && request_proxy(node, root_rank(id) | 0x01000000u)) {
                        visible_chunks.resize(begin);
                        consider_chunk(id, true);
                        return true;
                    }
                    return children_ready;
                };
                for (uint root : scene.world_roots) traverse_world(traverse_world, root);
            } else if (use_spatial_index) {
                const double size = shared_spatial_chunk_size;
                const double limit = std::ldexp(1.0, 63);
                auto to_cell = [&](double coordinate) {
                    const double cell = std::floor(coordinate / size);
                    require(cell >= -limit && cell < limit,
                            "Camera is outside the spatial chunk index range");
                    return static_cast<int64_t>(cell);
                };
                std::array<int64_t, 3> min_cell;
                std::array<int64_t, 3> max_cell;
                for (uint axis = 0u; axis < 3u; ++axis) {
                    min_cell[axis] = to_cell(
                        double(camera.position[axis]) - query_radius);
                    max_cell[axis] = to_cell(
                        double(camera.position[axis]) + query_radius);
                }
                auto it = std::lower_bound(
                    shared_spatial_chunk_index.begin(),
                    shared_spatial_chunk_index.end(), min_cell[0],
                    [](const SpatialChunkRef &ref, int64_t cell_x) {
                        return ref.cell[0] < cell_x;
                    });
                for (; it != shared_spatial_chunk_index.end() &&
                       it->cell[0] <= max_cell[0]; ++it) {
                    const uint chunk_id = it->id;
                    if (spatial_large_chunk_flags[chunk_id] ||
                        it->cell[1] < min_cell[1] ||
                        it->cell[1] > max_cell[1] ||
                        it->cell[2] < min_cell[2] ||
                        it->cell[2] > max_cell[2])
                        continue;
                    consider_chunk(chunk_id);
                }
                for (uint chunk_id : spatial_large_chunks)
                    consider_chunk(chunk_id);
                for (uint chunk_id : unindexed_chunks)
                    consider_chunk(chunk_id);
            } else if (!chunk_cull_nodes.empty()) {
                auto traverse = [&](auto &self, uint id) -> void {
                    const auto &node = chunk_cull_nodes[id];
                    if (!sphere_in_frustum_cpu(camera_frustum, node.bounds)) return;
                    if (node.count) {
                        for (uint i = node.begin; i < node.begin + node.count; ++i)
                            consider_chunk(chunk_cull_ids[i]);
                    } else {
                        self(self, node.left);
                        self(self, node.right);
                    }
                };
                traverse(traverse, 0u);
            } else {
                for (uint chunk_id = 0u; chunk_id < scene.chunks.size(); ++chunk_id)
                    consider_chunk(chunk_id);
            }
            std::sort(visible_chunks.begin(), visible_chunks.end(),
                [](const VisibleChunk &a, const VisibleChunk &b) {
                    return a.distance_squared == b.distance_squared ? a.id < b.id :
                        a.distance_squared < b.distance_squared;
                });
#if NANITE_DEBUG_TIMING
            if (timings)
                timings->cpu_chunk_cull_ms =
                    debug_elapsed_ms(chunk_cull_begin);
            const auto instance_lod_begin = debug_clock::now();
#endif
            // Reserve enough bounded transient storage before the GPU expands
            // assembly parts. If the requested cut cannot fit, replace the
            // lowest-error eligible spatial chunks with their complete
            // aggregate representation. This preserves a coarse representation
            // instead of allowing the GPU expansion queue to drop whole
            // assemblies when the configured capacity is reached.
            // A chunk AABB is only a broad phase. Count each intersecting
            // assembly block, not all placements in every intersecting chunk.
            // Direct meshes use the same test as their eventual submission.
            auto candidate_bounds = [&](uint id) -> std::span<const float4> {
                return scene.archive_backing ? scene.chunks[id].candidate_bounds_view() :
                    std::span<const float4>{shared_chunk_candidate_block_bounds[id]};
            };
            for (auto &visible : visible_chunks) {
                if (visible.aggregate) continue;
                const auto &chunk = scene.chunks[visible.id];
                auto &cost = visible.source_cost;
                const auto bounds = candidate_bounds(visible.id);
                if (!scene.archive_backing && block_costs[visible.id].empty())
                    block_costs[visible.id].resize(bounds.size());
                visible.block_begin = narrow(visible_blocks.size());
                for (uint block = 0u; block < bounds.size(); ++block) {
                    if (!sphere_in_frustum_cpu(camera_frustum, bounds[block]))
                        continue;
                    if (scene.archive_backing) {
                        cost.add(chunk.candidate_costs_view()[block]);
                    } else {
                        auto &entry = block_costs[visible.id][block];
                        if (!entry.candidates) entry = candidate_block_cost(scene, chunk, block);
                        cost.add(entry);
                    }
                    visible_blocks.push_back(block);
                }
                visible.block_end = narrow(visible_blocks.size());
                for (const auto &instance : chunk.instances_view()) {
                    const auto &asset = scene.assets[instance.mesh];
                    if (!sphere_in_frustum_cpu(camera_frustum,
                            transformed_instance_sphere(asset, instance))) continue;
                    ++cost.parts;
                    cost.states += asset.groups.size();
                    cost.roots += asset_root_work_count(asset);
                }
            }
            auto aggregate_cost = [&](uint id) {
                const auto &chunk = scene.chunks[id];
                return CandidateCost{chunk.aggregate_output_part_bound,
                    chunk.aggregate_group_state_bound, 1u, chunk.aggregate_root_work_bound};
            };
            auto chosen_cost = [&](const VisibleChunk &v) {
                return v.aggregate ? aggregate_cost(v.id) : v.source_cost;
            };
            uint64_t estimated_output_parts = 0u;
            uint64_t estimated_group_states = 0u;
            uint64_t estimated_assembly_candidates = 0u;
            uint64_t estimated_root_work = 0u;
            auto accumulate_capacity = [](uint64_t &total, uint64_t value,
                                          const char *message) {
                require(value <= std::numeric_limits<uint64_t>::max() - total,
                        message);
                total += value;
            };
            for (const auto &v : visible_chunks) {
                const auto cost = chosen_cost(v);
                accumulate_capacity(estimated_output_parts, cost.parts, "Visible output-part estimate overflow");
                accumulate_capacity(estimated_group_states, cost.states, "Visible group-state estimate overflow");
                accumulate_capacity(estimated_assembly_candidates, cost.candidates, "Visible candidate estimate overflow");
                accumulate_capacity(estimated_root_work, cost.roots, "Visible root-work estimate overflow");
            }
            const uint64_t output_part_limit =
                shared_instance_capacity_value;
            const uint64_t group_state_limit = shared_state_limit;
            const uint64_t assembly_candidate_limit =
                shared_assembly_candidate_capacity;
            auto over_capacity = [&] {
                return estimated_output_parts > output_part_limit ||
                       estimated_group_states > group_state_limit ||
                       estimated_assembly_candidates >
                           assembly_candidate_limit ||
                       estimated_root_work > shared_root_work_capacity;
            };
            if (over_capacity()) {
                std::vector<size_t> fallback_candidates;
                fallback_candidates.reserve(visible_chunks.size());
                for (size_t i = 0u; i < visible_chunks.size(); ++i) {
                    const auto &visible_chunk = visible_chunks[i];
                    const auto &chunk = scene.chunks[visible_chunk.id];
                    if (visible_chunk.aggregate ||
                        (!scene.archive_backing && visible_chunk.ring < 1.f) ||
                        chunk.aggregate_assembly == INVALID ||
                        (strict_lod &&
                         visible_chunk.aggregate_error_pixels > lod_pixels) ||
                        chunk.aggregate_output_part_bound >
                            visible_chunk.source_cost.parts ||
                        chunk.aggregate_group_state_bound >
                            visible_chunk.source_cost.states ||
                        chunk.aggregate_root_work_bound >
                            visible_chunk.source_cost.roots)
                        continue;
                    const bool reduces_output =
                        chunk.aggregate_output_part_bound < visible_chunk.source_cost.parts;
                    const bool reduces_state =
                        chunk.aggregate_group_state_bound < visible_chunk.source_cost.states;
                    const bool reduces_candidates = visible_chunk.source_cost.candidates > 1u;
                    const bool reduces_root_work =
                        chunk.aggregate_root_work_bound < visible_chunk.source_cost.roots;
                    if (reduces_output || reduces_state ||
                        reduces_candidates || reduces_root_work)
                        fallback_candidates.push_back(i);
                }
                std::sort(fallback_candidates.begin(),
                    fallback_candidates.end(), [&](size_t a, size_t b) {
                        const auto &left = visible_chunks[a];
                        const auto &right = visible_chunks[b];
                        // Preserve near detail until distant alternatives have
                        // been exhausted. Under pressure coarsen rather than clip.
                        if (scene.archive_backing &&
                            (left.ring < 1.f) != (right.ring < 1.f))
                            return left.ring >= 1.f;
                        if (left.aggregate_error_pixels !=
                            right.aggregate_error_pixels)
                            return left.aggregate_error_pixels <
                                   right.aggregate_error_pixels;
                        auto saving = [&](const VisibleChunk &v) {
                            const auto old = v.source_cost, next = aggregate_cost(v.id);
                            return old.parts - next.parts + old.states - next.states +
                                old.roots - next.roots + (old.candidates > 0u ? old.candidates - 1u : 0u);
                        };
                        const auto left_saving = saving(left), right_saving = saving(right);
                        if (left_saving != right_saving) return left_saving > right_saving;
                        return left.id < right.id;
                    });
                for (size_t index : fallback_candidates) {
                    if (!over_capacity()) break;
                    auto &visible_chunk = visible_chunks[index];
                    const auto &chunk = scene.chunks[visible_chunk.id];
                    const auto old = visible_chunk.source_cost, next = aggregate_cost(visible_chunk.id);
                    if (old.candidates == 0u &&
                        estimated_assembly_candidates >= assembly_candidate_limit) continue;
                    // Capacity cannot make an unresident proxy drawable.
                    // Keep the source cut until every replacement root exists.
                    if (scene.archive_backing && !request_proxy(chunk,
                            root_rank(visible_chunk.id) | 0x01000000u)) continue;
                    estimated_output_parts -= old.parts - next.parts;
                    estimated_group_states -= old.states - next.states;
                    estimated_root_work -= old.roots - next.roots;
                    estimated_assembly_candidates = estimated_assembly_candidates - old.candidates + next.candidates;
                    visible_chunk.aggregate = true;
                    chunk_proxy_state[visible_chunk.id] = 1u;
                    ++capacity_fallback_chunks;
                    capacity_fallback_error_pixels_max = std::max(
                        capacity_fallback_error_pixels_max,
                        visible_chunk.aggregate_error_pixels);
                }
            }
            if (!scene.world_roots.empty()) {
                std::vector<std::pair<uint, uint>> wanted_roots;
                for (const auto &[mesh, request] : root_requests)
                    pages.append_world_mesh_requests(mesh, request.rank, wanted_roots);
                pages.set_world_requests(std::move(wanted_roots));
            }
            capacity_overflow_predicted = over_capacity();
            visible_root_work_bound = estimated_root_work;
            if (capacity_overflow_predicted)
                throw CapacityExceeded(
                    "Visible scene work exceeds Nanite's bounded GPU capacity "
                    "after aggregate selection (parts " +
                    std::to_string(estimated_output_parts) + "/" +
                    std::to_string(output_part_limit) + ", group states " +
                    std::to_string(estimated_group_states) + "/" +
                    std::to_string(group_state_limit) + ", candidates " +
                    std::to_string(estimated_assembly_candidates) + "/" +
                    std::to_string(assembly_candidate_limit) + ", roots " +
                    std::to_string(estimated_root_work) + "/" +
                    std::to_string(shared_root_work_capacity) + ")");
            if (capacity_fallback_chunks != 0u &&
                capacity_fallback_error_pixels_max > lod_pixels &&
                !capacity_fallback_warned) {
                std::fprintf(stderr,
                    "[nanite] coarsening %u spatial chunks to stay within "
                    "the %u-part/root-work capacity; peak aggregate error %.3f px "
                    "exceeds requested %.3f px LOD\n",
                    capacity_fallback_chunks,
                    shared_instance_capacity_value,
                    capacity_fallback_error_pixels_max, lod_pixels);
                capacity_fallback_warned = true;
            }
            auto append_visible_instance = [&](
                uint mesh_id, uint base_transform, uint part_id,
                uint cone_valid) {
                require(frame_output_instance_count <
                            shared_instance_capacity_value,
                        "Visible instance capacity exceeded; increase "
                        "visible_cluster_capacity or reduce streaming_radius");
                const auto &asset = scene.assets[mesh_id];
                require(asset.groups.size() <= shared_state_limit -
                            frame_group_state_count,
                        "Visible shared hierarchy exceeds the 64M group-state limit; "
                        "reduce the visible instance capacity or streaming radius");
                uint frame_instance_index = narrow(
                    frame_shared_instances.size());
                frame_shared_instances.push_back(u4(
                    mesh_id,
                    static_cast<uint>(frame_group_state_count),
                    base_transform, frame_instance_index));
                frame_shared_parts.push_back(u2(part_id, cone_valid));
                frame_shared_lod_bias.push_back(0.f);
                frame_shared_colors.push_back(asset.color);
                frame_group_state_count += asset.groups.size();
                ++frame_output_instance_count;
            };
            for (const auto &visible_chunk : visible_chunks) {
                const auto &chunk = scene.chunks[visible_chunk.id];
                const uint64_t assembly_count = chosen_cost(visible_chunk).candidates;
                require(chunk.assemblies_view().size() <=
                            std::numeric_limits<uint64_t>::max() -
                                visible_assembly_candidate_count,
                        "Visible assembly candidate count overflow");
                visible_assembly_candidate_count += chunk.assemblies_view().size();
                require(assembly_count <=
                            std::numeric_limits<uint64_t>::max() -
                                frame_assembly_candidate_count,
                        "GPU assembly candidate count overflow");
                frame_assembly_candidate_count += assembly_count;
                aggregate_chunk_count += uint(visible_chunk.aggregate);
            }
            require(frame_assembly_candidate_count <=
                        shared_assembly_candidate_capacity,
                    "Visible assembly candidate queue capacity exceeded; "
                    "increase visible_cluster_capacity");
            frame_candidate_block_map.reserve(std::min<size_t>(
                shared_candidate_block_capacity,
                size_t((frame_assembly_candidate_count +
                    SHARED_CANDIDATE_BLOCK_SIZE - 1u) /
                    SHARED_CANDIDATE_BLOCK_SIZE) +
                    visible_chunks.size() + 1u));
            frame_candidate_block_bounds.reserve(
                frame_candidate_block_map.capacity());
            // Stable per-block cache keys let the bounded GPU transform
            // cache reuse visible blocks without uploading off-frustum ones.
            struct PlannedBlock {
                uint chunk, block, count, offset;
                const AssemblyInstance *source;
                float4 bounds;
            };
            std::vector<PlannedBlock> plan;
            plan.reserve(frame_candidate_block_map.capacity());
            for (const auto &v : visible_chunks) {
                const auto &chunk = scene.chunks[v.id];
                if (v.aggregate) {
                    plan.push_back({v.id, INVALID, 1u, INVALID, &chunk.aggregate_instance,
                        shared_chunk_aggregate_bounds[v.id]});
                } else {
                    for (uint i = v.block_begin; i < v.block_end; ++i) {
                        const uint block = visible_blocks[i];
                        const size_t first = size_t(block) * SHARED_CANDIDATE_BLOCK_SIZE;
                        const uint count = narrow(std::min<size_t>(SHARED_CANDIDATE_BLOCK_SIZE,
                            chunk.assemblies_view().size() - first));
                        plan.push_back({v.id, block, count, INVALID,
                            chunk.assemblies_view().data() + first,
                            candidate_bounds(v.id)[block]});
                    }
                }
            }
            auto block_key = [](const PlannedBlock &v) {
                return (uint64_t(v.chunk) << 32u) | uint64_t(v.block);
            };
            for (const auto &v : plan)
                assembly_candidate_cache.touch(block_key(v), v.count);
            auto reserve_candidate_layout = [&]() {
                frame_candidate_uploads.clear();
                uint previous_upload_chunk = INVALID;
                uint previous_upload_block = INVALID;
                for (auto &v : plan) {
                    const auto [offset, upload] = assembly_candidate_cache.reserve(block_key(v), v.count);
                    if (offset == INVALID) return false;
                    v.offset = offset;
                    if (!upload) continue;
                    // Keep block-granular cache identities but merge adjacent
                    // transfers within the same source array and GPU range.
                    if (!frame_candidate_uploads.empty() &&
                        previous_upload_chunk == v.chunk &&
                        previous_upload_block != INVALID && v.block != INVALID &&
                        previous_upload_block + 1u == v.block) {
                        auto &last = frame_candidate_uploads.back();
                        if (last.record_offset + last.record_count == offset &&
                            last.source + last.record_count == v.source) {
                            last.record_count += v.count;
                            previous_upload_block = v.block;
                            continue;
                        }
                    }
                    frame_candidate_uploads.push_back({offset, v.count, v.source});
                    previous_upload_chunk = v.chunk;
                    previous_upload_block = v.block;
                }
                return true;
            };
            if (!reserve_candidate_layout()) {
                assembly_candidate_cache.reset_layout();
                require(reserve_candidate_layout(),
                    "Candidate cache repack failed despite a bounded visible set");
            }
            for (const auto &v : plan) {
                require(v.offset != INVALID && v.count <= shared_assembly_candidate_capacity - v.offset,
                    "Invalid candidate block cache layout");
                frame_candidate_block_map.push_back(u2(v.offset, v.count));
                frame_candidate_block_bounds.push_back(v.bounds);
            }
            for (const auto &visible_chunk : visible_chunks) {
                const auto &chunk = scene.chunks[visible_chunk.id];
                ++visible_chunk_count;
                if (!visible_chunk.aggregate) {
                    for (const auto &instance : chunk.instances_view()) {
                        if (!sphere_in_frustum_cpu(camera_frustum,
                                transformed_instance_sphere(
                                    scene.assets[instance.mesh], instance)))
                            continue;
                        require(frame_output_instance_count <
                                    shared_instance_capacity_value,
                                "Visible instance capacity exceeded; increase "
                                "visible_cluster_capacity or reduce streaming_radius");
                        uint base_transform = narrow(
                            frame_shared_scales.size());
                        frame_shared_transforms.resize(
                            size_t(base_transform + 1u) * 3u);
                        std::memcpy(
                            frame_shared_transforms.data() +
                                size_t(base_transform) * 3u,
                            instance.transform.data(),
                            sizeof(instance.transform));
                        frame_shared_scales.push_back(instance.scale);
                        append_visible_instance(instance.mesh, base_transform,
                            INVALID, instance.cone_valid);
                    }
                }
            }
            require(frame_candidate_block_map.size() <=
                        shared_candidate_block_capacity,
                    "Visible assembly candidate block map capacity exceeded");
#if NANITE_DEBUG_TIMING
            if (timings)
                timings->cpu_instance_lod_ms =
                    debug_elapsed_ms(instance_lod_begin);
#endif
        }
#if NANITE_DEBUG_TIMING
        if (timings) {
            timings->visible_chunks = visible_chunk_count;
            timings->visible_direct_instances = narrow(
                frame_shared_instances.size());
            timings->visible_chunk_assembly_candidates =
                visible_assembly_candidate_count;
            timings->gpu_assembly_candidates =
                frame_assembly_candidate_count;
            timings->candidate_blocks = narrow(
                frame_candidate_block_map.size());
            timings->assembly_candidates_skipped =
                visible_assembly_candidate_count > frame_assembly_candidate_count
                    ? visible_assembly_candidate_count -
                          frame_assembly_candidate_count
                    : 0u;
            timings->visible_root_work_bound = visible_root_work_bound;
            timings->aggregate_chunks_selected = aggregate_chunk_count;
            timings->aggregate_proxy_candidates =
                aggregate_proxy_candidates;
            timings->aggregate_proxy_rejected = aggregate_proxy_rejected;
            std::copy_n(aggregate_proxy_error_bins, 8u,
                        timings->aggregate_proxy_error_bins);
            timings->capacity_fallback_chunks = capacity_fallback_chunks;
            timings->capacity_fallback_error_pixels_max =
                capacity_fallback_error_pixels_max;
            timings->capacity_overflow_predicted =
                uint32_t(capacity_overflow_predicted);
        }
        const auto command_build_begin = debug_clock::now();
#endif
        CommandList commands;

        const uint direct_instance_count = narrow(
            frame_shared_instances.size());
        if (shared) {
            if (direct_instance_count) {
                commands << shared_instances.view(0u, direct_instance_count)
                    .copy_from(frame_shared_instances.data());
                commands << shared_instance_parts.view(
                    0u, direct_instance_count)
                    .copy_from(frame_shared_parts.data());
                commands << shared_instance_lod_bias.view(
                    0u, direct_instance_count)
                    .copy_from(frame_shared_lod_bias.data());
                commands << vis.colors.view(0u, direct_instance_count)
                    .copy_from(frame_shared_colors.data());
                commands << vis.transforms.view(
                    0u, frame_shared_transforms.size())
                    .copy_from(frame_shared_transforms.data());
                commands << shared_instance_scales.view(
                    0u, direct_instance_count)
                    .copy_from(frame_shared_scales.data());
                commands << shared_base_transforms.view(0u,
                    frame_shared_transforms.size())
                    .copy_from(frame_shared_transforms.data());
                commands << shared_base_scales.view(0u,
                    frame_shared_scales.size())
                    .copy_from(frame_shared_scales.data());
            }
        }
        commands << depth_attachment.clear(1.f);
        uint64_t clear_work = std::max({
            uint64_t(pixels), uint64_t{38u},
            uint64_t(shared_max_levels) * 2u});
        if (reset_request_epochs)
            clear_work = std::max(clear_work, uint64_t(np));
        for (uint64_t first = 0u; first < clear_work;
             first += max_dispatch_work) {
            uint count = static_cast<uint>(std::min<uint64_t>(
                max_dispatch_work, clear_work - first));
            commands << clear(static_cast<uint>(first), reset_request_epochs,
                              direct_instance_count,
                              narrow(frame_group_state_count)).dispatch(count);
        }

        if (shared) {
            for (const auto &upload : frame_candidate_uploads) {
                commands << shared_assembly_candidate_words.view(
                    size_t(upload.record_offset) * 14u,
                    size_t(upload.record_count) * 14u)
                    .copy_from(reinterpret_cast<const uint *>(upload.source));
            }
            if (!frame_candidate_block_map.empty()) {
                commands << shared_candidate_block_map.view(
                    0u, frame_candidate_block_map.size())
                    .copy_from(frame_candidate_block_map.data());
                require(frame_candidate_block_bounds.size() ==
                            frame_candidate_block_map.size(),
                        "Shared candidate block bounds are inconsistent");
                commands << shared_candidate_block_bounds.view(
                    0u, frame_candidate_block_bounds.size())
                    .copy_from(frame_candidate_block_bounds.data());
                const uint candidate_block_count = narrow(
                    frame_candidate_block_map.size());
                commands << cull_shared_candidate_blocks(
                    0u, candidate_block_count, eye, fwd, right, up,
                    streaming_radius, early_hzb_valid, previous_eye,
                    previous_fwd, previous_right, previous_up)
                    .dispatch(candidate_block_count);
                commands << build_shared_candidate_args(
                    shared_candidate_indirect).dispatch(1u);
                commands << cull_shared_assembly_candidates(
                    0u, eye, fwd, right, up, streaming_radius,
                    direct_instance_count, lod_pixels, early_hzb_valid, previous_eye,
                    previous_fwd, previous_right, previous_up)
                    .dispatch(shared_candidate_indirect, 0u, 1u);
            }
            commands << build_shared_assembly_args(
                shared_root_indirect).dispatch(1u);
            commands << expand_shared_assembly_instances(
                0u, eye, fwd, right, up, streaming_radius, lod_pixels)
                .dispatch(shared_root_indirect, 0u, 1u);
            commands << build_shared_state_clear_args(
                shared_cluster_indirect).dispatch(1u);
            commands << clear_shared_state(0u)
                .dispatch(shared_cluster_indirect, 0u, 1u);
            commands << build_shared_seed_args(shared_selection_indirect).dispatch(1u);
            commands << reserve_shared_root_cut().dispatch(shared_selection_indirect, 0u, 1u);
            // The child queue has two parity buffers. Seeding roots from
            // all depths before traversal lets unrelated depths overwrite
            // the same parity buffer. Process roots at their own depth.
            for (uint depth = shared_max_levels; depth > 0u; --depth) {
                const uint level = depth - 1u;
                commands << reset_shared_root_work().dispatch(1u);
                commands << build_shared_seed_args(
                    shared_selection_indirect).dispatch(1u);
                commands << seed_shared_root_work(level)
                    .dispatch(shared_selection_indirect, 0u, 1u);
                commands << build_shared_root_args(shared_root_indirect).dispatch(1u);
                commands << select_shared_groups(
                    0u, level, 0u, 2u, eye, fwd, right, up, lod_pixels,
                    request_epoch
                ).dispatch(shared_root_indirect, 0u, 1u);
                // Queue entries are child groups emitted only by active,
                // visible parents. The queue dispatch is indirect because its
                // actual size is known only after GPU traversal.
                commands << build_shared_group_queue_args(
                    shared_selection_indirect, level).dispatch(1u);
                commands << select_shared_groups(
                    0u, level, 0u, 1u,
                    eye, fwd, right, up, lod_pixels, request_epoch
                ).dispatch(shared_selection_indirect, 0u, 1u);
            }
            // Every active visible group, including roots and refined groups,
            // was appended to one compact cut queue during traversal.
            commands << build_shared_cluster_args(shared_cluster_indirect)
                .dispatch(1u);
            commands << select_shared_group_clusters(
                0u, eye, fwd, right, up
            ).dispatch(shared_cluster_indirect, 0u, 1u);
        } else {
            for (auto range : node_ranges)
            {
                if (range.count)
                    commands << traverse(
                        range.offset, eye, fwd, right, up
                    ).dispatch(range.count);
            }

            for (auto it = group_ranges.rbegin();
                 it != group_ranges.rend(); ++it)
            {
                if (it->count)
                    commands << select_groups(
                        it->offset, eye, up, lod_pixels, request_epoch
                    ).dispatch(it->count);
            }

            commands << select_clusters(
                eye, fwd, right, up
            ).dispatch(nc);
        }

        commands << compact_page_requests(pages.request_queue_capacity)
            .dispatch(pages.request_queue_capacity);
        commands << args(indirect, 0u).dispatch(1u);
        commands << clear_raster_buckets().dispatch(
            RASTER_TRIANGLE_BUCKET_COUNT);
        commands << hzb_cull(
            history_valid && !disable_occlusion, previous_eye, previous_fwd,
            previous_right, previous_up
        ).dispatch(indirect, 0u, 1u);
        commands << build_raster_bucket_offsets().dispatch(1u);
        commands << build_raster_scatter_args(indirect, 1u).dispatch(1u);
        commands << scatter_raster_buckets(0u).dispatch(indirect, 0u, 1u);
        commands << build_raster_draw_args().dispatch(
            RASTER_TRIANGLE_BUCKET_COUNT);
        if (raster_unbucketed) {
            commands << make_hardware_draw(raster_bucket_clusters,
                RASTER_TRIANGLE_BUCKET_COUNT - 1u, camera);
        } else if (raster_indirect_base_instance) {
            commands << make_hardware_draw(
                raster_bucket_clusters, 0u, camera);
        } else {
            for (uint bucket = 0u; bucket < RASTER_TRIANGLE_BUCKET_COUNT; ++bucket)
                commands << make_hardware_draw(
                    raster_bucket_clusters, bucket, camera);
        }
        commands << hzb_base().dispatch(pixels);
        for (uint i = 1; i < mip_count; ++i)
        {
            commands << hzb_reduce(i).dispatch(
                mip_cpu[i].y, mip_cpu[i].z
            );
        }

        commands << args(indirect, 0u).dispatch(1u);
        commands << clear_raster_buckets().dispatch(
            RASTER_TRIANGLE_BUCKET_COUNT);
        commands << hzb_recovery(
            eye, fwd, right, up
        ).dispatch(indirect, 0u, 1u);
        commands << build_raster_bucket_offsets().dispatch(1u);
        commands << build_raster_scatter_args(indirect, 2u).dispatch(1u);
        commands << scatter_raster_buckets(1u).dispatch(indirect, 0u, 1u);
        commands << build_raster_draw_args().dispatch(
            RASTER_TRIANGLE_BUCKET_COUNT);
        if (raster_unbucketed) {
            commands << make_hardware_draw(raster_bucket_clusters,
                RASTER_TRIANGLE_BUCKET_COUNT - 1u, camera);
        } else if (raster_indirect_base_instance) {
            commands << make_hardware_draw(
                raster_bucket_clusters, 0u, camera);
        } else {
            for (uint bucket = 0u; bucket < RASTER_TRIANGLE_BUCKET_COUNT; ++bucket)
                commands << make_hardware_draw(
                    raster_bucket_clusters, bucket, camera);
        }
        commands << copy_visibility_ids(0u).dispatch(pixels);
        commands << hzb_base().dispatch(pixels);
        for (uint i = 1; i < mip_count; ++i) {
            commands << hzb_reduce(i).dispatch(mip_cpu[i].y, mip_cpu[i].z);
        }
        commands << hzb_previous.copy_from(hzb_current.view());
#if NANITE_DEBUG_TIMING
        if (append_indexed_benchmark)
            append_indexed_benchmark(commands, camera);
#endif

#if NANITE_DEBUG_TIMING
        if (timings)
            timings->cpu_command_build_ms = debug_elapsed_ms(command_build_begin);
        const auto stream_submit_begin = debug_clock::now();
#endif
#if NANITE_DEBUG_TIMING
        const auto command_commit_begin = debug_clock::now();
#endif
        auto committed_commands = commands.commit();
#if NANITE_DEBUG_TIMING
        if (timings)
            timings->cpu_command_commit_ms =
                debug_elapsed_ms(command_commit_begin);
        const auto stream_enqueue_begin = debug_clock::now();
#endif
        stream << std::move(committed_commands);
        previous_camera = camera;
        previous_lod_pixels = lod_pixels;
        previous_streaming_radius = streaming_radius;
        previous_residency_revision = pages.revision;
        history_valid = true;
#if NANITE_DEBUG_TIMING
        if (timings) {
            timings->cpu_stream_enqueue_ms =
                debug_elapsed_ms(stream_enqueue_begin);
            timings->cpu_stream_submit_ms = debug_elapsed_ms(stream_submit_begin);
        }
#endif
    };
}

static thread_local char error[512] = {};

template<typename T, typename F>
static T checked(T failure, F &&fn) noexcept
{
    error[0] = '\0';
    try { return fn(); }
    catch (const std::exception &e) {
        std::snprintf(error, sizeof(error), "%s", e.what());
    }
    catch (...) {
        std::snprintf(error, sizeof(error), "Unknown Nanite error");
    }
    return failure;
}

static void require(bool condition, const char *message)
{
    if (!condition) throw std::runtime_error(message);
}

} // namespace nanite_detail

struct nanite_scene {
    std::shared_ptr<nanite_detail::Scene> data = std::make_shared<nanite_detail::Scene>();
    bool sealed = false;
    bool failed = false;
    bool prepared = false;
};

struct nanite_generation {
    std::shared_ptr<nanite_detail::Scene> scene;
    luisa::compute::Stream &stream;
    nanite_config config;
    nanite_detail::Residency pages;
    nanite_detail::Visibility vis;
#if NANITE_DEBUG_TIMING
    nanite_debug_timings debug_timings{};
    uint32_t indexed_reference_draws{};
    uint64_t indexed_reference_triangles{};
#endif
    std::function<void(const nanite_camera &, float, float, uint32_t, float)> dispatch;
    bool rendered = false;
    bool basic_metadata_superseded=false;
    float effective_streaming_radius{};
    uint32_t radius_recovery_frames{};
    bool capacity_view_valid = false;
    nanite_camera capacity_camera{};
    float capacity_lod{};
    float capacity_world_lod_scale = 1.f;
    uint32_t capacity_chunk_radius{};
    bool capacity_radius_fallback = true;
    bool near_cell_valid = false;
    double near_x{}, near_y{}, near_z{};

    nanite_generation(std::shared_ptr<nanite_detail::Scene> s,
                    luisa::compute::Device &gpu, luisa::compute::Stream &st,
                    luisa::compute::Stream &upload_stream, nanite_config c, bool shared,
                    const nanite_generation *previous=nullptr)
        : scene(std::move(s)), stream(st), config(c),
          pages(*scene, gpu, st, upload_stream, c.page_pool_mib,previous?&previous->pages:nullptr),
          vis(*scene, gpu, upload_stream, c.width * c.height,
              shared ? c.visible_cluster_capacity : 0u,
              shared ? std::min(
                  nanite_detail::shared_instance_count(*scene),
                  c.visible_cluster_capacity) : 0u,previous?&previous->vis:nullptr,c.width,c.height),
          dispatch(scene->basic_flat ?
              nanite_detail::setup_basic(*scene, gpu, upload_stream, st, c, pages, vis) :
              std::function<void(const nanite_camera &, float, float, uint32_t, float)>(
                  nanite_detail::setup(*scene, gpu, upload_stream, st, c, pages, vis
#if NANITE_DEBUG_TIMING
                      , &debug_timings
#endif
                  )))
    {
        effective_streaming_radius = c.streaming_radius;
#if NANITE_DEBUG_TIMING
        if (nanite_detail::indexed_benchmark_requested()) {
            auto account_instance = [&](uint32_t mesh) {
                if (mesh >= scene->assets.size()) return;
                ++indexed_reference_draws;
                indexed_reference_triangles +=
                    scene->assets[mesh].benchmark_indices.size() / 3u;
            };
            if (shared) {
                for (const auto &chunk : scene->chunks)
                    for (const auto &instance : chunk.instances_view())
                        account_instance(instance.mesh);
            } else {
                for (const auto &instance : scene->benchmark_instances)
                    account_instance(instance.mesh);
            }
        }
#endif
    }
};

// Keep the public handle stable while the address-sensitive generation
// remains at a fixed heap address through asynchronous GPU retirement.
struct nanite_renderer {
    std::unique_ptr<nanite_generation> generation;
};

extern "C" {

const char *nanite_error(void) { return nanite_detail::error; }

nanite_config nanite_default_config(void)
{
    // A hard spherical cutoff removes distant terrain and foliage even
    // when their coarse LOD is visible. Default to the full view frustum.
    return {1280u, 720u, 64u, 1.f, 1'048'576u, 0.f, 0.f, 0u};
}

nanite_scene *nanite_scene_create(void)
{
    return nanite_detail::checked<nanite_scene *>(nullptr, [] { return new nanite_scene; });
}

void nanite_scene_destroy(nanite_scene *scene) { delete scene; }

uint32_t nanite_add_mesh(nanite_scene *scene, const nanite_mesh *mesh)
{
    using namespace nanite_detail;
    return checked<uint32_t>(INVALID, [&] {
        require(scene && mesh && !scene->sealed && !scene->failed, "Invalid or frozen scene");
        try {
            uint id = narrow(scene->data->assets.size());
            Asset asset = cluster(*mesh, *scene->data);
#if NANITE_DEBUG_TIMING
            if (FILE *stats = debug_mesh_stats_file()) {
                size_t root_groups = 0u;
                size_t root_triangles = 0u;
                size_t terminal_groups = 0u;
                size_t root_terminal_groups = 0u;
                float max_finite_group_error = 0.f;
                float max_group_error = 0.f;
                for (uint group = 0u; group < asset.groups.size(); ++group) {
                    const float error = asset.groups[group].simplified.error;
                    const bool root = asset.parents[group].empty();
                    const bool terminal = error == FLT_MAX;
                    if (terminal) {
                        ++terminal_groups;
                        if (root) ++root_terminal_groups;
                    } else if (std::isfinite(error)) {
                        max_finite_group_error = std::max(
                            max_finite_group_error, error);
                    }
                    if (std::isfinite(error))
                        max_group_error = std::max(max_group_error, error);
                    if (!root) continue;
                    ++root_groups;
                    for (const auto &cluster : asset.clusters)
                        if (cluster.page == group)
                            root_triangles += cluster.triangles;
                }
                const size_t source_triangles = mesh->indices
                    ? mesh->index_count / 3u : mesh->vertex_count / 3u;
                std::fprintf(stats,
                    "%u,%zu,%zu,%zu,%zu,%zu,%u,%zu,%zu,%zu,%zu,%.9g,%.9g\n",
                    id, mesh->vertex_count, source_triangles,
                    asset.clusters.size(), asset.groups.size(),
                    asset.groups.size(), asset.levels, root_groups,
                    root_triangles, terminal_groups, root_terminal_groups,
                    max_finite_group_error, max_group_error);
                std::fflush(stats);
            }
#endif
            scene->data->assets.push_back(std::move(asset));
            scene->data->shared_mesh_usage.push_back(0u);
            return id;
        } catch (...) {
            scene->failed = true;
            throw;
        }
    });
}

uint32_t nanite_copy_mesh(nanite_scene *destination, const nanite_scene *source,
                         uint32_t mesh_id, const nanite_mesh *metadata)
{
    using namespace nanite_detail;
    return checked<uint32_t>(INVALID, [&] {
        require(destination && source && metadata && destination != source &&
                !destination->sealed && !destination->failed && source->prepared &&
                !source->failed && mesh_id < source->data->assets.size(),
                "Invalid compiled mesh reuse");
        try {
            auto &dst = *destination->data;
            const auto &src = *source->data;
            Asset asset = src.assets[mesh_id];
            const size_t page_count = asset.groups.size();
            require(asset.page_base <= src.pages.size() &&
                    page_count <= src.pages.size() - asset.page_base,
                    "Compiled mesh page range is invalid");
            require(asset.double_sided == (metadata->double_sided != 0u),
                    "Compiled mesh sidedness mismatch");
            const uint new_base = narrow(dst.pages.size());
            require(!src.archive_backing, "Mapped archive scenes cannot be copied into mutable regional scenes");
            dst.pages.insert(dst.pages.end(), src.pages.begin() + asset.page_base,
                             src.pages.begin() + asset.page_base + page_count);
            asset.page_base = new_base;
            asset.material = metadata->material_id;
            asset.color = f4(metadata->base_color[0], metadata->base_color[1],
                             metadata->base_color[2], metadata->base_color[3]);
            dst.source_triangles += (metadata->indices ? metadata->index_count :
                                     metadata->vertex_count) / 3u;
            for (const auto &cluster : asset.clusters)
                dst.stored_triangles += cluster.triangles;
            const uint id = narrow(dst.assets.size());
            dst.assets.push_back(std::move(asset));
            dst.shared_mesh_usage.push_back(0u);
            return id;
        } catch (...) {
            destination->failed = true;
            throw;
        }
    });
}

uint32_t nanite_copy_assembly(nanite_scene *destination, const nanite_scene *source,
                              uint32_t assembly_id, const uint32_t *mesh_remap,
                              size_t mesh_remap_count)
{
    using namespace nanite_detail;
    return checked<uint32_t>(INVALID, [&] {
        require(destination && source && destination != source && mesh_remap &&
            !destination->sealed && !destination->failed && source->prepared &&
            !source->failed && assembly_id < source->data->assemblies.size(),
            "Invalid compiled assembly reuse");
        try {
            auto &dst = *destination->data;
            Assembly assembly = source->data->assemblies[assembly_id];
            auto remap = [&](auto &parts) {
                for (auto &part : parts) {
                    require(part.mesh < mesh_remap_count &&
                        mesh_remap[part.mesh] < dst.assets.size(),
                        "Compiled assembly mesh mapping is invalid");
                    part.mesh = mesh_remap[part.mesh];
                    part.gpu_index = narrow(dst.shared_assembly_part_count++);
                    dst.shared_mesh_usage[part.mesh] = 1u;
                }
            };
            remap(assembly.parts);
            remap(assembly.proxy_parts);
            const uint id = narrow(dst.assemblies.size());
            dst.assemblies.push_back(std::move(assembly));
            return id;
        } catch (...) {
            destination->failed = true;
            throw;
        }
    });
}

uint32_t nanite_add_assembly(
    nanite_scene *scene, const nanite_assembly_part *parts,
    size_t part_count)
{
    using namespace nanite_detail;
    return checked<uint32_t>(INVALID, [&] {
        require(scene && !scene->sealed && !scene->failed,
                "Invalid or frozen scene");
        require(parts && part_count > 0u,
                "Nanite assembly requires at least one mesh part");
        try {
            Assembly assembly;
            assembly.parts.reserve(part_count);
            uint64_t assembly_group_state_count = 0u;
            float3 lo = luisa::make_float3(
                std::numeric_limits<float>::max());
            float3 hi = luisa::make_float3(
                -std::numeric_limits<float>::max());
            for (size_t i = 0u; i < part_count; ++i) {
                require(parts[i].mesh_id < scene->data->assets.size(),
                        "Nanite assembly references an invalid mesh");
                AssemblyPart part{};
                part.mesh = parts[i].mesh_id;
                part.gpu_index = narrow(
                    scene->data->shared_assembly_part_count++);
                std::copy_n(parts[i].transform, part.transform.size(),
                            part.transform.begin());
                for (float value : part.transform)
                    require(std::isfinite(value),
                            "Nanite assembly has a nonfinite part transform");
                const auto &asset = scene->data->assets[part.mesh];
                assembly_group_state_count += asset.groups.size();
                require(assembly_group_state_count <=
                            std::numeric_limits<uint>::max(),
                        "Assembly hierarchy state count exceeds GPU indexing");
                transform_box(asset.bounds_center, asset.bounds_extent,
                    part.transform, part.bounds_center, part.bounds_extent);
                float3 part_lo = part.bounds_center - part.bounds_extent;
                float3 part_hi = part.bounds_center + part.bounds_extent;
                float part_matrix[16];
                row_transform_to_column_major(part.transform, part_matrix);
                part.cone_valid = uint(
                    transform_supports_cone_culling(part_matrix));
                lo = luisa::make_float3(
                    std::min(lo.x, part_lo.x),
                    std::min(lo.y, part_lo.y),
                    std::min(lo.z, part_lo.z));
                hi = luisa::make_float3(
                    std::max(hi.x, part_hi.x),
                    std::max(hi.y, part_hi.y),
                    std::max(hi.z, part_hi.z));
                assembly.parts.push_back(part);
            }
            assembly.bounds_center = (lo + hi) * .5f;
            assembly.bounds_extent = (hi - lo) * .5f;
            assembly.group_state_count = static_cast<uint>(
                assembly_group_state_count);
            // Baseline: assemblies contain only authored mesh parts.
#if NANITE_DEBUG_TIMING
            if (FILE *stats = debug_assembly_stats_file()) {
                uint64_t source_root_triangles = 0u;
                uint64_t proxy_root_triangles = 0u;
                uint64_t proxy_groups = 0u;
                for (const auto &part : assembly.parts)
                    source_root_triangles +=
                        scene->data->assets[part.mesh].root_indices.size() / 3u;
                for (const auto &part : assembly.proxy_parts) {
                    const auto &asset = scene->data->assets[part.mesh];
                    proxy_root_triangles += asset.root_indices.size() / 3u;
                    proxy_groups += asset.groups.size();
                }
                std::fprintf(stats, "%zu,%zu,%zu,%llu,%llu,%.9g,%llu\n",
                    scene->data->assemblies.size(), assembly.parts.size(),
                    assembly.proxy_parts.size(),
                    static_cast<unsigned long long>(source_root_triangles),
                    static_cast<unsigned long long>(proxy_root_triangles),
                    assembly.proxy_source_error,
                    static_cast<unsigned long long>(proxy_groups));
                std::fflush(stats);
            }
#endif
            uint id = narrow(scene->data->assemblies.size());
            for (const auto &part : assembly.parts)
                scene->data->shared_mesh_usage[part.mesh] = 1u;
            for (const auto &part : assembly.proxy_parts)
                scene->data->shared_mesh_usage[part.mesh] = 1u;
            scene->data->assemblies.push_back(std::move(assembly));
            return id;
        } catch (...) {
            scene->failed = true;
            throw;
        }
    });
}

int nanite_add_instance(nanite_scene *scene, uint32_t mesh_id, const float transform[16])
{
    using namespace nanite_detail;
    return checked<int>(0, [&] {
        require(scene && transform && !scene->sealed && !scene->failed, "Invalid or frozen scene");
        try {
            require(mesh_id < scene->data->assets.size(), "Invalid mesh ID");
            for (int i = 0; i < 16; ++i)
                require(std::isfinite(transform[i]), "Nonfinite transform");
            require(transform[3] == 0.f && transform[7] == 0.f &&
                    transform[11] == 0.f && transform[15] == 1.f, "Expected affine transform");
            size_t transform_count = scene->data->transforms.size();
            instance(*scene->data, scene->data->assets[mesh_id], transform);
#if NANITE_DEBUG_TIMING
            if (indexed_benchmark_requested() &&
                scene->data->transforms.size() != transform_count) {
                scene->data->benchmark_instances.push_back({
                    mesh_id, narrow(transform_count / 3u)});
            }
#endif
            require(scene->data->clusters.size() < size_t(INVALID) / LANES, "Visibility ID capacity exceeded");
            return 1;
        } catch (...) {
            scene->failed = true;
            throw;
        }
    });
}

uint32_t nanite_add_chunk(nanite_scene *scene)
{
    using namespace nanite_detail;
    return checked<uint32_t>(INVALID, [&] {
        require(scene && !scene->sealed && !scene->failed,
                "Invalid or frozen scene");
        try {
            uint id = narrow(scene->data->chunks.size());
            scene->data->chunks.emplace_back();
            return id;
        } catch (...) {
            scene->failed = true;
            throw;
        }
    });
}

int nanite_add_chunk_instance(
    nanite_scene *scene, uint32_t chunk_id, uint32_t mesh_id,
    const float transform[16])
{
    using namespace nanite_detail;
    return checked<int>(0, [&] {
        require(scene && transform && !scene->sealed && !scene->failed,
                "Invalid or frozen scene");
        try {
            insert_chunk_instance(*scene->data, chunk_id, mesh_id, transform);
            return 1;
        } catch (...) {
            scene->failed = true;
            throw;
        }
    });
}

int nanite_add_spatial_instance(
    nanite_scene *scene, uint32_t mesh_id, const float transform[16],
    float chunk_size)
{
    using namespace nanite_detail;
    return checked<int>(0, [&] {
        require(scene && transform && !scene->sealed && !scene->failed,
                "Invalid or frozen scene");
        try {
            require(mesh_id < scene->data->assets.size(), "Invalid mesh ID");
            uint chunk_id = spatial_chunk_for(*scene->data, transform, chunk_size);
            insert_chunk_instance(*scene->data, chunk_id, mesh_id, transform);
            return 1;
        } catch (...) {
            scene->failed = true;
            throw;
        }
    });
}

int nanite_add_spatial_assembly_instance(
    nanite_scene *scene, uint32_t assembly_id, const float transform[16],
    float chunk_size)
{
    using namespace nanite_detail;
    return checked<int>(0, [&] {
        require(scene && transform && !scene->sealed && !scene->failed,
                "Invalid or frozen scene");
        try {
            require(assembly_id < scene->data->assemblies.size(),
                    "Invalid assembly ID");
            uint chunk_id = spatial_chunk_for(
                *scene->data, transform, chunk_size);
            insert_chunk_assembly_instance(
                *scene->data, chunk_id, assembly_id, transform);
            return 1;
        } catch (...) {
            scene->failed = true;
            throw;
        }
    });
}

int nanite_get_chunk_info(
    const nanite_scene *scene, uint32_t chunk_id, nanite_chunk_info *info)
{
    using namespace nanite_detail;
    return checked<int>(0, [&] {
        require(scene && info && !scene->failed, "Invalid scene or chunk info");
        require(chunk_id < scene->data->chunks.size(), "Invalid chunk ID");

        const auto &chunk = scene->data->chunks[chunk_id];
        const float3 lo = chunk.has_bounds
            ? chunk.lo : luisa::make_float3(0.f);
        const float3 hi = chunk.has_bounds
            ? chunk.hi : luisa::make_float3(0.f);
        size_t instance_count = chunk.instances_view().size();
        for (const auto &instance : chunk.assemblies_view()) {
            const auto &assembly = scene->data->assemblies[instance.assembly];
            const auto part_count = std::max(
                assembly.parts.size(), assembly.proxy_parts.size());
            require(part_count <=
                        std::numeric_limits<size_t>::max() - instance_count,
                    "Chunk instance count overflow");
            instance_count += part_count;
        }
        *info = {
            instance_count,
            {lo.x, lo.y, lo.z},
            {hi.x, hi.y, hi.z}
        };
        return 1;
    });
}

int nanite_get_scene_info(const nanite_scene *scene, nanite_scene_info *info)
{
    using namespace nanite_detail;
    return checked<int>(0, [&] {
        require(scene && info && !scene->failed, "Invalid scene");
        const auto &s = *scene->data;

        size_t clusters = s.clusters.size();
        size_t groups = s.groups.size();
        size_t nodes = s.nodes.size();
        for (size_t i = 0; i < s.shared_mesh_usage.size(); ++i) {
            if (!s.shared_mesh_usage[i]) continue;
            clusters += s.assets[i].clusters.size();
            groups += s.assets[i].groups.size();
            nodes += s.assets[i].nodes.size();
        }

        *info = {clusters, groups, nodes, s.pages.size(),
                 s.source_triangles, s.stored_triangles,
                 {s.lo.x, s.lo.y, s.lo.z}, {s.hi.x, s.hi.y, s.hi.z}, 0u, 0u};
        for (size_t i = 0; i < s.assets.size(); ++i) {
            if (!s.shared_mesh_usage[i] || !s.assets[i].voxel_proxy) continue;
            ++info->voxel_proxy_meshes;
            for (const auto &cluster : s.assets[i].clusters)
                info->voxel_proxy_triangles += cluster.triangles;
        }
        return 1;
    });
}

int nanite_prepare_scene(nanite_scene *scene)
{
    using namespace nanite_detail;
    return checked<int>(0, [&] {
        require(scene && !scene->failed, "Invalid Nanite scene");
        if (scene->prepared) return 1;
        require(!scene->sealed, "Scene already frozen");
        try {
            if (has_shared_instances(*scene->data)) {
                sort_chunk_assembly_instances_spatially(*scene->data);
                // No HLOD, aggregate proxies or voxel substitutes in the baseline.
            }
            scene->prepared = true;
            scene->sealed = true;
            return 1;
        } catch (...) {
            scene->failed = true;
            throw;
        }
    });
}

nanite_renderer *nanite_create(nanite_scene *scene, void *device, void *stream,
                               const nanite_config *config)
{
    return nanite_create_with_upload_stream(scene, device, stream, stream, config);
}

nanite_renderer *nanite_create_with_upload_stream(nanite_scene *scene, void *device,
    void *stream, void *upload_stream, const nanite_config *config)
{
    return nanite_create_reusing(scene,device,stream,upload_stream,config,nullptr);
}

nanite_renderer *nanite_create_reusing(nanite_scene *scene, void *device,
    void *stream, void *upload_stream, const nanite_config *config,const nanite_renderer *previous)
{
    using namespace nanite_detail;
    return checked<nanite_renderer *>(nullptr, [&] {
        require(scene && !scene->failed && device && stream && upload_stream, "Invalid Nanite initialization");
        bool shared = has_shared_instances(*scene->data);
        require(shared || !scene->data->clusters.empty(), "Empty scene");
        require(!shared || scene->data->clusters.empty(),
                "Cannot mix flattened instances with shared chunk instances");
        nanite_config c = config ? *config : nanite_default_config();
        if (!c.visible_cluster_capacity)
            c.visible_cluster_capacity = 1'048'576u;
        require(c.width && c.height && c.width <= 16384u && c.height <= 16384u,
                "Invalid render extent");
        require(c.page_pool_mib && c.page_pool_mib <= 4096u, "Invalid page pool size");
        require(std::isfinite(c.lod_pixels) && c.lod_pixels > 0.f, "Invalid LOD threshold");
        require(c.visible_cluster_capacity <= 4'194'240u,
                "Visible cluster capacity exceeds the supported limit");
        require(std::isfinite(c.streaming_radius) && c.streaming_radius >= 0.f,
                "Invalid streaming radius");
        require(std::isfinite(c.world_chunk_size) && c.world_chunk_size >= 0.f,
                "Invalid world chunk size");
        if (!nanite_prepare_scene(scene))
            throw std::runtime_error(nanite_error());
        size_t root_pool_mib = required_root_pool_mib(*scene->data);
        const bool packed_basic=scene->data->basic_flat&&scene->data->basic_virtual_pages&&env_enabled("NANITE_BASIC_PACKED_GEOMETRY");
        if (scene->data->basic_flat&&!packed_basic) {
            require(root_pool_mib <= c.page_pool_mib,
                    "Full-detail chunk geometry exceeds configured memory budget");
            // Keep stable shared slots across adjacent snapshots. The budget
            // is the persistent pool capacity, not a per-window allocation.
        }
        if (!packed_basic&&root_pool_mib > 4096u)
            throw std::runtime_error(
                "Root geometry requires " + std::to_string(root_pool_mib) +
                " MiB; the maximum supported page pool is 4096 MiB");
        // Pinned root geometry must not consume the entire pool; retain
        // headroom for source detail even when roots exceed the base budget.
        const size_t headroom = !scene->data->basic_flat && c.world_chunk_size > 0.f ? std::min<size_t>(32u, c.page_pool_mib / 2u) : 0u;
        if(!packed_basic)c.page_pool_mib = std::max(c.page_pool_mib,
            static_cast<uint32_t>(std::min<size_t>(4096u, root_pool_mib + headroom)));
        if(previous&&!previous->generation)previous=nullptr;
        if(scene->data->basic_flat) {
            const uint64_t budget=basic_gpu_budget_bytes();
            if(budget) {
                const auto *old=previous&&previous->generation->scene->basic_flat?previous->generation.get():nullptr;
                const auto &s=*scene->data;
                const bool pool=old&&old->config.page_pool_mib==c.page_pool_mib&&
                    ((!s.basic_virtual_pages&&bool(old->pages.basic_lease))||
                    (packed_basic&&env_enabled("NANITE_BASIC_SHARED_VIRTUAL_POOL")&&bool(old->pages.virtual_lease)));
                const bool frame=old&&old->vis.basic_frame&&old->config.width==c.width&&old->config.height==c.height&&
                    (env_enabled("NANITE_BASIC_SHARED_FRAME_TARGETS")||env_enabled("NANITE_BASIC_SHARED_VIRTUAL_POOL"));
                const bool instances=old&&old->vis.instance_lease&&env_enabled("NANITE_BASIC_PERSISTENT_INSTANCES");
                const bool visibility=old&&old->vis.metadata&&env_enabled("NANITE_BASIC_RETAIN_VISIBILITY_TABLES")&&
                    (env_enabled("NANITE_BASIC_RETAIN_METADATA")||env_enabled("NANITE_BASIC_INCREMENTAL_GPU_TABLES"));
                const uint64_t occupied=old?old->vis.inventory.total:0u;
                const uint64_t minimum=basic_gpu_minimum_new_bytes(s,c,pool,frame,instances,visibility);
                require(occupied<=budget&&minimum<=budget-occupied,
                    "Region cannot fit nominal GPU budget even with maximal sharing");
            }
        }
        auto r = std::make_unique<nanite_renderer>();
        r->generation = std::make_unique<nanite_generation>(scene->data,
            *static_cast<lcompute::Device *>(device),
            *static_cast<lcompute::Stream *>(stream),
            *static_cast<lcompute::Stream *>(upload_stream), c, shared,
            scene->data->basic_flat&&previous&&previous->generation->scene->basic_flat?previous->generation.get():nullptr);
        *static_cast<lcompute::Stream *>(upload_stream) << lcompute::synchronize();
        if(scene->data->basic_flat) {
            const uint64_t budget=basic_gpu_budget_bytes();
            if(budget) {
                const uint64_t transition=previous&&previous->generation->scene->basic_flat?
                    r->generation->vis.inventory.union_bytes(previous->generation->vis.inventory):r->generation->vis.inventory.total;
                require(transition<=budget,"Nominal GPU region transition exceeds NANITE_BASIC_GPU_BUDGET_MIB");
            }
        }
        if (scene->data->load_progress) scene->data->load_progress("GPU resources ready", 1u, 1u);
        // Retain cell identities so a following resident window can reuse
        // unchanged chunk aggregates without regenerating them.
        scene->sealed = true;
        return r.release();
    });
}

int nanite_migrate_residency(nanite_renderer *destination, const nanite_renderer *source,
                            const uint32_t *mesh_remap, size_t mesh_count)
{
    using namespace nanite_detail;
    return checked<int>(0, [&] {
        require(destination && destination->generation && source && source->generation && destination != source && mesh_remap &&
                &destination->generation->stream == &source->generation->stream, "Invalid residency migration");
        auto &dst = destination->generation->pages;
        const auto &src = source->generation->pages;
        require(mesh_count == source->generation->scene->assets.size(), "Invalid mesh remap size");
        std::vector<uint> page_remap(src.scene.pages.size(), INVALID);
        for (size_t mesh = 0; mesh < mesh_count; ++mesh) {
            if (mesh_remap[mesh] == INVALID) continue;
            const auto &old = source->generation->scene->assets[mesh];
            const auto &next = destination->generation->scene->assets.at(mesh_remap[mesh]);
            require(old.groups.size() == next.groups.size(), "Reused mesh hierarchy mismatch");
            for (size_t i = 0; i < old.groups.size(); ++i)
                page_remap[old.page_base + i] = next.page_base + uint(i);
        }
        auto residents = src.resident_pages;
        std::sort(residents.begin(), residents.end(), [&](uint a, uint b) {
            if (src.priority[a] != src.priority[b]) return src.priority[a] > src.priority[b];
            return src.scene.pages[a].depth > src.scene.pages[b].depth;
        });
        struct Copy { uint from, to, count; };
        std::vector<Copy> copies;
        copies.reserve(residents.size());
        for (uint old_page : residents) {
            const uint page = page_remap[old_page];
            if (page == INVALID || dst.offsets[page] != INVALID) continue;
            const auto &a = src.scene.pages[old_page];
            const auto &b = dst.scene.pages[page];
            // Validate actual bytes, not just asset IDs.
            if (a.count != b.count || a.bytes_size() != b.bytes_size() ||
                !std::equal(a.bytes_data(), a.bytes_data() + a.bytes_size(), b.bytes_data())) continue;
            const uint slot = dst.allocate(b.count);
            if (slot == INVALID) continue;
            dst.priority[page] = src.priority[old_page];
            dst.view_priority[page] = src.priority[old_page];
            if (dst.view_priority[page] != 0u) dst.last_view_requests.push_back(page);
            dst.mark_resident(page, slot);
            copies.push_back({src.offsets[old_page], slot, b.count});
        }
        if (copies.empty()) return 1;
        luisa::compute::CommandList commands;
        commands.reserve(copies.size() + 1u, 0u);
        for (const auto &copy : copies) {
            const size_t words = size_t(copy.count) * WORDS_PER_CLUSTER;
            commands << dst.pool.view(size_t(copy.to) * WORDS_PER_CLUSTER, words)
                .copy_from(src.pool.view(size_t(copy.from) * WORDS_PER_CLUSTER, words));
        }
        commands << dst.table.copy_from(dst.offsets.data());
        destination->generation->stream << std::move(commands.commit()) << luisa::compute::synchronize();
        ++dst.revision;
        std::fprintf(stderr, "[nanite] preserved %zu resident geometry pages across region publication\n", copies.size());
        return 1;
    });
}

int nanite_migrate_basic_pages(nanite_renderer *destination,const nanite_renderer *source)
{
    using namespace nanite_detail;
    return checked<int>(0,[&]{
        require(destination&&destination->generation&&source&&source->generation&&destination!=source&&
            destination->generation->scene->basic_flat&&source->generation->scene->basic_flat&&
            &destination->generation->stream==&source->generation->stream,"Invalid basic page migration");
        auto &dst=destination->generation->pages;const auto &src=source->generation->pages;
        if(!dst.scene.basic_virtual_pages||dst.packed_geometry!=src.packed_geometry)return 1;
        using Key=std::pair<uint64_t,uint64_t>;
        std::map<Key,uint> lookup;
        for(uint i=0u;i<dst.scene.pages.size();++i) {
            const auto &p=dst.scene.pages[i];
            if(p.archive_id)lookup.emplace(Key{p.archive_id,p.archive_offset},i);
        }
        auto residents=src.resident_pages;
        std::sort(residents.begin(),residents.end(),[&](uint a,uint b){
            return src.priority[a]==src.priority[b]?a<b:src.priority[a]>src.priority[b];
        });
        struct Copy {uint from,to,units;};
        std::vector<Copy> copies;
        size_t retained=0u;
        const bool same_pool=dst.virtual_lease&&src.virtual_lease&&
            dst.virtual_lease->arena==src.virtual_lease->arena;
        for(uint old:residents) {
            const auto &p=src.scene.pages[old];
            if(!p.archive_id)continue;
            const auto found=lookup.find(Key{p.archive_id,p.archive_offset});
            if(found==lookup.end())continue;
            const uint page=found->second;
            if(dst.offsets[page]!=INVALID)continue;
            const auto &next=dst.scene.pages[page];
            if(next.count!=p.count||next.bytes_size()!=p.bytes_size()||
                (next.bytes_data()!=p.bytes_data()&&
                 std::memcmp(next.bytes_data(),p.bytes_data(),p.bytes_size())!=0))continue;
            const uint units=src.resident_sizes[old];
            if(!units)continue;
            const uint slot=same_pool?src.offsets[old]:dst.allocate(units,true);
            if(slot==INVALID)continue;
            // A repeated archive offset may appear in multiple local
            // page records. Do not retain the same lease slot twice.
            if(same_pool) {
                if(dst.virtual_lease->owned.count(slot))continue;
                dst.virtual_lease->retain(slot,units);
            }
            // Do not copy stale view priorities. The new view's requests
            // will reprioritize retained detail or evict it as appropriate.
            if(dst.packed_geometry)dst.encoded_sizes[page]=units;
            dst.mark_resident(page,slot,units);
            if(same_pool)++retained;
            else copies.push_back({src.offsets[old],slot,units});
        }
        if(copies.empty()&&!retained)return 1;
        lcompute::CommandList commands;
        commands.reserve(copies.size()+1u,0u);
        uint64_t words=0u;
        for(const auto &c:copies) {
            const size_t count=size_t(c.units)*dst.slot_words();
            commands << dst.pool.view(size_t(c.to)*dst.slot_words(),count)
                .copy_from(src.pool.view(size_t(c.from)*src.slot_words(),count));
            words+=count;
        }
        commands << dst.table.copy_from(dst.offsets.data());
        destination->generation->stream << std::move(commands.commit());
        ++dst.revision;
        std::fprintf(stderr,"[basic-pool] retained %zu detail pages without copies; copied %zu (%.2f MiB) across region update\n",
            retained,copies.size(),double(words)*sizeof(uint4)/1048576.);
        return 1;
    });
}

int nanite_publish_basic_metadata(nanite_renderer *destination,nanite_renderer *source)
{
    using namespace nanite_detail;
    return checked<int>(0,[&] {
        require(destination&&destination->generation,"Missing destination for metadata publication");
        auto &next=destination->generation->vis.metadata;
        if(!next||next->pending.empty())return 1;
        require(source&&source->generation&&source!=destination&& &source->generation->stream==&destination->generation->stream&&
            !source->generation->basic_metadata_superseded&&source->generation->vis.metadata,
            "Invalid metadata publication source");
        next->publish(destination->generation->stream,source->generation->vis.metadata.get());
        source->generation->basic_metadata_superseded=true;
        return 1;
    });
}

void nanite_destroy(nanite_renderer *renderer)
{
    if (renderer) {
        if(renderer->generation)renderer->generation->stream << luisa::compute::synchronize();
        delete renderer;
    }
}

void nanite_set_lod_pixels(nanite_renderer *renderer, float pixels)
{
    if (renderer && renderer->generation && std::isfinite(pixels) && pixels > 0.f)
        renderer->generation->config.lod_pixels = pixels;
}

void nanite_set_world_chunk_radius(nanite_renderer *renderer, uint32_t radius)
{
    if (renderer&&renderer->generation) renderer->generation->config.world_chunk_radius = radius;
}

void nanite_set_streaming_radius(nanite_renderer *renderer, float radius)
{
    if (renderer && renderer->generation && std::isfinite(radius) && radius >= 0.f) {
        renderer->generation->config.streaming_radius = radius;
        renderer->generation->effective_streaming_radius = radius;
        renderer->generation->radius_recovery_frames = 0u;
        renderer->generation->capacity_view_valid = false;
    }
}

float nanite_get_effective_streaming_radius(const nanite_renderer *renderer)
{
    return renderer&&renderer->generation ? renderer->generation->effective_streaming_radius : 0.f;
}

void nanite_set_capacity_radius_fallback(nanite_renderer *renderer, int enabled)
{
    if (!renderer||!renderer->generation) return;
    renderer->generation->capacity_radius_fallback = enabled != 0;
    renderer->generation->effective_streaming_radius = renderer->generation->config.streaming_radius;
    renderer->generation->radius_recovery_frames = 0u;
    renderer->generation->capacity_view_valid = false;
}

int nanite_render(nanite_renderer *renderer, const nanite_camera *camera)
{
    using namespace nanite_detail;
    return checked<int>(0, [&] {
        require(renderer && renderer->generation && camera, "Invalid renderer or camera");
        require(!renderer->generation->basic_metadata_superseded&&
            (!renderer->generation->vis.metadata||renderer->generation->vis.metadata->pending.empty()),
            "Render attempted before metadata publication or after supersession");
#if NANITE_DEBUG_TIMING
        const auto render_begin = debug_clock::now();
        const auto previous_timings = renderer->generation->debug_timings;
        const uint64_t frame = renderer->generation->debug_timings.frame + 1u;
        renderer->generation->debug_timings = {};
        renderer->generation->debug_timings.frame = frame;
        renderer->generation->debug_timings.selected_clusters = previous_timings.selected_clusters;
        renderer->generation->debug_timings.groups_visited = previous_timings.groups_visited;
        renderer->generation->debug_timings.group_cluster_candidates =
            previous_timings.group_cluster_candidates;
        renderer->generation->debug_timings.group_queue_overflows =
            previous_timings.group_queue_overflows;
        renderer->generation->debug_timings.root_queue_overflows =
            previous_timings.root_queue_overflows;
        renderer->generation->debug_timings.visible_instances =
            previous_timings.visible_instances;
        renderer->generation->debug_timings.visible_assemblies =
            previous_timings.visible_assemblies;
        renderer->generation->debug_timings.early_hzb_culled_assemblies =
            previous_timings.early_hzb_culled_assemblies;
        renderer->generation->debug_timings.groups_active = previous_timings.groups_active;
        renderer->generation->debug_timings.groups_refined = previous_timings.groups_refined;
        renderer->generation->debug_timings.groups_lod_stopped =
            previous_timings.groups_lod_stopped;
        renderer->generation->debug_timings.groups_page_wait = previous_timings.groups_page_wait;
        renderer->generation->debug_timings.root_groups_visited =
            previous_timings.root_groups_visited;
        renderer->generation->debug_timings.groups_terminal = previous_timings.groups_terminal;
        renderer->generation->debug_timings.visible_instance_overflow =
            previous_timings.visible_instance_overflow;
        renderer->generation->debug_timings.selected_triangles =
            previous_timings.selected_triangles;
        renderer->generation->debug_timings.visible_triangles =
            previous_timings.visible_triangles;
        renderer->generation->debug_timings.recovered_triangles =
            previous_timings.recovered_triangles;
        renderer->generation->debug_timings.submitted_vertex_invocations =
            previous_timings.submitted_vertex_invocations;
        renderer->generation->debug_timings.initial_visible_clusters =
            previous_timings.initial_visible_clusters;
        renderer->generation->debug_timings.recovered_clusters =
            previous_timings.recovered_clusters;
        renderer->generation->debug_timings.cluster_overflow =
            previous_timings.cluster_overflow;
        renderer->generation->debug_timings.requested_pages = previous_timings.requested_pages;
        renderer->generation->debug_timings.page_request_queue_overflows =
            previous_timings.page_request_queue_overflows;
        renderer->generation->debug_timings.assembly_proxy_selected =
            previous_timings.assembly_proxy_selected;
        renderer->generation->debug_timings.assembly_proxy_available_but_rejected =
            previous_timings.assembly_proxy_available_but_rejected;
        std::copy_n(previous_timings.assembly_proxy_error_bins, 8u,
                    renderer->generation->debug_timings.assembly_proxy_error_bins);
        renderer->generation->debug_timings.indexed_reference_draws =
            renderer->generation->indexed_reference_draws;
        renderer->generation->debug_timings.indexed_reference_triangles =
            renderer->generation->indexed_reference_triangles;
#endif
        require(std::isfinite(camera->near_plane) && camera->near_plane > 0.f &&
                std::isfinite(camera->tan_half_fov_y) && camera->tan_half_fov_y > 0.f,
                "Invalid projection");
        for (int i = 0; i < 3; ++i)
            require(std::isfinite(camera->position[i]) && std::isfinite(camera->forward[i]) &&
                    std::isfinite(camera->right[i]) && std::isfinite(camera->up[i]), "Invalid camera");
        if (renderer->generation->scene->basic_flat) {
            renderer->generation->pages.prefetch_basic(*camera);
            renderer->generation->dispatch(*camera, renderer->generation->config.lod_pixels, 0.f, 0u, 1.f);
            renderer->generation->rendered = true;
            return 1;
        }
        if (renderer->generation->config.world_chunk_size > 0.f) {
            const double size = 8.; // metric LOD prefetch, independent of chunk size
            const double x = camera->position[0], y = camera->position[1], z = camera->position[2];
            const double dx = x-renderer->generation->near_x, dy = y-renderer->generation->near_y, dz = z-renderer->generation->near_z;
            if (!renderer->generation->near_cell_valid || dx*dx+dy*dy+dz*dz >= size*size*.0625) {
                renderer->generation->pages.prefetch_near(x, y, z, float(size));
                renderer->generation->near_x = x; renderer->generation->near_y = y; renderer->generation->near_z = z;
                renderer->generation->near_cell_valid = true;
            }
        }
        // A preflight capacity failure occurs before any commands are
        // submitted. Retry with a bounded radius rather than aborting the
        // application. Never hide this degraded mode: expose the radius
        // and periodically probe for recovery. Strict tests opt out.
        const bool allow_fallback = renderer->generation->capacity_radius_fallback &&
            !env_enabled("NANITE_STRICT_LOD") &&
            !env_enabled("NANITE_DISABLE_CAPACITY_FALLBACK") &&
            !env_enabled("NANITE_BENCHMARK_FRAMES");
        const float requested_radius = renderer->generation->config.streaming_radius;
        const float previous_radius = renderer->generation->effective_streaming_radius;
        // Capacity also changes as requested root pages become resident.
        // Probe periodically at a stationary camera so an initial degraded
        // radius or HLOD cut cannot become permanent.
        auto same3 = [](const float *a, const float *b) {
            return a[0] == b[0] && a[1] == b[1] && a[2] == b[2];
        };
        const auto &last = renderer->generation->capacity_camera;
        const bool changed = !renderer->generation->capacity_view_valid ||
            !same3(camera->position, last.position) ||
            !same3(camera->forward, last.forward) ||
            !same3(camera->right, last.right) ||
            !same3(camera->up, last.up) ||
            camera->near_plane != last.near_plane ||
            camera->tan_half_fov_y != last.tan_half_fov_y ||
            renderer->generation->config.lod_pixels != renderer->generation->capacity_lod ||
            renderer->generation->config.world_chunk_radius != renderer->generation->capacity_chunk_radius;
        const bool degraded = previous_radius != requested_radius ||
            renderer->generation->capacity_world_lod_scale > 1.f;
        if (changed || !degraded || !allow_fallback)
            renderer->generation->radius_recovery_frames = 0u;
        const bool retry_full_cut = allow_fallback && degraded && !changed &&
            ++renderer->generation->radius_recovery_frames >= 120u;
        if (retry_full_cut) renderer->generation->radius_recovery_frames = 0u;
        const bool reuse_cut = allow_fallback && !changed && !retry_full_cut;
        float radius = reuse_cut ? previous_radius : requested_radius;
        float world_lod_scale = reuse_cut ?
            renderer->generation->capacity_world_lod_scale : 1.f;
        for (;;) {
            try {
                renderer->generation->dispatch(*camera, renderer->generation->config.lod_pixels, radius,
                                   renderer->generation->config.world_chunk_radius, world_lod_scale);
                break;
            } catch (const CapacityExceeded &error) {
                if (!allow_fallback || (radius > 0.f && radius <= .5f))
                    throw;
                if (!renderer->generation->scene->world_roots.empty() && world_lod_scale < 256.f) {
                    // Try intermediate error budgets before selecting a much
                    // coarser world cut. Distance is already in projected error.
                    world_lod_scale *= 2.f;
                    continue;
                }
                if (radius == requested_radius)
                    std::fprintf(stderr, "[nanite] %s\n", error.what());
                const float initial = renderer->generation->config.world_chunk_size > 0.f &&
                    renderer->generation->config.world_chunk_radius > 0u ?
                    (float(renderer->generation->config.world_chunk_radius) + .5f) *
                        renderer->generation->config.world_chunk_size * 1.414214f : 128.f;
                radius = radius == 0.f ? initial : std::max(.5f, radius * .8f);
            }
        }
        if (changed || radius != previous_radius)
            renderer->generation->pages.reset_view_priorities = true;
        if (world_lod_scale != renderer->generation->capacity_world_lod_scale && world_lod_scale > 1.f)
            std::fprintf(stderr, "[world] HLOD capacity scale %.1f (radius %.2f)\n", world_lod_scale, radius);
        renderer->generation->capacity_world_lod_scale = world_lod_scale;
        renderer->generation->capacity_camera = *camera;
        renderer->generation->capacity_lod = renderer->generation->config.lod_pixels;
        renderer->generation->capacity_chunk_radius = renderer->generation->config.world_chunk_radius;
        renderer->generation->capacity_view_valid = true;
        renderer->generation->effective_streaming_radius = radius;
        if (radius != previous_radius)
            std::fprintf(stderr,
                "[nanite] capacity-adjusted render radius %.2f (requested %.2f; zero = unlimited)\n",
                radius, requested_radius);
#if NANITE_DEBUG_TIMING
        renderer->generation->debug_timings.cpu_render_api_ms =
            debug_elapsed_ms(render_begin);
#endif
        renderer->generation->rendered = true;
        return 1;
    });
}

int nanite_service(nanite_renderer *renderer)
{
    using namespace nanite_detail;
    return checked<int>(0, [&] {
        require(renderer && renderer->generation && renderer->generation->rendered, "Render before servicing pages");
        if (renderer->generation->scene->basic_flat) {
            if(renderer->generation->scene->basic_virtual_pages)renderer->generation->pages.service_async();
            renderer->generation->rendered = false;
            return 1;
        }
#if NANITE_DEBUG_TIMING
        const auto service_begin = debug_clock::now();
        PageServiceCpuTimings page_service_timings;
        const bool readback_ready = renderer->generation->pages.service_async(
            &renderer->generation->vis.counts, &renderer->generation->vis.debug_counts,
            &page_service_timings,
            renderer->generation->debug_timings.frame);
        renderer->generation->debug_timings.cpu_page_service_event_poll_ms =
            page_service_timings.event_poll_ms;
        renderer->generation->debug_timings.cpu_page_service_upload_ms =
            page_service_timings.upload_ms;
        renderer->generation->debug_timings.cpu_page_service_request_ms =
            page_service_timings.request_ms;
        renderer->generation->debug_timings.cpu_page_service_decode_ms =
            page_service_timings.decode_ms;
        renderer->generation->debug_timings.cpu_page_service_submit_ms =
            page_service_timings.submit_ms;
        renderer->generation->debug_timings.gpu_counters_valid =
            uint32_t(readback_ready);
        if (readback_ready) {
            renderer->generation->debug_timings.gpu_counters_frame =
                renderer->generation->pages.debug_count_readback_frame;
            const auto &gpu_counts = renderer->generation->pages.debug_count_readback;
            const auto &group_gpu_counts =
                renderer->generation->pages.group_debug_count_readback;
            renderer->generation->debug_timings.selected_clusters = std::min(
                gpu_counts[0], renderer->generation->vis.capacity);
            renderer->generation->debug_timings.groups_visited = group_gpu_counts[0];
            renderer->generation->debug_timings.group_cluster_candidates =
                group_gpu_counts[1];
            renderer->generation->debug_timings.group_queue_overflows = group_gpu_counts[2];
            renderer->generation->debug_timings.root_queue_overflows = group_gpu_counts[33];
            renderer->generation->debug_timings.groups_active = group_gpu_counts[3];
            renderer->generation->debug_timings.groups_refined = group_gpu_counts[4];
            renderer->generation->debug_timings.groups_lod_stopped = group_gpu_counts[5];
            renderer->generation->debug_timings.groups_page_wait = group_gpu_counts[6];
            renderer->generation->debug_timings.root_groups_visited = group_gpu_counts[7];
            renderer->generation->debug_timings.groups_terminal = group_gpu_counts[8];
            renderer->generation->debug_timings.visible_assemblies = group_gpu_counts[22];
            renderer->generation->debug_timings.visible_instance_overflow =
                group_gpu_counts[23];
            renderer->generation->debug_timings.visible_instances = group_gpu_counts[24];
            renderer->generation->debug_timings.early_hzb_culled_assemblies =
                group_gpu_counts[34];
            renderer->generation->debug_timings.early_hzb_culled_candidate_blocks =
                group_gpu_counts[35];
            renderer->generation->debug_timings.candidate_blocks_queued =
                group_gpu_counts[36];
            renderer->generation->debug_timings.candidate_block_queue_overflows =
                group_gpu_counts[37];
            std::copy_n(group_gpu_counts.begin() + 13, 7,
                        renderer->generation->debug_timings.group_lod_error_bins);
            renderer->generation->debug_timings.selected_triangles = group_gpu_counts[9];
            renderer->generation->debug_timings.visible_triangles = group_gpu_counts[10];
            renderer->generation->debug_timings.recovered_triangles = group_gpu_counts[11];
            renderer->generation->debug_timings.submitted_vertex_invocations =
                group_gpu_counts[12];
            renderer->generation->debug_timings.initial_visible_clusters = gpu_counts[1];
            renderer->generation->debug_timings.recovered_clusters = gpu_counts[2];
            renderer->generation->debug_timings.cluster_overflow = gpu_counts[3];
            renderer->generation->debug_timings.requested_pages =
                renderer->generation->pages.request_count_readback;
            renderer->generation->debug_timings.page_request_queue_overflows =
                renderer->generation->pages.request_overflow_readback;
            renderer->generation->debug_timings.assembly_proxy_selected =
                group_gpu_counts[20];
            renderer->generation->debug_timings.assembly_proxy_available_but_rejected =
                group_gpu_counts[21];
            std::copy_n(group_gpu_counts.begin() + 25, 8u,
                        renderer->generation->debug_timings.assembly_proxy_error_bins);
        }
        renderer->generation->debug_timings.cpu_page_service_ms =
            debug_elapsed_ms(service_begin);
#else
        renderer->generation->pages.service_async();
#endif
        renderer->generation->rendered = false;
        return 1;
    });
}

nanite_buffers nanite_get_buffers(nanite_renderer *r)
{
    if (!r||!r->generation) return {};
    return {&r->generation->vis.depth, &r->generation->vis.id, &r->generation->vis.clusters, &r->generation->vis.cluster_info,
            &r->generation->vis.transforms, &r->generation->vis.colors, &r->generation->pages.pool, &r->generation->pages.table,
            r->generation->config.width, r->generation->config.height, &r->generation->vis.counts,
            uint32_t(nanite_detail::has_shared_instances(*r->generation->scene)),uint32_t(r->generation->pages.packed_geometry)};
}

#if NANITE_DEBUG_TIMING
int nanite_get_debug_timings(const nanite_renderer *renderer,
                             nanite_debug_timings *timings)
{
    using namespace nanite_detail;
    return checked<int>(0, [&] {
        require(renderer && renderer->generation && timings, "Invalid renderer or timing output");
        *timings = renderer->generation->debug_timings;
        return 1;
    });
}
#endif

} // extern "C"
#endif /* NANITE_IMPLEMENTATION */
