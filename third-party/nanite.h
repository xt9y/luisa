/*
 * nanite.h - single-header virtualized geometry renderer.
 *
 * Include this file for the C-compatible API. Define NANITE_IMPLEMENTATION
 * in exactly one C++20 translation unit to build the LuisaCompute backend.
 * Requires LuisaCompute and meshoptimizer (including demo/clusterlod.h).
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
    double cpu_stream_submit_ms;
    double cpu_render_api_ms;
    double cpu_page_service_ms;
    uint32_t visible_chunks;
    uint32_t visible_instances;
    uint32_t selected_clusters;
    uint32_t initial_visible_clusters;
    uint32_t recovered_clusters;
    uint32_t cluster_overflow;
    uint32_t requested_pages;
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
} nanite_mesh;

typedef struct nanite_config {
    uint32_t width, height;
    uint32_t page_pool_mib; /* Automatically raised to fit pinned root pages. */
    float lod_pixels;
    /* Maximum number of visible cluster references uploaded per frame. */
    uint32_t visible_cluster_capacity;
    /* Maximum camera distance for chunk requests; zero disables the limit. */
    float streaming_radius;
} nanite_config;

typedef struct nanite_camera {
    float position[3];
    float forward[3], right[3], up[3]; /* orthonormal world-space basis */
    float near_plane;
    float tan_half_fov_y;
} nanite_camera;

typedef struct nanite_scene_info {
    size_t clusters, groups, nodes, pages;
    size_t source_triangles, stored_triangles;
    float bounds_min[3], bounds_max[3];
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
 * Cluster info: uint4(triangle count, instance, level, material).
 * Transforms: three float4 affine rows per instance. Colors: float4 per instance.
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
int nanite_get_chunk_info(const nanite_scene *scene, uint32_t chunk_id,
                          nanite_chunk_info *info);
int nanite_get_scene_info(const nanite_scene *scene, nanite_scene_info *info);

/* Freezes scene construction on success. Renderer retains scene data so the
 * builder may be destroyed immediately. Multiple renderers may share a scene. */
nanite_renderer *nanite_create(nanite_scene *scene, void *device, void *stream,
                               const nanite_config *config);
void nanite_destroy(nanite_renderer *renderer);
int nanite_render(nanite_renderer *renderer, const nanite_camera *camera);
void nanite_set_lod_pixels(nanite_renderer *renderer, float pixels);
void nanite_set_streaming_radius(nanite_renderer *renderer, float radius);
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
#include <luisa/dsl/syntax.h>
#include <luisa/backends/ext/native_shader_ext.h>
#include <meshoptimizer.h>
#define CLUSTERLOD_IMPLEMENTATION
#include "meshoptimizer/demo/clusterlod.h"
#undef CLUSTERLOD_IMPLEMENTATION

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#if NANITE_DEBUG_TIMING
#include <chrono>
#endif
#include <exception>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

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

static double debug_elapsed_ms(debug_clock::time_point begin) noexcept
{
    return std::chrono::duration<double, std::milli>(
        debug_clock::now() - begin).count();
}
#endif

// Geometry configuration and CPU-side scene data
constexpr uint INVALID = NANITE_INVALID_ID;
constexpr uint LANES = NANITE_CLUSTER_TRIANGLES;
constexpr uint FAR_DEPTH = 0x7f800000u;
constexpr uint WORDS_PER_CLUSTER = NANITE_WORDS_PER_CLUSTER;

struct Page {
    std::vector<unsigned char> compressed;

    uint count = 0;
    uint depth = 0;
    bool pinned = false;
};

struct Cluster {
    clodBounds bounds;
    float4 cone;

    uint refined;
    uint page;
    uint local;
    uint triangles;
};

struct Asset {
    std::vector<clodGroup> groups;
    std::vector<std::vector<uint>> group_levels;
    std::vector<std::vector<uint>> parents;
    std::vector<Cluster> clusters;
    std::vector<clodNode> nodes;

    uint levels = 0;
    uint page_base = 0;
    uint material = INVALID;

    float4 color = luisa::make_float4(.7f, .7f, .7f, 1.f);
    float3 bounds_min = luisa::make_float3(std::numeric_limits<float>::max());
    float3 bounds_max = luisa::make_float3(-std::numeric_limits<float>::max());
#if NANITE_DEBUG_TIMING
    std::vector<float4> benchmark_positions;
    std::vector<uint> benchmark_indices;
#endif
};

struct ChunkInstance {
    uint mesh;
    std::array<float, 12> transform;
    float4 bounds;
};

struct Chunk {
    std::vector<ChunkInstance> instances;
    float3 lo = luisa::make_float3(std::numeric_limits<float>::max());
    float3 hi = luisa::make_float3(-std::numeric_limits<float>::max());
    bool has_bounds = false;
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
    std::vector<Asset> assets;
    std::vector<Chunk> chunks;
    std::vector<uint8_t> shared_mesh_usage;
    std::map<std::array<int64_t, 3>, uint> spatial_chunks;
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

#if NANITE_DEBUG_TIMING
static bool indexed_benchmark_requested() noexcept
{
    const char *value = std::getenv("NANITE_DEBUG_INDEXED_BENCHMARK");
    return value && value[0] != '\0' && value[0] != '0';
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

// Cluster DAG and compressed pages
static Asset cluster(const nanite_mesh &p, Scene &scene)
{
    Asset a;
    a.page_base = narrow(scene.pages.size());
    a.material = p.material_id;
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

    const float weights[5] = {
        .25f, .25f, .25f, 1.f, 1.f
    };

    clodMesh mesh{};

    mesh.indices = indices;
    mesh.index_count = index_count;

    mesh.vertex_count = p.vertex_count;
    mesh.vertex_positions = positions;
    mesh.vertex_positions_stride = 3 * sizeof(float);

    mesh.vertex_attributes = attrs.data();
    mesh.vertex_attributes_stride = 5 * sizeof(float);

    mesh.attribute_weights = weights;
    mesh.attribute_count = 5;
    mesh.attribute_protect_mask = (normal || uv) ? 31u : 0u;

    auto config = clodDefaultConfig(LANES);

    config.simplify_permissive = false;
    config.simplify_fallback_sloppy = false;
    config.optimize_bounds = true;

    clodBuild(config, mesh, [&](
        clodGroup group,
        const clodCluster *cs,
        size_t count)
    {
        uint id = narrow(a.groups.size());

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

            size_t nv = clodLocalIndices(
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

            auto cone = meshopt_computeClusterBounds(
                c.indices, c.index_count, positions, p.vertex_count,
                3u * sizeof(float));
            a.clusters.push_back({
                c.bounds,
                f4(cone.cone_axis[0], cone.cone_axis[1],
                   cone.cone_axis[2], cone.cone_cutoff),
                c.refined < 0 ? INVALID : uint(c.refined),
                id,
                uint(j),
                uint(c.index_count / 3)
            });

            scene.stored_triangles += c.index_count / 3;
        }

        static_assert(sizeof(uint4) == 16);

        page.compressed.resize(
            meshopt_encodeVertexBufferBound(
                words.size(), sizeof(uint4)
            )
        );

        size_t bytes = meshopt_encodeVertexBuffer(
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

            a.parents[c.refined].push_back(c.page);
        }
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

    a.nodes.resize(
        clodBuildHierarchyBound(
            a.groups.size(), 4, a.levels
        )
    );

    a.nodes.resize(
        clodBuildHierarchy(
            a.nodes.data(),
            a.groups.data(),
            a.groups.size(),
            4,
            a.levels
        )
    );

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
    const clodBounds &b,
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

struct Residency {
    struct Run {
        uint begin;
        uint count;
    };

    const Scene &scene;
    lcompute::Stream &stream;

    uint capacity;

    lcompute::Buffer<uint4> pool;
    lcompute::Buffer<uint> table;
    lcompute::Buffer<uint> requests;

    std::vector<uint> offsets;
    std::vector<uint> priority;
    std::vector<Run> free;

    Residency(const Scene &s, lcompute::Device &gpu, lcompute::Stream &stream, uint pool_mib) :
        scene(s),
        stream(stream),
        capacity(
            size_t(pool_mib) * 1024u * 1024u /
            (WORDS_PER_CLUSTER * sizeof(uint4))
        ),
        pool(gpu.create_buffer<uint4>(
            size_t(capacity) * WORDS_PER_CLUSTER
        )),
        table(gpu.create_buffer<uint>(s.pages.size())),
        requests(gpu.create_buffer<uint>(s.pages.size())),
        offsets(s.pages.size(), INVALID),
        priority(s.pages.size(), 0u),
        free{{0, capacity}}
    {
        size_t root_slots = 0;

        for (const auto &p : s.pages)
            if (p.pinned)
                root_slots += p.count;

        if (root_slots > capacity)
            throw std::runtime_error("Root geometry exceeds GPU pool");

        std::vector<std::vector<uint4>> staging;

        for (uint i = 0; i < s.pages.size(); ++i)
        {
            if (!s.pages[i].pinned)
                continue;

            uint slot = allocate(s.pages[i].count);

            if (slot == INVALID)
                throw std::runtime_error("Root allocation failed");

            upload_page(i, slot, staging);
        }

        stream << table.copy_from(offsets.data())
                     << lcompute::synchronize();
    }

    uint allocate(uint n)
    {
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
        free.push_back({
            offsets[page], scene.pages[page].count
        });

        offsets[page] = INVALID;

        std::sort(free.begin(), free.end(),
            [](Run a, Run b) {
                return a.begin < b.begin;
            }
        );

        size_t n = 0;

        for (auto r : free)
        {
            if (n && free[n-1].begin + free[n-1].count == r.begin)
                free[n-1].count += r.count;
            else
                free[n++] = r;
        }

        free.resize(n);
    }

    void upload_page(
        uint page,
        uint slot,
        std::vector<std::vector<uint4>> &staging)
    {
        const auto &p = scene.pages[page];

        auto &words = staging.emplace_back(
            size_t(p.count) * WORDS_PER_CLUSTER
        );

        if (meshopt_decodeVertexBuffer(
            words.data(),
            words.size(),
            sizeof(uint4),
            p.compressed.data(),
            p.compressed.size()
        ) != 0)
            throw std::runtime_error("Page decode failed");

        stream << pool.view(
            size_t(slot) * WORDS_PER_CLUSTER,
            words.size()
        ).copy_from(words.data());

        offsets[page] = slot;
    }

    void service(
        const lcompute::Buffer<uint> *debug_counts = nullptr,
        uint *debug_count_values = nullptr)
    {
        if (debug_counts && debug_count_values) {
            stream << requests.copy_to(priority.data())
                   << debug_counts->copy_to(debug_count_values)
                   << lcompute::synchronize();
        } else {
            stream << requests.copy_to(priority.data())
                   << lcompute::synchronize();
        }

        std::vector<uint> pending;
        std::vector<uint> victims;

        for (uint i = 0; i < scene.pages.size(); ++i)
        {
            if (offsets[i] == INVALID && priority[i])
                pending.push_back(i);

            if (offsets[i] != INVALID && !scene.pages[i].pinned)
                victims.push_back(i);
        }

        std::sort(pending.begin(), pending.end(),
            [&](uint a, uint b) {
                if (priority[a] != priority[b])
                    return priority[a] > priority[b];

                return scene.pages[a].depth >
                       scene.pages[b].depth;
            }
        );

        std::sort(victims.begin(), victims.end(),
            [&](uint a, uint b) {
                return priority[a] < priority[b];
            }
        );

        size_t victim = 0;
        size_t bytes = 0;

        constexpr size_t budget = 4u * 1024u * 1024u;

        std::vector<std::vector<uint4>> staging;

        bool changed = false;

        for (uint page : pending)
        {
            uint count = scene.pages[page].count;

            size_t size =
                size_t(count) * WORDS_PER_CLUSTER * sizeof(uint4);

            if (count > capacity || (bytes && bytes + size > budget))
                continue;

            uint slot = allocate(count);

            while (slot == INVALID &&
                   victim < victims.size() &&
                   priority[victims[victim]] < priority[page])
            {
                release(victims[victim++]);

                changed = true;
                slot = allocate(count);
            }

            if (slot == INVALID)
                continue;

            upload_page(page, slot, staging);

            changed = true;
            bytes += size;

            if (bytes >= budget)
                break;
        }

        if (changed)
            stream << table.copy_from(offsets.data())
                         << lcompute::synchronize();
    }
};

// Shared per-pixel visibility data
struct Visibility {
    lcompute::Buffer<uint> depth;
    lcompute::Buffer<uint> id;
    lcompute::Buffer<uint> counts;

    lcompute::Buffer<uint4> clusters;
    lcompute::Buffer<uint4> cluster_info;
    lcompute::Buffer<float4> cluster_bounds;

    lcompute::Buffer<float4> transforms;
    lcompute::Buffer<float4> colors;
    uint capacity;

    Visibility(const Scene &s, lcompute::Device &gpu, lcompute::Stream &stream,
               uint pixels, uint shared_capacity = 0u,
               uint shared_instance_capacity = 0u) :
        depth(gpu.create_buffer<uint>(pixels)),
        id(gpu.create_buffer<uint>(pixels)),
        counts(gpu.create_buffer<uint>(4u)),
        clusters(gpu.create_buffer<uint4>(std::max<size_t>(1u,
            shared_capacity ? shared_capacity : s.clusters.size()))),
        cluster_info(gpu.create_buffer<uint4>(std::max<size_t>(1u,
            shared_capacity ? shared_capacity : s.cluster_info.size()))),
        cluster_bounds(gpu.create_buffer<float4>(std::max<size_t>(1u,
            shared_capacity ? shared_capacity : s.cluster_bounds.size()))),
        transforms(gpu.create_buffer<float4>(std::max<size_t>(3u,
            size_t(shared_capacity ? shared_instance_capacity :
                   s.transforms.size() / 3u) * 3u))),
        colors(gpu.create_buffer<float4>(std::max<size_t>(1u,
            shared_capacity ? shared_instance_capacity : s.colors.size()))),
        capacity(shared_capacity ? shared_capacity :
            narrow(std::max<size_t>(1u, s.clusters.size())))
    {
        if (shared_capacity) return;
        if (!s.clusters.empty())
            stream << clusters.copy_from(s.clusters.data());
        if (!s.cluster_info.empty())
            stream << cluster_info.copy_from(s.cluster_info.data());
        if (!s.cluster_bounds.empty())
            stream << cluster_bounds.copy_from(s.cluster_bounds.data());
        if (!s.transforms.empty())
            stream << transforms.copy_from(s.transforms.data());
        if (!s.colors.empty())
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

static std::shared_ptr<lcompute::NativeRasterShader>
create_hardware_raster_shader(lcompute::Device &gpu)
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
layout(set = 0, binding = 0, std430) readonly buffer ClusterList { uint values[]; } cluster_list;
layout(set = 0, binding = 1, std430) readonly buffer Clusters { uvec4 values[]; } clusters;
layout(set = 0, binding = 2, std430) readonly buffer ClusterInfo { uvec4 values[]; } cluster_info;
layout(set = 0, binding = 3, std430) readonly buffer PageTable { uint values[]; } page_table;
layout(set = 0, binding = 4, std430) readonly buffer PagePool { uvec4 values[]; } page_pool;
layout(set = 0, binding = 5, std430) readonly buffer Transforms { vec4 values[]; } transforms;
layout(location = 0) flat out uint visibility_id;
layout(location = 1) out float camera_z;

void main() {
    uint triangle = uint(gl_VertexIndex) / 3u;
    uint corner = uint(gl_VertexIndex) % 3u;
    uint cluster_id = cluster_list.values[uint(gl_InstanceIndex)];
    uvec4 cluster = clusters.values[cluster_id];
    uvec4 info = cluster_info.values[cluster_id];
    if (triangle >= info.x) {
        gl_Position = vec4(0.0, 0.0, 2.0, 1.0);
        camera_z = 0.0;
        visibility_id = 0xffffffffu;
        return;
    }
    uint page_slot = page_table.values[cluster.x];
    if (page_slot == 0xffffffffu) {
        gl_Position = vec4(0.0, 0.0, 2.0, 1.0);
        camera_z = 0.0;
        visibility_id = 0xffffffffu;
        return;
    }
    uint base = (page_slot + cluster.y) * 256u;
    uint packed = page_pool.values[base + triangle].w;
    uint vertex_index = (packed >> (corner * 8u)) & 255u;
    vec3 local_position = uintBitsToFloat(page_pool.values[base + vertex_index].xyz);
    vec4 r0 = transforms.values[info.y * 3u + 0u];
    vec4 r1 = transforms.values[info.y * 3u + 1u];
    vec4 r2 = transforms.values[info.y * 3u + 2u];
    vec3 world_position = vec3(
        dot(r0.xyz, local_position) + r0.w,
        dot(r1.xyz, local_position) + r1.w,
        dot(r2.xyz, local_position) + r2.w);
    vec3 delta = world_position - camera.eye.xyz;
    vec3 view_position = vec3(
        dot(delta, camera.right.xyz),
        dot(delta, camera.up.xyz),
        dot(delta, camera.forward.xyz));
    float z = view_position.z;
    camera_z = z;
    visibility_id = cluster_id * 128u + triangle;
    gl_Position = vec4(
        view_position.x / camera.right.w,
        -view_position.y / camera.up.w,
        z - camera.eye.w,
        z);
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
layout(set = 0, binding = 6, std430) buffer OutputDepth { uint values[]; } output_depth;
layout(set = 0, binding = 7, std430) buffer OutputId { uint values[]; } output_id;
layout(location = 0) flat in uint visibility_id;
layout(location = 1) in float camera_z;
layout(early_fragment_tests) in;

void main() {
    uvec2 pixel_xy = uvec2(gl_FragCoord.xy);
    uint pixel = pixel_xy.y * camera.width + pixel_xy.x;
    output_depth.values[pixel] = floatBitsToUint(camera_z);
    output_id.values[pixel] = visibility_id;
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
    info.vertex.push_constant_size = sizeof(RasterCameraConstants);
    info.pixel.language = NativeShaderLanguage::GLSL;
    info.pixel.source = pixel_source;
    info.pixel.entry_point = "main";
    info.pixel.push_constant_size = sizeof(RasterCameraConstants);

    auto compiled = ext->compile_raster(info);
    if (!compiled.ok())
        throw std::runtime_error(std::string(
            "Nanite hardware raster shader compilation failed: ") +
            compiled.error.c_str());

    auto metadata = ext->load_raster(compiled);
    if (!metadata.valid())
        throw std::runtime_error(
            "Nanite hardware raster shader could not be loaded");
    return std::make_shared<NativeRasterShader>(*ext, std::move(metadata));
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
    std::vector<uint4> instances;
    std::vector<uint4> groups;
    std::vector<float4> group_bounds;
    std::vector<float> group_errors;
    std::vector<uint> parents;
    std::vector<uint4> clusters;
    std::vector<uint4> cluster_info;
    std::vector<float4> cluster_bounds;
    std::vector<float4> cluster_cones;
    std::vector<float4> transforms;
    std::vector<float4> colors;
    std::vector<float> instance_scales;
    std::vector<float4> chunk_bounds;
    std::vector<uint> group_order;
    std::vector<uint2> mesh_group_ranges;
    uint active_count{};
    uint instance_count{};
    uint chunk_count{};
    uint max_levels{};
    uint max_groups_per_depth{};
    uint max_clusters_per_mesh{};
};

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
        data.mesh_info.push_back(u4(
            group_base, narrow(asset.groups.size()),
            cluster_base, narrow(asset.clusters.size())));

        data.max_clusters_per_mesh = std::max(
            data.max_clusters_per_mesh, narrow(asset.clusters.size()));
    }

    data.max_levels = max_levels;
    for (const auto &asset : scene.assets) {
        for (uint depth = 0u; depth < max_levels; ++depth) {
            uint begin = narrow(data.group_order.size());
            if (depth < asset.group_levels.size()) {
                for (uint local_group : asset.group_levels[depth])
                    data.group_order.push_back(local_group);
            }
            uint count = narrow(data.group_order.size()) - begin;
            data.mesh_group_ranges.push_back(u2(begin, count));
            data.max_groups_per_depth = std::max(
                data.max_groups_per_depth, count);
        }
    }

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

    for (uint chunk_id = 0u; chunk_id < scene.chunks.size(); ++chunk_id) {
        const auto &chunk = scene.chunks[chunk_id];
        for (const auto &instance : chunk.instances) {
            const auto &asset = scene.assets[instance.mesh];
            uint active_base = data.active_count;
            if (asset.groups.size() > INVALID - data.active_count)
                throw std::runtime_error("Shared active-group count overflow");
            data.active_count += narrow(asset.groups.size());

            float transform[16];
            unpack_transform(instance, transform);
            data.instances.push_back(u4(
                instance.mesh, active_base,
                uint(transform_supports_cone_culling(transform)), chunk_id));
            data.instance_scales.push_back(transform_scale(transform));
            for (uint row = 0u; row < 3u; ++row)
                data.transforms.push_back(f4(
                    transform[row], transform[row + 4u],
                    transform[row + 8u], transform[row + 12u]));
            data.colors.push_back(asset.color);
            ++data.instance_count;
        }
    }
    return data;
}

static void require(bool condition, const char *message);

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
        if (!chunk.instances.empty()) return true;
    return false;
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
    size_t count = 0u;
    for (const auto &chunk : scene.chunks) {
        if (chunk.instances.size() > std::numeric_limits<size_t>::max() - count)
            throw std::runtime_error("Shared instance count overflow");
        count += chunk.instances.size();
    }
    return narrow(count);
}

static size_t required_root_pool_mib(const Scene &scene)
{
    size_t root_clusters = 0u;
    for (const auto &page : scene.pages) {
        if (!page.pinned) continue;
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
    for (int row = 0; row < 3; ++row) {
        instance.transform[row * 4 + 0] = transform[row];
        instance.transform[row * 4 + 1] = transform[row + 4];
        instance.transform[row * 4 + 2] = transform[row + 8];
        instance.transform[row * 4 + 3] = transform[row + 12];
    }
    float3 center = (lo + hi) * .5f;
    float3 extent = (hi - lo) * .5f;
    instance.bounds = f4(
        center.x, center.y, center.z,
        std::sqrt(extent.x * extent.x +
                  extent.y * extent.y + extent.z * extent.z)
    );
    chunk.instances.push_back(instance);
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

// GPU geometry pipeline
static auto setup(
    const Scene &scene,
    lcompute::Device &gpu,
    lcompute::Stream &stream,
    const nanite_config &config,
    Residency &pages,
    Visibility &vis
#if NANITE_DEBUG_TIMING
    , nanite_debug_timings *timings
#endif
)
{
    using namespace lcompute;

    const uint width = config.width, height = config.height;
    const uint pixels = width * height;

    uint nc = narrow(scene.clusters.size());
    uint ng = narrow(scene.groups.size());
    uint nn = narrow(scene.nodes.size());
    uint np = narrow(scene.pages.size());
    const bool shared = has_shared_instances(scene);
    SharedGpuData shared_cpu;
    if (shared) shared_cpu = build_shared_gpu_data(scene);
    const uint shared_instance_count_value = shared_cpu.instance_count;
    const uint shared_chunk_count = shared_cpu.chunk_count;
    const uint shared_max_levels = shared_cpu.max_levels;
    const uint shared_group_width = shared_cpu.max_groups_per_depth;
    const uint shared_cluster_width = shared_cpu.max_clusters_per_mesh;
    auto shared_work_size = [](uint a, uint b) {
        uint64_t count = uint64_t(a) * uint64_t(b);
        if (count > 64ull * 65535ull)
            throw std::runtime_error("Dispatch capacity exceeded");
        return static_cast<uint>(count);
    };
    const uint shared_group_work = shared_work_size(
        shared_group_width, shared_instance_count_value);
    const uint shared_cluster_work = shared_work_size(
        shared_cluster_width, shared_instance_count_value);

    auto raster_shader = create_hardware_raster_shader(gpu);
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

    if (!shared && nc > 64u * 65535u)
        throw std::runtime_error("Dispatch capacity exceeded");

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
    auto shared_instances = upload_async(gpu, stream, shared_cpu.instances);
    auto shared_groups = upload_async(gpu, stream, shared_cpu.groups);
    auto shared_group_bounds = upload_async(gpu, stream, shared_cpu.group_bounds);
    auto shared_group_errors = upload_async(gpu, stream, shared_cpu.group_errors);
    auto shared_parents = upload_async(gpu, stream, shared_cpu.parents);
    auto shared_clusters = upload_async(gpu, stream, shared_cpu.clusters);
    auto shared_cluster_info = upload_async(gpu, stream, shared_cpu.cluster_info);
    auto shared_cluster_bounds = upload_async(gpu, stream, shared_cpu.cluster_bounds);
    auto shared_cluster_cones = upload_async(gpu, stream, shared_cpu.cluster_cones);
    auto shared_instance_scales = upload_async(gpu, stream, shared_cpu.instance_scales);
    auto shared_chunk_bounds = upload_async(gpu, stream, shared_cpu.chunk_bounds);
    auto shared_group_order = upload_async(gpu, stream, shared_cpu.group_order);
    auto shared_mesh_group_ranges = upload_async(
        gpu, stream, shared_cpu.mesh_group_ranges);

    if (shared) {
        if (!shared_cpu.transforms.empty())
            stream << vis.transforms.view(0u, shared_cpu.transforms.size())
                .copy_from(shared_cpu.transforms.data());
        if (!shared_cpu.colors.empty())
            stream << vis.colors.view(0u, shared_cpu.colors.size())
                .copy_from(shared_cpu.colors.data());
    }
    stream << synchronize();

    auto shared_active = gpu.create_buffer<uint>(
        std::max(1u, shared_cpu.active_count));
    auto shared_group_visible = gpu.create_buffer<uint>(
        std::max(1u, shared_cpu.active_count));
    auto shared_chunk_visible = gpu.create_buffer<uint>(
        std::max(1u, shared_chunk_count));

    auto selected = gpu.create_buffer<uint>(vis.capacity);
    auto visible = gpu.create_buffer<uint>(vis.capacity);
    auto recovery = gpu.create_buffer<uint>(vis.capacity);
    auto visible_flags = gpu.create_buffer<uint>(vis.capacity);

    auto counts = vis.counts;
    auto raster_draw_args = gpu.create_buffer<uint>(8);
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

    auto clear = gpu.compile<1>([&]() {
        UInt i = dispatch_id().x;

        if_(i < pixels, [&] {
            vis.depth->write(i, FAR_DEPTH);
            vis.id->write(i, INVALID);
        });

        if_(i < np, [&] {
            pages.requests->write(i, 0u);
        });

        if_(i < 4u, [&] {
            counts->write(i, 0u);
        });
    });

    auto cull_shared_chunks = gpu.compile<1>([&](
        Float4 eye, Float4 fwd, Float4 right, Float4 up,
        Float streaming_radius)
    {
        UInt id = dispatch_id().x;
        if_(id >= uint(shared_cpu.chunk_bounds.size()), [&] { return_(); });
        Float4 bounds = shared_chunk_bounds->read(id);
        Bool visible = in_frustum(bounds, eye, fwd, right, up);
        if_(streaming_radius > 0.f, [&] {
            Float distance = length(bounds.xyz() - eye.xyz());
            if_(distance > streaming_radius + bounds.w, [&] {
                visible = false;
            });
        });
        shared_chunk_visible->write(id, cast<uint>(visible));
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
        Float lod_pixels)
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
            pages.requests->atomic(g.x).fetch_max(
                as<uint>(max(error, 1.f))
            );
        });
    });

    auto select_shared_groups = gpu.compile<1>([&](
        UInt depth, Float4 eye, Float4 fwd, Float4 right, Float4 up,
        Float lod_pixels)
    {
        UInt width = max(1u, uint(shared_cpu.max_groups_per_depth));
        UInt work = dispatch_id().x;
        UInt instance_id = work / width;
        UInt item = work % width;
        if_(instance_id >= uint(shared_cpu.instance_count), [&] { return_(); });

        UInt4 instance = shared_instances->read(instance_id);
        UInt4 mesh = shared_mesh_info->read(instance.x);
        UInt2 range = shared_mesh_group_ranges->read(
            instance.x * uint(shared_cpu.max_levels) + depth);
        if_(item >= range.y, [&] { return_(); });

        UInt local_group = shared_group_order->read(range.x + item);
        UInt group_id = mesh.x + local_group;
        UInt4 group = shared_groups->read(group_id);
        Float4 row0 = vis.transforms->read(instance_id * 3u + 0u);
        Float4 row1 = vis.transforms->read(instance_id * 3u + 1u);
        Float4 row2 = vis.transforms->read(instance_id * 3u + 2u);
        Float scale = shared_instance_scales->read(instance_id);
        Float4 bounds = transformed_sphere(
            shared_group_bounds->read(group_id), row0, row1, row2, scale);
        Bool in_chunk = shared_chunk_visible->read(instance.w) != 0u;
        Bool visible_group = in_chunk & in_frustum(bounds, eye, fwd, right, up);
        Float error = projected_error(
            bounds, shared_group_errors->read(group_id) * scale,
            eye, up, height);

        Bool want = (group.w == 0u) | (error > lod_pixels);
        Bool request = want & visible_group;
        for (auto i : dynamic_range(group.z)) {
            UInt parent = shared_parents->read(group.y + i);
            UInt parent_local = parent - mesh.x;
            if_(shared_active->read(instance.y + parent_local) == 0u, [&] {
                want = false;
            });
        }

        Bool resident = pages.table->read(group.x) != INVALID;
        shared_active->write(instance.y + local_group,
                             cast<uint>(want & resident));
        shared_group_visible->write(instance.y + local_group,
                                    cast<uint>(visible_group));
        if_(request, [&] {
            pages.requests->atomic(group.x).fetch_max(
                as<uint>(max(error, 1.f)));
        });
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
        if_(cone_culled, [&] { return_(); });

        UInt dst = counts->atomic(0u).fetch_add(1u);
        if_(dst < uint(vis.capacity), [&] {
            selected->write(dst, id);
        }).else_([&] {
            counts->atomic(3u).fetch_add(1u);
        });
    });

    auto select_shared_clusters = gpu.compile<1>([&](
        Float4 eye, Float4 fwd, Float4 right, Float4 up)
    {
        UInt width = max(1u, uint(shared_cpu.max_clusters_per_mesh));
        UInt work = dispatch_id().x;
        UInt instance_id = work / width;
        UInt local_cluster = work % width;
        if_(instance_id >= uint(shared_cpu.instance_count), [&] { return_(); });

        UInt4 instance = shared_instances->read(instance_id);
        UInt4 mesh = shared_mesh_info->read(instance.x);
        if_(local_cluster >= mesh.w, [&] { return_(); });
        UInt cluster_id = mesh.z + local_cluster;
        UInt4 cluster = shared_clusters->read(cluster_id);
        UInt local_group = cluster.z - mesh.x;
        UInt active_index = instance.y + local_group;
        if_((shared_active->read(active_index) == 0u) |
            (shared_group_visible->read(active_index) == 0u), [&] { return_(); });
        if_(cluster.w != INVALID, [&] {
            UInt refined_local = cluster.w - mesh.x;
            if_(shared_active->read(instance.y + refined_local) != 0u,
                [&] { return_(); });
        });

        Float4 row0 = vis.transforms->read(instance_id * 3u + 0u);
        Float4 row1 = vis.transforms->read(instance_id * 3u + 1u);
        Float4 row2 = vis.transforms->read(instance_id * 3u + 2u);
        Float scale = shared_instance_scales->read(instance_id);
        Float4 bounds = transformed_sphere(
            shared_cluster_bounds->read(cluster_id), row0, row1, row2, scale);
        if_(!in_frustum(bounds, eye, fwd, right, up), [&] { return_(); });

        Float4 cone = shared_cluster_cones->read(cluster_id);
        Float3 axis = transformed_axis(cone.xyz(), row0, row1, row2);
        Bool cone_culled = backface_cone_culled(
            bounds, cone, eye.xyz(), axis, instance.z != 0u);
        if_(cone_culled, [&] { return_(); });
        if_(pages.table->read(cluster.x) == INVALID, [&] { return_(); });

        UInt dst = counts->atomic(0u).fetch_add(1u);
        if_(dst < uint(vis.capacity), [&] {
            UInt4 info = shared_cluster_info->read(cluster_id);
            vis.clusters->write(dst, cluster);
            vis.cluster_info->write(dst,
                make_uint4(info.x, instance_id, info.z, info.y));
            vis.cluster_bounds->write(dst, bounds);
            selected->write(dst, dst);
        }).else_([&] {
            counts->atomic(3u).fetch_add(1u);
        });
    });

    auto args = gpu.compile<1>([&](
        IndirectDispatchBufferVar dispatch_args, UInt count_index)
    {
        dispatch_args.set_dispatch_count(1u);
        UInt count = min(counts->read(count_index), uint(vis.capacity));
        dispatch_args.set_kernel(0u, make_uint3(64u, 1u, 1u),
                                 make_uint3(max(count, 1u), 1u, 1u));
    });

    auto hzb_occludes = [&](auto &pyramid, UInt cid,
        Float4 eye, Float4 fwd, Float4 right, Float4 up)
    {
        Float4 b = vis.cluster_bounds->read(cid);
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
        return hidden;
    };

    auto build_raster_draw_args = gpu.compile<1>([&]() {
        UInt record = dispatch_id().x;
        if_(record < 2u, [&] {
            UInt base = record * 4u;
            raster_draw_args->write(base + 0u, LANES * 3u);
            raster_draw_args->write(base + 1u,
                min(counts->read(record + 1u), uint(vis.capacity)));
            raster_draw_args->write(base + 2u, 0u);
            raster_draw_args->write(base + 3u, 0u);
        });
    });

    auto hzb_base = gpu.compile<1>([&]() {
        UInt i = dispatch_id().x;
        hzb_current->write(i, vis.depth->read(i));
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
        Bool has_previous, Float4 eye, Float4 fwd, Float4 right, Float4 up)
    {
        UInt i = dispatch_id().x;
        if_(i >= min(counts->read(0u), uint(vis.capacity)), [&] { return_(); });
        UInt cid = selected->read(i);
        Bool hidden = false;
        if_(has_previous, [&] {
            hidden = hzb_occludes(hzb_previous, cid, eye, fwd, right, up);
        });
        visible_flags->write(i, cast<uint>(hidden));
        if_(!hidden, [&] {
            UInt dst = counts->atomic(1u).fetch_add(1u);
            visible->write(dst, cid);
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
        });
    });

    auto make_hardware_draw = [
        raster_shader, &pages, &vis, raster_draw_args,
        depth_attachment, mesh_format, raster_state, width, height
    ](const Buffer<uint> &list, uint args_record,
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

        auto launcher = raster_shader->launcher();
        auto bindings = raster_shader->bindings();
        for (uint i = 0u; i < bindings.size(); ++i) {
            const auto &binding = bindings[i];
            if (binding.kind == NativeShaderResourceKind::StructuredBuffer) {
                switch (binding.register_index) {
                    case 0u:
                        launcher.add_buffer_by_index(i, list.view(), Usage::READ);
                        break;
                    case 1u:
                        launcher.add_buffer_by_index(i, vis.clusters.view(), Usage::READ);
                        break;
                    case 2u:
                        launcher.add_buffer_by_index(i, vis.cluster_info.view(), Usage::READ);
                        break;
                    case 3u:
                        launcher.add_buffer_by_index(i, pages.table.view(), Usage::READ);
                        break;
                    case 4u:
                        launcher.add_buffer_by_index(i, pages.pool.view(), Usage::READ);
                        break;
                    case 5u:
                        launcher.add_buffer_by_index(i, vis.transforms.view(), Usage::READ);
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
                    case 7u:
                        launcher.add_buffer_by_index(i, vis.id.view(), Usage::READ_WRITE);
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
        return std::move(launcher).draw_indirect(
            std::move(scene), raster_draw_args.view(size_t(args_record) * 4u, 4u),
            mesh_format, Viewport{0u, 0u, width, height}, raster_state,
            &depth_attachment);
    };

#if NANITE_DEBUG_TIMING
    auto label_shader = [&](const char *name, uint64_t handle) {
        std::string query = "vk_timeline_label:shader:" +
            std::to_string(handle) + ":" + name;
        (void)gpu.query(luisa::string_view{query});
    };
    label_shader("NaniteClear", clear.handle());
    label_shader("NaniteCullChunks", cull_shared_chunks.handle());
    label_shader("NaniteTraverse", traverse.handle());
    label_shader("NaniteSelectGroups", select_groups.handle());
    label_shader("NaniteSelectClusters", select_clusters.handle());
    label_shader("NaniteSelectSharedGroups", select_shared_groups.handle());
    label_shader("NaniteSelectSharedClusters", select_shared_clusters.handle());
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
        shared_instances,
        shared_groups,
        shared_group_bounds,
        shared_group_errors,
        shared_parents,
        shared_clusters,
        shared_cluster_info,
        shared_cluster_bounds,
        shared_cluster_cones,
        shared_instance_scales,
        shared_chunk_bounds,
        shared_group_order,
        shared_mesh_group_ranges,
        shared_active,
        shared_group_visible,
        shared_chunk_visible,
        selected,
        visible,
        recovery,
        visible_flags,
        counts,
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

    return [=, &stream, &scene, &pages, &vis,
            history_valid = false](
        const nanite_camera &camera, float lod_pixels, float streaming_radius) mutable {
        (void)keep_alive;

        auto eye = f4(camera.position[0], camera.position[1], camera.position[2], camera.near_plane);
        auto fwd = f4(camera.forward[0], camera.forward[1], camera.forward[2]);
        auto right = f4(camera.right[0], camera.right[1], camera.right[2],
                        camera.tan_half_fov_y * float(width) / float(height));
        auto up = f4(camera.up[0], camera.up[1], camera.up[2], camera.tan_half_fov_y);

#if NANITE_DEBUG_TIMING
        const auto command_build_begin = debug_clock::now();
#endif
        CommandList commands;

        commands << depth_attachment.clear(1.f);
        commands << clear().dispatch(
            std::max({pixels, np, 4u})
        );

        if (shared) {
            if (shared_chunk_count)
                commands << cull_shared_chunks(
                    eye, fwd, right, up, streaming_radius
                ).dispatch(shared_chunk_count);
            for (uint depth = shared_max_levels; depth > 0u; --depth) {
                if (shared_group_work)
                    commands << select_shared_groups(
                        depth - 1u, eye, fwd, right, up, lod_pixels
                    ).dispatch(shared_group_work);
            }
            if (shared_cluster_work)
                commands << select_shared_clusters(
                    eye, fwd, right, up
                ).dispatch(shared_cluster_work);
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
                        it->offset, eye, up, lod_pixels
                    ).dispatch(it->count);
            }

            commands << select_clusters(
                eye, fwd, right, up
            ).dispatch(nc);
        }

        commands << args(indirect, 0u).dispatch(1u);
        commands << hzb_cull(
            history_valid, eye, fwd, right, up
        ).dispatch(indirect, 0u, 1u);
        commands << build_raster_draw_args().dispatch(2u);
        commands << make_hardware_draw(visible, 0u, camera);
        commands << hzb_base().dispatch(pixels);
        for (uint i = 1; i < mip_count; ++i)
        {
            commands << hzb_reduce(i).dispatch(
                mip_cpu[i].y, mip_cpu[i].z
            );
        }

        commands << args(indirect, 0u).dispatch(1u);
        commands << hzb_recovery(
            eye, fwd, right, up
        ).dispatch(indirect, 0u, 1u);
        commands << build_raster_draw_args().dispatch(2u);
        commands << make_hardware_draw(recovery, 1u, camera);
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
        stream << commands.commit();
        history_valid = true;
#if NANITE_DEBUG_TIMING
        if (timings)
            timings->cpu_stream_submit_ms = debug_elapsed_ms(stream_submit_begin);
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
};

struct nanite_renderer {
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
    std::function<void(const nanite_camera &, float, float)> dispatch;
    bool rendered = false;

    nanite_renderer(std::shared_ptr<nanite_detail::Scene> s,
                    luisa::compute::Device &gpu, luisa::compute::Stream &st,
                    nanite_config c, bool shared)
        : scene(std::move(s)), stream(st), config(c),
          pages(*scene, gpu, st, c.page_pool_mib),
          vis(*scene, gpu, st, c.width * c.height,
              shared ? c.visible_cluster_capacity : 0u,
              shared ? nanite_detail::shared_instance_count(*scene) : 0u),
          dispatch(nanite_detail::setup(*scene, gpu, st, c, pages, vis
#if NANITE_DEBUG_TIMING
              , &debug_timings
#endif
          ))
    {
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
                    for (const auto &instance : chunk.instances)
                        account_instance(instance.mesh);
            } else {
                for (const auto &instance : scene->benchmark_instances)
                    account_instance(instance.mesh);
            }
        }
#endif
    }
};

extern "C" {

const char *nanite_error(void) { return nanite_detail::error; }

nanite_config nanite_default_config(void)
{
    return {1280u, 720u, 64u, 1.f, 1'048'576u, 0.f};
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
            scene->data->assets.push_back(cluster(*mesh, *scene->data));
            scene->data->shared_mesh_usage.push_back(0u);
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
        *info = {
            chunk.instances.size(),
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
                 {s.lo.x, s.lo.y, s.lo.z}, {s.hi.x, s.hi.y, s.hi.z}};
        return 1;
    });
}

nanite_renderer *nanite_create(nanite_scene *scene, void *device, void *stream,
                               const nanite_config *config)
{
    using namespace nanite_detail;
    return checked<nanite_renderer *>(nullptr, [&] {
        require(scene && !scene->failed && device && stream, "Invalid Nanite initialization");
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
        size_t root_pool_mib = required_root_pool_mib(*scene->data);
        if (root_pool_mib > 4096u)
            throw std::runtime_error(
                "Root geometry requires " + std::to_string(root_pool_mib) +
                " MiB; the maximum supported page pool is 4096 MiB");
        c.page_pool_mib = std::max(c.page_pool_mib,
                                   static_cast<uint32_t>(root_pool_mib));
        auto r = std::make_unique<nanite_renderer>(scene->data,
            *static_cast<lcompute::Device *>(device),
            *static_cast<lcompute::Stream *>(stream), c, shared);
        scene->data->spatial_chunks.clear();
        scene->sealed = true;
        return r.release();
    });
}

void nanite_destroy(nanite_renderer *renderer)
{
    if (renderer) {
        renderer->stream << luisa::compute::synchronize();
        delete renderer;
    }
}

void nanite_set_lod_pixels(nanite_renderer *renderer, float pixels)
{
    if (renderer && std::isfinite(pixels) && pixels > 0.f)
        renderer->config.lod_pixels = pixels;
}

void nanite_set_streaming_radius(nanite_renderer *renderer, float radius)
{
    if (renderer && std::isfinite(radius) && radius >= 0.f)
        renderer->config.streaming_radius = radius;
}

int nanite_render(nanite_renderer *renderer, const nanite_camera *camera)
{
    using namespace nanite_detail;
    return checked<int>(0, [&] {
        require(renderer && camera, "Invalid renderer or camera");
#if NANITE_DEBUG_TIMING
        const auto render_begin = debug_clock::now();
        const uint64_t frame = renderer->debug_timings.frame + 1u;
        renderer->debug_timings = {};
        renderer->debug_timings.frame = frame;
        renderer->debug_timings.indexed_reference_draws =
            renderer->indexed_reference_draws;
        renderer->debug_timings.indexed_reference_triangles =
            renderer->indexed_reference_triangles;
#endif
        require(std::isfinite(camera->near_plane) && camera->near_plane > 0.f &&
                std::isfinite(camera->tan_half_fov_y) && camera->tan_half_fov_y > 0.f,
                "Invalid projection");
        for (int i = 0; i < 3; ++i)
            require(std::isfinite(camera->position[i]) && std::isfinite(camera->forward[i]) &&
                    std::isfinite(camera->right[i]) && std::isfinite(camera->up[i]), "Invalid camera");
        renderer->dispatch(*camera, renderer->config.lod_pixels,
                           renderer->config.streaming_radius);
#if NANITE_DEBUG_TIMING
        renderer->debug_timings.cpu_render_api_ms =
            debug_elapsed_ms(render_begin);
#endif
        renderer->rendered = true;
        return 1;
    });
}

int nanite_service(nanite_renderer *renderer)
{
    using namespace nanite_detail;
    return checked<int>(0, [&] {
        require(renderer && renderer->rendered, "Render before servicing pages");
#if NANITE_DEBUG_TIMING
        const auto service_begin = debug_clock::now();
        std::array<uint, 4> gpu_counts{};
        renderer->pages.service(&renderer->vis.counts, gpu_counts.data());
        renderer->debug_timings.selected_clusters = std::min(
            gpu_counts[0], renderer->vis.capacity);
        renderer->debug_timings.initial_visible_clusters = gpu_counts[1];
        renderer->debug_timings.recovered_clusters = gpu_counts[2];
        renderer->debug_timings.cluster_overflow = gpu_counts[3];
        renderer->debug_timings.requested_pages = static_cast<uint32_t>(
            std::count_if(renderer->pages.priority.begin(),
                          renderer->pages.priority.end(),
                          [](uint priority) { return priority != 0u; }));
        renderer->debug_timings.cpu_page_service_ms =
            debug_elapsed_ms(service_begin);
#else
        renderer->pages.service();
#endif
        renderer->rendered = false;
        return 1;
    });
}

nanite_buffers nanite_get_buffers(nanite_renderer *r)
{
    if (!r) return {};
    return {&r->vis.depth, &r->vis.id, &r->vis.clusters, &r->vis.cluster_info,
            &r->vis.transforms, &r->vis.colors, &r->pages.pool, &r->pages.table,
            r->config.width, r->config.height};
}

#if NANITE_DEBUG_TIMING
int nanite_get_debug_timings(const nanite_renderer *renderer,
                             nanite_debug_timings *timings)
{
    using namespace nanite_detail;
    return checked<int>(0, [&] {
        require(renderer && timings, "Invalid renderer or timing output");
        *timings = renderer->debug_timings;
        return 1;
    });
}
#endif

} // extern "C"
#endif /* NANITE_IMPLEMENTATION */
