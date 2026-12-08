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
#include <meshoptimizer.h>
#define CLUSTERLOD_IMPLEMENTATION
#include "meshoptimizer/demo/clusterlod.h"
#undef CLUSTERLOD_IMPLEMENTATION

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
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
using luisa::uint4;
using luisa::uint;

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

    std::vector<uint4> groups;
    std::vector<float4> group_bounds;
    std::vector<float> group_errors;
    std::vector<uint> parents;

    std::vector<uint4> nodes;
    std::vector<float4> node_bounds;

    std::vector<std::vector<uint>> node_levels;
    std::vector<std::vector<uint>> group_levels;

    std::vector<float4> transforms;
    std::vector<float4> colors;

    float3 lo = luisa::make_float3(1.e30f);
    float3 hi = luisa::make_float3(-1.e30f);

    size_t source_triangles = 0;
    size_t stored_triangles = 0;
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

static uint4 u4(uint x, uint y = 0, uint z = 0, uint w = 0)
{
    return luisa::make_uint4(x, y, z, w);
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

            a.clusters.push_back({
                c.bounds,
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

    void service()
    {
        stream << requests.copy_to(priority.data())
                     << lcompute::synchronize();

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

    lcompute::Buffer<uint4> clusters;
    lcompute::Buffer<uint4> cluster_info;
    lcompute::Buffer<float4> cluster_bounds;

    lcompute::Buffer<float4> transforms;
    lcompute::Buffer<float4> colors;
    uint capacity;

    Visibility(const Scene &s, lcompute::Device &gpu, lcompute::Stream &stream,
               uint pixels, uint shared_capacity = 0u) :
        depth(gpu.create_buffer<uint>(pixels)),
        id(gpu.create_buffer<uint>(pixels)),
        clusters(gpu.create_buffer<uint4>(std::max<size_t>(1u,
            shared_capacity ? shared_capacity : s.clusters.size()))),
        cluster_info(gpu.create_buffer<uint4>(std::max<size_t>(1u,
            shared_capacity ? shared_capacity : s.cluster_info.size()))),
        cluster_bounds(gpu.create_buffer<float4>(std::max<size_t>(1u,
            shared_capacity ? shared_capacity : s.cluster_bounds.size()))),
        transforms(gpu.create_buffer<float4>(std::max<size_t>(3u,
            size_t(shared_capacity ? shared_capacity : s.transforms.size() / 3u) * 3u))),
        colors(gpu.create_buffer<float4>(std::max<size_t>(1u,
            shared_capacity ? shared_capacity : s.colors.size()))),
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

static lcompute::Float2 project(
    lcompute::Float3 p,
    lcompute::Float4 right,
    lcompute::Float4 up,
    uint width, uint height)
{
    using namespace lcompute;

    return make_float2(
        (p.x / (p.z*right.w)*.5f+.5f)*float(width),
        (.5f-p.y / (p.z*up.w)*.5f)*float(height)
    );
}

static lcompute::Float edge(
    lcompute::Float2 a,
    lcompute::Float2 b,
    lcompute::Float2 p)
{
    return (b.x-a.x)*(p.y-a.y) -
           (b.y-a.y)*(p.x-a.x);
}

static lcompute::Float3 world_vertex(
    lcompute::UInt4 v,
    lcompute::Float4 r0,
    lcompute::Float4 r1,
    lcompute::Float4 r2)
{
    using namespace lcompute;

    Float4 p = make_float4(
        as<float>(v.x),
        as<float>(v.y),
        as<float>(v.z),
        1.f
    );

    return make_float3(
        dot(p, r0),
        dot(p, r1),
        dot(p, r2)
    );
}

struct SharedDrawData {
    std::vector<uint4> clusters;
    std::vector<uint4> cluster_info;
    std::vector<float4> cluster_bounds;
    std::vector<float4> transforms;
    std::vector<float4> colors;
    std::vector<uint> large;
    std::vector<uint> small;
    std::vector<uint> page_requests;
    std::vector<uint> selected_clusters;
    std::vector<std::pair<float, uint>> chunk_order;
};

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

static bool sphere_in_camera(
    const nanite_camera &camera, float4 sphere,
    uint width, uint height)
{
    float dx = sphere.x - camera.position[0];
    float dy = sphere.y - camera.position[1];
    float dz = sphere.z - camera.position[2];
    float x = dx * camera.right[0] + dy * camera.right[1] + dz * camera.right[2];
    float y = dx * camera.up[0] + dy * camera.up[1] + dz * camera.up[2];
    float z = dx * camera.forward[0] + dy * camera.forward[1] + dz * camera.forward[2];
    float tan_y = camera.tan_half_fov_y;
    float tan_x = tan_y * float(width) / float(height);
    float radius = sphere.w;

    return z + radius >= camera.near_plane &&
        std::abs(x) <= z * tan_x + radius * std::sqrt(1.f + tan_x * tan_x) &&
        std::abs(y) <= z * tan_y + radius * std::sqrt(1.f + tan_y * tan_y);
}

static float projected_error_cpu(
    float4 sphere, float error, const nanite_camera &camera, uint height)
{
    float dx = sphere.x - camera.position[0];
    float dy = sphere.y - camera.position[1];
    float dz = sphere.z - camera.position[2];
    float distance = std::sqrt(dx * dx + dy * dy + dz * dz) - sphere.w;
    return std::min(error / std::max(distance, camera.near_plane), 1.e30f) *
           (float(height) * .5f / camera.tan_half_fov_y);
}

static float projected_radius_cpu(
    float4 sphere, const nanite_camera &camera, uint height)
{
    float dx = sphere.x - camera.position[0];
    float dy = sphere.y - camera.position[1];
    float dz = sphere.z - camera.position[2];
    float z = dx * camera.forward[0] + dy * camera.forward[1] +
              dz * camera.forward[2];
    return sphere.w / std::max(z - sphere.w, camera.near_plane) *
           (float(height) * .5f / camera.tan_half_fov_y);
}

static void select_shared_clusters(
    SharedDrawData &draw, std::vector<uint8_t> &active,
    const Scene &scene, const Residency &pages, const nanite_camera &camera,
    const nanite_config &config, float streaming_radius, uint capacity)
{
    draw.clusters.clear();
    draw.cluster_info.clear();
    draw.cluster_bounds.clear();
    draw.transforms.clear();
    draw.colors.clear();
    draw.large.clear();
    draw.small.clear();
    draw.selected_clusters.clear();
    draw.chunk_order.clear();
    draw.page_requests.assign(scene.pages.size(), 0u);
    active.clear();

    for (uint chunk_id = 0u; chunk_id < scene.chunks.size(); ++chunk_id)
    {
        const auto &chunk = scene.chunks[chunk_id];
        if (!chunk.has_bounds) continue;

        float3 center = (chunk.lo + chunk.hi) * .5f;
        float3 extent = (chunk.hi - chunk.lo) * .5f;
        float4 chunk_sphere = f4(
            center.x, center.y, center.z,
            std::sqrt(extent.x * extent.x +
                      extent.y * extent.y +
                      extent.z * extent.z)
        );

        if (!sphere_in_camera(camera, chunk_sphere, config.width, config.height))
            continue;

        float dx = center.x - camera.position[0];
        float dy = center.y - camera.position[1];
        float dz = center.z - camera.position[2];
        float distance_squared = dx * dx + dy * dy + dz * dz;
        if (streaming_radius > 0.f) {
            float reach = streaming_radius + chunk_sphere.w;
            if (distance_squared > reach * reach)
                continue;
        }
        draw.chunk_order.emplace_back(distance_squared, chunk_id);
    }

    std::sort(draw.chunk_order.begin(), draw.chunk_order.end(),
        [](const auto &a, const auto &b) {
            return a.first == b.first ? a.second < b.second : a.first < b.first;
        });

    for (const auto &[chunk_distance, chunk_id] : draw.chunk_order)
    {
        if (draw.clusters.size() == capacity) break;
        (void)chunk_distance;
        const auto &chunk = scene.chunks[chunk_id];
        for (const auto &instance : chunk.instances)
        {
            if (draw.clusters.size() == capacity) break;
            if (!sphere_in_camera(camera, instance.bounds,
                                  config.width, config.height))
                continue;

            if (streaming_radius > 0.f) {
                float dx = instance.bounds.x - camera.position[0];
                float dy = instance.bounds.y - camera.position[1];
                float dz = instance.bounds.z - camera.position[2];
                float reach = streaming_radius + instance.bounds.w;
                if (dx * dx + dy * dy + dz * dz > reach * reach)
                    continue;
            }

            const auto &asset = scene.assets[instance.mesh];
            float transform[16];
            unpack_transform(instance, transform);
            float scale = transform_scale(transform);
            if (!std::isfinite(scale) || scale <= 0.f) continue;

            active.assign(asset.groups.size(), 0u);
            for (auto level = asset.group_levels.rbegin();
                 level != asset.group_levels.rend(); ++level)
            {
                for (uint group_id : *level)
                {
                    const auto &group = asset.groups[group_id];
                    float4 bounds = world_sphere(group.simplified, transform, scale);
                    bool visible = sphere_in_camera(
                        camera, bounds, config.width, config.height);
                    float error = world_error(group.simplified.error, scale);
                    float projected_error = projected_error_cpu(
                        bounds, error, camera, config.height);
                    bool want = group.depth == 0u ||
                        projected_error > config.lod_pixels;

                    for (uint parent : asset.parents[group_id])
                        if (!active[parent]) {
                            want = false;
                            break;
                        }

                    uint page = asset.page_base + group_id;
                    bool resident = page < pages.offsets.size() &&
                        pages.offsets[page] != INVALID;
                    active[group_id] = uint8_t(want && resident);

                    if (want && visible) {
                        uint priority = bits(std::max(projected_error, 1.f));
                        draw.page_requests[page] = std::max(
                            draw.page_requests[page], priority);
                    }
                }
            }

            size_t remaining = capacity - draw.clusters.size();
            draw.selected_clusters.clear();
            bool exceeds_capacity = false;
            for (uint cluster_id = 0u; cluster_id < asset.clusters.size(); ++cluster_id)
            {
                const auto &cluster = asset.clusters[cluster_id];
                if (!active[cluster.page]) continue;
                if (cluster.refined != INVALID && active[cluster.refined])
                    continue;

                float4 bounds = world_sphere(cluster.bounds, transform, scale);
                if (!sphere_in_camera(camera, bounds, config.width, config.height))
                    continue;

                draw.selected_clusters.push_back(cluster_id);
                if (draw.selected_clusters.size() > remaining) {
                    exceeds_capacity = true;
                    break;
                }
            }

            if (exceeds_capacity) continue;

            uint transform_id = INVALID;
            for (uint cluster_id : draw.selected_clusters)
            {
                const auto &cluster = asset.clusters[cluster_id];
                float4 bounds = world_sphere(cluster.bounds, transform, scale);

                if (transform_id == INVALID) {
                    transform_id = narrow(draw.colors.size());
                    for (int row = 0; row < 3; ++row)
                        draw.transforms.push_back(f4(
                            instance.transform[row * 4 + 0],
                            instance.transform[row * 4 + 1],
                            instance.transform[row * 4 + 2],
                            instance.transform[row * 4 + 3]
                        ));
                    draw.colors.push_back(asset.color);
                }

                uint candidate = narrow(draw.clusters.size());
                draw.clusters.push_back(u4(
                    asset.page_base + cluster.page,
                    cluster.local,
                    INVALID,
                    INVALID
                ));
                draw.cluster_info.push_back(u4(
                    cluster.triangles,
                    transform_id,
                    uint(asset.groups[cluster.page].depth),
                    asset.material
                ));
                draw.cluster_bounds.push_back(bounds);

                if (projected_radius_cpu(bounds, camera, config.height) >= 24.f)
                    draw.large.push_back(candidate);
                else
                    draw.small.push_back(candidate);
            }

            if (draw.clusters.size() == capacity)
                break;
        }
    }
}

static bool has_shared_instances(const Scene &scene)
{
    for (const auto &chunk : scene.chunks)
        if (!chunk.instances.empty()) return true;
    return false;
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
    Visibility &vis)
{
    using namespace lcompute;

    const uint width = config.width, height = config.height;
    const nanite_config config_value = config;
    const uint pixels = width * height;

    uint nc = narrow(scene.clusters.size());
    uint ng = narrow(scene.groups.size());
    uint nn = narrow(scene.nodes.size());
    uint np = narrow(scene.pages.size());
    const bool shared = has_shared_instances(scene);

    if (nc > 64u * 65535u)
        throw std::runtime_error("Dispatch capacity exceeded");

    auto cluster_bounds = vis.cluster_bounds;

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

    auto large = gpu.create_buffer<uint>(vis.capacity);
    auto small = gpu.create_buffer<uint>(vis.capacity);
    auto visible = gpu.create_buffer<uint>(vis.capacity);

    auto counts = gpu.create_buffer<uint>(3);

    auto indirect = gpu.create_indirect_dispatch_buffer(3);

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
    auto hzb = gpu.create_buffer<uint>(offset);

    auto clear = gpu.compile<1>([&]() {
        UInt i = dispatch_id().x;

        if_(i < pixels, [&] {
            vis.depth->write(i, FAR_DEPTH);
            vis.id->write(i, INVALID);
        });

        if_(i < np, [&] {
            pages.requests->write(i, 0u);
        });

        if_(i < 3u, [&] {
            counts->write(i, 0u);
        });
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

    auto select_clusters = gpu.compile<1>([&](
        Float4 eye,
        Float4 fwd,
        Float4 right,
        Float4 up)
    {
        UInt id = dispatch_id().x;
        UInt4 c = vis.clusters->read(id);

        if_(
            (active->read(c.z) == 0u) |
            (group_visible->read(c.z) == 0u),
            [&] { return_(); }
        );

        if_(c.w != INVALID, [&] {
            if_(active->read(c.w) != 0u, [&] {
                return_();
            });
        });

        Float4 b = cluster_bounds->read(id);

        if_(!in_frustum(b, eye, fwd, right, up), [&] {
            return_();
        });

        Float3 p = view_point(
            b.xyz(), eye, fwd, right, up
        );

        Float projected_pixels =
            b.w / max(p.z-b.w, eye.w) *
            (float(height)*.5f / up.w);

        if_(projected_pixels >= 24.f, [&] {
            UInt i = counts->atomic(0u).fetch_add(1u);
            large->write(i, id);
        }).else_([&] {
            UInt i = counts->atomic(1u).fetch_add(1u);
            small->write(i, id);
        });
    });

    auto args = gpu.compile<1>([&](
        IndirectDispatchBufferVar args)
    {
        args.set_dispatch_count(3u);

        for (uint i = 0; i < 3u; ++i)
        {
            UInt count = counts->read(i);

            args.set_kernel(
                i,
                make_uint3(64u, 1u, 1u),
                make_uint3(
                    LANES * 64u,
                    max((count+63u)/64u, 1u),
                    1u
                )
            );
        }
    });

    auto raster = gpu.compile<2>([&](
        BufferUInt list,
        UInt count_index,
        UInt phase,
        Float4 eye,
        Float4 fwd,
        Float4 right,
        Float4 up)
    {
        set_block_size(64u, 1u, 1u);

        UInt2 tid = dispatch_id().xy();

        UInt item = tid.y*64u + tid.x/LANES;
        UInt tri = tid.x % LANES;

        if_(item >= counts->read(count_index), [&] {
            return_();
        });

        UInt cid = list.read(item);

        UInt4 c = vis.clusters->read(cid);
        UInt4 info = vis.cluster_info->read(cid);

        if_(tri >= info.x, [&] {
            return_();
        });

        UInt slot = pages.table->read(c.x);

        if_(slot == INVALID, [&] {
            return_();
        });

        UInt base = (slot+c.y) * WORDS_PER_CLUSTER;
        UInt packed = pages.pool->read(base+tri).w;

        Float4 r0 = vis.transforms->read(info.y*3u);
        Float4 r1 = vis.transforms->read(info.y*3u+1u);
        Float4 r2 = vis.transforms->read(info.y*3u+2u);

        ArrayFloat3<3> v;

        for (uint i = 0; i < 3u; ++i)
        {
            UInt vi = (packed >> (8u*i)) & 255u;

            v[i] = view_point(
                world_vertex(
                    pages.pool->read(base+vi),
                    r0, r1, r2
                ),
                eye, fwd, right, up
            );
        }

        ArrayFloat3<4> poly;
        UInt n = 0u;

        for (uint i = 0; i < 3u; ++i)
        {
            Float3 a = v[i];
            Float3 b = v[(i+1u)%3u];

            Bool ina = a.z >= eye.w;
            Bool inb = b.z >= eye.w;

            if_(ina, [&] {
                poly[n] = a;
                n += 1u;
            });

            if_(ina != inb, [&] {
                Float t = (eye.w-a.z) / (b.z-a.z);

                Float3 q = a + (b-a)*t;

                q.z = eye.w;

                poly[n] = q;
                n += 1u;
            });
        }

        if_(n < 3u, [&] {
            return_();
        });

        for (auto k : dynamic_range(1u, n-1u))
        {
            Float3 a = poly[0u];
            Float3 b = poly[k];
            Float3 cpos = poly[k+1u];

            Float2 pa = project(a, right, up, width, height);
            Float2 pb = project(b, right, up, width, height);
            Float2 pc = project(cpos, right, up, width, height);

            Float area = edge(pa, pb, pc);

            if_(abs(area) > 1.e-12f, [&] {
                Float2 lo = max(
                    floor(min(pa, min(pb, pc))),
                    make_float2(0.f)
                );

                Float2 hi = min(
                    ceil(max(pa, max(pb, pc))),
                    make_float2(float(width), float(height))
                );

                Int x0 = cast<int>(
                    clamp(lo.x, 0.f, float(width))
                );

                Int x1 = cast<int>(
                    clamp(hi.x, 0.f, float(width))
                );

                Int y0 = cast<int>(
                    clamp(lo.y, 0.f, float(height))
                );

                Int y1 = cast<int>(
                    clamp(hi.y, 0.f, float(height))
                );

                for (auto y : dynamic_range(y0, y1))
                {
                    for (auto x : dynamic_range(x0, x1))
                    {
                        Float2 p = make_float2(
                            cast<float>(x)+.5f,
                            cast<float>(y)+.5f
                        );

                        Float wa = edge(pb, pc, p) / area;
                        Float wb = edge(pc, pa, p) / area;
                        Float wc = edge(pa, pb, p) / area;

                        if_(
                            (wa >= 0.f) &
                            (wb >= 0.f) &
                            (wc >= 0.f),
                            [&]
                        {
                            Float inv =
                                wa/a.z + wb/b.z + wc/cpos.z;

                            if_(inv > 0.f, [&] {
                                UInt d = as<uint>(1.f/inv);

                                UInt pixel =
                                    cast<uint>(y)*width +
                                    cast<uint>(x);

                                if_(phase == 0u, [&] {
                                    vis.depth->atomic(pixel)
                                        .fetch_min(d);
                                }).else_([&] {
                                    if_(d == vis.depth->read(pixel), [&] {
                                        vis.id->atomic(pixel).fetch_min(
                                            cid*LANES + tri
                                        );
                                    });
                                });
                            });
                        });
                    }
                }
            });
        }
    });

    auto hzb_base = gpu.compile<1>([&]() {
        UInt i = dispatch_id().x;

        hzb->write(i, vis.depth->read(i));
    });

    auto hzb_reduce = gpu.compile<2>([&](UInt level) {
        UInt4 src = mip_info->read(level-1u);
        UInt4 dst = mip_info->read(level);

        UInt2 xy = dispatch_id().xy();

        UInt value = 0u;

        for (uint y = 0; y < 2u; ++y)
        {
            for (uint x = 0; x < 2u; ++x)
            {
                UInt2 p = xy*2u + make_uint2(x, y);

                if_((p.x < src.y) & (p.y < src.z), [&] {
                    value = max(
                        value,
                        hzb->read(src.x+p.y*src.y+p.x)
                    );
                });
            }
        }

        hzb->write(
            dst.x+xy.y*dst.y+xy.x,
            value
        );
    });

    auto occlusion = gpu.compile<1>([&](
        Float4 eye,
        Float4 fwd,
        Float4 right,
        Float4 up)
    {
        UInt i = dispatch_id().x;

        if_(i >= counts->read(1u), [&] {
            return_();
        });

        UInt cid = small->read(i);

        Float4 b = cluster_bounds->read(cid);
        Float3 p = view_point(b.xyz(), eye, fwd, right, up);

        Float nearz = p.z-b.w;
        Float farz = p.z+b.w;

        Bool hidden = false;

        if_(nearz > eye.w, [&] {
            Float xmin = p.x-b.w;
            Float xmax = p.x+b.w;

            Float ymin = p.y-b.w;
            Float ymax = p.y+b.w;

            Float l = min(xmin/nearz, xmin/farz)/right.w;
            Float r = max(xmax/nearz, xmax/farz)/right.w;

            Float bottom = min(ymin/nearz, ymin/farz)/up.w;
            Float top = max(ymax/nearz, ymax/farz)/up.w;

            Float2 lo = make_float2(
                (l*.5f+.5f)*float(width),
                (.5f-top*.5f)*float(height)
            );

            Float2 hi = make_float2(
                (r*.5f+.5f)*float(width),
                (.5f-bottom*.5f)*float(height)
            );

            UInt2 a = cast<uint2>(clamp(
                floor(lo)-1.f,
                make_float2(0.f),
                make_float2(float(width-1), float(height-1))
            ));

            UInt2 z = cast<uint2>(clamp(
                ceil(hi)+1.f,
                make_float2(0.f),
                make_float2(float(width-1), float(height-1))
            ));

            UInt extent = max(z.x-a.x, z.y-a.y)+1u;

            UInt level = 0u;

            for (auto j : dynamic_range(1u, mip_count))
            {
                if_(mip_info->read(level).w < extent, [&] {
                    level = j;
                });
            }

            UInt4 m = mip_info->read(level);

            UInt2 x = a/m.w;
            UInt2 y = z/m.w;

            UInt farthest = 0u;

            for (auto yy : dynamic_range(x.y, y.y+1u))
            {
                for (auto xx : dynamic_range(x.x, y.x+1u))
                {
                    farthest = max(
                        farthest,
                        hzb->read(m.x+yy*m.y+xx)
                    );
                }
            }

            Float margin = max(
                nearz*1.e-4f,
                eye.w*1.e-3f
            );

            hidden = nearz > as<float>(farthest)+margin;
        });

        if_(!hidden, [&] {
            UInt dst = counts->atomic(2u).fetch_add(1u);

            visible->write(dst, cid);
        });
    });

    auto keep_alive = std::tuple{
        cluster_bounds,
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
        large,
        small,
        visible,
        counts,
        mip_info,
        hzb
    };

    return [=, &stream, &scene, &pages, &vis,
            shared_draw = SharedDrawData{},
            shared_active = std::vector<uint8_t>{}](
        const nanite_camera &camera, float lod_pixels, float streaming_radius) mutable {
        (void)keep_alive;

        auto eye = f4(camera.position[0], camera.position[1], camera.position[2], camera.near_plane);
        auto fwd = f4(camera.forward[0], camera.forward[1], camera.forward[2]);
        auto right = f4(camera.right[0], camera.right[1], camera.right[2],
                        camera.tan_half_fov_y * float(width) / float(height));
        auto up = f4(camera.up[0], camera.up[1], camera.up[2], camera.tan_half_fov_y);

        uint occlusion_count = nc;
        uint frame_counts[3] = {};
        if (shared) {
            select_shared_clusters(
                shared_draw, shared_active, scene, pages, camera,
                config_value, streaming_radius, vis.capacity);
            frame_counts[0] = narrow(shared_draw.large.size());
            frame_counts[1] = narrow(shared_draw.small.size());
            occlusion_count = std::max(1u, frame_counts[1]);
        }

        CommandList commands;

        commands << clear().dispatch(
            std::max({pixels, np, 3u})
        );

        if (shared) {
            if (!shared_draw.clusters.empty()) {
                size_t count = shared_draw.clusters.size();
                commands << vis.clusters.view(0u, count).copy_from(
                    shared_draw.clusters.data());
                commands << vis.cluster_info.view(0u, count).copy_from(
                    shared_draw.cluster_info.data());
                commands << vis.cluster_bounds.view(0u, count).copy_from(
                    shared_draw.cluster_bounds.data());
            }
            if (!shared_draw.transforms.empty())
                commands << vis.transforms.view(0u, shared_draw.transforms.size()).copy_from(
                    shared_draw.transforms.data());
            if (!shared_draw.colors.empty())
                commands << vis.colors.view(0u, shared_draw.colors.size()).copy_from(
                    shared_draw.colors.data());
            if (!shared_draw.large.empty())
                commands << large.view(0u, shared_draw.large.size()).copy_from(
                    shared_draw.large.data());
            if (!shared_draw.small.empty())
                commands << small.view(0u, shared_draw.small.size()).copy_from(
                    shared_draw.small.data());

            commands << counts.copy_from(frame_counts);
            commands << pages.requests.copy_from(shared_draw.page_requests.data());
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

        commands << args(indirect).dispatch(1u);

        commands << raster(
            large, 0u, 0u, eye, fwd, right, up
        ).dispatch(indirect, 0u, 1u);

        commands << hzb_base().dispatch(pixels);

        for (uint i = 1; i < mip_count; ++i)
        {
            commands << hzb_reduce(i).dispatch(
                mip_cpu[i].y, mip_cpu[i].z
            );
        }

        commands << occlusion(
            eye, fwd, right, up
        ).dispatch(occlusion_count);

        commands << args(indirect).dispatch(1u);

        commands << raster(
            visible, 2u, 0u, eye, fwd, right, up
        ).dispatch(indirect, 2u, 1u);

        commands << raster(
            large, 0u, 1u, eye, fwd, right, up
        ).dispatch(indirect, 0u, 1u);

        commands << raster(
            visible, 2u, 1u, eye, fwd, right, up
        ).dispatch(indirect, 2u, 1u);

        stream << commands.commit();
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
    std::function<void(const nanite_camera &, float, float)> dispatch;
    bool rendered = false;

    nanite_renderer(std::shared_ptr<nanite_detail::Scene> s,
                    luisa::compute::Device &gpu, luisa::compute::Stream &st,
                    nanite_config c, bool shared)
        : scene(std::move(s)), stream(st), config(c),
          pages(*scene, gpu, st, c.page_pool_mib),
          vis(*scene, gpu, st, c.width * c.height,
              shared ? c.visible_cluster_capacity : 0u),
          dispatch(nanite_detail::setup(*scene, gpu, st, c, pages, vis))
    {}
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
            instance(*scene->data, scene->data->assets[mesh_id], transform);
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
        require(std::isfinite(camera->near_plane) && camera->near_plane > 0.f &&
                std::isfinite(camera->tan_half_fov_y) && camera->tan_half_fov_y > 0.f,
                "Invalid projection");
        for (int i = 0; i < 3; ++i)
            require(std::isfinite(camera->position[i]) && std::isfinite(camera->forward[i]) &&
                    std::isfinite(camera->right[i]) && std::isfinite(camera->up[i]), "Invalid camera");
        renderer->dispatch(*camera, renderer->config.lod_pixels,
                           renderer->config.streaming_radius);
        renderer->rendered = true;
        return 1;
    });
}

int nanite_service(nanite_renderer *renderer)
{
    using namespace nanite_detail;
    return checked<int>(0, [&] {
        require(renderer && renderer->rendered, "Render before servicing pages");
        renderer->pages.service();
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

} // extern "C"
#endif /* NANITE_IMPLEMENTATION */
