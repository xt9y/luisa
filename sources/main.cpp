#include "luisa/core/basic_types.h"
#include "luisa/dsl/builtin.h"
#include "luisa/dsl/resource.h"
#include "sources/init.h"
#include <luisa/gui/imgui_window.h>
#include <imgui.h>
#include <cstdio>
#include <exception>

#define CGLTF_IMPLEMENTATION
#include "cgltf/cgltf.h"
#include <chrono>
#include <memory>
#include <stdexcept>
#ifdef _WIN32
#include <windows.h>
#else
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#endif

#include <meshoptimizer.h>
#define CLUSTERLOD_IMPLEMENTATION
#include "meshoptimizer/demo/clusterlod.h"
#include <vector>
#include <algorithm>
#include <numeric>
#include <luisa/dsl/syntax.h>
#include <bit>
#include <cmath>
#include <limits>
#include <tuple>
#include <cstdint>

namespace lcompute = luisa::compute;

using luisa::float2;
using luisa::float3;
using luisa::float4;
using luisa::uint4;
using luisa::uint;

typedef struct Shader {
    const char* name = nullptr;
    luisa::compute::Image<float> viewport_image;
    uint64_t viewport_texture;
    luisa::compute::Shader2D<luisa::compute::Image<float>> viewport_shader;
    
    auto dispatch()
    {
        return viewport_shader(viewport_image).dispatch(viewport_image.size());
    }

    auto unregister(luisa::compute::ImGuiWindow *&W)
    {
        if (viewport_texture != 0) W->unregister_texture(viewport_texture);
    }

} Shader;

namespace init 
{
    luisa::compute::Context *CONTEXT;
    luisa::compute::Device GPU;
    luisa::compute::Stream STREAM;
    luisa::compute::ImGuiWindow::Config CONFIG;
    luisa::compute::ImGuiWindow *WINDOW;
    
    static void luisa(char **argv) 
    {
        CONTEXT = new luisa::compute::Context(argv[0]);
        GPU = device::create_device(*CONTEXT);
        STREAM = GPU.create_stream(luisa::compute::StreamTag::GRAPHICS);

    }

    static void imgui() 
    {
        CONFIG.size = luisa::compute::make_uint2(1280u, 720u);
        CONFIG.vsync = true;
        CONFIG.resizable = true;
        CONFIG.dpi_aware = false;
        CONFIG.docking = false;
        CONFIG.multi_viewport = false;

        WINDOW = new luisa::compute::ImGuiWindow(
            GPU, STREAM, "Luisa", CONFIG
        );

        WINDOW->with_context([] {
            ImGui::GetIO().ConfigWindowsResizeFromEdges = true;
        });
    }
    
    template<typename F>
    static Shader shader(const char *name, F img_func)
    {
        luisa::compute::Image<float> image{};
        uint64_t text = 0;

        if (name != nullptr)
        {
            image = GPU.create_image<float>(
                luisa::compute::PixelStorage::BYTE4, 1280u, 720u
            );

            text = WINDOW->register_texture(
                image, luisa::compute::Sampler::linear_point_edge()
            );
        }
        else {
            image = WINDOW->framebuffer();
        }

        return Shader{
            .name = name,
            .viewport_image = std::move(image),
            .viewport_texture = text,
            .viewport_shader = GPU.compile<2>(img_func),
        };
    }
};

#define MAX_SHADER_COUNT 8
Shader SHADERS[MAX_SHADER_COUNT];

namespace renderer
{
    static void luisa(Shader shader) 
    {
        init::STREAM << shader.dispatch();
    }

    static void imgui() 
    {
        for (Shader shader : SHADERS) {
            if (shader.name != nullptr) {
                if (ImGui::Begin(shader.name))
                {
                    init::STREAM << shader.dispatch();
                    ImGui::Image(
                        static_cast<ImTextureID>(shader.viewport_texture),
                        ImGui::GetContentRegionAvail()
                    );
                } ImGui::End();
            }
        }

        ImGui::Begin("debug");
        ImGui::Text("%.1f FPS", ImGui::GetIO().Framerate);
        ImGui::End();
    }
};

namespace geometry
{

constexpr uint INVALID = 0xffffffffu;
constexpr uint LANES = 128u;

constexpr uint WIDTH = 1280u;
constexpr uint HEIGHT = 720u;
constexpr uint PIXELS = WIDTH * HEIGHT;

constexpr uint FAR_DEPTH = 0x7f800000u;
constexpr uint PAGE_POOL_MIB = 64u;
constexpr uint WORDS_PER_CLUSTER = LANES * 2u;

constexpr float LOD_PIXELS = 1.0f;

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
    std::vector<std::vector<uint>> parents;
    std::vector<Cluster> clusters;
    std::vector<clodNode> nodes;

    uint levels = 0;
    uint page_base = 0;
    uint material = INVALID;

    float4 color = luisa::make_float4(.7f, .7f, .7f, 1.f);
};

struct Range {
    uint offset;
    uint count;
};

struct Scene {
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

static float dot3(float3 a, float3 b)
{
    return a.x*b.x + a.y*b.y + a.z*b.z;
}

static float3 cross3(float3 a, float3 b)
{
    return luisa::make_float3(
        a.y*b.z - a.z*b.y,
        a.z*b.x - a.x*b.z,
        a.x*b.y - a.y*b.x
    );
}

static float3 norm(float3 a)
{
    return a / std::sqrt(std::max(dot3(a, a), 1.e-30f));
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

static cgltf_result map(
    const cgltf_memory_options *,
    const cgltf_file_options *,
    const char *path,
    cgltf_size *size,
    void **data)
{
#ifdef _WIN32
    HANDLE file = CreateFileA(
        path, GENERIC_READ, FILE_SHARE_READ,
        nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr
    );

    if (file == INVALID_HANDLE_VALUE)
        return cgltf_result_file_not_found;

    LARGE_INTEGER info{};

    if (!GetFileSizeEx(file, &info) || info.QuadPart <= 0) {
        CloseHandle(file);
        return cgltf_result_io_error;
    }

    *size = static_cast<cgltf_size>(info.QuadPart);

    HANDLE mapping = CreateFileMappingA(
        file, nullptr, PAGE_READONLY, 0, 0, nullptr
    );

    CloseHandle(file);

    if (!mapping)
        return cgltf_result_io_error;

    *data = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0);

    CloseHandle(mapping);

    if (!*data)
        return cgltf_result_io_error;
#else
    int fd = open(path, O_RDONLY);

    if (fd < 0)
        return cgltf_result_file_not_found;

    struct stat info{};

    if (fstat(fd, &info) != 0 || info.st_size <= 0) {
        close(fd);
        return cgltf_result_io_error;
    }

    *size = static_cast<cgltf_size>(info.st_size);

    *data = mmap(
        nullptr, *size, PROT_READ, MAP_PRIVATE, fd, 0
    );

    close(fd);

    if (*data == MAP_FAILED)
        return cgltf_result_io_error;
#endif

    return cgltf_result_success;
}

static void unmap(
    const cgltf_memory_options *,
    const cgltf_file_options *,
    void *data,
    cgltf_size size)
{
    if (!data) return;

#ifdef _WIN32
    UnmapViewOfFile(data);
#else
    munmap(data, size);
#endif
}

using GLB = std::unique_ptr<cgltf_data, decltype(&cgltf_free)>;

static GLB load(const char *path)
{
    cgltf_options options{};
    options.type = cgltf_file_type_glb;
    options.file.read = map;
    options.file.release = unmap;

    cgltf_data *raw = nullptr;

    if (cgltf_parse_file(&options, path, &raw)
        != cgltf_result_success)
        throw std::runtime_error("GLB parsing failed");

    GLB scene(raw, cgltf_free);

    if (scene->buffers_count != 1 ||
        scene->buffers[0].uri != nullptr ||
        scene->bin == nullptr)
        throw std::runtime_error("Expected embedded GLB buffer");

    if (cgltf_load_buffers(&options, scene.get(), nullptr)
        != cgltf_result_success)
        throw std::runtime_error("GLB buffer loading failed");

    return scene;
}

static Asset cluster(
    const cgltf_primitive &p,
    Scene &scene,
    uint material)
{
    Asset a;

    a.page_base = narrow(scene.pages.size());
    a.material = material;

    const auto *pos = cgltf_find_accessor(
        &p, cgltf_attribute_type_position, 0
    );

    if (!pos || pos->type != cgltf_type_vec3 ||
        !pos->count || pos->count >= INVALID)
        throw std::runtime_error("Invalid positions");

    if (p.has_draco_mesh_compression ||
        (pos->buffer_view &&
         pos->buffer_view->has_meshopt_compression) ||
        (p.indices && p.indices->buffer_view &&
         p.indices->buffer_view->has_meshopt_compression))
        throw std::runtime_error("Unsupported compressed GLB");

    std::vector<float> positions(pos->count * 3);

    if (cgltf_accessor_unpack_floats(
        pos, positions.data(), positions.size()
    ) != positions.size())
        throw std::runtime_error("Position unpack failed");

    std::vector<uint> indices(
        p.indices ? p.indices->count : pos->count
    );

    if (p.indices)
    {
        if (cgltf_accessor_unpack_indices(
            p.indices, indices.data(), 4, indices.size()
        ) != indices.size())
            throw std::runtime_error("Index unpack failed");
    }
    else
        std::iota(indices.begin(), indices.end(), 0u);

    if (indices.empty() || indices.size() % 3 ||
        *std::max_element(indices.begin(), indices.end()) >= pos->count)
        throw std::runtime_error("Invalid triangle indices");

    for (float v : positions)
        if (!std::isfinite(v))
            throw std::runtime_error("Nonfinite position");

    scene.source_triangles += indices.size() / 3;

    if (p.material && p.material->has_pbr_metallic_roughness)
    {
        const float *c =
            p.material->pbr_metallic_roughness.base_color_factor;

        a.color = f4(c[0], c[1], c[2], 1.f);
    }

    const auto *normal = cgltf_find_accessor(
        &p, cgltf_attribute_type_normal, 0
    );

    const auto *uv = cgltf_find_accessor(
        &p, cgltf_attribute_type_texcoord, 0
    );

    std::vector<float> attrs(pos->count * 5, 0.f);

    auto read_attribute = [&](
        const cgltf_accessor *accessor,
        size_t components,
        size_t offset)
    {
        if (!accessor) return;

        if (accessor->count != pos->count ||
            cgltf_num_components(accessor->type) != components ||
            (accessor->buffer_view &&
             accessor->buffer_view->has_meshopt_compression))
            throw std::runtime_error("Unsupported attribute");

        std::vector<float> values(pos->count * components);

        if (cgltf_accessor_unpack_floats(
            accessor, values.data(), values.size()
        ) != values.size())
            throw std::runtime_error("Attribute unpack failed");

        for (size_t i = 0; i < pos->count; ++i)
        {
            for (size_t k = 0; k < components; ++k)
            {
                float v = values[i * components + k];

                if (!std::isfinite(v))
                    throw std::runtime_error("Nonfinite attribute");

                attrs[i * 5 + offset + k] = v;
            }
        }
    };

    read_attribute(normal, 3, 0);
    read_attribute(uv, 2, 3);

    const float weights[5] = {
        .25f, .25f, .25f, 1.f, 1.f
    };

    clodMesh mesh{};

    mesh.indices = indices.data();
    mesh.index_count = indices.size();

    mesh.vertex_count = pos->count;
    mesh.vertex_positions = positions.data();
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
                const float *v = positions.data() + 3 * vertices[k];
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

static Scene build(const cgltf_data &model)
{
    Scene s;

    std::vector<Asset> assets;
    std::vector<std::vector<uint>> ids(model.meshes_count);

    for (size_t i = 0; i < model.meshes_count; ++i)
        ids[i].resize(
            model.meshes[i].primitives_count, INVALID
        );

    auto visit = [&](auto &&self, const cgltf_node *node) -> void
    {
        if (node->mesh)
        {
            if (node->skin || node->has_mesh_gpu_instancing)
                throw std::runtime_error("Only static nodes supported");

            float m[16];

            cgltf_node_transform_world(node, m);

            size_t mid = node->mesh - model.meshes;

            for (size_t j = 0; j < node->mesh->primitives_count; ++j)
            {
                const auto &p = node->mesh->primitives[j];

                if (p.type != cgltf_primitive_type_triangles)
                    continue;

                if (p.targets_count)
                    throw std::runtime_error("Morph targets unsupported");

                uint &id = ids[mid][j];

                if (id == INVALID)
                {
                    id = narrow(assets.size());

                    assets.push_back(cluster(
                        p, s,
                        p.material
                            ? uint(p.material - model.materials)
                            : INVALID
                    ));
                }

                instance(s, assets[id], m);
            }
        }

        for (size_t i = 0; i < node->children_count; ++i)
            self(self, node->children[i]);
    };

    const cgltf_scene *active = model.scene
        ? model.scene
        : (model.scenes_count ? model.scenes : nullptr);

    if (active)
    {
        for (size_t i = 0; i < active->nodes_count; ++i)
            visit(visit, active->nodes[i]);
    }
    else
    {
        for (size_t i = 0; i < model.nodes_count; ++i)
            if (!model.nodes[i].parent)
                visit(visit, &model.nodes[i]);
    }

    if (s.clusters.empty())
        throw std::runtime_error("Empty scene");

    if (s.clusters.size() >= size_t(INVALID) / LANES)
        throw std::runtime_error("Visibility ID capacity exceeded");

    return s;
}

template<typename T>
static lcompute::Buffer<T> upload(const std::vector<T> &v)
{
    auto buffer = init::GPU.create_buffer<T>(
        std::max<size_t>(1, v.size())
    );

    if (!v.empty())
        init::STREAM << buffer.copy_from(v.data())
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

    Scene &scene;

    uint capacity;

    lcompute::Buffer<uint4> pool;
    lcompute::Buffer<uint> table;
    lcompute::Buffer<uint> requests;

    std::vector<uint> offsets;
    std::vector<uint> priority;
    std::vector<Run> free;

    explicit Residency(Scene &s) :
        scene(s),
        capacity(
            PAGE_POOL_MIB * 1024u * 1024u /
            (WORDS_PER_CLUSTER * sizeof(uint4))
        ),
        pool(init::GPU.create_buffer<uint4>(
            size_t(capacity) * WORDS_PER_CLUSTER
        )),
        table(init::GPU.create_buffer<uint>(s.pages.size())),
        requests(init::GPU.create_buffer<uint>(s.pages.size())),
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

        init::STREAM << table.copy_from(offsets.data())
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

        init::STREAM << pool.view(
            size_t(slot) * WORDS_PER_CLUSTER,
            words.size()
        ).copy_from(words.data());

        offsets[page] = slot;
    }

    void service()
    {
        init::STREAM << requests.copy_to(priority.data())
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
            init::STREAM << table.copy_from(offsets.data())
                         << lcompute::synchronize();
    }
};

struct Visibility {
    lcompute::Buffer<uint> depth;
    lcompute::Buffer<uint> id;

    lcompute::Buffer<uint4> clusters;
    lcompute::Buffer<uint4> cluster_info;

    lcompute::Buffer<float4> transforms;
    lcompute::Buffer<float4> colors;

    explicit Visibility(const Scene &s) :
        depth(init::GPU.create_buffer<uint>(PIXELS)),
        id(init::GPU.create_buffer<uint>(PIXELS)),
        clusters(upload(s.clusters)),
        cluster_info(upload(s.cluster_info)),
        transforms(upload(s.transforms)),
        colors(upload(s.colors))
    {}
};

struct Camera {
    float3 pos;
    float3 center;

    float radius;
    float yaw = 0.f;
    float pitch = 0.f;

    explicit Camera(const Scene &s)
    {
        center = (s.lo + s.hi) * .5f;

        radius = std::max(
            std::sqrt(dot3(s.hi-s.lo, s.hi-s.lo)) * .5f,
            .01f
        );

        pos = center + luisa::make_float3(
            0.f, radius * .1f, radius * 1.6f
        );

        pitch = -std::atan2(.1f, 1.6f);
    }

    float3 forward() const
    {
        return luisa::make_float3(
            std::sin(yaw) * std::cos(pitch),
            std::sin(pitch),
            -std::cos(yaw) * std::cos(pitch)
        );
    }

    float3 right() const
    {
        return norm(cross3(
            forward(),
            luisa::make_float3(0.f, 1.f, 0.f)
        ));
    }

    void update()
    {
        auto &io = ImGui::GetIO();

        if (ImGui::IsMouseDown(ImGuiMouseButton_Right))
        {
            yaw += io.MouseDelta.x * .004f;

            pitch = std::clamp(
                pitch - io.MouseDelta.y * .004f,
                -1.55f, 1.55f
            );
        }

        if (io.WantTextInput)
            return;

        float speed = radius * .35f *
            std::clamp(io.DeltaTime, 0.f, .1f) *
            (io.KeyShift ? 4.f : 1.f);

        if (ImGui::IsKeyDown(ImGuiKey_W)) pos += forward()*speed;
        if (ImGui::IsKeyDown(ImGuiKey_S)) pos -= forward()*speed;
        if (ImGui::IsKeyDown(ImGuiKey_D)) pos += right()*speed;
        if (ImGui::IsKeyDown(ImGuiKey_A)) pos -= right()*speed;

        if (ImGui::IsKeyDown(ImGuiKey_Space)) pos.y += speed;
        if (ImGui::IsKeyDown(ImGuiKey_LeftCtrl)) pos.y -= speed;
    }

    float4 eye() const
    {
        return f4(
            pos.x, pos.y, pos.z,
            std::max(radius * .00005f, .0001f)
        );
    }

    float4 fwd() const
    {
        auto v = forward();

        return f4(v.x, v.y, v.z);
    }

    float4 rgt() const
    {
        auto v = right();

        return f4(
            v.x, v.y, v.z,
            .577350269f * float(WIDTH) / float(HEIGHT)
        );
    }

    float4 up() const
    {
        auto v = cross3(right(), forward());

        return f4(v.x, v.y, v.z, .577350269f);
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
    lcompute::Float4 up)
{
    using namespace lcompute;

    return min(
        error / max(length(b.xyz()-eye.xyz())-b.w, eye.w),
        1.e30f
    ) * (float(HEIGHT) * .5f / up.w);
}

static lcompute::Float2 project(
    lcompute::Float3 p,
    lcompute::Float4 right,
    lcompute::Float4 up)
{
    using namespace lcompute;

    return make_float2(
        (p.x / (p.z*right.w)*.5f+.5f)*float(WIDTH),
        (.5f-p.y / (p.z*up.w)*.5f)*float(HEIGHT)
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

static auto setup(
    Scene &scene,
    Camera &camera,
    Residency &pages,
    Visibility &vis)
{
    using namespace lcompute;

    auto &gpu = init::GPU;

    uint nc = narrow(scene.clusters.size());
    uint ng = narrow(scene.groups.size());
    uint nn = narrow(scene.nodes.size());
    uint np = narrow(scene.pages.size());

    if (nc > 64u * 65535u)
        throw std::runtime_error("Dispatch capacity exceeded");

    auto cluster_bounds = upload(scene.cluster_bounds);

    auto groups = upload(scene.groups);
    auto group_bounds = upload(scene.group_bounds);
    auto group_errors = upload(scene.group_errors);
    auto parents = upload(scene.parents);

    auto nodes = upload(scene.nodes);
    auto node_bounds = upload(scene.node_bounds);

    std::vector<Range> node_ranges;
    std::vector<Range> group_ranges;

    auto node_order = upload(
        flatten(scene.node_levels, node_ranges)
    );

    auto group_order = upload(
        flatten(scene.group_levels, group_ranges)
    );

    auto node_visible = gpu.create_buffer<uint>(nn);
    auto group_visible = gpu.create_buffer<uint>(ng);
    auto active = gpu.create_buffer<uint>(ng);

    auto large = gpu.create_buffer<uint>(nc);
    auto small = gpu.create_buffer<uint>(nc);
    auto visible = gpu.create_buffer<uint>(nc);

    auto counts = gpu.create_buffer<uint>(3);

    auto indirect = gpu.create_indirect_dispatch_buffer(3);

    std::vector<uint4> mip_cpu;

    uint offset = 0;
    uint mw = WIDTH;
    uint mh = HEIGHT;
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

    auto mip_info = upload(mip_cpu);
    auto hzb = gpu.create_buffer<uint>(offset);

    auto clear = gpu.compile<1>([&]() {
        UInt i = dispatch_id().x;

        if_(i < PIXELS, [&] {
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
        Float4 up)
    {
        UInt id = group_order->read(first + dispatch_id().x);

        UInt4 g = groups->read(id);

        Float error = projected_error(
            group_bounds->read(id),
            group_errors->read(id),
            eye, up
        );

        Bool want = (g.z == 0u) | (error > LOD_PIXELS);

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

        Float pixels =
            b.w / max(p.z-b.w, eye.w) *
            (float(HEIGHT)*.5f / up.w);

        if_(pixels >= 24.f, [&] {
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

            Float2 pa = project(a, right, up);
            Float2 pb = project(b, right, up);
            Float2 pc = project(cpos, right, up);

            Float area = edge(pa, pb, pc);

            if_(abs(area) > 1.e-12f, [&] {
                Float2 lo = max(
                    floor(min(pa, min(pb, pc))),
                    make_float2(0.f)
                );

                Float2 hi = min(
                    ceil(max(pa, max(pb, pc))),
                    make_float2(float(WIDTH), float(HEIGHT))
                );

                Int x0 = cast<int>(
                    clamp(lo.x, 0.f, float(WIDTH))
                );

                Int x1 = cast<int>(
                    clamp(hi.x, 0.f, float(WIDTH))
                );

                Int y0 = cast<int>(
                    clamp(lo.y, 0.f, float(HEIGHT))
                );

                Int y1 = cast<int>(
                    clamp(hi.y, 0.f, float(HEIGHT))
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
                                    cast<uint>(y)*WIDTH +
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
                (l*.5f+.5f)*float(WIDTH),
                (.5f-top*.5f)*float(HEIGHT)
            );

            Float2 hi = make_float2(
                (r*.5f+.5f)*float(WIDTH),
                (.5f-bottom*.5f)*float(HEIGHT)
            );

            UInt2 a = cast<uint2>(clamp(
                floor(lo)-1.f,
                make_float2(0.f),
                make_float2(float(WIDTH-1), float(HEIGHT-1))
            ));

            UInt2 z = cast<uint2>(clamp(
                ceil(hi)+1.f,
                make_float2(0.f),
                make_float2(float(WIDTH-1), float(HEIGHT-1))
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

    return [=, &camera]() {
        (void)keep_alive;

        auto eye = camera.eye();
        auto fwd = camera.fwd();
        auto right = camera.rgt();
        auto up = camera.up();

        CommandList commands;

        commands << clear().dispatch(
            std::max({PIXELS, np, 3u})
        );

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
                    it->offset, eye, up
                ).dispatch(it->count);
        }

        commands << select_clusters(
            eye, fwd, right, up
        ).dispatch(nc);

        commands << args(indirect).dispatch(1u);

        commands << raster(
            large, 0u, 0u, eye, fwd, right, up
        ).dispatch(indirect, 0u, 1u);

        commands << hzb_base().dispatch(PIXELS);

        for (uint i = 1; i < mip_count; ++i)
        {
            commands << hzb_reduce(i).dispatch(
                mip_cpu[i].y, mip_cpu[i].z
            );
        }

        commands << occlusion(
            eye, fwd, right, up
        ).dispatch(nc);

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

        init::STREAM << commands.commit();
    };
}

}

int main(int, char **argv)
{
    try
    {
        auto start = std::chrono::steady_clock::now();
        auto model = geometry::load("../sponza.glb");

        double ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start
        ).count();

        std::printf("GLB load: %.3f ms\n", ms);
        std::printf("Meshes: %zu\n", model->meshes_count);
        std::printf("Nodes: %zu\n", model->nodes_count);
        std::printf("Materials: %zu\n", model->materials_count);
        std::printf("Binary: %.2f MB\n", model->bin_size / 1048576.0);
        
        size_t triangles = 0;
        size_t vertices = 0;

        for (size_t i = 0; i < model->meshes_count; ++i)
        {
            auto &mesh = model->meshes[i];
            for (size_t j = 0; j < mesh.primitives_count; ++j)
            {
                auto &primitive = mesh.primitives[j];
                if (primitive.type != cgltf_primitive_type_triangles) continue;

                size_t count = 0;

                for (size_t k = 0; k < primitive.attributes_count; ++k)
                {
                    auto &attribute = primitive.attributes[k];
                    if (attribute.type == cgltf_attribute_type_position) count = attribute.data->count;
                }

                vertices += count;
                triangles += primitive.indices ? primitive.indices->count / 3 : count / 3;
            }
        }

        std::printf("Vertices: %zu\n", vertices);
        std::printf("Triangles: %zu\n", triangles);

        std::printf("Building hierarchy...\n");
        auto begin = std::chrono::steady_clock::now();

        auto scene = geometry::build(*model);

        double elapsed = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - begin
        ).count();

        std::printf("Nanite build:    %.3f ms\n", elapsed);
        std::printf("Clusters:        %zu\n", scene.clusters.size());
        std::printf("Groups:          %zu\n", scene.groups.size());
        std::printf("Nodes:           %zu\n", scene.nodes.size());
        std::printf("Pages:           %zu\n", scene.pages.size());
        std::printf("Source triangles: %zu\n", scene.source_triangles);
        std::printf("Stored triangles: %zu\n", scene.stored_triangles);

        model.reset();
        
        init::luisa(argv);
        init::imgui();

        geometry::Camera camera(scene);
        geometry::Residency pages(scene);
        geometry::Visibility vis(scene);

        auto render_geometry = geometry::setup(
            scene, camera, pages, vis
        );

        SHADERS[1] = init::shader("Geometry", [&](lcompute::ImageFloat image) {
            using namespace lcompute;

            UInt2 xy = dispatch_id().xy();

            UInt id = vis.id->read(
                xy.y * geometry::WIDTH + xy.x
            );

            Float4 color = make_float4(.025f, .025f, .025f, 1.f);

            if_(id != geometry::INVALID, [&] {
                UInt cluster = id / geometry::LANES;

                UInt inst = vis.cluster_info->read(cluster).y;

                color = vis.colors->read(inst);
            });

            image.write(xy, color);
        });

        SHADERS[0] = init::shader(nullptr, [](luisa::compute::ImageFloat image){
            image.write(
                luisa::compute::dispatch_id().xy(), 
                luisa::compute::make_float4(0.f, 0.f, 0.f, 1.f)
            );
        });

        uint frame = 0;

        while (!init::WINDOW->should_close())
        {
            init::WINDOW->prepare_frame();

            camera.update();
            render_geometry();

            renderer::luisa(SHADERS[0]);
            renderer::imgui();

            init::WINDOW->render_frame();

            if (++frame % 4u == 0u)
                pages.service();
        }
        init::STREAM << luisa::compute::synchronize();
        
        for (Shader shader : SHADERS) 
            shader.unregister(init::WINDOW);

        return 0;
    }
    catch (const std::exception &error)
    {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
