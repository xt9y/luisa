#pragma once

#include "sources/scene.h"
#include <nanite.h>
#include <luisa/luisa-compute.h>
#include <luisa/dsl/syntax.h>
#include <luisa/backends/ext/native_shader_ext.h>
#include <luisa/runtime/event.h>
#include <imgui.h>
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

// The same stb dependency already used by LuisaCompute's SDK.
#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#include "third-party/LuisaCompute/src/ext/stb/stb/stb_image.h"
#undef STB_IMAGE_IMPLEMENTATION
#undef STB_IMAGE_STATIC

// Self-contained extraction of luillumination's direct lighting and reflections.
// Requires the original scene mesh data, not Nanite's frame-local visibility IDs.
// GPU, stream and this object must outlive shaders that capture it.
namespace cubemap
{
    typedef struct Settings
    {
        bool model_materials = true;
        float reflectivity = .009f;
        bool sun_enabled = true, sky_enabled = true;
        std::array<float, 3> sun_color{1.f, 1.f, 1.f}, sky_color{1.f, 1.f, 1.f};
        float sun_strength = 2.f, sun_azimuth = 35.f, sun_elevation = 65.f;
        float environment = .284f;

        bool operator==(const Settings &) const = default;
    } Settings;

    typedef struct View
    {
        luisa::float3 position, forward, right, up;
        float tan_half_fov;
    } View;

    // Optional ImGui adapter; the renderer itself only consumes Settings.
    inline bool edit_settings(Settings &s)
    {
        bool changed = ImGui::Checkbox("Sun", &s.sun_enabled);
        changed |= ImGui::ColorEdit3("Sun color", s.sun_color.data());
        changed |= ImGui::SliderFloat("Sun strength", &s.sun_strength, 0.f, 20.f);
        changed |= ImGui::SliderFloat("Sun azimuth", &s.sun_azimuth, 0.f, 360.f);
        changed |= ImGui::SliderFloat("Sun elevation", &s.sun_elevation, 0.f, 90.f);
        changed |= ImGui::Checkbox("Sky environment", &s.sky_enabled);
        changed |= ImGui::ColorEdit3("Sky color", s.sky_color.data());
        changed |= ImGui::SliderFloat("Environment radiance", &s.environment, 0.f, 4.f);
        changed |= ImGui::SliderFloat("Reflectivity", &s.reflectivity, 0.f, 1.f);
        int material = s.model_materials?0:1;
        if (ImGui::Combo("Materials", &material, "Model materials\0Random materials\0"))
        {
            s.model_materials = material == 0;
            changed = true;
        }
        return changed;
    }


    using V = std::array<float, 3>;

    static V add(V a, V b)
    {
        return {a[0] + b[0], a[1] + b[1], a[2] + b[2]};
    }

    static V sub(V a, V b)
    {
        return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
    }

    static V scale(V a, float b)
    {
        return {a[0] * b, a[1] * b, a[2] * b};
    }

    static V cross(V a, V b)
    {
        return {
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0]
        };
    }

    static float dot(V a, V b)
    {
        return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    }

    static V lower(V a, V b)
    {
        return {std::min(a[0], b[0]), std::min(a[1], b[1]), std::min(a[2], b[2])};
    }

    static V upper(V a, V b)
    {
        return {std::max(a[0], b[0]), std::max(a[1], b[1]), std::max(a[2], b[2])};
    }

    static bool finite(V a)
    {
        return std::isfinite(a[0]) && std::isfinite(a[1]) && std::isfinite(a[2]);
    }

    static V point(const std::array<float, 12> &m, V p)
    {
        return {
            m[0] * p[0] + m[1] * p[1] + m[2] * p[2] + m[3],
            m[4] * p[0] + m[5] * p[1] + m[6] * p[2] + m[7],
            m[8] * p[0] + m[9] * p[1] + m[10] * p[2] + m[11]
        };
    }

    // Luisa's basic scene::Material works without texture metadata.
    // Extended material types may additionally provide the three texture fields.
    struct Material
    {
        std::array<float, 4> base_color{.7f, .7f, .7f, 1.f};
        V emission{};
        std::string albedo_path;
        bool authored_color = false, albedo_srgb = true;

        Material() = default;

        template<typename T>
        explicit Material(const T &source)
            : base_color(source.base_color)
        {
            if constexpr (requires { source.emission; }) emission = source.emission;
            if constexpr (requires { source.albedo_path; }) albedo_path = source.albedo_path;
            if constexpr (requires { source.authored_color; }) authored_color = source.authored_color;
            if constexpr (requires { source.albedo_srgb; }) albedo_srgb = source.albedo_srgb;
        }
    };

    struct Triangle
    {
        V a, b, c;
        V color, emission;
        std::array<float, 6> uv{};
        uint32_t material_id = UINT32_MAX;
        uint32_t mesh_id = 0u;
        std::array<uint32_t, 3> normals{};

        V center() const
        {
            return scale(add(add(a, b), c), 1.f / 3.f);
        }
    };

    struct Node
    {
        V lo, hi;
        uint32_t escape, first, count;
    };

    class Geometry
    {
    private:
        static double surface_area(V lo, V hi)
        {
            auto d = sub(hi, lo);
            return 2.0*(double(d[0])*d[1]+double(d[1])*d[2]+double(d[2])*d[0]);
        }

        uint32_t build(uint32_t begin, uint32_t end, uint32_t depth = 0u)
        {
            constexpr uint32_t bins = 12u;
            const float inf = std::numeric_limits<float>::infinity();
            struct Box
            {
                V lo, hi;
                uint32_t count = 0;
                void include(const Box &b)
                {
                    if (!b.count)return;
                    lo = lower(lo, b.lo); hi = upper(hi, b.hi); count += b.count;
                }
            };
            auto empty = [&] {return Box{{inf, inf, inf}, {-inf, -inf, -inf}, 0u}; };
            uint32_t id = uint32_t(nodes.size());
            Box bounds = empty(), centers = empty();
            for (uint32_t i = begin; i<end; ++i)
            {
                const auto &t = triangles[i];
                auto c = t.center();
                bounds.include({lower(t.a, lower(t.b, t.c)), upper(t.a, upper(t.b, t.c)), 1u});
                centers.include({c, c, 1u});
            }
            nodes.push_back({bounds.lo, bounds.hi, 0u, begin, end-begin});
            if (end-begin>4u)
            {
                auto extent = sub(centers.hi, centers.lo);
                int axis = extent[1]>extent[0]?1:0;
                if (extent[2]>extent[axis])axis = 2;
                uint32_t mid = begin+(end-begin)/2u;
                double best = std::numeric_limits<double>::infinity();
                int best_axis = -1; uint32_t best_bin = 0u;
                auto bin = [&](const Triangle &t, int a) {
                    return std::min(bins-1u, uint32_t(std::max(0.f,
                        (t.center()[a]-centers.lo[a])/extent[a]*float(bins))));
                };
                // Bound recursion for pathological overlapping geometry.
                // Binned SAH on all three axes minimizes expected ray work.
                if (depth<32u)
                {
                    for (int a = 0; a<3; ++a)
                    {
                        if (!(extent[a]>1e-12f))continue;
                        std::array<Box, bins> bucket, left, right;
                        bucket.fill(empty());
                        for (uint32_t i = begin; i<end; ++i)
                        {
                            const auto &t = triangles[i];
                            auto k = bin(t, a);
                            bucket[k].include({lower(t.a, lower(t.b, t.c)), upper(t.a, upper(t.b, t.c)), 1u});
                        }
                        Box l = empty(), r = empty();
                        for (uint32_t k = 0; k<bins; ++k)
                        {
                            l.include(bucket[k]); left[k] = l;
                            r.include(bucket[bins-1u-k]); right[bins-1u-k] = r;
                        }
                        for (uint32_t k = 0; k+1u<bins; ++k)
                        {
                            auto &l = left[k]; auto &r = right[k+1u];
                            if (!l.count || !r.count)continue;
                            double cost = surface_area(l.lo, l.hi)*l.count+surface_area(r.lo, r.hi)*r.count;
                            if (cost<best) {best = cost; best_axis = a; best_bin = k; }
                        }
                    }
                }
                bool split = false;
                if (best_axis >= 0)
                {
                    auto it = std::partition(triangles.begin()+begin, triangles.begin()+end, [&](const Triangle &t) {
                        return bin(t, best_axis) <= best_bin;
                    });
                    mid = uint32_t(it-triangles.begin());
                    split = mid>begin && mid<end;
                }
                if (!split)
                {
                    mid = begin+(end-begin)/2u;
                    std::nth_element(triangles.begin()+begin, triangles.begin()+mid, triangles.begin()+end,
                        [axis](const Triangle &a, const Triangle &b) {return a.center()[axis]<b.center()[axis]; });
                }
                nodes[id].count = 0u;
                build(begin, mid, depth+1u); build(mid, end, depth+1u);
            }
            nodes[id].escape = uint32_t(nodes.size());
            return id;
        }

    public:
        std::vector<Triangle> triangles;
        std::vector<Node> nodes;
        std::vector<uint32_t> lights;
        V lo{}, hi{};
        std::vector<Material> materials;

        template<typename Data>
        explicit Geometry(const Data &data, size_t limit = 4000000)
        {
            materials.reserve(data.materials.size());
            for (const auto &material : data.materials)
                materials.emplace_back(material);
            if (!limit || limit > 10000000)
                throw std::runtime_error("Invalid cubemap triangle limit");

            for (const auto &instance : data.instances)
            {
                if (instance.mesh_id >= data.meshes.size())
                    throw std::runtime_error("Invalid mesh ID");

                const auto &mesh = data.meshes[instance.mesh_id];

                if (mesh.positions.size() % 3 || mesh.indices.size() % 3)
                    throw std::runtime_error("Malformed triangle mesh");

                const Material fallback{};
                const auto &mat = mesh.material_id < materials.size() ?
                    materials[mesh.material_id] : fallback;

                V color{mat.base_color[0], mat.base_color[1], mat.base_color[2]};
                V emission = mat.emission;

                if (!finite(color) || !finite(emission))
                    throw std::runtime_error("Non-finite material");

                for (auto &x : color) x = std::clamp(x, 0.f, 1.f);
                for (auto &x : emission) x = std::max(x, 0.f);

                auto vertex = [&](uint32_t index) {
                    size_t p = size_t(index) * 3;

                    if (p + 2 >= mesh.positions.size())
                        throw std::runtime_error("Invalid vertex index");

                    auto v = point(instance.transform, {
                        mesh.positions[p], mesh.positions[p + 1], mesh.positions[p + 2]
                    });

                    if (!finite(v))
                        throw std::runtime_error("Non-finite vertex");

                    return v;
                };

                // The normal transform is invariant for an entire instance.
                const auto &m = instance.transform;
                V x{m[0], m[4], m[8]}, y{m[1], m[5], m[9]}, z{m[2], m[6], m[10]};
                V cx = cross(y, z), cy = cross(z, x), cz = cross(x, y);
                const float det = dot(x, cx);
                const bool authored_normals = mesh.normals.size() == mesh.positions.size() && std::abs(det)>1e-20f;
                const bool authored_uvs = mesh.uvs.size() == mesh.positions.size()/3u*2u;
                const bool vertex_colors = !mat.authored_color && mat.albedo_path.empty() && 
                    mesh.colors.size() == mesh.positions.size()/3u*4u;
                for (size_t j = 0; j < mesh.indices.size(); j += 3)
                {
                    Triangle t{
                        vertex(mesh.indices[j]),
                        vertex(mesh.indices[j + 1]),
                        vertex(mesh.indices[j + 2]),
                        color, emission
                    };

                    t.mesh_id = instance.mesh_id;
                    if (authored_uvs)
                    {
                        t.material_id = mesh.material_id;
                        for (size_t corner = 0; corner < 3u; ++corner)
                        {
                            size_t index = size_t(mesh.indices[j + corner]) * 2u;
                            t.uv[corner * 2u] = mesh.uvs[index];
                            t.uv[corner * 2u + 1u] = mesh.uvs[index + 1u];
                        }
                        for (float v : t.uv) if (!std::isfinite(v)) t.material_id = UINT32_MAX;
                    }
                    if (vertex_colors)
                    {
                        V rgb{};
                        for (size_t corner = 0; corner < 3u; ++corner)
                            for (size_t channel = 0; channel < 3u; ++channel)
                                rgb[channel] += mesh.colors[size_t(mesh.indices[j + corner]) * 4u + channel] / 3.f;
                        if (finite(rgb))
                            for (size_t channel = 0; channel < 3u; ++channel)
                                t.color[channel] = std::clamp(rgb[channel], 0.f, 1.f);
                    }
                    auto normal = cross(sub(t.b, t.a), sub(t.c, t.a));
                    const float area2 = dot(normal, normal);
                    if (area2 <= 1e-20f) continue;
                    V geometric = scale(normal, 1.f/std::sqrt(area2));
                    for (size_t k = 0; k < 3; ++k)
                    {
                        V n = geometric;
                        if (authored_normals)
                        {
                            size_t v = size_t(mesh.indices[j+k])*3u;
                            V q = add(add(scale(cx, mesh.normals[v]), scale(cy, mesh.normals[v+1])), scale(cz, mesh.normals[v+2]));
                            q = scale(q, det < 0.f ? -1.f : 1.f);
                            float len = dot(q, q);
                            if (finite(q) && len > 1e-20f) n = scale(q, 1.f/std::sqrt(len));
                            if (dot(n, geometric)<0.f) n = scale(n, -1.f);
                        }
                        uint32_t packed = 0u;
                        for (size_t a = 0; a<3; ++a)
                            packed |= uint32_t(std::lround(std::clamp(n[a]*.5f+.5f, 0.f, 1.f)*1023.f)) << (10u*a);
                        t.normals[k] = packed;
                    }

                    if (triangles.size() == limit)
                        throw std::runtime_error(
                            "Cubemap triangle budget exceeded; increase the constructor triangle limit"
                        );

                    triangles.push_back(t);
                }
            }

            if (triangles.empty())
                throw std::runtime_error("No nondegenerate triangles");

            build(0, static_cast<uint32_t>(triangles.size()));

            lo = nodes[0].lo;
            hi = nodes[0].hi;

            for (uint32_t i = 0; i < triangles.size(); ++i)
                if (dot(triangles[i].emission, {1, 1, 1}) > 0)
                    lights.push_back(i);
        }
    };

    // Area- and luminance-weighted emissive triangle distribution.
    static std::vector<float> emitter_cdf(const Geometry &geometry)
    {
        std::vector<float> cdf;
        cdf.reserve(geometry.lights.size());
        double sum = 0.;
        for (auto id:geometry.lights)
        {
            const auto &t = geometry.triangles[id];
            auto n = cross(sub(t.b, t.a), sub(t.c, t.a));
            sum += .5*std::sqrt(double(dot(n, n)))*
                double(.2126f*t.emission[0]+.7152f*t.emission[1]+.0722f*t.emission[2]);
            cdf.push_back(float(sum));
        }
        if (sum>0.) {for (auto &v:cdf)v = float(double(v)/sum); cdf.back() = 1.f; }
        return cdf;
    }

    struct GpuScene
    {
        luisa::compute::Buffer<luisa::float4> positions, triangle_attributes, bounds;
        luisa::compute::Buffer<luisa::uint2> triangle_indices;
        luisa::compute::Buffer<uint32_t> vertex_blocks;
        static constexpr uint32_t vertex_block_size = 64u;
        uint32_t triangle_count = 0u;
        luisa::compute::Buffer<luisa::uint4> nodes, texture_info;
        luisa::compute::Buffer<luisa::float4> triangle_uv;
        luisa::compute::Buffer<uint32_t> texture_pixels, corner_normals;
        uint32_t texture_count = 0u;
        uint32_t node_count = 0u;
        float extent{};
        luisa::float3 scene_min{}, scene_max{};

        struct TriangleVertices {luisa::compute::Float3 a, b, c; };
        TriangleVertices vertices(luisa::compute::UInt id) const
        {
            using namespace luisa::compute;
            UInt base = vertex_blocks->read(id/vertex_block_size);
            UInt q = triangle_indices->read(id).x;
            return {positions->read(base+(q&255u)).xyz(), positions->read(base+((q>>8u)&255u)).xyz(),
                positions->read(base+((q>>16u)&255u)).xyz()};
        }

        luisa::compute::Float4 field(luisa::compute::UInt id, uint32_t k) const
        {
            using namespace luisa::compute;
            return triangle_attributes->read(id*2u+k-3u);
        }

        GpuScene(luisa::compute::Device &gpu, luisa::compute::Stream &stream, const Geometry &geometry)
        {
            std::vector<luisa::float4> t, b;
            std::vector<luisa::uint4> n, texture_desc;
            std::vector<luisa::float4> uv;
            std::vector<uint32_t> pixels, normals;
            std::vector<uint32_t> material_textures(geometry.materials.size(), UINT32_MAX);
            std::unordered_map<std::string, uint32_t> loaded_textures;

            auto pack = [](V v, float w = 0.f) {
                return luisa::make_float4(v[0], v[1], v[2], w);
            };

            constexpr size_t pixel_budget = 32u * 1024u * 1024u;
            for (size_t i = 0; i < geometry.materials.size(); ++i)
            {
                const auto &mat = geometry.materials[i];
                if (mat.albedo_path.empty()) continue;
                std::string key = mat.albedo_path + (mat.albedo_srgb ? "|srgb" : "|linear");
                if (auto found = loaded_textures.find(key); found != loaded_textures.end())
                {
                    material_textures[i] = found->second;
                    continue;
                }
                int w = 0, h = 0, channels = 0;
                // The stdio path also supports native Windows Unicode filenames.
                FILE *file = nullptr;
#ifdef _WIN32
                auto native = std::filesystem::u8path(mat.albedo_path).wstring();
                file = _wfopen(native.c_str(), L"rb");
#else
                file = std::fopen(mat.albedo_path.c_str(), "rb");
#endif
                unsigned char *image = file ? stbi_load_from_file(file, &w, &h, &channels, 4) : nullptr;
                if (file) std::fclose(file);
                if (!image || w <= 0 || h <= 0)
                {
                    if (image) stbi_image_free(image);
                    std::fprintf(stderr, "[materials] could not decode %s\n", mat.albedo_path.c_str());
                    loaded_textures.emplace(std::move(key), UINT32_MAX);
                    continue;
                }
                unsigned int scale = 1u;
                while (std::max(w, h) / int(scale) > 1024) scale *= 2u;
                unsigned int width = std::max(1u, unsigned(w) / scale);
                unsigned int height = std::max(1u, unsigned(h) / scale);
                while (pixels.size() + size_t(width) * height > pixel_budget && (width > 1u || height > 1u))
                {
                    scale *= 2u;
                    width = std::max(1u, unsigned(w) / scale);
                    height = std::max(1u, unsigned(h) / scale);
                }
                if (pixels.size() + size_t(width) * height > pixel_budget)
                {
                    stbi_image_free(image);
                    loaded_textures.emplace(std::move(key), UINT32_MAX);
                    continue;
                }
                uint32_t id = uint32_t(texture_desc.size());
                texture_desc.push_back(luisa::make_uint4(uint32_t(pixels.size()), width, height,
                    uint32_t(mat.albedo_srgb)));
                for (uint32_t y = 0; y < height; ++y)
                    for (uint32_t x = 0; x < width; ++x)
                    {
                        // Box-filter the source when limiting resolution.
                        uint64_t rgb[3] {}, count = 0;
                        uint32_t x0 = uint32_t(uint64_t(x) * unsigned(w) / width);
                        uint32_t x1 = uint32_t(uint64_t(x + 1u) * unsigned(w) / width);
                        uint32_t y0 = uint32_t(uint64_t(y) * unsigned(h) / height);
                        uint32_t y1 = uint32_t(uint64_t(y + 1u) * unsigned(h) / height);
                        for (uint32_t sy = y0; sy < y1; ++sy)
                            for (uint32_t sx = x0; sx < x1; ++sx)
                            {
                                auto *p = image + (size_t(sy) * unsigned(w) + sx) * 4u;
                                for (int c = 0; c < 3; ++c) rgb[c] += p[c];
                                ++count;
                            }
                        count = std::max<uint64_t>(1u, count);
                        pixels.push_back(uint32_t(rgb[0] / count) |
                            (uint32_t(rgb[1] / count) << 8u) | (uint32_t(rgb[2] / count) << 16u));
                    }
                stbi_image_free(image);
                material_textures[i] = id;
                loaded_textures.emplace(std::move(key), id);
            }
            texture_count = uint32_t(texture_desc.size());
            if (texture_count) uv.reserve(geometry.triangles.size() * 2u);
            triangle_count = uint32_t(geometry.triangles.size());
            t.reserve(geometry.triangles.size()*2u);
            std::vector<luisa::float4> vertices;
            std::vector<luisa::uint2> indices;
            std::vector<uint32_t> blocks;
            indices.reserve(triangle_count);
            vertices.reserve(triangle_count);
            struct VertexHash {size_t operator()(const std::array<uint32_t, 3>& v) const noexcept{
                size_t h = v[0]; for (int a = 1; a<3; ++a)h ^= size_t(v[a])+0x9e3779b9u+(h<<6u)+(h>>2u); return h;
            }};
            std::unordered_map<std::array<uint32_t, 3>, uint32_t, VertexHash> local;
            local.reserve(vertex_block_size*3u);
            normals.reserve(geometry.triangles.size()*3u);

            for (const auto &triangle : geometry.triangles)
            {
                // Share exact FP32 vertex positions within 64-triangle
                // blocks. Three local 8-bit indices fit in a single word.
                if (indices.size()%vertex_block_size == 0u)
                {
                    local.clear(); blocks.push_back(uint32_t(vertices.size()));
                }
                uint32_t packed_indices = 0u;
                const V corners[3] = {triangle.a, triangle.b, triangle.c};
                for (uint32_t k = 0; k<3u; ++k)
                {
                    auto p = corners[k];
                    std::array<uint32_t, 3> key{std::bit_cast<uint32_t>(p[0]), std::bit_cast<uint32_t>(p[1]), std::bit_cast<uint32_t>(p[2])};
                    auto [it, inserted] = local.emplace(key, uint32_t(local.size()));
                    if (inserted)vertices.push_back(pack(p));
                    packed_indices |= it->second<<(8u*k);
                }
                indices.push_back(luisa::make_uint2(packed_indices, triangle.mesh_id));
                normals.insert(normals.end(), triangle.normals.begin(), triangle.normals.end());
                t.push_back(pack(triangle.color));
                t.push_back(pack(triangle.emission));
                if (texture_count)
                {
                    uint32_t tex = triangle.material_id < material_textures.size() ?
                        material_textures[triangle.material_id] : UINT32_MAX;
                    uv.push_back(luisa::make_float4(triangle.uv[0], triangle.uv[1],
                        triangle.uv[2], triangle.uv[3]));
                    uv.push_back(luisa::make_float4(triangle.uv[4], triangle.uv[5],
                        tex == UINT32_MAX ? -1.f : float(tex), 0.f));
                }
            }

            for (const auto &node : geometry.nodes)
            {
                b.push_back(pack(node.lo));
                b.push_back(pack(node.hi));
                n.push_back(luisa::make_uint4(node.escape, node.first, node.count, 0u));
            }

            scene_min = luisa::make_float3(geometry.lo[0], geometry.lo[1], geometry.lo[2]);
            scene_max = luisa::make_float3(geometry.hi[0], geometry.hi[1], geometry.hi[2]);
            extent = std::max({geometry.hi[0] - geometry.lo[0],
                geometry.hi[1] - geometry.lo[1], geometry.hi[2] - geometry.lo[2]});

            node_count = static_cast<uint32_t>(n.size());
            if (uv.empty()) uv.resize(2u);
            if (pixels.empty()) pixels.push_back(0u);
            if (texture_desc.empty()) texture_desc.resize(1u);
            triangle_uv = gpu.create_buffer<luisa::float4>(uv.size());
            texture_info = gpu.create_buffer<luisa::uint4>(texture_desc.size());
            texture_pixels = gpu.create_buffer<uint32_t>(pixels.size());
            std::fprintf(stderr, "[materials] %u diffuse textures, %.1f MiB texels\n",
                texture_count, double(pixels.size() * sizeof(uint32_t)) / 1048576.0);
            positions = gpu.create_buffer<luisa::float4>(vertices.size());
            triangle_indices = gpu.create_buffer<luisa::uint2>(indices.size());
            vertex_blocks = gpu.create_buffer<uint32_t>(blocks.size());
            triangle_attributes = gpu.create_buffer<luisa::float4>(t.size());
            corner_normals = gpu.create_buffer<uint32_t>(normals.size());
            bounds = gpu.create_buffer<luisa::float4>(b.size());
            nodes = gpu.create_buffer<luisa::uint4>(n.size());
            stream << corner_normals.copy_from(normals.data()) << positions.copy_from(vertices.data()) << triangle_indices.copy_from(indices.data())
                <<vertex_blocks.copy_from(blocks.data())<<triangle_attributes.copy_from(t.data())<< bounds.copy_from(b.data())
                << nodes.copy_from(n.data())
                << triangle_uv.copy_from(uv.data())
                << texture_info.copy_from(texture_desc.data()) << texture_pixels.copy_from(pixels.data())
                << luisa::compute::synchronize();
            std::fprintf(stderr, "[geometry] %u triangles | %zu shared vertices | %.2f MiB triangle data\n", triangle_count, vertices.size(),
                double(vertices.size()*16u+indices.size()*8u+blocks.size()*4u+t.size()*16u)/1048576.);
        }
    };

    static auto finite_scalar(luisa::compute::Float x)
    {
        using namespace luisa::compute;
        return (as<uint32_t>(x) & 0x7f800000u) != 0x7f800000u;
    }

    static auto finite_rgb(luisa::compute::Float3 x)
    {
        return finite_scalar(x.x) & finite_scalar(x.y) & finite_scalar(x.z);
    }

    static auto safe_radiance(luisa::compute::Float3 rgb, luisa::compute::Float3 fallback)
    {
        using namespace luisa::compute;
        Float3 value = fallback;
        if_(finite_rgb(rgb), [&] { value = clamp(rgb, make_float3(0.f), make_float3(65504.f)); });
        return value;
    }

    static auto base_color_uv(const GpuScene &scene, luisa::compute::UInt id,
        luisa::compute::Float b, luisa::compute::Float c, luisa::compute::Float denom,
        const luisa::compute::Buffer<float> *srgb_lut = nullptr)
    {
        using namespace luisa::compute;
        Float3 color = scene.field(id, 3u).xyz();
        if (scene.texture_count)
        {
            auto uv1 = scene.triangle_uv->read(id*2u+1u);
            if_((uv1.z >= 0.f)&(uv1.z<float(scene.texture_count)), [&] {
                if_(denom>1e-20f, [&] {
                    auto uv0 = scene.triangle_uv->read(id*2u);
                    auto uv = uv0.xy() * (1.f - b - c) + uv0.zw() * b + uv1.xy() * c;
                    auto desc = scene.texture_info->read(cast<uint32_t>(uv1.z));
                    Float2 wrap = make_float2(uv.x, 1.f - uv.y);
                    wrap -= floor(wrap);
                    Float2 texel = wrap * make_float2(cast<float>(desc.y), cast<float>(desc.z)) - .5f;
                    Float2 cell = floor(texel), frac = texel - cell;
                    Int x = cast<int>(cell.x), y = cast<int>(cell.y);
                    Float3 rgb = make_float3(0.f);
                    // Wrapped UVs guarantee that the four taps are at most
                    // one texel outside the image. No integer modulo is needed.
                    Int width = cast<int>(desc.y), height = cast<int>(desc.z);
                    UInt x0 = cast<uint32_t>(ite(x<0, width-1, x));
                    UInt y0 = cast<uint32_t>(ite(y<0, height-1, y));
                    UInt x1 = cast<uint32_t>(ite(x+1 >= width, 0, x+1));
                    UInt y1 = cast<uint32_t>(ite(y+1 >= height, 0, y+1));
                    for (uint32_t k = 0; k < 4u; ++k)
                    {
                        auto ix = (k&1u)?x1:x0;
                        auto iy = (k&2u)?y1:y0;
                        UInt packed = scene.texture_pixels->read(desc.x + iy * desc.y + ix);
                        auto red = packed&255u, green = (packed>>8u)&255u, blue = (packed>>16u)&255u;
                        Float3 tex = make_float3(cast<float>(red), cast<float>(green), cast<float>(blue))/255.f;
                        if_(desc.w != 0u, [&] {
                            if (srgb_lut)
                            {
                                tex = make_float3((*srgb_lut)->read(red), (*srgb_lut)->read(green), (*srgb_lut)->read(blue));
                            }
                            else
                            {
                                for (uint32_t channel = 0; channel<3u; ++channel)
                                {
                                    Float v = tex[channel];
                                    tex[channel] = ite(v <= .04045f, v/12.92f, pow((v+.055f)/1.055f, 2.4f));
                                }
                            }
                        });
                        Float w = (k & 1u ? frac.x : 1.f - frac.x) * (k & 2u ? frac.y : 1.f - frac.y);
                        rgb += tex * w;
                    }
                    color = rgb;
                });
            });
        }
        return color;
    }

    static auto trace_shadow(const GpuScene &scene, luisa::compute::Float3 origin, luisa::compute::Float3 direction, luisa::compute::Float far_t, bool any_hit = false)
    {
        using namespace luisa::compute;
        const auto &boxes = scene.bounds;
        const auto &nodes = scene.nodes;
        const uint32_t nn = scene.node_count;
        Float best = far_t;
        UInt hit = 0xffffffffu;
        UInt node = 0u;

        loop([&] {
            if_(node >= nn, [&] { break_(); });
            if (any_hit)if_(hit != 0xffffffffu, [&] {break_(); });

            auto meta = nodes->read(node);
            auto lo = boxes->read(node * 2u).xyz();
            auto hi = boxes->read(node * 2u + 1u).xyz();

            Float near_t = 0.f;
            Float end_t = best;
            Bool valid = true;

            for (uint32_t a = 0; a < 3; ++a)
            {
                if_(abs(direction[a]) < 1e-20f, [&] {
                    valid = valid & (origin[a] >= lo[a]) & (origin[a] <= hi[a]);
                }).else_([&] {
                    Float a0 = (lo[a] - origin[a]) / direction[a];
                    Float a1 = (hi[a] - origin[a]) / direction[a];

                    near_t = max(near_t, min(a0, a1));
                    end_t = min(end_t, max(a0, a1));
                });
            }

            if_(valid & (near_t <= end_t), [&] {
                if_(meta.z == 0u, [&] {
                    node += 1u;
                }).else_([&] {
                    for (auto i : dynamic_range(meta.y, meta.y + meta.z))
                    {
                        auto vertices = scene.vertices(i);
                        auto a = vertices.a, e1 = vertices.b-a, e2 = vertices.c-a;
                        auto p = cross(direction, e2);
                        Float det = dot(e1, p);

                        if_(abs(det) > 1e-12f, [&] {
                            Float inv = 1.f / det;
                            auto q0 = origin - a;
                            Float u = dot(q0, p) * inv;
                            auto q = cross(q0, e1);
                            Float v = dot(direction, q) * inv;
                            Float t = dot(e2, q) * inv;

                            if_((u >= 0.f) & (v >= 0.f) & (u + v <= 1.f) &
                                (t > 0.f) & (t < best), [&] {
                                best = t;
                                hit = i;
                            });
                        });
                        if (any_hit)if_(hit != 0xffffffffu, [&] {break_(); });
                    }

                    node = meta.x;
                });
            }).else_([&] {
                node = meta.x;
            });
        });

        return std::pair{best, hit};
    }


    namespace detail
    {
        namespace probes
        {
            using namespace luisa::compute;
            static constexpr uint32_t SIDE = 256u;
            static constexpr uint32_t INVALID = 0xffffffffu;
            static constexpr float PI = 3.14159265359f;

            // Project the face's direction basis onto the receiver normal
            // once, rather than rebuilding the face basis for every PCF tap.
            static Float3 plane_basis(UInt face, Float3 n)
            {
                Float3 result = make_float3(n.x, -n.z, -n.y);
                if_(face == 1u, [&] {result = make_float3(-n.x, n.z, -n.y); });
                if_(face == 2u, [&] {result = make_float3(n.y, n.x, n.z); });
                if_(face == 3u, [&] {result = make_float3(-n.y, n.x, -n.z); });
                if_(face == 4u, [&] {result = make_float3(n.z, n.x, -n.y); });
                if_(face == 5u, [&] {result = make_float3(-n.z, -n.x, -n.y); });
                return result;
            }

            static auto coordinates(Float3 d)
            {
                Float3 a = abs(d);
                UInt f = 0u;
                Float2 uv = make_float2(0.f);
                if_((a.x >= a.y) & (a.x >= a.z), [&] {
                    uv = make_float2(-d.z, -d.y)/max(a.x, 1e-20f);
                    if_(d.x < 0.f, [&] { f = 1u; uv.x = -uv.x; });
                }).else_([&] {
                    if_(a.y >= a.z, [&] {
                        f = 2u;
                        uv = make_float2(d.x, d.z) / max(a.y, 1e-20f);
                        if_(d.y < 0.f, [&] { f = 3u; uv.y = -uv.y; });
                    }).else_([&] {
                        f = 4u;
                        uv = make_float2(d.x, -d.y) / max(a.z, 1e-20f);
                        if_(d.z < 0.f, [&] { f = 5u; uv.x = -uv.x; });
                    });
                });
                return std::pair{f, uv};
            }

            static auto radical_inverse(UInt bits)
            {
                bits = (bits << 16u) | (bits >> 16u);
                bits = ((bits & 0x55555555u) << 1u) | ((bits & 0xaaaaaaaau) >> 1u);
                bits = ((bits & 0x33333333u) << 2u) | ((bits & 0xccccccccu) >> 2u);
                bits = ((bits & 0x0f0f0f0fu) << 4u) | ((bits & 0xf0f0f0f0u) >> 4u);
                bits = ((bits & 0x00ff00ffu) << 8u) | ((bits & 0xff00ff00u) >> 8u);
                return cast<float>(bits) * 2.3283064365386963e-10f;
            }

            struct Surface
            {
                Float3 normal, geometric;
                Float u, v, area2;
                Bool front;
                UInt mesh;
            };

            static Surface surface(const GpuScene &scene, UInt id, Float3 dir, Float3 p, Bool need_smooth)
            {
                auto info = scene.triangle_indices->read(id);
                UInt base = scene.vertex_blocks->read(id/GpuScene::vertex_block_size), q = info.x;
                auto a = scene.positions->read(base+(q&255u)).xyz();
                auto e1 = scene.positions->read(base+((q>>8u)&255u)).xyz()-a;
                auto e2 = scene.positions->read(base+((q>>16u)&255u)).xyz()-a;
                auto g = cross(e1, e2);
                Float area2 = dot(g, g), den = max(area2, 1e-20f);
                Float3 gn = normalize(g);
                Bool front = dot(gn, dir) <= 0.f;
                auto delta = p-a;
                Float u = clamp(dot(cross(delta, e2), g)/den, 0.f, 1.f);
                Float v = clamp(dot(cross(e1, delta), g)/den, 0.f, 1.f-u);
                Float3 n = gn;
                if_(need_smooth, [&] {
                    auto decode = [&](UInt k) {
                        UInt q = scene.corner_normals->read(id*3u+k);
                        return make_float3(cast<float>(q&1023u), cast<float>((q>>10u)&1023u),
                            cast<float>((q>>20u)&1023u))*(2.f/1023.f)-1.f;
                    };
                    auto smooth = decode(UInt(0u))*(1.f-u-v)+decode(UInt(1u))*u+decode(UInt(2u))*v;
                    if_(dot(smooth, smooth)>1e-8f, [&] {
                        n = normalize(smooth);
                        if_(dot(n, gn)<0.f, [&] {n = -n; });
                    });
                });
                if_(!front, [&] {n = -n; gn = -gn; });
                return {n, gn, u, v, area2, front, info.y};
            }

        }

        // Reflection-only scene resources. Construct once from the same ordered
        // CPU triangles used to upload GpuScene; no duplicated triangle buffers.
        struct SceneData
        {
            luisa::compute::Buffer<luisa::uint4> wide_nodes;
            static constexpr uint32_t wide_width = 8u;
            static constexpr uint32_t wide_invalid = 0xffffffffu, wide_leaf = 0x80000000u;
            // Fixed power-stratified quadrature of the original emissive triangles.
            // RGB flux includes the inverse triangle probability and sample count.
            static constexpr uint32_t direct_samples = 4u;
            struct DirectSample { luisa::float3 position{}, normal{}, flux{}; float area{}; };
            std::array<DirectSample, direct_samples> direct{};
            uint32_t direct_count = 0u;

            // Static receiver sampling for direct environment visibility only.
            luisa::compute::Buffer<luisa::uint2> sky_receivers;
            luisa::compute::Buffer<uint32_t> sky_indices;
            luisa::compute::Buffer<luisa::float4> sky_points;
            uint32_t sky_count = 0u;

            void build_sky_receivers(luisa::compute::Device &gpu, luisa::compute::Stream &stream, const Geometry &geometry, float extent)
            {
                // Small triangles share nearby, similarly oriented surface samples.
                // Large triangles get a subdivided barycentric lattice, so a floor
                // is never assigned a single constant visibility value.
                using Key = std::array<int64_t, 8>;
                struct Hash
                {
                    size_t operator()(const Key &k) const noexcept
                    {
                        size_t h = 0;
                        for (auto v:k)h ^= std::hash<int64_t>{}(v)+size_t(0x9e3779b9u)+(h<<6u)+(h>>2u);
                        return h;
                    }
                };
                using U = uint32_t;
                std::vector<luisa::uint2> receivers;
                std::vector<U> indices;
                std::vector<luisa::float4> points;
                float spacing = std::max(extent/160.f, .015f);
                constexpr U target = 262144u;
                for (U attempt = 0; attempt<5u; ++attempt)
                {
                    receivers.clear(); indices.clear(); points.clear();
                    receivers.reserve(geometry.triangles.size());
                    std::unordered_map<Key, U, Hash> samples;
                    samples.reserve(target);
                    const float cell = spacing*.5f, plane = std::max(spacing*.04f, 1e-5f);
                    auto sample = [&](V p, V n, U mesh, const std::array<int64_t, 3> &normal_key) {
                        V q = sub(p, geometry.lo);
                        // Position and plane quantization are distinct: parallel
                        // opposing surfaces or nearby thin walls should not merge.
                        Key key = {int64_t(std::floor(q[0]/cell)), int64_t(std::floor(q[1]/cell)),
                            int64_t(std::floor(q[2]/cell)), normal_key[0], normal_key[1], normal_key[2],
                            int64_t(std::round(dot(q, n)/plane)), int64_t(mesh)};
                        U id = U(points.size()/2u);
                        auto [it, inserted] = samples.try_emplace(key, id);
                        if (!inserted)return it->second;
                        points.push_back(luisa::make_float4(p[0], p[1], p[2], 0.f));
                        points.push_back(luisa::make_float4(n[0], n[1], n[2], 0.f));
                        return id;
                    };
                    bool retry = false;
                    for (const auto &t:geometry.triangles)
                    {
                        auto e1 = sub(t.b, t.a), e2 = sub(t.c, t.a), e3 = sub(t.c, t.b);
                        auto g = cross(e1, e2);
                        float len = std::sqrt(dot(g, g));
                        V n = len>1e-20f?scale(g, 1.f/len):V{0.f, 1.f, 0.f};
                        const auto center = t.center();
                        const std::array<int64_t, 3> normal_key{
                            int64_t(std::round(n[0]*8.f)), int64_t(std::round(n[1]*8.f)),
                            int64_t(std::round(n[2]*8.f))};
                        float edge = std::sqrt(std::max({dot(e1, e1), dot(e2, e2), dot(e3, e3)}));
                        U grid = edge <= spacing?0u:U(std::clamp(std::ceil(edge/spacing), 2.f, 48.f));
                        if (grid == 0u)
                        {
                            receivers.push_back(luisa::make_uint2(sample(center, n, t.mesh_id, normal_key), 0u));
                        }
                        else
                        {
                            receivers.push_back(luisa::make_uint2(U(indices.size()), grid));
                            for (U y = 0; y <= grid; ++y)for (U x = 0; x <= grid; ++x)
                            {
                                float u = float(x)/float(grid), v = float(y)/float(grid)*(1.f-u);
                                auto p = add(t.a, add(scale(e1, u), scale(e2, v)));
                                // Keep edge samples on the originating triangle.
                                p = add(scale(p, .999f), scale(center, .001f));
                                indices.push_back(sample(p, n, t.mesh_id, normal_key));
                            }
                        }
                        if (attempt<4u && points.size()/2u>target) {retry = true; break; }
                    }
                    if (!retry)break;
                    spacing *= 1.6f;
                }
                sky_count = U(points.size()/2u);
                if (receivers.empty())receivers.push_back(luisa::make_uint2(0u));
                if (indices.empty())indices.push_back(0u);
                if (points.empty())points.resize(2u);
                sky_receivers = gpu.create_buffer<luisa::uint2>(receivers.size());
                sky_indices = gpu.create_buffer<U>(indices.size());
                sky_points = gpu.create_buffer<luisa::float4>(points.size());
                stream<<sky_receivers.copy_from(receivers.data())<<sky_indices.copy_from(indices.data())
                    <<sky_points.copy_from(points.data())<<luisa::compute::synchronize();
                std::fprintf(stderr, "[sky] %u surface samples | spacing %.3f | %zu lattice references\n",
                    sky_count, spacing, indices.size());
            }

            // Collapse the SAH tree into quantized BVH8 groups.
            // Triangle IDs are unchanged: raster, reference and probes share them.
            void build_wide(luisa::compute::Device &gpu, luisa::compute::Stream &stream, const Geometry &geometry)
            {
                using U = uint32_t;
                constexpr U stride = 2u+3u*(wide_width/4u);
                std::vector<luisa::uint4> words;
                auto bits = [](float v) {return std::bit_cast<U>(v); };
                auto area = [](const Node &n) {
                    auto d = sub(n.hi, n.lo); return double(d[0])*d[1]+double(d[1])*d[2]+double(d[2])*d[0];
                };
                auto emit = [&](auto && self, U root)->U{
                    U group = U(words.size()/stride);
                    words.resize(words.size()+stride, luisa::make_uint4(0u));
                    std::array<U, 8> frontier{};
                    U count = 1u; frontier[0] = root;
                    while (count<wide_width)
                    {
                        U choice = wide_invalid; double best = -1.;
                        for (U k = 0; k<count; ++k)
                        {
                            const auto &n = geometry.nodes[frontier[k]];
                            if (!n.count && area(n)>best) {choice = k; best = area(n); }
                        }
                        if (choice == wide_invalid)break;
                        U left = frontier[choice]+1u, right = geometry.nodes[left].escape;
                        for (U k = count; k>choice+1u; --k)frontier[k] = frontier[k-1u];
                        frontier[choice] = left; frontier[choice+1u] = right; ++count;
                    }
                    const auto &parent = geometry.nodes[root];
                    V base{}, step{};
                    for (U a = 0; a<3; ++a)
                    {
                        double pad = std::max(1e-7, (std::abs(double(parent.lo[a]))+std::abs(double(parent.hi[a])))*2e-6);
                        base[a] = std::nextafter(float(double(parent.lo[a])-pad), -INFINITY);
                        step[a] = std::nextafter(float((double(parent.hi[a])+pad-double(base[a]))/255.), INFINITY);
                    }
                    size_t address = size_t(group)*stride;
                    // The previously unused fourth words identify the corresponding
                    // original binary subtree. No additional storage or hierarchy.
                    words[address] = luisa::make_uint4(bits(base[0]), bits(base[1]), bits(base[2]), root);
                    words[address+1u] = luisa::make_uint4(bits(step[0]), bits(step[1]), bits(step[2]), parent.escape);
                    for (U k = 0; k<wide_width; ++k)
                    {
                        U ref = wide_invalid, ql = 0u, qh = 0u;
                        if (k<count)
                        {
                            const auto &n = geometry.nodes[frontier[k]];
                            for (U a = 0; a<3; ++a)
                            {
                                double x = (double(n.lo[a])-base[a])/step[a], y = (double(n.hi[a])-base[a])/step[a];
                                ql |= U(std::clamp(std::floor(x)-1., 0., 255.))<<(8u*a);
                                qh |= U(std::clamp(std::ceil(y)+1., 0., 255.))<<(8u*a);
                            }
                            ref = n.count?(wide_leaf|(n.count<<24u)|n.first):self(self, frontier[k]);
                        }
                        U block = 2u+(k/4u)*3u, lane = k%4u;
                        words[address+block][lane] = ref;
                        words[address+block+1u][lane] = ql;
                        words[address+block+2u][lane] = qh;
                    }
                    return group;
                };
                emit(emit, 0u);
                wide_nodes = gpu.create_buffer<luisa::uint4>(words.size());
                stream<<wide_nodes.copy_from(words.data())<<luisa::compute::synchronize();
                std::fprintf(stderr, "[reflection BVH%u] %u groups | %.2f MiB quantized bounds\n",
                    wide_width, U(words.size()/stride), double(words.size()*sizeof(words[0]))/1048576.);
            }

            void build_direct(const Geometry &geometry)
            {
                const auto &light_ids = geometry.lights;
                const auto cdf = emitter_cdf(geometry);
                if (!cdf.empty() && cdf.back()>0.f)
                {
                    for (uint32_t k = 0; k<direct_samples; ++k)
                    {
                        float u = (float(k)+.5f)/float(direct_samples);
                        size_t j = std::min(size_t(std::upper_bound(cdf.begin(), cdf.end(), u)-cdf.begin()), light_ids.size()-1u);
                        const auto &t = geometry.triangles[light_ids[j]];
                        auto e1 = sub(t.b, t.a), e2 = sub(t.c, t.a), gn = cross(e1, e2);
                        float twice_area = std::sqrt(dot(gn, gn));
                        float probability = cdf[j]-(j?cdf[j-1u]:0.f);
                        if (twice_area <= 1e-12f || probability <= 0.f)continue;
                        float a = std::sqrt((float(k)+.5f)/float(direct_samples));
                        float b = float((k*3u+1u)%direct_samples+.5f)/float(direct_samples);
                        auto p = add(t.a, add(scale(e1, a*(1.f-b)), scale(e2, a*b)));
                        auto n = scale(gn, 1.f/twice_area);
                        auto flux = scale(t.emission, .5f*twice_area/(probability*float(direct_samples)));
                        direct[direct_count++] = {luisa::make_float3(p[0], p[1], p[2]), luisa::make_float3(n[0], n[1], n[2]),
                            luisa::make_float3(flux[0], flux[1], flux[2]), .5f*twice_area/(probability*float(direct_samples))};
                    }
                }
            }

            SceneData(luisa::compute::Device &gpu, luisa::compute::Stream &stream, const GpuScene &scene, const Geometry &geometry)
            {
                build_wide(gpu, stream, geometry);
                build_sky_receivers(gpu, stream, geometry, scene.extent);
                build_direct(geometry);
            }
        };

        class DirectLighting
        {
            using F3 = luisa::float3;
            using F4 = luisa::float4;
            using U = uint32_t;
            const GpuScene &_scene;
            const SceneData &_acceleration;
            luisa::compute::Image<float> _depth;
            const luisa::compute::Image<U> *_sun_raster = nullptr;
            luisa::compute::Buffer<luisa::float2> _sky;
            luisa::compute::Shader1D<U> _copy;
            luisa::compute::Shader1D<> _prepare_sky_pattern;
            luisa::compute::Buffer<F4> _sky_pattern;
            luisa::compute::Shader1D<U> _prepare_sky_receivers;
            luisa::compute::Buffer<F4> _sky_receiver_frames;
            luisa::compute::Shader1D<> _bake_sky;
            luisa::compute::Shader1D<U> _reduce_sky;
            luisa::compute::Buffer<float> _sky_ray_results;
            U _next = 0u, _sky_next = 0u;
            bool _sun_ready = false;
            bool _pattern_ready = false;
            float _azimuth = -1000.f, _elevation = -1000.f;
            F3 _sun_f{}, _sun_r{}, _sun_u{};

            static luisa::compute::Float3 constant(F3 p)
            {return luisa::compute::make_float3(p.x, p.y, p.z); }

            float radius() const
            {
                auto d = _scene.scene_max-_scene.scene_min;
                return std::max(.505f*std::sqrt(d.x*d.x+d.y*d.y+d.z*d.z), .1f);
            }
            float bias() const{return std::max(.0001f, radius()*1e-5f); }
            F3 center() const{return (_scene.scene_min+_scene.scene_max)*.5f; }

            void sun_basis(float azimuth, float elevation)
            {
                constexpr float rad = 3.14159265359f/180.f;
                float a = azimuth*rad, e = elevation*rad;
                _sun_f = luisa::make_float3(-std::cos(e)*std::cos(a), -std::sin(e), -std::cos(e)*std::sin(a));
                _sun_r = luisa::make_float3(-std::sin(a), 0.f, std::cos(a));
                auto f = _sun_f, r = _sun_r;
                _sun_u = luisa::make_float3(f.y*r.z-f.z*r.y, f.z*r.x-f.x*r.z, f.x*r.y-f.y*r.x);
            }

            luisa::compute::Float sun_visibility(luisa::compute::Float3 p, luisa::compute::Float3 gn,
                luisa::compute::Float3 f, luisa::compute::Float3 r, luisa::compute::Float3 u)
            {
                using namespace luisa::compute;
                auto v = p-constant(center())+f*(2.f*radius());
                auto uv = make_float2(dot(v, r), -dot(v, u))/radius();
                auto pixel = (uv*.5f+.5f)*float(SUN_SIDE)-.5f;
                auto cell = floor(pixel+.5f);
                Float depth = dot(v, f), den = dot(gn, f);
                Float2 slopes = make_float2(0.f);
                if_(abs(den)>.02f, [&] {
                    slopes = make_float2(-dot(gn, r), dot(gn, u))*(2.f*radius()/float(SUN_SIDE))/den;
                });
                Float value = 0.f, weights = 0.f;
                Int cx = cast<int>(cell.x), cy = cast<int>(cell.y);
                auto offset = cell-pixel;
                auto compare = [&](Int x, Int y, Float dx, Float dy) {
                    auto q = (*_sun_raster)->read(make_uint2(cast<U>(x), cast<U>(y)));
                    Float stored = ite(q.x != 0xffffffffu, as<float>(q.y), 1e30f);
                    return ite(depth+dot(make_float2(dx, dy), slopes) <= stored+bias()*3.f, 1.f, 0.f);
                };
                // The normal case is wholly inside the shadow map. Perform the
                // same nine receiver-plane-corrected comparisons without nine
                // divergent address/weight tests. The boundary path preserves
                // the previous outside-map-visible behavior.
                Bool interior = (cx >= 1)&(cy >= 1)&(cx<int(SUN_SIDE)-1)&(cy<int(SUN_SIDE)-1);
                if_(interior, [&] {
                    Float3 dx = make_float3(offset.x-1.f, offset.x, offset.x+1.f);
                    auto wx = max(make_float3(0.f), 1.5f-abs(dx));
                    for (auto j:dynamic_range(3u))
                    {
                        Int y = cy+cast<int>(j)-1;
                        Float dy = offset.y+cast<float>(j)-1.f;
                        Float wy = max(0.f, 1.5f-abs(dy));
                        for (U i = 0u; i<3u; ++i)
                        {
                            Float w = wx[i]*wy;
                            value += compare(cx+int(i)-1, y, dx[i], dy)*w;
                            weights += w;
                        }
                    }
                }).else_([&] {
                    for (auto j:dynamic_range(3u))
                    {
                        Int y = cy+cast<int>(j)-1;
                        Float dy = offset.y+cast<float>(j)-1.f;
                        Float wy = max(0.f, 1.5f-abs(dy));
                        for (auto i:dynamic_range(3u))
                        {
                            Int x = cx+cast<int>(i)-1;
                            Float dx = offset.x+cast<float>(i)-1.f;
                            Float w = max(0.f, 1.5f-abs(dx))*wy;
                            Float visible = 1.f;
                            if_((w>0.f)&(x >= 0)&(y >= 0)&(x<int(SUN_SIDE))&(y<int(SUN_SIDE)), [&] {
                                visible = compare(x, y, dx, dy);
                            });
                            value += visible*w; weights += w;
                        }
                    }
                });
                return value/max(weights, 1e-6f);
            }

            luisa::compute::Float sky_sample_value(luisa::compute::UInt sample, luisa::compute::Bool front)
            {
                using namespace luisa::compute;
                auto q = _sky->read(sample);
                return ite(front, q.x, q.y);
            }

            luisa::compute::Float sky_visibility(luisa::compute::UInt id, const probes::Surface &surface)
            {
                using namespace luisa::compute;
                auto desc = _acceleration.sky_receivers->read(id);
                auto front = surface.front;
                Float value = 0.f;
                if_(desc.y == 0u, [&] {value = sky_sample_value(desc.x, front); })
                    .else_([&] {
                        auto u = surface.u, v = surface.v;
                        Float2 q = make_float2(u, clamp(v/max(1.f-u, 1e-6f), 0.f, 1.f))*cast<float>(desc.y);
                        auto cell = floor(q), frac = q-cell;
                        UInt x = min(cast<U>(cell.x), desc.y), y = min(cast<U>(cell.y), desc.y);
                        for (U k = 0; k<4u; ++k)
                        {
                            UInt ix = min(x+(k&1u), desc.y), iy = min(y+(k>>1u), desc.y);
                            Float w = (k&1u?frac.x:1.f-frac.x)*(k&2u?frac.y:1.f-frac.y);
                            if_(w>0.f, [&] {
                                UInt sample = _acceleration.sky_indices->read(desc.x+iy*(desc.y+1u)+ix);
                                value += sky_sample_value(sample, front)*w;
                            });
                        }
                    });
                return clamp(value, 0.f, 1.f);
            }

            luisa::compute::Float source_visibility(luisa::compute::Float3 source, luisa::compute::Float3 p,
                luisa::compute::Float3 gn, luisa::compute::UInt index)
            {
                using namespace luisa::compute;
                using namespace probes;
                auto v = p+gn*bias()-source;
                Float len = length(v), result = 0.f;
                if_(len>bias(), [&] {
                    auto [face, uv] = coordinates(v);
                    auto pixel = (uv*.5f+.5f)*float(SIDE)-.5f;
                    auto cell = floor(pixel), frac = pixel-cell;
                    auto basis = plane_basis(face, gn);
                    Float plane = dot(v, gn);
                    Float tolerance = max(bias()*4.f, len*.0005f);
                    UInt atlas_x = face*SIDE, atlas_y = index*SIDE;
                    for (U k = 0; k<4u; ++k)
                    {
                        Int x = cast<int>(cell.x)+int(k&1u), y = cast<int>(cell.y)+int(k>>1u);
                        UInt ix = cast<U>(clamp(x, 0, int(SIDE-1u))), iy = cast<U>(clamp(y, 0, int(SIDE-1u)));
                        Float w = (k&1u?frac.x:1.f-frac.x)*(k&2u?frac.y:1.f-frac.y);
                        if_(w>0.f, [&] {
                            Float stored = _depth->read(make_uint2(atlas_x+ix, atlas_y+iy)).x;
                            // The largest possible plane correction uses |den|>.02.
                            // Empty texels cannot occlude any finite expected depth
                            // within this conservative bound.
                            if_((stored == 1e30f)&(max(len, abs(plane)*50.f)<1e29f), [&] {
                                result += w;
                            }).else_([&] {
                                Float u = (cast<float>(ix)+.5f)*2.f/float(SIDE)-1.f;
                                Float wv = (cast<float>(iy)+.5f)*2.f/float(SIDE)-1.f;
                                Float den = (basis.x+basis.y*u+basis.z*wv)/sqrt(1.f+u*u+wv*wv);
                                Float expected = len;
                                if_(abs(den)>.02f, [&] {expected = max(0.f, plane/den); });
                                result += ite(expected <= stored+tolerance, 1.f, 0.f)*w;
                            });
                        });
                    }
                });
                return result;
            }


        public:
            static constexpr U SIDE = 512u, SUN_SIDE = 2048u, SKY_SPP = 64u, SKY_BATCH = 128u, SKY_MOVING_BATCH = 64u;
            DirectLighting(const GpuScene &scene, const SceneData &acceleration):_scene(scene), _acceleration(acceleration) {}
            static F3 face_axis(U face, U axis)
            {
                static constexpr float basis[6][3][3] = {
                    {{1, 0, 0}, {0, 0, -1}, {0, 1, 0}}, {{-1, 0, 0}, {0, 0, 1}, {0, 1, 0}},
                    {{0, 1, 0}, {1, 0, 0}, {0, 0, -1}}, {{0, -1, 0}, {1, 0, 0}, {0, 0, 1}},
                    {{0, 0, 1}, {1, 0, 0}, {0, 1, 0}}, {{0, 0, -1}, {-1, 0, 0}, {0, 1, 0}}
                };
                return luisa::make_float3(basis[face][axis][0], basis[face][axis][1], basis[face][axis][2]);
            }

            void init(luisa::compute::Device &gpu, luisa::compute::Stream &stream, const luisa::compute::Image<U> &raster, const luisa::compute::Image<U> &sun_raster)
            {
                using namespace luisa::compute;
                // Store the unchanged FP32 shadow samples in a spatial atlas.
                // Four adjacent PCF reads use image locality, and the fused
                // shader no longer consumes a storage-buffer descriptor here.
                _depth = gpu.create_image<float>(PixelStorage::FLOAT1,
                    luisa::make_uint2(_acceleration.direct_count?6u*SIDE:1u,
                        std::max(_acceleration.direct_count*SIDE, 1u)));
                _sun_raster = &sun_raster;
                _sky = gpu.create_buffer<luisa::float2>(std::max(_acceleration.sky_count, 1u));
                _sky_ray_results = gpu.create_buffer<float>(SKY_BATCH*2u*SKY_SPP);
                _sky_pattern = gpu.create_buffer<F4>(SKY_SPP);
                _sky_receiver_frames = gpu.create_buffer<F4>(SKY_BATCH*4u);
                _prepare_sky_pattern = gpu.compile<1>([&] {
                    UInt k = dispatch_id().x;
                    Float s = (cast<float>(k)+.5f)/float(SKY_SPP);
                    Float u = s*s, phi = 2.f*probes::PI*probes::radical_inverse(k);
                    _sky_pattern->write(k, make_float4(s*cos(phi), s*sin(phi), sqrt(1.f-u), 2.f*s));
                });
                {
                    _copy = gpu.compile<1>([&, raster = &raster](UInt map) {
                        UInt i = dispatch_id().x;
                        auto q = (*raster)->read(make_uint2(i%SIDE, i/SIDE));
                        Float z = 1e30f;
                        if_(q.x != 0xffffffffu, [&] {
                            Float u = (cast<float>(i%SIDE)+.5f)*2.f/float(SIDE)-1.f;
                            Float v = (cast<float>(i/SIDE)+.5f)*2.f/float(SIDE)-1.f;
                            z = as<float>(q.y)*sqrt(1.f+u*u+v*v);
                        });
                        _depth->write(make_uint2((map%6u)*SIDE+i%SIDE, (map/6u)*SIDE+i/SIDE), make_float4(z, 0.f, 0.f, 0.f));
                    });
                }
                // Cosine-weighted hemisphere visibility. The same escape test as
                // the reference tracer, but terminated at the very first hit.
                // No emissive contribution or bounced radiance is ever stored.
                // One invocation per ray, instead of serializing 128
                // independent traversals inside each receiver invocation.
                // Every receiver shares one frame across both hemispheres.
                // Reversing the normal reverses the tangent, but not the bitangent.
                _prepare_sky_receivers = gpu.compile<1>([&](UInt start) {
                    UInt i = dispatch_id().x, source = (start+i)*2u;
                    auto p = _acceleration.sky_points->read(source).xyz();
                    auto gn = _acceleration.sky_points->read(source+1u).xyz();
                    Float eps = max(1e-5f, 1e-7f*max(abs(p.x), max(abs(p.y), abs(p.z))));
                    Float3 axis = make_float3(0.f, 1.f, 0.f);
                    if_(abs(gn.y)>.9f, [&] {axis = make_float3(1.f, 0.f, 0.f); });
                    auto tangent = normalize(cross(axis, gn));
                    auto bitangent = cross(gn, tangent);
                    auto front_origin = p+gn*eps, back_origin = p-gn*eps;
                    _sky_receiver_frames->write(i*4u, make_float4(front_origin, back_origin.x));
                    _sky_receiver_frames->write(i*4u+1u, make_float4(gn, back_origin.y));
                    _sky_receiver_frames->write(i*4u+2u, make_float4(tangent, back_origin.z));
                    _sky_receiver_frames->write(i*4u+3u, make_float4(bitangent, 0.f));
                });
                _bake_sky = gpu.compile<1>([&] {
                    UInt index = dispatch_id().x;
                    UInt i = index/(2u*SKY_SPP);
                    UInt side = (index/SKY_SPP)%2u, k = index%SKY_SPP;
                    auto position = _sky_receiver_frames->read(i*4u);
                    auto normal = _sky_receiver_frames->read(i*4u+1u);
                    auto tangent = _sky_receiver_frames->read(i*4u+2u);
                    auto b = _sky_receiver_frames->read(i*4u+3u).xyz();
                    auto origin = ite(side == 0u, position.xyz(), make_float3(position.w, normal.w, tangent.w));
                    auto n = ite(side == 0u, normal.xyz(), -normal.xyz());
                    auto t = ite(side == 0u, tangent.xyz(), -tangent.xyz());
                    auto sample = _sky_pattern->read(k);
                    auto d = normalize(t*sample.x+b*sample.y+n*sample.z);
                    auto hit = trace_shadow(_scene, origin, d, 1e30f, true);
                    _sky_ray_results->write(index, ite(hit.second == 0xffffffffu, sample.w, 0.f));
                });
                // Keep the original sample weights and summation order.
                _reduce_sky = gpu.compile<1>([&](UInt start) {
                    UInt i = dispatch_id().x, base = i*2u*SKY_SPP;
                    Float front = 0.f, back = 0.f;
                    for (auto k:dynamic_range(SKY_SPP))
                    {
                        front += _sky_ray_results->read(base+k);
                        back += _sky_ray_results->read(base+SKY_SPP+k);
                    }
                    _sky->write(start+i, make_float2(front, back)/float(SKY_SPP));
                });
            }

            static bool active_color(const std::array<float, 3> &color)
            {
                return color[0] != 0.f || color[1] != 0.f || color[2] != 0.f;
            }
            static bool needs_sun(const Settings &s)
            {
                return s.sun_enabled && s.sun_strength>0.f && active_color(s.sun_color);
            }
            static bool needs_sky(const Settings &s)
            {
                return s.sky_enabled && s.environment>0.f && active_color(s.sky_color);
            }
            bool pending(const Settings &s) const
            {
                return (needs_sun(s) && (!_sun_ready || s.sun_azimuth != _azimuth || s.sun_elevation != _elevation)) || 
                    _next<6u*_acceleration.direct_count || 
                    (needs_sky(s) && _sky_next<_acceleration.sky_count);
            }

            template<typename Draw>
            bool update(luisa::compute::Stream &stream, const Settings &settings, Draw draw, bool bake, bool moving)
            {
                const bool need_sun = needs_sun(settings), need_sky = needs_sky(settings);
                if (settings.sun_azimuth != _azimuth || settings.sun_elevation != _elevation)
                {
                    _azimuth = settings.sun_azimuth; _elevation = settings.sun_elevation;
                    sun_basis(_azimuth, _elevation);
                    _sun_ready = false;
                }
                // The caller already compares Settings for cached output.
                // This function reports only newly published bake data.
                if (!bake)return false;
                if (need_sun && !_sun_ready)
                {
                    auto eye = center()-_sun_f*(2.f*radius());
                    draw(eye, _sun_f, _sun_r, _sun_u, radius(), 4.f*radius(), true);
                    _sun_ready = true;
                    return true;
                }
                if (_next<6u*_acceleration.direct_count)
                {
                    U map = _next++, face = map%6u;
                    auto f = face_axis(face, 0u), r = face_axis(face, 1u), u = face_axis(face, 2u);
                    auto eye = _acceleration.direct[map/6u].position;
                    draw(eye, f, r, u, 1.f, 0.f, false); stream<<_copy(map).dispatch(SIDE*SIDE);
                    return _next == 6u*_acceleration.direct_count;
                }
                if (need_sky && _sky_next<_acceleration.sky_count)
                {
                    if (!_pattern_ready)
                    {
                        stream<<_prepare_sky_pattern().dispatch(SKY_SPP);
                        _pattern_ready = true;
                    }
                    U count = std::min(moving?SKY_MOVING_BATCH:SKY_BATCH, _acceleration.sky_count-_sky_next);
                    stream<<_prepare_sky_receivers(_sky_next).dispatch(count)
                        <<_bake_sky().dispatch(count*2u*SKY_SPP)
                        <<_reduce_sky(_sky_next).dispatch(count);
                    _sky_next += count;
                    return _sky_next == _acceleration.sky_count;
                }
                return false;
            }

            U submitted_shadow_faces() const{return _next; }
            U total_shadow_faces() const{return 6u*_acceleration.direct_count; }
            U submitted_sky_receivers() const{return _sky_next; }
            U total_sky_receivers() const{return _acceleration.sky_count; }

            // The same ordered stream writes the baked maps before shading.
            // Their publication state and light parameters are dispatch uniforms,
            // not per-pixel storage-buffer reads or separate update kernels.
            struct Uniforms
            {
                F3 sun, sky, f, r, u;
                U valid;
            };
            Uniforms uniforms(const Settings &settings) const
            {
                auto color = [](const std::array<float, 3> &v) {return luisa::make_float3(v[0], v[1], v[2]); };
                auto sun = color(settings.sun_color)*(settings.sun_enabled?settings.sun_strength:0.f);
                auto sky = color(settings.sky_color)*(settings.sky_enabled?settings.environment:0.f);
                auto nonzero = [](F3 c) {return c.x != 0.f || c.y != 0.f || c.z != 0.f; };
                U valid = (_sun_ready && nonzero(sun)?1u:0u)|
                    (_acceleration.sky_count && _sky_next == _acceleration.sky_count && nonzero(sky)?2u:0u)|
                    (_acceleration.direct_count && _next == 6u*_acceleration.direct_count?4u:0u);
                return {sun, sky, _sun_f, _sun_r, _sun_u, valid};
            }

            struct State
            {
                luisa::compute::Float3 sun, sky, f, r, u;
                luisa::compute::Bool sun_valid, sky_valid, emit_valid;
            };

            static State state(luisa::compute::Float3 sun, luisa::compute::Float3 sky,
                luisa::compute::Float3 f, luisa::compute::Float3 r, luisa::compute::Float3 u, luisa::compute::UInt valid)
            {
                return {sun, sky, f, r, u, (valid&1u) != 0u, (valid&2u) != 0u, (valid&4u) != 0u};
            }

            // All values are incident irradiance / pi, ready for multiplication
            // by the receiver's diffuse albedo. Sun strength is normal irradiance.
            static luisa::compute::Bool has_light(const State &lights)
            {
                return lights.sun_valid|lights.sky_valid|lights.emit_valid;
            }

            luisa::compute::Float3 irradiance(luisa::compute::UInt id, luisa::compute::Float3 p,
                const probes::Surface &surface, const State &lights)
            {
                using namespace luisa::compute;
                auto n = surface.normal, gn = surface.geometric;
                Float3 incoming = make_float3(0.f);
                if_(lights.sun_valid, [&] {
                    auto l = -lights.f;
                    Float cosine = max(dot(n, l), 0.f);
                    if_((cosine>0.f)&(dot(gn, l)>0.f), [&] {
                        incoming += lights.sun*(cosine*sun_visibility(p, gn, lights.f, lights.r, lights.u)/probes::PI);
                    });
                });
                if (_acceleration.sky_count)if_(lights.sky_valid, [&]
                {
                    incoming += lights.sky*sky_visibility(id, surface);
                });
                if (_acceleration.direct_count)if_(lights.emit_valid, [&]
                {
                    for (auto k:dynamic_range(_acceleration.direct_count))
                    {
                        // Only four immutable power-stratified sources exist.
                        // Select literal values, not three dependent buffer reads.
                        Float3 source = constant(_acceleration.direct[0].position);
                        Float3 sn = constant(_acceleration.direct[0].normal);
                        Float3 flux = constant(_acceleration.direct[0].flux);
                        Float area = _acceleration.direct[0].area;
                        for (U j = 1u; j<_acceleration.direct_count; ++j)
                        {
                            const auto &v = _acceleration.direct[j];
                            if_(k == j, [&] {
                                source = constant(v.position); sn = constant(v.normal);
                                flux = constant(v.flux); area = v.area;
                            });
                        }
                        auto d = source-p;
                        Float d2 = dot(d, d);
                        Float nd = dot(n, d), gd = dot(gn, d);
                        if_((d2>bias()*bias())&(nd>0.f)&(gd>0.f), [&] {
                            Float sd = abs(dot(sn, d));
                            if_(sd>0.f, [&] {
                                Float visibility = source_visibility(source, p, gn, k);
                                if_(visibility>0.f, [&] {
                                    Float inv = 1.f/sqrt(max(d2, 1e-12f));
                                    Float c = nd*inv, e = sd*inv;
                                    incoming += flux*(c*e*visibility/
                                        (probes::PI*max(d2+area/probes::PI, bias()*bias())));
                                });
                            });
                        });
                    }
                });
                return safe_radiance(incoming, make_float3(0.f));
            }
        };

        class ReflectionGeometry
        {
            using U = uint32_t;
            static constexpr U SIDE = probes::SIDE;
            static constexpr U INVALID = probes::INVALID;
            const GpuScene &_scene;
            const SceneData &_acceleration;
            luisa::compute::Image<U> _ids;
            luisa::compute::Shader1D<U> _capture;

        public:
            ReflectionGeometry(const GpuScene &scene, const SceneData &acceleration):_scene(scene), _acceleration(acceleration) {}

            void init(luisa::compute::Device &gpu, const luisa::compute::Image<U> &visibility)
            {
                using namespace luisa::compute;
                _ids = gpu.create_image<U>(PixelStorage::INT1, luisa::make_uint2(SIDE*6u, SIDE));
                _capture = gpu.compile<1>([&, visibility = &visibility](UInt face) {
                    UInt i = dispatch_id().x;
                    auto q = (*visibility)->read(make_uint2(i%SIDE, i/SIDE));
                    Float t = as<float>(q.y);
                    Bool valid = (q.x<_scene.triangle_count)&finite_scalar(t)&(t>0.f)&(t<1e29f);
                    _ids->write(make_uint2(face*SIDE+i%SIDE, i/SIDE), make_uint4(ite(valid, q.x, INVALID), 0u, 0u, 0u));
                });
            }

            void capture(luisa::compute::Stream &stream, U face)
            {
                stream<<_capture(face).dispatch(SIDE*SIDE);
            }

            luisa::compute::UInt hint(luisa::compute::Float3 d, luisa::compute::UInt ready_faces)
            {
                using namespace luisa::compute; using namespace probes;
                auto [face, uv] = coordinates(d);
                UInt id = INVALID;
                if_(face<ready_faces, [&] {
                    auto cell = clamp(floor((uv*.5f+.5f)*float(SIDE)), make_float2(0.f), make_float2(float(SIDE-1u)));
                    id = _ids->read(make_uint2(face*SIDE+cast<U>(cell.x), cast<U>(cell.y))).x;
                });
                return id;
            }

            // Closest-hit query on the existing scene BVH. A captured triangle
            // is only a distance hint; it never replaces the occlusion query.
            // Precompute reciprocal direction and watertight ray-space transform
            // once per ray, instead of dividing at each box / triangle.
            template<typename Hint>
            auto trace_exact(luisa::compute::UInt receiver, luisa::compute::UInt previous_id,
                luisa::compute::Float3 origin, luisa::compute::Float3 direction, Hint hint)
            {
                using namespace luisa::compute;
                Float best = 1e30f; UInt hit = INVALID;
                Bool3 parallel = abs(direction)<make_float3(1e-20f);
                Float3 inverse = make_float3(0.f);
                for (U a = 0u; a<3u; ++a)if_(!parallel[a], [&] {inverse[a] = 1.f/direction[a]; });
                UInt kz = 0u;
                if_(abs(direction.y)>abs(direction.x), [&] {kz = 1u; });
                if_(abs(direction.z)>abs(direction[kz]), [&] {kz = 2u; });
                UInt kx = ite(kz == 2u, 0u, kz+1u), ky = ite(kz == 0u, 2u, kz-1u);
                if_(direction[kz]<0.f, [&] {UInt q = kx; kx = ky; ky = q; });
                Float sx = direction[kx]/direction[kz], sy = direction[ky]/direction[kz], sz = 1.f/direction[kz];
                auto project = [&](Float3 p) {
                    Float z = p[kz]; return make_float3(p[kx]-sx*z, p[ky]-sy*z, z*sz);
                };
                auto edge = [](Float a, Float b, Float c, Float d) {
                    Float cd = c*d; return fma(a, b, -cd)+fma(-c, d, cd);
                };
                // The leaf's triangle IDs are contiguous in the existing
                // compressed vertex layout. Hoist the dependent block-base read.
                auto test_with_base = [&](UInt id, UInt base) {
                    if_((id != receiver)&(id<U(_scene.triangle_count)), [&] {
                        UInt q = _scene.triangle_indices->read(id).x;
                        auto a = project(_scene.positions->read(base+(q&255u)).xyz()-origin);
                        auto b = project(_scene.positions->read(base+((q>>8u)&255u)).xyz()-origin);
                        auto c = project(_scene.positions->read(base+((q>>16u)&255u)).xyz()-origin);
                        Float u = edge(c.x, b.y, c.y, b.x), v = edge(a.x, c.y, a.y, c.x), w = edge(b.x, a.y, b.y, a.x);
                        Bool mixed = ((u<0.f)|(v<0.f)|(w<0.f))&((u>0.f)|(v>0.f)|(w>0.f));
                        Float det = u+v+w;
                        if_(!mixed&(det != 0.f), [&] {
                            Float scaled = u*a.z+v*b.z+w*c.z;
                            Float sign = ite(det<0.f, -1.f, 1.f);
                            if_((scaled*sign>0.f)&(scaled*sign<best*abs(det)), [&] {best = scaled/det; hit = id; });
                        });
                    });
                };
                auto test = [&](UInt id) {
                    if_((id != receiver)&(id<U(_scene.triangle_count)), [&] {
                        test_with_base(id, _scene.vertex_blocks->read(id/GpuScene::vertex_block_size));
                    });
                };
                // A previous-frame ID is only a candidate, never an accepted
                // visibility result. If it misses, use the geometry cubemap.
                if_(previous_id != INVALID, [&] {test(previous_id); });
                if_(hit == INVALID, [&] {
                    auto candidate_id = hint();
                    if_((candidate_id != INVALID)&(candidate_id != previous_id), [&] {test(candidate_id); });
                });
                // This triangle was already tested against this exact ray.
                // Its distance has already tightened best; revisiting it cannot improve it.
                UInt tested_hit = hit;
                auto test_leaf = [&](UInt first, UInt count) {
                    UInt block = first/GpuScene::vertex_block_size;
                    UInt base = _scene.vertex_blocks->read(block), other = base;
                    // Current source BVH leaves contain at most four triangles.
                    // Handle a block boundary without repeating reads per triangle.
                    UInt end = first+count;
                    if_((end-1u)/GpuScene::vertex_block_size != block, [&] {
                        other = _scene.vertex_blocks->read((end-1u)/GpuScene::vertex_block_size);
                    });
                    for (auto id:dynamic_range(first, end))if_(id != tested_hit, [&]
                    {
                        test_with_base(id, ite(id/GpuScene::vertex_block_size == block, base, other));
                    });
                };
                // A short per-ray stack reduces local-memory pressure. If a
                // particular group would exceed it, finish just that original
                // binary subtree and resume the already-pending siblings.
                auto finish_subtree = [&](UInt root, UInt stop) {
                    UInt node = root;
                    loop([&] {
                        if_(node >= stop, [&] {break_(); });
                        auto lo = _scene.bounds->read(node*2u).xyz(), hi = _scene.bounds->read(node*2u+1u).xyz();
                        auto meta = _scene.nodes->read(node);
                        Float near_t = 0.f, far_t = best; Bool valid = true;
                        for (U a = 0u; a<3u; ++a)
                        {
                            Float pad = max(1e-6f, (abs(lo[a])+abs(hi[a])+abs(origin[a]))*4e-7f);
                            Float l = lo[a]-pad, h = hi[a]+pad;
                            if_(parallel[a], [&] {
                                // Exact zero outside the slab is a miss. For tiny
                                // nonzero directions leave the interval conservative.
                                if_(direction[a] == 0.f, [&] {valid = valid&(origin[a] >= l)&(origin[a] <= h); });
                            }).else_([&] {
                                Float x = (l-origin[a])*inverse[a], y = (h-origin[a])*inverse[a];
                                Float guard = max(abs(x), abs(y))*4e-7f;
                                near_t = max(near_t, min(x, y)-guard); far_t = min(far_t, max(x, y)+guard);
                            });
                        }
                        if_(valid&(near_t <= far_t), [&] {
                            if_(meta.z == 0u, [&] {node += 1u; }).else_([&] {
                                test_leaf(meta.y, meta.z);
                                node = meta.x;
                            });
                        }).else_([&] {node = meta.x; });
                    });
                };
                // Four child slabs evaluated in parallel; BVH8 contains two
                // such blocks. Near-first ordering tightens the closest interval
                // before visiting distant siblings.
                // Store each pending child and its distance together. A pop
                // now performs one indexed local-memory access, not two.
                constexpr U STACK_CAPACITY = 12u;
                ArrayVar<luisa::uint2, STACK_CAPACITY> stack;
                // These slots have compile-time indices. Keep them as scalar
                // DSL locals, rather than dynamically addressable arrays.
                std::array<UInt, 8> refs;
                std::array<Float, 8> distances;
                UInt sp = 0u, group = 0u;
                constexpr U width = SceneData::wide_width, stride = 2u+3u*(width/4u);
                loop([&] {
                    if_(group == INVALID, [&] {break_(); });
                    UInt next = INVALID;
                    if_((group&SceneData::wide_leaf) != 0u, [&] {
                        UInt first = group&0x00ffffffu, count = (group>>24u)&127u;
                        test_leaf(first, count);
                    }).else_([&] {
                        UInt address = group*stride;
                        UInt child_count = 0u, first_live = INVALID;
                        Float first_live_t = 1e30f, last_live_t = 1e30f;
                        auto b = _acceleration.wide_nodes->read(address);
                        auto d = _acceleration.wide_nodes->read(address+1u);
                        auto base = make_float3(as<float>(b.x), as<float>(b.y), as<float>(b.z));
                        auto step = make_float3(as<float>(d.x), as<float>(d.y), as<float>(d.z));
                        // One conservative rounding envelope per node axis,
                        // shared by all four/eight quantized child bounds.
                        // Since each child lies in [base,base+255*step], these
                        // scalar bounds are never smaller than its old guards.
                        auto extent_hi = base+step*255.f;
                        auto pad = max(make_float3(1e-6f), (2.f*max(abs(base), abs(extent_hi))+abs(origin))*4.1e-7f);
                        auto guard = max(abs((base-pad-origin)*inverse),
                            abs((extent_hi+pad-origin)*inverse))*4.1e-7f;
                        for (U k = 0; k<width/4u; ++k)
                        {
                            auto ref = _acceleration.wide_nodes->read(address+2u+k*3u);
                            auto ql = _acceleration.wide_nodes->read(address+3u+k*3u);
                            auto qh = _acceleration.wide_nodes->read(address+4u+k*3u);
                            Float4 near_t = make_float4(0.f), far_t = make_float4(best);
                            Bool4 valid = ref != make_uint4(INVALID);
                            for (U a = 0; a<3u; ++a)
                            {
                                Float4 lo = base[a]+step[a]*cast<float4>((ql>>(8u*a))&make_uint4(255u));
                                Float4 hi = base[a]+step[a]*cast<float4>((qh>>(8u*a))&make_uint4(255u));
                                lo -= pad[a]; hi += pad[a];
                                if_(parallel[a], [&] {
                                    if_(direction[a] == 0.f, [&] {
                                        auto lower = make_float4(origin[a]) >= lo;
                                        auto upper = make_float4(origin[a]) <= hi;
                                        for (U j = 0; j<4u; ++j)valid[j] = valid[j]&lower[j]&upper[j];
                                    });
                                }).else_([&] {
                                    Float4 x = (lo-origin[a])*inverse[a], y = (hi-origin[a])*inverse[a];
                                    near_t = max(near_t, min(x, y)-guard[a]); far_t = min(far_t, max(x, y)+guard[a]);
                                });
                            }
                            auto interval = near_t <= far_t;
                            for (U j = 0; j<4u; ++j)
                            {
                                auto live = valid[j]&interval[j]&(near_t[j]<1e29f);
                                refs[k*4u+j] = ref[j];
                                distances[k*4u+j] = ite(live, near_t[j], 1e30f);
                                Bool first = live&(child_count == 0u);
                                first_live = ite(first, ref[j], first_live);
                                first_live_t = ite(first, near_t[j], first_live_t);
                                next = ite(live, ref[j], next);
                                last_live_t = ite(live, near_t[j], last_live_t);
                                child_count += ite(live, 1u, 0u);
                            }
                        }
                        // One live child needs neither sorting nor a stack
                        // round trip. Multiple children use a fixed compare-
                        // exchange network, rather than repeated linear scans.
                        if_((child_count>1u)&(sp+child_count-1u>STACK_CAPACITY), [&] {
                            finish_subtree(b.w, d.w);
                            next = INVALID;
                        }).else_([&] {if_(child_count == 2u, [&] {
                            // Both live children are already known from the
                            // slab scan. No second scan or sorting network.
                            Bool second_nearer = last_live_t<first_live_t;
                            UInt farther = ite(second_nearer, first_live, next);
                            Float farther_t = max(first_live_t, last_live_t);
                            next = ite(second_nearer, next, first_live);
                            stack[sp] = make_uint2(farther, as<U>(farther_t)); sp += 1u;
                        }).else_([&] {if_(child_count>2u, [&] {
                            auto compare_exchange = [&](U i, U j) {
                                Float a = distances[i], b = distances[j];
                                UInt left = refs[i], right = refs[j];
                                Bool swap = a>b;
                                distances[i] = ite(swap, b, a); distances[j] = ite(swap, a, b);
                                refs[i] = ite(swap, right, left); refs[j] = ite(swap, left, right);
                            };
                            constexpr U network[19][2] = {
                                {0, 2}, {1, 3}, {4, 6}, {5, 7}, {0, 4}, {1, 5}, {2, 6}, {3, 7},
                                {0, 1}, {2, 3}, {4, 5}, {6, 7}, {2, 4}, {3, 5}, {1, 4}, {3, 6},
                                {1, 2}, {3, 4}, {5, 6}
                            };
                            for (const auto &pair:network)compare_exchange(pair[0], pair[1]);
                            // The nearest child is visited directly. Push only
                            // the other live children in reverse distance order.
                            next = refs[0u];
                            for (U j = width-1u; j>0u; --j)
                            {
                                Float t = distances[j];
                                if_(t<1e29f, [&] {
                                    stack[sp] = make_uint2(refs[j], as<U>(t)); sp += 1u;
                                });
                            }
                        }); }); });
                    });
                    group = next;
                    if_(group == INVALID, [&] {
                        loop([&] {
                            if_(sp == 0u, [&] {break_(); });
                            sp -= 1u;
                            auto entry = stack[sp];
                            if_(as<float>(entry.y) <= best, [&] {group = entry.x; break_(); });
                        });
                    });
                });
                return std::pair{best, hit};
            }

        };

    }

    class Renderer
    {
    private:
        using F3 = luisa::float3;
        using U = uint32_t;
        using Image = luisa::compute::Image<float>;
        using HitImage = luisa::compute::Image<U>;
        using MainShader = luisa::compute::Shader2D<Image, HitImage, F3, F3, F3, F3, float, U, F3, F3, F3, F3, F3, U>;
        using TraceShader = luisa::compute::Shader2D<HitImage, HitImage, F3, F3, F3, F3, F3, U, U>;
        using RepairShader = luisa::compute::Shader2D<Image, HitImage, F3, F3, F3, F3, F3, U, float, U, F3, F3, F3, F3, F3, U>;
        using PreviewTrace = luisa::compute::Shader2D<Image, HitImage, HitImage, F3, F3, F3, F3, F3, U, U, F3, F3, F3, F3, U, F3, F3, F3, F3, F3, U>;
        using PreviewResolve = luisa::compute::Shader2D<Image, Image, HitImage, F3, F3, F3, F3, float, U, F3, F3, F3, F3, F3, U>;

        luisa::compute::Device &_gpu;
        const GpuScene &_scene;
        detail::SceneData _acceleration;
        detail::DirectLighting _lighting;
        detail::ReflectionGeometry _reflection_geometry;
        MainShader _raster;
        TraceShader _trace_raster;
        RepairShader _repair;
        PreviewTrace _preview_trace;
        PreviewResolve _preview_resolve;
        std::array<HitImage, 2> _preview_hits;
        Image _preview_color;
        HitImage _repair_mask;
        static constexpr U STEP = 4u;
        U _preview_index = 0u;
        bool _preview_active = false;
        luisa::compute::Event _background_done;
        bool _background_inflight = false;
        U _refine_row = 0u;
        static constexpr auto MOTION_QUIET = std::chrono::milliseconds(160);
        std::chrono::steady_clock::time_point _last_motion = std::chrono::steady_clock::now();
        std::chrono::steady_clock::time_point _last_render{};
        bool _last_frame_moving = false;
        float _moving_ms = 0.f;
        U _submitted_triangles = 0u, _submitted_spans = 0u;
        static constexpr U TRACE_GROUP_Y = 8u;
        void update_motion_rate(bool moving, std::chrono::steady_clock::time_point now)
        {
            if (moving && _last_frame_moving)
            {
                const float dt = std::chrono::duration<float, std::milli>(now-_last_render).count();
                _moving_ms = _moving_ms>0.f?_moving_ms*.85f+dt*.15f:dt;
            }else if (moving)_moving_ms = 0.f;
            _last_render = now; _last_frame_moving = moving;
        }
        HitImage _reflection_hits;
        std::optional<View> _hit_view;
        luisa::compute::Buffer<float> _srgb_lut;
        luisa::compute::Shader1D<> _prepare_srgb;
        luisa::compute::Image<U> _primary_visibility, _cube_visibility, _shadow_visibility, _sun_visibility;
        luisa::compute::DepthBuffer _primary_depth, _cube_depth, _shadow_depth, _sun_depth;
        std::unique_ptr<luisa::compute::NativeRasterShader> _static_raster;
        // Native raster commands retain the MeshFormat pointer until execution.
        luisa::compute::MeshFormat _mesh_format;
        U _face = 0u;
        F3 _probe_origin;
        // A flat view of existing CPU BVH subtrees, not a second hierarchy.
        struct RasterRange {F3 lo, hi; U first, end; double extent; };
        struct RasterSpan {U first, end; };
        struct RasterGap {U size; size_t index; };
        std::vector<RasterRange> _raster_ranges;
        std::vector<RasterSpan> _raster_spans;
        std::vector<RasterGap> _raster_gaps;
        std::vector<uint8_t> _raster_merge;
        std::optional<View> _visibility_view;
        bool _reflection_valid = false;
        bool _capture_turn = false;
        bool _bake_deferred = false;
        std::optional<Settings> _shaded_settings;
        const Image *_shaded_output = nullptr;

        static bool same_view(const View &a, const View &b)
        {
            auto same = [](F3 x, F3 y) {return x.x == y.x && x.y == y.y && x.z == y.z; };
            return same(a.position, b.position) && same(a.forward, b.forward) && same(a.right, b.right) && 
                same(a.up, b.up) && a.tan_half_fov == b.tan_half_fov;
        }

        // The proxy box and capture location are independent. The ray is
        // intersected in world space; no camera-centred movement or depth warping.
        luisa::compute::Float3 box_direction(luisa::compute::Float3 origin, luisa::compute::Float3 p, luisa::compute::Float3 r)
        {
            using namespace luisa::compute;
            using namespace detail::probes;
            auto lo = make_float3(_scene.scene_min.x-.001f, _scene.scene_min.y-.001f, _scene.scene_min.z-.001f);
            auto hi = make_float3(_scene.scene_max.x+.001f, _scene.scene_max.y+.001f, _scene.scene_max.z+.001f);
            Float3 d = r;
            {
                // Slab intersection also handles the small influence margin
                // outside the actual proxy and exactly axis-aligned rays.
                Float enter = -1e30f, exit = 1e30f;
                Bool hit = true;
                for (U a = 0u; a < 3u; ++a)
                {
                    if_(abs(r[a]) > 1e-7f, [&] {
                        Float t0 = (lo[a] - p[a]) / r[a];
                        Float t1 = (hi[a] - p[a]) / r[a];
                        enter = max(enter, min(t0, t1));
                        exit = min(exit, max(t0, t1));
                    }).else_([&] {
                        hit = hit & (p[a] >= lo[a]) & (p[a] <= hi[a]);
                    });
                }
                Float t = ite(enter > 1e-6f, enter, exit);
                auto v = p + r * max(t, 0.f) - origin;
                if_(hit & (exit >= max(enter, 0.f)) & (t < 1e29f) &
                    (dot(v, v) > 1e-12f), [&] { d = v; });
            }
            return d;
        }

        // Same unlit hash palette as the Nanite preview, using stable source
        // mesh IDs instead of transient cluster IDs. No lighting terms.
        auto geometry_color(luisa::compute::UInt id, const detail::probes::Surface &surface, luisa::compute::UInt materials)
        {
            using namespace luisa::compute;
            Float3 rgb = make_float3(0.f);
            if_(materials != 0u, [&] {
                rgb = base_color_uv(_scene, id, surface.u, surface.v, surface.area2,
                    _scene.texture_count?&_srgb_lut:nullptr);
            }).else_([&] {
                UInt hash = surface.mesh*0x9e3779b9u+1u;
                hash ^= hash>>16u; hash *= 0x7feb352du; hash ^= hash>>15u;
                rgb = make_float3(cast<float>(hash&255u), cast<float>((hash>>8u)&255u),
                    cast<float>((hash>>16u)&255u))/255.f*.8f+.2f;
            });
            return rgb;
        }

        // Lighting is nonnegative and finite after irradiance sanitization.
        // A zero contribution needs no material or texture reads.
        luisa::compute::Float3 diffuse_radiance(luisa::compute::UInt id, luisa::compute::Float3 p,
            const detail::probes::Surface &surface, luisa::compute::UInt materials,
            const detail::DirectLighting::State &lights)
        {
            using namespace luisa::compute;
            auto incoming = _lighting.irradiance(id, p, surface, lights);
            Float3 result = make_float3(0.f);
            if_((incoming.x>0.f)|(incoming.y>0.f)|(incoming.z>0.f), [&] {
                result = geometry_color(id, surface, materials)*incoming;
            });
            return result;
        }

        // Shade the exact reflected surface directly, without recursive transport.
        luisa::compute::Float3 hit_radiance(luisa::compute::UInt id, luisa::compute::Float3 p,
            luisa::compute::Float3 ray, luisa::compute::UInt materials, const detail::DirectLighting::State &lights)
        {
            using namespace luisa::compute;
            Float3 result = _scene.field(id, 4u).xyz();
            if_(detail::DirectLighting::has_light(lights), [&] {
                auto surface = detail::probes::surface(_scene, id, ray, p, lights.sun_valid|lights.emit_valid);
                result += diffuse_radiance(id, p, surface, materials, lights);
            });
            return safe_radiance(result, make_float3(0.f));
        }

        static luisa::compute::Float3 reflection_normal(luisa::compute::Float3 n, luisa::compute::Float3 gn, luisa::compute::Float3 d)
        {
            using namespace luisa::compute;
            auto r = d-2.f*dot(d, n)*n;
            return ite((dot(n, -d) <= 1e-5f)|(dot(r, gn) <= 0.f), gn, n);
        }

        auto trace_sample(luisa::compute::UInt triangle, luisa::compute::Float3 p, luisa::compute::Float3 origin,
            luisa::compute::Float3 l, luisa::compute::Float3 probe, luisa::compute::UInt ready, luisa::compute::UInt previous)
        {
            using namespace luisa::compute; using namespace detail::probes;
            return _reflection_geometry.trace_exact(triangle, previous, origin, l, [&] {
                UInt candidate = INVALID;
                if_(ready != 0u, [&] {candidate = _reflection_geometry.hint(box_direction(probe, p, l), ready); });
                return candidate;
            });
        }

        // Raster owns the primary hit. The perspective-correct camera-space
        // depth attachment already describes that hit; do not intersect the
        // same triangle again just to reconstruct its position.
        static luisa::compute::Float3 camera_ray(luisa::compute::UInt2 xy, luisa::compute::UInt2 size,
            luisa::compute::Float3 forward, luisa::compute::Float3 right, luisa::compute::Float3 up)
        {
            using namespace luisa::compute;
            auto uv = (make_float2(cast<float>(xy.x), cast<float>(xy.y))+.5f)/
                make_float2(cast<float>(size.x), cast<float>(size.y));
            return normalize(forward+(2.f*uv.x-1.f)*right+(1.f-2.f*uv.y)*up);
        }

        static luisa::compute::Float primary_distance(luisa::compute::UInt2 q, luisa::compute::Float3 d, luisa::compute::Float3 forward)
        {
            using namespace luisa::compute;
            return as<float>(q.y)/max(dot(d, forward), 1e-6f);
        }

        luisa::compute::Bool valid_primary(luisa::compute::UInt2 q)
        {
            using namespace luisa::compute;
            Float z = as<float>(q.y);
            return (q.x<U(_scene.triangle_count))&finite_scalar(z)&(z>0.f);
        }

        luisa::compute::UInt reproject_hint(luisa::compute::ImageUInt &previous_hits, luisa::compute::UInt2 xy, luisa::compute::UInt2 size,
            luisa::compute::Float3 p, luisa::compute::UInt history, luisa::compute::Float3 old_eye, luisa::compute::Float3 old_forward,
            luisa::compute::Float3 old_right, luisa::compute::Float3 old_up)
        {
            using namespace luisa::compute; using namespace detail::probes;
            UInt previous = INVALID;
            // Reproject the current world-space receiver into the last
            // traced camera, not the last screen coordinate. The candidate
            // is intersection-tested and the full exact search still runs.
            if_(history != 0u, [&] {
                auto delta = p-old_eye;
                Float z = dot(delta, old_forward);
                if_(z>1e-6f, [&] {
                    auto uv = make_float2(dot(delta, old_right)/z,
                        -dot(delta, old_up)/z)*.5f+.5f;
                    if_((uv.x >= 0.f)&(uv.y >= 0.f)&(uv.x<1.f)&(uv.y<1.f), [&] {
                        auto old_xy = make_uint2(cast<U>(uv.x*cast<float>(size.x)),
                            cast<U>(uv.y*cast<float>(size.y)));
                        old_xy = min(old_xy, size-1u);
                        previous = previous_hits.read(old_xy/STEP).x;
                    });
                });
                if_(previous == INVALID, [&] {previous = previous_hits.read(xy/STEP).x; });
            });
            return previous;
        }

        template<typename Sample>
        void primary_reflection(luisa::compute::UInt2 xy, luisa::compute::UInt2 size, luisa::compute::Float3 eye,
            luisa::compute::Float3 forward, luisa::compute::Float3 right, luisa::compute::Float3 up, Sample sample)
        {
            using namespace luisa::compute;
            auto q = _primary_visibility->read(xy).xy();
            if_(valid_primary(q), [&] {
                auto d = camera_ray(xy, size, forward, right, up);
                auto t = primary_distance(q, d, forward);
                if_(finite_scalar(t)&(t>0.f)&(t<1e29f), [&] {
                    auto p = eye+d*t;
                    auto surface = detail::probes::surface(_scene, q.x, d, p, Bool(true));
                    auto gn = surface.geometric, n = reflection_normal(surface.normal, gn, d);
                    auto l = normalize(2.f*dot(-d, n)*n+d);
                    if_((dot(n, l)>0.f)&(dot(gn, l)>0.f), [&] {
                        Float eps = max(1e-5f, 1e-6f*max(abs(p.x), max(abs(p.y), abs(p.z))));
                        sample(q, p, gn, l, eps, surface);
                    });
                });
            });
        }

        TraceShader make_trace()
        {
            using namespace luisa::compute; using namespace detail::probes;
            const auto full = _primary_visibility.size();
            return _gpu.compile<2>([&, full](ImageUInt previous_hits, ImageUInt current_hits,
                Float3 eye, Float3 forward, Float3 right, Float3 up, Float3 probe,
                UInt ready, UInt row_offset) {
                set_block_size(8u, TRACE_GROUP_Y);
                auto xy = dispatch_id().xy()+make_uint2(0u, row_offset);
                auto size = make_uint2(full.x, full.y);
                UInt hit = INVALID; Float dist = 1e30f;
                primary_reflection(xy, size, eye, forward, right, up, [&](UInt2 q, Float3 p, Float3 gn, Float3 l, Float eps, const detail::probes::Surface &) {
                    auto result = trace_sample(q.x, p, p+gn*eps, l, probe, ready, previous_hits.read(xy/STEP).x);
                    dist = result.first; hit = result.second;
                });
                current_hits.write(xy, make_uint4(hit, as<U>(dist), 0u, 0u));
            });
        }

        struct RasterCamera
        {
            float eye[4], forward[4], right[4], up[4];
        };

        void init_raster(luisa::uint2 resolution, const Geometry &geometry)
        {
            using namespace luisa::compute;
            // Each existing subtree covers a contiguous range in the exact
            // source triangle ordering. Retain a coarse cut, avoiding a full
            // CPU copy of the binary hierarchy or per-triangle culling.
            const U target_triangles = _scene.triangle_count >= 1000000u?2048u:1024u;
            const auto &nodes = geometry.nodes;
            const U total = U(geometry.triangles.size());
            for (U i = 0u; i<nodes.size(); )
            {
                const auto &node = nodes[i];
                const U end = node.escape<nodes.size()?nodes[node.escape].first:total;
                if (node.count || end-node.first <= target_triangles)
                {
                    const double extent = std::max(std::abs(double(node.lo[0])), std::abs(double(node.hi[0])))+
                        std::max(std::abs(double(node.lo[1])), std::abs(double(node.hi[1])))+
                        std::max(std::abs(double(node.lo[2])), std::abs(double(node.hi[2])));
                    _raster_ranges.push_back({luisa::make_float3(node.lo[0], node.lo[1], node.lo[2]),
                        luisa::make_float3(node.hi[0], node.hi[1], node.hi[2]), node.first, end, extent});
                    i = node.escape;
                }else ++i;
            }
            _raster_spans.reserve(_raster_ranges.size());
            _raster_gaps.reserve(_raster_ranges.size());
            _raster_merge.reserve(_raster_ranges.size());
            auto ext = _gpu.extension<NativeShaderExt>();
            if (!ext) throw std::runtime_error("Native raster extension is required");
            constexpr char vertex[] = R"(
#version 450
layout(push_constant) uniform Camera {
    vec4 eye;
    vec4 forward;
    vec4 right;
    vec4 up;
} camera;
layout(set=0, binding=0, std430) readonly buffer Positions { vec4 values[]; } positions;
layout(set=0, binding=1, std430) readonly buffer TriangleIndices { uvec2 values[]; } triangle_indices;
layout(set=0, binding=2, std430) readonly buffer VertexBlocks { uint values[]; } vertex_blocks;
layout(location=0) flat out uint triangle_id;
layout(location=1) out float camera_z;
void main() {
    uint index = uint(gl_VertexIndex);
    // The background is written by the same graphics pass as the geometry.
    // Do not depend on preservation of a compute-cleared attachment.
    if (index < 3u) {
        const vec2 corners[3] = vec2[3](vec2(-1,-1), vec2(3,-1), vec2(-1,3));
        triangle_id = 0xffffffffu;
        camera_z = 1e30;
        gl_Position = vec4(corners[index], camera.forward.w > 0.0 ? 0.999999 : 0.00000000001, 1.0);
        return;
    }
    uint id = (index - 3u) / 3u;
    uint corner = (index - 3u) % 3u;
    uint q = triangle_indices.values[id].x;
    uint vi = vertex_blocks.values[id / 64u] + ((q >> (corner * 8u)) & 255u);
    vec3 p = positions.values[vi].xyz;
    vec3 d = p - camera.eye.xyz;
    float z = dot(d, camera.forward.xyz);
    camera_z = z;
    triangle_id = id;
    // Projection reciprocals are constant for the entire draw.
    vec2 xy = vec2(dot(d, camera.right.xyz) * camera.right.w,
        -dot(d, camera.up.xyz) * camera.up.w);
    if (camera.forward.w > 0.0)
        gl_Position = vec4(xy, z * camera.forward.w, 1.0);
    else
        gl_Position = vec4(xy, camera.eye.w, z);
}
)";
            constexpr char pixel[] = R"(
#version 450
layout(early_fragment_tests) in;
layout(push_constant) uniform Camera {
    vec4 eye;
    vec4 forward;
    vec4 right;
    vec4 up;
} camera;
layout(location=0) flat in uint triangle_id;
layout(location=1) in float camera_z;
layout(location=0) out uvec2 visibility;
void main() { visibility = uvec2(triangle_id, floatBitsToUint(camera_z)); }
)";
            NativeRasterShaderCompileInfo info;
            info.vertex.language = NativeShaderLanguage::GLSL;
            info.vertex.source = vertex;
            info.vertex.entry_point = "main";
            info.vertex.push_constant_size = sizeof(RasterCamera);
            info.pixel.language = NativeShaderLanguage::GLSL;
            info.pixel.source = pixel;
            info.pixel.entry_point = "main";
            info.pixel.push_constant_size = sizeof(RasterCamera);
            auto compiled = ext->compile_raster(info);
            if (!compiled.ok()) throw std::runtime_error("Reflection raster shader compilation failed");
            auto metadata = ext->load_raster(compiled);
            if (!metadata.valid()) throw std::runtime_error("Reflection raster shader load failed");
            _static_raster = std::make_unique<NativeRasterShader>(*ext, std::move(metadata));
            _primary_visibility = _gpu.create_image<uint32_t>(PixelStorage::INT2, resolution, 1u, false, true);
            _cube_visibility = _gpu.create_image<uint32_t>(PixelStorage::INT2,
                luisa::make_uint2(detail::probes::SIDE), 1u, false, true);
            _primary_depth = _gpu.create_depth_buffer(DepthFormat::D32, resolution);
            _cube_depth = _gpu.create_depth_buffer(DepthFormat::D32, luisa::make_uint2(detail::probes::SIDE));
            _shadow_visibility = _gpu.create_image<U>(PixelStorage::INT2, luisa::make_uint2(detail::DirectLighting::SIDE), 1u, false, true);
            _shadow_depth = _gpu.create_depth_buffer(DepthFormat::D32, luisa::make_uint2(detail::DirectLighting::SIDE));
            _sun_visibility = _gpu.create_image<U>(PixelStorage::INT2, luisa::make_uint2(detail::DirectLighting::SUN_SIDE), 1u, false, true);
            _sun_depth = _gpu.create_depth_buffer(DepthFormat::D32, luisa::make_uint2(detail::DirectLighting::SUN_SIDE));
        }

        // Conservative primary-frustum test. The four side planes match
        // the native perspective shader. A double-precision support-point
        // test and a rounding guard retain geometry touching a clip plane.
        void visible_geometry(luisa::vector<luisa::compute::RasterMesh> &draws,
            F3 eye, F3 f, F3 r, F3 u, float inv_x, float inv_y, float near_plane, bool primary)
        {
            using namespace luisa::compute;
            const auto p0 = f+r*inv_x, p1 = f-r*inv_x, p2 = f+u*inv_y, p3 = f-u*inv_y;
            const std::array<F3, 5> normals{p0, p1, p2, p3, f};
            const std::array<double, 5> constants{0., 0., 0., 0., -double(near_plane)};
            const double scale = 1.+std::abs(double(inv_x))+std::abs(double(inv_y));
            const double eye_extent = std::abs(double(eye.x))+std::abs(double(eye.y))+std::abs(double(eye.z));
            struct Plane {double x, y, z, d; bool px, py, pz; };
            std::array<Plane, 5> planes{};
            for (U k = 0; k<5u; ++k)
            {
                const auto n = normals[k];
                planes[k] = {double(n.x), double(n.y), double(n.z),
                    constants[k]-double(n.x)*eye.x-double(n.y)*eye.y-double(n.z)*eye.z,
                    n.x >= 0.f, n.y >= 0.f, n.z >= 0.f};
            }
            auto outside = [&](const RasterRange &range) {
                const double extent = range.extent+eye_extent;
                const double guard = 1e-5*(1.+extent*scale);
                for (const auto &n:planes)
                {
                    const double x = n.x*double(n.px?range.hi.x:range.lo.x);
                    const double y = n.y*double(n.py?range.hi.y:range.lo.y);
                    const double z = n.z*double(n.pz?range.hi.z:range.lo.z);
                    if (x+y+z+n.d<-guard)return true;
                }
                return false;
            };
            // Keep the fullscreen background primitive and original triangle
            // IDs. Coalesce nearby visible ranges to bound CPU draw overhead.
            auto &spans = _raster_spans;
            spans.clear();
            for (const auto &range:_raster_ranges)
            {
                if (outside(range))continue;
                if (!spans.empty() && range.first <= spans.back().end+128u)
                    spans.back().end = range.end;
                else spans.push_back({range.first, range.end});
            }
            // Bound draw-call overhead by filling the smallest rejected gaps
            // first. This can only submit extra geometry, never remove it.
            const size_t max_spans = _scene.triangle_count >= 1000000u?128u:64u;
            if (spans.size()>max_spans)
            {
                auto &gaps = _raster_gaps;
                gaps.clear();
                for (size_t i = 1u; i<spans.size(); ++i)
                    gaps.push_back({spans[i].first-spans[i-1u].end, i});
                const size_t merge_count = spans.size()-max_spans;
                std::nth_element(gaps.begin(), gaps.begin()+merge_count, gaps.end(),
                    [](const RasterGap &a, const RasterGap &b) {return a.size<b.size; });
                auto &merge = _raster_merge;
                merge.assign(spans.size(), 0u);
                for (size_t i = 0u; i<merge_count; ++i)merge[gaps[i].index] = true;
                size_t write = 0u;
                for (size_t i = 1u; i<spans.size(); ++i)
                {
                    if (merge[i])spans[write].end = spans[i].end;
                    else spans[++write] = spans[i];
                }
                spans.resize(write+1u);
            }
            if (primary) {_submitted_triangles = 0u; _submitted_spans = U(spans.size()); }
            draws.reserve(spans.size()+1u);
            draws.emplace_back(luisa::span<VertexBufferView const>{}, 3u, 1u, 0u);
            for (const auto &span:spans)
            {
                if (primary)_submitted_triangles += span.end-span.first;
                draws.emplace_back(luisa::span<VertexBufferView const>{},
                    (span.end-span.first)*3u, 1u, 0u, int(span.first*3u+3u));
            }
        }

        void draw(luisa::compute::Stream &stream, luisa::compute::Image<uint32_t> &visibility,
            luisa::compute::DepthBuffer &depth, F3 eye, F3 forward, F3 right, F3 up,
            float tan_fov, float near_plane, U width, U height, float ortho_range = 0.f)
        {
            using namespace luisa::compute;
            RasterCamera camera{
                {eye.x, eye.y, eye.z, near_plane},
                {forward.x, forward.y, forward.z, ortho_range>0.f?1.f/ortho_range:0.f},
                {right.x, right.y, right.z, 1.f/(tan_fov*float(width)/float(height))},
                {up.x, up.y, up.z, 1.f/tan_fov}
            };
            stream << depth.clear(ortho_range > 0.f ? 1.f : 0.f);
            auto launcher = _static_raster->launcher();
            auto bindings = _static_raster->bindings();
            for (U i = 0; i < bindings.size(); ++i)
            {
                if (bindings[i].kind != NativeShaderResourceKind::StructuredBuffer)
                    throw std::runtime_error("Unexpected static raster binding");
                switch (bindings[i].register_index)
                {
                    case 0u:launcher.add_buffer_by_index(i, _scene.positions.view(), Usage::READ); break;
                    case 1u:launcher.add_buffer_by_index(i, _scene.triangle_indices.view(), Usage::READ); break;
                    case 2u:launcher.add_buffer_by_index(i, _scene.vertex_blocks.view(), Usage::READ); break;
                    default:throw std::runtime_error("Unexpected static raster buffer");
                }
            }
            launcher.add_uniform(camera);
            luisa::vector<RasterMesh> geometry;
            if (ortho_range == 0.f)
                visible_geometry(geometry, eye, forward, right, up, camera.right[3], camera.up[3], near_plane,
                    &visibility == &_primary_visibility);
            else
                geometry.emplace_back(luisa::span<VertexBufferView const>{},
                    U(_scene.triangle_count * 3u + 3u), 1u, 0u);
            RasterState state{
                .cull_mode = CullMode::None,
                .depth_state = DepthState{true, ortho_range > 0.f ? Comparison::Less : Comparison::Greater, true}
            };
            stream << std::move(launcher).draw(std::move(geometry), _mesh_format,
                Viewport{0u, 0u, width, height}, state, &depth, visibility.view());
        }

        // Capture visible triangle IDs for the exact reflection distance hint.
        void raster_capture(luisa::compute::Stream &stream, F3 p, U face)
        {
            auto f = detail::DirectLighting::face_axis(face, 0u);
            auto r = detail::DirectLighting::face_axis(face, 1u);
            auto u = detail::DirectLighting::face_axis(face, 2u);
            draw(stream, _cube_visibility, _cube_depth, p, f, r, u,
                1.f, .0001f, detail::probes::SIDE, detail::probes::SIDE);
            _reflection_geometry.capture(stream, face);
        }

        // Shared shading for cached exact hits, preview resolve and edge repair.
        template<bool Preview = false, typename Hit>
        void shade_pixel(luisa::compute::ImageFloat &output, luisa::compute::Float3 eye, luisa::compute::Float3 forward,
            luisa::compute::Float3 right, luisa::compute::Float3 up, luisa::compute::Float mirror, luisa::compute::UInt materials,
            luisa::compute::Float3 sun, luisa::compute::Float3 sky, luisa::compute::Float3 light_f, luisa::compute::Float3 light_r,
            luisa::compute::Float3 light_u, luisa::compute::UInt light_valid, Hit hit_for_ray)
        {
            using namespace luisa::compute; using namespace detail::probes;
            auto xy = dispatch_id().xy(), size = dispatch_size().xy();
            Float3 rgb = sky;
            auto q = _primary_visibility->read(xy).xy();
            if_(valid_primary(q), [&] {
                auto d = camera_ray(xy, size, forward, right, up);
                auto t = primary_distance(q, d, forward);
                UInt id = q.x;
                if_(finite_scalar(t)&(t>0.f)&(t<1e29f), [&] {
                    auto emission = _scene.field(id, 4u).xyz();
                    rgb = emission;
                    if_((mirror>0.f)|(light_valid != 0u), [&] {
                        auto p = eye+d*t;
                        auto lights = detail::DirectLighting::state(sun, sky, light_f, light_r, light_u, light_valid);
                        auto surface = detail::probes::surface(_scene, id, d, p, (mirror>0.f)|lights.sun_valid|lights.emit_valid);
                        auto n = surface.normal, gn = surface.geometric;
                        Float3 reflected = make_float3(0.f);
                        Float f = 0.f;
                        if_(mirror>0.f, [&] {
                            n = reflection_normal(n, gn, d);
                            auto l = normalize(2.f*dot(-d, n)*n+d);
                            Float x = 1.f-clamp(dot(n, -d), 0.f, 1.f), x2 = x*x;
                            f = mirror+(1.f-mirror)*(x2*x2*x);
                            if_((dot(n, l)>0.f)&(dot(gn, l)>0.f), [&] {
                                Float eps = max(1e-5f, 1e-6f*max(abs(p.x), max(abs(p.y), abs(p.z))));
                                if constexpr(Preview)
                                {
                                    reflected = hit_for_ray(xy, size, id, p, gn, l, eps, surface);
                                }
                                else
                                {
                                    auto q = hit_for_ray(xy, size, id, p, gn, l, eps);
                                    reflected = sky;
                                    if_(q.x != INVALID, [&] {
                                        reflected = hit_radiance(q.x, p+gn*eps+l*as<float>(q.y), l, materials, lights);
                                    });
                                }
                            });
                        });
                        Float3 direct = make_float3(0.f);
                        // At unit reflectivity the existing Fresnel term is exactly
                        // one: primary diffuse illumination cannot contribute.
                        if_((mirror != 1.f)&detail::DirectLighting::has_light(lights), [&] {
                            direct = diffuse_radiance(id, p, surface, materials, lights);
                        });
                        rgb = direct+emission;
                        if_(mirror>0.f, [&] {rgb = emission+direct*(1.f-f)+reflected*f; });
                    });
                });
            });
            output.write(xy, make_float4(safe_radiance(rgb, sky), 1.f));
        }

        MainShader make_main()
        {
            using namespace luisa::compute;
            return _gpu.compile<2>([&](ImageFloat output, ImageUInt reflection_hits, Float3 eye, Float3 forward, Float3 right, Float3 up,
                Float mirror, UInt materials, Float3 sun, Float3 sky, Float3 light_f, Float3 light_r, Float3 light_u, UInt light_valid) {
                set_block_size(8u, 8u);
                shade_pixel<>(output, eye, forward, right, up, mirror, materials, sun, sky, light_f, light_r, light_u, light_valid,
                    [&](UInt2 xy, UInt2, UInt, Float3, Float3, Float3, Float) {return reflection_hits.read(xy); });
            });
        }

        RepairShader make_repair()
        {
            using namespace luisa::compute;
            return _gpu.compile<2>([&](ImageFloat output, ImageUInt samples,
                Float3 eye, Float3 forward, Float3 right, Float3 up, Float3 probe, UInt ready,
                Float mirror, UInt materials, Float3 sun, Float3 sky, Float3 light_f, Float3 light_r, Float3 light_u, UInt light_valid) {
                set_block_size(8u, TRACE_GROUP_Y);
                if_(_repair_mask->read(dispatch_id().xy()).x != 0u, [&] {
                    shade_pixel<>(output, eye, forward, right, up, mirror, materials, sun, sky, light_f, light_r, light_u, light_valid,
                        [&](UInt2 xy, UInt2, UInt id, Float3 p, Float3 gn, Float3 l, Float eps) {
                            auto result = trace_sample(id, p, p+gn*eps, l, probe, ready, samples.read(xy/STEP).x);
                            return make_uint4(result.second, as<U>(result.first), 0u, 0u);
                        });
                });
            });
        }

        // One exact reflection ray per interactive grid cell, using the
        // actual full-resolution primary hit at its center. The integer image
        // carries hit ID and current receiver metadata, not stale radiance.
        PreviewTrace make_preview_trace()
        {
            using namespace luisa::compute; using namespace detail::probes;
            const auto full = _primary_visibility.size();
            return _gpu.compile<2>([&, full](ImageFloat color, ImageUInt previous_hits, ImageUInt current_hits,
                Float3 eye, Float3 forward, Float3 right, Float3 up, Float3 probe, UInt ready, UInt history,
                Float3 old_eye, Float3 old_forward, Float3 old_right, Float3 old_up,
                UInt materials, Float3 sun, Float3 sky, Float3 light_f, Float3 light_r, Float3 light_u, UInt light_valid) {
                set_block_size(8u, TRACE_GROUP_Y);
                auto cell = dispatch_id().xy();
                auto size = make_uint2(full.x, full.y);
                auto xy = min(cell*STEP+STEP/2u, size-1u);
                UInt hit = INVALID, receiver = INVALID, mesh = INVALID;
                Float depth = 1e30f, encoded = 0.f;
                Float3 rgb = sky;
                primary_reflection(xy, size, eye, forward, right, up, [&](UInt2 q, Float3 p, Float3 gn, Float3 l, Float eps, const detail::probes::Surface &surface) {
                    receiver = q.x; mesh = surface.mesh; depth = as<float>(q.y);
                    // The RGB8 normal key is exactly representable in FP32.
                    auto v = clamp(surface.normal*.5f+.5f, make_float3(0.f), make_float3(1.f))*255.f+.5f;
                    encoded = cast<float>(1u+cast<U>(v.x)+(cast<U>(v.y)<<8u)+(cast<U>(v.z)<<16u));
                    auto result = trace_sample(q.x, p, p+gn*eps, l, probe, ready,
                        reproject_hint(previous_hits, xy, size, p, history, old_eye, old_forward, old_right, old_up));
                    hit = result.second;
                    if_(hit != INVALID, [&] {
                        auto lights = detail::DirectLighting::state(sun, sky, light_f, light_r, light_u, light_valid);
                        rgb = hit_radiance(hit, p+gn*eps+l*result.first, l, materials, lights);
                    });
                });
                current_hits.write(cell, make_uint4(hit, receiver, mesh, as<U>(depth)));
                color.write(cell, make_float4(safe_radiance(rgb, sky), encoded));
            });
        }

        // Interpolate only compatible receivers. Unknown visibility is not
        // a sky miss: mark it for the shared exact shader instead.
        PreviewResolve make_preview_resolve()
        {
            using namespace luisa::compute; using namespace detail::probes;
            return _gpu.compile<2>([&](ImageFloat output, ImageFloat color, ImageUInt meta,
                Float3 eye, Float3 forward, Float3 right, Float3 up,
                Float mirror, UInt materials, Float3 sun, Float3 sky, Float3 light_f, Float3 light_r, Float3 light_u, UInt light_valid) {
                set_block_size(8u, 8u);
                Bool repair = false;
                shade_pixel<true>(output, eye, forward, right, up, mirror, materials, sun, sky, light_f, light_r, light_u, light_valid,
                    [&](UInt2 xy, UInt2 size, UInt id, Float3 p, Float3, Float3, Float, const detail::probes::Surface &surface) {
                        auto grid = (size+STEP-1u)/STEP;
                        auto pos = (make_float2(cast<float>(xy.x), cast<float>(xy.y))-float(STEP/2u))/float(STEP);
                        auto base = floor(pos), frac = pos-base;
                        Float depth = dot(p-eye, forward);
                        Float3 sum = make_float3(0.f);
                        Float total = 0.f;
                        Bool seen_hit = false, seen_miss = false, rejected = false;
                        for (U k = 0u; k<4u; ++k)
                        {
                            Float w = (k&1u?frac.x:1.f-frac.x)*(k&2u?frac.y:1.f-frac.y);
                            if_(w>0.f, [&] {
                                Int x = cast<int>(base.x)+int(k&1u), y = cast<int>(base.y)+int(k>>1u);
                                auto c = make_uint2(cast<U>(clamp(x, 0, cast<int>(grid.x)-1)),
                                    cast<U>(clamp(y, 0, cast<int>(grid.y)-1)));
                                auto m = meta.read(c);
                                Bool compatible = false;
                                if_((m.y != INVALID)&(m.z == surface.mesh), [&] {
                                    auto sample = color.read(c);
                                    if_(sample.w>0.f, [&] {
                                        UInt bits = cast<U>(sample.w)-1u;
                                        auto normal = make_float3(cast<float>(bits&255u),
                                            cast<float>((bits>>8u)&255u), cast<float>((bits>>16u)&255u))*(2.f/255.f)-1.f;
                                        Float agreement = dot(normal, surface.normal);
                                        Float relative = abs(as<float>(m.w)-depth)/max(abs(depth), 1e-4f);
                                        compatible = (agreement>.90f)&((m.y == id)|(relative<.035f));
                                        if_(compatible, [&] {
                                            sum += sample.xyz()*w; total += w;
                                            seen_hit = seen_hit|(m.x != INVALID);
                                            seen_miss = seen_miss|(m.x == INVALID);
                                        });
                                    });
                                });
                                rejected = rejected|!compatible;
                            });
                        }
                        // Never blend sky into a reflected surface at a hit/miss
                        // boundary, nor extrapolate a sky miss onto a silhouette.
                        repair = (total <= 1e-6f)|(seen_hit&seen_miss)|(seen_miss&rejected);
                        return sum/max(total, 1e-6f);
                    });
                _repair_mask->write(dispatch_id().xy(), make_uint4(ite(repair, 1u, 0u), 0u, 0u, 0u));
            });
        }

    public:
        Renderer(luisa::compute::Device &gpu, luisa::compute::Stream &stream, const GpuScene &scene,
            const Geometry &geometry, luisa::uint2 resolution, F3 probe_origin)
            : _gpu(gpu), _scene(scene), _acceleration(gpu, stream, scene, geometry),
              _lighting(scene, _acceleration), _reflection_geometry(scene, _acceleration), _probe_origin(probe_origin)
        {
            _background_done = gpu.create_event();
            _reflection_hits = gpu.create_image<U>(luisa::compute::PixelStorage::INT2, resolution);
            const auto preview_size = luisa::make_uint2((resolution.x+STEP-1u)/STEP, (resolution.y+STEP-1u)/STEP);
            for (auto &hits:_preview_hits)hits = gpu.create_image<U>(luisa::compute::PixelStorage::INT4, preview_size);
            _preview_color = gpu.create_image<float>(luisa::compute::PixelStorage::FLOAT4, preview_size);
            _repair_mask = gpu.create_image<U>(luisa::compute::PixelStorage::INT1, resolution);
            if (_scene.texture_count)
            {
                using namespace luisa::compute;
                _srgb_lut = gpu.create_buffer<float>(256u);
                _prepare_srgb = gpu.compile<1>([&] {
                    UInt i = dispatch_id().x;
                    Float v = cast<float>(i)/255.f;
                    _srgb_lut->write(i, ite(v <= .04045f, v/12.92f, pow((v+.055f)/1.055f, 2.4f)));
                });
                stream<<_prepare_srgb().dispatch(256u);
            }
            init_raster(resolution, geometry);
            _lighting.init(gpu, stream, _shadow_visibility, _sun_visibility);
            _reflection_geometry.init(gpu, _cube_visibility);
            _raster = make_main();
            _repair = make_repair();
            // The strip trace is also used to refine a settled interactive
            // preview. Its output is published only after every row is valid.
            _trace_raster = make_trace();
            _preview_trace = make_preview_trace();
            _preview_resolve = make_preview_resolve();
        }

        bool preview_active() const noexcept{return _preview_active; }

        // CPU submission counters: never stall the graphics stream for UI readback.
        void bake_progress(const Settings &settings) const
        {
            char label[96];
            std::snprintf(label, sizeof(label), "Cubemap: %u/6 faces%s", _face,
                _face<6u?(settings.reflectivity>0.f && !_bake_deferred?" queued":" (paused)"):" queued");
            ImGui::ProgressBar(float(_face)/6.f, ImVec2(-1.f, 0.f), label);
            if (_moving_ms>0.f)ImGui::Text("Moving frame interval: %.2f ms (%.1f FPS)", _moving_ms, 1000.f/_moving_ms);
            ImGui::Text("Primary raster: %u triangles / %u spans", _submitted_triangles, _submitted_spans);
            if (_preview_active)
            {
                const auto size = _primary_visibility.size();
                const U rays = ((size.x+STEP-1u)/STEP)*((size.y+STEP-1u)/STEP);
                ImGui::Text("Moving reflections: 4x4 | %u grid samples + edge repair", rays);
                if (_refine_row)
                {
                    const auto h = _primary_visibility.size().y;
                    ImGui::ProgressBar(float(_refine_row)/float(h), ImVec2(-1.f, 0.f), "Restoring exact reflections");
                }
            }else ImGui::TextUnformatted("Reflections: exact full resolution");
            auto total = _lighting.total_shadow_faces(), done = _lighting.submitted_shadow_faces();
            if (done<total)ImGui::Text("Light cubemaps: %u/%u faces queued%s", done, total,
                _bake_deferred?" (paused while moving)":"");
            if (detail::DirectLighting::needs_sky(settings) && 
                _lighting.submitted_sky_receivers()<_lighting.total_sky_receivers())
                ImGui::Text("Sky bake: %.1f%% queued%s", 100.f*float(_lighting.submitted_sky_receivers())/
                    float(_lighting.total_sky_receivers()), _bake_deferred?" (paused while moving)":"");
        }

        // Output is persistent between calls. Return whether it was rewritten.
        bool render(luisa::compute::Stream &stream, const View &view, const Settings &settings, Image &output)
        {
            const auto size = output.size(), allocated = _primary_visibility.size();
            if (size.x != allocated.x || size.y != allocated.y)
                throw std::runtime_error("Reflection output must match renderer resolution");
            const bool moving = !_visibility_view || !same_view(*_visibility_view, view);
            const auto ray_right = view.right*(view.tan_half_fov*float(size.x)/float(size.y));
            const auto ray_up = view.up*view.tan_half_fov;
            const bool capture_pending = _face<6u && settings.reflectivity>0.f;
            // Do not submit a full shadow/cubemap draw or a sky ray batch
            // alongside interactive camera motion. Resume after a short
            // quiet period so intermittent input does not cause bake spikes.
            const auto now = std::chrono::steady_clock::now();
            if (moving) {_last_motion = now; _refine_row = 0u; }
            const bool settled = now-_last_motion >= MOTION_QUIET;
            update_motion_rate(moving, now);
            // Never stack up idle work behind the GPU. Query completion
            // without a CPU wait; camera rendering can still submit immediately.
            if (_background_inflight && _background_done.is_completed())_background_inflight = false;
            const bool background_ready = !_background_inflight;
            const bool allow_bake = settled && background_ready && !(settings.reflectivity>0.f && !_reflection_valid);
            const bool lighting_pending = _lighting.pending(settings);
            _bake_deferred = !allow_bake && (capture_pending || lighting_pending);
            const bool capture_now = allow_bake && capture_pending && (_capture_turn || !lighting_pending);
            if (allow_bake && capture_pending)_capture_turn = !_capture_turn;
            bool changed = _lighting.update(stream, settings, [&](F3 eye, F3 f, F3 r, F3 u, float extent, float ortho, bool sun) {
                auto &visibility = sun?_sun_visibility:_shadow_visibility;
                auto &depth = sun?_sun_depth:_shadow_depth;
                U side = sun?detail::DirectLighting::SUN_SIDE:detail::DirectLighting::SIDE;
                draw(stream, visibility, depth, eye, f, r, u, extent, .0001f, side, side, ortho);
            }, allow_bake && !capture_now, now-_last_motion<std::chrono::seconds(1));
            if (capture_now)
            {
                raster_capture(stream, _probe_origin, _face);
                ++_face;
            }
            if (capture_now || (allow_bake && lighting_pending))
            {
                stream<<_background_done.signal();
                _background_inflight = true;
            }
            if (moving)
            {
                draw(stream, _primary_visibility, _primary_depth, view.position, view.forward, view.right, view.up,
                    view.tan_half_fov, .0001f, size.x, size.y);
                _visibility_view = view;
                _reflection_valid = false;
                changed = true;
            }
            const auto lights = _lighting.uniforms(settings);
            const bool refresh = changed || _shaded_output != &output || !_shaded_settings || *_shaded_settings != settings;
            auto published = [&] {
                _shaded_settings = settings; _shaded_output = &output;
                return true;
            };
            if (settings.reflectivity>0.f && !_reflection_valid)
            {
                // Always establish a 4x4 preview before starting exact refinement.
                if (!_preview_active || refresh)
                {
                    const auto old = _hit_view.value_or(view);
                    const auto old_right = old.right/(old.tan_half_fov*float(size.x)/float(size.y));
                    const auto old_up = old.up/old.tan_half_fov;
                    auto &history_image = _preview_hits[_preview_index];
                    const U next = _preview_index^1u;
                    stream<<_preview_trace(_preview_color, history_image, _preview_hits[next],
                        view.position, view.forward, ray_right, ray_up, _probe_origin, _face, U(_hit_view.has_value()),
                        old.position, old.forward, old_right, old_up, U(settings.model_materials),
                        lights.sun, lights.sky, lights.f, lights.r, lights.u, lights.valid).dispatch(_preview_color.size());
                    _preview_index = next; _hit_view = view;
                    _preview_active = true;
                    auto &samples = _preview_hits[_preview_index];
                    stream<<_preview_resolve(output, _preview_color, samples,
                        view.position, view.forward, ray_right, ray_up, settings.reflectivity, U(settings.model_materials),
                        lights.sun, lights.sky, lights.f, lights.r, lights.u, lights.valid).dispatch(size);
                    stream<<_repair(output, samples, view.position, view.forward, ray_right, ray_up, _probe_origin, _face,
                        settings.reflectivity, U(settings.model_materials),
                        lights.sun, lights.sky, lights.f, lights.r, lights.u, lights.valid).dispatch(size);
                    return published();
                }
                if (settled && background_ready && _refine_row<size.y)
                {
                    const U rows = std::min(std::max(1u, size.y/32u), size.y-_refine_row);
                    stream<<_trace_raster(_preview_hits[_preview_index], _reflection_hits,
                        view.position, view.forward, ray_right, ray_up, _probe_origin, _face, _refine_row)
                        .dispatch(luisa::make_uint2(size.x, rows));
                    stream<<_background_done.signal();
                    _background_inflight = true; _refine_row += rows;
                }
                if (_refine_row<size.y || _background_inflight)return false;
                _reflection_valid = true; _preview_active = false; _refine_row = 0u;
                changed = true;
            }
            if (settings.reflectivity <= 0.f && _preview_active)
            {
                _preview_active = false; _refine_row = 0u;
            }
            if (!changed && !refresh)return false;
            stream<<_raster(output, _reflection_hits, view.position, view.forward, ray_right, ray_up,
                settings.reflectivity, U(settings.model_materials),
                lights.sun, lights.sky, lights.f, lights.r, lights.u, lights.valid).dispatch(size);
            return published();
        }
    };

}

class Cubemap
{
private:
    cubemap::GpuScene _scene;
    cubemap::Renderer _renderer;
    luisa::compute::Image<float> _image;

    Cubemap(luisa::compute::Device &gpu, luisa::compute::Stream &stream,
        const cubemap::Geometry &geometry, luisa::uint2 resolution,
        std::optional<luisa::float3> probe_origin)
        : _scene(gpu, stream, geometry),
          _renderer(gpu, stream, _scene, geometry, resolution,
              probe_origin.value_or((_scene.scene_min + _scene.scene_max) * .5f)),
          _image(gpu.create_image<float>(luisa::compute::PixelStorage::FLOAT4, resolution))
    {}

public:
    cubemap::Settings settings;

    template<typename Data>
    Cubemap(luisa::compute::Device &gpu, luisa::compute::Stream &stream,
        const Data &data, luisa::uint2 resolution,
        std::optional<luisa::float3> probe_origin = std::nullopt,
        size_t triangle_limit = 4000000u)
        : Cubemap(gpu, stream, cubemap::Geometry(data, triangle_limit), resolution, probe_origin)
    {}

    Cubemap(const Cubemap &) = delete;
    Cubemap &operator=(const Cubemap &) = delete;
    Cubemap(Cubemap &&) = delete;
    Cubemap &operator=(Cubemap &&) = delete;

    bool render(luisa::compute::Stream &stream, const nanite_camera &camera)
    {
        cubemap::View view{
            luisa::make_float3(camera.position[0], camera.position[1], camera.position[2]),
            luisa::make_float3(camera.forward[0], camera.forward[1], camera.forward[2]),
            luisa::make_float3(camera.right[0], camera.right[1], camera.right[2]),
            luisa::make_float3(camera.up[0], camera.up[1], camera.up[2]),
            camera.tan_half_fov_y
        };

        return _renderer.render(stream, view, settings, _image);
    }

    // Call inside a kernel passed to init::shader(), after constructing Cubemap.
    void draw(luisa::compute::ImageFloat &image, luisa::compute::Float exposure = 0.f) const
    {
        auto xy = luisa::compute::dispatch_id().xy();
        luisa::compute::Float3 rgb = cubemap::safe_radiance(_image->read(xy).xyz(),
            luisa::compute::make_float3(0.f)) * luisa::compute::exp2(exposure);
        rgb = rgb / (1.f + rgb);

        for (uint32_t k = 0; k < 3u; ++k)
        {
            luisa::compute::Float v = rgb[k];
            rgb[k] = luisa::compute::ite(v <= .0031308f, 12.92f * v,
                1.055f * luisa::compute::pow(v, 1.f / 2.4f) - .055f);
        }

        image.write(xy, luisa::compute::make_float4(rgb, 1.f));
    }

    void controls()
    {
        cubemap::edit_settings(settings);
        _renderer.bake_progress(settings);
    }

    const luisa::compute::Image<float> &image() const noexcept
    {
        return _image;
    }
};
