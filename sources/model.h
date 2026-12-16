#pragma once

#include "sources/scene.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#define NANITE_IMPLEMENTATION
#include <nanite.h>
#undef NANITE_IMPLEMENTATION

#define OPENUSD_IMPLEMENTATION
#include <openusd.h>
#undef OPENUSD_IMPLEMENTATION

namespace model
{
    using NaniteScene = std::unique_ptr<nanite_scene, decltype(&nanite_scene_destroy)>;

    static void check(int ok)
    {
        if (!ok) throw std::runtime_error(nanite_error());
    }

    class Scene
    {
    private:
        std::vector<std::string> _paths;
        std::vector<scene::Material> _materials;
        NaniteScene _nanite{nullptr, nanite_scene_destroy};

        void _build_nanite()
        {
            if (_nanite) return;

            NaniteScene built(nanite_scene_create_resident(), nanite_scene_destroy);
            check(bool(built));

            for (const auto &path : _paths)
            {
                const size_t materialOffset = _materials.size();
                std::vector<uint32_t> meshIds;
                std::vector<uint32_t> assemblyIds;
                openusd::stream_scene_hierarchical(path.c_str(),
                    [&](uint32_t source_id, scene::Mesh &&source,
                        const scene::Material &material) {
                    if (source_id != meshIds.size())
                        throw std::runtime_error(
                            "USD streamed mesh IDs are not sequential");
                    if (source.material_id != UINT32_MAX)
                    {
                        if (materialOffset + size_t(source.material_id) >= UINT32_MAX)
                            throw std::runtime_error("Too many scene materials");
                        source.material_id = uint32_t(materialOffset + source.material_id);
                        if (_materials.size() <= source.material_id)
                            _materials.resize(size_t(source.material_id) + 1u);
                        _materials[source.material_id] = material;
                    }
                    nanite_mesh mesh{};
                    mesh.vertex_count = source.positions.size() / 3u;
                    mesh.positions = source.positions.data();
                    mesh.normals = source.normals.empty() ? nullptr : source.normals.data();
                    mesh.uvs = source.uvs.empty() ? nullptr : source.uvs.data();
                    mesh.index_count = source.indices.size();
                    mesh.indices = source.indices.empty() ? nullptr : source.indices.data();
                    mesh.material_id = source.material_id;
                    std::copy(material.base_color.begin(), material.base_color.end(),
                              mesh.base_color);
    
                    uint32_t id = nanite_add_mesh(built.get(), &mesh);
                    check(id != NANITE_INVALID_ID);
                    meshIds.push_back(id);
                }, [&](uint32_t source_mesh_id,
                       const std::array<float, 12> &m) {
                    if (source_mesh_id >= meshIds.size())
                        throw std::runtime_error(
                            "USD importer produced an invalid streamed mesh reference");
                    check(nanite_add_resident_instance(
                        built.get(), meshIds[source_mesh_id], m.data()));
                }, [&](uint32_t assembly_id,
                       std::vector<openusd::AssemblyPart> &&source_parts) {
                    if (assembly_id != assemblyIds.size())
                        throw std::runtime_error(
                            "USD assembly IDs are not sequential");
                    std::vector<nanite_assembly_part> parts(source_parts.size());
                    for (size_t i = 0u; i < source_parts.size(); ++i) {
                        const auto &source = source_parts[i];
                        if (source.mesh_id >= meshIds.size())
                            throw std::runtime_error(
                                "USD assembly references an invalid streamed mesh");
                        parts[i].mesh_id = meshIds[source.mesh_id];
                        std::copy(source.transform.begin(),
                                  source.transform.end(), parts[i].transform);
                    }
                    const uint32_t id = nanite_add_assembly(
                        built.get(), parts.data(), parts.size());
                    check(id != NANITE_INVALID_ID);
                    assemblyIds.push_back(id);
                }, [&](uint32_t source_assembly_id,
                       const std::array<float, 12> &m) {
                    if (source_assembly_id >= assemblyIds.size())
                        throw std::runtime_error(
                            "USD importer produced an invalid assembly reference");
                    check(nanite_add_resident_assembly_instance(
                        built.get(), assemblyIds[source_assembly_id], m.data()));
                });
            }
            check(nanite_prepare_scene(built.get()));
            _nanite = std::move(built);
            _paths.clear();
        }

    public:
        explicit Scene(std::vector<std::string> paths) : _paths(std::move(paths)) {}
        Scene(Scene &&) noexcept = default;
        Scene &operator=(Scene &&) noexcept = default;
        Scene(const Scene &) = delete;
        Scene &operator=(const Scene &) = delete;

        nanite_scene *get()
        {
            _build_nanite();
            return _nanite.get();
        }

        const std::vector<scene::Material> &materials() const noexcept
        {
            return _materials;
        }

        void reset()
        {
            _nanite.reset();
            _paths.clear();
            _materials.clear();
        }
    };

    static void register_usd_plugins(const char *executable)
    {
        openusd::register_plugins(executable);
    }

    static Scene load_scene(const char *const *paths, size_t count)
    {
        if (!count) throw std::runtime_error("A USD scene path is required");
        std::vector<std::string> models;
        models.reserve(count);
        for (size_t i = 0; i < count; ++i)
        {
            if (!paths[i] || !*paths[i])
                throw std::runtime_error("An empty USD scene path was supplied");
            models.emplace_back(paths[i]);
        }
        return Scene(std::move(models));
    }
}
