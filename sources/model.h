#pragma once

#include "sources/scene.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <map>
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
        std::string _path;
        NaniteScene _nanite{nullptr, nanite_scene_destroy};
        std::shared_ptr<openusd::RegionalReader> _reader;
        openusd::Region _region{};
        using MeshKey = std::pair<std::string, std::string>;
        std::map<MeshKey, uint32_t> _compiled_meshes;
        std::shared_ptr<const Scene> _previous;

        void _build_nanite()
        {
            if (_nanite) return;

            float spatial_chunk_size = 2.0f;
            if (const char *value = std::getenv(
                    "NANITE_DEBUG_SPATIAL_CHUNK_SIZE")) {
                char *end = nullptr;
                spatial_chunk_size = std::strtof(value, &end);
                if (end == value || *end != '\0' ||
                    !std::isfinite(spatial_chunk_size) ||
                    spatial_chunk_size <= 0.0f)
                    throw std::runtime_error(
                        "NANITE_DEBUG_SPATIAL_CHUNK_SIZE must be a finite positive number");
            }

            NaniteScene built(nanite_scene_create(), nanite_scene_destroy);
            check(bool(built));

            std::vector<uint32_t> meshIds;
            std::vector<uint32_t> assemblyIds;
            uint64_t streamed_instances = 0u;
            auto receive_mesh = [&](uint32_t source_id, scene::Mesh &&source,
                    const scene::Material &material) {
                if (source_id != meshIds.size())
                    throw std::runtime_error(
                        "USD streamed mesh IDs are not sequential");
                nanite_mesh mesh{};
                mesh.vertex_count = source.positions.size() / 3u;
                mesh.positions = source.positions.data();
                mesh.normals = source.normals.empty() ? nullptr : source.normals.data();
                mesh.uvs = source.uvs.empty() ? nullptr : source.uvs.data();
                mesh.index_count = source.indices.size();
                mesh.indices = source.indices.empty() ? nullptr : source.indices.data();
                mesh.material_id = source.material_id;
                mesh.double_sided = source.double_sided ? 1u : 0u;
                std::copy(material.base_color.begin(), material.base_color.end(),
                          mesh.base_color);

                const MeshKey key{source.source_path, material.source_path};
                uint32_t id = NANITE_INVALID_ID;
                if (_previous && _reader && _reader == _previous->_reader &&
                    !source.source_path.empty()) {
                    auto found = _previous->_compiled_meshes.find(key);
                    if (found != _previous->_compiled_meshes.end()) {
                        id = nanite_copy_mesh(built.get(), _previous->_nanite.get(),
                                              found->second, &mesh);
                        check(id != NANITE_INVALID_ID);
                    }
                }
                if (id == NANITE_INVALID_ID)
                    id = nanite_add_mesh(built.get(), &mesh);
                check(id != NANITE_INVALID_ID);
                if (!source.source_path.empty())
                    _compiled_meshes.emplace(key, id);
                meshIds.push_back(id);
            };
            auto receive_instance = [&](uint32_t source_mesh_id,
                   const std::array<float, 12> &m) {
                if (source_mesh_id >= meshIds.size())
                    throw std::runtime_error(
                        "USD importer produced an invalid streamed mesh reference");
                const float transform[16] = {
                    m[0], m[4], m[8], 0.f,
                    m[1], m[5], m[9], 0.f,
                    m[2], m[6], m[10], 0.f,
                    m[3], m[7], m[11], 1.f};
                check(nanite_add_spatial_instance(
                    built.get(), meshIds[source_mesh_id], transform,
                    spatial_chunk_size));
                ++streamed_instances;
            };
            auto receive_assembly = [&](uint32_t assembly_id,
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
            };
            auto receive_assembly_instance = [&](uint32_t source_assembly_id,
                   const std::array<float, 12> &m) {
                if (source_assembly_id >= assemblyIds.size())
                    throw std::runtime_error(
                        "USD importer produced an invalid assembly reference");
                const float transform[16] = {
                    m[0], m[4], m[8], 0.f,
                    m[1], m[5], m[9], 0.f,
                    m[2], m[6], m[10], 0.f,
                    m[3], m[7], m[11], 1.f};
                check(nanite_add_spatial_assembly_instance(
                    built.get(), assemblyIds[source_assembly_id],
                    transform, spatial_chunk_size));
                ++streamed_instances;
            };
            if (_reader)
                _reader->stream(_region, receive_mesh, receive_instance,
                    receive_assembly, receive_assembly_instance);
            else
                openusd::stream_scene_hierarchical(_path.c_str(), receive_mesh,
                    receive_instance, receive_assembly, receive_assembly_instance);
            if (meshIds.empty() || streamed_instances == 0u)
                throw std::runtime_error(
                    "USD scene contains no supported mesh instances");
            _nanite = std::move(built);
            _previous.reset();
            _path.clear();
        }

    public:
        explicit Scene(std::string path) : _path(std::move(path)) {}
        Scene(std::shared_ptr<openusd::RegionalReader> reader, openusd::Region region,
              std::shared_ptr<const Scene> previous = {})
            : _reader(std::move(reader)), _region(region), _previous(std::move(previous)) {}
        void prepare() {
            _build_nanite();
            check(nanite_prepare_scene(_nanite.get()));
        }
        Scene(Scene &&) noexcept = default;
        Scene &operator=(Scene &&) noexcept = default;
        Scene(const Scene &) = delete;
        Scene &operator=(const Scene &) = delete;

        nanite_scene *get()
        {
            _build_nanite();
            return _nanite.get();
        }

        void reset()
        {
            _nanite.reset();
            _path.clear();
        }
    };

    static void register_usd_plugins(const char *executable)
    {
        openusd::register_plugins(executable);
    }

    static Scene load_scene(const char *path)
    {
        if (!path || !*path)
            throw std::runtime_error("A USD scene path is required");
        return Scene(path);
    }
}
