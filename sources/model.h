#pragma once

#include "sources/scene.h"
#include <gst_chart.h>

#include <algorithm>
#include <memory>
#include <stdexcept>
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
        scene::Data _source;
        NaniteScene _nanite{nullptr, nanite_scene_destroy};

        void _build_nanite()
        {
            if (_nanite) return;
            if (_source.meshes.empty() || _source.instances.empty())
                throw std::runtime_error("USD scene contains no supported mesh instances");

            NaniteScene built(nanite_scene_create(), nanite_scene_destroy);
            check(bool(built));

            std::vector<uint32_t> meshIds;
            meshIds.reserve(_source.meshes.size());
            for (const auto &source : _source.meshes)
            {
                nanite_mesh mesh{};
                mesh.vertex_count = source.positions.size() / 3u;
                mesh.positions = source.positions.data();
                mesh.normals = source.normals.empty() ? nullptr : source.normals.data();
                mesh.uvs = source.uvs.empty() ? nullptr : source.uvs.data();
                mesh.index_count = source.indices.size();
                mesh.indices = source.indices.empty() ? nullptr : source.indices.data();
                // GST surface domain: stable source mesh index, not transient cluster ID.
                // The original material is still used for the base color below.
                mesh.material_id = static_cast<uint32_t>(meshIds.size());
                mesh.surface_charts = source.surface_charts.data();

                const scene::Material *material = source.material_id < _source.materials.size()
                    ? &_source.materials[source.material_id]
                    : nullptr;
                if (material)
                    std::copy(material->base_color.begin(), material->base_color.end(),
                              mesh.base_color);
                else {
                    mesh.base_color[0] = mesh.base_color[1] = mesh.base_color[2] = 0.7f;
                    mesh.base_color[3] = 1.0f;
                }

                uint32_t id = nanite_add_mesh(built.get(), &mesh);
                check(id != NANITE_INVALID_ID);
                meshIds.push_back(id);
            }

            for (const auto &instance : _source.instances)
            {
                if (instance.mesh_id >= meshIds.size())
                    throw std::runtime_error("USD importer produced an invalid mesh reference");
                check(nanite_add_spatial_instance_domain(
                    built.get(), meshIds[instance.mesh_id], instance.transform.data(),
                    instance.chunk_size, instance.domain_base));
            }
            _nanite = std::move(built);
        }

    public:
        explicit Scene(scene::Data source) : _source(std::move(source)) {gst_chart::prepare(_source);}
        Scene(Scene &&) noexcept = default;
        Scene &operator=(Scene &&) noexcept = default;
        Scene(const Scene &) = delete;
        Scene &operator=(const Scene &) = delete;

        const scene::Data &source() const { return _source; }

        nanite_scene *get()
        {
            _build_nanite();
            return _nanite.get();
        }

        void reset()
        {
            _nanite.reset();
            _source = {};
        }
    };

    static void register_usd_plugins(const char *executable)
    {
        openusd::register_plugins(executable);
    }

    static Scene load_scene(const char *path)
    {
        return Scene(openusd::load_scene(path));
    }
}
