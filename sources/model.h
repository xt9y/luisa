#pragma once

#include "sources/scene.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <chrono>
#include <cstdio>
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
#include "sources/world_archive.h"
#include "sources/world_spool.h"
#include "sources/world_mesh_cache.h"
#include "sources/basic_chunks.h"
#include "sources/world-hlod.h"

#define OPENUSD_IMPLEMENTATION
#include <openusd.h>
#undef OPENUSD_IMPLEMENTATION

namespace model
{
    using NaniteScene = std::shared_ptr<nanite_scene>;

    static void check(int ok)
    {
        if (!ok) throw std::runtime_error(nanite_error());
    }

    class Scene
    {
        using MeshKey = std::pair<std::string, std::string>;
        using PartKey = std::pair<uint32_t, std::array<float, 12>>;
        using AssemblyKey = std::vector<PartKey>;
        struct MeshRecord {
            MeshKey key;
            size_t triangles{};
        };
        struct Placement {
            openusd::PlacementBounds bounds;
            std::array<float, 12> transform;
            uint32_t id{};
            bool assembly{};
        };

        std::string _path;
        NaniteScene _nanite{nullptr, nanite_scene_destroy};
        std::shared_ptr<const world_archive::BasicArchive> _archive_source;
        size_t _loaded_cells{};
        std::shared_ptr<openusd::RegionalReader> _reader;
        openusd::Region _region{};
        uint64_t _reader_revision{};
        bool _archive_cook = false;
        std::string _cook_destination;
        float _spatial_chunk_size = 2.f;
        std::map<MeshKey, uint32_t> _compiled_meshes;
        std::map<uint32_t, MeshRecord> _mesh_records;
        std::vector<scene::Material> _materials;
        std::map<std::string, uint32_t> _material_ids;
        std::map<AssemblyKey, uint32_t> _assembly_ids;
        std::vector<Placement> _placements;
        // Exact old->new compiled mesh IDs for GPU page migration.
        std::vector<uint32_t> _previous_mesh_remap;
        std::shared_ptr<const Scene> _previous;
        std::function<void()> _checkpoint;
        openusd::ImportObserver _observer;
        std::function<void(const char *, uint64_t, uint64_t)> _load_progress;
        size_t _retained{}, _added{}, _reused_meshes{}, _reused_chunks{};

        uint32_t material_id(const scene::Material &material)
        {
            auto found = _material_ids.find(material.source_path);
            if (found != _material_ids.end()) return found->second;
            const auto id = nanite_detail::narrow(_materials.size());
            _materials.push_back(material);
            _material_ids.emplace(material.source_path, id);
            return id;
        }

        void _build_nanite()
        {
            if (_nanite) return;
            auto checkpoint = [&] { if (_checkpoint) _checkpoint(); };
            checkpoint();
            if (_reader) {
                if (_load_progress) _load_progress("Composing regional USD payloads", 0u, 0u);
                _reader_revision = _reader->prepare_region(_region, _checkpoint);
            }
            float spatial_chunk_size = _spatial_chunk_size;
            if (const char *value = std::getenv("NANITE_DEBUG_SPATIAL_CHUNK_SIZE"); value && !_archive_cook) {
                char *end = nullptr;
                spatial_chunk_size = std::strtof(value, &end);
                if (end == value || *end != '\0' ||
                    !std::isfinite(spatial_chunk_size) || spatial_chunk_size <= 0.f)
                    throw std::runtime_error("Invalid NANITE_DEBUG_SPATIAL_CHUNK_SIZE");
            }
            NaniteScene built(nanite_scene_create(), nanite_scene_destroy);
            check(bool(built));
            built->data->load_progress = _load_progress;
            built->data->archive_cook = _archive_cook;
            std::unique_ptr<world_spool::Cook> spool;
            std::unique_ptr<world_mesh_cache::Cache> asset_cache;
            if (_archive_cook) {
                spool = std::make_unique<world_spool::Cook>(_cook_destination);
                spool->bind(*built->data);
                asset_cache = std::make_unique<world_mesh_cache::Cache>(_cook_destination);
            }
            std::unique_ptr<basic_chunks::Cooker> chunk_cooker;
            if (_archive_cook) {
                chunk_cooker=std::make_unique<basic_chunks::Cooker>(built.get(),spatial_chunk_size,
                    [&] { spool->drain_pages(*built->data); }, checkpoint);
            }
            material_id(scene::Material{});
            const bool reuse_compiled = _previous && _reader &&
                _reader == _previous->_reader && _previous->_nanite;
            const bool complete_world = _reader && !(_region.radius > 0.0);
            // A whole-world scan already visits every authored placement.
            // Don't evaluate millions of placement bounds just to exclude
            // the bootstrap region. Only reuse its compiled mesh/proxy data.
            // A newly composed payload can introduce placements inside the
            // old window (e.g. a prototype dependency). Reuse mesh hierarchies,
            // but rebuild placement membership against the new composition.
            const bool incremental = reuse_compiled && !complete_world &&
                _reader_revision == _previous->_reader_revision;
            const auto *old = reuse_compiled ? _previous->_nanite.get() : nullptr;
            std::map<uint32_t, uint32_t> old_mesh_by_new;
            std::vector<uint32_t> old_mesh(old ? old->data->assets.size() : 0u,
                                          NANITE_INVALID_ID);
            std::vector<uint32_t> old_assembly(old ? old->data->assemblies.size() : 0u,
                                              NANITE_INVALID_ID);
            auto copy_mesh = [&](uint32_t id) {
                auto &mapped = old_mesh.at(id);
                if (mapped != NANITE_INVALID_ID) return mapped;
                auto record = _previous->_mesh_records.find(id);
                if (record != _previous->_mesh_records.end() && !record->second.key.first.empty()) {
                    auto found = _compiled_meshes.find(record->second.key);
                    if (found != _compiled_meshes.end()) {
                        mapped = found->second;
                        old_mesh_by_new.emplace(mapped, id);
                        return mapped;
                    }
                }
                checkpoint();
                const auto &asset = old->data->assets.at(id);
                nanite_mesh meta{};
                meta.double_sided = asset.double_sided ? 1u : 0u;
                meta.material_id = asset.material < _previous->_materials.size()
                    ? material_id(_previous->_materials[asset.material]) : asset.material;
                meta.base_color[0] = asset.color.x; meta.base_color[1] = asset.color.y;
                meta.base_color[2] = asset.color.z; meta.base_color[3] = asset.color.w;
                if (record != _previous->_mesh_records.end())
                    meta.vertex_count = record->second.triangles * 3u;
                mapped = nanite_copy_mesh(built.get(), old, id, &meta);
                check(mapped != NANITE_INVALID_ID);
                old_mesh_by_new.emplace(mapped, id);
                if (record != _previous->_mesh_records.end()) {
                    _mesh_records.emplace(mapped, record->second);
                    if (!record->second.key.first.empty())
                        _compiled_meshes.emplace(record->second.key, mapped);
                }
                ++_reused_meshes;
                return mapped;
            };
            auto copy_assembly = [&](uint32_t id) {
                auto &mapped = old_assembly.at(id);
                if (mapped != NANITE_INVALID_ID) return mapped;
                const auto &source = old->data->assemblies.at(id);
                AssemblyKey key;
                for (const auto &part : source.parts)
                    key.emplace_back(copy_mesh(part.mesh), part.transform);
                if (!source.proxy_only) {
                    auto found = _assembly_ids.find(key);
                    if (found != _assembly_ids.end()) return mapped = found->second;
                }
                for (const auto &part : source.proxy_parts) copy_mesh(part.mesh);
                mapped = nanite_copy_assembly(built.get(), old, id,
                    old_mesh.data(), old_mesh.size());
                check(mapped != NANITE_INVALID_ID);
                if (!source.proxy_only) _assembly_ids.emplace(std::move(key), mapped);
                return mapped;
            };
            auto insert = [&](Placement placement) {
                if (chunk_cooker) {
                    if (placement.assembly) {
                        // Do not assign a multi-mesh assembly to its origin:
                        // its parts can occupy completely different cells.
                        const auto &parts = built->data->assemblies.at(placement.id).parts;
                        for (const auto &part : parts) {
                            std::array<float,12> matrix;
                            nanite_detail::compose_transform(placement.transform,part.transform,matrix);
                            chunk_cooker->add(part.mesh,matrix);
                        }
                    } else chunk_cooker->add(placement.id,placement.transform);
                    return;
                }
                const auto &m = placement.transform;
                const float transform[16] = {
                    m[0], m[4], m[8], 0.f, m[1], m[5], m[9], 0.f,
                    m[2], m[6], m[10], 0.f, m[3], m[7], m[11], 1.f};
                if (placement.assembly)
                    check(nanite_add_spatial_assembly_instance(built.get(),
                        placement.id, transform, spatial_chunk_size));
                else
                    check(nanite_add_spatial_instance(built.get(),
                        placement.id, transform, spatial_chunk_size));
                if (_reader && !complete_world) _placements.push_back(std::move(placement));
            };

            std::vector<uint32_t> meshIds, assemblyIds;
            openusd::PlacementBounds current_bounds{};
            auto receive_mesh = [&](uint32_t source_id, scene::Mesh &&source,
                                    const scene::Material &material) {
                checkpoint();
                if (source_id != meshIds.size())
                    throw std::runtime_error("USD streamed mesh IDs are not sequential");
                const MeshKey key{source.source_path, material.source_path};
                uint32_t id = NANITE_INVALID_ID;
                if (!key.first.empty()) {
                    auto found = _compiled_meshes.find(key);
                    if (found != _compiled_meshes.end()) id = found->second;
                    if (id == NANITE_INVALID_ID && reuse_compiled) {
                        auto prior = _previous->_compiled_meshes.find(key);
                        if (prior != _previous->_compiled_meshes.end())
                            id = copy_mesh(prior->second);
                    }
                }
                if (id == NANITE_INVALID_ID) {
                    nanite_mesh mesh{};
                    mesh.vertex_count = source.positions.size() / 3u;
                    mesh.positions = source.positions.data();
                    mesh.normals = source.normals.empty() ? nullptr : source.normals.data();
                    mesh.uvs = source.uvs.empty() ? nullptr : source.uvs.data();
                    mesh.index_count = source.indices.size();
                    mesh.indices = source.indices.empty() ? nullptr : source.indices.data();
                    mesh.material_id = material_id(material);
                    mesh.double_sided = source.double_sided ? 1u : 0u;
                    std::copy(material.base_color.begin(), material.base_color.end(), mesh.base_color);
                    id = asset_cache ? asset_cache->compile(built.get(), mesh) :
                        nanite_add_mesh(built.get(), &mesh);
                    check(id != NANITE_INVALID_ID);
                    if (spool) spool->drain_pages(*built->data);
                    _mesh_records.emplace(id, MeshRecord{key,
                        (mesh.indices ? mesh.index_count : mesh.vertex_count) / 3u});
                    if (!key.first.empty()) _compiled_meshes.emplace(key, id);
                }
                meshIds.push_back(id);
            };
            auto receive_instance = [&](uint32_t id, const std::array<float, 12> &m) {
                insert({current_bounds, m, meshIds.at(id), false});
                ++_added;
            };
            auto receive_assembly = [&](uint32_t source_id,
                                        std::vector<openusd::AssemblyPart> &&source_parts) {
                if (source_id != assemblyIds.size())
                    throw std::runtime_error("USD assembly IDs are not sequential");
                std::vector<nanite_assembly_part> parts(source_parts.size());
                AssemblyKey key;
                for (size_t i = 0u; i < source_parts.size(); ++i) {
                    const auto &source = source_parts[i];
                    parts[i].mesh_id = meshIds.at(source.mesh_id);
                    std::copy(source.transform.begin(), source.transform.end(), parts[i].transform);
                    key.emplace_back(parts[i].mesh_id, source.transform);
                }
                auto found = _assembly_ids.find(key);
                uint32_t id = NANITE_INVALID_ID;
                if (found != _assembly_ids.end()) id = found->second;
                else if (reuse_compiled) {
                    AssemblyKey prior_key;
                    prior_key.reserve(key.size());
                    for (const auto &part : key) {
                        const auto prior = old_mesh_by_new.find(part.first);
                        if (prior == old_mesh_by_new.end()) break;
                        prior_key.emplace_back(prior->second, part.second);
                    }
                    if (prior_key.size() == key.size()) {
                        const auto prior = _previous->_assembly_ids.find(prior_key);
                        if (prior != _previous->_assembly_ids.end()) id = copy_assembly(prior->second);
                    }
                }
                if (id == NANITE_INVALID_ID) {
                    id = nanite_add_assembly(built.get(), parts.data(), parts.size());
                    check(id != NANITE_INVALID_ID);
                    if (spool) spool->drain_pages(*built->data);
                    _assembly_ids.emplace(std::move(key), id);
                }
                assemblyIds.push_back(id);
            };
            auto receive_assembly_instance = [&](uint32_t id, const std::array<float, 12> &m) {
                insert({current_bounds, m, assemblyIds.at(id), true});
                ++_added;
            };
            if (_reader) {
                _reader->stream(_region, receive_mesh, receive_instance,
                    receive_assembly, receive_assembly_instance,
                    [&](const openusd::PlacementBounds &b) { current_bounds = b; },
                    incremental ? &_previous->_region : nullptr, _checkpoint, &_observer);
            } else {
                openusd::stream_scene_hierarchical(_path.c_str(), receive_mesh,
                    receive_instance, receive_assembly, receive_assembly_instance);
                if (!_added) throw std::runtime_error("USD scene contains no supported mesh instances");
            }

            if (spool) {
                chunk_cooker->flush();
                chunk_cooker.reset();
                // Source composition no longer participates in the archive
                // pack/index pass. Release it before reading spool ranges.
                if (complete_world) _reader->release_stage();
                if (_load_progress) _load_progress("Finalizing disk-backed placements", 0u, 0u);
                spool->finish(*built->data, _checkpoint);
                spool.reset();
            }

            // Discover entering placements first. Empty expansion rings must
            // not clone compressed geometry or rebuild the immutable scene.
            if (incremental && _added == 0u &&
                old->data->spatial_chunk_size == spatial_chunk_size) {
                bool all_retained = true;
                size_t tested = 0u;
                for (const auto &placement : _previous->_placements) {
                    if ((++tested & 1023u) == 0u) checkpoint();
                    if (!openusd::intersects(_region, placement.bounds)) {
                        all_retained = false;
                        break;
                    }
                }
                if (all_retained) {
                    _nanite = _previous->_nanite;
                    _compiled_meshes = _previous->_compiled_meshes;
                    _mesh_records = _previous->_mesh_records;
                    _materials = _previous->_materials;
                    _material_ids = _previous->_material_ids;
                    _assembly_ids = _previous->_assembly_ids;
                    _placements = _previous->_placements;
                    _retained = _placements.size();
                    _previous.reset();
                    _path.clear();
                    return;
                }
            }
            // The old complete placement set and the exact same USD bounds
            // predicate define the intersection. No transform-based dedup:
            // coincident authored instances are legitimate separate objects.
            if (incremental) {
                size_t tested = 0u;
                for (auto placement : _previous->_placements) {
                    if ((++tested & 1023u) == 0u) checkpoint();
                    if (!openusd::intersects(_region, placement.bounds)) continue;
                    placement.id = placement.assembly
                        ? copy_assembly(placement.id) : copy_mesh(placement.id);
                    insert(std::move(placement));
                    ++_retained;
                }
            }

            // Reuse a chunk's compiled aggregate only if the multiset of
            // placements, including transforms, is exactly unchanged.
            if (reuse_compiled && old->data->spatial_chunk_size == spatial_chunk_size &&
                !std::getenv("NANITE_DISABLE_CHUNK_PROXIES")) {
                auto &dst = *built->data;
                for (const auto &[cell, index] : dst.spatial_chunks) {
                    checkpoint();
                    const auto found = old->data->spatial_chunks.find(cell);
                    if (found == old->data->spatial_chunks.end()) continue;
                    const auto &prior = old->data->chunks[found->second];
                    auto &chunk = dst.chunks[index];
                    if (prior.aggregate_assembly == NANITE_INVALID_ID ||
                        prior.instances.size() != chunk.instances.size() ||
                        prior.assemblies.size() != chunk.assemblies.size()) continue;
                    auto same = [](const auto &a, const auto &b, const auto &remap, auto id) {
                        std::vector<PartKey> first, second;
                        first.reserve(a.size()); second.reserve(b.size());
                        for (const auto &p : a) {
                            const auto mapped = remap.at(id(p));
                            if (mapped == NANITE_INVALID_ID) return false;
                            first.emplace_back(mapped, p.transform);
                        }
                        for (const auto &p : b) second.emplace_back(id(p), p.transform);
                        std::sort(first.begin(), first.end());
                        std::sort(second.begin(), second.end());
                        return first == second;
                    };
                    if (!same(prior.instances, chunk.instances, old_mesh,
                              [](const auto &p) { return p.mesh; }) ||
                        !same(prior.assemblies, chunk.assemblies, old_assembly,
                              [](const auto &p) { return p.assembly; })) continue;
                    const auto aggregate = copy_assembly(prior.aggregate_assembly);
                    chunk.aggregate_assembly = aggregate;
                    chunk.aggregate_instance = prior.aggregate_instance;
                    chunk.aggregate_instance.assembly = aggregate;
                    chunk.aggregate_error = prior.aggregate_error;
                    chunk.aggregate_output_part_bound = prior.aggregate_output_part_bound;
                    chunk.aggregate_group_state_bound = prior.aggregate_group_state_bound;
                    chunk.aggregate_root_work_bound = prior.aggregate_root_work_bound;
                    chunk.aggregate_proxy_bytes = prior.aggregate_proxy_bytes;
                    dst.spatial_proxy_bytes += prior.aggregate_proxy_bytes;
                    ++_reused_chunks;
                }
            }
            checkpoint();
            _previous_mesh_remap = std::move(old_mesh);
            _nanite = std::move(built);
            _previous.reset();
            _path.clear();
        }

    public:
        explicit Scene(std::string path) : _path(std::move(path)) {}
        Scene(std::shared_ptr<const world_archive::BasicArchive> archive,
              NaniteScene snapshot, size_t placements, size_t cells)
            : _nanite(std::move(snapshot)), _archive_source(std::move(archive)),
              _loaded_cells(cells), _added(placements) {
            if (!_nanite || !_nanite->prepared || !_nanite->data->basic_flat)
                throw std::runtime_error("Invalid full-detail chunk snapshot");
        }
        std::shared_ptr<const world_archive::BasicArchive> archive_source() const { return _archive_source; }
        size_t loaded_cells() const noexcept { return _loaded_cells; }
        Scene(std::shared_ptr<openusd::RegionalReader> reader, openusd::Region region,
              std::shared_ptr<const Scene> previous = {},
              std::function<void()> checkpoint = {}, float spatial_chunk_size = 2.f)
            : _reader(std::move(reader)), _region(region), _spatial_chunk_size(spatial_chunk_size), _previous(std::move(previous)),
              _checkpoint(std::move(checkpoint)) {}
        void set_loading_observer(openusd::ImportObserver observer,
            std::function<void(const char *, uint64_t, uint64_t)> progress) {
            _observer = std::move(observer);
            _load_progress = std::move(progress);
        }
        void set_archive_cook(std::string destination) {
            if (_nanite) throw std::runtime_error("Archive cook must be selected before preparing the scene");
            _archive_cook = true;
            _cook_destination = std::move(destination);
        }
        void prepare() {
            const auto begin = std::chrono::steady_clock::now();
            _build_nanite();
            const auto imported = std::chrono::steady_clock::now();
            if (_checkpoint) _checkpoint();
            if (_archive_cook && _reader && !(_region.radius > 0.0)) {
                if (_load_progress) _load_progress("Releasing USD source before proxy compilation", 0u, 0u);
                _reader->release_stage();
            }
            if (_load_progress) _load_progress("Preparing spatial hierarchy", 0u, 0u);
            check(nanite_prepare_scene(_nanite.get()));
            if (_checkpoint) _checkpoint();
            if (_load_progress) _load_progress("CPU scene ready", 1u, 1u);
            _checkpoint = {};
            _observer = {};
            _load_progress = {};
            if (_reader && !(_region.radius > 0.0))
                std::fprintf(stderr, "[world] import + mesh hierarchies %.1f ms; chunk proxy preparation %.1f ms; %zu reused meshes\n",
                    std::chrono::duration<double, std::milli>(imported - begin).count(),
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - imported).count(),
                    _reused_meshes);
        }
        void release_import_reader() {
            // A complete immutable world needs no live USD stage/index or
            // redundant root triangle soup used only to construct proxies.
            // Compressed render pages, DAGs, cluster bounds and all instance
            // transforms remain intact; no renderable geometry is removed.
            if (_nanite && _nanite->prepared) {
                size_t bytes = 0u;
                for (auto &asset : _nanite->data->assets) {
                    bytes += asset.root_positions.capacity() * sizeof(float)
                        + asset.root_normals.capacity() * sizeof(float)
                        + asset.root_uvs.capacity() * sizeof(float)
                        + asset.root_indices.capacity() * sizeof(uint32_t);
                    std::vector<float>().swap(asset.root_positions);
                    std::vector<float>().swap(asset.root_normals);
                    std::vector<float>().swap(asset.root_uvs);
                    std::vector<uint32_t>().swap(asset.root_indices);
                }
                std::fprintf(stderr, "[world] released %.1f MiB of proxy build-only geometry\n", double(bytes) / 1048576.0);
            }
            _reader.reset();
        }
        bool empty() const noexcept { return _retained + _added == 0; }
        size_t retained() const noexcept { return _retained; }
        size_t added() const noexcept { return _added; }
        size_t reused_meshes() const noexcept { return _reused_meshes; }
        size_t reused_chunks() const noexcept { return _reused_chunks; }
        const std::vector<uint32_t> &previous_mesh_remap() const noexcept { return _previous_mesh_remap; }
        Scene(Scene &&) noexcept = default;
        Scene &operator=(Scene &&) noexcept = default;
        Scene(const Scene &) = delete;
        Scene &operator=(const Scene &) = delete;
        nanite_scene *get() { _build_nanite(); return _nanite.get(); }
        void reset() { _nanite.reset(); _path.clear(); }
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
