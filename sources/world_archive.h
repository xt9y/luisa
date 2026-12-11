#pragma once
// Native, versioned runtime archive. Generated offline by the same Luisa
// build; it is not an interchange format. Only load trusted local archives.
// Include after NANITE_IMPLEMENTATION so the frozen scene types are available.
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <vector>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#endif

namespace world_archive {
    using namespace nanite_detail;
    inline void check(bool valid, const char *why) {
        if (!valid) throw std::runtime_error(why);
    }

    struct Mapping {
        std::shared_ptr<void> owner;
        const unsigned char *data{};
        size_t size{};
    };

    inline Mapping map(const std::string &path) {
#ifdef _WIN32
        const auto wide = std::filesystem::path(path).wstring();
        HANDLE file = CreateFileW(wide.c_str(), GENERIC_READ, FILE_SHARE_READ,
                                  nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        check(file != INVALID_HANDLE_VALUE, "Cannot open Nanite world archive");
        LARGE_INTEGER length{};
        if (!GetFileSizeEx(file, &length) || length.QuadPart <= 0 ||
            uint64_t(length.QuadPart) > std::numeric_limits<size_t>::max()) {
            CloseHandle(file);
            throw std::runtime_error("Invalid Nanite world archive length");
        }
        HANDLE mapping = CreateFileMappingW(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
        CloseHandle(file);
        check(mapping != nullptr, "Cannot create Nanite archive mapping");
        void *ptr = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0);
        CloseHandle(mapping);
        check(ptr != nullptr, "Cannot map Nanite world archive");
        const auto size = size_t(length.QuadPart);
        return {std::shared_ptr<void>(ptr, [](void *p) { UnmapViewOfFile(p); }),
            static_cast<const unsigned char *>(ptr), size};
#else
        int fd = ::open(path.c_str(), O_RDONLY);
        check(fd >= 0, "Cannot open Nanite world archive");
        struct stat st{};
        if (::fstat(fd, &st) != 0 || st.st_size <= 0 ||
            uint64_t(st.st_size) > std::numeric_limits<size_t>::max()) {
            ::close(fd);
            throw std::runtime_error("Invalid Nanite world archive length");
        }
        const auto size = size_t(st.st_size);
        void *ptr = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);
        check(ptr != MAP_FAILED, "Cannot map Nanite world archive");
        return {std::shared_ptr<void>(ptr, [size](void *p) { ::munmap(p, size); }),
            static_cast<const unsigned char *>(ptr), size};
#endif
    }

    // ABI stamp prevents accidentally opening archives from incompatible
    // architectures/debug configurations. Bump schema when fields change.
    inline constexpr uint64_t magic = 0x31444c524f57414eull;
    inline constexpr uint32_t version = 8u; // mapped region culling metadata and capacity costs
    inline constexpr std::array<uint32_t, 13> abi{
        uint32_t(sizeof(size_t)), uint32_t(sizeof(bool)),
        uint32_t(sizeof(float3)), uint32_t(sizeof(float4)),
        uint32_t(sizeof(uint4)), uint32_t(sizeof(nanite_clodGroup)),
        uint32_t(sizeof(nanite_clodNode)), uint32_t(sizeof(Cluster)),
        uint32_t(sizeof(AssemblyPart)), uint32_t(sizeof(AssemblyInstance)),
        uint32_t(sizeof(ChunkInstance)), uint32_t(NANITE_DEBUG_TIMING),
        uint32_t(WORDS_PER_CLUSTER)
    };

    struct Writer {
        std::ofstream out, payload;
        std::function<void()> checkpoint;
        explicit Writer(const std::filesystem::path &metadata, const std::filesystem::path &path,
                        std::function<void()> check_progress = {})
            : out(metadata, std::ios::binary | std::ios::trunc),
              payload(path, std::ios::binary | std::ios::trunc),
              checkpoint(std::move(check_progress)) {
            check(bool(out) && bool(payload), "Cannot create Nanite world archive");
        }
        uint64_t payload_offset() {
            const auto pos = payload.tellp();
            check(pos >= std::streampos(0), "Cannot locate archive payload");
            return uint64_t(std::streamoff(pos));
        }
        void payload_bytes(const void *src, size_t n) {
            if (!n) return;
            check(n <= size_t(std::numeric_limits<std::streamsize>::max()), "Archive payload too large");
            payload.write(static_cast<const char *>(src), std::streamsize(n));
            check(bool(payload), "Nanite payload write failed");
        }
        template<class T> void payload_scalar(const T &v) { payload_bytes(&v, sizeof(v)); }
        void bytes(const void *src, size_t n) {
            if (!n) return;
            check(n <= size_t(std::numeric_limits<std::streamsize>::max()), "Archive write too large");
            out.write(static_cast<const char *>(src), std::streamsize(n));
            check(bool(out), "Nanite world archive write failed");
        }
        template<class T> void scalar(const T &v) {
            static_assert(std::is_trivially_copyable_v<T>);
            bytes(&v, sizeof(v));
        }
        template<class... T> void values(T &...v) { (scalar(v), ...); }
        template<class T> void vec(std::vector<T> &v) {
            static_assert(std::is_trivially_copyable_v<T>);
            scalar(uint64_t(v.size()));
            bytes(v.data(), v.size() * sizeof(T));
        }
        template<class T, class F> void seq(std::vector<T> &v, F f) {
            scalar(uint64_t(v.size()));
            for (auto &item : v) {
                if (checkpoint) checkpoint();
                f(*this, item);
            }
        }
        template<class T> void placements(std::vector<T> &owned, std::span<const T> &mapped) {
            static_assert(std::is_trivially_copyable_v<T> && alignof(T) <= 64u);
            const auto view = mapped.empty() ? std::span<const T>{owned} : mapped;
            scalar(uint64_t(view.size()));
            const auto offset = payload_offset();
            const size_t padding = (alignof(T) - offset % alignof(T)) % alignof(T);
            const std::array<unsigned char, 64> zeros{};
            payload_bytes(zeros.data(), padding);
            scalar(payload_offset());
            payload_bytes(view.data(), view.size_bytes());
        }
        void page(Page &p) {
            values(p.count, p.depth, p.pinned, p.world_pinned);
            scalar(uint64_t(p.bytes_size()));
            scalar(payload_offset());
            payload_bytes(p.bytes_data(), p.bytes_size());
        }
        void cells(std::map<std::array<int64_t,3>, uint> &cells) {
            scalar(uint64_t(cells.size()));
            for (const auto &[key, id] : cells) { scalar(key); scalar(id); }
        }
    };

    struct Reader {
        const unsigned char *p;
        size_t remaining;
        const unsigned char *payload_base{};
        size_t payload_limit{};
        const unsigned char *range(uint64_t offset, size_t bytes) const {
            check(payload_base && offset <= payload_limit &&
                  bytes <= payload_limit - size_t(offset), "Invalid archive payload range");
            return payload_base + size_t(offset);
        }
        const unsigned char *take(size_t n) {
            check(n <= remaining, "Truncated Nanite world archive");
            const auto *result = p;
            p += n;
            remaining -= n;
            return result;
        }
        template<class T> void scalar(T &v) {
            static_assert(std::is_trivially_copyable_v<T>);
            std::memcpy(&v, take(sizeof(v)), sizeof(v));
        }
        template<class... T> void values(T &...v) { (scalar(v), ...); }
        size_t count(size_t element_min) {
            uint64_t n{};
            scalar(n);
            check(n <= std::numeric_limits<size_t>::max() &&
                  n <= remaining / element_min, "Invalid archive array length");
            return size_t(n);
        }
        template<class T> void vec(std::vector<T> &v) {
            static_assert(std::is_trivially_copyable_v<T>);
            const auto n = count(sizeof(T));
            const auto *src = take(n * sizeof(T));
            v.resize(n);
            if (n) std::memcpy(v.data(), src, n * sizeof(T));
        }
        template<class T, class F> void seq(std::vector<T> &v, F f) {
            const auto n = count(1u);
            // Every serialized record has at least one scalar/array header;
            // limit memory expansion on malformed input.
            check(n <= remaining / sizeof(uint64_t), "Invalid archive record count");
            v.resize(n);
            for (auto &item : v) f(*this, item);
        }
        template<class T> void placements(std::vector<T> &owned, std::span<const T> &mapped) {
            static_assert(std::is_trivially_copyable_v<T> && alignof(T) <= 64u);
            uint64_t n{}, offset{};
            values(n, offset);
            check(n <= std::numeric_limits<size_t>::max() / sizeof(T) &&
                  offset % alignof(T) == 0u, "Invalid archive placement range");
            const auto *src = range(offset, size_t(n) * sizeof(T));
            owned.clear();
            mapped = std::span<const T>{reinterpret_cast<const T *>(src), size_t(n)};
        }
        void page(Page &p) {
            values(p.count, p.depth, p.pinned, p.world_pinned);
            uint64_t n{}, offset{};
            values(n, offset);
            check(p.count != 0u && n != 0u && n <= std::numeric_limits<size_t>::max(),
                  "Invalid archived geometry page");
            p.mapped_bytes = range(offset, size_t(n));
            p.mapped_size = size_t(n);
        }
        void cells(std::map<std::array<int64_t,3>, uint> &cells) {
            const auto n = count(sizeof(std::array<int64_t,3>) + sizeof(uint));
            for (size_t i = 0; i < n; ++i) {
                std::array<int64_t,3> key{};
                uint id{};
                values(key, id);
                check(cells.emplace(key, id).second, "Duplicate archive cell");
            }
        }
    };

    template<class A> void asset(A &a, Asset &v) {
        a.vec(v.groups);
        auto nested = [](auto &ar, auto &x) { ar.vec(x); };
        a.seq(v.group_levels, nested);
        a.seq(v.root_group_levels, nested);
        a.seq(v.parents, nested);
        a.vec(v.clusters);
        a.vec(v.nodes);
        a.values(v.levels, v.page_base, v.material, v.double_sided, v.voxel_proxy,
                 v.color, v.bounds_min, v.bounds_max, v.bounds_center, v.bounds_extent,
                 v.root_has_normals, v.root_has_uvs, v.root_error);
        // Root triangle soup is build-only: proxies are already compiled.
#if NANITE_DEBUG_TIMING
        a.vec(v.benchmark_positions);
        a.vec(v.benchmark_indices);
#endif
    }
    template<class A> void assembly(A &a, Assembly &v) {
        a.vec(v.parts); a.vec(v.proxy_parts);
        a.values(v.bounds_center, v.bounds_extent, v.group_state_count,
                 v.proxy_group_state_count, v.root_work_count, v.proxy_root_work_count,
                 v.proxy_source_error, v.proxy_only);
    }
    template<class A> void chunk(A &a, Chunk &v) {
        a.placements(v.instances, v.mapped_instances);
        a.placements(v.assemblies, v.mapped_assemblies);
        a.placements(v.archive_candidate_bounds, v.mapped_candidate_bounds);
        a.placements(v.archive_candidate_costs, v.mapped_candidate_costs);
        a.scalar(v.archive_aggregate_bounds);
        a.vec(v.world_children);
        a.placements(v.archive_root_meshes, v.mapped_root_meshes);
        a.values(v.aggregate_instance, v.aggregate_assembly, v.aggregate_error,
                 v.aggregate_proxy_bytes, v.output_part_bound, v.group_state_bound,
                 v.root_work_bound, v.aggregate_output_part_bound,
                 v.aggregate_group_state_bound, v.aggregate_root_work_bound,
                 v.lo, v.hi, v.has_bounds);
    }
    inline void prepare_region_metadata(Scene &s, Chunk &chunk) {
        build_candidate_block_bounds(s, chunk,
            chunk.archive_candidate_bounds, chunk.archive_aggregate_bounds);
        chunk.archive_candidate_costs.resize(chunk.archive_candidate_bounds.size());
        for (size_t block = 0; block < chunk.archive_candidate_costs.size(); ++block)
            chunk.archive_candidate_costs[block] = candidate_block_cost(s, chunk, block);
        // Deduplicate asset references, not authored instances. The
        // list is used only for coarse-to-fine residency transitions.
        if (chunk.world_children.empty() && !s.world_roots.empty()) {
            std::set<uint> meshes;
            for (const auto &instance : chunk.instances_view())
                meshes.insert(instance.mesh);
            std::set<uint> assemblies;
            for (const auto &instance : chunk.assemblies_view())
                assemblies.insert(instance.assembly);
            for (uint id : assemblies) {
                const auto &a = s.assemblies[id];
                for (const auto &part : a.parts) meshes.insert(part.mesh);
                for (const auto &part : a.proxy_parts) meshes.insert(part.mesh);
            }
            chunk.archive_root_meshes.assign(meshes.begin(), meshes.end());
        }

    }
    template<class A> void scene(A &a, Scene &s) {
        a.values(s.spatial_proxy_bytes, s.shared_assembly_part_count,
                 s.shared_instance_count, s.spatial_chunk_size,
                 s.lo, s.hi, s.source_triangles, s.stored_triangles);
        a.seq(s.assets, [](auto &ar, auto &v) { asset(ar, v); });
        a.seq(s.assemblies, [](auto &ar, auto &v) { assembly(ar, v); });
        a.seq(s.chunks, [&](auto &ar, auto &v) {
            if constexpr (std::is_same_v<A, Writer>) {
                // Bake one region at a time, then immediately release its
                // temporary block metadata rather than keeping all in RAM.
                prepare_region_metadata(s, v);
            }
            chunk(ar, v);
            if constexpr (std::is_same_v<A, Writer>) {
                std::vector<float4>().swap(v.archive_candidate_bounds);
                std::vector<CandidateCost>().swap(v.archive_candidate_costs);
                std::vector<uint>().swap(v.archive_root_meshes);
            }
        });
        a.vec(s.shared_mesh_usage);
        a.cells(s.spatial_chunks);
        a.vec(s.world_roots);
        a.vec(s.clusters); a.vec(s.cluster_info); a.vec(s.cluster_bounds);
        a.vec(s.cluster_cones); a.vec(s.groups); a.vec(s.group_bounds);
        a.vec(s.group_errors); a.vec(s.parents); a.vec(s.nodes); a.vec(s.node_bounds);
        a.seq(s.node_levels, [](auto &ar, auto &v) { ar.vec(v); });
        a.seq(s.group_levels, [](auto &ar, auto &v) { ar.vec(v); });
        a.vec(s.transforms); a.vec(s.transform_cone_valid); a.vec(s.colors);
#if NANITE_DEBUG_TIMING
        a.vec(s.benchmark_instances);
#endif
        // Payload bytes are the last section. Reader only advances over
        // these byte ranges; detail pages are faulted in by Residency.
        a.seq(s.pages, [](auto &ar, auto &v) { ar.page(v); });
    }

    inline void write(const std::string &path, nanite_scene &source, const std::function<void()> &checkpoint = {}) {
        check(source.prepared && source.sealed && !source.failed &&
              !source.data->archive_backing, "Archive requires a freshly compiled world");
        check(std::endian::native == std::endian::little, "Archive requires little endian");
        auto target = std::filesystem::path(path);
        auto temporary = target; temporary += ".tmp";
        auto metadata = target; metadata += ".index.tmp";
        try {
            Writer w(metadata, temporary, checkpoint);
            w.payload_scalar(magic); w.payload_scalar(version); w.payload_scalar(abi);
            w.payload_scalar(source.data->spatial_chunk_size);
            const auto offset_field = w.payload_offset();
            w.payload_scalar(uint64_t(0));
            scene(w, *source.data);
            w.out.flush(); check(bool(w.out), "Archive flush failed");
            w.out.close(); check(bool(w.out), "Archive close failed");
            const auto index_offset = w.payload_offset();
            std::ifstream index(metadata, std::ios::binary);
            check(bool(index), "Cannot reopen archive index");
            std::vector<char> transfer(1024u * 1024u);
            while (index) {
                if (checkpoint) checkpoint();
                index.read(transfer.data(), std::streamsize(transfer.size()));
                w.payload_bytes(transfer.data(), size_t(index.gcount()));
            }
            check(index.eof() && !index.bad(), "Archive index read failed");
            index.close();
            w.payload.seekp(std::streamoff(offset_field));
            w.payload_scalar(index_offset);
            w.payload.flush(); check(bool(w.payload), "Archive payload flush failed");
            w.payload.close(); check(bool(w.payload), "Archive payload close failed");
            std::filesystem::remove(metadata);
#ifdef _WIN32
            check(MoveFileExW(temporary.wstring().c_str(), target.wstring().c_str(),
                             MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) != 0,
                  "Cannot publish Nanite world archive");
#else
            std::filesystem::rename(temporary, target);
#endif
        } catch (...) {
            std::error_code ec; std::filesystem::remove(temporary, ec);
            std::filesystem::remove(metadata, ec);
            throw;
        }
    }

    inline bool current(const std::string &path, const std::string &source, float chunk_size) {
        namespace fs = std::filesystem;
        std::error_code ec;
        if (!fs::is_regular_file(path, ec)) return false;
        const auto archive_time = fs::last_write_time(path, ec);
        if (ec) return false;
        if (fs::is_regular_file(source, ec)) {
            const auto source_time = fs::last_write_time(source, ec);
            if (ec || source_time > archive_time) return false;
        }
        // Read only the header, never fault in world geometry to decide
        // whether cooking is necessary.
        std::ifstream in(path, std::ios::binary);
        uint64_t m{}; uint32_t v{};
        std::array<uint32_t, abi.size()> stamp{};
        float size{};
        in.read(reinterpret_cast<char *>(&m), sizeof(m));
        in.read(reinterpret_cast<char *>(&v), sizeof(v));
        in.read(reinterpret_cast<char *>(stamp.data()), sizeof(stamp));
        in.read(reinterpret_cast<char *>(&size), sizeof(size));
        return bool(in) && m == magic && v == version && stamp == abi && size == chunk_size;
    }

    inline std::shared_ptr<nanite_scene> read(const std::string &path) {
        check(std::endian::native == std::endian::little, "Archive requires little endian");
        auto mapping = map(path);
        Reader r{mapping.data, mapping.size};
        uint64_t m{}; uint32_t v{};
        std::array<uint32_t, abi.size()> stamp{};
        r.values(m, v, stamp);
        check(m == magic && v == version && stamp == abi,
              "Incompatible Nanite world archive; rebuild it with this executable");
        float chunk_size{};
        r.scalar(chunk_size);
        uint64_t index_offset{};
        r.scalar(index_offset);
        check(index_offset >= size_t(r.p - mapping.data) && index_offset < mapping.size,
              "Invalid archive index offset");
        r.p = mapping.data + size_t(index_offset);
        r.remaining = mapping.size - size_t(index_offset);
        r.payload_base = mapping.data;
        r.payload_limit = size_t(index_offset);
        auto result = std::shared_ptr<nanite_scene>(nanite_scene_create(), nanite_scene_destroy);
        check(bool(result), "Cannot allocate Nanite archive scene");
        result->data->archive_backing = mapping.owner;
        scene(r, *result->data);
        check(r.remaining == 0u, "Unexpected bytes in Nanite world archive");
        const auto &s = *result->data;
        check(!s.pages.empty() && !s.chunks.empty() &&
              s.shared_mesh_usage.size() == s.assets.size() &&
              std::isfinite(s.spatial_chunk_size) && s.spatial_chunk_size > 0.f &&
              chunk_size == s.spatial_chunk_size,
              "Invalid Nanite world archive metadata");
        for (const auto &[cell, id] : s.spatial_chunks) {
            (void)cell; check(id < s.chunks.size(), "Invalid archive cell index");
        }
        // Parents are emitted after children. Enforce an acyclic forest
        // and exactly one incoming edge for every non-root chunk.
        if (!s.world_roots.empty()) {
            std::vector<uint8_t> incoming(s.chunks.size(), 0u);
            for (size_t id = 0; id < s.chunks.size(); ++id) {
                for (uint child : s.chunks[id].world_children) {
                    check(child < id && !incoming[child], "Invalid HLOD child index");
                    incoming[child] = 1u;
                }
            }
            for (uint root : s.world_roots) {
                check(root < s.chunks.size() && !incoming[root], "Invalid HLOD root index");
                incoming[root] = 1u;
            }
            for (auto v : incoming) check(v == 1u, "Unreachable HLOD region");
        }
        for (const auto &chunk : s.chunks)
            for (uint mesh : chunk.root_meshes_view())
                check(mesh < s.assets.size(), "Invalid region root asset ID");
        size_t pinned_bytes = 0u;
        for (const auto &page : s.pages) if (page.world_pinned) {
            check(page.pinned && page.count <= (8u*1024u*1024u - pinned_bytes) /
                (WORDS_PER_CLUSTER * sizeof(uint4)), "Invalid world root page budget");
            pinned_bytes += size_t(page.count) * WORDS_PER_CLUSTER * sizeof(uint4);
        }
        for (const auto &asset : s.assets)
            check(asset.page_base <= s.pages.size() &&
                  asset.groups.size() <= s.pages.size() - asset.page_base,
                  "Invalid archive page range");
        result->prepared = result->sealed = true;
        return result;
    }
}
