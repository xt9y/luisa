#pragma once
// Reusable content-addressed mesh compilation products for the world cooker.
// A cache miss or corrupt entry is nonfatal. The world archive is still the
// authoritative runtime input. Only local trusted files may be loaded.
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <optional>

namespace world_mesh_cache {
using namespace nanite_detail;
namespace fs = std::filesystem;
inline constexpr uint64_t magic = 0x314853454d54494eull;
inline constexpr uint32_t version = 4u; // source, hierarchy and coverage bricks
struct Key {
    uint64_t a = 0xcbf29ce484222325ull;
    uint64_t b = 0x9e3779b97f4a7c15ull;
    void bytes(const void *src, size_t count) {
        const auto *p = static_cast<const unsigned char *>(src);
        for (size_t i = 0; i < count; ++i) {
            a = (a ^ p[i]) * 0x100000001b3ull;
            b = (b ^ (uint64_t(p[i]) + 0x517cc1b727220a95ull)) *
                0xc2b2ae3d27d4eb4full;
            b ^= b >> 29u;
        }
    }
    template<class T> void scalar(const T &v) { bytes(&v, sizeof(v)); }
    template<class T> void array(const T *p, size_t n) {
        scalar(n);
        const bool present = p != nullptr;
        scalar(present);
        if (present && n) {
            world_archive::check(n <= std::numeric_limits<size_t>::max() / sizeof(T),
                "Mesh cache input size overflow");
            bytes(p, n * sizeof(T));
        }
    }
    bool operator==(const Key &) const = default;
    std::string name() const {
        std::ostringstream s;
        s << std::hex << std::setfill('0') << std::setw(16) << a
          << std::setw(16) << b;
        return s.str() + ".mesh";
    }
};
inline Key key(const nanite_mesh &mesh) {
    Key k;
    k.scalar(version);
    k.scalar(world_archive::abi);
    const char *sloppy_value = std::getenv("NANITE_DEBUG_SLOPPY_FALLBACK");
    const bool sloppy = sloppy_value && std::strcmp(sloppy_value, "1") == 0;
    k.scalar(sloppy);
    k.scalar(mesh.double_sided);
    k.array(mesh.positions, mesh.vertex_count * 3u);
    k.array(mesh.normals, mesh.vertex_count * 3u);
    k.array(mesh.uvs, mesh.vertex_count * 2u);
    k.array(mesh.indices, mesh.index_count);
    return k;
}
struct Writer {
    std::ofstream out;
    explicit Writer(const fs::path &path)
        : out(path, std::ios::binary | std::ios::trunc) {
        world_archive::check(bool(out), "Cannot create mesh cache entry");
    }
    void bytes(const void *src, size_t n) {
        if (!n) return;
        world_archive::check(n <= size_t(std::numeric_limits<std::streamsize>::max()),
            "Mesh cache write too large");
        out.write(static_cast<const char *>(src), std::streamsize(n));
        world_archive::check(bool(out), "Mesh cache write failed");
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
        for (auto &item : v) f(*this, item);
    }
};
template<class A> void root_arrays(A &a, Asset &v) {
    a.vec(v.root_positions); a.vec(v.root_normals);
    a.vec(v.root_uvs); a.vec(v.root_indices);
}
struct Entry { Asset asset; std::vector<Page> pages; };
inline std::optional<Entry> read(const fs::path &path, const Key &expected) {
    try {
        if (!fs::is_regular_file(path)) return {};
        auto mapping = world_archive::map(path.string());
        world_archive::Reader r{mapping.data, mapping.size};
        uint64_t m{}; uint32_t v{}; Key k{};
        std::array<uint32_t, world_archive::abi.size()> stamp{};
        r.values(m, v, k, stamp);
        if (m != magic || v != version || !(k == expected) ||
            stamp != world_archive::abi) return {};
        Entry entry;
        world_archive::asset(r, entry.asset);
        root_arrays(r, entry.asset);
        uint64_t count{};
        r.scalar(count);
        world_archive::check(count == entry.asset.groups.size() &&
            count <= r.remaining / 16u, "Invalid mesh cache page count");
        entry.pages.resize(size_t(count));
        for (auto &p : entry.pages) {
            r.values(p.count, p.depth, p.pinned);
            const auto bytes = r.count(1u);
            world_archive::check(bytes && p.count, "Invalid cached page");
            const auto *src = r.take(bytes);
            p.compressed.assign(src, src + bytes);
        }
        world_archive::check(!r.remaining &&
            entry.asset.parents.size() == entry.asset.groups.size(),
            "Invalid cached hierarchy");
        for (const auto &c : entry.asset.clusters)
            world_archive::check(c.page < count, "Invalid cached cluster page");
        for (const auto &parents : entry.asset.parents)
            for (auto parent : parents)
                world_archive::check(parent < count, "Invalid cached hierarchy edge");
        for (const auto &roots : entry.asset.root_group_levels)
            for (auto root : roots)
                world_archive::check(root < count, "Invalid cached root");
        return entry;
    } catch (const std::bad_alloc &) { throw; }
      catch (const std::exception &) { return {}; }
}
inline void write(const fs::path &path, const Key &k, Scene &scene, uint mesh) {
    const auto suffix = std::chrono::steady_clock::now().time_since_epoch().count();
    auto temp = path;
    temp += ".tmp-" + std::to_string(suffix);
    try {
        Writer w(temp);
        w.scalar(magic); w.scalar(version); w.scalar(k); w.scalar(world_archive::abi);
        auto &a = scene.assets.at(mesh);
        world_archive::asset(w, a);
        root_arrays(w, a);
        w.scalar(uint64_t(a.groups.size()));
        for (size_t i = 0; i < a.groups.size(); ++i) {
            auto &p = scene.pages.at(size_t(a.page_base) + i);
            w.values(p.count, p.depth, p.pinned);
            w.scalar(uint64_t(p.bytes_size()));
            w.bytes(p.bytes_data(), p.bytes_size());
        }
        w.out.flush(); world_archive::check(bool(w.out), "Mesh cache flush failed");
        w.out.close(); world_archive::check(bool(w.out), "Mesh cache close failed");
        std::error_code ec;
        fs::rename(temp, path, ec);
        if (ec) fs::remove(temp, ec);
    } catch (...) {
        std::error_code ec;
        fs::remove(temp, ec);
        throw;
    }
}
class Cache {
    fs::path directory;
    bool enabled{};
    bool warned{};
    size_t hits{}, misses{};
public:
    explicit Cache(const std::string &world) : directory(world + ".assets") {
        std::error_code ec;
        fs::create_directories(directory, ec);
        enabled = !ec && !env_enabled("NANITE_DISABLE_ASSET_CACHE");
#if NANITE_DEBUG_TIMING
        if (indexed_benchmark_requested()) enabled = false;
#endif
    }
    uint compile(nanite_scene *target, const nanite_mesh &mesh) {
        if (!enabled) return nanite_add_mesh(target, &mesh);
        const auto hash = key(mesh);
        const auto path = directory / hash.name();
        auto cached = read(path, hash);
        if (cached) {
            auto &s = *target->data;
            auto &a = cached->asset;
            const uint id = narrow(s.assets.size());
            a.page_base = narrow(s.pages.size());
            a.material = mesh.material_id;
            a.color = f4(mesh.base_color[0], mesh.base_color[1],
                        mesh.base_color[2], mesh.base_color[3]);
            narrow(s.pages.size() + cached->pages.size());
            s.source_triangles += (mesh.indices ? mesh.index_count : mesh.vertex_count) / 3u;
            for (const auto &c : a.clusters) s.stored_triangles += c.triangles;
            s.pages.insert(s.pages.end(), std::make_move_iterator(cached->pages.begin()),
                std::make_move_iterator(cached->pages.end()));
            s.assets.push_back(std::move(a));
            s.shared_mesh_usage.push_back(0u);
            ++hits;
            return id;
        }
        ++misses;
        const uint id = nanite_add_mesh(target, &mesh);
        if (id != INVALID) {
            try { write(path, hash, *target->data, id); }
            catch (const std::exception &e) {
                if (!warned) std::fprintf(stderr, "[cook] asset cache unavailable: %s\n", e.what());
                warned = true;
            }
        }
        return id;
    }
    ~Cache() {
        if (enabled) std::fprintf(stderr, "[cook] mesh cache: %zu reused, %zu compiled\n", hits, misses);
    }
};
}
