#pragma once
// Out-of-core placement/geometry staging for the offline world cooker.
// Keep bounded batches of transforms and compressed pages on disk.
// Included after world_archive.h and NANITE_IMPLEMENTATION.
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <vector>

namespace world_spool {
using namespace nanite_detail;
namespace fs = std::filesystem;

struct Scratch {
    fs::path directory;
    explicit Scratch(const fs::path &destination) {
        auto parent = destination.parent_path();
        if (parent.empty()) parent = ".";
        fs::create_directories(parent);
        const auto nonce = std::chrono::steady_clock::now().time_since_epoch().count();
        for (unsigned attempt = 0; attempt < 64; ++attempt) {
            directory = parent / (".nanite-cook-" + std::to_string(nonce) + "-" + std::to_string(attempt));
            std::error_code ec;
            if (fs::create_directory(directory, ec)) return;
        }
        throw std::runtime_error("Cannot create world cooker scratch directory");
    }
    ~Scratch() { std::error_code ec; fs::remove_all(directory, ec); }
};

struct Backing {
    // Mappings must be destroyed before removing their backing directory.
    std::shared_ptr<Scratch> scratch;
    world_archive::Mapping placements;
    world_archive::Mapping pages;
};

template<class T> class PlacementRuns {
    struct Record { uint chunk; uint morton_bin; T value; };
    struct Run { uint64_t offset; uint count; uint morton_bin; };
    static constexpr size_t batch_records = 16384u;
    fs::path path;
    std::fstream file;
    world_archive::Mapping mapping;
    std::vector<Record> pending;
    std::vector<std::vector<Run>> runs;
    std::vector<T> transfer;
    uint64_t written = 0;
public:
    explicit PlacementRuns(const fs::path &path)
        : path(path), file(path, std::ios::binary | std::ios::in | std::ios::out | std::ios::trunc) {
        world_archive::check(bool(file), "Cannot create placement spool");
        pending.reserve(batch_records);
        transfer.reserve(batch_records);
    }
    void append(uint chunk, const T &value, uint morton_bin = 0u) {
        pending.push_back({chunk, morton_bin, value});
        if (pending.size() == batch_records) flush();
    }
    void flush() {
        if (pending.empty()) return;
        std::sort(pending.begin(), pending.end(), [](const Record &a, const Record &b) {
            return a.chunk == b.chunk ? a.morton_bin < b.morton_bin : a.chunk < b.chunk;
        });
        for (size_t first = 0; first < pending.size();) {
            size_t end = first + 1;
            const uint chunk = pending[first].chunk;
            const uint bin = pending[first].morton_bin;
            while (end < pending.size() && pending[end].chunk == chunk &&
                   pending[end].morton_bin == bin) ++end;
            if (runs.size() <= chunk) runs.resize(size_t(chunk) + 1u);
            transfer.clear();
            for (size_t i = first; i < end; ++i) transfer.push_back(pending[i].value);
            const auto bytes = transfer.size() * sizeof(T);
            file.write(reinterpret_cast<const char *>(transfer.data()), std::streamsize(bytes));
            world_archive::check(bool(file), "Placement spool write failed");
            runs[chunk].push_back({written, narrow(transfer.size()), bin});
            written += bytes;
            first = end;
        }
        pending.clear();
    }
    void finish() {
        flush();
        file.flush();
        world_archive::check(bool(file), "Placement spool flush failed");
        file.close();
        world_archive::check(bool(file), "Placement spool close failed");
        if (written) mapping = world_archive::map(path.string());
        for (auto &cell : runs)
            std::stable_sort(cell.begin(), cell.end(), [](const Run &a, const Run &b) {
                return a.morton_bin < b.morton_bin;
            });
    }
    size_t count(uint chunk) const {
        size_t n = 0;
        if (chunk < runs.size()) for (const auto &run : runs[chunk]) n += run.count;
        return n;
    }
    template<class Consume> void visit(uint chunk, Consume consume) {
        if (chunk >= runs.size()) return;
        for (const auto &run : runs[chunk]) {
            world_archive::check(mapping.data && run.offset <= mapping.size &&
                size_t(run.count) <= (mapping.size - size_t(run.offset)) / sizeof(T) &&
                run.offset % alignof(T) == 0u, "Invalid placement spool range");
            consume(std::span<const T>{
                reinterpret_cast<const T *>(mapping.data + run.offset), run.count});
        }
    }
};

class Cook {
    std::shared_ptr<Scratch> scratch;
    PlacementRuns<ChunkInstance> meshes;
    PlacementRuns<AssemblyInstance> assemblies;
    std::ofstream page_file;
    std::vector<uint64_t> page_offsets;
    std::vector<size_t> page_sizes;
    uint64_t page_bytes = 0;
    struct Slice { uint64_t offset{}; size_t count{}; };
    template<class T> static Slice emit(std::ofstream &out, uint64_t &offset,
                                        PlacementRuns<T> &runs, uint chunk) {
        const size_t count = runs.count(chunk);
        if (!count) return {};
        const size_t padding = (alignof(T) - offset % alignof(T)) % alignof(T);
        const std::array<char, 64> zeros{};
        static_assert(alignof(T) <= 64u);
        out.write(zeros.data(), std::streamsize(padding));
        offset += padding;
        Slice slice{offset, count};
        runs.visit(chunk, [&](std::span<const T> data) {
            out.write(reinterpret_cast<const char *>(data.data()), std::streamsize(data.size_bytes()));
            offset += data.size_bytes();
        });
        world_archive::check(bool(out), "Placement pack write failed");
        return slice;
    }
public:
    explicit Cook(const fs::path &destination)
        : scratch(std::make_shared<Scratch>(destination)),
          meshes(scratch->directory / "mesh.runs"),
          assemblies(scratch->directory / "assembly.runs"),
          page_file(scratch->directory / "pages.pack", std::ios::binary | std::ios::trunc) {
        world_archive::check(bool(page_file), "Cannot create geometry spool");
    }
    void bind(Scene &scene) {
        scene.spool_instance = [this](uint id, const ChunkInstance &v) { meshes.append(id, v); };
        scene.spool_assembly = [this, &scene](uint id, const AssemblyInstance &v) {
            // 6 high Morton bits group spatial neighbors across import
            // batches without sorting a multi-million-instance cell in RAM.
            const uint bin = assembly_instance_morton_key(v, scene.spatial_chunk_size) >> 24u;
            assemblies.append(id, v, bin);
        };
    }
    void drain_pages(Scene &scene) {
        while (page_offsets.size() < scene.pages.size()) {
            auto &page = scene.pages[page_offsets.size()];
            world_archive::check(!page.mapped_bytes && !page.compressed.empty(), "Invalid cooked page");
            page_offsets.push_back(page_bytes);
            page_sizes.push_back(page.compressed.size());
            page_file.write(reinterpret_cast<const char *>(page.compressed.data()),
                            std::streamsize(page.compressed.size()));
            world_archive::check(bool(page_file), "Geometry spool write failed");
            page_bytes += page.compressed.size();
            std::vector<unsigned char>().swap(page.compressed);
        }
    }
    void finish(Scene &scene, const std::function<void()> &checkpoint) {
        drain_pages(scene);
        page_file.close();
        world_archive::check(bool(page_file), "Geometry spool close failed");
        meshes.finish(); assemblies.finish();
        const auto path = scratch->directory / "placements.pack";
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        world_archive::check(bool(out), "Cannot create placement pack");
        struct CellSlices { Slice mesh, assembly; };
        std::vector<CellSlices> slices(scene.chunks.size());
        uint64_t offset = 0;
        for (uint id = 0; id < scene.chunks.size(); ++id) {
            if (checkpoint && (id & 255u) == 0u) checkpoint();
            auto &s = slices[id];
            s.mesh = emit(out, offset, meshes, id);
            s.assembly = emit(out, offset, assemblies, id);
        }
        out.close();
        world_archive::check(bool(out), "Placement pack close failed");
        auto backing = std::make_shared<Backing>();
        backing->scratch = scratch;
        if (offset) backing->placements = world_archive::map(path.string());
        if (page_bytes) backing->pages = world_archive::map((scratch->directory / "pages.pack").string());
        for (size_t i = 0; i < slices.size(); ++i) {
            auto &c = scene.chunks[i];
            const auto &s = slices[i];
            if (s.mesh.count) c.mapped_instances = {
                reinterpret_cast<const ChunkInstance *>(backing->placements.data + s.mesh.offset), s.mesh.count};
            if (s.assembly.count) c.mapped_assemblies = {
                reinterpret_cast<const AssemblyInstance *>(backing->placements.data + s.assembly.offset), s.assembly.count};
        }
        for (size_t i = 0; i < page_offsets.size(); ++i) {
            scene.pages[i].mapped_bytes = backing->pages.data + page_offsets[i];
            scene.pages[i].mapped_size = page_sizes[i];
        }
        scene.cook_backing = std::move(backing);
        scene.spool_instance = {};
        scene.spool_assembly = {};
        std::fprintf(stderr, "[cook] spooled %.1f MiB placements and %.1f MiB compressed geometry\n",
            double(offset) / 1048576., double(page_bytes) / 1048576.);
    }
};
}
