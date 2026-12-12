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
#include <mutex>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <vector>
#include "world-active-placements.h"
#include "world-cell-hierarchy.h"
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
    inline constexpr uint32_t version = 12u; // source, hierarchy and coverage bricks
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
                 v.root_has_normals, v.root_has_uvs, v.root_error,v.basic_voxel_first,v.basic_voxel_error);
        a.vec(v.basic_voxels);
        // Root triangle soup is build-only: proxies are already compiled.
#if NANITE_DEBUG_TIMING
        a.vec(v.benchmark_positions);
        a.vec(v.benchmark_indices);
#endif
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

    // Basic archive: only two sorted, memory-mapped directories are opened
    // at startup. No whole-world mesh, page, or placement metadata is
    // deserialized. Selected cell records reference source-only mesh pages.
    struct BasicPageRecord {
        uint64_t offset{}, size{};
        uint32_t count{};
    };
    struct BasicCutRecord {
        uint64_t offset{},count{};
        float error{};
        uint32_t kind{};
    };
    struct BasicAssetRecord {
        uint64_t cluster_offset{}, cluster_count{}, page_offset{}, page_count{},cut_offset{},cut_count{},voxel_offset{},voxel_count{};
        uint32_t material{};
        std::array<float,4> color{};
    };
    struct BasicCellRecord {
        std::array<int64_t,3> cell{};
        uint64_t offset{}, count{};
    };
    struct BasicIndex {
        uint64_t asset_offset{}, asset_count{}, cell_offset{}, cell_count{};
    };
    template<class T> uint64_t basic_write_span(Writer &w, std::span<const T> items) {
        static_assert(std::is_trivially_copyable_v<T>);
        const auto offset=w.payload_offset();
        const size_t padding=(alignof(T)-offset%alignof(T))%alignof(T);
        const std::array<unsigned char,64> zeros{};
        static_assert(alignof(T)<=64u);
        w.payload_bytes(zeros.data(),padding);
        const auto result=w.payload_offset();
        w.payload_bytes(items.data(),items.size_bytes());
        return result;
    }
    inline void write_basic(const std::string &path,nanite_scene &source,
                            const std::function<void()> &checkpoint={}) {
        check(source.prepared && source.sealed && !source.failed &&
              !source.data->archive_backing,"Basic archive requires a cooked source");
        check(std::endian::native==std::endian::little,"Archive requires little endian");
        const auto &s=*source.data;
        auto target=std::filesystem::path(path);
        auto temporary=target;temporary+=".tmp";
        auto scratch=target;scratch+=".index.tmp";
        try {
            Writer w(scratch,temporary,checkpoint);
            w.payload_scalar(magic);w.payload_scalar(version);w.payload_scalar(abi);
            w.payload_scalar(s.spatial_chunk_size);
            const auto offset_field=w.payload_offset();
            w.payload_scalar(uint64_t(0));
            std::vector<BasicAssetRecord> assets(s.assets.size());
            for(size_t id=0;id<s.assets.size();++id) {
                if(checkpoint)checkpoint();
                if(!s.shared_mesh_usage[id])continue;
                const auto &a=s.assets[id];
                auto &record=assets[id];
                check(a.levels>=1u && !a.voxel_proxy,"Invalid source hierarchy");
                // Complete cuts through the meshoptimizer DAG. All parents
                // of a refined group are above it in depth, so a uniform
                // depth cut preserves shared group boundaries.
                std::vector<BasicCutRecord> cuts;
                uint64_t previous_triangles=std::numeric_limits<uint64_t>::max();
                float previous_error=0.f;
                for(uint depth=0u;depth<a.levels;++depth) {
                    if(checkpoint)checkpoint();
                    auto active=[&](uint g){return a.parents[g].empty()||uint(a.groups[g].depth)>=depth;};
                    std::vector<uint> selected;
                    uint64_t triangles=0u;
                    float error=0.f;
                    for(uint id=0u;id<a.clusters.size()&&id<a.basic_voxel_first;++id) {
                        const auto &c=a.clusters[id];
                        if(!active(c.page)||(c.refined!=INVALID&&active(c.refined)))continue;
                        selected.push_back(id);triangles+=c.triangles;
                        // The cluster's local error is not monotonic through the DAG.
                        // The refined group's simplified error is the error of this replacement.
                        if(c.refined!=INVALID)error=std::max(error,a.groups.at(c.refined).simplified.error);
                    }
                    check(!selected.empty(),"Empty hierarchy cut");
                    if(depth==0u) {
                        for(uint id:selected)check(a.clusters[id].refined==INVALID,"Source cut is not exact");
                        error=0.f;
                    } else if(!std::isfinite(error)||error<0.f||triangles>=previous_triangles)continue;
                    error=std::max(error,previous_error);
                    cuts.push_back({basic_write_span(w,std::span<const uint>{selected}),selected.size(),error});
                    previous_triangles=triangles;previous_error=error;
                }
                if(!a.basic_voxels.empty()){
                    std::vector<uint> selected;uint64_t triangles=0u;
                    for(uint id=a.basic_voxel_first;id<a.clusters.size();++id){selected.push_back(id);triangles+=a.clusters[id].triangles;}
                    if(!selected.empty()&&triangles<previous_triangles)
                        cuts.push_back({basic_write_span(w,std::span<const uint>{selected}),selected.size(),std::max(previous_error,a.basic_voxel_error),1u});
                }
                record.voxel_offset=basic_write_span(w,std::span<const BasicVoxelBrick>{a.basic_voxels});
                record.voxel_count=a.basic_voxels.size();
                record.cut_offset=basic_write_span(w,std::span<const BasicCutRecord>{cuts});
                record.cut_count=cuts.size();
                record.cluster_offset=basic_write_span(w,std::span<const Cluster>{a.clusters});
                record.cluster_count=a.clusters.size();
                record.material=a.material;
                record.color={a.color.x,a.color.y,a.color.z,a.color.w};
                std::vector<BasicPageRecord> pages;
                pages.reserve(a.groups.size());
                for(size_t i=0;i<a.groups.size();++i) {
                    const auto &p=s.pages.at(a.page_base+i);
                    check(p.count&&p.bytes_size(),"Invalid hierarchy page");
                    pages.push_back({w.payload_offset(),p.bytes_size(),p.count});
                    w.payload_bytes(p.bytes_data(),p.bytes_size());
                }
                record.page_offset=basic_write_span(w,std::span<const BasicPageRecord>{pages});
                record.page_count=pages.size();
            }
            std::vector<BasicCellRecord> cells;
            cells.reserve(s.spatial_chunks.size());
            for(const auto &[cell,id]:s.spatial_chunks) {
                if(checkpoint)checkpoint();
                const auto &c=s.chunks.at(id);
                check(c.assemblies_view().empty()&&c.world_children.empty()&&
                      c.aggregate_assembly==INVALID,"Unexpected aggregate in basic archive");
                const auto placements=c.instances_view();
                if(placements.empty())continue;
                cells.push_back({cell,basic_write_span(w,placements),placements.size()});
            }
            BasicIndex index;
            index.asset_offset=basic_write_span(w,std::span<const BasicAssetRecord>{assets});
            index.asset_count=assets.size();
            index.cell_offset=basic_write_span(w,std::span<const BasicCellRecord>{cells});
            index.cell_count=cells.size();
            const auto index_offset=w.payload_offset();
            w.payload_scalar(index);
            w.payload.seekp(std::streamoff(offset_field));
            w.payload_scalar(index_offset);
            w.payload.flush();check(bool(w.payload),"Basic archive flush failed");
            w.payload.close();check(bool(w.payload),"Basic archive close failed");
            w.out.close();
            std::filesystem::remove(scratch);
#ifdef _WIN32
            check(MoveFileExW(temporary.wstring().c_str(),target.wstring().c_str(),
                             MOVEFILE_REPLACE_EXISTING|MOVEFILE_WRITE_THROUGH)!=0,
                  "Cannot publish basic archive");
#else
            std::filesystem::rename(temporary,target);
#endif
            std::fprintf(stderr,"[chunks] wrote %zu occupied 3D cells, source-only geometry\n",cells.size());
        } catch(...) {
            std::error_code ec;
            std::filesystem::remove(temporary,ec);std::filesystem::remove(scratch,ec);
            throw;
        }
    }

    struct BasicArchive {
        Mapping mapping;
        uint64_t identity{};
        size_t payload_limit{};
        float chunk_size{};
        std::span<const BasicAssetRecord> assets;
        std::span<const BasicCellRecord> cells;
        struct Prototype {
            std::span<const Cluster> clusters;
            std::span<const BasicCutRecord> cuts;
            std::span<const BasicVoxelBrick> voxels;
            std::span<const BasicPageRecord> pages;
            std::array<double,3> lo{},hi{};
            uint64_t geometry_hash{};
        };
        // Immutable archive metadata is independent of the extracted scene.
        // Bounded cache: retain no decoded geometry, placement arrays or GPU
        // resources here. Cache lifetime is the lifetime of the mapping.
        static constexpr size_t prototype_cache_limit=16384u;
        mutable std::mutex prototype_mutex;
        mutable std::map<uint,Prototype> prototype_cache;
        mutable size_t prototype_hits{},prototype_misses{};
        mutable std::mutex placement_mutex;
        mutable ActivePlacements<ChunkInstance,std::array<int64_t,3>> placement_index;
        mutable size_t placement_rejected_cells{};
        using Hierarchy=CellHierarchy<BasicCellRecord,std::array<int64_t,3>>;
        mutable std::mutex hierarchy_mutex;
        mutable std::shared_ptr<const Hierarchy> hierarchy_cache;
        std::shared_ptr<const Hierarchy> hierarchy(const std::function<void()> &checkpoint) const {
            std::lock_guard lock(hierarchy_mutex);
            if(!hierarchy_cache) {
                auto built=std::make_shared<Hierarchy>();
                built->build(cells,[&]{if(checkpoint)checkpoint();});
                hierarchy_cache=built;
                std::fprintf(stderr,"[chunks] persistent occupied-cell hierarchy: %zu records, %zu nodes, %.2f MiB\n",
                    cells.size(),built->nodes.size(),double(built->nodes.capacity()*sizeof(Hierarchy::Node))/1048576.);
            }
            return hierarchy_cache;
        }
        template<class T> std::span<const T> span(uint64_t offset,uint64_t count) const {
            check(offset<=payload_limit && offset%alignof(T)==0u &&
                  count<=(payload_limit-size_t(offset))/sizeof(T),
                  "Invalid basic archive record range");
            return {reinterpret_cast<const T *>(mapping.data+size_t(offset)),size_t(count)};
        }
        const unsigned char *bytes(uint64_t offset,uint64_t count) const {
            check(offset<=payload_limit&&count<=payload_limit-size_t(offset),
                  "Invalid basic page range");
            return mapping.data+size_t(offset);
        }
        Prototype prototype(uint id,const std::function<void()> &checkpoint={}) const {
            {
                std::lock_guard lock(prototype_mutex);
                if(auto it=prototype_cache.find(id);it!=prototype_cache.end()) {
                    ++prototype_hits;
                    return it->second;
                }
            }
            check(id<assets.size(),"Invalid basic mesh ID");
            const auto &a=assets[id];
            Prototype p;
            p.clusters=span<Cluster>(a.cluster_offset,a.cluster_count);
            p.cuts=span<BasicCutRecord>(a.cut_offset,a.cut_count);
            p.voxels=span<BasicVoxelBrick>(a.voxel_offset,a.voxel_count);
            p.pages=span<BasicPageRecord>(a.page_offset,a.page_count);
            check(!p.clusters.empty()&&!p.pages.empty()&&!p.cuts.empty(),"Missing hierarchy data");
            p.lo.fill(std::numeric_limits<double>::infinity());
            p.hi.fill(-std::numeric_limits<double>::infinity());
            size_t visited=0u;
            for(const auto &c:p.clusters) {
                if(checkpoint&&(visited++&4095u)==0u)checkpoint();
                check(std::isfinite(c.bounds.radius)&&c.bounds.radius>=0.f,"Invalid prototype bounds");
                for(unsigned k=0;k<3;++k) {
                    check(std::isfinite(c.bounds.center[k]),"Invalid prototype center");
                    p.lo[k]=std::min(p.lo[k],double(c.bounds.center[k])-c.bounds.radius);
                    p.hi[k]=std::max(p.hi[k],double(c.bounds.center[k])+c.bounds.radius);
                }
            }
            uint64_t hash=14695981039346656037ull;
            auto mix=[&](uint64_t v){hash=(hash^v)*1099511628211ull;};
            mix(p.clusters.size());mix(p.pages.size());
            visited=0u;
            for(const auto &page:p.pages) {
                if(checkpoint&&(visited++&255u)==0u)checkpoint();
                check(page.count>0u&&page.size>0u,"Invalid basic page");
                const auto *data=bytes(page.offset,page.size);
                mix(page.count);mix(page.size);
                const auto n=std::min<uint64_t>(page.size,64u);
                for(uint64_t j=0;j<n;++j){mix(data[j]);mix(data[page.size-1u-j]);}
            }
            p.geometry_hash=hash;
            std::lock_guard lock(prototype_mutex);
            ++prototype_misses;
            // Do not grow with the full world. Once the cap is reached,
            // uncached prototypes remain accessible directly from disk.
            if(prototype_cache.size()<prototype_cache_limit)
                prototype_cache.try_emplace(id,p);
            return p;
        }
    };
    inline std::shared_ptr<const BasicArchive> open_basic(const std::string &path) {
        auto result=std::make_shared<BasicArchive>();
        static std::atomic<uint64_t> next_identity{1u};
        result->identity=next_identity.fetch_add(1u,std::memory_order_relaxed);
        check(result->identity!=0u,"Archive identity exhausted");
        result->mapping=map(path);
        Reader r{result->mapping.data,result->mapping.size};
        uint64_t m{},index_offset{};uint32_t v{};
        std::array<uint32_t,abi.size()> stamp{};
        r.values(m,v,stamp,result->chunk_size,index_offset);
        check(m==magic&&v==version&&stamp==abi&&std::isfinite(result->chunk_size)&&
              result->chunk_size>0.f,"Incompatible basic chunk archive");
        check(index_offset<=result->mapping.size&&
              result->mapping.size-size_t(index_offset)==sizeof(BasicIndex),"Invalid basic archive index");
        result->payload_limit=size_t(index_offset);
        BasicIndex index{};
        std::memcpy(&index,result->mapping.data+index_offset,sizeof(index));
        result->assets=result->span<BasicAssetRecord>(index.asset_offset,index.asset_count);
        result->cells=result->span<BasicCellRecord>(index.cell_offset,index.cell_count);
        return result;
    }
    struct BasicSnapshot {
        std::shared_ptr<nanite_scene> scene;
        size_t placements{},cells{};
    };
    using BasicCell=std::array<int64_t,3>;
    using BasicAxes=std::array<uint32_t,3>;
    inline bool stream_cell_intersects(BasicCell cell,BasicCell center,uint32_t radius,BasicAxes axes={}) {
        // Legacy CLI sphere requests retain their original semantics.
        if(!axes[0]||!axes[1]||!axes[2]) {
            const double x=double(cell[0])-center[0],y=double(cell[1])-center[1],z=double(cell[2])-center[2];
            return x*x+y*y+z*z<=double(radius)*radius;
        }
        // Minimum distance between the candidate cell AABB and the player
        // cell AABB. Covers the continuous camera position throughout its
        // current cell, including the one-chunk streaming halo.
        double q=0.;
        for(unsigned k=0;k<3;++k) {
            const double d=std::max(0.,std::abs(double(cell[k])-center[k])-1.)/axes[k];
            q+=d*d;
        }
        return q<=1.+1.e-12;
    }
    struct BasicHlodPlacementKey {
        uint32_t mesh{};
        std::array<uint32_t,12> transform{};
        bool operator<(const BasicHlodPlacementKey &b) const noexcept {
            return mesh==b.mesh?transform<b.transform:mesh<b.mesh;
        }
    };
    static_assert(std::is_trivially_copyable_v<BasicHlodPlacementKey>);
    inline BasicHlodPlacementKey basic_hlod_key(const ChunkInstance &p) {
        BasicHlodPlacementKey result{p.mesh,{}};
        for(unsigned i=0u;i<12u;++i)result.transform[i]=std::bit_cast<uint32_t>(p.transform[i]);
        return result;
    }
    struct BasicSelection {
        std::shared_ptr<const BasicArchive> archive;
        std::set<BasicCell> cells; // authoritative cache entries for this batch
        bool complete_world=false; // sparse directory: absent cells are empty
        bool hlod_proxy=false;
        std::shared_ptr<const std::set<BasicHlodPlacementKey>> suppressed;
    };
    // These identities belong to the immutable archive mapping, not to an
    // extracted snapshot. Page offsets are unique within that mapping.
    struct StablePageID {
        uint64_t archive{},offset{};
        bool operator==(const StablePageID &) const = default;
    };
    struct StablePlacementID {
        uint64_t archive{};
        uint32_t asset{};
        std::array<float,12> transform{};
        bool operator==(const StablePlacementID &) const = default;
    };
    struct CellDelta {
        std::vector<BasicCell> active,entering,leaving;
        size_t retained{};
    };
    inline CellDelta select_cells(const BasicArchive &archive,BasicCell center,
            uint32_t radius,BasicAxes axes,std::span<const BasicCell> previous={},
            const std::function<void()> &checkpoint={}) {
        CellDelta result;
        const int64_t rx=axes[0]?int64_t(axes[0])+1:radius;
        const int64_t ry=axes[1]?int64_t(axes[1])+1:radius;
        const int64_t rz=axes[2]?int64_t(axes[2])+1:radius;
        // A cooked archive's hierarchy is immutable and shared across
        // regions. Skip its build on startup and cap the auxiliary memory.
        if(env_enabled("NANITE_BASIC_CELL_HIERARCHY")&&!previous.empty()&&
           archive.cells.size()>=4096u&&archive.cells.size()<=8u*1024u*1024u) {
            const auto index=archive.hierarchy(checkpoint);
            const bool ellipsoid=axes[0]&&axes[1]&&axes[2];
            index->query(archive.cells,[&](const BasicCell &lo,const BasicCell &hi) {
                double q=0.;
                for(unsigned k=0;k<3u;++k) {
                    const double halo=ellipsoid?1.:0.;
                    const double d=std::max({0.,double(lo[k])-center[k]-halo,double(center[k])-hi[k]-halo});
                    if(ellipsoid)q+=(d/axes[k])*(d/axes[k]);
                    else q+=d*d;
                }
                return ellipsoid?q<=1.+1.e-12:q<=double(radius)*radius;
            },[&](const BasicCellRecord &record) {
                if(stream_cell_intersects(record.cell,center,radius,axes))
                    result.active.push_back(record.cell);
            },[&]{if(checkpoint)checkpoint();});
        } else {
        // Seek to each occupied X/Y row, skipping distant Z ranges. Do not
        // enumerate empty cells or scan the full X slab on thin ellipsoids.
        auto seek=[&](auto first,BasicCell key) {
            return std::lower_bound(first,archive.cells.end(),key,
                [](const BasicCellRecord &a,const BasicCell &b){return a.cell<b;});
        };
        auto it=seek(archive.cells.begin(),{center[0]-rx,center[1]-ry,center[2]-rz});
        while(it!=archive.cells.end()&&it->cell[0]<=center[0]+rx) {
            if(checkpoint)checkpoint();
            const auto c=it->cell;
            if(c[1]<center[1]-ry) {
                it=seek(it,{c[0],center[1]-ry,center[2]-rz});continue;
            }
            if(c[1]>center[1]+ry) {
                it=seek(it,{c[0]+1,center[1]-ry,center[2]-rz});continue;
            }
            if(c[2]<center[2]-rz) {
                it=seek(it,{c[0],c[1],center[2]-rz});continue;
            }
            if(c[2]>center[2]+rz) {
                it=seek(it,{c[0],c[1]+1,center[2]-rz});continue;
            }
            if(stream_cell_intersects(c,center,radius,axes))result.active.push_back(c);
            ++it;
        }
        }
        // Both inputs are sorted unique cell keys. A delta is independent
        // of any compact renderer-local instance or page numbering.
        std::set_difference(result.active.begin(),result.active.end(),previous.begin(),previous.end(),
            std::back_inserter(result.entering));
        std::set_difference(previous.begin(),previous.end(),result.active.begin(),result.active.end(),
            std::back_inserter(result.leaving));
        result.retained=result.active.size()-result.entering.size();
        return result;
    }
    inline BasicSnapshot extract_basic(const std::vector<BasicSelection> &selections,
            std::array<int64_t,3> center,uint32_t radius,float chunk_size,
            const nanite_config &config,const std::function<void()> &checkpoint={},BasicAxes axes={}) {
        auto result=std::shared_ptr<nanite_scene>(nanite_scene_create(),nanite_scene_destroy);
        check(bool(result),"Cannot allocate basic snapshot");
        auto &s=*result->data;
        s.basic_flat=true;
        s.basic_cell_center_radius={int32_t(center[0]),int32_t(center[1]),int32_t(center[2]),int32_t(radius)};
        // Hold mapping ownership, but do not enable archive streaming mode:
        // every referenced page belongs to this snapshot and is pinned.
        auto owners=std::make_shared<std::vector<std::shared_ptr<const BasicArchive>>>();
        s.cook_backing=owners;
        s.spatial_chunk_size=chunk_size;
        struct Mesh {
            uint page_base{};
            std::span<const Cluster> clusters;
            uint material{};
            std::array<float,4> color{};
            std::array<double,3> lo{},hi{};
            std::span<const BasicCutRecord> cuts;
            std::span<const BasicVoxelBrick> voxels;
        };
        uint64_t page_bytes=0u;
        const uint64_t byte_budget=uint64_t(config.page_pool_mib)*1024u*1024u;
        // A draw group references one prototype cluster range and many
        // transforms. The legacy visible-cluster limit does not apply.
        // Geometry pages may be shared by different materials, but a
        // prototype draw must keep its own material/colour identity.
        std::map<std::tuple<uint,uint,std::array<float,4>>,uint> draw_by_page;
        std::vector<std::pair<uint,Mesh>> dag_candidates;
        uint64_t expanded_clusters=0u;
        size_t placements=0u,cell_count=0u,duplicate_placements=0u;
        // Identical prototypes may appear in packs from different visits.
        // Match their actual compressed bytes (hash is only a lookup aid).
        struct Geometry {
            uint page_base{};
            size_t page_count{};
            std::span<const Cluster> clusters;
        };
        std::map<uint64_t,std::vector<Geometry>> geometry_cache;
        std::set<std::tuple<uint,std::array<float,12>,uint,std::array<float,4>>> placed;
        for(const auto &selection:selections) {
        const auto &archive=selection.archive;
        check(archive&&(selection.hlod_proxy||archive->chunk_size==chunk_size),"Invalid chunk cache size");
        if(selection.hlod_proxy) {
            const auto factor=int64_t(std::llround(archive->chunk_size/chunk_size));
            check(factor==2||factor==4||factor==8,"Invalid HLOD factor");
            for(const auto &cell:selection.cells)s.basic_hlod_cells.push_back({factor,cell[0],cell[1],cell[2]});
            s.basic_hlod_archives.push_back(archive->identity);
        }
        owners->push_back(archive);
        std::map<uint,Mesh> meshes;
        auto get_mesh=[&](uint id)->const Mesh& {
            auto found=meshes.find(id);
            if(found!=meshes.end())return found->second;
            check(id<archive->assets.size(),"Invalid basic mesh ID");
            const auto &a=archive->assets[id];
            const auto p=archive->prototype(id,checkpoint);
            Mesh mesh{narrow(s.pages.size()),p.clusters,a.material,a.color};
            mesh.cuts=p.cuts;
            mesh.voxels=p.voxels;
            mesh.lo=p.lo;mesh.hi=p.hi;
            const auto records=p.pages;
            auto &candidates=geometry_cache[p.geometry_hash];
            for(const auto &g:candidates) {
                if(g.page_count!=records.size()||g.clusters.size()!=mesh.clusters.size())continue;
                bool same=std::equal(g.clusters.begin(),g.clusters.end(),mesh.clusters.begin(),
                    [](const Cluster &x,const Cluster &y){
                        return x.page==y.page&&x.local==y.local&&x.triangles==y.triangles&&x.refined==y.refined&&x.bounds.error==y.bounds.error;
                    });
                for(size_t j=0;same&&j<records.size();++j) {
                    const auto &p=records[j];const auto &old=s.pages[g.page_base+j];
                    same=old.count==p.count&&old.bytes_size()==p.size&&
                         (old.bytes_data()==archive->bytes(p.offset,p.size)||
                          std::memcmp(old.bytes_data(),archive->bytes(p.offset,p.size),size_t(p.size))==0);
                }
                if(same) {
                    mesh.page_base=g.page_base;
                    return meshes.emplace(id,mesh).first->second;
                }
            }
            for(const auto &p:records) {
                page_bytes+=uint64_t(p.count)*WORDS_PER_CLUSTER*sizeof(uint4);
                Page page;
                page.count=p.count;page.pinned=true;
                page.mapped_bytes=archive->bytes(p.offset,p.size);
                page.mapped_size=size_t(p.size);
                page.archive_id=archive->identity;
                page.archive_offset=p.offset;
                s.pages.push_back(std::move(page));
            }
            candidates.push_back({mesh.page_base,records.size(),mesh.clusters});
            return meshes.emplace(id,mesh).first->second;
        };
        // Visit just the authoritative selected cells, not every occupied
        // cell in the X slab. Regional packs can contain empty cache keys.
        std::vector<BasicCell> full_selection;
        if(selection.complete_world)
            full_selection=select_cells(*archive,center,radius,axes,{},checkpoint).active;
        const bool incremental=!selection.hlod_proxy&&
            std::count_if(selections.begin(),selections.end(),[](const auto &v){return !v.hlod_proxy;})==1&&
            env_enabled("NANITE_BASIC_INCREMENTAL_PLACEMENTS");
        auto lookup=[&](const BasicCell &key)->std::span<const ChunkInstance> {
            const auto it=std::lower_bound(archive->cells.begin(),archive->cells.end(),key,
                [](const BasicCellRecord &record,const BasicCell &cell){return record.cell<cell;});
            if(it==archive->cells.end()||it->cell!=key)return {};
            return archive->span<ChunkInstance>(it->offset,it->count);
        };
        auto consume_placement=[&](const ChunkInstance &p) {
                if(selection.suppressed&&selection.suppressed->count(basic_hlod_key(p)))return;
                const auto &mesh=get_mesh(p.mesh);
                // One source placement can be indexed by several cells.
                // Submit it once; the immutable sphere clips its fragments.
                if(!placed.emplace(mesh.page_base,p.transform,mesh.material,mesh.color).second) {
                    ++duplicate_placements;return;
                }
                const uint instance_id=narrow(s.colors.size());
                s.colors.push_back(f4(mesh.color[0],mesh.color[1],mesh.color[2],mesh.color[3]));
                for(unsigned row=0;row<3;++row) {
                    const auto *v=p.transform.data()+row*4u;
                    s.transforms.push_back(f4(v[0],v[1],v[2],v[3]));
                }
                // Conservative affine-transformed AABB (including shear and
                // nonuniform scale); the containing sphere is valid for any mesh.
                std::array<double,3> mid{},extent{};
                for(unsigned k=0;k<3;++k) {
                    mid[k]=(mesh.lo[k]+mesh.hi[k])*.5;
                    extent[k]=(mesh.hi[k]-mesh.lo[k])*.5;
                }
                std::array<double,3> world{},half{};
                for(unsigned row=0;row<3;++row) {
                    world[row]=p.transform[row*4+3];
                    for(unsigned k=0;k<3;++k) {
                        world[row]+=double(p.transform[row*4+k])*mid[k];
                        half[row]+=std::abs(double(p.transform[row*4+k]))*extent[k];
                    }
                }
                const double pad=1.e-4+1.e-6*std::max({std::abs(world[0]),std::abs(world[1]),std::abs(world[2])});
                const float reach=float(std::sqrt(half[0]*half[0]+half[1]*half[1]+half[2]*half[2])+pad);
                s.basic_instance_bounds.push_back(f4(float(world[0]),float(world[1]),float(world[2]),reach));
                double frobenius=0.;
                for(unsigned row=0;row<3;++row)for(unsigned k=0;k<3;++k)
                    frobenius+=double(p.transform[row*4+k])*p.transform[row*4+k];
                const auto &m=p.transform;
                const double det=double(m[0])*(double(m[5])*m[10]-double(m[6])*m[9])
                    -double(m[1])*(double(m[4])*m[10]-double(m[6])*m[8])
                    +double(m[2])*(double(m[4])*m[9]-double(m[5])*m[8]);
                const double scale=std::sqrt(frobenius);
                s.basic_instance_scales.push_back(std::abs(det)>1.e-10*scale*scale*scale?
                    float(scale*1.00001):std::numeric_limits<float>::infinity());
                auto [draw_it,inserted]=draw_by_page.try_emplace(std::tuple{mesh.page_base,mesh.material,mesh.color},narrow(s.basic_draws.size()));
                if(inserted) {
                    const uint source=narrow(s.basic_draws.size());
                    uint voxel_base=INVALID;
                    if(!mesh.voxels.empty()&&mesh.cuts.back().kind==1u){
                        voxel_base=narrow(s.basic_voxel_words.size()/17u);
                        for(const auto &b:mesh.voxels){
                            s.basic_voxel_words.push_back(u4(bits(b.origin_size[0]),bits(b.origin_size[1]),bits(b.origin_size[2]),bits(b.origin_size[3])));
                            for(unsigned i=0;i<64u;i+=4u)s.basic_voxel_words.push_back(u4(b.coverage[i],b.coverage[i+1],b.coverage[i+2],b.coverage[i+3]));
                        }
                    }
                    for(uint level=0u;level<mesh.cuts.size();++level) {
                        const auto &cut=mesh.cuts[level];
                        const auto selected=archive->span<uint>(cut.offset,cut.count);
                        const uint first=narrow(s.clusters.size());
                        check(!selected.empty()&&selected.size()<=size_t(INVALID)/LANES-first,
                              "Unique prototype visibility ID range exceeded");
                        s.basic_draws.push_back({first,narrow(selected.size()),0u,{},cut.error,
                            level==0u?narrow(mesh.cuts.size()):0u,source,cut.kind});
                        auto &draw=s.basic_draws.back();
                        for(uint id:selected) {
                            check(id<mesh.clusters.size(),"Invalid cut cluster");
                            const auto &c=mesh.clusters[id];
                            if(level==0u)check(c.refined==INVALID,"Source cut changed");
                            s.clusters.push_back(u4(mesh.page_base+c.page,c.local,0u,INVALID));
                            s.cluster_info.push_back(u4(c.triangles,instance_id,level,mesh.material));
                            s.basic_local_cluster_bounds.push_back(f4(c.bounds.center[0],c.bounds.center[1],
                                c.bounds.center[2],c.bounds.radius));
                            s.basic_voxel_cluster_base.push_back(cut.kind==1u?voxel_base:INVALID);
                            draw.triangles+=c.triangles;
                        }
                        s.stored_triangles+=draw.triangles;
                    }
                    if(s.basic_draws[source].cluster_count>=32u)
                        dag_candidates.emplace_back(source,mesh);
                }
                auto &draw=s.basic_draws.at(draw_it->second);
                draw.instances.push_back(instance_id);
                expanded_clusters+=draw.cluster_count;
                s.source_triangles+=draw.triangles;
                ++placements;

        };
        auto consume_cell=[&](const BasicCell &key) {
            if(selection.hlod_proxy) {
                if(checkpoint)checkpoint();
                for(const auto &p:lookup(key))consume_placement(p);
                return;
            }
            if(!stream_cell_intersects(key,center,radius,axes))return;
            const auto records=lookup(key);
            if(records.empty())return;
            const auto &cell=key;
            if(checkpoint)checkpoint();
            ++cell_count;
            s.basic_occupied_cells.push_back(cell);
            if(!incremental)for(const auto &p:records)consume_placement(p);
            const float size=archive->chunk_size;
            const auto min=luisa::make_float3(float(cell[0]*size),float(cell[1]*size),float(cell[2]*size));
            const auto max=min+luisa::make_float3(size);
            s.lo=luisa::make_float3(std::min(s.lo.x,min.x),std::min(s.lo.y,min.y),std::min(s.lo.z,min.z));
            s.hi=luisa::make_float3(std::max(s.hi.x,max.x),std::max(s.hi.y,max.y),std::max(s.hi.z,max.z));
        };
        if(selection.complete_world)for(const auto &cell:full_selection)consume_cell(cell);
        else for(const auto &cell:selection.cells)consume_cell(cell);
        if(incremental) {
            std::vector<const ChunkInstance *> unique;
            size_t refs=0u,entering=0u,leaving=0u;
            bool indexed=false;
            {
                std::lock_guard lock(archive->placement_mutex);
                // After a capacity rejection, retry only after the region
                // becomes materially smaller. Large worlds keep the legacy
                // bounded extraction rather than building a doomed index.
                auto &rejected=archive->placement_rejected_cells;
                if(!rejected||s.basic_occupied_cells.size()<rejected/2u) {
                    auto &index=archive->placement_index;
                    indexed=index.update(s.basic_occupied_cells,131072u,lookup,[&]{if(checkpoint)checkpoint();});
                    if(indexed) {
                        rejected=0u;
                        refs=index.references;entering=index.entering_refs;leaving=index.leaving_refs;
                        unique.reserve(index.records.size());
                        for(const auto &[record,count]:index.records) {
                            (void)count;unique.push_back(record);
                        }
                    } else rejected=std::max<size_t>(1u,s.basic_occupied_cells.size());
                }
            }
            if(indexed) {
                duplicate_placements+=refs-unique.size();
                std::fprintf(stderr,"[chunks] incremental placements: +%zu -%zu references; %zu unique / %zu cell references\n",
                    entering,leaving,unique.size(),refs);
                size_t visited=0u;
                for(const auto *p:unique) {
                    if(checkpoint&&(visited++&4095u)==0u)checkpoint();
                    consume_placement(*p);
                }
            } else {
                std::fprintf(stderr,"[chunks] incremental placement index exceeds budget; using mapped cell spans\n");
                for(const auto &cell:s.basic_occupied_cells) {
                    if(checkpoint)checkpoint();
                    for(const auto &p:lookup(cell))consume_placement(p);
                }
            }
        }
        {
            std::lock_guard lock(archive->prototype_mutex);
            std::fprintf(stderr,"[chunks] archive %llu prototype cache: %zu entries, %zu hits / %zu misses\n",
                (unsigned long long)archive->identity,archive->prototype_cache.size(),
                archive->prototype_hits,archive->prototype_misses);
        }
        }
        std::sort(s.basic_occupied_cells.begin(),s.basic_occupied_cells.end());
        s.basic_occupied_cells.erase(std::unique(s.basic_occupied_cells.begin(),s.basic_occupied_cells.end()),s.basic_occupied_cells.end());
        cell_count=s.basic_occupied_cells.size();
        std::fprintf(stderr,"[chunks] unique geometry %.2f MiB / %.2f MiB budget; %zu duplicate cell references removed\n",
            double(page_bytes)/1048576.,double(byte_budget)/1048576.,duplicate_placements);
        // Reconstruct the triangle DAG from the existing archive records.
        // A coarse cluster names the finer group it replaces, and retains
        // that group's monotonic simplification error. No recook is needed.
        // Very large instance products retain the existing complete-cut path:
        // the additional draw lists and per-instance DAG state are bounded.
        const bool adaptive=!env_enabled("NANITE_BASIC_REFERENCE")&&
            !env_enabled("NANITE_BASIC_NO_LOD")&&!env_enabled("NANITE_BASIC_NO_ADAPTIVE_LOD");
        if(adaptive) {
            constexpr uint draw_limit=1024u,slot_limit=2u*1024u*1024u;
            constexpr uint state_limit=2u*1024u*1024u,cluster_limit=250000u;
            uint used_draws=0u,used_slots=0u,used_clusters=0u;
            std::sort(dag_candidates.begin(),dag_candidates.end(),[&](const auto &a,const auto &b) {
                const auto &x=s.basic_draws[a.first],&y=s.basic_draws[b.first];
                return x.cluster_count==y.cluster_count?a.first<b.first:x.cluster_count>y.cluster_count;
            });
            for(const auto &[source,mesh]:dag_candidates) {
                if(checkpoint)checkpoint();
                const uint placements=narrow(s.basic_draws[source].instances.size());
                check(mesh.voxels.size()<=mesh.clusters.size(),"Invalid voxel cluster suffix");
                const uint triangle_clusters=narrow(mesh.clusters.size()-mesh.voxels.size());
                if(!placements||triangle_clusters<=s.basic_draws[source].cluster_count||
                    triangle_clusters>cluster_limit-used_clusters)continue;
                uint group_count=0u;
                for(uint j=0u;j<triangle_clusters;++j)
                    group_count=std::max(group_count,mesh.clusters[j].page+1u);
                if(!group_count||group_count>draw_limit-used_draws||
                    uint64_t(group_count)*placements>state_limit-s.basic_dag_state_count)continue;
                std::vector<std::map<uint,std::vector<uint>>> parts(group_count);
                std::vector<std::vector<uint>> parents(group_count);
                std::vector<std::vector<float4>> inputs(group_count);
                std::vector<float4> bounds(group_count);
                std::vector<float> errors(group_count,0.f);
                std::vector<uint> depth(group_count,0u);
                uint draw_count=0u;
                bool valid=true;
                for(uint j=0u;j<triangle_clusters;++j) {
                    const auto &c=mesh.clusters[j];
                    if(c.page>=group_count||uint64_t(mesh.page_base)+c.page>=s.pages.size()) {valid=false;break;}
                    const auto sphere=f4(c.bounds.center[0],c.bounds.center[1],c.bounds.center[2],c.bounds.radius);
                    auto [it,inserted]=parts[c.page].try_emplace(c.refined);
                    draw_count+=uint(inserted);
                    it->second.push_back(j);inputs[c.page].push_back(sphere);
                    if(c.refined!=INVALID) {
                        if(c.refined>=c.page||!std::isfinite(c.bounds.error)||c.bounds.error<0.f) {valid=false;break;}
                        parents[c.refined].push_back(c.page);
                        // Include both the replacement and its finer surface
                        // in the bound used for visibility and projected error.
                        inputs[c.refined].push_back(sphere);
                        errors[c.refined]=std::max(errors[c.refined],c.bounds.error);
                    }
                }
                if(!valid||draw_count>draw_limit-used_draws||
                    uint64_t(draw_count)*placements>slot_limit-used_slots)continue;
                for(uint g=0u;g<group_count;++g) {
                    if(parts[g].empty()) {valid=false;break;}
                    auto &p=parents[g];
                    std::sort(p.begin(),p.end());p.erase(std::unique(p.begin(),p.end()),p.end());
                    auto &v=inputs[g];
                    for(const auto &[child,ids]:parts[g])if(child!=INVALID) {
                        depth[g]=std::max(depth[g],depth[child]+1u);
                        v.push_back(bounds[child]);
                    }
                    std::array<double,3> lo,hi;
                    lo.fill(std::numeric_limits<double>::infinity());hi.fill(-std::numeric_limits<double>::infinity());
                    for(const auto b:v) {
                        const double c[3]={b.x,b.y,b.z};
                        for(unsigned k=0;k<3;++k) {
                            lo[k]=std::min(lo[k],c[k]-double(b.w));
                            hi[k]=std::max(hi[k],c[k]+double(b.w));
                        }
                    }
                    const float x=float((lo[0]+hi[0])*.5),y=float((lo[1]+hi[1])*.5),z=float((lo[2]+hi[2])*.5);
                    double radius=0.;
                    for(const auto b:v) {
                        const double dx=double(b.x)-x,dy=double(b.y)-y,dz=double(b.z)-z;
                        radius=std::max(radius,std::sqrt(dx*dx+dy*dy+dz*dz)+double(b.w));
                    }
                    const double pad=1.e-4+1.e-6*std::max({radius,std::abs(double(x)),std::abs(double(y)),std::abs(double(z))});
                    bounds[g]=f4(x,y,z,float(radius+pad));
                    if(!std::isfinite(bounds[g].w)) {valid=false;break;}
                }
                if(!valid||triangle_clusters>size_t(INVALID)/LANES-s.clusters.size())continue;
                const uint group_base=narrow(s.basic_dag_groups.size());
                const uint state_base=s.basic_dag_state_count;
                for(uint g=0u;g<group_count;++g) {
                    const uint parent_first=narrow(s.basic_dag_parents.size());
                    for(uint p:parents[g])s.basic_dag_parents.push_back(group_base+p);
                    s.basic_dag_groups.push_back({bounds[g],errors[g],mesh.page_base+g,source,depth[g],
                        parent_first,narrow(parents[g].size()),state_base+g*placements});
                }
                s.basic_dag_state_count+=group_count*placements;
                s.basic_draws[source].adaptive_source=true;
                for(uint g=0u;g<group_count;++g)for(const auto &[child,ids]:parts[g]) {
                    const uint first=narrow(s.clusters.size());
                    s.basic_draws.push_back({first,narrow(ids.size()),0u,{},0.f,0u,source,0u,
                        group_base+g,child==INVALID?INVALID:group_base+child,false});
                    auto &draw=s.basic_draws.back();
                    for(uint id:ids) {
                        const auto &c=mesh.clusters[id];
                        s.clusters.push_back(u4(mesh.page_base+c.page,c.local,0u,INVALID));
                        s.cluster_info.push_back(u4(c.triangles,s.basic_draws[source].instances.front(),depth[g],mesh.material));
                        s.basic_local_cluster_bounds.push_back(f4(c.bounds.center[0],c.bounds.center[1],c.bounds.center[2],c.bounds.radius));
                        s.basic_voxel_cluster_base.push_back(INVALID);
                        draw.triangles+=c.triangles;
                    }
                    s.stored_triangles+=draw.triangles;
                }
                used_draws+=draw_count;used_slots+=draw_count*placements;used_clusters+=triangle_clusters;
            }
            std::fprintf(stderr,"[chunks] adaptive DAG: %zu groups, %u draw parts, %.2f MiB state, %.2f MiB instance lists\n",
                s.basic_dag_groups.size(),used_draws,double(s.basic_dag_state_count)*sizeof(uint)/1048576.,
                double(used_slots)*sizeof(uint)/1048576.);
        }
        // All source and hierarchy pages stay mapped. When their decoded
        // footprint exceeds the budget, pin complete coarse cuts and
        // stream visible detail pages. Reference mode pins source cuts.
        const bool exact=env_enabled("NANITE_BASIC_REFERENCE")||env_enabled("NANITE_BASIC_NO_LOD");
        const bool packed_gpu=env_enabled("NANITE_BASIC_PACKED_GEOMETRY");
        s.basic_virtual_pages=packed_gpu||page_bytes>byte_budget||env_enabled("NANITE_BASIC_VIRTUAL");
        if(s.basic_virtual_pages) {
            for(auto &p:s.pages)p.pinned=false;
            for(uint i=0u;i<s.basic_draws.size();++i) {
                const auto &source=s.basic_draws[i];
                if(source.source_draw!=i)continue;
                uint selected=exact?i:i+source.cut_count-1u;
                // A voxel cut is never a mandatory fallback for near
                // geometry. Pin the last complete triangle cut instead.
                while(selected>i&&s.basic_draws[selected].kind!=0u)--selected;
                const auto &cut=s.basic_draws[selected];
                for(uint j=cut.first_cluster;j<cut.first_cluster+cut.cluster_count;++j)
                    s.pages[s.clusters[j].x].pinned=true;
            }
            for(const auto &g:s.basic_dag_groups)
                if(!g.parent_count)s.pages[g.page].pinned=true;
            uint64_t root_bytes=0u;
            for(const auto &p:s.pages)if(p.pinned)root_bytes+=uint64_t(p.count)*WORDS_PER_CLUSTER*sizeof(uint4);
            std::fprintf(stderr,"[chunks] virtual geometry: %.2f MiB mapped decoded footprint, %.2f MiB pinned, %.2f MiB pool\n",
                double(page_bytes)/1048576.,double(root_bytes)/1048576.,double(byte_budget)/1048576.);
            if(!packed_gpu&&root_bytes>byte_budget)
                throw std::runtime_error("Complete pinned cuts need "+std::to_string((root_bytes+1048575u)/1048576u)+
                    " MiB; geometry pool budget is "+std::to_string(config.page_pool_mib)+" MiB");
        }
        std::fprintf(stderr,"[chunks] %zu unique clusters, %llu instanced clusters, %zu prototype draws, %zu transforms\n",
            s.clusters.size(),(unsigned long long)expanded_clusters,s.basic_draws.size(),placements);
        result->prepared=result->sealed=true;
        std::fprintf(stderr,"[chunks] center=(%lld,%lld,%lld) radius=%u occupied=%zu placements=%zu triangles=%zu geometry=%.2f MiB\n",
            (long long)center[0],(long long)center[1],(long long)center[2],radius,
            cell_count,placements,s.source_triangles,double(page_bytes)/1048576.);
        return {std::move(result),placements,cell_count};
    }
}
