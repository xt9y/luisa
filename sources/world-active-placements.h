#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <iterator>
#include <map>
#include <span>
#include <stdexcept>
#include <vector>

namespace world_archive {
// The records are immutable and remain alive for the lifetime of this index.
// A record may be referenced by several occupied cells. The key deliberately
// excludes cell-local data and uses exact float bits for a total ordering.
template<class Record,class Cell> struct ActivePlacements {
    struct Less {
        bool operator()(const Record *a,const Record *b) const noexcept {
            if(a->mesh!=b->mesh)return a->mesh<b->mesh;
            for(unsigned k=0;k<12u;++k) {
                const auto x=std::bit_cast<uint32_t>(a->transform[k]);
                const auto y=std::bit_cast<uint32_t>(b->transform[k]);
                if(x!=y)return x<y;
            }
            return false;
        }
    };
    std::map<const Record *,size_t,Less> records;
    std::vector<Cell> active;
    size_t entering_refs{},leaving_refs{};
    size_t references{};
    void clear() noexcept {
        records.clear();active.clear();references=0u;
        entering_refs=leaving_refs=0u;
    }
    template<class Lookup,class Checkpoint>
    bool update(std::span<const Cell> requested,size_t limit,Lookup lookup,Checkpoint checkpoint) {
        if(!std::is_sorted(requested.begin(),requested.end())||
           std::adjacent_find(requested.begin(),requested.end())!=requested.end())
            throw std::runtime_error("Active placement cells must be sorted and unique");
        entering_refs=leaving_refs=0u;
        try {
            std::vector<Cell> entering,leaving;
            std::set_difference(requested.begin(),requested.end(),active.begin(),active.end(),
                std::back_inserter(entering));
            std::set_difference(active.begin(),active.end(),requested.begin(),requested.end(),
                std::back_inserter(leaving));
            for(const auto &cell:leaving) {
                checkpoint();
                for(const auto &p:lookup(cell)) {
                    if((leaving_refs&4095u)==0u)checkpoint();
                    const auto it=records.find(&p);
                    if(it==records.end()||!it->second||!references)
                        throw std::runtime_error("Missing active placement reference");
                    if(--it->second==0u)records.erase(it);
                    --references;++leaving_refs;
                }
            }
            for(const auto &cell:entering) {
                checkpoint();
                for(const auto &p:lookup(cell)) {
                    if((entering_refs&4095u)==0u)checkpoint();
                    auto [it,inserted]=records.try_emplace(&p,0u);
                    if(inserted&&records.size()>limit) {clear();return false;}
                    ++it->second;++references;++entering_refs;
                }
            }
            active.assign(requested.begin(),requested.end());
            return true;
        } catch(...) {
            // Cancellation or a failed allocation must not publish half a
            // cell. The next update rebuilds this optional index from disk.
            clear();throw;
        }
    }
};
}
