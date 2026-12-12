#pragma once
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

namespace world_archive {
// Compact immutable hierarchy over sorted mapped cell records. No geometry
// or cell records are copied. Each leaf holds at most 64 contiguous records.
template<class Record,class Cell> struct CellHierarchy {
    struct Node { Cell lo,hi; size_t first,count; };
    std::vector<Node> nodes;
    size_t root=std::numeric_limits<size_t>::max();
    size_t leaf_count{};
    template<class Checkpoint>
    void build(std::span<const Record> records,Checkpoint checkpoint) {
        std::vector<Node> built;
        constexpr size_t leaf_size=64u,fanout=8u;
        const size_t leaves=records.size()/leaf_size+(records.size()%leaf_size!=0u);
        built.reserve(leaves+leaves/4u+8u);
        auto merge=[](Node &a,const Cell &lo,const Cell &hi){
            for(unsigned k=0;k<3;++k){a.lo[k]=std::min(a.lo[k],lo[k]);a.hi[k]=std::max(a.hi[k],hi[k]);}
        };
        for(size_t begin=0u;begin<records.size();) {
            if((built.size()&1023u)==0u)checkpoint();
            const size_t count=std::min(leaf_size,records.size()-begin);
            Node n{records[begin].cell,records[begin].cell,begin,count};
            for(size_t j=1u;j<count;++j)merge(n,records[begin+j].cell,records[begin+j].cell);
            built.push_back(n);begin+=count;
        }
        size_t first=0u,count=leaves;
        while(count>1u) {
            const size_t parent_first=built.size();
            for(size_t i=0u;i<count;) {
                if((i&8191u)==0u)checkpoint();
                const size_t child_count=std::min(fanout,count-i);
                Node n{built[first+i].lo,built[first+i].hi,first+i,child_count};
                for(size_t j=1u;j<child_count;++j)merge(n,built[first+i+j].lo,built[first+i+j].hi);
                built.push_back(n);i+=child_count;
            }
            first=parent_first;count=built.size()-first;
        }
        // Commit only a fully built hierarchy; a cancelled build changes nothing.
        root=built.empty()?std::numeric_limits<size_t>::max():built.size()-1u;
        leaf_count=leaves;nodes.swap(built);
    }
    template<class Intersects,class Accept,class Checkpoint>
    void query(std::span<const Record> records,Intersects intersects,Accept accept,Checkpoint checkpoint) const {
        if(nodes.empty())return;
        std::vector<size_t> stack{root};
        size_t visited=0u;
        while(!stack.empty()) {
            if((visited++&255u)==0u)checkpoint();
            const size_t id=stack.back();stack.pop_back();
            const auto &n=nodes[id];
            if(!intersects(n.lo,n.hi))continue;
            if(id<leaf_count) {
                for(size_t j=0u;j<n.count;++j)accept(records[n.first+j]);
            } else {
                // Reverse push keeps the original sorted cell order.
                for(size_t j=n.count;j>0u;--j)stack.push_back(n.first+j-1u);
            }
        }
    }
};
}
