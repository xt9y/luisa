// World-anchored spatial ordering. Unlike normalization against an active
// snapshot's bounds, a stationary block has the same Morton key as regions
// enter and leave. Out-of-range worlds retain the existing relative ordering.
static bool basic_world_morton(double x,double y,double z,double cell_size,uint64_t &code) noexcept {
    if(!(cell_size>0.)||!std::isfinite(cell_size))return false;
    constexpr int64_t bias=1ll<<20u;
    const double coords[3]={x,y,z};
    uint64_t q[3]{};
    for(unsigned k=0;k<3u;++k) {
        const double cell=std::floor(coords[k]/cell_size);
        if(!std::isfinite(cell)||cell<-double(bias)||cell>=double(bias))return false;
        q[k]=uint64_t(int64_t(cell)+bias);
    }
    code=0u;
    for(unsigned bit=0;bit<21u;++bit)
        for(unsigned axis=0;axis<3u;++axis)
            code|=((q[axis]>>bit)&1ull)<<(bit*3u+axis);
    return true;
}

// Keep blocks inside fixed spatial tiles so adding an instance in one tile
// does not repartition every subsequent tile. Bound the additional dispatch
// and queue cost for sparse assets; otherwise use ordinary 64-instance blocks.
template<class TileKey>
static std::vector<std::pair<size_t,size_t>> basic_tile_blocks(
    size_t count,TileKey tile,bool stable) {
    std::vector<std::pair<size_t,size_t>> ranges;
    const size_t ordinary=count/64u+(count%64u!=0u);
    ranges.reserve(ordinary);
    if(stable) {
        const size_t limit=ordinary*2u+8u;
        for(size_t begin=0u;begin<count;) {
            const auto key=tile(begin);
            size_t end=begin+1u;
            while(end<count&&end-begin<64u&&tile(end)==key)++end;
            ranges.emplace_back(begin,end);
            if(ranges.size()>limit)break;
            begin=end;
        }
        if(!ranges.empty()&&ranges.back().second==count&&ranges.size()<=limit)return ranges;
        ranges.clear();
    }
    for(size_t begin=0u;begin<count;) {
        const size_t end=begin+std::min(size_t(64u),count-begin);
        ranges.emplace_back(begin,end);begin=end;
    }
    return ranges;
}

// Build contiguous groups of at most eight children in fixed Morton prefixes.
// Skip overly sparse prefix levels rather than dispatching long unary chains.
// Keys are full (63-bit) Morton codes, sorted in ascending order. The caller
// carries each parent's first key forward and keeps shift across levels.
static std::vector<std::pair<size_t,size_t>> basic_bvh_parent_ranges(
    const std::vector<uint64_t> &keys,unsigned &shift) {
    const size_t count=keys.size();
    if(count<2u)return {};
    shift=std::min(63u,shift+3u);
    const size_t limit=count-std::max(size_t(1u),count/4u);
    std::vector<std::pair<size_t,size_t>> ranges;
    ranges.reserve(count/8u+(count%8u!=0u));
    for(;;) {
        ranges.clear();
        for(size_t begin=0u;begin<count;) {
            const uint64_t prefix=keys[begin]>>shift;
            const size_t cap=begin+std::min(size_t(8u),count-begin);
            size_t end=begin+1u;
            while(end<cap&&(keys[end]>>shift)==prefix)++end;
            ranges.emplace_back(begin,end);
            begin=end;
        }
        if(ranges.size()<=limit||shift==63u)return ranges;
        shift=std::min(63u,shift+3u);
    }
}
