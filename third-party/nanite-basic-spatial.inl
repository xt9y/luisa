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
