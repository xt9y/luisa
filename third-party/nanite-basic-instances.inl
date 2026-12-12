// Persistent immutable transform/color/bounds/scale slots shared between region versions.
// Only entering placements upload data. Slots cannot be recycled while an
// older renderer still owns its lease (the render-thread retirement fence
// must complete before that renderer is destroyed).
struct BasicInstancePool {
    using Key=std::array<uint32_t,21>;
    struct Entry {uint slot{},refs{};};
    uint capacity{},next{};
    lcompute::Buffer<float4> transforms,colors,bounds;
    lcompute::Buffer<float> scales;
    std::mutex mutex;
    std::map<Key,Entry> entries;
    std::vector<uint> free;
    BasicInstancePool(lcompute::Device &gpu,uint cap):capacity(cap),
        transforms(gpu.create_buffer<float4>(size_t(cap)*3u)),
        colors(gpu.create_buffer<float4>(cap)),
        bounds(gpu.create_buffer<float4>(cap)),scales(gpu.create_buffer<float>(cap)) {free.reserve(cap);}
    static Key key(const Scene &s,uint id) {
        Key result{};
        for(unsigned j=0;j<5;++j) {
            const auto v=j<3?s.transforms[size_t(id)*3u+j]:j==3?s.colors[id]:s.basic_instance_bounds[id];
            result[j*4u]=std::bit_cast<uint32_t>(v.x);
            result[j*4u+1u]=std::bit_cast<uint32_t>(v.y);
            result[j*4u+2u]=std::bit_cast<uint32_t>(v.z);
            result[j*4u+3u]=std::bit_cast<uint32_t>(v.w);
        }
        // A transform/color can be shared by different geometry. Include
        // conservative bounds and error scale before sharing their slots.
        result[20]=std::bit_cast<uint32_t>(s.basic_instance_scales[id]);
        return result;
    }
    uint allocate() {
        if(!free.empty()) {const uint id=free.back();free.pop_back();return id;}
        if(next==capacity)return INVALID;
        return next++;
    }
    void drop(const Key &key) {
        auto it=entries.find(key);
        if(it==entries.end()||!it->second.refs)std::terminate();
        if(--it->second.refs)return;
        free.push_back(it->second.slot);
        entries.erase(it);
    }
};
struct BasicInstanceLease {
    std::shared_ptr<BasicInstancePool> pool;
    std::vector<BasicInstancePool::Key> keys;
    std::vector<uint> slots;
    explicit BasicInstanceLease(std::shared_ptr<BasicInstancePool> p):pool(std::move(p)){}
    ~BasicInstanceLease() {
        std::lock_guard lock(pool->mutex);
        for(const auto &key:keys)pool->drop(key);
    }
};
static std::shared_ptr<BasicInstanceLease> try_basic_instance_lease(
    const Scene &scene,const std::shared_ptr<BasicInstancePool> &pool,lcompute::Stream &stream) {
    auto lease=std::make_shared<BasicInstanceLease>(pool);
    lease->keys.reserve(scene.colors.size());lease->slots.reserve(scene.colors.size());
    std::vector<std::pair<uint,uint>> fresh;
    fresh.reserve(scene.colors.size());
    {
        std::lock_guard lock(pool->mutex);
        for(uint i=0u;i<scene.colors.size();++i) {
            const auto key=BasicInstancePool::key(scene,i);
            auto it=pool->entries.find(key);
            uint slot;
            if(it!=pool->entries.end()) {
                slot=it->second.slot;++it->second.refs;
            } else {
                slot=pool->allocate();
                if(slot==INVALID)return nullptr;
                pool->entries.emplace(key,BasicInstancePool::Entry{slot,1u});
                fresh.emplace_back(slot,i);
            }
            lease->keys.push_back(key);lease->slots.push_back(slot);
        }
    }
    std::sort(fresh.begin(),fresh.end());
    std::vector<float4> rows,colors,bounds;
    std::vector<float> scales;
    rows.reserve(fresh.size()*3u);colors.reserve(fresh.size());
    bounds.reserve(fresh.size());scales.reserve(fresh.size());
    for(const auto &[slot,id]:fresh) {
        (void)slot;
        const auto first=scene.transforms.begin()+size_t(id)*3u;
        rows.insert(rows.end(),first,first+3u);
        colors.push_back(scene.colors[id]);
        bounds.push_back(scene.basic_instance_bounds[id]);
        scales.push_back(scene.basic_instance_scales[id]);
    }
    if(!fresh.empty()) {
        lcompute::CommandList commands;
        for(size_t begin=0;begin<fresh.size();) {
            size_t end=begin+1u;
            while(end<fresh.size()&&fresh[end].first==fresh[end-1u].first+1u)++end;
            const size_t count=end-begin,slot=fresh[begin].first;
            commands << pool->transforms.view(slot*3u,count*3u).copy_from(rows.data()+begin*3u)
                     << pool->colors.view(slot,count).copy_from(colors.data()+begin)
                     << pool->bounds.view(slot,count).copy_from(bounds.data()+begin)
                     << pool->scales.view(slot,count).copy_from(scales.data()+begin);
            begin=end;
        }
        stream << std::move(commands.commit()) << lcompute::synchronize();
    }
    std::fprintf(stderr,"[basic-instances] retained %zu, uploaded %zu, arena capacity %u\n",
        lease->slots.size()-fresh.size(),fresh.size(),pool->capacity);
    return lease;
}
static std::shared_ptr<BasicInstanceLease> make_basic_instance_lease(
    const Scene &scene,lcompute::Device &gpu,lcompute::Stream &stream,
    const std::shared_ptr<BasicInstancePool> &previous) {
    constexpr uint limit=262144u;
    require(scene.transforms.size()==scene.colors.size()*3u&&
        scene.basic_instance_bounds.size()==scene.colors.size()&&
        scene.basic_instance_scales.size()==scene.colors.size(),"Invalid basic persistent instance table");
    if(scene.colors.size()>limit)return nullptr;
    if(previous)if(auto lease=try_basic_instance_lease(scene,previous,stream))return lease;
    const uint desired=std::max(4096u,std::min(limit,narrow(scene.colors.size())*2u));
    const uint capacity=std::bit_ceil(desired);
    auto pool=std::make_shared<BasicInstancePool>(gpu,capacity);
    return try_basic_instance_lease(scene,pool,stream);
}
