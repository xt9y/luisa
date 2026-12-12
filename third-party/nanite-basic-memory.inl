// Nominal application-owned GPU resource storage, not driver allocations
// or process RSS. Deduplicate shared handles during generation transitions.
struct BasicGpuInventory {
    enum class Kind:uint { buffer,image,depth,indirect };
    enum class Class:uint { geometry,streaming,instances,frame,metadata,scratch,count };
    struct Entry { uint64_t bytes; Class category; };
    using Key=std::pair<Kind,uint64_t>;
    std::map<Key,Entry> resources;
    std::array<uint64_t,size_t(Class::count)> totals{};
    uint64_t total{};
    size_t unknown{};
    void add(Kind kind,uint64_t handle,uint64_t bytes,Class category) {
        const auto [it,inserted]=resources.emplace(Key{kind,handle},Entry{bytes,category});
        if(!inserted) {
            require(it->second.bytes==bytes,"Inconsistent shared GPU resource size");
            return;
        }
        total+=bytes;totals[size_t(category)]+=bytes;
        if(!bytes)++unknown;
    }
    template<class T> void buffer(const lcompute::Buffer<T> &b,Class category) {
        if(b)add(Kind::buffer,b.handle(),b.size_bytes(),category);
    }
    uint64_t union_bytes(const BasicGpuInventory &other) const {
        uint64_t sum=total;
        for(const auto &[key,entry]:other.resources) {
            const auto it=resources.find(key);
            if(it==resources.end())sum+=entry.bytes;
            else require(it->second.bytes==entry.bytes,"Inconsistent shared GPU resource size");
        }
        return sum;
    }
};

// Optional nominal GPU residency guard. Zero/unset disables it. This
// does not price driver allocations or prevent temporary candidate allocation.
static uint64_t basic_budget_bytes(const char *name) {
    const char *value=std::getenv(name);
    if(!value||!*value)return 0u;
    constexpr uint64_t mib=1048576u;
    constexpr uint64_t max_mib=std::numeric_limits<uint64_t>::max()/mib;
    uint64_t count=0u;
    for(const char *p=value;*p;++p) {
        require(*p>='0'&&*p<='9',"Invalid Nanite memory budget");
        const uint64_t digit=uint64_t(*p-'0');
        require(count<=(max_mib-digit)/10u,"GPU budget exceeds supported range");
        count=count*10u+digit;
    }
    return count*mib;
}

static uint64_t basic_gpu_budget_bytes() {return basic_budget_bytes("NANITE_BASIC_GPU_BUDGET_MIB");}

// Lower bound for allocations that cannot share across generations.
// Reject impossible transitions before allocating the candidate. A final
// inventory check is still required for resources whose size depends on
// generated draw tables, shader variants or pool lease success.
static uint64_t basic_gpu_minimum_new_bytes(const Scene &s,const nanite_config &c,
    bool may_share_pool,bool may_share_frame,bool may_share_instances,bool may_share_visibility) {
    const uint64_t pages=s.pages.size();
    const uint64_t queue=std::max<uint64_t>(1u,std::min<uint64_t>(pages,MAX_PAGE_REQUESTS_PER_FRAME));
    uint64_t bytes=12u*pages+12u*queue+8u+42u*sizeof(uint);
    if(!may_share_pool)bytes+=uint64_t(c.page_pool_mib)*1048576u;
    if(!may_share_frame)bytes+=uint64_t(c.width)*c.height*20u; // depth/id, color target, depth attachment
    if(!may_share_instances)bytes+=uint64_t(s.transforms.size()+s.colors.size())*sizeof(float4);
    if(!may_share_visibility)bytes+=uint64_t(s.clusters.size()+s.cluster_info.size()+s.cluster_bounds.size())*sizeof(uint4);
    return bytes;
}
