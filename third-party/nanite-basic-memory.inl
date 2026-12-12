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
static uint64_t basic_gpu_budget_bytes() {
    const char *value=std::getenv("NANITE_BASIC_GPU_BUDGET_MIB");
    if(!value||!*value)return 0u;
    constexpr uint64_t mib=1048576u;
    constexpr uint64_t max_mib=std::numeric_limits<uint64_t>::max()/mib;
    uint64_t count=0u;
    for(const char *p=value;*p;++p) {
        require(*p>='0'&&*p<='9',"Invalid NANITE_BASIC_GPU_BUDGET_MIB");
        const uint64_t digit=uint64_t(*p-'0');
        require(count<=(max_mib-digit)/10u,"GPU budget exceeds supported range");
        count=count*10u+digit;
    }
    return count*mib;
}
