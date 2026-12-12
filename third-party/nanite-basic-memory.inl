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
