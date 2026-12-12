// Exact ordered child-sphere keys: a cached enclosure is valid even when
// the dense child indices change. No approximate hashes or stale bounds.
// Each generation owns its own bounded directory; candidates never mutate
// the published directory and do not retain older generations.
template<class Sphere> struct BasicBvhBoundsCache {
    using Key=std::vector<uint32_t>;
    static constexpr size_t budget=2u*1024u*1024u;
    std::map<Key,Sphere> entries;
    size_t bytes{},hits{},misses{},uncached{};
    template<class Read,class Fit>
    Sphere get(uint32_t count,Read read,Fit fit,const BasicBvhBoundsCache *previous) {
        if(count==1u)return read(0u);
        if(count==0u||count>64u) {
            ++uncached;return fit(count,read);
        }
        Key key;
        key.reserve(size_t(count)*4u);
        for(uint32_t i=0u;i<count;++i) {
            const auto b=read(i);
            key.push_back(std::bit_cast<uint32_t>(b.x));
            key.push_back(std::bit_cast<uint32_t>(b.y));
            key.push_back(std::bit_cast<uint32_t>(b.z));
            key.push_back(std::bit_cast<uint32_t>(b.w));
        }
        if(auto it=entries.find(key);it!=entries.end()) {
            ++hits;return it->second;
        }
        auto remember=[&](Sphere bound) {
            // Conservative nominal accounting for key storage and map
            // bookkeeping; this is not process RSS or allocator telemetry.
            const size_t cost=key.capacity()*sizeof(uint32_t)+sizeof(Key)+sizeof(Sphere)+64u;
            if(cost<=budget-bytes) {
                entries.emplace(std::move(key),bound);bytes+=cost;
            } else ++uncached;
            return bound;
        };
        if(previous)if(auto it=previous->entries.find(key);it!=previous->entries.end()) {
            ++hits;return remember(it->second);
        }
        ++misses;
        return remember(fit(count,read));
    }
};
