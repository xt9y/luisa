// A snapshot-local slot directory. Equal bounds at the same level may share
// a key, but every live node owns a distinct slot. The directory is copied
// logically, never mutated by a background candidate.
struct BasicBvhSlots {
    using Key=std::array<uint32_t,5>;
    static constexpr size_t limit=65536u;
    static constexpr uint32_t invalid=UINT32_MAX;
    std::vector<Key> keys;
    std::vector<uint8_t> live;
    static BasicBvhSlots assign(const std::vector<Key> &wanted,
        const BasicBvhSlots *previous,std::vector<uint32_t> &mapping,size_t &retained) {
        mapping.assign(wanted.size(),invalid);retained=0u;
        if(wanted.empty()||wanted.size()>limit)return {};
        const size_t desired=std::min(limit,wanted.size()+std::max(size_t(8u),wanted.size()/4u));
        size_t capacity=desired;
        if(previous&&previous->keys.size()>=wanted.size()&&
            previous->keys.size()<=std::min(limit,wanted.size()*2u+64u))
            capacity=previous->keys.size();
        BasicBvhSlots result;
        result.keys.resize(capacity);result.live.resize(capacity,0u);
        std::map<Key,std::vector<uint32_t>> available;
        if(previous)for(size_t i=std::min(capacity,previous->keys.size());i-- >0u;)
            if(previous->live[i])available[previous->keys[i]].push_back(uint32_t(i));
        auto place=[&](size_t i,uint32_t slot) {
            mapping[i]=slot;result.keys[slot]=wanted[i];result.live[slot]=1u;
        };
        // Match every retained node before filling holes, so an entering
        // node cannot steal a slot needed later in this same snapshot.
        for(size_t i=0u;i<wanted.size();++i) {
            auto it=available.find(wanted[i]);
            if(it==available.end()||it->second.empty())continue;
            const auto slot=it->second.back();it->second.pop_back();
            place(i,slot);++retained;
        }
        size_t cursor=0u;
        for(size_t i=0u;i<wanted.size();++i)if(mapping[i]==invalid) {
            while(cursor<capacity&&result.live[cursor])++cursor;
            if(cursor==capacity)return {}; // defensive: capacity >= wanted.size()
            place(i,uint32_t(cursor));
        }
        return result;
    }
};
