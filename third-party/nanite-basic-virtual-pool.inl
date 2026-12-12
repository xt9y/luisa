// Experimental shared packed-page arena. Free intervals are globally owned;
// each renderer leases its ranges until its last GPU reader has completed.
struct BasicVirtualPool {
    struct Run { uint begin,count; };
    struct Allocation { uint count,refs; };
    using RootKey=std::tuple<uint64_t,uint64_t,uint,size_t>;
    static RootKey root_key(const Page &p) {
        return {p.archive_id,p.archive_offset,p.count,p.bytes_size()};
    }
    const uint capacity;
    const uint transition_reserve;
    lcompute::Buffer<uint4> buffer;
    mutable std::mutex mutex;
    std::condition_variable space_available;
    uint waiting_root_units{};
    std::vector<Run> free;
    std::map<uint,Allocation> live;
    // Only completed root uploads may enter this directory. The archive
    // identity denotes a single immutable live mapping.
    std::map<RootKey,uint> ready_roots;
    std::map<uint,RootKey> root_keys;
    uint available;
    BasicVirtualPool(lcompute::Device &gpu,uint units):
        capacity(units),transition_reserve(units/8u),
        buffer(gpu.create_buffer<uint4>(units)),free{{0u,units}},available(units) {}
    bool can_allocate_locked(uint count,bool detail) const {
        if(!count||count>available||
           (detail&&(waiting_root_units||available-count<transition_reserve)))return false;
        for(const auto &run:free)if(run.count>=count)return true;
        return false;
    }
    bool can_allocate(uint count,bool detail) const {
        std::lock_guard lock(mutex);
        return can_allocate_locked(count,detail);
    }
    uint root_pressure() const {
        std::lock_guard lock(mutex);
        return waiting_root_units;
    }
    uint allocate_locked(uint count,bool detail) {
        if(!count||count>available||
           (detail&&(waiting_root_units||available-count<transition_reserve)))return INVALID;
        for(auto it=free.begin();it!=free.end();++it)if(it->count>=count) {
            const uint slot=it->begin;
            require(live.emplace(slot,Allocation{count,1u}).second,"Overlapping virtual page allocation");
            it->begin+=count;it->count-=count;
            if(!it->count)free.erase(it);
            available-=count;
            return slot;
        }
        return INVALID;
    }
    uint allocate(uint count,bool detail) {
        std::lock_guard lock(mutex);
        return allocate_locked(count,detail);
    }
    // Only the asynchronous region initializer may wait. The render
    // thread keeps drawing the old coarse cuts while retiring detail.
    uint allocate_root(uint count,bool allow_wait) {
        std::unique_lock lock(mutex);
        if(const uint slot=allocate_locked(count,false);slot!=INVALID)return slot;
        if(!allow_wait||!count||count>capacity||waiting_root_units)return INVALID;
        waiting_root_units=count;
        bool ready=false;
        try {
            ready=space_available.wait_for(lock,std::chrono::milliseconds(750),
                [&]{return can_allocate_locked(count,false);});
        } catch(...) {waiting_root_units=0u;throw;}
        waiting_root_units=0u;
        return ready?allocate_locked(count,false):INVALID;
    }
    void retain(uint slot,uint count) {
        std::lock_guard lock(mutex);
        auto it=live.find(slot);
        require(it!=live.end()&&it->second.count==count,"Invalid virtual page retain");
        ++it->second.refs;
    }
    std::pair<uint,uint> acquire_root(const RootKey &key,const std::set<uint> &owned) {
        std::lock_guard lock(mutex);
        auto it=ready_roots.find(key);
        if(it==ready_roots.end()||owned.count(it->second))return {INVALID,0u};
        auto &a=live.at(it->second);
        ++a.refs;
        return {it->second,a.count};
    }
    void publish_root(const RootKey &key,uint slot) {
        std::lock_guard lock(mutex);
        require(live.count(slot)==1u,"Publishing unallocated root page");
        if(ready_roots.count(key))return;
        auto [it,inserted]=root_keys.emplace(slot,key);
        require(inserted,"Root slot already published");
        try {ready_roots.emplace(key,slot);}
        catch(...) {root_keys.erase(it);throw;}
    }
    void drop(uint slot) {
        std::lock_guard lock(mutex);
        auto entry=live.find(slot);
        if(entry==live.end()||!entry->second.refs)std::terminate();
        if(--entry->second.refs)return;
        const uint count=entry->second.count;
        if(auto root=root_keys.find(slot);root!=root_keys.end()) {
            ready_roots.erase(root->second);
            root_keys.erase(root);
        }
        auto it=std::lower_bound(free.begin(),free.end(),slot,
            [](const Run &a,uint b){return a.begin<b;});
        size_t i=size_t(it-free.begin());
        free.insert(it,{slot,count});
        if(i&&free[i-1].begin+free[i-1].count==free[i].begin) {
            free[i-1].count+=free[i].count;free.erase(free.begin()+i);--i;
        }
        if(i+1u<free.size()&&free[i].begin+free[i].count==free[i+1u].begin) {
            free[i].count+=free[i+1u].count;free.erase(free.begin()+i+1u);
        }
        available+=count;
        live.erase(entry);
        if(waiting_root_units)space_available.notify_all();
    }
};
struct BasicVirtualLease {
    std::shared_ptr<BasicVirtualPool> arena;
    std::set<uint> owned;
    std::vector<uint> retired;
    explicit BasicVirtualLease(std::shared_ptr<BasicVirtualPool> p):arena(std::move(p)){}
    ~BasicVirtualLease() {
        // Renderer retirement (or synchronized destruction) precedes this.
        for(uint slot:owned)arena->drop(slot);
    }
    uint track(uint slot) {
        if(slot!=INVALID) {
            try {require(owned.insert(slot).second,"Duplicate virtual page lease");}
            catch(...) {arena->drop(slot);throw;}
        }
        return slot;
    }
    uint allocate(uint count,bool detail) {return track(arena->allocate(count,detail));}
    uint allocate_root(uint count,bool wait) {return track(arena->allocate_root(count,wait));}
    void retain(uint slot,uint count) {
        require(owned.insert(slot).second,"Duplicate retained virtual page");
        try {arena->retain(slot,count);}
        catch(...) {owned.erase(slot);throw;}
    }
    std::pair<uint,uint> acquire_root(const Page &p) {
        if(!p.archive_id)return {INVALID,0u};
        const auto result=arena->acquire_root(BasicVirtualPool::root_key(p),owned);
        if(result.first!=INVALID) {
            try {require(owned.insert(result.first).second,"Duplicate root lease");}
            catch(...) {arena->drop(result.first);throw;}
        }
        return result;
    }
    void publish_root(const Page &p,uint slot) {
        if(p.archive_id)arena->publish_root(BasicVirtualPool::root_key(p),slot);
    }
    void retire(uint slot) {
        require(owned.count(slot)==1u,"Unknown retired virtual page");
        retired.push_back(slot);
    }
    void reclaim() {
        // Called only after the runtime stream's readback fence signals.
        for(uint slot:retired) {
            if(owned.erase(slot)!=1u)std::terminate();
            arena->drop(slot);
        }
        retired.clear();
    }
};
