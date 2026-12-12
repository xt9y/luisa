// Experimental shared packed-page arena. Free intervals are globally owned;
// each renderer leases its ranges until its last GPU reader has completed.
struct BasicVirtualPool {
    struct Run { uint begin,count; };
    struct Allocation { uint count,refs; };
    const uint capacity;
    const uint transition_reserve;
    lcompute::Buffer<uint4> buffer;
    mutable std::mutex mutex;
    std::vector<Run> free;
    std::map<uint,Allocation> live;
    uint available;
    BasicVirtualPool(lcompute::Device &gpu,uint units):
        capacity(units),transition_reserve(units/8u),
        buffer(gpu.create_buffer<uint4>(units)),free{{0u,units}},available(units) {}
    bool can_allocate(uint count,bool detail) const {
        std::lock_guard lock(mutex);
        if(!count||count>available||(detail&&available-count<transition_reserve))return false;
        for(const auto &run:free)if(run.count>=count)return true;
        return false;
    }
    uint allocate(uint count,bool detail) {
        std::lock_guard lock(mutex);
        if(!count||count>available||(detail&&available-count<transition_reserve))return INVALID;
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
    void retain(uint slot,uint count) {
        std::lock_guard lock(mutex);
        auto it=live.find(slot);
        require(it!=live.end()&&it->second.count==count,"Invalid virtual page retain");
        ++it->second.refs;
    }
    void drop(uint slot) {
        std::lock_guard lock(mutex);
        auto entry=live.find(slot);
        if(entry==live.end()||!entry->second.refs)std::terminate();
        if(--entry->second.refs)return;
        const uint count=entry->second.count;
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
    uint allocate(uint count,bool detail) {
        const uint slot=arena->allocate(count,detail);
        if(slot!=INVALID) {
            try {require(owned.insert(slot).second,"Duplicate virtual page lease");}
            catch(...) {arena->drop(slot);throw;}
        }
        return slot;
    }
    void retain(uint slot,uint count) {
        require(owned.insert(slot).second,"Duplicate retained virtual page");
        try {arena->retain(slot,count);}
        catch(...) {owned.erase(slot);throw;}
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
