// Persistent, content-addressed geometry pool for full-detail snapshots.
// The same page bytes always reuse the same slot while either window owns
// them. Only new pages are decoded and uploaded. Draw metadata is separate.
struct BasicPool {
    struct Run { uint begin,count; };
    struct Entry {
        uint slot{},count{},refs{};
        uint64_t hash{};
        const unsigned char *bytes{};
        size_t bytes_size{};
        std::shared_ptr<void> owner;
    };
    uint capacity;
    lcompute::Buffer<uint4> buffer;
    std::mutex mutex;
    std::vector<Run> free;
    std::map<uint64_t,std::vector<std::shared_ptr<Entry>>> entries;
    BasicPool(lcompute::Device &gpu,uint slots):capacity(slots),
        buffer(gpu.create_buffer<uint4>(size_t(slots)*WORDS_PER_CLUSTER)),
        free{{0u,slots}} {free.reserve(size_t(slots)+1u);}
    static uint64_t key(const Page &p) {
        uint64_t h=14695981039346656037ull;
        auto mix=[&](uint64_t v){h=(h^v)*1099511628211ull;};
        mix(p.count);mix(p.bytes_size());
        const auto n=std::min<size_t>(p.bytes_size(),64u);
        for(size_t i=0;i<n;++i){mix(p.bytes_data()[i]);mix(p.bytes_data()[p.bytes_size()-1u-i]);}
        return h;
    }
    uint allocate(uint n) {
        for(auto it=free.begin();it!=free.end();++it)if(it->count>=n) {
            const uint result=it->begin;
            it->begin+=n;it->count-=n;
            if(!it->count)free.erase(it);
            return result;
        }
        return INVALID;
    }
    void release_run(uint slot,uint count) {
        auto it=std::lower_bound(free.begin(),free.end(),slot,[](const Run &a,uint b){return a.begin<b;});
        const auto idx=size_t(it-free.begin());
        free.insert(it,{slot,count});
        size_t i=idx;
        if(i&&free[i-1].begin+free[i-1].count==free[i].begin) {
            free[i-1].count+=free[i].count;free.erase(free.begin()+i);--i;
        }
        if(i+1<free.size()&&free[i].begin+free[i].count==free[i+1].begin) {
            free[i].count+=free[i+1].count;free.erase(free.begin()+i+1);
        }
    }
    void drop(const std::shared_ptr<Entry> &e) {
        if(--e->refs)return;
        release_run(e->slot,e->count);
        auto it=entries.find(e->hash);
        if(it!=entries.end()) {
            auto &v=it->second;
            v.erase(std::remove(v.begin(),v.end(),e),v.end());
            if(v.empty())entries.erase(it);
        }
    }
};
struct BasicPoolLease {
    std::shared_ptr<BasicPool> pool;
    std::vector<std::shared_ptr<BasicPool::Entry>> entries;
    explicit BasicPoolLease(std::shared_ptr<BasicPool> p):pool(std::move(p)){}
    ~BasicPoolLease() {
        std::lock_guard lock(pool->mutex);
        for(const auto &e:entries)pool->drop(e);
    }
};
static std::shared_ptr<BasicPoolLease> try_basic_pool_lease(
    const Scene &scene,const std::shared_ptr<BasicPool> &pool,lcompute::Stream &stream)
{
    auto lease=std::make_shared<BasicPoolLease>(pool);
    lease->entries.reserve(scene.pages.size());
    std::vector<std::shared_ptr<BasicPool::Entry>> fresh;
    fresh.reserve(scene.pages.size());
    size_t reused=0u;
    {
        std::lock_guard lock(pool->mutex);
        for(const auto &p:scene.pages) {
            require(p.pinned&&p.count&&p.bytes_size()&&scene.cook_backing,"Invalid basic page");
            const auto hash=BasicPool::key(p);
            auto &bucket=pool->entries[hash];
            std::shared_ptr<BasicPool::Entry> entry;
            for(const auto &e:bucket)if(e->count==p.count&&e->bytes_size==p.bytes_size()&&
                std::memcmp(e->bytes,p.bytes_data(),p.bytes_size())==0) {entry=e;break;}
            if(entry) {
                ++entry->refs;++reused;lease->entries.push_back(entry);
            } else {
                const uint slot=pool->allocate(p.count);
                if(slot==INVALID)return nullptr; // lease rolls back after mutex release
                entry=std::make_shared<BasicPool::Entry>();
                entry->slot=slot;entry->count=p.count;entry->refs=1u;entry->hash=hash;
                entry->bytes=p.bytes_data();entry->bytes_size=p.bytes_size();
                entry->owner=scene.cook_backing;
                bucket.push_back(entry);lease->entries.push_back(entry);fresh.push_back(entry);
            }
        }
    }
    // Old draws only read their pinned ranges. New writes target disjoint,
    // previously free ranges on the graphics upload stream.
    std::sort(fresh.begin(),fresh.end(),[](const auto &a,const auto &b){return a->slot<b->slot;});
    size_t bytes=0u;
    for(size_t first=0;first<fresh.size();) {
        size_t end=first,count=0u;
        uint next=fresh[first]->slot;
        while(end<fresh.size()&&fresh[end]->slot==next&&
              (end==first||count+size_t(fresh[end]->count)*WORDS_PER_CLUSTER<=32u*1024u*1024u/sizeof(uint4))) {
            count+=size_t(fresh[end]->count)*WORDS_PER_CLUSTER;
            next+=fresh[end]->count;++end;
        }
        std::vector<uint4> staging(count);
        size_t offset=0u;
        for(size_t i=first;i<end;++i) {
            const auto &e=*fresh[i];const size_t words=size_t(e.count)*WORDS_PER_CLUSTER;
            require(nanite_meshopt_decodeVertexBuffer(staging.data()+offset,words,sizeof(uint4),e.bytes,e.bytes_size)==0,
                    "Basic page decode failed");
            offset+=words;
        }
        stream << pool->buffer.view(size_t(fresh[first]->slot)*WORDS_PER_CLUSTER,count).copy_from(staging.data())
               << lcompute::synchronize();
        bytes+=count*sizeof(uint4);first=end;
    }
    std::fprintf(stderr,"[basic-pool] reused %zu pages, uploaded %zu pages (%.2f MiB), pool %.2f MiB\n",
        reused,fresh.size(),double(bytes)/1048576.,double(pool->capacity)*WORDS_PER_CLUSTER*sizeof(uint4)/1048576.);
    return lease;
}
static std::shared_ptr<BasicPoolLease> make_basic_pool_lease(const Scene &scene,
    lcompute::Device &gpu,lcompute::Stream &stream,uint capacity,
    const std::shared_ptr<BasicPool> &previous)
{
    if(previous&&previous->capacity==capacity) {
        if(auto lease=try_basic_pool_lease(scene,previous,stream))return lease;
        std::fprintf(stderr,"[basic-pool] transition union exceeds available slots; preparing separate complete pool\n");
    }
    auto pool=std::make_shared<BasicPool>(gpu,capacity);
    auto lease=try_basic_pool_lease(scene,pool,stream);
    require(bool(lease),"Complete chunk geometry exceeds pool capacity");
    return lease;
}
