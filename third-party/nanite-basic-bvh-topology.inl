// Immutable compressed Morton trie. Updating one occupied Morton bucket
// copies only its path; a snapshot never mutates the published topology.
// Local block indices are assigned only during flattening for GPU traversal.
struct BasicBvhTopology {
    static constexpr uint32_t limit=16384u,invalid=UINT32_MAX;
    struct Node;
    using Ptr=std::shared_ptr<const Node>;
    struct Node {
        uint64_t prefix{};
        unsigned shift{}; // bits below prefix; zero denotes a bucket
        uint32_t count{};
        std::array<Ptr,8> children{};
    };
    using Run=std::pair<uint64_t,uint32_t>;
    Ptr root;
    std::vector<Run> runs;
    size_t edits{},copies{};

    static Ptr bucket(uint64_t key,uint32_t count) {
        if(!count)return {};
        auto n=std::make_shared<Node>();n->prefix=key;n->count=count;return n;
    }
    static unsigned slot(uint64_t key,unsigned shift) noexcept {
        return unsigned((key>>(shift-3u))&7u);
    }
    Ptr set(Ptr old,uint64_t key,uint32_t count) {
        if(!old) {if(count)++copies;return bucket(key,count);}
        if((key>>old->shift)!=old->prefix) {
            if(!count)return old;
            const uint64_t representative=old->prefix<<old->shift;
            const unsigned shift=unsigned((std::bit_width(key^representative)+2u)/3u*3u);
            auto n=std::make_shared<Node>();n->shift=shift;n->prefix=key>>shift;
            n->children[slot(representative,shift)]=old;
            n->children[slot(key,shift)]=bucket(key,count);
            n->count=old->count+count;copies+=2u;return n;
        }
        if(!old->shift) {
            if(old->count==count)return old;
            if(count)++copies;
            return bucket(key,count);
        }
        const unsigned k=slot(key,old->shift);
        auto child=set(old->children[k],key,count);
        if(child==old->children[k])return old;
        auto n=std::make_shared<Node>(*old);++copies;
        n->children[k]=std::move(child);n->count=0u;
        Ptr only;unsigned occupied=0u;
        for(const auto &c:n->children)if(c) {n->count+=c->count;only=c;++occupied;}
        if(occupied<=1u)return only;
        return n;
    }
    // Input is sorted 63-bit Morton keys, one per current instance block.
    bool update(const std::vector<uint64_t> &keys,const BasicBvhTopology *previous) {
        if(keys.empty()||keys.size()>limit||!std::is_sorted(keys.begin(),keys.end())||keys.back()>>63u)return false;
        runs.clear();edits=copies=0u;
        for(uint64_t key:keys) {
            if(!runs.empty()&&runs.back().first==key)++runs.back().second;
            else runs.emplace_back(key,1u);
        }
        root=previous?previous->root:Ptr{};
        const std::vector<Run> empty;
        const auto &prior=previous?previous->runs:empty;
        size_t i=0u,j=0u;
        while(i<prior.size()||j<runs.size()) {
            if(j==runs.size()||(i<prior.size()&&prior[i].first<runs[j].first)) {
                root=set(root,prior[i++].first,0u);++edits;
            } else if(i==prior.size()||runs[j].first<prior[i].first) {
                root=set(root,runs[j].first,runs[j].second);++j;++edits;
            } else {
                if(prior[i].second!=runs[j].second) {
                    root=set(root,runs[j].first,runs[j].second);++edits;
                }
                ++i;++j;
            }
        }
        return root&&root->count==keys.size();
    }
    struct Flat {uint32_t first{},count{},ordinal=invalid;};
    // Breadth-first materialization. A compressed branch may terminate
    // earlier than its siblings; each edge still advances exactly one GPU
    // queue level. Large same-key buckets are split into <=8-child nodes.
    void flatten(std::vector<Flat> &nodes,std::vector<std::pair<uint32_t,uint32_t>> &levels) const {
        nodes.clear();levels.clear();if(!root)return;
        struct Work {Ptr node;uint32_t begin,count;};
        std::vector<Work> work{{root,0u,root->count}};
        nodes.resize(1u);
        for(size_t begin=0u;begin<work.size();) {
            const size_t end=work.size();
            levels.emplace_back(uint32_t(begin),uint32_t(end-begin));
            for(size_t i=begin;i<end;++i) {
                const auto w=work[i];
                if(w.count==1u) {nodes[i].ordinal=w.begin;continue;}
                const uint32_t first=uint32_t(work.size());
                if(w.node&&w.node->shift) {
                    uint32_t cursor=w.begin;
                    for(const auto &child:w.node->children)if(child) {
                        work.push_back({child,cursor,child->count});cursor+=child->count;
                    }
                } else {
                    const uint32_t parts=std::min(8u,w.count);
                    uint32_t cursor=w.begin;
                    for(uint32_t k=0u;k<parts;++k) {
                        const uint32_t count=w.count/parts+uint32_t(k<w.count%parts);
                        work.push_back({{},cursor,count});cursor+=count;
                    }
                }
                nodes[i]={first,uint32_t(work.size())-first,invalid};
            }
            nodes.resize(work.size());begin=end;
        }
    }
};
