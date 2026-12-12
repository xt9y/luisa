// Bounded CPU-side dependency graph for adaptive cluster DAG pages.
// Depth increases from fine groups toward coarse groups.
struct BasicPageDependencies {
    struct Node { uint depth{}; std::vector<uint> parents; };
    std::map<uint,Node> nodes;
    std::vector<uint> fine_to_coarse;
    size_t links{};
    static constexpr size_t node_limit=4096u,link_limit=32768u;
    bool add(uint page,uint depth) {
        auto [it,inserted]=nodes.try_emplace(page);
        it->second.depth=std::max(it->second.depth,depth);
        return nodes.size()<=node_limit;
    }
    bool link(uint child,uint parent) {
        // Several DAG groups may be packed into one page. A same-page
        // dependency is already satisfied whenever that page is resident.
        if(child==parent)return true;
        auto &v=nodes.at(child).parents;
        if(std::find(v.begin(),v.end(),parent)==v.end()) {
            v.push_back(parent);++links;
        }
        return links<=link_limit;
    }
    bool finalize() {
        fine_to_coarse.clear();
        fine_to_coarse.reserve(nodes.size());
        for(const auto &[id,n]:nodes) {
            for(uint parent:n.parents) {
                auto p=nodes.find(parent);
                if(p==nodes.end()||p->second.depth<=n.depth)return false;
            }
            fine_to_coarse.push_back(id);
        }
        std::sort(fine_to_coarse.begin(),fine_to_coarse.end(),[&](uint a,uint b){
            const auto da=nodes.at(a).depth,db=nodes.at(b).depth;
            return da==db?a<b:da<db;
        });
        return true;
    }
    uint depth(uint page) const noexcept {
        auto it=nodes.find(page);
        return it==nodes.end()?0u:it->second.depth;
    }
    size_t propagate(std::vector<uint> &ranks,std::vector<uint> &requested) const {
        size_t updates=0u;
        for(uint child:fine_to_coarse) {
            const uint rank=ranks[child];
            if(!rank)continue;
            for(uint parent:nodes.at(child).parents)if(ranks[parent]<rank) {
                if(!ranks[parent])requested.push_back(parent);
                ranks[parent]=rank;
                ++updates;
            }
        }
        return updates;
    }
};
