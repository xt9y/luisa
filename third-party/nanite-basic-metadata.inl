// Snapshot-local directory of immutable GPU tables. A successor can share
// an exact table without reading back GPU memory or retaining old scenes.
struct BasicMetadataCache {
    struct Entry {
        const void *type;
        std::shared_ptr<void> data;
    };
    template<class T> struct Table {
        std::vector<T> bytes;
        lcompute::Buffer<T> buffer;
        Table(const std::vector<T> &values,lcompute::Buffer<T> b):
            bytes(values),buffer(std::move(b)) {}
    };
    template<class T> static const void *type_tag() noexcept {
        static const char tag=0;
        return &tag;
    }
    static constexpr size_t budget=8u*1024u*1024u;
    std::map<std::string,Entry> entries;
    size_t bytes{},retained_bytes{},uploaded_bytes{},retained_tables{};
    size_t patched_tables{},patched_bytes{},patch_commands{};
    const BasicMetadataCache *patch_source{};
    std::vector<std::function<void(lcompute::CommandList &)>> pending;

    // Fixed-size comparison blocks bound CPU work and copy command fanout.
    // Replacing a table is cheaper when most blocks changed.
    template<class T> static std::vector<std::pair<size_t,size_t>> plan(
        const std::vector<T> &old,const std::vector<T> &next) {
        std::vector<std::pair<size_t,size_t>> spans;
        if(old.size()!=next.size()||next.empty())return spans;
        constexpr size_t block=std::max<size_t>(1u,256u/sizeof(T));
        size_t changed=0u;
        for(size_t i=0u;i<next.size();) {
            const size_t count=std::min(block,next.size()-i);
            if(std::memcmp(old.data()+i,next.data()+i,count*sizeof(T))!=0) {
                changed+=count;
                if(!spans.empty()&&spans.back().first+spans.back().second==i)
                    spans.back().second+=count;
                else spans.emplace_back(i,count);
                if(spans.size()>128u||changed>next.size()/2u)return {};
            }
            i+=count;
        }
        return spans;
    }
    void publish(lcompute::Stream &stream,const BasicMetadataCache *source) {
        if(pending.empty())return;
        require(source&&source==patch_source,"Incorrect previous metadata generation");
        lcompute::CommandList commands;
        commands.reserve(patch_commands,0u);
        for(const auto &append:pending)append(commands);
        stream << std::move(commands.commit());
        // The new directory retains every patch source vector until
        // renderer retirement (after the runtime stream fence).
        pending.clear();patch_source=nullptr;
    }
    template<class T> lcompute::Buffer<T> get(const char *name,
        lcompute::Device &gpu,lcompute::Stream &stream,const std::vector<T> &values,
        const BasicMetadataCache *previous,bool allow_patch=false,BasicSetupUploads *batch=nullptr) {
        static_assert(std::is_trivially_copyable_v<T>);
        const size_t size=values.size()*sizeof(T);
        auto create=[&]{return batch?batch->get(values):upload(gpu,stream,values);};
        require(entries.find(name)==entries.end(),"Duplicate immutable basic table name");
        // Small bounded CPU mirrors permit exact equality rather than
        // relying on fingerprints. Tables beyond the cap use normal uploads.
        if(!size||size>budget-bytes) {
            uploaded_bytes+=size;
            return create();
        }
        std::shared_ptr<Table<T>> table;
        bool patched=false;
        if(previous) {
            auto it=previous->entries.find(name);
            if(it!=previous->entries.end()&&it->second.type==type_tag<T>()) {
                auto old=std::static_pointer_cast<Table<T>>(it->second.data);
                if(old->bytes.size()==values.size()&&
                   std::memcmp(old->bytes.data(),values.data(),size)==0)
                    table=std::move(old);
                else if(allow_patch&&old->bytes.size()==values.size()) {
                    auto spans=plan(old->bytes,values);
                    if(!spans.empty()) {
                        table=std::make_shared<Table<T>>(values,old->buffer);
                        patch_source=previous;
                        patch_commands+=spans.size();
                        size_t cost=0u;
                        for(auto [first,count]:spans)cost+=count*sizeof(T);
                        patched_bytes+=cost;uploaded_bytes+=cost;
                        retained_bytes+=size-cost;++patched_tables;
                        pending.emplace_back([table,spans=std::move(spans)](lcompute::CommandList &commands) {
                            for(auto [first,count]:spans)
                                commands << table->buffer.view(first,count).copy_from(table->bytes.data()+first);
                        });
                        patched=true;
                    }
                }
            }
        }
        if(table) {
            if(!patched){retained_bytes+=size;++retained_tables;}
        } else {
            auto buffer=create();
            table=std::make_shared<Table<T>>(values,std::move(buffer));
            uploaded_bytes+=size;
        }
        entries.emplace(name,Entry{type_tag<T>(),table});
        bytes+=size;
        return table->buffer;
    }
};
