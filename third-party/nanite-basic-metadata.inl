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
    static constexpr size_t slack_budget=4u*1024u*1024u;
    std::map<std::string,Entry> entries;
    size_t bytes{},retained_bytes{},uploaded_bytes{},retained_tables{};
    size_t patched_tables{},patched_bytes{},patch_commands{},slack_bytes{},resized_tables{};
    const BasicMetadataCache *patch_source{};
    std::vector<std::function<void(lcompute::CommandList &)>> pending;

    struct PatchPlan {
        bool reusable{};
        std::vector<std::pair<size_t,size_t>> ranges;
    };
    // Fixed-size comparison blocks bound CPU work and copy command fanout.
    // Appended blocks must be uploaded even if their backing bytes happen to
    // contain old values. Truncated tails are outside the logical ranges.
    template<class T> static PatchPlan plan(
        const std::vector<T> &old,const std::vector<T> &next,size_t capacity,bool resize) {
        PatchPlan result;
        if(next.empty()||next.size()>capacity||(!resize&&old.size()!=next.size()))return result;
        constexpr size_t block=std::max<size_t>(1u,256u/sizeof(T));
        size_t changed=0u;
        for(size_t i=0u;i<next.size();) {
            const size_t count=std::min(block,next.size()-i);
            if(i+count>old.size()||std::memcmp(old.data()+i,next.data()+i,count*sizeof(T))!=0) {
                changed+=count;
                auto &spans=result.ranges;
                if(!spans.empty()&&spans.back().first+spans.back().second==i)
                    spans.back().second+=count;
                else spans.emplace_back(i,count);
                if(spans.size()>128u||changed>next.size()/2u)return {};
            }
            i+=count;
        }
        result.reusable=true;
        return result;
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
        const BasicMetadataCache *previous,bool allow_patch=false,BasicSetupUploads *batch=nullptr,
        bool allow_resize=false) {
        static_assert(std::is_trivially_copyable_v<T>);
        const size_t size=values.size()*sizeof(T);
        auto create=[&](size_t capacity) {
            if(batch)return batch->get(values,capacity);
            if(capacity<=values.size()||values.empty())return upload(gpu,stream,values);
            auto buffer=gpu.create_buffer<T>(capacity);
            stream << buffer.view(0u,values.size()).copy_from(values.data()) << lcompute::synchronize();
            return buffer;
        };
        require(entries.find(name)==entries.end(),"Duplicate immutable basic table name");
        // Small bounded CPU mirrors permit exact equality rather than
        // relying on fingerprints. Tables beyond the cap use normal uploads.
        if(!size||size>budget-bytes) {
            uploaded_bytes+=size;
            return create(values.size());
        }
        std::shared_ptr<Table<T>> table;
        bool patched=false;
        if(previous) {
            auto it=previous->entries.find(name);
            if(it!=previous->entries.end()&&it->second.type==type_tag<T>()) {
                auto old=std::static_pointer_cast<Table<T>>(it->second.data);
                const size_t capacity=old->buffer.size();
                const bool fits=capacity>=values.size()&&
                    (capacity-values.size())<=(slack_budget-slack_bytes)/sizeof(T);
                const bool same=old->bytes.size()==values.size()&&
                    std::memcmp(old->bytes.data(),values.data(),size)==0;
                if(fits&&same)table=std::move(old);
                else if(fits&&allow_patch&&
                    (old->bytes.size()==values.size()||(allow_resize&&values.size()>=capacity/2u))) {
                    auto update=plan(old->bytes,values,capacity,allow_resize);
                    if(update.reusable) {
                        table=std::make_shared<Table<T>>(values,old->buffer);
                        if(old->bytes.size()!=values.size())++resized_tables;
                        auto &spans=update.ranges;
                        if(!spans.empty()) {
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
        }
        if(table) {
            if(!patched){retained_bytes+=size;++retained_tables;}
        } else {
            const size_t spare=allow_patch&&allow_resize?
                std::min(std::max(size_t(1u),values.size()/4u),(slack_budget-slack_bytes)/sizeof(T)):0u;
            auto buffer=create(values.size()+spare);
            table=std::make_shared<Table<T>>(values,std::move(buffer));
            uploaded_bytes+=size;
        }
        entries.emplace(name,Entry{type_tag<T>(),table});
        bytes+=size;
        slack_bytes+=(table->buffer.size()-values.size())*sizeof(T);
        return table->buffer;
    }
};
