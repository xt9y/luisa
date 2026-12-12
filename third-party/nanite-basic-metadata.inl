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
    template<class T> lcompute::Buffer<T> get(const char *name,
        lcompute::Device &gpu,lcompute::Stream &stream,const std::vector<T> &values,
        const BasicMetadataCache *previous) {
        static_assert(std::is_trivially_copyable_v<T>);
        const size_t size=values.size()*sizeof(T);
        require(entries.find(name)==entries.end(),"Duplicate immutable basic table name");
        // Small bounded CPU mirrors permit exact equality rather than
        // relying on fingerprints. Tables beyond the cap use normal uploads.
        if(!size||size>budget-bytes) {
            uploaded_bytes+=size;
            return upload(gpu,stream,values);
        }
        std::shared_ptr<Table<T>> table;
        if(previous) {
            auto it=previous->entries.find(name);
            if(it!=previous->entries.end()&&it->second.type==type_tag<T>()) {
                auto old=std::static_pointer_cast<Table<T>>(it->second.data);
                if(old->bytes.size()==values.size()&&
                   std::memcmp(old->bytes.data(),values.data(),size)==0)
                    table=std::move(old);
            }
        }
        if(table) {
            retained_bytes+=size;++retained_tables;
        } else {
            auto buffer=upload(gpu,stream,values);
            table=std::make_shared<Table<T>>(values,std::move(buffer));
            uploaded_bytes+=size;
        }
        entries.emplace(name,Entry{type_tag<T>(),table});
        bytes+=size;
        return table->buffer;
    }
};
