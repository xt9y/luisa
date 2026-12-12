// Bounded upload staging owned by the setup call. Shader compilation
// only needs resource handles, so metadata uploads may be grouped until
// the initialized renderer is ready for publication.
struct BasicSetupUploads {
    lcompute::Device &gpu;
    lcompute::Stream &stream;
    bool enabled;
    static constexpr size_t budget=8u*1024u*1024u;
    size_t staged_bytes{},peak_bytes{},batches{},commands_count{};
    std::vector<std::function<void(lcompute::CommandList &)>> pending;
    BasicSetupUploads(lcompute::Device &d,lcompute::Stream &s,bool use):
        gpu(d),stream(s),enabled(use) {}
    BasicSetupUploads(const BasicSetupUploads &)=delete;
    ~BasicSetupUploads() {flush();}
    void flush() noexcept {
        if(pending.empty())return;
        lcompute::CommandList commands;
        commands.reserve(pending.size(),0u);
        for(const auto &append:pending)append(commands);
        stream << std::move(commands.commit()) << lcompute::synchronize();
        commands_count+=pending.size();++batches;
        pending.clear();staged_bytes=0u;
    }
    template<class T> lcompute::Buffer<T> get(const std::vector<T> &values) {
        const size_t size=values.size()*sizeof(T);
        if(!enabled||!size||size>budget) {
            flush();
            return upload(gpu,stream,values);
        }
        if(size>budget-staged_bytes)flush();
        auto buffer=gpu.create_buffer<T>(values.size());
        auto data=std::make_shared<std::vector<T>>(values);
        // Keep both the source bytes and a buffer handle alive through
        // synchronization, including if setup unwinds with an exception.
        pending.emplace_back([buffer,data](lcompute::CommandList &commands) {
            commands << buffer.copy_from(data->data());
        });
        staged_bytes+=size;peak_bytes=std::max(peak_bytes,staged_bytes);
        return buffer;
    }
};
