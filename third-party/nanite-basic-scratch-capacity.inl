// A bounded capacity policy for variable-size frame scratch storage.
// Readbacks and dispatches use logical counts, never spare capacity.
struct BasicScratchCapacity {
    static constexpr size_t budget=4u*1024u*1024u;
    static size_t choose(size_t count,size_t previous,size_t stride,size_t spare,bool grow) noexcept {
        if(!grow||!stride||!count)return count;
        if(previous>=count&&previous-count<=spare/stride&&previous-count<=count)
            return previous;
        const size_t extra=std::min(count/4u,spare/stride);
        if(extra>std::numeric_limits<size_t>::max()-count)return count;
        return count+extra;
    }
};
