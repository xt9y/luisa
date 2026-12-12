#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

// Lossless GPU-random-access encoding of the existing 128+128 uint4 cluster.
// All eight uint32 channels retain their exact bits, including positions,
// packed local triangle indices, normals, UVs and vertex/voxel flags.
namespace nanite_packed {
inline constexpr uint32_t lanes=128u,channels=8u,raw_words=1024u;
inline constexpr uint32_t packed_header=1u+channels*3u;
inline constexpr uint64_t worst_units(uint32_t count) {
    return (uint64_t(count)*(raw_words+2u)+4u)/4u;
}
inline uint32_t channel_value(std::span<const uint32_t> raw,uint32_t channel,uint32_t index) {
    return raw[(channel/4u*lanes+index)*4u+channel%4u];
}
inline std::vector<uint32_t> encode(std::span<const uint32_t> raw,uint32_t count) {
    if(!count||raw.size()!=uint64_t(count)*raw_words||
        worst_units(count)>std::numeric_limits<uint32_t>::max()/4u)
        throw std::runtime_error("Invalid packed page source");
    std::vector<uint32_t> result;
    result.reserve(size_t(worst_units(count)*4u));
    result.resize(size_t(count)+1u);
    result[0]=count;
    for(uint32_t c=0;c<count;++c) {
        const auto src=raw.subspan(size_t(c)*raw_words,raw_words);
        std::array<uint32_t,channels> base{},width{},offset{};
        uint32_t size=packed_header;
        for(uint32_t ch=0;ch<channels;++ch) {
            uint32_t lo=channel_value(src,ch,0),hi=lo;
            for(uint32_t i=1;i<lanes;++i) {
                const uint32_t v=channel_value(src,ch,i);
                lo=std::min(lo,v);hi=std::max(hi,v);
            }
            base[ch]=lo;width[ch]=std::bit_width(hi-lo);offset[ch]=size;
            size+=4u*width[ch];
        }
        const size_t start=result.size();
        result[1u+c]=uint32_t(start);
        if(size>=raw_words+1u) {
            result.push_back(0u);
            result.insert(result.end(),src.begin(),src.end());
            continue;
        }
        result.resize(start+size,0u);
        result[start]=1u;
        for(uint32_t ch=0;ch<channels;++ch) {
            const uint32_t w=width[ch],off=offset[ch];
            result[start+1u+ch*3u]=base[ch];
            result[start+2u+ch*3u]=w;
            result[start+3u+ch*3u]=off;
            if(!w)continue;
            for(uint32_t i=0;i<lanes;++i) {
                const uint32_t bit=i*w;
                const uint32_t index=bit/32u,shift=bit%32u;
                const uint64_t bits=uint64_t(channel_value(src,ch,i)-base[ch])<<shift;
                result[start+off+index]|=uint32_t(bits);
                if(shift+w>32u)result[start+off+index+1u]|=uint32_t(bits>>32u);
            }
        }
    }
    result.resize((result.size()+3u)&~size_t(3u),0u);
    if(result.size()/4u>worst_units(count))throw std::runtime_error("Packed page size exceeded bound");
    return result;
}
inline uint32_t decode_channel(std::span<const uint32_t> page,uint32_t cluster,
                               uint32_t channel,uint32_t index) {
    if(page.empty()||cluster>=page[0]||channel>=channels||index>=lanes||
        uint64_t(1)+cluster>=page.size())throw std::runtime_error("Invalid packed page address");
    const size_t start=page[1u+cluster];
    if(start>=page.size())throw std::runtime_error("Invalid packed cluster offset");
    if(page[start]==0u) {
        const size_t at=start+1u+(channel/4u*lanes+index)*4u+channel%4u;
        if(at>=page.size())throw std::runtime_error("Invalid raw cluster address");
        return page[at];
    }
    if(page[start]!=1u||packed_header>page.size()-start)throw std::runtime_error("Invalid packed cluster header");
    const uint32_t base=page[start+1u+channel*3u],w=page[start+2u+channel*3u],off=page[start+3u+channel*3u];
    if(w>32u||off<packed_header)throw std::runtime_error("Invalid packed channel");
    if(!w)return base;
    const uint32_t bit=index*w,shift=bit%32u;
    const size_t at=start+off+bit/32u;
    if(at>=page.size())throw std::runtime_error("Invalid packed word address");
    uint32_t value=page[at]>>shift;
    if(shift+w>32u) {
        if(at+1u>=page.size())throw std::runtime_error("Invalid packed word pair");
        value|=page[at+1u]<<(32u-shift);
    }
    if(w<32u)value&=(uint32_t(1u)<<w)-1u;
    return base+value;
}
}
