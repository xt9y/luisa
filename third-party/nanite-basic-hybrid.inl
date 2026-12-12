// Experimental hybrid visibility: small fully projectable triangle clusters
// are queued for a two-pass 32-bit compute raster. Keep software depth out
// of the hardware HZB until resolve; this only loses occlusion opportunities.
// Hardware handles voxel bricks, near-plane clusters and all queue overflow.
    const bool hybrid_enabled=compact_enabled&&env_enabled("NANITE_BASIC_HYBRID_RASTER");
    constexpr uint hybrid_limit=16384u;
    const uint hybrid_capacity=hybrid_enabled?std::min(hybrid_limit,compact_capacity):1u;
    auto hybrid_flags=scratch_buffer.operator()<uint>("hybrid_flags",hybrid_enabled?compact_capacity:1u);
    auto hybrid_count=scratch_buffer.operator()<uint>("hybrid_count",1u);
    auto hybrid_queue=scratch_buffer.operator()<uint2>("hybrid_queue",hybrid_capacity);
    auto hybrid_depth=scratch_buffer.operator()<uint>("hybrid_depth",hybrid_enabled?pixels:1u);
    auto hybrid_id=scratch_buffer.operator()<uint>("hybrid_id",hybrid_enabled?pixels:1u);
    auto hybrid_dispatch=scratch_indirect("hybrid_dispatch");
    auto compile_hybrid=[&](auto &&fn) {
        using Shader=decltype(gpu.compile<1>(fn));
        if(hybrid_enabled)return gpu.compile<1>(fn);
        return Shader{};
    };
    auto hybrid_eligible=[&](UInt cluster,Float4 bound,Float4 eye,Float4 fwd,Float4 right,Float4 up) {
        Float3 p=view_point(bound.xyz(),eye,fwd,right,up);
        Float r=bound.w;
        Float zmin=p.z-r;
        Bool eligible=(r>=0.f)&(r<FLT_MAX)&(zmin>eye.w*1.01f)&(p.z>0.f);
        if_(eligible,[&]{
            Float sx=float(width)*r*(1.f+abs(p.x/p.z))/(max(zmin,1.e-6f)*right.w);
            Float sy=float(height)*r*(1.f+abs(p.y/p.z))/(max(zmin,1.e-6f)*up.w);
            eligible=(sx<=8.f)&(sy<=8.f);
            if(voxel_selection)eligible=eligible&(voxel_meta->read(cluster)==INVALID);
        });
        return eligible;
    };
    auto hybrid_clear=compile_hybrid([&] {
        UInt i=dispatch_id().x;
        if_(i==0u,[&]{hybrid_count->write(0u,0u);});
        if_(i<pixels,[&]{hybrid_depth->write(i,FAR_DEPTH);hybrid_id->write(i,INVALID);});
    });
    auto hybrid_prepare=compile_hybrid([&](IndirectDispatchBufferVar args) {
        set_indirect_linear64(args,min(hybrid_count->read(0u),hybrid_capacity)*64u);
    });
    auto hybrid_raster=compile_hybrid([&](Bool depth_pass,Float4 eye,Float4 fwd,Float4 right,Float4 up,
        Float4 volume_center,Float4 volume_inv) {
        set_block_size(64u,1u,1u);
        UInt work=dispatch_id().x/64u;
        if_(work>=min(hybrid_count->read(0u),hybrid_capacity),[&]{return_();});
        UInt2 ref=hybrid_queue->read(work);
        UInt4 record=raster_list->read(ref.x);
        UInt page=pages.table->read(record.x);
        if_(page==INVALID,[&]{return_();});
        UInt slot=physical_instance(ref.y);
        Float4 r0=vis.transforms->read(slot*3u),r1=vis.transforms->read(slot*3u+1u),r2=vis.transforms->read(slot*3u+2u);
        auto word=[&](UInt index) {
            UInt4 value=pages.pool->read(index/4u);
            UInt component=index%4u;
            return ite(component==0u,value.x,ite(component==1u,value.y,ite(component==2u,value.z,value.w)));
        };
        UInt raw=(page+record.w)*WORDS_PER_CLUSTER;
        UInt packed=0u;
        if(pages.packed_geometry)packed=page*4u+word(page*4u+1u+record.w);
        auto channel=[&](uint c,UInt index) {
            UInt result=0u;
            if_(word(packed)==0u,[&]{
                result=word(packed+1u+(c/4u*LANES+index)*4u+c%4u);
            }).else_([&]{
                UInt header=packed+1u+c*3u;
                UInt base=word(header),width_bits=word(header+1u);
                result=base;
                if_(width_bits!=0u,[&]{
                    UInt bit=index*width_bits;
                    UInt address=packed+word(header+2u)+bit/32u;
                    UInt shift=bit%32u;
                    UInt value=word(address)>>shift;
                    if_(shift+width_bits>32u,[&]{value=value|(word(address+1u)<<(32u-shift));});
                    if_(width_bits<32u,[&]{value=value&((1u<<width_bits)-1u);});
                    result=base+value;
                });
            });
            return result;
        };
        auto vertex=[&](UInt index) {
            Float3 local=make_float3(0.f);
            if(pages.packed_geometry)local=make_float3(as<float>(channel(0u,index)),
                as<float>(channel(1u,index)),as<float>(channel(2u,index)));
            else {
                UInt4 value=pages.pool->read(raw+index);
                local=make_float3(as<float>(value.x),as<float>(value.y),as<float>(value.z));
            }
            return make_float3(dot(r0.xyz(),local)+r0.w,dot(r1.xyz(),local)+r1.w,dot(r2.xyz(),local)+r2.w);
        };
        auto edge=[](Float2 a,Float2 b,Float2 p) {
            return (b.x-a.x)*(p.y-a.y)-(b.y-a.y)*(p.x-a.x);
        };
        auto top_left=[](Float2 a,Float2 b,Float sign) {
            Float2 d=(b-a)*sign;
            return (d.y<0.f)|((d.y==0.f)&(d.x>0.f));
        };
        auto screen=[&](Float3 p) {
            return make_float2((p.x/(p.z*right.w)*.5f+.5f)*float(width),
                (.5f-p.y/(p.z*up.w)*.5f)*float(height));
        };
        UInt lane=dispatch_id().x%64u;
        for(uint part=0u;part<2u;++part) {
            UInt triangle=lane+part*64u;
            if_(triangle<record.z,[&]{
                UInt indices=0u;
                if(pages.packed_geometry)indices=channel(3u,triangle);
                else indices=pages.pool->read(raw+triangle).w;
                Float3 a=vertex(indices&255u),b=vertex((indices>>8u)&255u),c=vertex((indices>>16u)&255u);
                Float3 va=view_point(a,eye,fwd,right,up),vb=view_point(b,eye,fwd,right,up),vc=view_point(c,eye,fwd,right,up);
                if_((va.z>eye.w)&(vb.z>eye.w)&(vc.z>eye.w),[&]{
                    Float2 pa=screen(va),pb=screen(vb),pc=screen(vc);
                    Float area=edge(pa,pb,pc);
                    if_(abs(area)>1.e-12f,[&]{
                        Float sign=ite(area>0.f,1.f,-1.f);
                        Float2 lo=min(pa,min(pb,pc)),hi=max(pa,max(pb,pc));
                        Float2 extent=make_float2(float(width),float(height));
                        UInt2 begin=cast<uint2>(clamp(ceil(lo-.5f),make_float2(0.f),extent));
                        UInt2 end=cast<uint2>(clamp(floor(hi-.5f)+1.f,make_float2(0.f),extent));
                        for(auto y:dynamic_range(begin.y,end.y))for(auto x:dynamic_range(begin.x,end.x)) {
                            Float2 p=make_float2(cast<float>(x)+.5f,cast<float>(y)+.5f);
                            Float ea=edge(pb,pc,p)*sign,eb=edge(pc,pa,p)*sign,ec=edge(pa,pb,p)*sign;
                            Bool inside=((ea>0.f)|((ea==0.f)&top_left(pb,pc,sign)))&
                                ((eb>0.f)|((eb==0.f)&top_left(pc,pa,sign)))&
                                ((ec>0.f)|((ec==0.f)&top_left(pa,pb,sign)));
                            if_(inside,[&]{
                                Float wa=ea/va.z,wb=eb/vb.z,wc=ec/vc.z;
                                Float inverse=wa+wb+wc;
                                Float z=abs(area)/inverse;
                                Float3 world=(a*wa+b*wb+c*wc)/inverse;
                                Float3 q=(world-volume_center.xyz())*volume_inv.xyz();
                                if_((z>eye.w)&(z<FLT_MAX)&(dot(q,q)<=1.f),[&]{
                                    UInt pixel=y*width+x,depth_bits=as<uint>(z);
                                    if_(depth_pass,[&]{hybrid_depth->atomic(pixel).fetch_min(depth_bits);})
                                    .else_([&]{
                                        if_(hybrid_depth->read(pixel)==depth_bits,[&]{
                                            hybrid_id->atomic(pixel).fetch_min(ref.x*LANES+triangle);
                                        });
                                    });
                                });
                            });
                        }
                    });
                });
            });
        }
    });
    auto hybrid_resolve=compile_hybrid([&] {
        UInt i=dispatch_id().x;
        UInt4 hardware=target->read(make_uint2(i%width,i/width));
        UInt id=hybrid_id->read(i),z=hybrid_depth->read(i);
        Bool software=(id!=INVALID)&(z<hardware.y);
        vis.id->write(i,ite(software,id,hardware.x));
        vis.depth->write(i,ite(software,z,hardware.y));
    });
    const auto hybrid_resources=std::tuple{hybrid_flags,hybrid_count,hybrid_queue,hybrid_depth,hybrid_id,hybrid_dispatch};
    if(hybrid_enabled)std::fprintf(stderr,"[basic-hybrid] software queue: %u small clusters, exact hardware overflow fallback\n",hybrid_capacity);
