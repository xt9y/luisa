// Scene-independent compact visibility and hybrid software raster kernels.
static auto acquire_basic_compact_visibility_programs(lcompute::Device &gpu,bool enabled,uint width,uint height,uint mip_count,bool persistent_instances,bool voxel_selection,bool hybrid_enabled) {
    using namespace lcompute;
    
    auto build=[&] {
        auto compact_emit=gpu.compile<1>([&](BufferVar<uint> compact_count,
                BufferVar<uint2> compact_queue,
                BufferVar<uint> compact_histogram,
                BufferVar<uint> hybrid_count,
                BufferVar<uint2> hybrid_queue,
                BufferVar<uint> hybrid_flags,
                BufferVar<uint> voxel_meta,
                BufferVar<uint> transform_slots,
                BufferVar<float4> transforms,
                BufferVar<float> instance_scales,
                BufferVar<uint4> mip_info,
                BufferVar<uint> hzb,
                BufferVar<uint4> raster_list,
                BufferVar<float4> compact_bounds,
                UInt compact_capacity,
                UInt hybrid_capacity,
                BufferVar<uint> raster_args,
                BufferVar<uint2> compact_ranges,
                BufferVar<uint4> raster_batch_meta,
                BufferVar<uint> instance_ids,
                BufferVar<uint> compact_deferred_count,
                BufferVar<uint2> compact_deferred,
                UInt raster_batch_count,
                Float4 eye,Float4 fwd,Float4 right,Float4 up,
            Float4 volume_center,Float4 volume_inv,Bool current_hzb,Bool historical,
            Float4 previous_eye,Float4 previous_fwd,Float4 previous_right,Float4 previous_up) {
            auto physical_instance=[&](UInt id)->UInt {
                if(persistent_instances)return transform_slots->read(id);
                return id;
            };
            auto hidden_by_hzb=[&](Float4 b,Float4 eye,Float4 fwd,Float4 right,Float4 up) {
                Float3 p=view_point(b.xyz(),eye,fwd,right,up);
                Float nearz=p.z-b.w,farz=p.z+b.w;
                Bool hidden=false;
                if_(nearz>eye.w,[&]{
                    Float xmin=p.x-b.w,xmax=p.x+b.w,ymin=p.y-b.w,ymax=p.y+b.w;
                    Float l=min(xmin/nearz,xmin/farz)/right.w;
                    Float r=max(xmax/nearz,xmax/farz)/right.w;
                    Float bottom=min(ymin/nearz,ymin/farz)/up.w;
                    Float top=max(ymax/nearz,ymax/farz)/up.w;
                    Float2 lo=make_float2((l*.5f+.5f)*float(width),(.5f-top*.5f)*float(height));
                    Float2 hi=make_float2((r*.5f+.5f)*float(width),(.5f-bottom*.5f)*float(height));
                    if_((lo.x>=0.f)&(lo.y>=0.f)&(hi.x<=float(width))&(hi.y<=float(height)),[&]{
                        UInt2 a=cast<uint2>(clamp(floor(lo)-1.f,make_float2(0.f),
                            make_float2(float(width-1u),float(height-1u))));
                        UInt2 z=cast<uint2>(clamp(ceil(hi)+1.f,make_float2(0.f),
                            make_float2(float(width-1u),float(height-1u))));
                        UInt extent=max(z.x-a.x,z.y-a.y)+1u;
                        UInt level=0u;
                        for(auto j:dynamic_range(1u,mip_count)) {
                            if_(mip_info->read(level).w<extent,[&]{level=j;});
                        }
                        UInt4 mip=mip_info->read(level);
                        UInt2 first=a/mip.w,last=z/mip.w;
                        UInt farthest=0u;
                        for(auto y:dynamic_range(first.y,last.y+1u))
                            for(auto x:dynamic_range(first.x,last.x+1u))
                                farthest=max(farthest,hzb->read(mip.x+y*mip.y+x));
                        hidden=nearz>as<float>(farthest)+max(nearz*1.e-4f,eye.w*1.e-3f);
                    });
                });
                return hidden;
            };
            auto in_render_volume=basic_in_render_volume;
            auto dag_world_bound=[&](Float4 local,UInt id) {
                UInt slot=physical_instance(id);
                Float4 r0=transforms->read(slot*3u);
                Float4 r1=transforms->read(slot*3u+1u);
                Float4 r2=transforms->read(slot*3u+2u);
                Float4 bound=transformed_sphere(local,r0,r1,r2,instance_scales->read(physical_instance(id)));
                Float3 c=abs(local.xyz());
                Float m=max(max(dot(abs(r0.xyz()),c)+abs(r0.w),
                    dot(abs(r1.xyz()),c)+abs(r1.w)),dot(abs(r2.xyz()),c)+abs(r2.w));
                return make_float4(bound.x,bound.y,bound.z,bound.w+1.e-4f+1.e-5f*max(m,bound.w));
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
            auto emit_compact_cluster=[&](UInt cluster,UInt id,UInt triangles,Float4 bound,Float4 eye,Float4 fwd,Float4 right,Float4 up) {
                UInt slot=compact_count->atomic(0u).fetch_add(1u);
                if_(slot<compact_capacity,[&]{
                    compact_queue->write(slot,make_uint2(cluster,id));
                    Bool software=false;
                    if(hybrid_enabled) {
                        if_(hybrid_eligible(cluster,bound,eye,fwd,right,up)&(hybrid_count->read(0u)<hybrid_capacity),[&]{
                            UInt offset=hybrid_count->atomic(0u).fetch_add(1u);
                            if_(offset<hybrid_capacity,[&]{
                                hybrid_queue->write(offset,make_uint2(cluster,id));software=true;
                            });
                        });
                        hybrid_flags->write(slot,cast<uint>(software));
                    }
                    if_(!software,[&]{compact_histogram->atomic((triangles-1u)/4u).fetch_add(1u);});
                });
            };
            set_block_size(64u,1u,1u);
            UInt batch=dispatch_id().x/64u;
            if_(batch>=raster_batch_count,[&]{return_();});
            UInt n=raster_args->read(batch*4u+1u);
            if_(n==0u,[&]{return_();});
            UInt2 cr=compact_ranges->read(batch);
            UInt4 meta=raster_batch_meta->read(batch);
            UInt lane=dispatch_id().x%64u;
            for(auto j:dynamic_range(cr.y)) {
                UInt cluster=cr.x+j;
                UInt4 record=raster_list->read(cluster);
                Float4 local=compact_bounds->read(cluster);
                for(auto block:dynamic_range(n/64u+cast<uint>((n%64u)!=0u))) {
                    UInt index=block*64u+lane;
                    if_(index<n,[&]{
                        UInt id=instance_ids->read(meta.y+index);
                        Float4 bound=dag_world_bound(local,id);
                        Bool keep=true;
                        if_((bound.w>=0.f)&(bound.w<FLT_MAX),[&]{
                            keep=in_render_volume(bound,volume_center,volume_inv)&in_frustum(bound,eye,fwd,right,up);
                            if_(keep&current_hzb,[&]{
                                keep=!hidden_by_hzb(bound,eye,fwd,right,up);
                            });
                        });
                        if_(keep,[&]{
                            Bool defer=false;
                            if_(historical&(bound.w>=0.f)&(bound.w<FLT_MAX),[&]{
                                defer=hidden_by_hzb(bound,previous_eye,previous_fwd,previous_right,previous_up);
                            });
                            if_(defer,[&]{
                                UInt slot=compact_deferred_count->atomic(0u).fetch_add(1u);
                                if_(slot<compact_capacity,[&]{compact_deferred->write(slot,make_uint2(cluster,id));});
                            }).else_([&]{emit_compact_cluster(cluster,id,record.z,bound,eye,fwd,right,up);});
                        });
                    });
                }
            }
        });
        auto compact_recover=gpu.compile<1>([&](BufferVar<uint> compact_count,
                BufferVar<uint2> compact_queue,
                BufferVar<uint> compact_histogram,
                BufferVar<uint> hybrid_count,
                BufferVar<uint2> hybrid_queue,
                BufferVar<uint> hybrid_flags,
                BufferVar<uint> voxel_meta,
                BufferVar<uint> transform_slots,
                BufferVar<float4> transforms,
                BufferVar<float> instance_scales,
                BufferVar<uint4> mip_info,
                BufferVar<uint> hzb,
                BufferVar<uint4> raster_list,
                BufferVar<float4> compact_bounds,
                UInt compact_capacity,
                UInt hybrid_capacity,
                BufferVar<uint> compact_recovery_count,
                BufferVar<uint2> compact_deferred,
                Float4 eye,Float4 fwd,Float4 right,Float4 up) {
            auto physical_instance=[&](UInt id)->UInt {
                if(persistent_instances)return transform_slots->read(id);
                return id;
            };
            auto hidden_by_hzb=[&](Float4 b,Float4 eye,Float4 fwd,Float4 right,Float4 up) {
                Float3 p=view_point(b.xyz(),eye,fwd,right,up);
                Float nearz=p.z-b.w,farz=p.z+b.w;
                Bool hidden=false;
                if_(nearz>eye.w,[&]{
                    Float xmin=p.x-b.w,xmax=p.x+b.w,ymin=p.y-b.w,ymax=p.y+b.w;
                    Float l=min(xmin/nearz,xmin/farz)/right.w;
                    Float r=max(xmax/nearz,xmax/farz)/right.w;
                    Float bottom=min(ymin/nearz,ymin/farz)/up.w;
                    Float top=max(ymax/nearz,ymax/farz)/up.w;
                    Float2 lo=make_float2((l*.5f+.5f)*float(width),(.5f-top*.5f)*float(height));
                    Float2 hi=make_float2((r*.5f+.5f)*float(width),(.5f-bottom*.5f)*float(height));
                    if_((lo.x>=0.f)&(lo.y>=0.f)&(hi.x<=float(width))&(hi.y<=float(height)),[&]{
                        UInt2 a=cast<uint2>(clamp(floor(lo)-1.f,make_float2(0.f),
                            make_float2(float(width-1u),float(height-1u))));
                        UInt2 z=cast<uint2>(clamp(ceil(hi)+1.f,make_float2(0.f),
                            make_float2(float(width-1u),float(height-1u))));
                        UInt extent=max(z.x-a.x,z.y-a.y)+1u;
                        UInt level=0u;
                        for(auto j:dynamic_range(1u,mip_count)) {
                            if_(mip_info->read(level).w<extent,[&]{level=j;});
                        }
                        UInt4 mip=mip_info->read(level);
                        UInt2 first=a/mip.w,last=z/mip.w;
                        UInt farthest=0u;
                        for(auto y:dynamic_range(first.y,last.y+1u))
                            for(auto x:dynamic_range(first.x,last.x+1u))
                                farthest=max(farthest,hzb->read(mip.x+y*mip.y+x));
                        hidden=nearz>as<float>(farthest)+max(nearz*1.e-4f,eye.w*1.e-3f);
                    });
                });
                return hidden;
            };
            auto dag_world_bound=[&](Float4 local,UInt id) {
                UInt slot=physical_instance(id);
                Float4 r0=transforms->read(slot*3u);
                Float4 r1=transforms->read(slot*3u+1u);
                Float4 r2=transforms->read(slot*3u+2u);
                Float4 bound=transformed_sphere(local,r0,r1,r2,instance_scales->read(physical_instance(id)));
                Float3 c=abs(local.xyz());
                Float m=max(max(dot(abs(r0.xyz()),c)+abs(r0.w),
                    dot(abs(r1.xyz()),c)+abs(r1.w)),dot(abs(r2.xyz()),c)+abs(r2.w));
                return make_float4(bound.x,bound.y,bound.z,bound.w+1.e-4f+1.e-5f*max(m,bound.w));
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
            auto emit_compact_cluster=[&](UInt cluster,UInt id,UInt triangles,Float4 bound,Float4 eye,Float4 fwd,Float4 right,Float4 up) {
                UInt slot=compact_count->atomic(0u).fetch_add(1u);
                if_(slot<compact_capacity,[&]{
                    compact_queue->write(slot,make_uint2(cluster,id));
                    Bool software=false;
                    if(hybrid_enabled) {
                        if_(hybrid_eligible(cluster,bound,eye,fwd,right,up)&(hybrid_count->read(0u)<hybrid_capacity),[&]{
                            UInt offset=hybrid_count->atomic(0u).fetch_add(1u);
                            if_(offset<hybrid_capacity,[&]{
                                hybrid_queue->write(offset,make_uint2(cluster,id));software=true;
                            });
                        });
                        hybrid_flags->write(slot,cast<uint>(software));
                    }
                    if_(!software,[&]{compact_histogram->atomic((triangles-1u)/4u).fetch_add(1u);});
                });
            };
            set_block_size(64u,1u,1u);
            UInt i=dispatch_id().x;
            if_(i>=compact_recovery_count->read(0u),[&]{return_();});
            UInt2 ref=compact_deferred->read(i);
            Float4 bound=dag_world_bound(compact_bounds->read(ref.x),ref.y);
            Bool keep=true;
            if_((bound.w>=0.f)&(bound.w<FLT_MAX),[&]{
                keep=!hidden_by_hzb(bound,eye,fwd,right,up);
            });
            if_(keep,[&]{emit_compact_cluster(ref.x,ref.y,raster_list->read(ref.x).z,bound,eye,fwd,right,up);});
            // Recovery output cannot overflow: it is a subset of a successfully
            // admitted deferred queue. Initial overflow already drew everything.
        });
        return std::tuple{compact_emit,compact_recover};
    };
    using Programs=decltype(build());
    using Key=std::tuple<lcompute::Device *,uint,uint,uint,bool,bool,bool>;
    static std::mutex mutex;
    static std::map<Key,std::weak_ptr<Programs>> cache;
    if(!enabled)return std::shared_ptr<Programs>{};
    if(!env_enabled("NANITE_BASIC_RETAIN_METADATA")&&!env_enabled("NANITE_BASIC_RETAIN_HIERARCHY_PROGRAMS"))
        return std::make_shared<Programs>(build());
    const Key key{&gpu,width,height,mip_count,persistent_instances,voxel_selection,hybrid_enabled};
    std::lock_guard lock(mutex);
    for(auto it=cache.begin();it!=cache.end();) {
        if(it->second.expired())it=cache.erase(it);else ++it;
    }
    if(auto it=cache.find(key);it!=cache.end())
        if(auto programs=it->second.lock())return programs;
    auto programs=std::make_shared<Programs>(build());
    cache[key]=programs;
    return programs;
}

static auto acquire_basic_hybrid_programs(lcompute::Device &gpu,bool enabled,uint width,uint height,bool persistent_instances,bool packed_geometry) {
    using namespace lcompute;
    const uint pixels=width*height;
    auto build=[&] {
        auto hybrid_clear=gpu.compile<1>([&](BufferVar<uint> hybrid_count,
                BufferVar<uint> hybrid_depth,
                BufferVar<uint> hybrid_id) {
    
            UInt i=dispatch_id().x;
            if_(i==0u,[&]{hybrid_count->write(0u,0u);});
            if_(i<pixels,[&]{hybrid_depth->write(i,FAR_DEPTH);hybrid_id->write(i,INVALID);});
        });
        auto hybrid_prepare=gpu.compile<1>([&](BufferVar<uint> hybrid_count,
                UInt hybrid_capacity,
                IndirectDispatchBufferVar args) {
    
            set_indirect_linear64(args,min(hybrid_count->read(0u),hybrid_capacity)*64u);
        });
        auto hybrid_raster=gpu.compile<1>([&](BufferVar<uint> hybrid_count,
                BufferVar<uint2> hybrid_queue,
                BufferVar<uint4> raster_list,
                BufferVar<uint> table,
                BufferVar<uint4> pool,
                BufferVar<uint> transform_slots,
                BufferVar<float4> transforms,
                BufferVar<uint> hybrid_depth,
                BufferVar<uint> hybrid_id,
                UInt hybrid_capacity,
                Bool depth_pass,Float4 eye,Float4 fwd,Float4 right,Float4 up,
            Float4 volume_center,Float4 volume_inv) {
            auto physical_instance=[&](UInt id)->UInt {
                if(persistent_instances)return transform_slots->read(id);
                return id;
            };
            set_block_size(64u,1u,1u);
            UInt work=dispatch_id().x/64u;
            if_(work>=min(hybrid_count->read(0u),hybrid_capacity),[&]{return_();});
            UInt2 ref=hybrid_queue->read(work);
            UInt4 record=raster_list->read(ref.x);
            UInt page=table->read(record.x);
            if_(page==INVALID,[&]{return_();});
            UInt slot=physical_instance(ref.y);
            Float4 r0=transforms->read(slot*3u),r1=transforms->read(slot*3u+1u),r2=transforms->read(slot*3u+2u);
            auto word=[&](UInt index) {
                UInt4 value=pool->read(index/4u);
                UInt component=index%4u;
                return ite(component==0u,value.x,ite(component==1u,value.y,ite(component==2u,value.z,value.w)));
            };
            UInt raw=(page+record.w)*WORDS_PER_CLUSTER;
            UInt packed=0u;
            if(packed_geometry)packed=page*4u+word(page*4u+1u+record.w);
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
                if(packed_geometry)local=make_float3(as<float>(channel(0u,index)),
                    as<float>(channel(1u,index)),as<float>(channel(2u,index)));
                else {
                    UInt4 value=pool->read(raw+index);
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
                    if(packed_geometry)indices=channel(3u,triangle);
                    else indices=pool->read(raw+triangle).w;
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
        auto hybrid_resolve=gpu.compile<1>([&](ImageUInt target,
                BufferVar<uint> hybrid_depth,
                BufferVar<uint> hybrid_id) {
    
            UInt i=dispatch_id().x;
            UInt4 hardware=target->read(make_uint2(i%width,i/width));
            UInt id=hybrid_id->read(i),z=hybrid_depth->read(i);
            Bool software=(id!=INVALID)&(z<hardware.y);
            hybrid_id->write(i,ite(software,id,hardware.x));
            hybrid_depth->write(i,ite(software,z,hardware.y));
        });
        return std::tuple{hybrid_clear,hybrid_prepare,hybrid_raster,hybrid_resolve};
    };
    using Programs=decltype(build());
    using Key=std::tuple<lcompute::Device *,uint,uint,bool,bool>;
    static std::mutex mutex;
    static std::map<Key,std::weak_ptr<Programs>> cache;
    if(!enabled)return std::shared_ptr<Programs>{};
    if(!env_enabled("NANITE_BASIC_RETAIN_METADATA")&&!env_enabled("NANITE_BASIC_RETAIN_HIERARCHY_PROGRAMS"))
        return std::make_shared<Programs>(build());
    const Key key{&gpu,width,height,persistent_instances,packed_geometry};
    std::lock_guard lock(mutex);
    for(auto it=cache.begin();it!=cache.end();) {
        if(it->second.expired())it=cache.erase(it);else ++it;
    }
    if(auto it=cache.find(key);it!=cache.end())
        if(auto programs=it->second.lock())return programs;
    auto programs=std::make_shared<Programs>(build());
    cache[key]=programs;
    return programs;
}
