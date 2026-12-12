// Visibility programs bind all region resources at dispatch. Cache only
// immutable device, extent and feature variants, never a scene or buffer.
static auto acquire_basic_visibility_programs(lcompute::Device &gpu,
    uint width,uint height,uint mip_count,bool persistent_instances,bool voxel_selection,bool virtual_pages) {
    using namespace lcompute;
    auto build=[&] {
        auto cull_first=gpu.compile<2>([&](BufferVar<uint> active_block_count,
                BufferVar<uint2> block_ranges,
                BufferVar<uint> active_blocks,
                BufferVar<uint> deferred,
                BufferVar<uint2> instance_metadata,
                BufferVar<uint> source_instances,
                BufferVar<float4> instance_bounds,
                BufferVar<uint> transform_slots,
                BufferVar<uint4> mip_info,
                BufferVar<uint> hzb,
                BufferVar<uint> draw_args,
                BufferVar<uint> instance_ids,
                BufferVar<uint> draw_base,
                BufferVar<uint> dag_kind,
                BufferVar<uint> cut_counts,
                BufferVar<uint> cut_kinds,
                BufferVar<float> instance_scales,
                BufferVar<float> cut_errors,
                BufferVar<uint> cut_priority,
                BufferVar<uint> cut_ready,
                Bool history,Float4 eye,Float4 fwd,Float4 right,Float4 up,
            Float4 prev_eye,Float4 prev_fwd,Float4 prev_right,Float4 prev_up,Float threshold,
            Float4 volume_center,Float4 volume_inv) {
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
            auto emit_instance=[&](UInt draw,UInt id) {
                UInt slot=draw_args->atomic(draw*4u+1u).fetch_add(1u);
                instance_ids->write(draw_base->read(draw)+slot,id);
            };
            auto select_cut=[&](UInt source,UInt id,Float4 b,Float4 eye,Float4 fwd,Float4 up,Float threshold) {
                UInt result=source;
                Float nearz=dot(b.xyz()-eye.xyz(),fwd.xyz())-b.w;
                if_(dag_kind->read(source)==1u,[&]{
                    // The DAG handles triangle detail locally. A complete voxel
                    // representation may still replace the entire distant asset.
                    if(voxel_selection) {
                        UInt last=source+cut_counts->read(source)-1u;
                        if_((cut_kinds->read(last)==1u)&(threshold>0.f)&(nearz>eye.w),[&]{
                            Float factor=instance_scales->read(physical_instance(id))*float(height)*.5f/(nearz*up.w);
                            if_(cut_errors->read(last)*factor<=threshold,[&]{
                                if(virtual_pages) {
                                    UInt rank=as<uint>(clamp(b.w*float(height)*.5f/(max(nearz,eye.w)*up.w),1.f,1.e8f));
                                    cut_priority->atomic(last).fetch_max(rank);
                                    if_(cut_ready->read(last)!=0u,[&]{result=last;});
                                } else result=last;
                            });
                        });
                    }
                }).else_([&]{
                if_((threshold>0.f)&(nearz>eye.w),[&]{
                    Float factor=instance_scales->read(physical_instance(id))*float(height)*.5f/(nearz*up.w);
                    for(auto level:dynamic_range(1u,cut_counts->read(source))) {
                        Bool allowed=(cut_kinds->read(source+level)==0u)|voxel_selection;
                        if_(allowed&(cut_errors->read(source+level)*factor<=threshold),[&]{result=source+level;});
                    }
                });
                if(virtual_pages) {
                    UInt desired=result;
                    UInt rank=as<uint>(clamp(b.w*float(height)*.5f/(max(nearz,eye.w)*up.w),1.f,1.e8f));
                    cut_priority->atomic(desired).fetch_max(rank);
                    // Never retire a representation until the entire replacement
                    // cut is resident. The final cut is pinned by the loader.
                    if_(cut_ready->read(desired)==0u,[&]{
                        Bool found=false;
                        for(auto j:dynamic_range(desired+1u,source+cut_counts->read(source))) {
                            if_(!found&(cut_kinds->read(j)==0u)&(cut_ready->read(j)!=0u),[&]{result=j;found=true;});
                        }
                        // Voxel cuts are never substitutes for unready near
                        // triangle cuts. The pinned triangle cut guarantees a hit.
                        if_(!found,[&]{
                            for(auto j:dynamic_range(source,desired)) {
                                if_((cut_kinds->read(j)==0u)&(cut_ready->read(j)!=0u),[&]{result=j;found=true;});
                            }
                        });
                    });
                    cut_priority->atomic(result).fetch_max(rank);
                }
                });
                return result;
            };
            set_block_size(64u,1u,1u);
            UInt block=dispatch_id().x/64u+dispatch_id().y*65535u;
            if_(block>=active_block_count->read(0u),[&]{return_();});
            UInt2 range=block_ranges->read(active_blocks->read(block));
            UInt lane=dispatch_id().x%64u;
            if_(lane>=range.y,[&]{return_();});
            UInt i=range.x+lane;
            deferred->write(i,0u);
            UInt2 meta=instance_metadata->read(i);
            UInt id=source_instances->read(i);
            Float4 b=instance_bounds->read(physical_instance(id));
            if_(!in_render_volume(b,volume_center,volume_inv)|!in_frustum(b,eye,fwd,right,up),[&]{return_();});
            Bool hidden=false;
            if_(history,[&]{hidden=hidden_by_hzb(b,prev_eye,prev_fwd,prev_right,prev_up);});
            if_(hidden,[&]{deferred->write(i,1u);}).else_([&]{
                emit_instance(select_cut(meta.x,id,b,eye,fwd,up,threshold),id);
            });
        });
        auto recover=gpu.compile<2>([&](BufferVar<uint> active_block_count,
                BufferVar<uint2> block_ranges,
                BufferVar<uint> active_blocks,
                BufferVar<uint> deferred,
                BufferVar<uint2> instance_metadata,
                BufferVar<uint> source_instances,
                BufferVar<float4> instance_bounds,
                BufferVar<uint> transform_slots,
                BufferVar<uint4> mip_info,
                BufferVar<uint> hzb,
                BufferVar<uint> draw_args,
                BufferVar<uint> instance_ids,
                BufferVar<uint> draw_base,
                BufferVar<uint> dag_kind,
                BufferVar<uint> cut_counts,
                BufferVar<uint> cut_kinds,
                BufferVar<float> instance_scales,
                BufferVar<float> cut_errors,
                BufferVar<uint> cut_priority,
                BufferVar<uint> cut_ready,
                Float4 eye,Float4 fwd,Float4 right,Float4 up,Float threshold,
            Float4 volume_center,Float4 volume_inv) {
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
            auto emit_instance=[&](UInt draw,UInt id) {
                UInt slot=draw_args->atomic(draw*4u+1u).fetch_add(1u);
                instance_ids->write(draw_base->read(draw)+slot,id);
            };
            auto select_cut=[&](UInt source,UInt id,Float4 b,Float4 eye,Float4 fwd,Float4 up,Float threshold) {
                UInt result=source;
                Float nearz=dot(b.xyz()-eye.xyz(),fwd.xyz())-b.w;
                if_(dag_kind->read(source)==1u,[&]{
                    // The DAG handles triangle detail locally. A complete voxel
                    // representation may still replace the entire distant asset.
                    if(voxel_selection) {
                        UInt last=source+cut_counts->read(source)-1u;
                        if_((cut_kinds->read(last)==1u)&(threshold>0.f)&(nearz>eye.w),[&]{
                            Float factor=instance_scales->read(physical_instance(id))*float(height)*.5f/(nearz*up.w);
                            if_(cut_errors->read(last)*factor<=threshold,[&]{
                                if(virtual_pages) {
                                    UInt rank=as<uint>(clamp(b.w*float(height)*.5f/(max(nearz,eye.w)*up.w),1.f,1.e8f));
                                    cut_priority->atomic(last).fetch_max(rank);
                                    if_(cut_ready->read(last)!=0u,[&]{result=last;});
                                } else result=last;
                            });
                        });
                    }
                }).else_([&]{
                if_((threshold>0.f)&(nearz>eye.w),[&]{
                    Float factor=instance_scales->read(physical_instance(id))*float(height)*.5f/(nearz*up.w);
                    for(auto level:dynamic_range(1u,cut_counts->read(source))) {
                        Bool allowed=(cut_kinds->read(source+level)==0u)|voxel_selection;
                        if_(allowed&(cut_errors->read(source+level)*factor<=threshold),[&]{result=source+level;});
                    }
                });
                if(virtual_pages) {
                    UInt desired=result;
                    UInt rank=as<uint>(clamp(b.w*float(height)*.5f/(max(nearz,eye.w)*up.w),1.f,1.e8f));
                    cut_priority->atomic(desired).fetch_max(rank);
                    // Never retire a representation until the entire replacement
                    // cut is resident. The final cut is pinned by the loader.
                    if_(cut_ready->read(desired)==0u,[&]{
                        Bool found=false;
                        for(auto j:dynamic_range(desired+1u,source+cut_counts->read(source))) {
                            if_(!found&(cut_kinds->read(j)==0u)&(cut_ready->read(j)!=0u),[&]{result=j;found=true;});
                        }
                        // Voxel cuts are never substitutes for unready near
                        // triangle cuts. The pinned triangle cut guarantees a hit.
                        if_(!found,[&]{
                            for(auto j:dynamic_range(source,desired)) {
                                if_((cut_kinds->read(j)==0u)&(cut_ready->read(j)!=0u),[&]{result=j;found=true;});
                            }
                        });
                    });
                    cut_priority->atomic(result).fetch_max(rank);
                }
                });
                return result;
            };
            set_block_size(64u,1u,1u);
            UInt block=dispatch_id().x/64u+dispatch_id().y*65535u;
            if_(block>=active_block_count->read(0u),[&]{return_();});
            UInt2 range=block_ranges->read(active_blocks->read(block));
            UInt lane=dispatch_id().x%64u;
            if_(lane>=range.y,[&]{return_();});
            UInt i=range.x+lane;
            if_(deferred->read(i)==0u,[&]{return_();});
            UInt id=source_instances->read(i);
            if_(in_render_volume(instance_bounds->read(physical_instance(id)),volume_center,volume_inv)&
                !hidden_by_hzb(instance_bounds->read(physical_instance(id)),eye,fwd,right,up),[&]{
                emit_instance(select_cut(instance_metadata->read(i).x,id,instance_bounds->read(physical_instance(id)),eye,fwd,up,threshold),id);
            });
        });
        auto select_dag_groups=gpu.compile<1>([&](BufferVar<uint> dag_group_order,
                BufferVar<uint4> dag_group_meta,
                BufferVar<uint> draw_args,
                BufferVar<float4> dag_group_bounds,
                BufferVar<uint> instance_ids,
                BufferVar<uint> draw_base,
                BufferVar<uint> dag_parents,
                BufferVar<uint> dag_state,
                BufferVar<uint> dag_group_bases,
                BufferVar<float4> transforms,
                BufferVar<float> instance_scales,
                BufferVar<uint> transform_slots,
                BufferVar<float> dag_group_errors,
                BufferVar<uint> table,
                BufferVar<uint> request_epochs,
                BufferVar<uint> requests,
                BufferVar<uint> request_queue_count,
                BufferVar<uint> request_queue,
                BufferVar<uint> request_queue_overflow,
                UInt request_queue_capacity,
                UInt first,UInt count,
            Float4 eye,Float4 fwd,Float4 right,Float4 up,Float threshold,UInt epoch,
            Float4 volume_center,Float4 volume_inv) {
            auto physical_instance=[&](UInt id)->UInt {
                if(persistent_instances)return transform_slots->read(id);
                return id;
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
            auto dag_enqueue_page=[&](UInt page,UInt rank,UInt epoch) {
                UInt prior=request_epochs->atomic(page).exchange(epoch);
                requests->atomic(page).fetch_max(rank);
                if_(prior!=epoch,[&]{
                    UInt slot=request_queue_count->atomic(0u).fetch_add(1u);
                    if_(slot<request_queue_capacity,[&]{request_queue->write(slot,page);})
                    .else_([&]{request_queue_overflow->atomic(0u).fetch_add(1u);});
                });
            };
            set_block_size(64u,1u,1u);
            UInt work=dispatch_id().x/64u;
            if_(work>=count,[&]{return_();});
            UInt g=dag_group_order->read(first+work);
            UInt4 meta=dag_group_meta->read(g);
            UInt n=draw_args->read(meta.y*4u+1u);
            UInt lane=dispatch_id().x%64u;
            Float4 local=dag_group_bounds->read(g);
            for(auto block:dynamic_range(n/64u+cast<uint>((n%64u)!=0u))) {
                UInt j=block*64u+lane;
                if_(j<n,[&]{
                    UInt id=instance_ids->read(draw_base->read(meta.y)+j);
                    Bool want=true;
                    for(auto p:dynamic_range(meta.w)) {
                        UInt parent=dag_parents->read(meta.z+p);
                        if_(dag_state->read(dag_group_bases->read(parent)+j)==0u,[&]{want=false;});
                    }
                    Float4 bound=dag_world_bound(local,id);
                    Float scale=instance_scales->read(physical_instance(id));
                    Bool visible=true;
                    Float error_px=1.e8f,priority=1.e8f;
                    Float nearz=dot(bound.xyz()-eye.xyz(),fwd.xyz())-bound.w;
                    if_((bound.w>=0.f)&(bound.w<FLT_MAX)&(scale>=0.f)&(scale<FLT_MAX),[&]{
                        visible=in_render_volume(bound,volume_center,volume_inv)&in_frustum(bound,eye,fwd,right,up);
                        if_(nearz>eye.w,[&]{
                            Float factor=float(height)*.5f/(nearz*up.w);
                            error_px=dag_group_errors->read(g)*scale*factor;
                            priority=clamp(max(error_px,bound.w*factor),1.f,1.e8f);
                        });
                    });
                    if_(meta.w!=0u,[&]{want=want&visible&((threshold<=0.f)|(error_px>threshold));});
                    // Parent clusters are retired only after every parent has
                    // accepted this complete refinement group and its page is
                    // resident. Visibility alone never retires geometry.
                    Bool resident=table->read(meta.x)!=INVALID;
                    dag_state->write(dag_group_bases->read(g)+j,cast<uint>(want&resident));
                    if(virtual_pages) {
                        if_(want&visible,[&]{dag_enqueue_page(meta.x,as<uint>(priority),epoch);});
                    }
                });
            }
        });
        auto select_dag_draws=gpu.compile<1>([&](BufferVar<uint4> dag_draw_meta,
                BufferVar<uint> draw_args,
                BufferVar<float4> dag_draw_bounds,
                BufferVar<uint> dag_state,
                BufferVar<uint> dag_group_bases,
                BufferVar<uint> instance_ids,
                BufferVar<uint> draw_base,
                BufferVar<float4> transforms,
                BufferVar<float> instance_scales,
                BufferVar<uint> transform_slots,
                UInt dag_draw_count,
                Float4 eye,Float4 fwd,Float4 right,Float4 up,
            Float4 volume_center,Float4 volume_inv) {
            auto physical_instance=[&](UInt id)->UInt {
                if(persistent_instances)return transform_slots->read(id);
                return id;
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
            auto emit_instance=[&](UInt draw,UInt id) {
                UInt slot=draw_args->atomic(draw*4u+1u).fetch_add(1u);
                instance_ids->write(draw_base->read(draw)+slot,id);
            };
            set_block_size(64u,1u,1u);
            UInt work=dispatch_id().x/64u;
            if_(work>=dag_draw_count,[&]{return_();});
            UInt4 meta=dag_draw_meta->read(work);
            UInt n=draw_args->read(meta.w*4u+1u);
            UInt lane=dispatch_id().x%64u;
            Float4 local=dag_draw_bounds->read(work);
            for(auto block:dynamic_range(n/64u+cast<uint>((n%64u)!=0u))) {
                UInt j=block*64u+lane;
                if_(j<n,[&]{
                    Bool keep=dag_state->read(dag_group_bases->read(meta.y)+j)!=0u;
                    if_(meta.z!=INVALID,[&]{
                        keep=keep&(dag_state->read(dag_group_bases->read(meta.z)+j)==0u);
                    });
                    if_(keep,[&]{
                        UInt id=instance_ids->read(draw_base->read(meta.w)+j);
                        Float4 bound=dag_world_bound(local,id);
                        if_((bound.w>=0.f)&(bound.w<FLT_MAX),[&]{
                            keep=in_render_volume(bound,volume_center,volume_inv)&in_frustum(bound,eye,fwd,right,up);
                        });
                        if_(keep,[&]{emit_instance(meta.x,id);});
                    });
                });
            }
        });
        auto cull_raster_batches=gpu.compile<1>([&](BufferVar<uint> split_batches,
                BufferVar<uint4> raster_batch_meta,
                BufferVar<uint> draw_args,
                BufferVar<float4> raster_batch_bounds,
                BufferVar<uint> instance_ids,
                BufferVar<float> instance_scales,
                BufferVar<uint> transform_slots,
                BufferVar<float4> transforms,
                BufferVar<uint> raster_args,
                UInt split_batch_count,
                Float4 eye,Float4 fwd,Float4 right,Float4 up,
            Float4 volume_center,Float4 volume_inv) {
            auto physical_instance=[&](UInt id)->UInt {
                if(persistent_instances)return transform_slots->read(id);
                return id;
            };
            auto in_render_volume=basic_in_render_volume;
            set_block_size(64u,1u,1u);
            UInt work=dispatch_id().x/64u;
            if_(work>=split_batch_count,[&]{return_();});
            UInt batch=split_batches->read(work);
            UInt4 meta=raster_batch_meta->read(batch);
            UInt n=draw_args->read(meta.x*4u+1u);
            UInt lane=dispatch_id().x%64u;
            Float4 local=raster_batch_bounds->read(batch);
            for(auto block:dynamic_range(n/64u+cast<uint>((n%64u)!=0u))) {
                UInt j=block*64u+lane;
                if_(j<n,[&]{
                    UInt id=instance_ids->read(meta.z+j);
                    Float scale=instance_scales->read(physical_instance(id));
                    Bool keep=true;
                    if_((scale>=0.f)&(scale<FLT_MAX),[&]{
                        UInt physical=physical_instance(id);
                        Float4 r0=transforms->read(physical*3u);
                        Float4 r1=transforms->read(physical*3u+1u);
                        Float4 r2=transforms->read(physical*3u+2u);
                        Float4 bound=transformed_sphere(local,r0,r1,r2,scale);
                        Float3 c=abs(local.xyz());
                        Float m=max(max(dot(abs(r0.xyz()),c)+abs(r0.w),
                            dot(abs(r1.xyz()),c)+abs(r1.w)),dot(abs(r2.xyz()),c)+abs(r2.w));
                        Float radius=bound.w+1.e-4f+1.e-5f*max(m,bound.w);
                        if_((m<FLT_MAX)&(radius<FLT_MAX),[&]{
                            Float4 padded=make_float4(bound.x,bound.y,bound.z,radius);
                            keep=in_render_volume(padded,volume_center,volume_inv)&in_frustum(padded,eye,fwd,right,up);
                        });
                    });
                    if_(keep,[&]{
                        UInt slot=raster_args->atomic(batch*4u+1u).fetch_add(1u);
                        instance_ids->write(meta.y+slot,id);
                    });
                });
            }
        });
        return std::tuple{cull_first,recover,select_dag_groups,select_dag_draws,cull_raster_batches};
    };
    using Programs=decltype(build());
    using Key=std::tuple<lcompute::Device *,uint,uint,uint,bool,bool,bool>;
    static std::mutex mutex;
    static std::map<Key,std::weak_ptr<Programs>> cache;
    if(!env_enabled("NANITE_BASIC_RETAIN_METADATA")&&!env_enabled("NANITE_BASIC_RETAIN_HIERARCHY_PROGRAMS"))
        return std::make_shared<Programs>(build());
    const Key key{&gpu,width,height,mip_count,persistent_instances,voxel_selection,virtual_pages};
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
