// Included within setup_basic after the raster targets are allocated.
// All depth comparisons are conservative; historical rejects are recovered
// using current-frame occluders before publication.
    const uint block_count=narrow(block_bounds.size());
    require(block_count>0u,"Empty basic visibility hierarchy");
    auto instance_metadata=immutable_upload("instance_metadata",instance_meta);
    auto instance_bounds=vis.instance_lease?vis.instance_lease->pool->bounds:
        immutable_upload("instance_bounds",scene.basic_instance_bounds);
    // Bottom-up eight-way spatial BVH. Leaves retain the exact instance
    // ranges; every parent encloses all its children, including affine shear.
    // Morton ordering groups nearby leaves across prototype boundaries.
    std::vector<uint> spatial_order(block_count);
    std::iota(spatial_order.begin(),spatial_order.end(),0u);
    std::array<double,3> spatial_lo,spatial_hi;
    spatial_lo.fill(std::numeric_limits<double>::infinity());
    spatial_hi.fill(-std::numeric_limits<double>::infinity());
    for(const auto &b:block_bounds) {
        const double c[3]={b.x,b.y,b.z};
        for(unsigned k=0;k<3;++k){spatial_lo[k]=std::min(spatial_lo[k],c[k]);spatial_hi[k]=std::max(spatial_hi[k],c[k]);}
    }
    auto morton=[&](uint id) {
        const auto &b=block_bounds[id];const double c[3]={b.x,b.y,b.z};
        uint q[3]{};
        for(unsigned k=0;k<3;++k) {
            double extent=spatial_hi[k]-spatial_lo[k];
            q[k]=extent>0.?uint(std::clamp((c[k]-spatial_lo[k])/extent,0.,1.)*1023.):0u;
        }
        uint code=0u;
        for(uint bit=0u;bit<10u;++bit)for(uint axis=0u;axis<3u;++axis)
            code|=((q[axis]>>bit)&1u)<<(bit*3u+axis);
        return code;
    };
    std::vector<uint> spatial_keys(block_count);
    for(uint i=0u;i<block_count;++i)spatial_keys[i]=morton(i);
    std::sort(spatial_order.begin(),spatial_order.end(),[&](uint a,uint b){
        return spatial_keys[a]==spatial_keys[b]?a<b:spatial_keys[a]<spatial_keys[b];
    });
    // Fit against the actual child spheres rather than the corners of
    // their enclosing box. Re-boxing spheres at every level compounds
    // the radius (even for a single child), making deep BVHs ineffective.
    // Evaluate the radius at the stored float center, not a double center
    // that the GPU never uses.
    auto enclose_spheres=[&](uint count,auto read) {
        require(count>0u,"Empty spatial BVH node");
        if(count==1u)return read(0u);
        std::array<double,3> lo,hi;
        lo.fill(std::numeric_limits<double>::infinity());
        hi.fill(-std::numeric_limits<double>::infinity());
        auto largest=read(0u);
        for(uint i=0u;i<count;++i) {
            const auto b=read(i);
            if(b.w>largest.w)largest=b;
            const double c[3]={b.x,b.y,b.z};
            for(unsigned k=0;k<3;++k) {
                lo[k]=std::min(lo[k],c[k]-double(b.w));
                hi[k]=std::max(hi[k],c[k]+double(b.w));
            }
        }
        auto center=f4(float((lo[0]+hi[0])*.5),float((lo[1]+hi[1])*.5),
                       float((lo[2]+hi[2])*.5),0.f);
        auto radius_at=[&](const float4 &c) {
            double radius=0.;
            for(uint i=0u;i<count;++i) {
                const auto b=read(i);
                const double dx=double(b.x)-c.x,dy=double(b.y)-c.y,dz=double(b.z)-c.z;
                radius=std::max(radius,std::sqrt(dx*dx+dy*dy+dz*dz)+double(b.w));
            }
            return radius;
        };
        double radius=radius_at(center);
        const double alternative=radius_at(largest);
        if(alternative<radius) {
            center=largest;
            radius=alternative;
        }
        const double padding=1.e-4+1.e-6*std::max({radius,std::abs(double(center.x)),
            std::abs(double(center.y)),std::abs(double(center.z))});
        return f4(center.x,center.y,center.z,float(radius+padding));
    };
    std::vector<float4> node_bounds_cpu;
    std::vector<uint2> node_meta_cpu;
    std::vector<uint2> hierarchy_levels;
    for(uint block:spatial_order) {
        const auto range=block_ranges_cpu[block];
        node_bounds_cpu.push_back(enclose_spheres(range.y,[&](uint i) {
            return scene.basic_instance_bounds[source_cpu[range.x+i]];
        }));
        node_meta_cpu.push_back(u2(INVALID,block));
    }
    hierarchy_levels.push_back(u2(0u,block_count));
    while(hierarchy_levels.back().y>1u) {
        const auto level=hierarchy_levels.back();
        const uint first_parent=narrow(node_bounds_cpu.size());
        for(uint begin=0u;begin<level.y;begin+=8u) {
            const uint children=std::min(8u,level.y-begin);
            node_bounds_cpu.push_back(enclose_spheres(children,[&](uint j) {
                return node_bounds_cpu[level.x+begin+j];
            }));
            node_meta_cpu.push_back(u2(level.x+begin,children));
        }
        hierarchy_levels.push_back(u2(first_parent,narrow(node_bounds_cpu.size())-first_parent));
    }
    auto coarse_bounds=immutable_upload("coarse_bounds",node_bounds_cpu);
    auto node_meta=immutable_upload("node_meta",node_meta_cpu);
    // Each level owns a disjoint queue slice exactly as large as its
    // node population. Unique parentage bounds all atomic reservations.
    const uint hierarchy_level_count=narrow(hierarchy_levels.size());
    const uint hierarchy_root=hierarchy_levels.back().x;
    auto hierarchy_queue=gpu.create_buffer<uint>(node_bounds_cpu.size());
    auto hierarchy_counts=gpu.create_buffer<uint>(hierarchy_level_count);
    auto hierarchy_dispatch=gpu.create_indirect_dispatch_buffer(1u);
    auto draw_base=immutable_upload("draw_base",draw_base_cpu);
    auto cut_counts=immutable_upload("cut_counts",cut_count_cpu);
    auto cut_errors=immutable_upload("cut_errors",cut_error_cpu);
    auto cut_kinds=immutable_upload("cut_kinds",cut_kind_cpu);
    auto instance_scales=vis.instance_lease?vis.instance_lease->pool->scales:
        immutable_upload("instance_scales",scene.basic_instance_scales);
    const bool virtual_pages=scene.basic_virtual_pages;
    const uint page_count=narrow(scene.pages.size());
    // Kind 1 is an adaptive source's visibility list, not a raster draw.
    // Kind 2 is a DAG draw part, kind 3 an unused uniform triangle cut.
    // Ordinary cuts retain kind 0.
    std::vector<uint> dag_kind_cpu(draw_count,0u),dag_group_bases_cpu,dag_group_order_cpu;
    std::vector<uint4> dag_group_meta_cpu,dag_draw_meta_cpu;
    std::vector<float4> dag_group_bounds_cpu,dag_draw_bounds_cpu;
    std::vector<float> dag_group_errors_cpu;
    std::vector<std::vector<uint>> dag_level_groups;
    for(uint g=0u;g<scene.basic_dag_groups.size();++g) {
        const auto &v=scene.basic_dag_groups[g];
        dag_group_meta_cpu.push_back(u4(v.page,v.source,v.parent_first,v.parent_count));
        dag_group_bases_cpu.push_back(v.state_base);
        dag_group_bounds_cpu.push_back(v.bounds);
        dag_group_errors_cpu.push_back(v.error);
        if(dag_level_groups.size()<=v.depth)dag_level_groups.resize(v.depth+1u);
        dag_level_groups[v.depth].push_back(g);
    }
    std::vector<uint2> dag_levels_cpu;
    for(const auto &level:dag_level_groups) {
        dag_levels_cpu.push_back(u2(narrow(dag_group_order_cpu.size()),narrow(level.size())));
        dag_group_order_cpu.insert(dag_group_order_cpu.end(),level.begin(),level.end());
    }
    for(uint draw=0u;draw<draw_count;++draw) {
        const auto &d=scene.basic_draws[draw];
        if(d.adaptive_source)dag_kind_cpu[draw]=1u;
        else if(!raster_cut_enabled(d))dag_kind_cpu[draw]=3u;
        if(d.dag_group!=INVALID) {
            dag_kind_cpu[draw]=2u;
            dag_draw_meta_cpu.push_back(u4(draw,d.dag_group,d.dag_child,d.source_draw));
            dag_draw_bounds_cpu.push_back(enclose_spheres(d.cluster_count,[&](uint j) {
                return scene.basic_local_cluster_bounds[d.first_cluster+j];
            }));
        }
    }
    const uint dag_draw_count=narrow(dag_draw_meta_cpu.size());
    auto dag_kind=immutable_upload("dag_kind",dag_kind_cpu);
    auto dag_group_meta=immutable_upload("dag_group_meta",dag_group_meta_cpu);
    auto dag_group_bases=immutable_upload("dag_group_bases",dag_group_bases_cpu);
    auto dag_group_order=immutable_upload("dag_group_order",dag_group_order_cpu);
    auto dag_group_bounds=immutable_upload("dag_group_bounds",dag_group_bounds_cpu);
    auto dag_group_errors=immutable_upload("dag_group_errors",dag_group_errors_cpu);
    auto dag_parents=immutable_upload("dag_parents",scene.basic_dag_parents);
    auto dag_draw_meta=immutable_upload("dag_draw_meta",dag_draw_meta_cpu);
    auto dag_draw_bounds=immutable_upload("dag_draw_bounds",dag_draw_bounds_cpu);
    auto dag_state=gpu.create_buffer<uint>(std::max(1u,scene.basic_dag_state_count));
    std::vector<uint> cut_pages_cpu;
    std::vector<uint2> cut_ranges_cpu;
    for(const auto &d:scene.basic_draws) {
        std::vector<uint> list;
        for(uint i=d.first_cluster;i<d.first_cluster+d.cluster_count;++i)list.push_back(scene.clusters[i].x);
        std::sort(list.begin(),list.end());list.erase(std::unique(list.begin(),list.end()),list.end());
        cut_ranges_cpu.push_back(u2(narrow(cut_pages_cpu.size()),narrow(list.size())));
        cut_pages_cpu.insert(cut_pages_cpu.end(),list.begin(),list.end());
    }
    auto cut_pages=immutable_upload("cut_pages",cut_pages_cpu);
    auto cut_ranges=immutable_upload("cut_ranges",cut_ranges_cpu);
    auto cut_ready=gpu.create_buffer<uint>(draw_count);
    auto cut_priority=gpu.create_buffer<uint>(draw_count);
    auto prepare_cuts=gpu.compile<1>([&] {
        UInt i=dispatch_id().x;
        if_(i>=draw_count,[&]{return_();});
        if_(dag_kind->read(i)!=0u,[&]{
            cut_ready->write(i,0u);cut_priority->write(i,0u);return_();
        });
        UInt2 range=cut_ranges->read(i);
        Bool ready=true;
        for(auto j:dynamic_range(range.y))
            if_(pages.table->read(cut_pages->read(range.x+j))==INVALID,[&]{ready=false;});
        cut_ready->write(i,cast<uint>(ready));cut_priority->write(i,0u);
    });
    auto clear_epochs=gpu.compile<1>([&] {
        UInt i=dispatch_id().x;
        if_(i<page_count,[&]{pages.request_epochs->write(i,0u);});
    });
    auto clear_page_queue=gpu.compile<1>([&] {
        pages.request_queue_count->write(0u,0u);
        pages.request_queue_overflow->write(0u,0u);
    });
    auto request_cut_pages=gpu.compile<1>([&](UInt epoch) {
        UInt i=dispatch_id().x;
        if_(i>=draw_count,[&]{return_();});
        UInt rank=cut_priority->read(i);
        if_(rank==0u,[&]{return_();});
        UInt2 range=cut_ranges->read(i);
        for(auto j:dynamic_range(range.y)) {
            UInt page=cut_pages->read(range.x+j);
            UInt prior=pages.request_epochs->atomic(page).exchange(epoch);
            pages.requests->atomic(page).fetch_max(rank);
            if_(prior!=epoch,[&]{
                UInt slot=pages.request_queue_count->atomic(0u).fetch_add(1u);
                if_(slot<pages.request_queue_capacity,[&]{pages.request_queue->write(slot,page);})
                .else_([&]{pages.request_queue_overflow->atomic(0u).fetch_add(1u);});
            });
        }
    });
    auto compact_page_requests=gpu.compile<1>([&] {
        UInt i=dispatch_id().x;
        if_(i>=min(pages.request_queue_count->read(0u),pages.request_queue_capacity),[&]{return_();});
        UInt page=pages.request_queue->read(i);
        pages.compact_requests->write(i,make_uint2(page,pages.requests->read(page)));
        pages.requests->write(page,0u);
    });
    auto overflow_rank_dispatch=gpu.create_indirect_dispatch_buffer(1u);
    auto prepare_overflow_rank_clear=gpu.compile<1>([&](IndirectDispatchBufferVar args) {
        UInt count=ite(pages.request_queue_overflow->read(0u)!=0u,page_count,0u);
        set_indirect_candidate_blocks64(args,count/64u+cast<uint>((count%64u)!=0u));
    });
    auto clear_overflow_ranks=gpu.compile<2>([&] {
        set_block_size(64u,1u,1u);
        if_(pages.request_queue_overflow->read(0u)==0u,[&]{return_();});
        UInt i=dispatch_id().x+dispatch_id().y*(65535u*64u);
        if_(i<page_count,[&]{pages.requests->write(i,0u);});
    });
    auto block_ranges=immutable_upload("block_ranges",block_ranges_cpu);
    auto active_blocks=gpu.create_buffer<uint>(block_count);
    auto active_block_count=gpu.create_buffer<uint>(1u);
    auto visible_dispatch=gpu.create_indirect_dispatch_buffer(1u);
    auto reset_blocks=gpu.compile<1>([&] {
        UInt i=dispatch_id().x;
        if_(i>=hierarchy_level_count,[&]{return_();});
        if_(i==0u,[&]{active_block_count->write(0u,0u);});
        Bool root=i==hierarchy_level_count-1u;
        hierarchy_counts->write(i,cast<uint>(root));
        if_(root,[&]{hierarchy_queue->write(hierarchy_root,hierarchy_root);});
    });
    auto prepare_hierarchy=gpu.compile<1>([&](IndirectDispatchBufferVar args,UInt level) {
        UInt n=hierarchy_counts->read(level);
        UInt groups=n/64u+cast<uint>((n%64u)!=0u);
        set_indirect_candidate_blocks64(args,groups);
    });
    auto prepare_visible_blocks=gpu.compile<1>([&](IndirectDispatchBufferVar args) {
        set_indirect_candidate_blocks64(args,active_block_count->read(0u));
    });
    auto deferred=gpu.create_buffer<uint>(input_count);
    std::vector<uint4> mip_cpu;
    // A conservative 2x2 maximum-depth base saves the full-resolution
    // HZB level and its separate reduction dispatch. Pixel-sized queries
    // remain conservative because each base texel includes every source pixel.
    uint mip_words=0u,mw=(width+1u)/2u,mh=(height+1u)/2u,scale=2u;
    for(;;) {
        mip_cpu.push_back(u4(mip_words,mw,mh,scale));mip_words+=mw*mh;
        if(mw==1u&&mh==1u)break;
        mw=(mw+1u)/2u;mh=(mh+1u)/2u;scale*=2u;
    }
    const uint mip_count=narrow(mip_cpu.size());
    auto mip_info=vis.basic_frame?vis.basic_frame->mip_info:immutable_upload("mip_info",mip_cpu);
    require(!vis.basic_frame||vis.basic_frame->hzb_words==mip_words,"Shared HZB size mismatch");
    auto hzb=vis.basic_frame?vis.basic_frame->hzb:gpu.create_buffer<uint>(mip_words);
    auto hzb_base=vis.basic_frame?vis.basic_frame->hzb_base_shader:gpu.compile<2>([&] {
        UInt2 xy=dispatch_id().xy();
        UInt4 dst=mip_info->read(0u);
        if_((xy.x>=dst.y)|(xy.y>=dst.z),[&]{return_();});
        UInt value=0u;
        for(uint y=0;y<2u;++y)for(uint x=0;x<2u;++x) {
            UInt2 p=xy*2u+make_uint2(x,y);
            if_((p.x<width)&(p.y<height),[&]{value=max(value,target->read(p).y);});
        }
        hzb->write(xy.y*dst.y+xy.x,value);
    });
    auto hzb_reduce=vis.basic_frame?vis.basic_frame->hzb_reduce_shader:gpu.compile<2>([&](UInt level) {
        UInt4 src=mip_info->read(level-1u),dst=mip_info->read(level);
        UInt2 xy=dispatch_id().xy();
        if_((xy.x>=dst.y)|(xy.y>=dst.z),[&]{return_();});
        UInt value=0u;
        for(uint y=0;y<2u;++y)for(uint x=0;x<2u;++x) {
            UInt2 p=xy*2u+make_uint2(x,y);
            if_((p.x<src.y)&(p.y<src.z),[&]{
                value=max(value,hzb->read(src.x+p.y*src.y+p.x));
            });
        }
        hzb->write(dst.x+xy.y*dst.y+xy.x,value);
    });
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
    auto reset_draws=gpu.compile<1>([&] {
        UInt i=dispatch_id().x;
        if_(i>=draw_count,[&]{return_();});
        draw_args->write(i*4u+1u,0u);
    });
    // Two conservative lower bounds on the normalized distance from the
    // ellipsoid to a bounding sphere. Never use (axes + radius) as an
    // ellipsoid approximation: it can reject real intersections.
    auto in_render_volume=[](Float4 b,Float4 center,Float4 inv) {
        Float3 delta=abs(b.xyz()-center.xyz());
        Float r=max(b.w,0.f);
        Float3 nearest=max(delta-r,make_float3(0.f))*inv.xyz();
        Float normalized=length(delta*inv.xyz());
        Float reach=r*max(inv.x,max(inv.y,inv.z));
        return !( (dot(nearest,nearest)>1.00001f) |
                  (normalized>1.00001f+reach) );
    };
    auto cull_blocks=gpu.compile<2>([&](UInt level,UInt first,UInt next_first,
        Float4 eye,Float4 fwd,Float4 right,Float4 up,Float4 volume_center,Float4 volume_inv) {
        set_block_size(64u,1u,1u);
        UInt i=dispatch_id().x+dispatch_id().y*(65535u*64u);
        if_(i>=hierarchy_counts->read(level),[&]{return_();});
        UInt node=hierarchy_queue->read(first+i);
        Float4 bound=coarse_bounds->read(node);
        if_(!in_render_volume(bound,volume_center,volume_inv)|!in_frustum(bound,eye,fwd,right,up),[&]{return_();});
        UInt2 meta=node_meta->read(node);
        if_(meta.x==INVALID,[&]{
            UInt slot=active_block_count->atomic(0u).fetch_add(1u);
            active_blocks->write(slot,meta.y);
        }).else_([&]{
            UInt slot=hierarchy_counts->atomic(level-1u).fetch_add(meta.y);
            for(auto j:dynamic_range(meta.y))
                hierarchy_queue->write(next_first+slot+j,meta.x+j);
        });
    });
    auto emit_instance=[&](UInt draw,UInt id) {
        UInt slot=draw_args->atomic(draw*4u+1u).fetch_add(1u);
        instance_ids->write(draw_base->read(draw)+slot,id);
    };
    // Whole-prototype cuts are complete DAG cuts. The selected error is
    // monotonic and transformed by a conservative affine scale bound.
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
    auto cull_first=gpu.compile<2>([&](Bool history,Float4 eye,Float4 fwd,Float4 right,Float4 up,
        Float4 prev_eye,Float4 prev_fwd,Float4 prev_right,Float4 prev_up,Float threshold,
        Float4 volume_center,Float4 volume_inv) {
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
    auto recover=gpu.compile<2>([&](Float4 eye,Float4 fwd,Float4 right,Float4 up,Float threshold,
        Float4 volume_center,Float4 volume_inv) {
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

    auto dag_world_bound=[&](Float4 local,UInt id) {
        UInt slot=physical_instance(id);
        Float4 r0=vis.transforms->read(slot*3u);
        Float4 r1=vis.transforms->read(slot*3u+1u);
        Float4 r2=vis.transforms->read(slot*3u+2u);
        Float4 bound=transformed_sphere(local,r0,r1,r2,instance_scales->read(physical_instance(id)));
        Float3 c=abs(local.xyz());
        Float m=max(max(dot(abs(r0.xyz()),c)+abs(r0.w),
            dot(abs(r1.xyz()),c)+abs(r1.w)),dot(abs(r2.xyz()),c)+abs(r2.w));
        return make_float4(bound.x,bound.y,bound.z,bound.w+1.e-4f+1.e-5f*max(m,bound.w));
    };
    auto dag_enqueue_page=[&](UInt page,UInt rank,UInt epoch) {
        UInt prior=pages.request_epochs->atomic(page).exchange(epoch);
        pages.requests->atomic(page).fetch_max(rank);
        if_(prior!=epoch,[&]{
            UInt slot=pages.request_queue_count->atomic(0u).fetch_add(1u);
            if_(slot<pages.request_queue_capacity,[&]{pages.request_queue->write(slot,page);})
            .else_([&]{pages.request_queue_overflow->atomic(0u).fetch_add(1u);});
        });
    };
    auto select_dag_groups=gpu.compile<1>([&](UInt first,UInt count,
        Float4 eye,Float4 fwd,Float4 right,Float4 up,Float threshold,UInt epoch,
        Float4 volume_center,Float4 volume_inv) {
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
                Bool resident=pages.table->read(meta.x)!=INVALID;
                dag_state->write(dag_group_bases->read(g)+j,cast<uint>(want&resident));
                if(virtual_pages) {
                    if_(want&visible,[&]{dag_enqueue_page(meta.x,as<uint>(priority),epoch);});
                }
            });
        }
    });
    auto select_dag_draws=gpu.compile<1>([&](Float4 eye,Float4 fwd,Float4 right,Float4 up,
        Float4 volume_center,Float4 volume_inv) {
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
    // Compact the selected instances separately for each spatial batch.
    // A cut is already complete and resident before reaching this stage;
    // rejecting a batch can only remove out-of-frustum geometry.
    auto prepare_raster_batches=gpu.compile<1>([&] {
        UInt batch=dispatch_id().x;
        if_(batch>=raster_batch_count,[&]{return_();});
        UInt4 meta=raster_batch_meta->read(batch);
        UInt count=draw_args->read(meta.x*4u+1u);
        raster_args->write(batch*4u+1u,ite((meta.w==0u)&(dag_kind->read(meta.x)!=1u),count,0u));
    });
    auto cull_raster_batches=gpu.compile<1>([&](Float4 eye,Float4 fwd,Float4 right,Float4 up,
        Float4 volume_center,Float4 volume_inv) {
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
                    Float4 r0=vis.transforms->read(physical*3u);
                    Float4 r1=vis.transforms->read(physical*3u+1u);
                    Float4 r2=vis.transforms->read(physical*3u+2u);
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
    auto profile_counts=gpu.create_buffer<uint>(draw_count);
    auto raster_profile_counts=gpu.create_buffer<uint>(raster_batch_count);
    auto snapshot_counts=gpu.compile<1>([&](Bool add) {
        UInt i=dispatch_id().x;
        if_(i<draw_count,[&]{
            UInt n=ite(dag_kind->read(i)==2u,0u,draw_args->read(i*4u+1u));
            if_(add,[&]{n+=profile_counts->read(i);});
            profile_counts->write(i,n);
        });
        if_(i<raster_batch_count,[&]{
            UInt n=raster_args->read(i*4u+1u);
            if_(add,[&]{n+=raster_profile_counts->read(i);});
            raster_profile_counts->write(i,n);
        });
    });
    const auto visibility_resources=std::tuple{source_instances,instance_metadata,instance_bounds,transform_slots,
        coarse_bounds,node_meta,hierarchy_queue,hierarchy_counts,hierarchy_dispatch,draw_args,draw_base,block_ranges,active_blocks,active_block_count,visible_dispatch,deferred,mip_info,hzb,profile_counts,raster_profile_counts,raster_batch_meta,raster_batch_bounds,split_batches,
        cut_counts,cut_errors,cut_kinds,instance_scales,cut_pages,cut_ranges,cut_ready,cut_priority,
        dag_kind,dag_group_meta,dag_group_bases,dag_group_order,dag_group_bounds,dag_group_errors,
        dag_parents,dag_draw_meta,dag_draw_bounds,dag_state,overflow_rank_dispatch};
    const bool culling=!env_enabled("NANITE_BASIC_REFERENCE");
    const bool occlusion=culling&&!env_enabled("NANITE_BASIC_NO_HZB");
    const bool detail_selection=culling&&!env_enabled("NANITE_BASIC_NO_LOD");
