// 4^3 directional-coverage bricks. The boxes only bound the ray traversal.
static void build_basic_voxel_cut(Asset &a,Scene &s,const float *p,size_t nv,const uint *idx,size_t ni) {
    if(ni<6144u||ni>3000000u)return;
    using V=std::array<double,3>;
    V ext{double(a.bounds_max.x)-a.bounds_min.x,double(a.bounds_max.y)-a.bounds_min.y,double(a.bounds_max.z)-a.bounds_min.z};
    double longest=std::max({ext[0],ext[1],ext[2]});
    if(!(longest>1.e-8)||std::min({ext[0],ext[1],ext[2]})<longest*.03)return;
    uint64_t coarse=0;
    for(const auto &c:a.clusters)if(a.parents[c.page].empty())coarse+=c.triangles;
    if(coarse<512u)return;
    int n=ni>150000u?32:16;double step=longest/(n-1);
    V origin{double(a.bounds_min.x)-step*.5,double(a.bounds_min.y)-step*.5,double(a.bounds_min.z)-step*.5};
    std::vector<V> coverage(size_t(n)*n*n,V{});
    auto at=[&](int x,int y,int z){return size_t((z*n+y)*n+x);};
    auto clip=[](std::vector<V> &poly,int axis,double plane,bool lower){
        if(poly.empty())return;
        std::vector<V> out;out.reserve(poly.size()+1u);
        auto inside=[&](const V &v){return lower?v[axis]>=plane:v[axis]<=plane;};
        V a=poly.back();bool ai=inside(a);
        for(const auto &b:poly){
            bool bi=inside(b);
            if(ai!=bi){
                double t=(plane-a[axis])/(b[axis]-a[axis]);V q{};
                for(int k=0;k<3;++k)q[k]=a[k]+(b[k]-a[k])*t;
                q[axis]=plane;out.push_back(q);
            }
            if(bi)out.push_back(b);a=b;ai=bi;
        }
        poly.swap(out);
    };
    size_t tests=0;
    for(size_t t=0;t<ni;t+=3u){
        V tri[3];
        for(int j=0;j<3;++j){
            if(idx[t+j]>=nv)return;
            for(int k=0;k<3;++k)tri[j][k]=(double(p[size_t(idx[t+j])*3u+k])-origin[k])/step;
        }
        int lo[3],hi[3];
        for(int k=0;k<3;++k){
            lo[k]=std::clamp(int(std::floor(std::min({tri[0][k],tri[1][k],tri[2][k]}))),0,n-1);
            hi[k]=std::clamp(int(std::floor(std::max({tri[0][k],tri[1][k],tri[2][k]}))),0,n-1);
        }
        for(int z=lo[2];z<=hi[2];++z)for(int y=lo[1];y<=hi[1];++y)for(int x=lo[0];x<=hi[0];++x){
            if(++tests>2000000u)return;
            auto &v=coverage[at(x,y,z)];
            if(v[0]>=1.&&v[1]>=1.&&v[2]>=1.)continue;
            int c[3]={x,y,z};std::vector<V> poly(tri,tri+3);
            for(int k=0;k<3&&poly.size()>=3u;++k){clip(poly,k,c[k],true);clip(poly,k,c[k]+1,false);}
            if(poly.size()<3u)continue;
            V area{};
            for(size_t i=0;i<poly.size();++i){
                const auto &u=poly[i],&w=poly[(i+1)%poly.size()];
                area[0]+=u[1]*w[2]-u[2]*w[1];area[1]+=u[2]*w[0]-u[0]*w[2];area[2]+=u[0]*w[1]-u[1]*w[0];
            }
            for(int k=0;k<3;++k)v[k]=std::min(1.,v[k]+std::abs(area[k])*.5);
        }
    }
    std::vector<BasicVoxelBrick> bricks;
    for(int z=0;z<n;z+=4)for(int y=0;y<n;y+=4)for(int x=0;x<n;x+=4){
        BasicVoxelBrick b;bool occupied=false;
        b.origin_size={float(origin[0]+x*step),float(origin[1]+y*step),float(origin[2]+z*step),float(step)};
        for(int dz=0;dz<4;++dz)for(int dy=0;dy<4;++dy)for(int dx=0;dx<4;++dx){
            const auto &v=coverage[at(x+dx,y+dy,z+dz)];uint packed=0u;
            for(unsigned k=0;k<3;++k)packed|=uint(std::clamp(std::ceil(v[k]*255.),0.,255.))<<(8u*k);
            b.coverage[(dz*4+dy)*4+dx]=packed;occupied|=packed!=0u;
        }
        if(occupied)bricks.push_back(b);
    }
    if(bricks.empty()||bricks.size()*24u>=coarse)return;
    a.basic_voxel_first=narrow(a.clusters.size());a.basic_voxel_error=float(std::sqrt(3.)*step);
    a.basic_voxels=std::move(bricks);
    static constexpr uint cube[36]={0,2,1,1,2,3,4,5,6,5,7,6,0,1,4,1,5,4,2,6,3,3,6,7,0,4,2,2,4,6,1,3,5,3,7,5};
    for(size_t first=0;first<a.basic_voxels.size();first+=16u){
        uint count=narrow(std::min<size_t>(16u,a.basic_voxels.size()-first)),group=narrow(a.groups.size());
        std::vector<uint4> words(size_t(count)*WORDS_PER_CLUSTER,u4(0u));
        for(uint i=0;i<count;++i){
            const auto &b=a.basic_voxels[first+i];float size=b.origin_size[3]*4.f;size_t off=size_t(i)*WORDS_PER_CLUSTER;
            for(uint v=0;v<8u;++v){
                words[off+v]=u4(bits(b.origin_size[0]+((v&1u)?size:0.f)),bits(b.origin_size[1]+((v&2u)?size:0.f)),bits(b.origin_size[2]+((v&4u)?size:0.f)),0u);
                words[off+LANES+v]=u4(pack_normal(0.f,1.f,0.f),bits(float(first+i)),0u,2u);
            }
            for(uint t=0;t<12u;++t)words[off+t].w=cube[t*3u]|(cube[t*3u+1u]<<8u)|(cube[t*3u+2u]<<16u);
            nanite_clodBounds bounds{{b.origin_size[0]+size*.5f,b.origin_size[1]+size*.5f,b.origin_size[2]+size*.5f},size*.8660255f,a.basic_voxel_error};
            a.clusters.push_back({bounds,f4(0.f,0.f,0.f,1.f),INVALID,group,i,12u});
        }
        nanite_clodBounds bounds{{a.bounds_center.x,a.bounds_center.y,a.bounds_center.z},
            std::sqrt(a.bounds_extent.x*a.bounds_extent.x+a.bounds_extent.y*a.bounds_extent.y+a.bounds_extent.z*a.bounds_extent.z)+float(step),FLT_MAX};
        a.groups.push_back({0,bounds});a.parents.emplace_back();a.group_levels[0].push_back(group);a.root_group_levels[0].push_back(group);
        Page page;page.count=count;page.pinned=true;
        page.compressed.resize(nanite_meshopt_encodeVertexBufferBound(words.size(),sizeof(uint4)));
        size_t bytes=nanite_meshopt_encodeVertexBuffer(page.compressed.data(),page.compressed.size(),words.data(),words.size(),sizeof(uint4));
        require(bytes!=0u,"Voxel page encode failed");page.compressed.resize(bytes);s.pages.push_back(std::move(page));
        s.stored_triangles+=size_t(count)*12u;
    }
}
