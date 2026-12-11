// Included in renderer namespace, after camera and viewport helpers.
static void draw_volume_debug()
{
    if(!init::ARCHIVE_MODE||!CAMERA)return;
    static int slice[2]{0,0};
    static int offset[2]{0,0};
    const char *planes[]={"XZ (top)","XY (front)","ZY (side)"};
    const unsigned dimensions[3][3]={{0,2,1},{0,1,2},{2,1,0}};
    for(unsigned mode=0;mode<2;++mode) {
        bool &show=mode?init::SHOW_STREAM_CHUNKS:init::SHOW_RENDER_CHUNKS;
        if(!show)continue;
        ImGui::SetNextWindowSize(ImVec2(420,500),ImGuiCond_FirstUseEver);
        if(ImGui::Begin(mode?"Streamed chunks":"Render volume",&show)) {
            ImGui::Combo("Plane",&slice[mode],planes,3);
            ImGui::SliderInt("Slice offset (chunks)",&offset[mode],-32,32);
            const auto *dim=dimensions[slice[mode]];
            const unsigned a=dim[0],b=dim[1],normal=dim[2];
            const auto &center=init::RENDER_CENTER;
            const float size=init::CHUNK_SIZE;
            const auto active=init::ACTIVE_WINDOW;
            const auto desired=init::stream_window(center);
            const auto requested=init::REGION_JOB.valid()?init::REQUEST_WINDOW:desired;
            const double resident_center[3]={double(active.cell.x)+.5,double(active.cell.y)+.5,double(active.cell.z)+.5};
            const double render_center[3]={center[0]/size,center[1]/size,center[2]/size};
            const double request_center[3]={double(requested.cell.x)+.5,double(requested.cell.y)+.5,double(requested.cell.z)+.5};
            const int64_t layer=int64_t(std::floor(render_center[normal]))+offset[mode];
            const auto avail=ImGui::GetContentRegionAvail();
            const float side=std::max(100.f,std::min(avail.x,std::min(avail.y-100.f,500.f)));
            const auto origin=ImGui::GetCursorScreenPos();
            const ImVec2 mid(origin.x+side*.5f,origin.y+side*.5f);
            const double range=std::max(init::RENDER_AXES[a],init::RENDER_AXES[b])+3.;
            const float scale=float(side/(2.*range));
            auto point=[&](double x,double y){return ImVec2(mid.x+float(x-render_center[a])*scale,mid.y-float(y-render_center[b])*scale);};
            auto *draw=ImGui::GetWindowDrawList();
            draw->PushClipRect(origin,ImVec2(origin.x+side,origin.y+side),true);
            draw->AddRectFilled(origin,ImVec2(origin.x+side,origin.y+side),IM_COL32(19,24,31,255),5.f);
            const int grid_step=std::max(1,int(std::ceil(12.f/scale)));
            for(int k=-int(range);k<=int(range);k+=grid_step) {
                const double x=std::floor(render_center[a])+k,y=std::floor(render_center[b])+k;
                draw->AddLine(point(x,render_center[b]-range),point(x,render_center[b]+range),IM_COL32(75,90,105,65));
                draw->AddLine(point(render_center[a]-range,y),point(render_center[a]+range,y),IM_COL32(75,90,105,65));
            }
            size_t occupied=0,eligible=0,visible=0;
            const auto *samples=init::NANITE->renderer?&init::NANITE->renderer->vis.basic_visible_cells:nullptr;
            if(init::ACTIVE_SOURCE) {
                const auto &cells=init::ACTIVE_SOURCE->get()->data->basic_occupied_cells;
                for(const auto &c:cells) {
                    if(c[normal]!=layer)continue;
                    ++occupied;
                    const bool inside=init::render_cell_intersects(c);
                    eligible+=inside;
                    const bool sampled=inside&&samples&&std::binary_search(samples->begin(),samples->end(),c);
                    visible+=sampled;
                    if(!mode&&!inside)continue;
                    if(std::abs(double(c[a])-render_center[a])>range+1.||
                        std::abs(double(c[b])-render_center[b])>range+1.)continue;
                    const auto lo=point(double(c[a]),double(c[b]+1));
                    const auto hi=point(double(c[a]+1),double(c[b]));
                    const ImU32 color=mode?(inside?IM_COL32(60,144,230,210):IM_COL32(80,115,157,150)):(sampled?IM_COL32(40,224,158,240):IM_COL32(45,115,91,155));
                    draw->AddRectFilled(lo,hi,color);
                }
            }
            auto ellipse=[&](const double *c,double rx,double ry,double rz,ImU32 color,float thickness) {
                if(rx<=0||ry<=0||rz<=0)return;
                const double dz=(double(layer)+.5-c[normal])/rz;
                if(std::abs(dz)>1.)return;
                const double shrink=std::sqrt(std::max(0.,1.-dz*dz));
                ImVec2 previous=point(c[a]+rx*shrink,c[b]);
                for(int i=1;i<=128;++i) {
                    const double t=6.283185307179586*double(i)/128.;
                    const auto next=point(c[a]+rx*shrink*std::cos(t),c[b]+ry*shrink*std::sin(t));
                    draw->AddLine(previous,next,color,thickness);previous=next;
                }
            };
            if(mode) {
                if(init::BASIC_REGION_READY&&active.axes[normal])
                    ellipse(resident_center,active.axes[a],active.axes[b],active.axes[normal],IM_COL32(90,170,255,255),2.f);
                if(!init::CHUNKS_FROZEN)
                    ellipse(request_center,requested.axes[a],requested.axes[b],requested.axes[normal],IM_COL32(255,185,75,235),1.5f);
            }
            ellipse(render_center,init::RENDER_AXES[a],init::RENDER_AXES[b],init::RENDER_AXES[normal],IM_COL32(64,235,185,255),2.f);
            const float p[3]={CAMERA->pos.x/size,CAMERA->pos.y/size,CAMERA->pos.z/size};
            draw->AddCircleFilled(point(p[a],p[b]),4.f,IM_COL32(255,235,150,255),16);
            const char *axis_name[]={"X","Y","Z"};
            draw->AddText(ImVec2(origin.x+8,origin.y+8),IM_COL32(210,220,235,255),axis_name[b]);
            draw->AddText(ImVec2(origin.x+side-18,origin.y+side-22),IM_COL32(210,220,235,255),axis_name[a]);
            draw->PopClipRect();
            ImGui::Dummy(ImVec2(side,side));
            ImGui::Text("Slice %lld | %zu resident occupied cells",(long long)layer,occupied);
            if(mode)ImGui::TextWrapped("Blue: resident | muted: halo | amber: requested nominal volume | green: render boundary");
            else ImGui::TextWrapped("%zu eligible / %zu sampled visible cells. Bright green: sampled visible; muted green: eligible; gold: camera. Thin surfaces may be missed by sampling.",eligible,visible);
        }
        ImGui::End();
    }
}
