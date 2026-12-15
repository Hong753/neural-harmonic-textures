#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "nht_mesh_simplify.h"

// Coordinates below are in units of the finest cell. The adaptive lattice
// divides each 8-cell block by 1, 2 or 4. Tile halos include the coarsest
// distance kernel and the adjacent blocks needed for level selection.
namespace surface {
namespace py = pybind11;
constexpr int N=128, B=8, H=24, D=N+2*H, G=D/B;
constexpr int block_count=G*G*G;
using RGB = std::array<unsigned char,3>;
struct V {
    float x=0,y=0,z=0;
    V operator+(V b)const{return {x+b.x,y+b.y,z+b.z};}
    V operator-(V b)const{return {x-b.x,y-b.y,z-b.z};}
    V operator*(float a)const{return {a*x,a*y,a*z};}
    void add(V b){x+=b.x;y+=b.y;z+=b.z;}
};
inline float dot(V a,V b){return a.x*b.x+a.y*b.y+a.z*b.z;}
inline float len2(V a){return dot(a,a);}
inline V unit(V a){return a*(1.f/std::sqrt(std::max(len2(a),1.e-20f)));}
inline V cross(V a,V b){return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}
struct Key {
    int x,y,z;
    bool operator==(const Key &b)const{return x==b.x && y==b.y && z==b.z;}
};
struct Hash {
    size_t operator()(const Key &p)const{
        return unsigned(p.x)*73856093u ^ unsigned(p.y)*19349663u ^ unsigned(p.z)*83492791u;
    }
};
inline int idx(int x,int y,int z){return x+D*(y+D*z);}
inline int block(int x,int y,int z){return x/B+G*(y/B+G*(z/B));}

// The scratch file is internal and temporary. Fixed point quantization is
// 1/256 of a fine cell. Surface orientations always face the source camera.
struct Sample {
    uint16_t x,y,z;
    int8_t nx,ny,nz;
    RGB rgb;
    uint8_t flags, footprint;
};
static_assert(sizeof(Sample)==14);
struct Page {std::streamoff pos; size_t count; int dx,dy,dz;};
struct Bucket {
    std::vector<Page> pages;

};
struct Spool {
    std::fstream file;
    std::unordered_map<Key,Bucket,Hash> bins;
    std::vector<Key> order;
    std::unordered_map<Key,std::vector<Sample>,Hash> pending;
    uint64_t records=0, primary=0, anchors=0, buffered=0;
    bool sealed=false;
    explicit Spool(const std::string &path) {
        file.exceptions(std::ios::badbit|std::ios::failbit);
        file.open(path,std::ios::in|std::ios::out|std::ios::binary|std::ios::trunc);
    }
    // Write each observation once. Boundary pages are referenced by all
    // incident tiles, using an exact integer translation when replayed.
    void flush(Key k,std::vector<Sample> &buf) {
        if(buf.empty()) return;
        auto home=[](int j){return int(std::floor((j+1)/3.0));};
        int x=home(k.x),y=home(k.y),z=home(k.z);
        int a=k.x-3*x,b=k.y-3*y,c=k.z-3*z;
        auto pos=file.tellp();
        for(int dz=std::min(c,0);dz<=std::max(0,c);++dz)
        for(int dy=std::min(b,0);dy<=std::max(0,b);++dy)
        for(int dx=std::min(a,0);dx<=std::max(0,a);++dx)
            bins[{x+dx,y+dy,z+dz}].pages.push_back({pos,buf.size(),-dx*N,-dy*N,-dz*N});
        file.write(reinterpret_cast<const char*>(buf.data()),buf.size()*sizeof(Sample));
        buffered-=buf.size();
        std::vector<Sample>().swap(buf);
    }
    void release_buffers() {
        for(auto &kv:pending) flush(kv.first,kv.second);
        pending.clear();
    }
    void push(V p,V n,RGB color,int flags,float footprint) {
        auto bucket=[](float a){int t=int(std::floor(a/N));float f=a-t*N;
            return t*3-(f<H)+(f>=N-H);};
        Key k{bucket(p.x),bucket(p.y),bucket(p.z)};
        auto quant=[](float a){
            float f=a-std::floor(a/N)*N;
            return uint16_t(H*256+std::clamp(int(f*256),0,N*256-1));
        };
        auto &buf=pending[k];
        buf.push_back({quant(p.x),quant(p.y),quant(p.z),
            int8_t(std::round(127*n.x)),int8_t(std::round(127*n.y)),int8_t(std::round(127*n.z)),
            color,uint8_t(flags),uint8_t(std::min(255.f,16*footprint))});
        ++primary;++records;++buffered;
        anchors+=flags&1;
        if(buf.size()>=4096) flush(k,buf);
        if(buffered>8000000) release_buffers();
    }
    size_t seal() {
        if(!sealed){
            release_buffers();
            file.flush();
            for(auto &kv:bins) order.push_back(kv.first);
            std::sort(order.begin(),order.end(),[](Key a,Key b){
                return std::tie(a.z,a.y,a.x)<std::tie(b.z,b.y,b.x);
            });
            sealed=true;
        }
        return order.size();
    }
};
struct Point {
    V normal, position, color;
    float weight=0;
    int next=-1;
    bool measured=false;
};
struct Block {
    V sum;
    float weight=0, edge=0, supported=0;
    int initial=4, level=4;
};
// Positive outside, negative inside. Do not average opposite signed
// distances across the two sides of a thin board. A second accumulator
// is activated for observations in the opposite normal hemisphere.
struct Direction {
    V n,c;
    float sum=0,weight=0,nearest=1e20f;
    void add(V normal,V color,float distance,float weight_in,float d2) {
        n.add(normal*weight_in);
        c.add(color*weight_in);
        sum+=distance*weight_in;
        weight+=weight_in;
        nearest=std::min(nearest,d2);
    }
};
struct Field {
    Direction dir[2];
    void add(const Point &p,V diff,float norm2,float d2,float truncation) {
        float t=1.f-norm2;
        float w=p.weight*t*t*t;
        if(w<1.e-6f) return;
        float sdf=std::clamp(dot(p.normal,diff),-truncation,truncation);
        int k=dot(dir[0].n,p.normal)<0;
        dir[k].add(p.normal,p.color,sdf,w,d2);
    }
    const Direction &select() const {
        auto &a=dir[0], &b=dir[1];
        if(!b.weight) return a;
        // For opposing sheets take the nearer supported sheet. Very weak
        // outliers should not overwhelm the local direction estimate.
        if(b.weight<.03f*a.weight) return a;
        if(a.weight<.03f*b.weight) return b;
        if(std::abs(a.nearest-b.nearest)<1.e-5f) return a.weight>=b.weight?a:b;
        return a.nearest<b.nearest?a:b;
    }
};
struct Node {
    V color,normal;
    float d;
    int index;
};
struct Vertex {
    V pos,color;
    float weight=0;
};
using Face=std::array<int,3>;
struct Volume {
    float h, band;
    Spool spool;
    std::vector<Vertex> vertices;
    std::vector<Face> faces;
    std::unordered_map<Key,int,Hash> seams;
    std::array<uint64_t,3> levels{};
    uint64_t opposite=0, nodes=0;
    size_t processed=0;
    bool taken=false;
    Volume(std::string path,float pitch,float trunc):h(pitch),band(trunc),spool(path){
        if(!(h>0 && h<=.1f && band>=1.5f && band<=2.f)) throw std::invalid_argument("Invalid adaptive pitch or band");
    }
    template<typename T> using A=py::array_t<T,py::array::c_style|py::array::forcecast>;
    void integrate(A<float> z, A<float> normals,A<uint8_t> rgb,A<bool> hit,A<double> K,A<double> pose) {
        if(spool.sealed) throw std::runtime_error("Cannot add frames after extraction starts");
        if(z.ndim()!=2||hit.ndim()!=2||rgb.ndim()!=3||normals.ndim()!=3||
           normals.shape(2)!=3||rgb.shape(2)!=3||K.ndim()!=2||K.shape(0)!=3||K.shape(1)!=3||
           pose.ndim()!=2||pose.shape(0)!=4||pose.shape(1)!=4)
            throw std::invalid_argument("Invalid adaptive input shapes");
        int W=z.shape(1),L=z.shape(0);
        for(int i=0;i<2;++i) if(rgb.shape(i)!=z.shape(i)||normals.shape(i)!=z.shape(i)||hit.shape(i)!=z.shape(i))
            throw std::invalid_argument("Mismatched depth and appearance maps");
        const float *Z=z.data(), *ns=normals.data();
        auto *img=rgb.data();
        auto *measured=hit.data();
        auto *k=K.data(),*m=pose.data();
        float fx=k[0],fy=k[4],cx=k[2],cy=k[5];
        V right{float(m[0]),float(m[4]),float(m[8])},down{float(m[1]),float(m[5]),float(m[9])},
          forward{float(m[2]),float(m[6]),float(m[10])},origin{float(m[3]/h),float(m[7]/h),float(m[11]/h)};
        if(!(fx>0 && fy>0) || !std::isfinite(fx+fy+cx+cy+len2(origin)+len2(forward)+len2(down)+len2(right)))
            throw std::invalid_argument("Non-finite adaptive camera");
        py::gil_scoped_release release;
        for(int y=0;y<L;++y)for(int x=0;x<W;++x){
            int i=y*W+x;
            float d=Z[i];
            if(!(d>0 && std::isfinite(d))) continue;
            V ray{(x+.5f-cx)/fx,(y+.5f-cy)/fy,1};
            V world=(right*ray.x+down*ray.y+forward)*(d/h)+origin;
            if(!(len2(world)<1.e15f)) throw std::runtime_error("Bad camera registration or scene units");
            V n{ns[3*i],ns[3*i+1],ns[3*i+2]};
            bool prior=len2(n)>.5f && std::isfinite(len2(n));
            bool detail=false;
            float footprint=d/(h*std::min(fx,fy));
            V t[2]{};
            // One-sided finite differences at silhouettes. Favor a local
            // depth normal when an object missed by the predictor is measured.
            for(int axis=0;axis<2;++axis) {
                int stride=axis?W:1, a=axis?y:x,size=axis?L:W;
                float best=std::max(.015f*d,2.f*h);
                for(int dir:{-1,1}) {
                    if(a+dir<0||a+dir>=size)continue;
                    int j=i+dir*stride;
                    float dz=Z[j]-d;
                    if(!(Z[j]>0) || std::abs(dz)>std::max(.02f*d,3*h)) {detail=true;continue;}
                    if(prior) {
                        V other{ns[3*j],ns[3*j+1],ns[3*j+2]};
                        if(len2(other)>.5f && std::abs(dot(other,n))<.92f) detail=true;
                    }
                    if(std::abs(dz)>=best)continue;
                    best=std::abs(dz);
                    t[axis]=ray*(dir*dz)+(axis?V{0,Z[j]/fy,0}:V{Z[j]/fx,0,0});
                }
            }
            V geom=unit(cross(t[0],t[1]));
            if(!prior) n=geom;
            if(len2(n)<.5f) {
                if(!measured[i])continue;
                n=unit(ray);
            }
            if(dot(n,ray)>0)n=n*(-1);
            if(dot(geom,ray)>0)geom=geom*(-1);
            if(measured[i] && len2(geom)>.5f && dot(geom,n)>.7f) n=unit(n+geom*.3f);
            if(std::abs(dot(n,ray))<.08f)continue;
            // Subsample redundant near-field observations, retaining boundaries.
            int stride=std::clamp(int(1/std::max(.01f,footprint)),1,3);
            if(!detail && (x%stride || y%stride))continue;
            V nw=unit(right*n.x+down*n.y+forward*n.z);
            spool.push(world,nw,{img[3*i],img[3*i+1],img[3*i+2]},int(measured[i])+2*int(detail),footprint);
        }
    }
    // Halo samples use tile-relative coordinates. Only edges with their
    // lower endpoint inside the tile are emitted. Vertices straddling a
    // tile face are keyed by their global leaf coordinates and shared.
    int vertex(int x,int y,int z,int step,Key tile,std::vector<int> &ids) {
        int &id=ids[idx(x,y,z)];
        if(id!=-1)return id;
        if(vertices.size()>=size_t(std::numeric_limits<int>::max())) throw std::runtime_error("Mesh exceeds int32 indexing");
        id=int(vertices.size());
        if(x<H||y<H||z<H||x+step>=H+N||y+step>=H+N||z+step>=H+N){
            Key k{tile.x*N+x-H,tile.y*N+y-H,tile.z*N+z-H};
            auto it=seams.emplace(k,id);
            if(!it.second) {
                id=it.first->second;
                return id;
            }
        }
        vertices.push_back({});
        return id;
    }
    void polygonize(Key tile,const std::vector<Block>& blocks,const std::vector<Node>& data,
                    const std::vector<int>& grid,std::vector<int>& ids) {
        V org{float(tile.x*N-H),float(tile.y*N-H),float(tile.z*N-H)};
        const int offset[3]={1,D,D*D};
        // Minimal-edge traversal for dual surface nets. The four incident
        // leaves need not have equal sizes. A repeated coarse leaf produces
        // a transition triangle in place of a quad.
        for(auto &v:data){
            int x=v.index%D,y=(v.index/D)%D,z=v.index/(D*D);
            if(x<H||y<H||z<H||x>=H+N||y>=H+N||z>=H+N)continue;
            int coord[3]={x,y,z};
            for(int a=0;a<3;++a){
                const int b=(a+1)%3,c=(a+2)%3;
                int step=4,sizes[4],loc[4][3];
                for(int i=0;i<4;++i) {
                    int *q=loc[i];
                    q[a]=coord[a]; q[b]=coord[b]-(i==0||i==3); q[c]=coord[c]-(i<2);
                    sizes[i]=blocks[block(q[0],q[1],q[2])].level;
                    step=std::min(step,sizes[i]);
                }
                if((x|y|z)&(step-1))continue;
                int end=grid[v.index+offset[a]*step];
                if(end<0)continue;
                auto &w=data[end];
                if((v.d<0)==(w.d<0))continue;
                // Reject an artificial crossing from unrelated facing
                // observations in empty space between objects.
                if(dot(v.normal,w.normal)<-.2f) continue;
                int corners[4],num=0;
                for(int i=0;i<4;++i) {
                    auto *p=loc[i];int s=sizes[i];
                    int id=vertex(p[0]&-s,p[1]&-s,p[2]&-s,s,tile,ids);
                    if(num && (id==corners[0]||id==corners[num-1]))continue;
                    corners[num++]=id;
                }
                if(num<3)continue;
                float t=std::clamp(v.d/(v.d-w.d),.0001f,.9999f);
                V color=v.color*(1-t)+w.color*t;
                V hit=org+V{float(x),float(y),float(z)}+V{float(a==0),float(a==1),float(a==2)}*(step*t);
                for(int i=0;i<num;++i){
                    auto &r=vertices[corners[i]];
                    r.pos.add(hit);r.color.add(color);r.weight+=1;
                }
                if(v.d>=0)std::reverse(corners,corners+num);
                faces.push_back({corners[0],corners[1],corners[2]});
                if(num==4)faces.push_back({corners[0],corners[2],corners[3]});
            }
        }
    }

    void tile_surface(Key tile, Bucket &bin) {
        // Scratch arrays are reused per tile. No scene-sized dense lattice.
        std::vector<int> index(D*D*D,-1);
        std::vector<Block> blocks(block_count);
        std::vector<Point> points;
        std::vector<Sample> page;
        for(auto part:bin.pages) {
            page.resize(part.count);
            spool.file.seekg(part.pos);
            spool.file.read(reinterpret_cast<char*>(page.data()),part.count*sizeof(Sample));
            for(auto s:page){
                int x=(s.x>>8)+part.dx,y=(s.y>>8)+part.dy,z=(s.z>>8)+part.dz;
                if(std::min({x,y,z})<0 || std::max({x,y,z})>=D)
                    throw std::runtime_error("Invalid tile membership in scratch stream");
                V n=unit(V{float(s.nx),float(s.ny),float(s.nz)});
                auto &b=blocks[block(x,y,z)];
                float footprint=s.footprint/16.f;
                bool lidar=s.flags&1;
                float w=(lidar?4.f:1.f)/std::max(1.f,footprint);
                b.sum.add(n*w); b.weight+=w;
                if(footprint<=1.6f) {
                    b.supported+=w;
                    if(s.flags&2) b.edge+=w;
                }
                if(x<H-8||y<H-8||z<H-8||x>=H+N+8||y>=H+N+8||z>=H+N+8)continue;
                int &head=index[idx(x,y,z)],j=head;
                while(j>=0 && dot(points[j].normal,n)<0)j=points[j].next;
                if(j<0){
                    j=int(points.size());
                    points.emplace_back(); points[j].next=head;head=j;
                }
                auto &p=points[j];
                p.normal.add(n*w);
                p.position.add(V{(s.x+.5f)/256+part.dx,(s.y+.5f)/256+part.dy,(s.z+.5f)/256+part.dz}*w);
                p.color.add(V{float(s.rgb[0]),float(s.rgb[1]),float(s.rgb[2])}*w);
                p.weight+=w;
                p.measured|=lidar;
            }
        }
        if(points.empty())return;
        for(auto &p:points){
            p.position=p.position*(1.f/p.weight);
            p.normal=unit(p.normal);
            p.color=p.color*(1.f/p.weight);
            p.weight=(p.measured?3.f:1.f)*std::min(2.f,std::sqrt(p.weight));
        }
        // Analyze orientation concentration and angular differences across
        // occupied neighbors. Opposing surfaces can lie in different blocks
        // even at a perfectly aligned thin sheet.
        const int off[6]={-1,1,-G,G,-G*G,G*G};
        for(int z=1;z<G-1;++z)for(int y=1;y<G-1;++y)for(int x=1;x<G-1;++x){
            int j=x+G*(y+G*z);
            auto &b=blocks[j];
            if(!b.weight)continue;
            float coherence=std::sqrt(len2(b.sum))/b.weight;
            bool fine=coherence<.94f || (b.edge>=2 && b.edge>=.04f*b.weight);
            bool medium=coherence<.988f || b.edge>=1;
            for(int d:off){
                auto &other=blocks[j+d];
                if(!other.weight) continue;
                float angle=dot(unit(b.sum),unit(other.sum));
                if(angle<.82f)fine=true;
                if(angle<.965f)medium=true;
            }
            bool resolved=b.supported>=std::min(3.f,b.weight*.12f);
            b.initial=(fine&&resolved)?1:((fine||medium)?2:4);
        }
        // A one-block transition limits touching leaf pitch ratios to 2:1.
        for(int z=2;z<G-2;++z)for(int y=2;y<G-2;++y)for(int x=2;x<G-2;++x){
            int j=x+G*(y+G*z);
            auto &b=blocks[j]; b.level=b.initial;
            if(b.level==4) {
                for(int k=-1;k<=1;++k)for(int l=-1;l<=1;++l)for(int m=-1;m<=1;++m)
                    if(blocks[j+k+G*(l+m*G)].initial==1)b.level=2;
            }
            if(b.weight && std::min({x,y,z})>=H/B && std::max({x,y,z})<(H+N)/B)
                ++levels[b.level==1?0:(b.level==2?1:2)];
        }

        // Assign a unique support radius to each shared node, including
        // transition faces. Inactive fine points never allocate a field.
        std::vector<uint8_t> pitch(D*D*D,0);
        for(int z=H-B;z<H+N+B;z+=B)for(int y=H-B;y<H+N+B;y+=B)for(int x=H-B;x<H+N+B;x+=B){
            int step=blocks[block(x,y,z)].level;
            for(int k=z;k<=z+B;k+=step)for(int l=y;l<=y+B;l+=step)for(int m=x;m<=x+B;m+=step){
                auto &a=pitch[idx(m,l,k)];
                if(!a || step<a)a=step;
            }
        }
        std::fill(index.begin(),index.end(),-1);
        std::vector<Field> field;
        std::vector<int> keys;
        for(auto &p:points){
            V v=p.position;
            for(int s:{1,2,4}){
                // A point-to-plane TSDF with compact Euclidean support.
                // Horizontal and vertical support shrink with grid pitch.
                float r=band*s, inv=1.f/(r*r);
                int x0=std::max(H,int(std::ceil((v.x-r)/s))*s),x1=std::min(H+N,int(v.x+r));
                int y0=std::max(H,int(std::ceil((v.y-r)/s))*s),y1=std::min(H+N,int(v.y+r));
                int z0=std::max(H,int(std::ceil((v.z-r)/s))*s),z1=std::min(H+N,int(v.z+r));
                for(int z=z0;z<=z1;z+=s)for(int y=y0;y<=y1;y+=s)for(int x=x0;x<=x1;x+=s){
                    int key=idx(x,y,z);
                    if(pitch[key]!=s)continue;
                    V diff=V{float(x),float(y),float(z)}-v;
                    float d2=len2(diff);
                    if(d2*inv>=1.f)continue;
                    int &j=index[key];
                    if(j<0) {j=int(field.size());field.emplace_back();keys.push_back(key);}
                    field[j].add(p,diff,d2*inv,d2,r);
                }
            }
        }
        std::vector<Node> data;
        data.reserve(field.size());
        for(size_t j=0;j<field.size();++j){
            auto &f=field[j];
            const auto &a=f.select();
            int k=keys[j];
            if(a.weight<1.e-4f || len2(a.n)<1.e-14f) {index[k]=-1;continue;}
            if(f.dir[1].weight>0)++opposite;
            index[k]=int(data.size());
            data.push_back({a.c*(1.f/a.weight),unit(a.n),a.sum/a.weight,k});
        }
        nodes+=data.size();
        std::vector<Field>().swap(field);
        std::vector<int> ids(D*D*D,-1);
        polygonize(tile,blocks,data,index,ids);
    }

    size_t seal(){return spool.seal();}
    void process() {
        if(!spool.sealed||processed>=spool.order.size()||taken)throw std::runtime_error("No pending tiles");
        Key k=spool.order[processed];
        py::gil_scoped_release release;
        tile_surface(k,spool.bins.at(k));
        ++processed;
    }
    py::dict stats()const{
        py::dict s;
        s["observations"]=spool.primary; s["measured_observations"]=spool.anchors;
        s["scratch_bytes"]=spool.records*sizeof(Sample);
        s["tile_count"]=spool.order.size();s["levels_fine_to_coarse"]=levels;
        s["directional_nodes_with_halo"]=nodes;s["two_directions_with_halo"]=opposite;
        return s;
    }
    py::tuple finish(){
        if(!spool.sealed||processed!=spool.order.size()||taken)throw std::runtime_error("Incomplete adaptive surface");
        taken=true;spool.file.close();
        if(faces.empty())throw std::runtime_error("No supported crossings. Check camera registration, depth support and pitch.");
        std::unordered_map<Key,int,Hash>().swap(seams);
        std::vector<int> remap(vertices.size(),-1);
        for(auto f:faces)for(int i:f)remap[i]=0;
        int count=0;for(int &i:remap)if(i==0)i=count++;
        py::array_t<double> xyz({count,3}),rgb({count,3});
        py::array_t<int> tris({py::ssize_t(faces.size()),py::ssize_t(3)});
        auto X=xyz.mutable_unchecked<2>(); auto C=rgb.mutable_unchecked<2>(); auto T=tris.mutable_unchecked<2>();
        for(size_t i=0;i<vertices.size();++i) {
            auto &v=vertices[i];int k=remap[i];if(k<0)continue;
            V p=v.pos*(h/v.weight),c=v.color*(1.f/(255*v.weight));
            X(k,0)=p.x;X(k,1)=p.y;X(k,2)=p.z;
            C(k,0)=std::clamp(c.x,0.f,1.f);C(k,1)=std::clamp(c.y,0.f,1.f);C(k,2)=std::clamp(c.z,0.f,1.f);
        }
        std::vector<Vertex>().swap(vertices);
        for(size_t i=0;i<faces.size();++i)for(int j=0;j<3;++j)T(i,j)=remap[faces[i][j]];
        std::vector<Face>().swap(faces);
        return py::make_tuple(xyz,rgb,tris);
    }
};
} // namespace surface

PYBIND11_MODULE(_nht_adaptive, m) {
    namespace py=pybind11;
    using surface::Volume;
    bind_mesh_simplify(m);
    py::class_<Volume>(m,"Volume")
        .def(py::init<std::string,float,float>())
        .def("integrate",&Volume::integrate)
        .def("seal",&Volume::seal)
        .def("process",&Volume::process)
        .def("finish",&Volume::finish)
        .def("stats",&Volume::stats);
}
