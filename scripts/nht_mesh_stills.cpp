// Stream Open3D triangles into independent CPU z-buffers at recorded cameras.
// No mesh-sized arrays, GPU context, graphics window or secondary geometry file.
#include "nht_preview_ply.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace {
using Byte=unsigned char;
struct Vec {
    double x,y,z;
    Vec operator+(Vec b)const{return {x+b.x,y+b.y,z+b.z};}
    Vec operator-(Vec b)const{return {x-b.x,y-b.y,z-b.z};}
    Vec operator*(double k)const{return {x*k,y*k,z*k};}
    double dot(Vec b)const{return x*b.x+y*b.y+z*b.z;}
    Vec cross(Vec b)const{return {y*b.z-z*b.y,z*b.x-x*b.z,x*b.y-y*b.x};}
    Vec unit()const{return *this*(1./std::sqrt(std::max(1.e-35,dot(*this))));}
};
template<typename T> T read_scalar(const Byte* p){T v;std::memcpy(&v,p,sizeof(T));return v;}
Vec coords(const Byte* p, int bytes){
    if(bytes==8)return {read_scalar<double>(p),read_scalar<double>(p+8),read_scalar<double>(p+16)};
    return {read_scalar<float>(p),read_scalar<float>(p+4),read_scalar<float>(p+8)};
}
struct Vertex {Vec p,n,rgb;};
struct Tri {Vertex a,b,c;};
struct RGB {Byte r,g,b;};
static_assert(sizeof(RGB)==3,"RGB24 required");

// A direct-mapped cache with 4,096 pages of 512 vertices. Vertex order can
// differ from face order, so keep this bounded even for scattered indices.
class VertexPages {
    static constexpr uint64_t chunk=512, slots=4096;
    const PlyLayout& layout;
    std::ifstream in;
    std::array<uint64_t,slots> tags;
    std::unique_ptr<Byte[]> bytes;
public:
    VertexPages(const std::string& path, const PlyLayout& m):layout(m),in(path,std::ios::binary),
      bytes(new Byte[slots*chunk*m.stride]){tags.fill(UINT64_MAX);}
    Vertex get(uint32_t id){
        if (id>=layout.vertices) throw std::runtime_error("Invalid vertex index");
        uint64_t page=id/chunk, slot=page%slots, start=page*chunk;
        Byte* data=bytes.get()+slot*chunk*layout.stride;
        if(tags[slot]!=page){
            in.seekg(layout.data_offset+start*layout.stride);
            if(!in.read(reinterpret_cast<char*>(data),std::min(chunk,layout.vertices-start)*layout.stride))
                throw std::runtime_error("Cannot read vertex page");
            tags[slot]=page;
        }
        auto p=data+(id-start)*layout.stride;
        Vertex v{coords(p,layout.coord_bytes), {}, {206.,206.,206.}};
        if(!std::isfinite(v.p.dot(v.p)))throw std::runtime_error("Non-finite coordinates");
        if(layout.normal_offset>=0){
            v.n=coords(p+layout.normal_offset,layout.coord_bytes);
            if(!std::isfinite(v.n.dot(v.n)))v.n={};
        }
        if(layout.color_offset>=0) {
            const Byte* c=p+layout.color_offset;
            v.rgb={double(c[0]),double(c[1]),double(c[2])};
        }
        return v;
    }
};
inline Byte byte(double x){return Byte(std::clamp(x+.5,0.,255.));}
inline RGB pack(Vec c){return {byte(c.x),byte(c.y),byte(c.z)};}

struct Frame {
    int w=0,h=0;
    double fx,fy,cx,cy;
    Vec origin,rx,ry,rz;
    std::vector<float> depth;
    std::vector<RGB> color,clay;
    static constexpr double near_z=.01;
    Vec rotate(Vec p) const{return {p.dot(rx),p.dot(ry),p.dot(rz)};}
    Vec project(Vec world) const{
        Vec p=rotate(world-origin);
        return {fx*p.x+cx*p.z,fy*p.y+cy*p.z,p.z};
    }
    void triangle(Vertex a,Vertex b,Vertex c,Vec face) {
        for(auto* v:{&a,&b,&c}){
            double iz=1./v->p.z;
            v->p={v->p.x*iz,v->p.y*iz,iz};
        }
        Vec A=a.p,B=b.p,C=c.p;
        double minx=std::max(0.,std::ceil(std::min({A.x,B.x,C.x})-.5));
        double miny=std::max(0.,std::ceil(std::min({A.y,B.y,C.y})-.5));
        double maxx=std::min(double(w-1),std::floor(std::max({A.x,B.x,C.x})-.5));
        double maxy=std::min(double(h-1),std::floor(std::max({A.y,B.y,C.y})-.5));
        if(minx>maxx || miny>maxy)return;
        double det=(B.y-C.y)*(A.x-C.x)+(C.x-B.x)*(A.y-C.y);
        if(std::abs(det)<1.e-12)return;
        for(int y=int(miny);y<=int(maxy);++y)for(int x=int(minx);x<=int(maxx);++x) {
            double dx=x+.5-C.x,dy=y+.5-C.y;
            double p=((B.y-C.y)*dx+(C.x-B.x)*dy)/det;
            double q=((C.y-A.y)*dx+(A.x-C.x)*dy)/det,r=1.-p-q;
            if(std::min({p,q,r})< -1.e-8)continue;
            p*=A.z;q*=B.z;r*=C.z;
            double invz=p+q+r;
            int i=y*w+x;
            if(invz<=depth[i])continue;
            depth[i]=float(invz);
            color[i]=pack((a.rgb*p+b.rgb*q+c.rgb*r)*(1./invz));
            Vec n=(a.n*p+b.n*q+c.n*r)*(1./invz);
            n=(n.dot(n)<.1 || std::abs(n.dot(face))<.75)?face:n.unit();
            n=rotate(n);
            if(n.dot({(x+.5-cx)/fx,(y+.5-cy)/fy,1.})>0)n=n*(-1.);
            double light=.70*std::max(0.,n.dot({-.45,-.65,-.61}))+.27*std::max(0.,n.dot({.79,-.22,-.57}));
            light*=.74+.26/(1.+.03/(invz*invz));
            clay[i]=pack(Vec{56,62,72}+Vec{191,184,169}*light);
        }
    }
    void draw(const Tri& t) {
        const Vec a=project(t.a.p),b=project(t.b.p),c=project(t.c.p);
        if((a.z<near_z && b.z<near_z && c.z<near_z) ||
           (a.x<0&&b.x<0&&c.x<0)||(a.y<0&&b.y<0&&c.y<0)||
           (a.x>w*a.z&&b.x>w*b.z&&c.x>w*c.z)||(a.y>h*a.z&&b.y>h*b.z&&c.y>h*c.z))return;
        Vec face=(t.b.p-t.a.p).cross(t.c.p-t.a.p).unit();
        Vertex pts[3]={t.a,t.b,t.c};
        pts[0].p=a;pts[1].p=b;pts[2].p=c;
        if(a.z>=near_z && b.z>=near_z && c.z>=near_z){
            triangle(pts[0],pts[1],pts[2],face);
            return;
        }
        Vertex poly[4];
        int k=0;
        for(int i=0;i<3;++i){
            Vertex x=pts[i],y=pts[(i+1)%3];
            if(x.p.z>=near_z)poly[k++]=x;
            if((x.p.z>=near_z)!=(y.p.z>=near_z)){
                double s=(near_z-x.p.z)/(y.p.z-x.p.z);
                poly[k++]={x.p+(y.p-x.p)*s,x.n+(y.n-x.n)*s,x.rgb+(y.rgb-x.rgb)*s};
            }
        }
        for(int j=1;j+1<k;++j)triangle(poly[0],poly[j],poly[j+1],face);
    }
    void write(const std::string& base) const {
        for(int style=0;style<2;++style){
            std::ofstream out(base+(style?"-clay.ppm":"-color.ppm"),std::ios::binary);
            out<<"P6\n"<<w<<" "<<h<<"\n255\n";
            const auto& pixels=style?clay:color;
            out.write(reinterpret_cast<const char*>(pixels.data()),3*pixels.size());
            out.close();
            if(!out) throw std::runtime_error("Cannot save image. Check preview disk space.");
        }
    }
};
Vec read_vec(std::istream& in){Vec v{};in>>v.x>>v.y>>v.z;return v;}
void render(const std::string& path,const PlyLayout& m,const std::string& destination) {
    int n=0;
    if(!(std::cin>>n) || n<1 || n>16)throw std::runtime_error("Expected 1 to 16 cameras");
    std::vector<Frame> frames(n);
    uint64_t pixels=0;
    for(auto& f:frames){
        std::cin>>f.w>>f.h>>f.fx>>f.fy>>f.cx>>f.cy;
        f.origin=read_vec(std::cin);f.rx=read_vec(std::cin);f.ry=read_vec(std::cin);f.rz=read_vec(std::cin);
        if(!std::cin || f.w<=0 || f.h<=0 || f.w>8192 || f.h>8192 || f.fx<=0 || f.fy<=0)
            throw std::runtime_error("Invalid preview camera");
        pixels+=uint64_t(f.w)*f.h;
        if(pixels>32000000)throw std::runtime_error("Limit is 32 million output pixels. Reduce --width or --views.");
        f.depth.resize(f.w*f.h);
        f.color.resize(f.w*f.h,{18,24,32});
        f.clay=f.color;
    }
    VertexPages vertices(path,m);
    std::ifstream in(path,std::ios::binary);
    in.seekg(m.face_offset);
    constexpr size_t batch=32768;
    std::vector<Byte> data(batch*13);
    std::vector<Tri> tris(batch);
    uint64_t next=0;
    for(uint64_t start=0;start<m.faces;start+=batch){
        const auto count=std::min(uint64_t(batch),m.faces-start);
        if(!in.read(reinterpret_cast<char*>(data.data()),13*count))throw std::runtime_error("Cannot read faces");
        for(size_t i=0;i<count;++i){
            const auto p=data.data()+13*i;
            if(*p!=3)throw std::runtime_error("Only triangle faces are supported");
            tris[i]={vertices.get(read_scalar<uint32_t>(p+1)),vertices.get(read_scalar<uint32_t>(p+5)),
                     vertices.get(read_scalar<uint32_t>(p+9))};
        }
#ifdef _OPENMP
#pragma omp parallel for num_threads(std::min(n,8)) schedule(static)
#endif
        for(int j=0;j<n;++j)for(size_t i=0;i<count;++i)frames[j].draw(tris[i]);
        const uint64_t pc=100*(start+count)/m.faces;
        if(pc>=next || pc==100){
            std::cerr<<"\rRendering original triangles: "<<pc<<"%"<<std::flush;
            next=pc+1;
        }
    }
    std::cerr<<"\n";
    for(int i=0;i<n;++i)frames[i].write(destination+"/"+std::to_string(i));
}
} // namespace

int main(int argc,char** argv)try {
    if(argc!=2 && argc!=3)throw std::runtime_error("Expected input PLY and optional output directory");
    auto m=read_ply_header(argv[1]);
    if(argc==2)std::cout<<m.vertices<<" "<<m.faces<<" "<<m.stride<<" "<<(m.color_offset>=0)<<std::endl;
    if(argc==3)render(argv[1],m,argv[2]);
    return 0;
} catch(const std::exception& e) {
    std::cerr<<"Mesh preview failed: "<<e.what()<<"\n";return 1;
}
