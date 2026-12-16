// Build a small indexed triangle proxy in one sequential pass over an Open3D PLY.
// The disk map has one uint32 per source vertex. Hash tables depend on the
// requested preview budget, never the number of input triangles.
#include "nht_preview_ply.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#include <unistd.h>
#include <fcntl.h>

using Id = uint32_t;
using Key = std::array<Id, 3>;
using XYZ = std::array<double, 3>;
using std::vector;
using std::runtime_error;

static uint64_t hash_key(const Key& k) {
    uint64_t v = k[0] * 0x9e3779b97f4a7c15ULL ^ k[1] * 0xbf58476d1ce4e5b9ULL ^
                 k[2] * 0x94d049bb133111ebULL;
    v ^= v >> 30;
    v *= 0xbf58476d1ce4e5b9ULL;
    return v ^ (v >> 31);
}

struct Cell {
    XYZ sum{};
    std::array<uint64_t, 3> rgb{};
    Key key{};
    Id count = 0;
    XYZ center() const { return {sum[0]/count, sum[1]/count, sum[2]/count}; }
};

// One table, used first for vertices, then for triangle deduplication.
struct Index {
    vector<Id> slot;
    void clear(uint64_t limit) {
        size_t n = 16;
        while (n < limit*2) n *= 2;
        slot.assign(n, 0);
    }
    template<class Matches>
    Id& find(const Key& key, Matches matches) {
        size_t mask = slot.size()-1, i = hash_key(key) & mask;
        while (slot[i] && !matches(slot[i]-1)) i = (i+1) & mask;
        return slot[i];
    }
};

// Locality of references is good in tiled meshes. Even when it is poor,
// avoid faulting the entire remap into this process under memory pressure.
struct DiskIds {
    static constexpr unsigned entries = 4096, slots = 2048;
    vector<Id> tags, data;
    uint64_t vertices;
    int fd;
    DiskIds(const char* path, uint64_t count) : tags(slots, UINT32_MAX),
        data(std::min<uint64_t>(count, slots*entries)), vertices(count), fd(open(path,O_RDONLY)) {
        if (fd<0) throw runtime_error("Cannot open temporary vertex map");
    }
    ~DiskIds() { close(fd); }
    Id get(Id i) {
        if (i >= vertices) throw runtime_error("Triangle references a nonexistent vertex");
        Id page = i / entries, slot = page % slots;
        auto* buf = data.data() + slot*entries;
        if (tags[slot] != page) {
            uint64_t start = uint64_t(page) * entries;
            size_t len = 4 * std::min<uint64_t>(entries, vertices-start);
            if (pread(fd, buf, len, off_t(start*4)) != ssize_t(len))
                throw runtime_error("Cannot read temporary vertex map");
            tags[slot] = page;
        }
        return buf[i % entries];
    }
};

static Key sorted(Key k) {
    if (k[0]>k[1]) std::swap(k[0], k[1]);
    if (k[1]>k[2]) std::swap(k[1], k[2]);
    if (k[0]>k[1]) std::swap(k[0], k[1]);
    return k;
}

struct Proxy {
    const uint64_t max_faces, max_cells;
    XYZ origin{};
    vector<Cell> cells;
    vector<Key> faces;
    vector<Id> lookup;
    unsigned level = 0;
    Index index;
    static constexpr double step = .00025; // metres
    Proxy(uint64_t limit, const PlyLayout& layout)
        : max_faces(std::min(limit, layout.faces)),
          max_cells(std::min(layout.vertices, std::max<uint64_t>(1024,limit))) {
        cells.reserve(max_cells+1);
        index.clear(max_cells+1);
    }

    Id merge(const Cell& v) {
        Id& id = index.find(v.key, [&](Id i){return cells[i].key==v.key;});
        if (!id) {
            cells.push_back(v);
            id = Id(cells.size());
        } else {
            Cell& prev = cells[id-1];
            prev.count += v.count;
            for (int k=0;k<3;++k) {
                prev.sum[k] += v.sum[k];
                prev.rgb[k] += v.rgb[k];
            }
        }
        return id-1;
    }
    void triangle(Key t) {
        if (t[0]==t[1] || t[1]==t[2] || t[0]==t[2]) return;
        Key k = sorted(t);
        Id& id = index.find(k, [&](Id i){return sorted(faces[i])==k;});
        if (!id) {
            faces.push_back(t);  // preserve winding of the first occurrence
            id = Id(faces.size());
        }
    }
    void coarsen(bool after_vertices) {
        if (++level > 32) throw runtime_error("Could not satisfy the preview budget");
        index.clear(max_cells+1);
        vector<Id> remap(cells.size());
        vector<Cell> old;
        old.swap(cells);
        cells.reserve(max_cells+1);
        for (size_t i=0;i<old.size();++i) {
            for (auto& v : old[i].key) v >>= 1;
            remap[i] = merge(old[i]);
        }
        // IDs previously written to disk keep their original meaning.
        for (auto& id : lookup) id = remap[id];
        if (!after_vertices) {
            lookup.insert(lookup.end(), remap.begin(), remap.end());
        } else {
            index.clear(max_faces+1);
            vector<Key> previous;
            previous.swap(faces);
            faces.reserve(max_faces+1);
            for (auto f : previous) {
                for (auto& id : f) id = remap[id];
                triangle(f);
            }
        }
    }

    Id vertex(const unsigned char* row, const PlyLayout& m, bool first) {
        Cell v;
        v.count = 1;
        for (int j=0;j<3;++j) {
            double x;
            if (m.coord_bytes == 8) std::memcpy(&x, row+j*8, 8);
            else { float f; std::memcpy(&f, row+j*4, 4); x=f; }
            if (first) origin[j] = x;
            v.sum[j] = x - origin[j];
            // Stagger cell boundaries at successive levels to avoid locking
            // surfaces on opposite sides of the origin into separate cells.
            double q = std::floor(v.sum[j] / step) + 0x55555555u;
            if (!(q>=0 && q<=UINT32_MAX)) throw runtime_error("Invalid coordinates or unsupported scene extent");
            v.key[j] = Id(uint64_t(q) >> level);
            if (m.color_offset>=0) v.rgb[j] = row[m.color_offset+j];
        }
        Id id = Id(lookup.size()) + merge(v);
        if (cells.size() > max_cells) coarsen(false);
        return id;
    }
    void begin_faces() {
        for (Id i=0;i<cells.size();++i) lookup.push_back(i);
        faces.reserve(max_faces+1);
        index.clear(max_faces+1);
    }

    void write(const char* dest, bool color) {
        // Drop zero-area triangles only at the final level. Early removal
        // of collinear centroids might remove a later nondegenerate face.
        vector<Id> used(cells.size(), UINT32_MAX);
        size_t count=0;
        for (const auto& t : faces) {
            XYZ a=cells[t[0]].center(), b=cells[t[1]].center(), c=cells[t[2]].center();
            for (int k=0;k<3;++k) { b[k]-=a[k]; c[k]-=a[k]; }
            double area=0;
            for (int k=0;k<3;++k) {
                int u=(k+1)%3, v=(k+2)%3;
                double n=b[u]*c[v]-b[v]*c[u];
                area += n*n;
            }
            if (!(area>0)) continue;
            for (auto id:t) used[id]=0;
            faces[count++]=t;
        }
        faces.resize(count);
        if (!count) throw runtime_error("No triangles survived clustering. Increase the preview budget.");
        Id n=0;
        for (Id& id:used) if (id==0) id=n++;
        std::ofstream out(dest, std::ios::binary);
        out.exceptions(std::ios::badbit | std::ios::failbit);
        out << "ply\nformat binary_little_endian 1.0\nelement vertex " << n
            << "\nproperty double x\nproperty double y\nproperty double z\n";
        if (color) out << "property uchar red\nproperty uchar green\nproperty uchar blue\n";
        out << "element face " << count << "\nproperty list uchar int vertex_indices\nend_header\n";
        for (size_t i=0;i<cells.size();++i) if (used[i]!=UINT32_MAX) {
            const Cell& v=cells[i];
            XYZ xyz=v.center();
            for (int k=0;k<3;++k) xyz[k]+=origin[k];
            out.write(reinterpret_cast<const char*>(xyz.data()), 24);
            if (color) for (auto channel:v.rgb) out.put(char((channel+v.count/2)/v.count));
        }
        for (auto f:faces) {
            for (auto& id:f) id=used[id];
            out.put(3);
            out.write(reinterpret_cast<const char*>(f.data()),12);
        }
        out.close();
        std::cout << "{\"vertices\":" << n << ",\"triangles\":" << count
                  << ",\"cell_size_m\":" << std::ldexp(step,level)
                  << ",\"has_colors\":" << (color?"true":"false") << "}\n";
    }
};

template<typename F>
static void chunks(std::ifstream& file, uint64_t count, size_t stride, const char* name, F fn) {
    constexpr size_t batch=65536;
    vector<unsigned char> data(batch*stride);
    uint64_t next=0;
    for (uint64_t first=0;first<count;first+=batch) {
        size_t n=std::min<uint64_t>(count-first,batch);
        if (!file.read(reinterpret_cast<char*>(data.data()),n*stride)) throw runtime_error("Incomplete PLY record");
        fn(first, n, data.data());
        if (first+n>=next || first+n==count) {
            std::cerr << "\rPreview " << name << "  " << (first+n) << "/" << count
                      << " (" << 100*(first+n)/count << "%)" << std::flush;
            next=first+n+count/100;
        }
    }
    std::cerr << '\n';
}

int main(int argc, char** argv) try {
    if (argc!=5) throw runtime_error("Expected SOURCE DEST TEMP_MAP MAX_FACES");
    const auto m=read_ply_header(argv[1]);
    uint64_t limit=std::stoull(argv[4]);
    if (limit<1 || limit>20000000) throw runtime_error("Invalid face budget");
    Proxy proxy(limit,m);
    std::ifstream file(argv[1], std::ios::binary);
    file.seekg(m.data_offset);
    {
        std::ofstream tmp(argv[3], std::ios::binary);
        vector<Id> ids(65536);
        chunks(file,m.vertices,m.stride,"vertices",[&](uint64_t offset,size_t n,const unsigned char* data){
            for (size_t i=0;i<n;++i) ids[i]=proxy.vertex(data+i*m.stride,m,offset+i==0);
            tmp.write(reinterpret_cast<const char*>(ids.data()),n*4);
            if (!tmp) throw runtime_error("Cannot write temporary vertex map. Check disk space.");
        });
        tmp.close();
        if (!tmp) throw runtime_error("Cannot close temporary vertex map. Check disk space.");
    }
    proxy.begin_faces();
    DiskIds map(argv[3],m.vertices);
    chunks(file,m.faces,13,"triangles",[&](uint64_t,size_t n,const unsigned char* data){
        for (size_t i=0;i<n;++i) {
            if (*data!=3) throw runtime_error("Not a triangle PLY");
            Key t;
            std::memcpy(t.data(),data+1,12);
            data+=13;
            for (auto& id:t) id=proxy.lookup[map.get(id)];
            proxy.triangle(t);
            while (proxy.faces.size()>proxy.max_faces) proxy.coarsen(true);
        }
    });
    proxy.write(argv[2],m.color_offset>=0);
    return 0;
} catch(const std::exception& e) {
    std::cerr << "\n" << e.what() << "\n";
    return 1;
}
