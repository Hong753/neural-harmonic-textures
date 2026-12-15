#pragma once
// Constrained endpoint collapses. Linear-size arrays, no global heap of edges.
// Only a closed smooth fan may lose its vertex. All remaining samples retain
// their positions and colors from the input mesh.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace nht_decimate {
namespace py = pybind11;

struct V {
    double x, y, z;
    V operator-(V b) const { return {x-b.x, y-b.y, z-b.z}; }
    V cross(V b) const { return {y*b.z-z*b.y, z*b.x-x*b.z, x*b.y-y*b.x}; }
    double dot(V b) const { return x*b.x + y*b.y + z*b.z; }
    double norm2() const { return dot(*this); }
};

struct Geometry {
    const double* xyz;
    V point(int i) const {
        const double* a = xyz + 3LL*i;
        return {a[0], a[1], a[2]};
    }
    V normal(int a, int b, int c) const {
        V p = point(a);
        return (point(b)-p).cross(point(c)-p);
    }
};

// Each entry is the index of a corner in the flat triangle array.
struct Incidence {
    std::vector<int> first, corner;
    void build(int n, const int* f, int count) {
        first.assign(n+1, 0);
        corner.resize(count);
        for (int i=0; i<count; ++i) ++first[f[i]];
        for (int i=1; i<=n; ++i) first[i] += first[i-1];
        for (int i=count-1; i>=0; --i) corner[--first[f[i]]] = i;
    }
    int degree(int i) const { return first[i+1]-first[i]; }
};

struct Fan {
    static constexpr int limit = 32;
    struct Wedge {int a, b; V normal;};
    Wedge w[limit];
    int size;
    // A single oriented ring rules out open borders, reversed neighboring
    // faces, over-subscribed edges, and bow ties. Reject unusually high valence.
    bool build(int v, const Geometry& geom, const Incidence& adj, const int* f, double cosine) {
        size = adj.degree(v);
        if (size < 3 || size > limit) return false;
        for (int k=0; k<size; ++k) {
            int c = adj.corner[adj.first[v]+k], base = c-c%3;
            int a = f[base+(c+1)%3], b = f[base+(c+2)%3];
            V normal = geom.normal(v,a,b);
            if (!(normal.norm2() > 0)) return false;
            double length = std::sqrt(normal.norm2());
            normal = {normal.x/length, normal.y/length, normal.z/length};
            for (int j=0; j<k; ++j)
                if (w[j].a == a || w[j].normal.dot(normal) < cosine) return false;
            w[k] = {a,b,normal};
        }
        for (int k=1; k<size; ++k) {
            int j=k;
            while (j<size && w[j].a != w[k-1].b) ++j;
            if (j==size) return false;
            std::swap(w[k],w[j]);
        }
        return w[size-1].b == w[0].a;
    }
};

// Check the link condition and each triangle which would be retriangulated.
// An edge collapse cannot weld unrelated components or cut across a handle.
inline bool compatible(const Geometry& geom, const Fan& from, const Fan& into,
                       int dst, double cosine) {
    if (from.size + into.size - 4 > Fan::limit) return false;
    int common = 0;
    for (int i=0; i<from.size; ++i) {
        auto& t = from.w[i];
        if (t.a == dst || t.b == dst) continue;
        V a = geom.point(t.a)-geom.point(dst), b = geom.point(t.b)-geom.point(dst);
        V normal = a.cross(b);
        double length = std::sqrt(normal.norm2());
        double longest2 = std::max({a.norm2(), b.norm2(), (a-b).norm2()});
        if (length <= .06*longest2 || normal.dot(t.normal) < cosine*length) return false;
        for (int j=0; j<into.size; ++j) {
            const auto& u = into.w[j];
            if (normal.dot(u.normal) < cosine*length) return false;
            if ((u.a == t.b && u.b == t.a) || (u.a == t.a && u.b == t.b)) return false;
        }
    }
    for (int i=0; i<from.size; ++i)
        for (int j=0; j<into.size; ++j)
            common += from.w[i].a == into.w[j].a;
    return common == 2;
}

// Test *all original* face planes in the contraction cluster. Bounds drift
// across passes, even if each independent step would be below tolerance.
// A point-to-plane bound is not a global Hausdorff-distance guarantee.
inline bool within_budget(const Geometry& geom, const int* original, const Incidence& adj,
                          int src, int dst, const std::vector<int>& next, double tol,
                          int& tail, double& peak) {
    peak = 0;
    for (int i=src; i!=-1; i=next[i]) {
        V delta = geom.point(dst)-geom.point(i);
        for (int j=adj.first[i]; j<adj.first[i+1]; ++j) {
            int c = adj.corner[j], base = c-c%3;
            V n = geom.normal(i,original[base+(c+1)%3],original[base+(c+2)%3]);
            double d = n.dot(delta);
            double squared = d*d;
            if (squared > tol*tol*n.norm2()) return false;
            if (squared > peak*n.norm2()) peak = squared/n.norm2();
        }
        tail = i;
    }
    return true;
}

inline py::tuple simplify(py::array_t<double, py::array::c_style> vertices,
                          py::array_t<int, py::array::c_style> triangles,
                          double tolerance, int target, double angle) {
    if (vertices.ndim()!=2 || triangles.ndim()!=2 || vertices.shape(1)!=3 || triangles.shape(1)!=3 ||
        vertices.shape(0)>=std::numeric_limits<int>::max() ||
        triangles.size()>std::numeric_limits<int>::max() ||
        !(tolerance>=0 && std::isfinite(tolerance)) || target < 0 || !(angle>0 && angle<90))
        throw std::invalid_argument("Invalid simplification parameters or mesh dimensions");
    int n = int(vertices.shape(0)), count = int(triangles.size());
    const auto* original = triangles.data();
    Geometry geom{vertices.data()};
    std::vector<int> faces, remap;
    int passes=0, kept=0;
    double peak2=0;
    {
        py::gil_scoped_release release;
        for (py::ssize_t i=0; i<vertices.size(); ++i)
            if (!std::isfinite(geom.xyz[i])) throw std::invalid_argument("Nonfinite input vertex");
        for (int j=0; j<count; ++j)
            if (original[j]<0 || original[j]>=n) throw std::invalid_argument("Invalid triangle vertex");
        double cosine = std::cos(angle * 3.14159265358979323846 / 180.);
        faces.assign(original,original+count);
        Incidence initial, current;
        initial.build(n,original,count);
        std::vector<int> next(n,-1);
        std::vector<unsigned char> touched(n), locked(n);
        int needed = (count/3 - target) / 2;
        // No two contractions in the same pass may affect either endpoint's
        // one-ring. The old incidence table then stays valid for the whole pass.
        for (; needed>0 && passes<40;) {
            if (passes) current.build(n,faces.data(),count);
            const Incidence& adj = passes ? current : initial;
            std::fill(touched.begin(),touched.end(),0);
            int changes=0;
            for (int src=0; src<n && needed>0; ++src) {
                if (locked[src] || touched[src] || !adj.degree(src)) continue;
                Fan from;
                if (!from.build(src,geom,adj,faces.data(),cosine)) {
                    locked[src]=1;
                    continue;
                }
                // Short edges first. Valence limits keep work per fan bounded.
                std::array<std::pair<double,int>, Fan::limit> candidates;
                int nc=0;
                for (int j=0; j<from.size; ++j) {
                    int dst=from.w[j].a;
                    if (!locked[dst] && !touched[dst])
                        candidates[nc++] = {(geom.point(src)-geom.point(dst)).norm2(), dst};
                }
                std::sort(candidates.begin(), candidates.begin()+nc);
                for (int k=0; k<nc; ++k) {
                    int dst = candidates[k].second;
                    Fan into;
                    if (!into.build(dst,geom,adj,faces.data(),cosine)) {
                        locked[dst]=1;
                        continue;
                    }
                    if (!compatible(geom,from,into,dst,cosine)) continue;
                    int tail=src;
                    double residual2;
                    if (!within_budget(geom,original,initial,src,dst,next,tolerance,tail,residual2)) continue;
                    peak2=std::max(peak2,residual2);
                    next[tail]=next[dst];
                    next[dst]=src;
                    touched[src]=1;
                    for (int j=0; j<from.size; ++j) {
                        touched[from.w[j].a]=1;
                        faces[adj.corner[adj.first[src]+j]]=dst;
                    }
                    ++changes;
                    --needed;
                    break;
                }
            }
            if (!changes) break;
            ++passes;
            int write=0;
            for (int c=0; c<count; c+=3) {
                int a=faces[c], b=faces[c+1], d=faces[c+2];
                if (a==b || b==d || a==d) continue;
                faces[write++]=a;
                faces[write++]=b;
                faces[write++]=d;
            }
            count=write;
        }
        remap.assign(n,-1);
        for (int c=0; c<count; ++c) remap[faces[c]]=0;
        for (int i=0; i<n; ++i) if (remap[i]==0) remap[i]=kept++;
    }
    py::array_t<int> ids(kept);
    py::array_t<int> result({count/3,3});
    int j=0;
    for (int i=0; i<n; ++i) if (remap[i]>=0) ids.mutable_data()[j++]=i;
    for (int c=0; c<count; ++c) result.mutable_data()[c]=remap[faces[c]];
    return py::make_tuple(ids,result,passes,std::sqrt(peak2));
}
}  // namespace nht_decimate

inline void bind_mesh_simplify(pybind11::module_& m) {
    m.def("simplify_planar", &nht_decimate::simplify);
}
