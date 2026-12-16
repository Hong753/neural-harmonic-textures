#pragma once
// Fixed record layout used by Open3D's binary, uncompressed triangle mesh writer.
#include <cstdint>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

struct PlyLayout {
    uint64_t vertices=0, faces=0, data_offset=0, face_offset=0;
    int stride=0, coord_bytes=0, color_offset=-1, normal_offset=-1;
};

inline PlyLayout read_ply_header(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot open mesh: " + path);
    uint32_t one=1;
    if (!*reinterpret_cast<unsigned char*>(&one)) throw std::runtime_error("Little endian host required");
    PlyLayout m;
    std::string line;
    std::vector<std::string> attrs;
    int section=0;
    bool binary=false, indices=false, end=false;
    for (int n=0; n<1024 && std::getline(f,line); ++n) {
        if (line.size()>4096) throw std::runtime_error("Malformed PLY header");
        std::istringstream s(line);
        std::string a,b,c,d,e,extra;
        s>>a;
        if (!n && a!="ply") throw std::runtime_error("Expected a binary PLY file");
        if (!n || a.empty() || a=="comment" || a=="obj_info") continue;
        if (a=="end_header") {end=true; break;}
        if (a=="format" && s>>b>>c && b=="binary_little_endian" && c=="1.0") {binary=true; continue;}
        if (a=="element" && s>>b) {
            if (!section && b=="vertex" && s>>m.vertices) {section=1; continue;}
            if (section==1 && b=="face" && s>>m.faces) {section=2; continue;}
        }
        if (section==1 && a=="property" && s>>b>>c && !(s>>extra)) {
            if (b=="float32") b="float";
            if (b=="float64") b="double";
            if (b=="uint8") b="uchar";
            if (attrs.size()==0) m.coord_bytes=b=="float"?4:b=="double"?8:0;
            if (b=="uchar") {
                if (c=="red") m.color_offset=m.stride;
                m.stride++;
            } else {
                if (c=="nx") m.normal_offset=m.stride;
                if (b!=(m.coord_bytes==4?"float":"double")) throw std::runtime_error("Unexpected PLY vertex type");
                m.stride+=m.coord_bytes;
            }
            attrs.push_back(c);
            continue;
        }
        if (section==2 && a=="property" && !indices && s>>b>>c>>d>>e && b=="list" &&
            (c=="uchar" || c=="uint8") && (d=="int" || d=="int32" || d=="uint" || d=="uint32") &&
            (e=="vertex_indices" || e=="vertex_index") && !(s>>extra)) {indices=true; continue;}
        throw std::runtime_error("Expected an Open3D binary little-endian triangle PLY. Unsupported field: "+line);
    }
    if (!end || !binary || !indices || !m.coord_bytes || !m.vertices || !m.faces ||
        m.vertices>UINT32_MAX || m.faces>(uint64_t(1)<<48) || f.tellg()<0)
        throw std::runtime_error("Invalid or empty PLY mesh header");
    std::vector<std::string> expected={"x","y","z"};
    int bytes=3*m.coord_bytes;
    if (m.normal_offset>=0) {
        expected.insert(expected.end(),{"nx","ny","nz"});
        if (m.normal_offset!=bytes) throw std::runtime_error("Unexpected PLY normals");
        bytes+=3*m.coord_bytes;
    }
    if (m.color_offset>=0) {
        expected.insert(expected.end(),{"red","green","blue"});
        if (m.color_offset!=bytes) throw std::runtime_error("Expected uchar RGB");
        bytes+=3;
    }
    if (attrs!=expected || m.stride!=bytes)
        throw std::runtime_error("Expected XYZ, optional normals and optional RGB in the mesh");
    m.data_offset=uint64_t(f.tellg());
    m.face_offset=m.data_offset+m.vertices*m.stride;
    f.seekg(0,std::ios::end);
    if (f.tellg()<0 || uint64_t(f.tellg())!=m.face_offset+13*m.faces)
        throw std::runtime_error("Mesh size mismatch. Check for an incomplete write or non-triangle faces.");
    return m;
}
