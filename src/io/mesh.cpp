#include "vision_engine/io/bop.hpp"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace vision_engine {
namespace {
struct Property {
    std::string name, type, count_type;
};

struct Element {
    std::string name;
    std::size_t count;
    std::vector<Property> properties;
};

template <class T> T binary(std::istream& in) {
    T v{};
    if (!in.read(reinterpret_cast<char*>(&v), sizeof(v)))
        throw std::runtime_error("Truncated mesh");
    return v;
}

std::string line(std::istream& in) {
    std::string s;
    if (!std::getline(in, s))
        throw std::runtime_error("Incomplete PLY header");
    if (!s.empty() && s.back() == '\r')
        s.pop_back();
    return s;
}

double scalar(std::istream& in, const std::string& t, bool ascii) {
    if (ascii) {
        double v{};
        if (!(in >> v))
            throw std::runtime_error("Invalid ASCII PLY value");
        return v;
    }
    if (t == "float" || t == "float32")
        return binary<float>(in);
    if (t == "double" || t == "float64")
        return binary<double>(in);
    if (t == "char" || t == "int8")
        return binary<std::int8_t>(in);
    if (t == "uchar" || t == "uint8")
        return binary<std::uint8_t>(in);
    if (t == "short" || t == "int16")
        return binary<std::int16_t>(in);
    if (t == "ushort" || t == "uint16")
        return binary<std::uint16_t>(in);
    if (t == "int" || t == "int32")
        return binary<std::int32_t>(in);
    if (t == "uint" || t == "uint32")
        return binary<std::uint32_t>(in);
    throw std::runtime_error("Unsupported PLY scalar type: " + t);
}

std::uint32_t natural(double n, std::uint32_t limit) {
    if (!(n >= 0 && n <= limit && std::floor(n) == n))
        throw std::runtime_error("Invalid mesh count or index");
    return static_cast<std::uint32_t>(n);
}

void triangle_fan(Mesh& m, const std::vector<std::uint32_t>& f) {
    if (f.size() < 3)
        throw std::runtime_error("Face needs three vertices");
    for (std::size_t j = 2; j < f.size(); ++j)
        m.triangles.push_back({f[0], f[j - 1], f[j]});
}

Mesh ply(std::istream& in, double scale) {
    if (line(in) != "ply")
        throw std::runtime_error("Invalid PLY signature");
    const auto format = line(in);
    const bool ascii = format == "format ascii 1.0";
    if (!ascii && format != "format binary_little_endian 1.0")
        throw std::runtime_error("Unsupported PLY format");
    std::vector<Element> elements;
    for (auto s = line(in); s != "end_header"; s = line(in)) {
        std::istringstream header(s);
        std::string tag;
        header >> tag;
        if (tag == "element") {
            std::string name;
            double count;
            if (!(header >> name >> count))
                throw std::runtime_error("Invalid element");
            elements.push_back({name, natural(count, 10000000), {}});
        } else if (tag == "property") {
            Property p;
            if (elements.empty() || !(header >> p.type))
                throw std::runtime_error("Invalid property");
            if (p.type == "list" && !(header >> p.count_type >> p.type))
                throw std::runtime_error("Invalid list property");
            if (!(header >> p.name))
                throw std::runtime_error("Unnamed property");
            elements.back().properties.push_back(p);
        }
    }
    Mesh m;
    std::vector<std::uint32_t> face;
    for (const auto& e : elements) {
        if (e.name == "vertex")
            m.vertices_m.reserve(e.count);
        if (e.name == "face")
            m.triangles.reserve(e.count);
        for (std::size_t i = 0; i < e.count; ++i) {
            Vec3 v{};
            unsigned xyz = 0;
            face.clear();
            for (const auto& p : e.properties) {
                if (!p.count_type.empty()) {
                    const auto n = natural(scalar(in, p.count_type, ascii), 1000000);
                    const bool is_face =
                        e.name == "face" && (p.name == "vertex_indices" || p.name == "vertex_index");
                    for (std::uint32_t j = 0; j < n; ++j) {
                        const double value = scalar(in, p.type, ascii);
                        if (is_face)
                            face.push_back(natural(value, 10000000));
                    }
                } else {
                    const double value = scalar(in, p.type, ascii) * scale;
                    if (p.name == "x") {
                        v.x = value;
                        xyz |= 1;
                    }
                    if (p.name == "y") {
                        v.y = value;
                        xyz |= 2;
                    }
                    if (p.name == "z") {
                        v.z = value;
                        xyz |= 4;
                    }
                }
            }
            if (e.name == "vertex") {
                if (xyz != 7)
                    throw std::runtime_error("Missing xyz properties");
                m.vertices_m.push_back(v);
            } else if (e.name == "face")
                triangle_fan(m, face);
        }
    }
    return m;
}

Mesh stl(std::istream& in, double scale) {
    in.seekg(0, std::ios::end);
    const auto size = static_cast<std::streamoff>(in.tellg());
    std::uint32_t n = 0;
    if (size >= 84) {
        in.seekg(80);
        n = binary<std::uint32_t>(in);
    }
    const bool is_binary = (size >= 84 && static_cast<std::uint64_t>(size) == 84ull + 50ull * n);
    Mesh m;
    auto vertex = [&](Vec3 v) {
        if (m.vertices_m.size() >= 10000000)
            throw std::length_error("STL vertex limit exceeded");
        m.vertices_m.push_back(v * scale);
        const auto end = static_cast<std::uint32_t>(m.vertices_m.size());
        if (end % 3 == 0)
            m.triangles.push_back({end - 3, end - 2, end - 1});
    };
    if (is_binary) {
        for (std::uint32_t i = 0; i < n; ++i) {
            in.ignore(12);
            for (int j = 0; j < 3; ++j) {
                const Vec3 v{binary<float>(in), binary<float>(in), binary<float>(in)};
                vertex(v);
            }
            (void)binary<std::uint16_t>(in);
        }
    } else {
        in.clear();
        in.seekg(0);
        std::string token;
        while (in >> token)
            if (token == "vertex") {
                Vec3 v;
                if (!(in >> v.x >> v.y >> v.z))
                    throw std::runtime_error("Incomplete STL vertex");
                vertex(v);
            }
        if (m.vertices_m.size() % 3)
            throw std::runtime_error("Incomplete STL triangle");
    }
    return m;
}
} // namespace

Mesh read_mesh(const std::filesystem::path& file, double scale) {
    if (!(std::isfinite(scale) && scale > 0))
        throw std::invalid_argument("Invalid CAD scale");
    const std::uint16_t one = 1;
    if (*reinterpret_cast<const unsigned char*>(&one) != 1)
        throw std::runtime_error("Little-endian host required");
    std::ifstream in(file, std::ios::binary);
    if (!in)
        throw std::runtime_error("Cannot open CAD: " + file.string());
    auto ext = file.extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    Mesh m;
    if (ext == ".ply")
        m = ply(in, scale);
    else if (ext == ".stl")
        m = stl(in, scale);
    else
        throw std::invalid_argument("Expected PLY or STL model");
    if (m.vertices_m.empty() || m.triangles.empty())
        throw std::runtime_error("Empty CAD surface");
    for (const auto& p : m.vertices_m)
        if (!(std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z)))
            throw std::runtime_error("Non-finite CAD position");
    for (const auto& t : m.triangles)
        for (auto i : t)
            if (i >= m.vertices_m.size())
                throw std::runtime_error("Invalid face index");
    return m;
}
} // namespace vision_engine
