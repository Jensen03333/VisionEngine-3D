#include "vision_engine/io/bop.hpp"
#include "vision_engine/core/rigid_transform.hpp"
#include <lodepng.h>
#include <yaml-cpp/yaml.h>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>

namespace vision_engine {
namespace fs = std::filesystem;

namespace {
std::string six(std::uint64_t id) {
    std::ostringstream s;
    s << std::setw(6) << std::setfill('0') << id;
    return s.str();
}

template <std::size_t N> std::array<double, N> numbers(const YAML::Node& n) {
    auto data = n.as<std::array<double, N>>();
    for (double x : data)
        if (!std::isfinite(x))
            throw std::invalid_argument("Non-finite BOP/config coefficient");
    return data;
}

Vec3 vec(const YAML::Node& n) {
    const auto a = numbers<3>(n);
    return {a[0], a[1], a[2]};
}

void validate_rotation(const std::array<double, 9>& r) {
    const Vec3 a{r[0], r[1], r[2]}, b{r[3], r[4], r[5]}, c{r[6], r[7], r[8]};
    if (std::abs(length(a) - 1) > 0.002 || std::abs(length(b) - 1) > 0.002 || std::abs(dot(a, b)) > 0.002 ||
        length(cross(a, b) - c) > 0.003)
        throw std::invalid_argument("Invalid proper rotation");
}

int frame_key(const std::string& s) {
    if (s.empty() || s.find_first_not_of("0123456789") != std::string::npos)
        throw std::invalid_argument("Invalid BOP image id");
    return std::stoi(s);
}
enum class Raster { color, depth, mask };

struct Png {
    unsigned w{}, h{};
    bool gray{};
    std::vector<unsigned char> pixels;
};

Png png(const fs::path& path, Raster purpose) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input)
        throw std::runtime_error("Cannot open " + path.string());
    const auto bytes = input.tellg();
    if (bytes <= 0 || bytes > 256 * 1024 * 1024)
        throw std::runtime_error("Invalid PNG file size: " + path.string());
    std::vector<unsigned char> encoded(static_cast<std::size_t>(bytes));
    input.seekg(0);
    input.read(reinterpret_cast<char*>(encoded.data()), static_cast<std::streamsize>(encoded.size()));
    if (!input)
        throw std::runtime_error("Truncated PNG: " + path.string());
    Png image;
    lodepng::State state;
    auto check = [&](unsigned err) {
        if (err)
            throw std::runtime_error(path.string() + ": " + lodepng_error_text(err));
    };
    check(lodepng_inspect(&image.w, &image.h, &state, encoded.data(), encoded.size()));
    if (!image.w || !image.h || std::uint64_t{image.w} * image.h > 64000000)
        throw std::runtime_error("Invalid PNG dimensions");
    const auto& mode = state.info_png.color;
    image.gray = mode.colortype == LCT_GREY || mode.colortype == LCT_GREY_ALPHA;
    if (purpose == Raster::depth && (mode.colortype != LCT_GREY || mode.bitdepth != 16))
        throw std::runtime_error("Depth must be single-channel 16-bit PNG: " + path.string());
    const auto type = purpose != Raster::color || image.gray ? LCT_GREY : LCT_RGB;
    check(lodepng::decode(image.pixels, image.w, image.h, encoded, type, purpose == Raster::depth ? 16 : 8));
    return image;
}

YAML::Node optional_file(const fs::path& path) {
    return fs::exists(path) ? YAML::LoadFile(path.string()) : YAML::Node(YAML::NodeType::Undefined);
}
} // namespace

ColorImage read_color_png(const fs::path& path) {
    auto image = png(path, Raster::color);
    return {image.w, image.h, image.gray ? ColorFormat::gray8 : ColorFormat::rgb8, std::move(image.pixels)};
}

struct BopGrabber::Impl {
    fs::path scene;
    std::map<int, YAML::Node> cameras;
    std::vector<int> ids;
    YAML::Node gt, info;

    Impl(fs::path path, bool labels) : scene(std::move(path)), gt(YAML::NodeType::Undefined), info(YAML::NodeType::Undefined) {
        if (labels) {
            gt = optional_file(scene / "scene_gt.json");
            info = optional_file(scene / "scene_gt_info.json");
        }
        const auto camera = YAML::LoadFile((scene / "scene_camera.json").string());
        if (!camera.IsMap() || !camera.size())
            throw std::invalid_argument("Empty or malformed BOP camera table");
        for (const auto& entry : camera) {
            const int id = frame_key(entry.first.as<std::string>());
            if (!cameras.emplace(id, entry.second).second)
                throw std::invalid_argument("Duplicate image id");
        }
        for (const auto& pair : cameras)
            ids.push_back(pair.first);
    }
};

BopGrabber::BopGrabber(fs::path scene, bool labels) : impl_(std::make_unique<Impl>(std::move(scene), labels)) {
}

BopGrabber::~BopGrabber() = default;

const std::vector<int>& BopGrabber::frame_ids() const noexcept {
    return impl_->ids;
}

Eigen::Isometry3d BopGrabber::world_from_camera(int id) const {
    const auto& camera = impl_->cameras.at(id);
    const auto r = numbers<9>(camera["cam_R_w2c"]);
    const auto t = vec(camera["cam_t_w2c"]) * .001;
    Eigen::Isometry3d cam_world = Eigen::Isometry3d::Identity();
    cam_world.linear() = Eigen::Map<const Eigen::Matrix<double,3,3,Eigen::RowMajor>>(r.data());
    cam_world.translation() = Eigen::Vector3d(t.x,t.y,t.z);
    validate_rigid_transform(cam_world);
    cam_world.linear() = Eigen::Quaterniond(cam_world.linear()).normalized().toRotationMatrix();
    return cam_world.inverse();
}

FrameContext::Ptr BopGrabber::next() {
    if (cursor_ == impl_->ids.size())
        return {};
    auto frame = read(impl_->ids[cursor_]);
    ++cursor_;
    return frame;
}

FrameContext::Ptr BopGrabber::read(int id) const {
    const auto& camera = impl_->cameras.at(id);
    const auto k = numbers<9>(camera["cam_K"]);
    if (std::abs(k[3]) + std::abs(k[6]) + std::abs(k[7]) + std::abs(k[8] - 1) > 1e-8)
        throw std::invalid_argument("Expected upper-triangular pinhole K");
    const auto name = six(static_cast<unsigned>(id)) + ".png";
    auto color_path = impl_->scene / "rgb" / name;
    if (!fs::exists(color_path))
        color_path = impl_->scene / "gray" / name;
    auto color = read_color_png(color_path);
    const auto depth = png(impl_->scene / "depth" / name, Raster::depth);
    if (color.width != depth.w || color.height != depth.h)
        throw std::invalid_argument("RGB and depth have different grids");
    FrameContext::DepthBuffer samples(depth.pixels.size() / 2);
    for (std::size_t i = 0; i < samples.size(); ++i)
        samples[i] = static_cast<std::uint16_t>((static_cast<unsigned>(depth.pixels[2 * i]) << 8) |
                                                depth.pixels[2 * i + 1]);
    FrameMetadata meta{static_cast<std::uint64_t>(id),
                       {},
                       {color.width, color.height, k[0], k[4], k[2], k[5], k[1]},
                       color.format,
                       camera["depth_scale"].as<double>() * 0.001,
                       false};
    return std::make_shared<const FrameContext>(meta, std::move(color.pixels), std::move(samples));
}

std::vector<InstanceTruth> BopGrabber::annotations(int id) const {
    if (!impl_->cameras.count(id))
        throw std::out_of_range("Unknown frame");
    std::vector<InstanceTruth> result;
    if (!impl_->gt.IsDefined())
        return result;
    const std::string key = std::to_string(id);
    const auto poses = impl_->gt[key];
    if (!poses.IsSequence())
        throw std::invalid_argument("Missing BOP GT frame: " + key);
    const bool has_info = impl_->info.IsDefined();
    if (has_info && (!impl_->info[key].IsSequence() || impl_->info[key].size() != poses.size()))
        throw std::invalid_argument("GT/info instance count mismatch");
    for (std::size_t i = 0; i < poses.size(); ++i) {
        const auto g = poses[i];
        InstanceTruth truth{
            g["obj_id"].as<int>(), {numbers<9>(g["cam_R_m2c"]), vec(g["cam_t_m2c"]) * 0.001}, {}};
        if (truth.object_id <= 0)
            throw std::invalid_argument("Invalid object ID");
        validate_rotation(truth.camera_from_object.rotation);
        if (has_info) {
            const double v = impl_->info[key][i]["visib_fract"].as<double>();
            if (!(v >= 0 && v <= 1))
                throw std::invalid_argument("Invalid visible fraction");
            truth.visible_fraction = v;
        }
        result.push_back(truth);
    }
    return result;
}

Mask BopGrabber::visible_mask(const FrameContext& frame, std::size_t index) const {
    const auto& m = frame.metadata();
    auto image =
        png(impl_->scene / "mask_visib" / (six(m.sequence) + "_" + six(index) + ".png"), Raster::mask);
    if (image.w != m.camera.width || image.h != m.camera.height)
        throw std::invalid_argument("Mask grid mismatch");
    for (auto& p : image.pixels)
        p = p ? 255 : 0;
    return std::move(image.pixels);
}

std::vector<ObjectModel> load_objects(const fs::path& path) {
    const auto doc = YAML::LoadFile(path.string());
    const auto entries = doc["objects"];
    if (doc["length_unit"].as<std::string>() != "m" || !entries.IsMap() || !entries.size())
        throw std::invalid_argument("Invalid object catalog");
    std::set<int> ids;
    std::vector<ObjectModel> out;
    for (const auto& item : entries) {
        ObjectModel m;
        const auto n = item.second;
        m.id = item.first.as<int>();
        m.cad_path = n["cad"].as<std::string>();
        m.scale_to_m = n["model_scale_to_m"].as<double>();
        m.diameter_m = n["diameter_m"].as<double>();
        m.bounds_min_m = vec(n["bounds_min_m"]);
        m.bounds_size_m = vec(n["bounds_size_m"]);
        if (m.id < 1 || !ids.insert(m.id).second || m.cad_path.empty() || m.cad_path.is_absolute() ||
            !(m.scale_to_m > 0 && std::isfinite(m.scale_to_m) && m.diameter_m > 0 &&
              std::isfinite(m.diameter_m) && m.bounds_size_m.x > 0 && m.bounds_size_m.y > 0 &&
              m.bounds_size_m.z > 0))
            throw std::invalid_argument("Invalid CAD metadata");
        const auto sym = n["symmetry"].as<std::string>();
        if (sym == "asymmetric")
            m.symmetry = Symmetry::asymmetric;
        else if (sym == "discrete_symmetric") {
            m.symmetry = Symmetry::discrete;
            if (!n["transforms"].IsSequence() || !n["transforms"].size())
                throw std::invalid_argument("Missing discrete symmetry group");
            for (const auto& entry : n["transforms"]) {
                const auto t = numbers<16>(entry);
                validate_rotation({t[0], t[1], t[2], t[4], t[5], t[6], t[8], t[9], t[10]});
                if (std::abs(t[12]) + std::abs(t[13]) + std::abs(t[14]) + std::abs(t[15] - 1) > 1e-8)
                    throw std::invalid_argument("Invalid homogeneous symmetry transform");
                m.discrete_transforms.push_back(t);
            }
        } else if (sym == "continuous_symmetric") {
            m.symmetry = Symmetry::continuous;
            m.axis = vec(n["axis"]);
            m.offset_m = vec(n["offset_m"]);
            if (std::abs(length(m.axis) - 1) > 1e-6)
                throw std::invalid_argument("Unit symmetry axis required");
        } else
            throw std::invalid_argument("Unknown symmetry class");
        out.push_back(std::move(m));
    }
    return out;
}
} // namespace vision_engine
