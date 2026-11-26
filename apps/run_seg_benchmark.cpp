#include "vision_engine/infer/ort_seg_engine.hpp"
#include "vision_engine/io/bop.hpp"
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>

namespace fs = std::filesystem;
namespace ve = vision_engine;
namespace {
template <class T> void dump(const fs::path &path, const std::vector<T> &values) {
    std::ofstream out(path, std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.write(reinterpret_cast<const char *>(values.data()),
              static_cast<std::streamsize>(sizeof(T) * values.size()));
    out.close();
}

int run(int argc, char **argv) {
    if (argc < 6)
        throw std::invalid_argument("Usage: run_seg_benchmark MANIFEST BACKEND IMAGE_LIST OUTPUT.jsonl WARMUP "
                                    "[--dump DIR | --masks DIR] [--profile PREFIX]");
    fs::path capture_dir, profile_prefix;
    bool capture_heads = false;
    for (int i = 6; i < argc; i += 2) {
        if (i + 1 == argc)
            throw std::invalid_argument("Missing option value");
        const std::string flag = argv[i];
        if (flag == "--dump" || flag == "--masks") {
            capture_dir = argv[i + 1];
            capture_heads = flag == "--dump";
        } else if (flag == "--profile")
            profile_prefix = argv[i + 1];
        else
            throw std::invalid_argument("Unknown option " + flag);
    }
    const std::string count = argv[5];
    if (count.empty() || count.find_first_not_of("0123456789") != std::string::npos)
        throw std::invalid_argument("Invalid warmup count");
    const int warmup = std::stoi(count);
    if (warmup > 1000)
        throw std::invalid_argument("Warmup exceeds 1000");
    std::ifstream file(argv[3]);
    if (!file)
        throw std::runtime_error("Cannot open image list");
    std::vector<fs::path> paths;
    for (std::string line; std::getline(file, line);) {
        if (!line.empty() && line.back() == '\r')
            line.pop_back();
        if (!line.empty())
            paths.push_back(fs::absolute(fs::path(argv[3])).parent_path() / fs::u8path(line));
    }
    if (paths.empty())
        throw std::invalid_argument("Empty image list");
    if (!capture_dir.empty())
        fs::create_directories(capture_dir);
    const auto start = std::chrono::steady_clock::now();
    ve::infer::OrtSegEngine engine(argv[1], ve::infer::parse_backend(argv[2]), profile_prefix);
    const double init =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    std::ofstream out(argv[4]);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out << std::setprecision(10);
    std::cout << "ort=" << engine.runtime_version() << " backend=" << argv[2] << " init_ms=" << init
              << " warmup=" << warmup << " measured=" << paths.size() << std::endl;
    double wall_ms = 0;
    auto predict = [&](const fs::path &path, ve::infer::TensorCapture *capture) {
        auto image = ve::read_color_png(path);
        const auto begin = std::chrono::steady_clock::now();
        auto result = engine.predict(image.pixels, static_cast<int>(image.width), static_cast<int>(image.height),
                                     image.format, capture);
        wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
        return result;
    };
    for (int i = 0; i < warmup; ++i)
        predict(paths[i % paths.size()], nullptr);
    ve::infer::TensorCapture capture;
    for (std::size_t i = 0; i < paths.size(); ++i) {
        const auto result = predict(paths[i], capture_heads ? &capture : nullptr);
        const std::string stem = std::to_string(i);
        if (capture_heads) {
            dump(capture_dir / (stem + ".input"), capture.input);
            dump(capture_dir / (stem + ".head"), capture.head);
            dump(capture_dir / (stem + ".proto"), capture.prototypes);
        }
        out << "{\"index\":" << i << ",\"pre_ms\":" << result.preprocess_ms
            << ",\"forward_ms\":" << result.forward_ms << ",\"decode_ms\":" << result.decode_ms
            << ",\"total_ms\":" << wall_ms << ",\"fp32_reviewed\":" << (result.fp32_reviewed ? "true" : "false")
            << ",\"instances\":[";
        for (std::size_t j = 0; j < result.instances.size(); ++j) {
            const auto &det = result.instances[j];
            if (!capture_dir.empty())
                dump(capture_dir / (stem + "_" + std::to_string(j) + ".mask"), det.mask);
            if (j)
                out << ',';
            out << "{\"object_id\":" << det.object_id << ",\"score\":" << det.score << ",\"box\":[" << det.box[0]
                << ',' << det.box[1] << ',' << det.box[2] << ',' << det.box[3] << "]}";
        }
        out << "]}\n";
    }
    out.close();
    return 0;
}
} // namespace

int main(int argc, char **argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception &e) {
        std::cerr << "run_seg_benchmark: " << e.what() << '\n';
        return 1;
    }
}
