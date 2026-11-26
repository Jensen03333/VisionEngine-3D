#include "vision_engine/infer/ort_seg_engine.hpp"
#include <onnxruntime_cxx_api.h>
#include <yaml-cpp/yaml.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <mutex>
#include <set>
#include <stdexcept>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <bcrypt.h>
#else
#include <openssl/evp.h>
#endif

namespace vision_engine::infer {
namespace {
using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

YAML::Node read_manifest(const std::filesystem::path &path) {
    std::ifstream file(path);
    if (!file)
        throw std::runtime_error("Cannot open manifest: " + path.u8string());
    return YAML::Load(file);
}

// Bind the session to the very bytes that passed the release check, including on a concurrent file replacement.
std::vector<unsigned char> verified_graph(const std::filesystem::path &directory, const YAML::Node &entry) {
    const auto path = directory / std::filesystem::u8path(entry["file"].as<std::string>());
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file)
        throw std::runtime_error("Cannot open ONNX graph: " + path.u8string());
    const std::streamoff size = file.tellg();
    constexpr std::streamoff max_graph_bytes = 256 * 1024 * 1024;
    if (size <= 0 || size > max_graph_bytes || size != entry["bytes"].as<std::int64_t>())
        throw std::invalid_argument("ONNX graph byte count outside release contract: " + path.u8string());
    std::vector<unsigned char> bytes(static_cast<std::size_t>(size));
    file.seekg(0);
    if (!file.read(reinterpret_cast<char *>(bytes.data()), size))
        throw std::runtime_error("Incomplete ONNX graph: " + path.u8string());
    std::array<unsigned char, 32> hash{};
#ifdef _WIN32
    if (!BCRYPT_SUCCESS(BCryptHash(BCRYPT_SHA256_ALG_HANDLE, nullptr, 0, bytes.data(),
                                   static_cast<ULONG>(bytes.size()), hash.data(), static_cast<ULONG>(hash.size()))))
#else
    if (EVP_Digest(bytes.data(), bytes.size(), hash.data(), nullptr, EVP_sha256(), nullptr) != 1)
#endif
        throw std::runtime_error("SHA-256 calculation failed");
    constexpr char hex[] = "0123456789abcdef";
    std::string digest;
    for (const auto b : hash) {
        digest += hex[b >> 4];
        digest += hex[b & 15];
    }
    if (digest != entry["sha256"].as<std::string>())
        throw std::invalid_argument("ONNX graph SHA-256 mismatch: " + path.u8string());
    return bytes;
}

void check_class_map(const Ort::Session &session, const YAML::Node &names, const std::vector<int> &ids) {
    Ort::AllocatorWithDefaultOptions allocator;
    const auto meta = session.GetModelMetadata().LookupCustomMetadataMapAllocated("names", allocator);
    if (!meta || !names.IsSequence() || names.size() != ids.size())
        throw std::invalid_argument("Missing segmentation class map");
    const auto graph_names = YAML::Load(meta.get());
    if (!graph_names.IsMap() || graph_names.size() != ids.size())
        throw std::invalid_argument("Incompatible graph class map");
    for (std::size_t i = 0; i < ids.size(); ++i) {
        const auto label = names[i].as<std::string>();
        if (graph_names[i].as<std::string>() != label ||
            (label.rfind("tless_", 0) == 0 && label != "tless_" + std::to_string(ids[i])))
            throw std::invalid_argument("Graph class order or T-LESS object ID disagrees with manifest");
    }
}

void enable_cuda(Ort::SessionOptions &options, bool half) {
    const auto &api = Ort::GetApi();
    OrtCUDAProviderOptionsV2 *raw = nullptr;
    Ort::ThrowOnError(api.CreateCUDAProviderOptions(&raw));
    const std::unique_ptr<OrtCUDAProviderOptionsV2, decltype(api.ReleaseCUDAProviderOptions)> cuda(
        raw, api.ReleaseCUDAProviderOptions);
    const char *keys[]{"device_id",
                       "gpu_mem_limit",
                       "arena_extend_strategy",
                       "cudnn_conv_algo_search",
                       "cudnn_conv_use_max_workspace",
                       "use_tf32",
                       "do_copy_in_default_stream"};
    // cuDNN 9 also uses this switch when selecting FP16 Tensor Core plans.
    const char *values[]{"0", "268435456", "kSameAsRequested", "HEURISTIC", "0", half ? "1" : "0", "1"};
    Ort::ThrowOnError(api.UpdateCUDAProviderOptions(cuda.get(), keys, values, std::size(keys)));
    options.AppendExecutionProvider_CUDA_V2(*cuda);
}

void check_tensor(const Ort::Session &session, bool input, std::size_t index, const char *name,
                  const std::vector<int64_t> &shape, ONNXTensorElementDataType dtype) {
    Ort::AllocatorWithDefaultOptions allocator;
    const auto actual =
        input ? session.GetInputNameAllocated(index, allocator) : session.GetOutputNameAllocated(index, allocator);
    const auto info = input ? session.GetInputTypeInfo(index) : session.GetOutputTypeInfo(index);
    const auto tensor = info.GetTensorTypeAndShapeInfo();
    if (std::string(actual.get()) != name || tensor.GetElementType() != dtype || tensor.GetShape() != shape)
        throw std::invalid_argument(std::string("Incompatible graph tensor: ") + name);
}

void unpack(const Ort::Value &value, bool half, std::vector<float> &out) {
    const auto n = value.GetTensorTypeAndShapeInfo().GetElementCount();
    if (half) {
        const auto *src = value.GetTensorData<Ort::Float16_t>();
        out.resize(n);
        std::transform(src, src + n, out.begin(), [](Ort::Float16_t v) { return v.ToFloat(); });
    } else {
        const auto *src = value.GetTensorData<float>();
        out.assign(src, src + n);
    }
}
} // namespace

Backend parse_backend(const std::string &name) {
    if (name == "cpu")
        return Backend::cpu;
    if (name == "cuda-fp32")
        return Backend::cuda_fp32;
    if (name == "cuda-fp16")
        return Backend::cuda_fp16;
    if (name == "cuda-fp16-checked")
        return Backend::cuda_fp16_checked;
    throw std::invalid_argument("Backend must be cpu, cuda-fp32, cuda-fp16 or cuda-fp16-checked");
}

struct OrtSegEngine::Impl {
    Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "vision_infer"};
    Ort::Session session{nullptr};
    Ort::Session review_session{nullptr};
    Ort::MemoryInfo host = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    SegmentationConfig cfg;
    bool half;
    static constexpr int side = 512, anchors = 5376, planes = 32, proto_side = side / 4;
    std::mutex mutex;
    std::vector<float> input, head, prototypes;
    std::vector<Ort::Float16_t> input16;

    Impl(const std::filesystem::path &manifest, Backend backend, const std::filesystem::path &profile)
        : half(backend == Backend::cuda_fp16 || backend == Backend::cuda_fp16_checked) {
        if (backend != Backend::cpu && backend != Backend::cuda_fp32 && !half)
            throw std::invalid_argument("Invalid inference backend");
        const auto release = read_manifest(manifest);
        cfg = {release["objects"].as<std::vector<int>>(), release["validation_confidence"].as<float>(),
               release["nms_iou"].as<float>(), release["max_det"].as<int>()};
        const std::set<int> unique(cfg.object_ids.begin(), cfg.object_ids.end());
        if (unique.empty() || unique.size() != cfg.object_ids.size() || *unique.begin() < 1 ||
            unique.size() > 1024 || cfg.max_detections < 1 || cfg.max_detections > 1000 ||
            !(cfg.confidence >= 0 && cfg.confidence <= 1) || !(cfg.nms_iou >= 0 && cfg.nms_iou <= 1) ||
            release["embedded_nms"].as<bool>())
            throw std::invalid_argument("Invalid segmentation model manifest");
        const auto open_graph = [&](bool fp16, bool cuda, const std::filesystem::path &prefix) {
            const auto bytes = verified_graph(manifest.parent_path(), release["graphs"][fp16 ? "fp16" : "fp32"]);
            auto opened = open(bytes, fp16, cuda, prefix);
            check_class_map(opened, release["names"], cfg.object_ids);
            return opened;
        };
        session = open_graph(half, backend != Backend::cpu, profile);
        if (backend == Backend::cuda_fp16_checked) {
            const auto policy = read_manifest(manifest.parent_path() / "phase4_precision.json");
            cfg.score_radius = policy["score_radius"].as<float>();
            cfg.edge_radius_px = policy["edge_radius_px"].as<float>();
            if (policy["fp16_sha256"].as<std::string>() != release["graphs"]["fp16"]["sha256"].as<std::string>() ||
                policy["fp32_sha256"].as<std::string>() != release["graphs"]["fp32"]["sha256"].as<std::string>() ||
                policy["confidence"].as<float>() != cfg.confidence ||
                !(cfg.score_radius >= 0 && cfg.score_radius <= 1) ||
                !(cfg.edge_radius_px >= 0 && cfg.edge_radius_px <= side))
                throw std::invalid_argument("Invalid or mismatched FP16 validation margins");
            auto extra_profile = profile;
            if (!extra_profile.empty())
                extra_profile += "-fp32";
            review_session = open_graph(false, true, extra_profile);
        }
    }

    Ort::Session open(const std::vector<unsigned char> &graph, bool half_graph, bool cuda,
                      const std::filesystem::path &profile) {
        Ort::SessionOptions options;
        options.SetIntraOpNumThreads(2).SetInterOpNumThreads(1).SetGraphOptimizationLevel(ORT_ENABLE_ALL);
        if (!profile.empty())
            options.EnableProfiling(profile.c_str());
        if (cuda)
            enable_cuda(options, half_graph);
        Ort::Session opened(env, graph.data(), graph.size(), options);
        if (opened.GetInputCount() != 1 || opened.GetOutputCount() != 2)
            throw std::invalid_argument("Expected one input and two segmentation heads");
        const auto type = half_graph ? ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16 : ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
        check_tensor(opened, true, 0, "images", {1, 3, side, side}, type);
        check_tensor(opened, false, 0, "output0",
                     {1, 4 + static_cast<int64_t>(cfg.object_ids.size()) + planes, anchors}, type);
        check_tensor(opened, false, 1, "output1", {1, planes, proto_side, proto_side}, type);
        return opened;
    }

    Segmentation predict(const FrameContext::ColorBuffer &pixels, int width, int height, ColorFormat format,
                         TensorCapture *capture) {
        const std::lock_guard<std::mutex> lock(mutex);
        const auto start = Clock::now();
        const auto image = prepare_rgb(pixels, width, height, format, side, input);
        constexpr std::array<int64_t, 4> shape{1, 3, side, side};
        Ort::Value tensor{nullptr};
        if (half) {
            input16.resize(input.size());
            std::transform(input.begin(), input.end(), input16.begin(), [](float f) { return Ort::Float16_t(f); });
            tensor = Ort::Value::CreateTensor<Ort::Float16_t>(host, input16.data(), input16.size(), shape.data(),
                                                              shape.size());
        } else {
            tensor = Ort::Value::CreateTensor<float>(host, input.data(), input.size(), shape.data(), shape.size());
        }
        const auto prepared = Clock::now();
        auto result = execute(session, tensor, half, image, capture);
        result.preprocess_ms = elapsed(start, prepared);
        // A stable NMS decision does not bound prototype logits at the mask contour.
        // Any raw class score that could reach the working point requires the FP32 mask.
        const auto scores = head.begin() + 4 * anchors;
        const auto end_scores = scores + static_cast<std::ptrdiff_t>(cfg.object_ids.size()) * anchors;
        if (review_session && *std::max_element(scores, end_scores) >= cfg.confidence - cfg.score_radius) {
            result.instances.clear();
            const auto packing = Clock::now();
            auto original =
                Ort::Value::CreateTensor<float>(host, input.data(), input.size(), shape.data(), shape.size());
            result.preprocess_ms += elapsed(packing, Clock::now());
            auto checked = execute(review_session, original, false, image, capture);
            checked.fp32_reviewed = true;
            checked.preprocess_ms += result.preprocess_ms;
            checked.forward_ms += result.forward_ms;
            checked.decode_ms += result.decode_ms;
            return checked;
        }
        return result;
    }

    Segmentation execute(Ort::Session &active, const Ort::Value &tensor, bool half_graph, const Letterbox &image,
                         TensorCapture *capture) {
        const auto prepared = Clock::now();
        const char *inputs[]{"images"};
        const char *outputs[]{"output0", "output1"};
        const auto result = active.Run(Ort::RunOptions{nullptr}, inputs, &tensor, 1, outputs, 2);
        const auto inferred = Clock::now();
        unpack(result[0], half_graph, head);
        unpack(result[1], half_graph, prototypes);
        auto instances =
            decode_masks(head, anchors, prototypes, planes, proto_side, proto_side, image, cfg);
        const auto decoded = Clock::now();
        if (capture) {
            unpack(tensor, half_graph, capture->input);
            capture->head = head;
            capture->prototypes = prototypes;
        }
        return {std::move(instances), 0.0, elapsed(prepared, inferred), elapsed(inferred, decoded)};
    }
};

OrtSegEngine::OrtSegEngine(const std::filesystem::path &manifest, Backend backend,
                           const std::filesystem::path &profile)
    : impl_(std::make_unique<Impl>(manifest, backend, profile)) {}
OrtSegEngine::~OrtSegEngine() = default;
Segmentation OrtSegEngine::predict(const FrameContext &frame) {
    const auto &m = frame.metadata();
    return predict(frame.color(), static_cast<int>(m.camera.width), static_cast<int>(m.camera.height),
                   m.color_format);
}
Segmentation OrtSegEngine::predict(const FrameContext::ColorBuffer &pixels, int w, int h, ColorFormat format,
                                   TensorCapture *capture) {
    return impl_->predict(pixels, w, h, format, capture);
}
std::string OrtSegEngine::runtime_version() { return Ort::GetVersionString(); }
} // namespace vision_engine::infer
