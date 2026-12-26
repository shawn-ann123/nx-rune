#include "NNDetector.hpp"

#include "class_loader.hpp"
#include "img_viz.hpp"
#include "control_plane.hpp"
#include "json.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <glog/logging.h>
#include <NvInfer.h>
#include <NvOnnxParser.h>
#include <cuda_runtime_api.h>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#ifndef RP_HAS_CUDA_PREPROCESS
#define RP_HAS_CUDA_PREPROCESS 0
#endif

#if RP_HAS_CUDA_PREPROCESS
extern "C" cudaError_t launch_letterbox_bgr_to_rgb_chw(
    const std::uint8_t *src_device,
    int src_w,
    int src_h,
    int src_step_bytes,
    float *dst_device,
    int dst_w,
    int dst_h,
    int pad_x,
    int pad_y,
    int resized_w,
    int resized_h,
    cudaStream_t stream);
#endif

namespace
{
constexpr int kKeypointCount = 5;
constexpr int kKeypointDimension = 3;
constexpr float kDefaultConfidenceThreshold = 0.8F;
constexpr float kDefaultKeypointConfidenceThreshold = 0.8F;
constexpr float kDefaultNmsDistance = 30.0F;
constexpr int kDefaultMinimumValidKeypoints = kKeypointCount;
constexpr int kDefaultWorkspaceSizeMb = 1024;

class TensorRtLogger final : public nvinfer1::ILogger
{
public:
    void log(Severity severity, const char *message) noexcept override
    {
        if (severity == Severity::kINTERNAL_ERROR || severity == Severity::kERROR)
            LOG(ERROR) << "[TensorRT] " << message;
        else if (severity == Severity::kWARNING)
            LOG(WARNING) << "[TensorRT] " << message;
        else if (severity == Severity::kINFO)
            LOG(INFO) << "[TensorRT] " << message;
    }
};

TensorRtLogger g_tensor_rt_logger;

void check_cuda(cudaError_t status, const char *operation)
{
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

std::size_t element_count(const nvinfer1::Dims &dims)
{
    std::size_t result = 1;
    for (int index = 0; index < dims.nbDims; ++index)
    {
        if (dims.d[index] <= 0)
            throw std::runtime_error("TensorRT engine contains a dynamic or invalid tensor dimension");
        result *= static_cast<std::size_t>(dims.d[index]);
    }
    return result;
}

struct DetectorConfig
{
    std::filesystem::path config_path;
    std::filesystem::path model_path;
    std::filesystem::path engine_cache_path;
    bool fp16 = true;
    int workspace_size_mb = kDefaultWorkspaceSizeMb;
    float confidence_threshold = kDefaultConfidenceThreshold;
    float keypoint_confidence_threshold = kDefaultKeypointConfidenceThreshold;
    float nms_distance = kDefaultNmsDistance;
    int minimum_valid_keypoints = kDefaultMinimumValidKeypoints;
};

struct LetterboxResult
{
    cv::Mat image;
    float scale = 1.0F;
    int padding_x = 0;
    int padding_y = 0;
};

struct Detection
{
    int class_id = -1;
    float confidence = 0.0F;
    float quality = 0.0F;
    cv::Point2f center{0.0F, 0.0F};
    std::array<cv::Point2f, kKeypointCount> keypoints{};
    std::array<float, kKeypointCount> keypoint_confidences{};
};

template <typename T>
void read_optional(const cv::FileNode &node, const char *key, T &value)
{
    const cv::FileNode field = node[key];
    if (!field.empty())
        field >> value;
}

DetectorConfig load_detector_config()
{
    DetectorConfig result;
    result.config_path = DETECTOR_CONFIG_DIR / "detect.json";

    J_DETECT.updateJson();
    if (!J_DETECT.config_.isOpened())
        throw std::runtime_error("failed to open detector config: " + result.config_path.string());

    const cv::FileNode node = J_DETECT.config_["rune_detect"];
    if (node.empty() || !node.isMap())
        throw std::runtime_error("detect.json rune_detect configuration must be an object");
    std::string model;
    read_optional(node, "model", model);
    if (node["model"].empty())
        read_optional(node, "model_path", model);
    std::string engine_cache;
    read_optional(node, "engine_cache", engine_cache);
    read_optional(node, "fp16", result.fp16);
    read_optional(node, "workspace_size_mb", result.workspace_size_mb);
    read_optional(node, "conf", result.confidence_threshold);
    if (node["conf"].empty())
        read_optional(node, "confidence_threshold", result.confidence_threshold);
    read_optional(node, "kconf", result.keypoint_confidence_threshold);
    if (node["kconf"].empty())
        read_optional(node, "keypoint_confidence_threshold", result.keypoint_confidence_threshold);
    read_optional(node, "nms", result.nms_distance);
    if (node["nms"].empty())
        read_optional(node, "nms_distance", result.nms_distance);
    if (node["nms"].empty() && node["nms_distance"].empty())
        read_optional(node, "nms_distance_threshold", result.nms_distance);
    read_optional(node, "min_valid_kpts", result.minimum_valid_keypoints);
    if (node["min_valid_kpts"].empty())
        read_optional(node, "min_valid_keypoints", result.minimum_valid_keypoints);
    if (node["min_valid_kpts"].empty() && node["min_valid_keypoints"].empty())
        read_optional(node, "minimum_valid_keypoints", result.minimum_valid_keypoints);

    if (model.empty())
        throw std::runtime_error("detector config is missing the required string field 'model': " +
                                 result.config_path.string());
    if (result.workspace_size_mb <= 0)
        throw std::runtime_error("detector config field 'workspace_size_mb' must be greater than zero");
    if (!std::isfinite(result.confidence_threshold) || result.confidence_threshold < 0.0F ||
        result.confidence_threshold > 1.0F)
        throw std::runtime_error("detector config field 'conf' must be in [0, 1]");
    if (!std::isfinite(result.keypoint_confidence_threshold) ||
        result.keypoint_confidence_threshold < 0.0F || result.keypoint_confidence_threshold > 1.0F)
        throw std::runtime_error("detector config field 'kconf' must be in [0, 1]");
    if (!std::isfinite(result.nms_distance) || result.nms_distance <= 0.0F)
        throw std::runtime_error("detector config field 'nms' must be greater than zero");
    if (result.minimum_valid_keypoints < 1 || result.minimum_valid_keypoints > kKeypointCount)
        throw std::runtime_error("detector config field 'min_valid_kpts' must be in [1, 5]");

    result.model_path = std::filesystem::path(model);
    if (result.model_path.is_relative())
        result.model_path = DETECTOR_CONFIG_DIR / result.model_path;
    result.model_path = result.model_path.lexically_normal();

    if (engine_cache.empty())
    {
        result.engine_cache_path = result.model_path;
        result.engine_cache_path.replace_extension(".trt.engine");
    }
    else
    {
        result.engine_cache_path = std::filesystem::path(engine_cache);
        if (result.engine_cache_path.is_relative())
            result.engine_cache_path = DETECTOR_CONFIG_DIR / result.engine_cache_path;
        result.engine_cache_path = result.engine_cache_path.lexically_normal();
    }

    if (!std::filesystem::is_regular_file(result.model_path))
        throw std::runtime_error("detector model is not a regular file: " + result.model_path.string());

    return result;
}

bool is_rune_mode(AimMode mode)
{
    return mode == AimMode::SmallRune || mode == AimMode::BigRune;
}

int map_class_for_mode(int model_class, AimMode mode)
{
    // RuneDetectionModel classes: 0 inactive, 1 small activated, 2 big activated.
    if (model_class == 0)
        return 0;
    if (mode == AimMode::SmallRune && model_class == 1)
        return 1;
    if (mode == AimMode::BigRune && model_class == 2)
        return 1;
    return -1;
}

cv::Point to_integer_point(const cv::Point2f &point)
{
    return {cvRound(point.x), cvRound(point.y)};
}

std::string class_name(int class_id)
{
    switch (class_id)
    {
    case 0:
        return "inactive";
    case 1:
        return "small activated";
    case 2:
        return "big activated";
    default:
        return "class " + std::to_string(class_id);
    }
}
} // namespace

class NNDetector::Impl
{
public:
    ~Impl()
    {
        if (m_stream != nullptr)
            cudaStreamSynchronize(m_stream);
        if (m_device_src != nullptr)
            cudaFree(m_device_src);
        if (m_device_output != nullptr)
            cudaFree(m_device_output);
        if (m_device_input != nullptr)
            cudaFree(m_device_input);
        if (m_host_input != nullptr)
            cudaFreeHost(m_host_input);
        if (m_host_output != nullptr)
            cudaFreeHost(m_host_output);
        if (m_stream != nullptr)
            cudaStreamDestroy(m_stream);
    }

    void initialize()
    {
        m_config = load_detector_config();

        m_runtime.reset(nvinfer1::createInferRuntime(g_tensor_rt_logger));
        if (!m_runtime)
            throw std::runtime_error("failed to create TensorRT runtime");

        m_engine.reset(load_cached_engine());
        if (!m_engine)
        {
            LOG(INFO) << "[NNDetector] building TensorRT engine from " << m_config.model_path;
            m_engine.reset(build_engine());
            save_engine_cache();
        }
        m_context.reset(m_engine->createExecutionContext());
        if (!m_context)
            throw std::runtime_error("failed to create TensorRT execution context");

        if (m_engine->getNbIOTensors() != 2)
            throw std::runtime_error("rune model must have exactly one input and one output");
        for (int index = 0; index < m_engine->getNbIOTensors(); ++index)
        {
            const char *name = m_engine->getIOTensorName(index);
            if (m_engine->getTensorIOMode(name) == nvinfer1::TensorIOMode::kINPUT)
                m_input_name = name;
            else
                m_output_name = name;
        }
        if (m_input_name.empty() || m_output_name.empty())
            throw std::runtime_error("failed to identify TensorRT input and output tensors");
        if (m_engine->getTensorDataType(m_input_name.c_str()) != nvinfer1::DataType::kFLOAT ||
            m_engine->getTensorDataType(m_output_name.c_str()) != nvinfer1::DataType::kFLOAT)
            throw std::runtime_error("rune model input and output tensors must be float32");

        const nvinfer1::Dims input_shape = m_engine->getTensorShape(m_input_name.c_str());
        if (input_shape.nbDims != 4 || input_shape.d[0] != 1 || input_shape.d[1] != 3 ||
            input_shape.d[2] <= 0 || input_shape.d[3] <= 0)
            throw std::runtime_error("rune model input must have static NCHW shape [1,3,H,W]");
        m_input_height = input_shape.d[2];
        m_input_width = input_shape.d[3];

        const nvinfer1::Dims output_shape = m_engine->getTensorShape(m_output_name.c_str());
        if (output_shape.nbDims != 3 || output_shape.d[0] != 1)
            throw std::runtime_error("rune model output must be [1,C,A] or [1,A,C]");

        // The layout test deliberately follows RuneDetectionModel-master.
        if (output_shape.d[1] <= 256 && output_shape.d[2] >= 100)
        {
            m_output_is_nca = true;
            m_output_channels = output_shape.d[1];
            m_anchor_count = output_shape.d[2];
        }
        else
        {
            m_output_is_nca = false;
            m_anchor_count = output_shape.d[1];
            m_output_channels = output_shape.d[2];
        }

        // The published contract is the repository's five-point rune format.
        // RuneDetectionModel-master exports 3 + 5*3 = 18 channels.
        if (m_output_channels != 3 + kKeypointCount * kKeypointDimension)
        {
            std::ostringstream message;
            message << "unsupported rune head: expected 18 channels (3 classes + 5x3 keypoints), got "
                    << m_output_channels;
            throw std::runtime_error(message.str());
        }
        m_class_count = 3;

        m_host_input_count = element_count(input_shape);
        m_host_output_count = element_count(output_shape);
        check_cuda(cudaStreamCreate(&m_stream), "cudaStreamCreate");
        check_cuda(cudaHostAlloc(reinterpret_cast<void **>(&m_host_input),
                                 m_host_input_count * sizeof(float),
                                 cudaHostAllocDefault),
                   "cudaHostAlloc(input)");
        check_cuda(cudaHostAlloc(reinterpret_cast<void **>(&m_host_output),
                                 m_host_output_count * sizeof(float),
                                 cudaHostAllocDefault),
                   "cudaHostAlloc(output)");
        check_cuda(cudaMalloc(&m_device_input, m_host_input_count * sizeof(float)), "cudaMalloc(input)");
        check_cuda(cudaMalloc(&m_device_output, m_host_output_count * sizeof(float)), "cudaMalloc(output)");
        if (!m_context->setTensorAddress(m_input_name.c_str(), m_device_input) ||
            !m_context->setTensorAddress(m_output_name.c_str(), m_device_output))
            throw std::runtime_error("failed to bind TensorRT tensor addresses");

        if (const char *enh = std::getenv("NN_DETECTOR_ENHANCED");
            enh != nullptr && std::string_view(enh) == "0")
        {
            m_enhanced = false;
        }
#if RP_HAS_CUDA_PREPROCESS
        m_use_cuda_preprocess = true;
        if (const char *cp = std::getenv("NN_DETECTOR_CUDA_PREPROCESS");
            cp != nullptr && std::string_view(cp) == "0")
        {
            m_use_cuda_preprocess = false;
        }
#else
        m_use_cuda_preprocess = false;
#endif
        LOG(INFO) << "[NNDetector] initialized CUDA/TensorRT rune model; model=" << m_config.model_path
                  << ", engine_cache=" << m_config.engine_cache_path
                  << ", fp16=" << (m_config.fp16 ? "requested" : "disabled")
                  << ", input=" << m_input_width << 'x' << m_input_height
                  << ", output_layout=" << (m_output_is_nca ? "[N,C,A]" : "[N,A,C]")
                  << ", anchors=" << m_anchor_count
                  << ", conf=" << m_config.confidence_threshold
                  << ", kconf=" << m_config.keypoint_confidence_threshold
                  << ", nms=" << m_config.nms_distance
                  << ", min_valid_kpts=" << m_config.minimum_valid_keypoints
                  << ", enhanced=" << (m_enhanced ? 1 : 0)
                  << ", cuda_preprocess=" << (m_use_cuda_preprocess ? 1 : 0)
                  << ", pinned_io=1";
    }

    std::vector<Detection> infer(const cv::Mat &source, int my_color = -1)
    {
        using Clock = std::chrono::steady_clock;
        static auto win_start = Clock::now();
        static double sum_lb = 0.0, sum_pack = 0.0, sum_trt = 0.0, sum_post = 0.0, sum_tot = 0.0;
        static double max_lb = 0.0, max_pack = 0.0, max_trt = 0.0, max_post = 0.0, max_tot = 0.0;
        static int count = 0;

        const auto t0 = Clock::now();
        const cv::Mat bgr = normalize_input(source);
        LetterboxResult letterbox;
        std::chrono::steady_clock::time_point t1 = t0;
        std::chrono::steady_clock::time_point t2 = t0;

#if RP_HAS_CUDA_PREPROCESS
        if (m_use_cuda_preprocess)
        {
            letterbox.scale = std::min(
                static_cast<float>(m_input_width) / static_cast<float>(bgr.cols),
                static_cast<float>(m_input_height) / static_cast<float>(bgr.rows));
            const int resized_width = static_cast<int>(std::round(bgr.cols * letterbox.scale));
            const int resized_height = static_cast<int>(std::round(bgr.rows * letterbox.scale));
            letterbox.padding_x = (m_input_width - resized_width) / 2;
            letterbox.padding_y = (m_input_height - resized_height) / 2;

            const std::size_t row_bytes = static_cast<std::size_t>(bgr.cols) * 3U;
            const std::size_t needed_bytes = row_bytes * static_cast<std::size_t>(bgr.rows);
            if (needed_bytes > m_device_src_bytes)
            {
                if (m_device_src != nullptr)
                    check_cuda(cudaFree(m_device_src), "cudaFree(src)");
                check_cuda(cudaMalloc(reinterpret_cast<void **>(&m_device_src), needed_bytes),
                           "cudaMalloc(src)");
                m_device_src_bytes = needed_bytes;
            }
            t1 = Clock::now();
            t2 = t1;

            check_cuda(cudaMemcpy2DAsync(m_device_src,
                                         row_bytes,
                                         bgr.data,
                                         bgr.step,
                                         row_bytes,
                                         static_cast<std::size_t>(bgr.rows),
                                         cudaMemcpyHostToDevice,
                                         m_stream),
                       "cudaMemcpy2DAsync(src)");
            check_cuda(launch_letterbox_bgr_to_rgb_chw(
                           m_device_src,
                           bgr.cols,
                           bgr.rows,
                           static_cast<int>(row_bytes),
                           static_cast<float *>(m_device_input),
                           m_input_width,
                           m_input_height,
                           letterbox.padding_x,
                           letterbox.padding_y,
                           resized_width,
                           resized_height,
                           m_stream),
                       "launch_letterbox_bgr_to_rgb_chw");
        }
        else
#endif
        {
            letterbox = preprocess_letterbox(bgr);
            if (!letterbox.image.isContinuous())
                letterbox.image = letterbox.image.clone();
            t1 = Clock::now();

            // Preserve the trained model's preprocessing contract exactly: BGR u8 NHWC
            // becomes RGB float32 NCHW in [0,1].
            const std::size_t plane_size = static_cast<std::size_t>(m_input_width) * m_input_height;
            for (int y = 0; y < m_input_height; ++y)
            {
                const cv::Vec3b *row = letterbox.image.ptr<cv::Vec3b>(y);
                for (int x = 0; x < m_input_width; ++x)
                {
                    const std::size_t pixel = static_cast<std::size_t>(y) * m_input_width + x;
                    m_host_input[pixel] = static_cast<float>(row[x][2]) / 255.0F;
                    m_host_input[plane_size + pixel] = static_cast<float>(row[x][1]) / 255.0F;
                    m_host_input[2 * plane_size + pixel] = static_cast<float>(row[x][0]) / 255.0F;
                }
            }
            t2 = Clock::now();

            check_cuda(cudaMemcpyAsync(m_device_input,
                                       m_host_input,
                                       m_host_input_count * sizeof(float),
                                       cudaMemcpyHostToDevice,
                                       m_stream),
                       "cudaMemcpyAsync(input)");
        }
        if (!m_context->enqueueV3(m_stream))
            throw std::runtime_error("TensorRT enqueueV3 failed");
        check_cuda(cudaMemcpyAsync(m_host_output,
                                   m_device_output,
                                   m_host_output_count * sizeof(float),
                                   cudaMemcpyDeviceToHost,
                                   m_stream),
                   "cudaMemcpyAsync(output)");
        check_cuda(cudaStreamSynchronize(m_stream), "cudaStreamSynchronize");
        const auto t3 = Clock::now();

        std::vector<Detection> detections = postprocess(letterbox, bgr, my_color);
        const auto t4 = Clock::now();

        const double lb_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        const double pack_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
        const double trt_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
        const double post_ms = std::chrono::duration<double, std::milli>(t4 - t3).count();
        const double tot_ms = std::chrono::duration<double, std::milli>(t4 - t0).count();
        sum_lb += lb_ms; max_lb = std::max(max_lb, lb_ms);
        sum_pack += pack_ms; max_pack = std::max(max_pack, pack_ms);
        sum_trt += trt_ms; max_trt = std::max(max_trt, trt_ms);
        sum_post += post_ms; max_post = std::max(max_post, post_ms);
        sum_tot += tot_ms; max_tot = std::max(max_tot, tot_ms);
        ++count;

        const double win_s = std::chrono::duration<double>(t4 - win_start).count();
        if (win_s >= 1.0 && count > 0)
        {
            LOG(INFO) << std::fixed << std::setprecision(2)
                      << "[PROF][NNDet] fps=" << (static_cast<double>(count) / win_s)
                      << " letterbox=" << (sum_lb / count) << "/" << max_lb << "ms"
                      << " hwc2chw=" << (sum_pack / count) << "/" << max_pack << "ms"
                      << " trt_sync=" << (sum_trt / count) << "/" << max_trt << "ms"
                      << " post=" << (sum_post / count) << "/" << max_post << "ms"
                      << " total=" << (sum_tot / count) << "/" << max_tot << "ms"
                      << " dets=" << detections.size();
            win_start = t4;
            sum_lb = sum_pack = sum_trt = sum_post = sum_tot = 0.0;
            max_lb = max_pack = max_trt = max_post = max_tot = 0.0;
            count = 0;
        }
        return detections;
    }

    std::vector<NNRuneInfo> convert_for_mode(const std::vector<Detection> &detections, AimMode mode) const
    {
        std::vector<NNRuneInfo> result;
        result.reserve(detections.size());

        for (const Detection &detection : detections)
        {
            const int published_class = map_class_for_mode(detection.class_id, mode);
            if (published_class < 0)
                continue;

            NNRuneInfo rune;
            rune.top = to_integer_point(detection.keypoints[0]);
            rune.left = to_integer_point(detection.keypoints[1]);
            rune.point_R = to_integer_point(detection.keypoints[2]);
            rune.right = to_integer_point(detection.keypoints[3]);
            rune.bottom = to_integer_point(detection.keypoints[4]);
            rune.class_id = published_class;
            rune.confidence = detection.confidence;
            rune.keypoints_f = detection.keypoints;
            rune.keypoint_confidences = detection.keypoint_confidences;
            rune.has_float_keypoints = true;
            result.emplace_back(std::move(rune));
        }
        return result;
    }

    void visualize(const cv::Mat &source, const std::vector<Detection> &detections, AimMode mode) const
    {
        if (!ImgViz::enabled() || source.empty())
            return;
        std::ostringstream overlay;
        overlay << '[';
        bool first = true;
        double best_confidence = 0.0;
        for (const Detection &detection : detections)
        {
            if (map_class_for_mode(detection.class_id, mode) < 0)
                continue;
            if (!first) overlay << ',';
            first = false;
            best_confidence = std::max(best_confidence, static_cast<double>(detection.confidence));
            overlay << "{\"class_id\":" << detection.class_id
                    << ",\"label\":\"" << class_name(detection.class_id)
                    << "\",\"confidence\":" << detection.confidence
                    << ",\"quality\":" << detection.quality << ",\"points\":[";
            for (std::size_t index = 0; index < detection.keypoints.size(); ++index)
            {
                if (index) overlay << ',';
                overlay << "{\"x\":" << detection.keypoints[index].x
                        << ",\"y\":" << detection.keypoints[index].y << '}';
            }
            overlay << "]}";
        }
        overlay << ']';
        ControlPlane::instance().publish_detection_overlay(overlay.str(), best_confidence);
        // 调参台只显示二值化结果，流图像改由 PowerRuneProcessor 发布。
    }

private:
    nvinfer1::ICudaEngine *load_cached_engine()
    {
        if (!std::filesystem::is_regular_file(m_config.engine_cache_path))
            return nullptr;

        std::ifstream input(m_config.engine_cache_path, std::ios::binary | std::ios::ate);
        if (!input)
            return nullptr;
        const std::streamsize size = input.tellg();
        if (size <= 0)
            return nullptr;
        input.seekg(0, std::ios::beg);
        std::vector<char> bytes(static_cast<std::size_t>(size));
        if (!input.read(bytes.data(), size))
            return nullptr;

        nvinfer1::ICudaEngine *engine = m_runtime->deserializeCudaEngine(bytes.data(), bytes.size());
        if (engine == nullptr)
            LOG(WARNING) << "[NNDetector] cached TensorRT engine is incompatible; rebuilding: "
                         << m_config.engine_cache_path;
        else
            LOG(INFO) << "[NNDetector] loaded cached TensorRT engine: " << m_config.engine_cache_path;
        return engine;
    }

    nvinfer1::ICudaEngine *build_engine()
    {
        std::unique_ptr<nvinfer1::IBuilder> builder(nvinfer1::createInferBuilder(g_tensor_rt_logger));
        if (!builder)
            throw std::runtime_error("failed to create TensorRT builder");
        std::unique_ptr<nvinfer1::INetworkDefinition> network(builder->createNetworkV2(0U));
        if (!network)
            throw std::runtime_error("failed to create TensorRT network");
        std::unique_ptr<nvonnxparser::IParser> parser(
            nvonnxparser::createParser(*network, g_tensor_rt_logger));
        if (!parser || !parser->parseFromFile(
                           m_config.model_path.c_str(),
                           static_cast<int>(nvinfer1::ILogger::Severity::kWARNING)))
            throw std::runtime_error("failed to parse rune ONNX model with TensorRT");

        std::unique_ptr<nvinfer1::IBuilderConfig> builder_config(builder->createBuilderConfig());
        if (!builder_config)
            throw std::runtime_error("failed to create TensorRT builder config");
        builder_config->setMemoryPoolLimit(
            nvinfer1::MemoryPoolType::kWORKSPACE,
            static_cast<std::size_t>(m_config.workspace_size_mb) * 1024U * 1024U);
        if (m_config.fp16)
        {
            if (builder->platformHasFastFp16())
                builder_config->setFlag(nvinfer1::BuilderFlag::kFP16);
            else
                LOG(WARNING) << "[NNDetector] fp16 requested but the CUDA device has no fast FP16 support";
        }

        std::unique_ptr<nvinfer1::IHostMemory> plan(
            builder->buildSerializedNetwork(*network, *builder_config));
        if (!plan)
            throw std::runtime_error("TensorRT failed to build a serialized engine");
        nvinfer1::ICudaEngine *engine = m_runtime->deserializeCudaEngine(plan->data(), plan->size());
        if (!engine)
            throw std::runtime_error("TensorRT failed to deserialize the newly built engine");
        return engine;
    }

    void save_engine_cache() const
    {
        std::unique_ptr<nvinfer1::IHostMemory> plan(m_engine->serialize());
        if (!plan)
        {
            LOG(WARNING) << "[NNDetector] failed to serialize TensorRT engine cache";
            return;
        }

        std::error_code error;
        const std::filesystem::path parent = m_config.engine_cache_path.parent_path();
        if (!parent.empty())
            std::filesystem::create_directories(parent, error);
        if (error)
        {
            LOG(WARNING) << "[NNDetector] cannot create engine cache directory: " << error.message();
            return;
        }
        std::ofstream output(m_config.engine_cache_path, std::ios::binary | std::ios::trunc);
        if (!output || !output.write(static_cast<const char *>(plan->data()), plan->size()))
        {
            LOG(WARNING) << "[NNDetector] cannot write TensorRT engine cache: "
                         << m_config.engine_cache_path;
            return;
        }
        LOG(INFO) << "[NNDetector] saved TensorRT engine cache: " << m_config.engine_cache_path;
    }

    cv::Mat normalize_input(const cv::Mat &source) const
    {
        if (source.empty())
            throw std::invalid_argument("cannot infer an empty image");

        if (source.type() == CV_8UC3)
            return source;

        cv::Mat bgr;
        if (source.type() == CV_8UC1)
            cv::cvtColor(source, bgr, cv::COLOR_GRAY2BGR);
        else if (source.type() == CV_8UC4)
            cv::cvtColor(source, bgr, cv::COLOR_BGRA2BGR);
        else
            throw std::invalid_argument("rune detector expects an 8-bit 1-, 3-, or 4-channel image");
        return bgr;
    }

    LetterboxResult preprocess_letterbox(const cv::Mat &source) const
    {
        LetterboxResult result;
        result.scale = std::min(
            static_cast<float>(m_input_width) / static_cast<float>(source.cols),
            static_cast<float>(m_input_height) / static_cast<float>(source.rows));

        const int resized_width = static_cast<int>(std::round(source.cols * result.scale));
        const int resized_height = static_cast<int>(std::round(source.rows * result.scale));
        result.padding_x = (m_input_width - resized_width) / 2;
        result.padding_y = (m_input_height - resized_height) / 2;
        const int right_padding = m_input_width - resized_width - result.padding_x;
        const int bottom_padding = m_input_height - resized_height - result.padding_y;

        cv::Mat resized;
        if (resized_width != source.cols || resized_height != source.rows)
            cv::resize(source, resized, cv::Size(resized_width, resized_height));
        else
            resized = source;

        if (result.padding_x > 0 || result.padding_y > 0 || right_padding > 0 || bottom_padding > 0)
        {
            cv::copyMakeBorder(
                resized,
                result.image,
                result.padding_y,
                bottom_padding,
                result.padding_x,
                right_padding,
                cv::BORDER_CONSTANT,
                cv::Scalar(114, 114, 114));
        }
        else
        {
            result.image = resized;
        }
        return result;
    }

    static float compute_ring_diam(const Detection &d)
    {
        const float d04 = cv::norm(d.keypoints[0] - d.keypoints[4]);
        const float d13 = cv::norm(d.keypoints[1] - d.keypoints[3]);
        return 0.5F * (d04 + d13);
    }

    static bool check_2d_geometry(const Detection &d)
    {
        const cv::Point2f &p0 = d.keypoints[0];
        const cv::Point2f &p1 = d.keypoints[1];
        const cv::Point2f &p2 = d.keypoints[2];
        const cv::Point2f &p3 = d.keypoints[3];
        const cv::Point2f &p4 = d.keypoints[4];

        const float d04 = cv::norm(p0 - p4);
        const float d13 = cv::norm(p1 - p3);
        if (d04 < 8.0F || d13 < 8.0F)
            return false;
        const float aspect = d04 / std::max(d13, 1e-3F);
        if (aspect < 0.35F || aspect > 2.8F)
            return false;

        const cv::Point2f v04 = p4 - p0;
        const cv::Point2f v13 = p3 - p1;
        const float quad_area = 0.5F * std::abs(v04.x * v13.y - v04.y * v13.x);
        if (quad_area < 0.25F * d04 * d13)
            return false;

        if (d.keypoint_confidences[2] >= 0.15F)
        {
            const cv::Point2f armor_c = 0.25F * (p0 + p1 + p3 + p4);
            const float arm_px = cv::norm(armor_c - p2);
            const float ring_d = 0.5F * (d04 + d13);
            const float ratio = arm_px / std::max(ring_d, 1e-3F);
            if (ratio < 0.8F || ratio > 5.0F)
                return false;
        }
        return true;
    }

    static bool check_color_sample(const cv::Mat &bgr, const Detection &d, int my_color)
    {
        if (bgr.empty() || bgr.type() != CV_8UC3 || (my_color != 0 && my_color != 1))
            return true;

        const cv::Point2f &p0 = d.keypoints[0];
        const cv::Point2f &p1 = d.keypoints[1];
        const cv::Point2f &p3 = d.keypoints[3];
        const cv::Point2f &p4 = d.keypoints[4];
        const cv::Point2f c = 0.25F * (p0 + p1 + p3 + p4);

        const std::array<cv::Point2f, 4> ring_pts{p0, p3, p4, p1};
        double diff_sum = 0.0;
        int cnt = 0;
        auto sample_pt = [&](const cv::Point2f &pt)
        {
            const int x = std::clamp(static_cast<int>(std::lround(pt.x)), 0, bgr.cols - 1);
            const int y = std::clamp(static_cast<int>(std::lround(pt.y)), 0, bgr.rows - 1);
            const cv::Vec3b px = bgr.at<cv::Vec3b>(y, x);
            const double rb = static_cast<double>(px[2]) - static_cast<double>(px[0]);
            diff_sum += (my_color == 0) ? rb : -rb;
            ++cnt;
        };
        for (int e = 0; e < 4; ++e)
        {
            const cv::Point2f &a = ring_pts[e];
            const cv::Point2f &b = ring_pts[(e + 1) % 4];
            sample_pt(a);
            sample_pt(0.5F * (a + b));
            sample_pt(0.5F * (a + c));
        }
        sample_pt(c);

        const double mean_diff = (cnt > 0) ? (diff_sum / static_cast<double>(cnt)) : 0.0;
        return mean_diff >= -15.0;
    }

    std::vector<Detection> postprocess(
        const LetterboxResult &letterbox,
        const cv::Mat &bgr,
        int my_color)
    {
        const int original_width = bgr.cols;
        const int original_height = bgr.rows;
        const float *const output = m_host_output;

        const auto value_at = [this, output](int channel, int anchor)
        {
            return m_output_is_nca
                       ? output[channel * m_anchor_count + anchor]
                       : output[anchor * m_output_channels + channel];
        };

        const float conf_floor = m_enhanced
                                     ? std::min(0.10F, m_config.confidence_threshold)
                                     : m_config.confidence_threshold;

        std::vector<Detection> detections;
        detections.reserve(64);
        for (int anchor = 0; anchor < m_anchor_count; ++anchor)
        {
            int best_class = -1;
            float best_confidence = 0.0F;
            for (int class_index = 0; class_index < m_class_count; ++class_index)
            {
                const float score = value_at(class_index, anchor);
                if (std::isfinite(score) && score > best_confidence)
                {
                    best_confidence = score;
                    best_class = class_index;
                }
            }
            if (best_class < 0 || best_confidence < conf_floor)
                continue;

            Detection detection;
            detection.class_id = best_class;
            detection.confidence = best_confidence;

            int valid_keypoints = 0;
            int valid_ring_kpts = 0;
            float keypoint_confidence_sum = 0.0F;
            cv::Point2f valid_center{0.0F, 0.0F};
            bool invalid_keypoint = false;

            for (int keypoint = 0; keypoint < kKeypointCount; ++keypoint)
            {
                const int base = m_class_count + keypoint * kKeypointDimension;
                float x = (value_at(base, anchor) - static_cast<float>(letterbox.padding_x)) /
                          letterbox.scale;
                float y = (value_at(base + 1, anchor) - static_cast<float>(letterbox.padding_y)) /
                          letterbox.scale;
                const float keypoint_confidence = value_at(base + 2, anchor);

                const float margin = m_enhanced ? -20.0F : 0.0F;
                if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(keypoint_confidence) ||
                    x < margin || y < margin)
                {
                    invalid_keypoint = true;
                    break;
                }

                x = std::clamp(x, 0.0F, static_cast<float>(original_width - 1));
                y = std::clamp(y, 0.0F, static_cast<float>(original_height - 1));
                detection.keypoints[keypoint] = {x, y};
                detection.keypoint_confidences[keypoint] = keypoint_confidence;

                if (keypoint_confidence >= m_config.keypoint_confidence_threshold)
                {
                    ++valid_keypoints;
                    if (keypoint != 2)
                        ++valid_ring_kpts;
                    keypoint_confidence_sum += keypoint_confidence;
                    valid_center += detection.keypoints[keypoint];
                }
            }

            if (invalid_keypoint)
                continue;

            const bool kpt_ok = m_enhanced
                                    ? (valid_keypoints >= m_config.minimum_valid_keypoints || valid_ring_kpts == 4)
                                    : (valid_keypoints >= m_config.minimum_valid_keypoints);
            if (!kpt_ok || valid_keypoints == 0)
            {
                ++m_drop_kpt;
                continue;
            }

            const float mean_keypoint_confidence =
                keypoint_confidence_sum / static_cast<float>(valid_keypoints);
            detection.quality = detection.confidence * mean_keypoint_confidence;
            detection.center = 0.25F * (detection.keypoints[0] + detection.keypoints[1] +
                                        detection.keypoints[3] + detection.keypoints[4]);

            if (m_enhanced)
            {
                if (!check_2d_geometry(detection))
                {
                    ++m_drop_geom;
                    continue;
                }
                if (!check_color_sample(bgr, detection, my_color))
                {
                    ++m_drop_color;
                    continue;
                }
            }
            detections.emplace_back(std::move(detection));
        }

        if (!m_enhanced)
            return center_distance_nms(std::move(detections));

        std::vector<Detection> kept = scale_adaptive_wkf_nms(std::move(detections));
        return filter_common_r_center(std::move(kept));
    }

    std::vector<Detection> scale_adaptive_wkf_nms(std::vector<Detection> detections) const
    {
        std::sort(
            detections.begin(),
            detections.end(),
            [](const Detection &left, const Detection &right)
            {
                return left.quality > right.quality;
            });

        std::vector<Detection> kept;
        kept.reserve(detections.size());
        std::vector<bool> suppressed(detections.size(), false);

        for (std::size_t i = 0; i < detections.size(); ++i)
        {
            if (suppressed[i])
                continue;

            Detection fused = detections[i];
            const float diam_i = compute_ring_diam(detections[i]);
            double w_sum = detections[i].quality;
            std::array<cv::Point2d, kKeypointCount> kp_acc{};
            for (int k = 0; k < kKeypointCount; ++k)
                kp_acc[k] = cv::Point2d(detections[i].keypoints[k].x, detections[i].keypoints[k].y) * w_sum;

            for (std::size_t j = i + 1; j < detections.size(); ++j)
            {
                if (suppressed[j])
                    continue;
                const float diam_j = compute_ring_diam(detections[j]);
                const float adapt_thr = std::max(12.0F, 0.45F * std::max(diam_i, diam_j));
                const cv::Point2f delta = detections[i].center - detections[j].center;
                if (delta.dot(delta) < adapt_thr * adapt_thr)
                {
                    suppressed[j] = true;
                    if (detections[j].class_id == detections[i].class_id &&
                        detections[j].quality >= 0.70F * detections[i].quality)
                    {
                        const double w = detections[j].quality;
                        w_sum += w;
                        for (int k = 0; k < kKeypointCount; ++k)
                        {
                            kp_acc[k].x += w * detections[j].keypoints[k].x;
                            kp_acc[k].y += w * detections[j].keypoints[k].y;
                        }
                    }
                }
            }

            if (w_sum > 0.0)
            {
                for (int k = 0; k < kKeypointCount; ++k)
                {
                    fused.keypoints[k] = cv::Point2f(
                        static_cast<float>(kp_acc[k].x / w_sum),
                        static_cast<float>(kp_acc[k].y / w_sum));
                }
                fused.center = 0.25F * (fused.keypoints[0] + fused.keypoints[1] +
                                        fused.keypoints[3] + fused.keypoints[4]);
            }
            kept.emplace_back(std::move(fused));
        }
        return kept;
    }

    std::vector<Detection> filter_common_r_center(std::vector<Detection> kept) const
    {
        std::vector<float> rx, ry, diams;
        for (const auto &d : kept)
        {
            if (d.confidence >= m_config.confidence_threshold && d.keypoint_confidences[2] >= 0.25F)
            {
                rx.push_back(d.keypoints[2].x);
                ry.push_back(d.keypoints[2].y);
                diams.push_back(compute_ring_diam(d));
            }
        }
        if (rx.size() < 2)
            return kept;

        std::sort(rx.begin(), rx.end());
        std::sort(ry.begin(), ry.end());
        std::sort(diams.begin(), diams.end());
        const cv::Point2f r_med(rx[rx.size() / 2], ry[ry.size() / 2]);
        const float max_dist = 1.5F * std::max(20.0F, diams[diams.size() / 2]);

        std::vector<Detection> out;
        out.reserve(kept.size());
        for (auto &d : kept)
        {
            if (d.keypoint_confidences[2] >= 0.25F &&
                cv::norm(d.keypoints[2] - r_med) > max_dist)
            {
                continue;
            }
            out.emplace_back(std::move(d));
        }
        return out.empty() ? kept : out;
    }

    std::vector<Detection> center_distance_nms(std::vector<Detection> detections) const
    {
        std::sort(
            detections.begin(),
            detections.end(),
            [](const Detection &left, const Detection &right)
            {
                return left.quality > right.quality;
            });

        std::vector<Detection> kept;
        kept.reserve(detections.size());
        std::vector<bool> suppressed(detections.size(), false);
        const float threshold_squared = m_config.nms_distance * m_config.nms_distance;

        for (std::size_t index = 0; index < detections.size(); ++index)
        {
            if (suppressed[index])
                continue;

            kept.emplace_back(detections[index]);
            const cv::Point2f center = detections[index].center;
            for (std::size_t candidate = index + 1; candidate < detections.size(); ++candidate)
            {
                if (suppressed[candidate])
                    continue;
                const cv::Point2f delta = center - detections[candidate].center;
                if (delta.dot(delta) < threshold_squared)
                    suppressed[candidate] = true;
            }
        }
        return kept;
    }

public:
    void record_det_stats(std::size_t raw_count, const std::vector<NNRuneInfo> &kept)
    {
        using Clock = std::chrono::steady_clock;
        const auto now = Clock::now();
        if (m_det_win_start.time_since_epoch().count() == 0)
            m_det_win_start = now;

        const std::size_t n = kept.size();
        ++m_det_frames;
        if (n > 0) ++m_det_hit_frames;
        if (n == 0) ++m_det_hist[0];
        else if (n == 1) ++m_det_hist[1];
        else if (n == 2) ++m_det_hist[2];
        else ++m_det_hist[3];

        m_det_total += n;
        if (raw_count > n) m_det_mode_drop += (raw_count - n);
        m_det_min = std::min(m_det_min, n);
        m_det_max = std::max(m_det_max, n);

        for (const NNRuneInfo &r : kept)
        {
            if (r.class_id == 0) ++m_det_inactive;
            else ++m_det_activated;
            m_det_conf_sum += r.confidence;
            m_det_conf_min = std::min(m_det_conf_min, r.confidence);
            ++m_det_conf_cnt;
        }

        const double win_s = std::chrono::duration<double>(now - m_det_win_start).count();
        if (win_s >= 1.0 && m_det_frames > 0)
        {
            const double hit_rate = 100.0 * static_cast<double>(m_det_hit_frames) /
                                    static_cast<double>(m_det_frames);
            const double avg_dets = static_cast<double>(m_det_total) /
                                    static_cast<double>(m_det_frames);
            const double avg_conf = m_det_conf_cnt > 0
                                        ? (m_det_conf_sum / static_cast<double>(m_det_conf_cnt))
                                        : 0.0;
            const float min_conf = m_det_conf_cnt > 0 ? m_det_conf_min : 0.0F;
            LOG(INFO) << std::fixed << std::setprecision(2)
                      << "[DET] frames=" << m_det_frames
                      << " hit_rate=" << hit_rate << "%"
                      << " avg_dets=" << avg_dets
                      << " min/max=" << m_det_min << "/" << m_det_max
                      << " hist(0/1/2/3+)=" << m_det_hist[0] << "/" << m_det_hist[1]
                      << "/" << m_det_hist[2] << "/" << m_det_hist[3]
                      << " cls(inact/act)=" << m_det_inactive << "/" << m_det_activated
                      << " conf(avg/min)=" << avg_conf << "/" << min_conf
                      << " drop(kpt/geom/color/mode)=" << m_drop_kpt
                      << "/" << m_drop_geom << "/" << m_drop_color << "/" << m_det_mode_drop;

            m_det_win_start = now;
            m_det_frames = 0;
            m_det_hit_frames = 0;
            m_det_hist.fill(0);
            m_det_total = 0;
            m_det_mode_drop = 0;
            m_det_min = std::numeric_limits<std::size_t>::max();
            m_det_max = 0;
            m_det_inactive = 0;
            m_det_activated = 0;
            m_det_conf_sum = 0.0;
            m_det_conf_min = 1.0F;
            m_det_conf_cnt = 0;
            m_drop_kpt = 0;
            m_drop_geom = 0;
            m_drop_color = 0;
        }
    }

private:
    DetectorConfig m_config;
    std::unique_ptr<nvinfer1::IRuntime> m_runtime;
    std::unique_ptr<nvinfer1::ICudaEngine> m_engine;
    std::unique_ptr<nvinfer1::IExecutionContext> m_context;
    std::string m_input_name;
    std::string m_output_name;
    cudaStream_t m_stream = nullptr;
    void *m_device_input = nullptr;
    void *m_device_output = nullptr;
    std::uint8_t *m_device_src = nullptr;
    std::size_t m_device_src_bytes = 0;
    float *m_host_input = nullptr;
    float *m_host_output = nullptr;
    std::size_t m_host_input_count = 0;
    std::size_t m_host_output_count = 0;
    int m_input_width = 0;
    int m_input_height = 0;
    int m_output_channels = 0;
    int m_anchor_count = 0;
    int m_class_count = 0;
    bool m_output_is_nca = true;
    bool m_enhanced = true;
    bool m_use_cuda_preprocess = false;

    std::chrono::steady_clock::time_point m_det_win_start{};
    std::size_t m_det_frames = 0;
    std::size_t m_det_hit_frames = 0;
    std::array<std::size_t, 4> m_det_hist{};
    std::size_t m_det_total = 0;
    std::size_t m_det_mode_drop = 0;
    std::size_t m_det_min = std::numeric_limits<std::size_t>::max();
    std::size_t m_det_max = 0;
    std::size_t m_det_inactive = 0;
    std::size_t m_det_activated = 0;
    double m_det_conf_sum = 0.0;
    float m_det_conf_min = 1.0F;
    std::size_t m_det_conf_cnt = 0;
    std::size_t m_drop_kpt = 0;
    std::size_t m_drop_geom = 0;
    std::size_t m_drop_color = 0;
};

NNDetector::NNDetector()
    : m_impl(std::make_unique<Impl>())
{
    try
    {
        m_impl->initialize();
    }
    catch (const std::exception &error)
    {
        LOG(ERROR) << "[NNDetector] initialization failed: " << error.what();
        throw;
    }
}

NNDetector::~NNDetector() = default;

void NNDetector::process(const app::Context &context)
{
    static auto input = context.get_buffer_subscriber<InputFrame>(this);
    static auto output = context.get_buffer_publisher<InputFrameWithNNResults>(this);

    InputFrameWithNNResults result;
    result.input_frame = input.wait_pop();
    const AimMode mode = result.input_frame.ecs_data.mode;

    if (is_rune_mode(mode))
    {
        try
        {
            const std::vector<Detection> detections = m_impl->infer(
                result.input_frame.img,
                static_cast<int>(result.input_frame.ecs_data.my_color));
            result.nn_rune_infos = m_impl->convert_for_mode(detections, mode);
            m_impl->record_det_stats(detections.size(), result.nn_rune_infos);
            m_impl->visualize(result.input_frame.img, detections, mode);
        }
        catch (const std::exception &error)
        {
            // Keep the pipeline alive and publish the frame without detections. A transient
            // inference error must not starve downstream tracking/fire-control plugins.
            LOG_EVERY_N(ERROR, 100) << "[NNDetector] inference failed: " << error.what();
        }
    }

    output.push(std::move(result));
}

REGISTER_PLUGIN("NNDetector", NNDetector)
