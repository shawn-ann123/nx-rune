#include "RealCameraManager.hpp"

#include <algorithm>
#include <iomanip>
#include <stdexcept>
#include <thread>

#include <glog/logging.h>
#include <opencv2/imgproc.hpp>
#include "class_loader.hpp"
#include "control_plane.hpp"
#include "json.hpp"
#include "time/time.hpp"

namespace app_plugin
{
void RealCameraManager::load_config()
{
    J_CAMERA.updateJson();
    if (!J_CAMERA.config_.isOpened()) throw std::runtime_error("failed to open config/camera.json");
    const cv::FileNode camera = J_CAMERA.config_["camera"];
    if (camera.empty() || !camera.isMap())
        throw std::runtime_error("camera.json must contain a camera object");
    if (!camera["device"].empty()) camera["device"] >> m_device;
    if (!camera["device_index"].empty()) camera["device_index"] >> m_device_index;
    if (!camera["pipeline"].empty()) camera["pipeline"] >> m_pipeline;
    if (!camera["backend"].empty()) camera["backend"] >> m_backend;
    if (!camera["fourcc"].empty()) camera["fourcc"] >> m_fourcc;
    if (!camera["width"].empty()) camera["width"] >> m_width;
    if (!camera["height"].empty()) camera["height"] >> m_height;
    if (!camera["fps"].empty()) camera["fps"] >> m_fps;
    if (!camera["buffer_size"].empty()) camera["buffer_size"] >> m_buffer_size;
    if (!camera["exposure"].empty()) camera["exposure"] >> m_exposure;
    if (!camera["gain"].empty()) camera["gain"] >> m_gain;
    if (!camera["auto_exposure"].empty()) camera["auto_exposure"] >> m_auto_exposure;
    if (!camera["flip_180"].empty()) camera["flip_180"] >> m_flip_180;
    if (!camera["capture_timeout_ms"].empty())
        m_capture_timeout = std::chrono::milliseconds(
            std::max(1, static_cast<int>(camera["capture_timeout_ms"])));
    if (!camera["reconnect_delay_ms"].empty())
        m_reconnect_delay = std::chrono::milliseconds(
            std::max(1, static_cast<int>(camera["reconnect_delay_ms"])));
    if (m_width <= 0 || m_height <= 0 || m_fps <= 0)
        throw std::runtime_error("camera width, height and fps must be positive");
    if (m_fourcc.size() != 4) throw std::runtime_error("camera fourcc must contain four characters");
    m_config_loaded = true;
}

void RealCameraManager::initialize_endpoints(const app::Context &context)
{
    if (!m_ecs_input) m_ecs_input.emplace(context.get_channel_subscriber<ECSData>(this, {}, true));
    if (!m_output) m_output.emplace(context.get_buffer_publisher<InputFrame>(this));
}

bool RealCameraManager::open_camera()
{
    if (m_backend == "hikrobot")
    {
        if (m_hikrobot_camera.is_open()) return true;
        return m_hikrobot_camera.open(
            m_device_index, m_width, m_height, m_fps, m_exposure, m_gain, m_flip_180);
    }
    const int backend = m_backend == "gstreamer" ? cv::CAP_GSTREAMER
                      : m_backend == "any" ? cv::CAP_ANY : cv::CAP_V4L2;
    const std::string source = !m_pipeline.empty() ? m_pipeline
                             : !m_device.empty() ? m_device
                             : std::to_string(m_device_index);
    const bool opened = !m_pipeline.empty() || !m_device.empty()
        ? m_capture.open(source, backend)
        : m_capture.open(m_device_index, backend);
    if (!opened)
    {
        LOG_EVERY_N(ERROR, 10) << "[CameraManager] cannot open " << source;
        return false;
    }
    if (m_pipeline.empty())
    {
        m_capture.set(cv::CAP_PROP_FOURCC,
            cv::VideoWriter::fourcc(m_fourcc[0], m_fourcc[1], m_fourcc[2], m_fourcc[3]));
        m_capture.set(cv::CAP_PROP_FRAME_WIDTH, m_width);
        m_capture.set(cv::CAP_PROP_FRAME_HEIGHT, m_height);
        m_capture.set(cv::CAP_PROP_FPS, m_fps);
        m_capture.set(cv::CAP_PROP_BUFFERSIZE, m_buffer_size);
        if (m_auto_exposure >= 0.0) m_capture.set(cv::CAP_PROP_AUTO_EXPOSURE, m_auto_exposure);
        if (m_exposure >= 0.0) m_capture.set(cv::CAP_PROP_EXPOSURE, m_exposure);
        if (m_gain >= 0.0) m_capture.set(cv::CAP_PROP_GAIN, m_gain);
    }
    LOG(INFO) << "[CameraManager] opened " << source << " at "
              << m_capture.get(cv::CAP_PROP_FRAME_WIDTH) << 'x'
              << m_capture.get(cv::CAP_PROP_FRAME_HEIGHT) << " @ "
              << m_capture.get(cv::CAP_PROP_FPS) << " fps";
    return true;
}

bool RealCameraManager::capture(cv::Mat &image, timetool::Timestamp &timestamp)
{
    if (m_backend == "hikrobot")
    {
        if (!m_hikrobot_camera.is_open() && !open_camera()) return false;
        if (!m_hikrobot_camera.read(image, timestamp, m_capture_timeout))
        {
            LOG_EVERY_N(ERROR, 10) << "[CameraManager] HikRobot frame timeout; reconnecting";
            m_hikrobot_camera.close();
            return false;
        }
        if (m_flip_180 && !m_hikrobot_camera.hw_flip_enabled()) cv::flip(image, image, -1);
        return true;
    }
    if (!m_capture.isOpened() && !open_camera()) return false;
    if (!m_capture.grab())
    {
        LOG_EVERY_N(ERROR, 10) << "[CameraManager] frame grab failed; reconnecting";
        m_capture.release();
        return false;
    }
    timestamp = timetool::now();
    if (!m_capture.retrieve(image) || image.empty())
    {
        LOG_EVERY_N(ERROR, 10) << "[CameraManager] frame retrieve failed; reconnecting";
        m_capture.release();
        return false;
    }
    if (m_flip_180) cv::flip(image, image, -1);
    if (image.cols != m_width || image.rows != m_height)
    {
        LOG_EVERY_N(WARNING, 120) << "[CameraManager] actual frame size " << image.cols << 'x'
                                  << image.rows << " differs from configured "
                                  << m_width << 'x' << m_height;
    }
    return true;
}

void RealCameraManager::process(const app::Context &context)
{
    using Clock = std::chrono::steady_clock;
    static auto win_start = Clock::now();
    static auto prev_iter_end = Clock::time_point{};
    static double sum_read = 0.0, sum_flip = 0.0, sum_wait_ecs = 0.0, sum_total = 0.0, sum_gap = 0.0;
    static double max_read = 0.0, max_flip = 0.0, max_wait_ecs = 0.0, max_total = 0.0, max_gap = 0.0;
    static int count = 0;

    const auto t0 = Clock::now();
    if (prev_iter_end.time_since_epoch().count() != 0)
    {
        const double gap_ms = std::chrono::duration<double, std::milli>(t0 - prev_iter_end).count();
        sum_gap += gap_ms;
        max_gap = std::max(max_gap, gap_ms);
    }

    if (!m_config_loaded) load_config();
    initialize_endpoints(context);
    cv::Mat image;
    timetool::Timestamp timestamp;
    bool got_frame = false;
    double read_ms = 0.0;
    double flip_ms = 0.0;
    if (m_backend == "hikrobot")
    {
        if (!m_hikrobot_camera.is_open() && !open_camera())
        {
            std::this_thread::sleep_for(m_reconnect_delay);
            return;
        }
        const auto tr0 = Clock::now();
        got_frame = m_hikrobot_camera.read(image, timestamp, m_capture_timeout);
        const auto tr1 = Clock::now();
        read_ms = std::chrono::duration<double, std::milli>(tr1 - tr0).count();
        if (!got_frame)
        {
            LOG_EVERY_N(ERROR, 10) << "[CameraManager] HikRobot frame timeout; reconnecting";
            m_hikrobot_camera.close();
            std::this_thread::sleep_for(m_reconnect_delay);
            return;
        }
        if (m_flip_180 && !m_hikrobot_camera.hw_flip_enabled())
        {
            cv::flip(image, image, -1);
            flip_ms = std::chrono::duration<double, std::milli>(Clock::now() - tr1).count();
        }
    }
    else
    {
        const auto tr0 = Clock::now();
        got_frame = capture(image, timestamp);
        read_ms = std::chrono::duration<double, std::milli>(Clock::now() - tr0).count();
        if (!got_frame)
        {
            std::this_thread::sleep_for(m_reconnect_delay);
            return;
        }
    }

    const auto metric_now = Clock::now();
    if (m_last_metric_frame.time_since_epoch().count() != 0)
    {
        const double seconds = std::chrono::duration<double>(metric_now - m_last_metric_frame).count();
        if (seconds > 0.0)
        {
            const double instantaneous = 1.0 / seconds;
            m_smoothed_fps = m_smoothed_fps <= 0.0 ? instantaneous
                : 0.9 * m_smoothed_fps + 0.1 * instantaneous;
        }
    }
    m_last_metric_frame = metric_now;
    const double latency_ms = std::max(0.0, timetool::minus_ms(timetool::now(), timestamp));
    ControlPlane::instance().publish_camera(m_smoothed_fps, latency_ms, image.cols, image.rows);

    const auto te0 = Clock::now();
    const std::shared_ptr<const ECSData> ecs = m_ecs_input->wait_next();
    const auto te1 = Clock::now();
    const double wait_ecs_ms = std::chrono::duration<double, std::milli>(te1 - te0).count();

    InputFrame frame{*ecs, timestamp, std::move(image)};
    m_output->push(std::move(frame));
    const auto t_end = Clock::now();
    const double total_ms = std::chrono::duration<double, std::milli>(t_end - t0).count();
    prev_iter_end = t_end;

    sum_read += read_ms; max_read = std::max(max_read, read_ms);
    sum_flip += flip_ms; max_flip = std::max(max_flip, flip_ms);
    sum_wait_ecs += wait_ecs_ms; max_wait_ecs = std::max(max_wait_ecs, wait_ecs_ms);
    sum_total += total_ms; max_total = std::max(max_total, total_ms);
    ++count;

    const double win_s = std::chrono::duration<double>(t_end - win_start).count();
    if (win_s >= 1.0 && count > 0)
    {
        LOG(INFO) << std::fixed << std::setprecision(2)
                  << "[PROF][CamMgr] loop_fps=" << (static_cast<double>(count) / win_s)
                  << " smoothed_fps=" << m_smoothed_fps
                  << " read=" << (sum_read / count) << "/" << max_read << "ms"
                  << " flip=" << (sum_flip / count) << "/" << max_flip << "ms"
                  << " wait_ecs=" << (sum_wait_ecs / count) << "/" << max_wait_ecs << "ms"
                  << " total=" << (sum_total / count) << "/" << max_total << "ms"
                  << " downstream_gap=" << (sum_gap / count) << "/" << max_gap << "ms";
        win_start = t_end;
        sum_read = sum_flip = sum_wait_ecs = sum_total = sum_gap = 0.0;
        max_read = max_flip = max_wait_ecs = max_total = max_gap = 0.0;
        count = 0;
    }
}
} // namespace app_plugin

REGISTER_PLUGIN("CameraManager", app_plugin::RealCameraManager)
