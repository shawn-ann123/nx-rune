#pragma once

#include <chrono>
#include <cstdint>
#include <mutex>
#include <string>
#include <string_view>

class ControlPlane
{
public:
    struct HttpResponse
    {
        int status = 200;
        std::string content_type = "application/json; charset=utf-8";
        std::string body;
    };

    static ControlPlane &instance();

    ControlPlane(const ControlPlane &) = delete;
    ControlPlane &operator=(const ControlPlane &) = delete;

    void initialize();
    HttpResponse handle_http(std::string_view method,
                             std::string_view path,
                             std::string_view body,
                             std::string_view session,
                             bool private_client);

    [[nodiscard]] bool automatic_fire_armed();
    [[nodiscard]] bool gimbal_control_enabled() const;
    [[nodiscard]] bool restart_pending() const;

    void publish_camera(double fps, double latency_ms, int width, int height);
    void publish_detection_overlay(std::string json_array, double confidence);
    void publish_pnp_centers(std::string json_array);
    void publish_ecs(int mode, bool can_fresh, bool fire_permit,
                     double yaw, double pitch);
    void publish_fire(bool found, bool algorithm_request, bool final_request,
                      double target_yaw, double target_pitch,
                      bool has_current_point = false,
                      double current_x = 0.0, double current_y = 0.0,
                      bool has_predicted_point = false,
                      double predicted_x = 0.0, double predicted_y = 0.0,
                      int aim_target_mode = 0,
                      int ballistic_status = 0,
                      int fire_block_reason = 1,
                      double cooldown_remaining_s = 0.0,
                      double target_data_age_s = 0.0,
                      bool has_rune_center_point = false,
                      double rune_center_x = 0.0, double rune_center_y = 0.0);

    [[nodiscard]] std::string telemetry_json(std::uint64_t frame_id);

private:
    ControlPlane() = default;
    ~ControlPlane() = default;

    bool lease_valid_locked(std::chrono::steady_clock::time_point now) const;
    bool owns_control_locked(std::string_view session,
                             std::chrono::steady_clock::time_point now) const;
    void expire_safety_locked(std::chrono::steady_clock::time_point now);
    void schedule_restart_locked();

    mutable std::mutex m_mutex;
    bool m_initialized = false;
    std::string m_config_dir;
    std::string m_controller_session;
    std::chrono::steady_clock::time_point m_lease_deadline{};
    std::chrono::steady_clock::time_point m_arm_prepare_time{};
    bool m_arm_prepare_active = false;
    bool m_armed = false;
    bool m_gimbal_control_enabled = true;
    bool m_restart_required = false;
    bool m_restart_pending = false;

    std::chrono::steady_clock::time_point m_started_at = std::chrono::steady_clock::now();
    double m_camera_fps = 0.0;
    double m_latency_ms = 0.0;
    int m_image_width = 1280;
    int m_image_height = 1024;
    int m_mode = 1;
    bool m_can_fresh = false;
    bool m_fire_permit = false;
    bool m_found = false;
    bool m_algorithm_fire_request = false;
    bool m_final_fire_request = false;
    double m_current_yaw = 0.0;
    double m_current_pitch = 0.0;
    double m_target_yaw = 0.0;
    double m_target_pitch = 0.0;
    double m_detection_confidence = 0.0;
    std::string m_detection_overlay = "[]";
    std::string m_pnp_centers = "[]";
    bool m_has_current_point = false;
    bool m_has_rune_center_point = false;
    bool m_has_predicted_point = false;
    int m_aim_target_mode = 0;
    double m_current_point_x = 0.0;
    double m_current_point_y = 0.0;
    double m_rune_center_point_x = 0.0;
    double m_rune_center_point_y = 0.0;
    double m_predicted_point_x = 0.0;
    double m_predicted_point_y = 0.0;
    int m_ballistic_status = 0;
    int m_fire_block_reason = 1;
    double m_cooldown_remaining_s = 0.0;
    double m_target_data_age_s = 0.0;
};
