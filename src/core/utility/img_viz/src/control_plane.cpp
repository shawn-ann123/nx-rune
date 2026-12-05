#include "control_plane.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <variant>
#include <vector>

#include <fcntl.h>
#include <opencv2/core.hpp>
#include <sys/stat.h>
#include <unistd.h>

namespace
{
using Clock = std::chrono::steady_clock;
namespace fs = std::filesystem;

constexpr auto kLeaseDuration = std::chrono::seconds(3);
constexpr auto kArmHoldDuration = std::chrono::seconds(2);
constexpr std::array<const char *, 4> kManagedFiles{
    "power_rune.json", "can.json", "track.json", "camera.json"};

std::string json_escape(std::string_view value)
{
    std::ostringstream out;
    static constexpr char hex[] = "0123456789abcdef";
    for (const unsigned char ch : value)
    {
        switch (ch)
        {
        case '\\': out << "\\\\"; break;
        case '"': out << "\\\""; break;
        case '\n': out << "\\n"; break;
        case '\r': out << "\\r"; break;
        case '\t': out << "\\t"; break;
        default:
            if (ch < 0x20) out << "\\u00" << hex[ch >> 4] << hex[ch & 0x0f];
            else out << static_cast<char>(ch);
        }
    }
    return out.str();
}

const char *ballistic_status_name(int status)
{
    switch (status)
    {
    case 1: return "solved";
    case 2: return "failed";
    default: return "not_run";
    }
}

const char *fire_block_reason_name(int reason)
{
    switch (reason)
    {
    case 0: return "none";
    case 1: return "no_target";
    case 2: return "mode_mismatch";
    case 3: return "critical_timeout";
    case 4: return "target_data_stale";
    case 5: return "target_data_expired";
    case 6: return "ballistic_failed";
    case 7: return "initial_cooldown";
    case 8: return "request_window_cooldown";
    case 9: return "not_rune_mode";
    default: return "unknown";
    }
}

std::string read_text(const fs::path &path)
{
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("cannot read " + path.string());
    return {std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
}

void fsync_path(const fs::path &path)
{
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd >= 0)
    {
        ::fsync(fd);
        ::close(fd);
    }
}

void write_text_synced(const fs::path &path, const std::string &text)
{
    const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (fd < 0) throw std::runtime_error("cannot write " + path.string());
    std::size_t cursor = 0;
    while (cursor < text.size())
    {
        const ssize_t written = ::write(fd, text.data() + cursor, text.size() - cursor);
        if (written <= 0)
        {
            ::close(fd);
            throw std::runtime_error("write failed for " + path.string());
        }
        cursor += static_cast<std::size_t>(written);
    }
    if (::fsync(fd) != 0)
    {
        ::close(fd);
        throw std::runtime_error("fsync failed for " + path.string());
    }
    ::close(fd);
}

std::uint64_t fnv1a(std::string_view value, std::uint64_t hash = 1469598103934665603ULL)
{
    for (const unsigned char ch : value)
    {
        hash ^= ch;
        hash *= 1099511628211ULL;
    }
    return hash;
}

std::string revision_for(const fs::path &config_dir)
{
    std::uint64_t hash = 1469598103934665603ULL;
    for (const char *file : kManagedFiles)
    {
        hash = fnv1a(file, hash);
        hash = fnv1a(read_text(config_dir / file), hash);
    }
    std::ostringstream out;
    out << std::hex << std::setw(16) << std::setfill('0') << hash;
    return out.str();
}

struct JsonValue
{
    using Array = std::vector<JsonValue>;
    using Object = std::map<std::string, JsonValue>;
    std::variant<std::nullptr_t, std::int64_t, double, std::string, Array, Object> value{nullptr};
};

JsonValue from_node(const cv::FileNode &node)
{
    JsonValue result;
    if (node.isMap())
    {
        JsonValue::Object object;
        for (auto it = node.begin(); it != node.end(); ++it)
        {
            const cv::FileNode child = *it;
            object.emplace(child.name(), from_node(child));
        }
        result.value = std::move(object);
    }
    else if (node.isSeq())
    {
        JsonValue::Array array;
        for (auto it = node.begin(); it != node.end(); ++it) array.emplace_back(from_node(*it));
        result.value = std::move(array);
    }
    else if (node.isInt()) result.value = static_cast<std::int64_t>(static_cast<int>(node));
    else if (node.isReal()) result.value = static_cast<double>(node);
    else if (node.isString()) result.value = static_cast<std::string>(node);
    return result;
}

JsonValue parse_file(const fs::path &path)
{
    cv::FileStorage storage(path.string(), cv::FileStorage::READ);
    if (!storage.isOpened()) throw std::runtime_error("invalid JSON: " + path.string());
    JsonValue root;
    JsonValue::Object object;
    const cv::FileNode top = storage.root();
    for (auto it = top.begin(); it != top.end(); ++it)
    {
        const cv::FileNode child = *it;
        object.emplace(child.name(), from_node(child));
    }
    root.value = std::move(object);
    return root;
}

void serialize_json(std::ostream &out, const JsonValue &node, int indent = 0)
{
    const auto pad = [&out](int count) { for (int i = 0; i < count; ++i) out.put(' '); };
    if (std::holds_alternative<std::nullptr_t>(node.value)) out << "null";
    else if (const auto *number = std::get_if<std::int64_t>(&node.value)) out << *number;
    else if (const auto *number = std::get_if<double>(&node.value))
    {
        out << std::setprecision(15) << *number;
    }
    else if (const auto *text = std::get_if<std::string>(&node.value))
        out << '"' << json_escape(*text) << '"';
    else if (const auto *array = std::get_if<JsonValue::Array>(&node.value))
    {
        out << '[';
        for (std::size_t i = 0; i < array->size(); ++i)
        {
            if (i) out << ", ";
            serialize_json(out, (*array)[i], indent);
        }
        out << ']';
    }
    else
    {
        const auto &object = std::get<JsonValue::Object>(node.value);
        out << "{\n";
        std::size_t index = 0;
        for (const auto &[key, value] : object)
        {
            pad(indent + 2);
            out << '"' << json_escape(key) << "\": ";
            serialize_json(out, value, indent + 2);
            if (++index != object.size()) out << ',';
            out << '\n';
        }
        pad(indent);
        out << '}';
    }
}

std::string serialize_json(const JsonValue &value)
{
    std::ostringstream out;
    serialize_json(out, value);
    out << '\n';
    return out.str();
}

JsonValue *find_path(JsonValue &root, const std::vector<std::string> &path)
{
    JsonValue *cursor = &root;
    for (const auto &part : path)
    {
        auto *object = std::get_if<JsonValue::Object>(&cursor->value);
        if (!object) return nullptr;
        const auto it = object->find(part);
        if (it == object->end()) return nullptr;
        cursor = &it->second;
    }
    return cursor;
}

double number_value(const JsonValue &value)
{
    if (const auto *integer = std::get_if<std::int64_t>(&value.value)) return *integer;
    if (const auto *real = std::get_if<double>(&value.value)) return *real;
    throw std::runtime_error("configuration value is not numeric");
}

struct Field
{
    const char *id;
    const char *file;
    std::vector<std::string> path;
    const char *tab;
    const char *group;
    const char *label;
    const char *unit;
    const char *kind;
    double display_scale;
    double soft_min;
    double soft_max;
    double hard_min;
    double hard_max;
    double step;
    bool advanced;
    bool high_risk;
    bool read_only;
};

const std::vector<Field> &fields()
{
    static const std::vector<Field> value{
        {"ballistic.speed", "power_rune.json", {"rune_ballistic_model","bullet_flying_speed"}, "ballistic", "常用弹道", "弹速", "m/s", "knob", 1, 15,30,1,60,0.1,false,false,false},
        {"ballistic.drag", "power_rune.json", {"rune_ballistic_model","drag_coefficient"}, "ballistic", "常用弹道", "阻力系数", "", "knob", 1, 0,1,0,5,0.01,false,false,false},
        {"ballistic.delay_ms", "power_rune.json", {"rune_ballistic_model","delay_time"}, "ballistic", "常用弹道", "响应延迟", "ms", "knob", 1000,0,200,0,1000,1,false,false,false},
        {"ballistic.barrel_mm", "power_rune.json", {"rune_ballistic_model","gune_length"}, "ballistic", "常用弹道", "枪管长度", "mm", "knob", 1000,0,300,0,1000,0.1,false,false,false},
        {"ballistic.target_mode", "power_rune.json", {"rune_ballistic_model","aim_target_mode"}, "ballistic", "弹道调试模式", "瞄准目标", "", "target_mode", 1,0,1,0,1,1,false,true,false},
        {"ballistic.barrel_x_mm", "power_rune.json", {"rune_ballistic_model","barrel_offset_x"}, "ballistic", "枪管几何", "枪管 X 偏置", "mm", "number", 1000,-200,200,-1000,1000,0.1,false,true,false},
        {"ballistic.barrel_y_mm", "power_rune.json", {"rune_ballistic_model","barrel_offset_y"}, "ballistic", "枪管几何", "枪管 Y 偏置", "mm", "number", 1000,-200,200,-1000,1000,0.1,false,true,false},
        {"ballistic.barrel_z_mm", "power_rune.json", {"rune_ballistic_model","barrel_offset_z"}, "ballistic", "枪管几何", "枪管 Z 偏置", "mm", "number", 1000,-200,200,-1000,1000,0.1,false,true,false},
        {"ballistic.magnus", "power_rune.json", {"rune_ballistic_model","magnus_acceleration"}, "ballistic", "常用弹道", "Magnus", "", "knob", 1,-0.05,0.05,-1,1,0.001,false,false,false},
        {"ballistic.radius", "power_rune.json", {"rune_ballistic_model","radius"}, "ballistic", "常用弹道", "符半径", "m", "knob", 1,0.5,0.9,0.1,2,0.001,false,false,false},
        {"ballistic.air_density", "power_rune.json", {"rune_ballistic_model","air_density"}, "ballistic", "高级弹道", "空气密度", "kg/m³", "number", 1,0.65,1.95,0.1,5,0.01,true,false,false},
        {"ballistic.area_mm2", "power_rune.json", {"rune_ballistic_model","reference_area"}, "ballistic", "高级弹道", "参考面积", "mm²", "number", 1000000,113.5,340.5,1,2000,0.1,true,false,false},
        {"ballistic.mass_g", "power_rune.json", {"rune_ballistic_model","small_bullet_mass"}, "ballistic", "高级弹道", "弹丸质量", "g", "number", 1000,1.6,4.8,0.1,100,0.01,true,false,false},
        {"ballistic.gravity", "power_rune.json", {"rune_ballistic_model","grivaty"}, "ballistic", "高级弹道", "重力", "m/s²", "number", 1,4.9,14.7,1,20,0.001,true,false,false},
        {"ballistic.max_time_ms", "power_rune.json", {"rune_ballistic_model","flying_time_max"}, "ballistic", "高级弹道", "最大飞行时间", "ms", "number", 1000,500,1500,1,5000,1,true,false,false},
        {"ballistic.max_pitch_deg", "power_rune.json", {"rune_ballistic_model","gimbal_pitch_max"}, "ballistic", "高级弹道", "最大 Pitch", "°", "number", 57.29577951308232,21.5,64.5,0,90,0.1,true,true,false},
        {"angle.algorithm_yaw", "power_rune.json", {"offset","yaw"}, "angles", "算法偏置", "Yaw", "°", "knob", 1,-5,5,-45,45,0.01,false,false,false},
        {"angle.algorithm_pitch", "power_rune.json", {"offset","pitch"}, "angles", "算法偏置", "Pitch", "°", "knob", 1,-5,5,-45,45,0.01,false,false,false},
        {"angle.output_yaw", "can.json", {"send","yaw_offset_deg"}, "angles", "电控输出", "Yaw 零偏", "°", "number", 1,-5,5,-45,45,0.01,false,true,false},
        {"angle.output_pitch", "can.json", {"send","pitch_offset_deg"}, "angles", "电控输出", "Pitch 零偏", "°", "number", 1,-5,5,-45,45,0.01,false,true,false},
        {"angle.yaw_scale", "can.json", {"send","yaw_scale"}, "angles", "电控输出", "Yaw 方向", "", "direction", 1,-1,1,-1,1,2,false,true,false},
        {"angle.pitch_scale", "can.json", {"send","pitch_scale"}, "angles", "电控输出", "Pitch 方向", "", "direction", 1,-1,1,-1,1,2,false,true,false},
        {"angle.yaw_min", "can.json", {"send","yaw_min_deg"}, "angles", "机械限位", "Yaw 最小", "°", "number", 1,-180,0,-180,180,0.1,false,true,false},
        {"angle.yaw_max", "can.json", {"send","yaw_max_deg"}, "angles", "机械限位", "Yaw 最大", "°", "number", 1,0,180,-180,180,0.1,false,true,false},
        {"angle.pitch_min", "can.json", {"send","pitch_min_deg"}, "angles", "机械限位", "Pitch 最小", "°", "number", 1,-45,0,-90,90,0.1,false,true,false},
        {"angle.pitch_max", "can.json", {"send","pitch_max_deg"}, "angles", "机械限位", "Pitch 最大", "°", "number", 1,0,45,-90,90,0.1,false,true,false},
        {"mount.x_angle", "track.json", {"G_R_G_true","X_rotation_angle"}, "angles", "安装标定", "X 安装角", "°", "number", 1,-15,15,-180,180,0.01,false,true,false},
        {"mount.y_angle", "track.json", {"G_R_G_true","Y_rotation_angle"}, "angles", "安装标定", "Y 安装角", "°", "number", 1,-15,15,-180,180,0.01,false,true,false},
        {"mount.x_mm", "track.json", {"transform","x_offset"}, "angles", "安装标定", "X 位移", "mm", "number", 1,-200,200,-2000,2000,0.1,false,true,false},
        {"mount.y_mm", "track.json", {"transform","y_offset"}, "angles", "安装标定", "Y 位移", "mm", "number", 1,-200,200,-2000,2000,0.1,false,true,false},
        {"mount.z_mm", "track.json", {"transform","z_offset"}, "angles", "安装标定", "Z 位移", "mm", "number", 1,-200,200,-2000,2000,0.1,false,true,false},
        {"extrinsic_bias.x_mm", "track.json", {"extrinsic_bias","x_offset"}, "angles", "外参误差补偿", "X 平移补偿", "mm", "number", 1,-50,50,-500,500,0.1,false,true,false},
        {"extrinsic_bias.y_mm", "track.json", {"extrinsic_bias","y_offset"}, "angles", "外参误差补偿", "Y 平移补偿", "mm", "number", 1,-50,50,-500,500,0.1,false,true,false},
        {"extrinsic_bias.z_mm", "track.json", {"extrinsic_bias","z_offset"}, "angles", "外参误差补偿", "Z 平移补偿", "mm", "number", 1,-50,50,-500,500,0.1,false,true,false},
        {"extrinsic_bias.roll", "track.json", {"extrinsic_bias","roll_deg"}, "angles", "外参误差补偿", "Roll 旋转补偿", "°", "number", 1,-5,5,-45,45,0.01,false,true,false},
        {"extrinsic_bias.pitch", "track.json", {"extrinsic_bias","pitch_deg"}, "angles", "外参误差补偿", "Pitch 旋转补偿", "°", "number", 1,-5,5,-45,45,0.01,false,true,false},
        {"extrinsic_bias.yaw", "track.json", {"extrinsic_bias","yaw_deg"}, "angles", "外参误差补偿", "Yaw 旋转补偿", "°", "number", 1,-5,5,-45,45,0.01,false,true,false},
        {"small.fire_cooldown_init_ms", "power_rune.json", {"small_rune_decision_module","fire_cooldown_time_init"}, "fire", "小符开火时序", "目标初始冷却", "ms", "number", 1000,0,1000,0,5000,10,false,true,false},
        {"small.fire_reacquire_ms", "power_rune.json", {"small_rune_decision_module","fire_cooldown_time_reacquire"}, "fire", "小符开火时序", "重捕稳定冷却", "ms", "number", 1000,0,1500,0,5000,10,false,true,false},
        {"small.fire_window_ms", "power_rune.json", {"small_rune_decision_module","fire_remaining_time_threshold"}, "fire", "小符开火时序", "单次请求窗口", "ms", "number", 1000,1,200,1,1000,1,false,true,false},
        {"small.fire_cooldown_ms", "power_rune.json", {"small_rune_decision_module","fire_cooldown_time"}, "fire", "小符开火时序", "循环冷却", "ms", "number", 1000,0,2000,0,10000,10,false,true,false},
        {"small.critical_timeout_s", "power_rune.json", {"small_rune_decision_module","critical_timeout"}, "fire", "小符数据有效期", "严重超时", "s", "number", 1,0.1,10,0.01,60,0.1,false,true,false},
        {"small.max_life_s", "power_rune.json", {"small_rune_decision_module","max_life_time"}, "fire", "小符数据有效期", "追踪最大寿命", "s", "number", 1,0.1,15,0.01,120,0.1,false,true,false},
        {"big.fire_cooldown_init_ms", "power_rune.json", {"big_rune_decision_module","fire_cooldown_time_init"}, "fire", "大符开火时序", "目标初始冷却", "ms", "number", 1000,0,1000,0,5000,10,false,true,false},
        {"big.fire_reacquire_ms", "power_rune.json", {"big_rune_decision_module","fire_cooldown_time_reacquire"}, "fire", "大符开火时序", "重捕稳定冷却", "ms", "number", 1000,0,1500,0,5000,10,false,true,false},
        {"big.fire_window_ms", "power_rune.json", {"big_rune_decision_module","fire_remaining_time_threshold"}, "fire", "大符开火时序", "单次请求窗口", "ms", "number", 1000,1,200,1,1000,1,false,true,false},
        {"big.fire_cooldown_ms", "power_rune.json", {"big_rune_decision_module","fire_cooldown_time"}, "fire", "大符开火时序", "循环冷却", "ms", "number", 1000,0,2000,0,10000,10,false,true,false},
        {"big.critical_timeout_s", "power_rune.json", {"big_rune_decision_module","critical_timeout"}, "fire", "大符数据有效期", "严重超时", "s", "number", 1,0.1,10,0.01,60,0.1,false,true,false},
        {"big.max_life_s", "power_rune.json", {"big_rune_decision_module","max_life_time"}, "fire", "大符数据有效期", "追踪最大寿命", "s", "number", 1,0.1,30,0.01,120,0.1,false,true,false},
        {"camera.exposure", "camera.json", {"camera","exposure"}, "camera", "相机", "曝光时间", "ms", "knob", 1,0.1,10,0.01,100,0.1,false,false,false},
        {"camera.gain", "camera.json", {"camera","gain"}, "camera", "相机", "增益", "dB", "knob", 1,0,24,0,48,0.1,false,false,false},
        {"camera.flip", "camera.json", {"camera","flip_180"}, "camera", "相机", "180° 翻转", "", "readonly", 1,1,1,1,1,1,false,false,true},
        {"mode.rune", "can.json", {"can","rune_mode"}, "camera", "工作模式", "运行模式", "", "mode", 1,2,3,2,3,1,false,false,false}
    };
    return value;
}

const Field *field_by_id(std::string_view id)
{
    const auto &all = fields();
    const auto it = std::find_if(all.begin(), all.end(), [id](const Field &f) { return f.id == id; });
    return it == all.end() ? nullptr : &*it;
}

std::string status_text(int code)
{
    switch (code)
    {
    case 200: return "OK";
    case 201: return "Created";
    case 202: return "Accepted";
    case 400: return "Bad Request";
    case 403: return "Forbidden";
    case 404: return "Not Found";
    case 409: return "Conflict";
    case 422: return "Unprocessable Entity";
    default: return "Internal Server Error";
    }
}

ControlPlane::HttpResponse json_error(int status, std::string_view message)
{
    return {status, "application/json; charset=utf-8",
            "{\"ok\":false,\"error\":\"" + json_escape(message) + "\"}"};
}

std::string utc_stamp()
{
    const auto now = std::chrono::system_clock::now();
    const std::time_t time = std::chrono::system_clock::to_time_t(now);
    std::tm tm{};
    gmtime_r(&time, &tm);
    std::ostringstream out;
    out << std::put_time(&tm, "%Y%m%dT%H%M%SZ");
    return out.str();
}

void copy_managed_files(const fs::path &from, const fs::path &to)
{
    fs::create_directories(to);
    for (const char *file : kManagedFiles)
        fs::copy_file(from / file, to / file, fs::copy_options::overwrite_existing);
}

void prune_history(const fs::path &history)
{
    std::vector<fs::directory_entry> entries;
    if (!fs::is_directory(history)) return;
    for (const auto &entry : fs::directory_iterator(history))
        if (entry.is_directory()) entries.emplace_back(entry);
    std::sort(entries.begin(), entries.end(), [](const auto &a, const auto &b) {
        return a.path().filename().string() > b.path().filename().string();
    });
    for (std::size_t i = 10; i < entries.size(); ++i) fs::remove_all(entries[i]);
}

std::string config_payload(const fs::path &config_dir, bool restart_required)
{
    std::map<std::string, JsonValue> documents;
    for (const char *file : kManagedFiles) documents.emplace(file, parse_file(config_dir / file));
    std::ostringstream out;
    out << "{\"ok\":true,\"revision\":\"" << revision_for(config_dir)
        << "\",\"restart_required\":" << (restart_required ? "true" : "false")
        << ",\"fields\":[";
    for (std::size_t i = 0; i < fields().size(); ++i)
    {
        const Field &field = fields()[i];
        JsonValue *node = find_path(documents.at(field.file), field.path);
        if (!node) throw std::runtime_error(std::string("missing field ") + field.id);
        const double value = number_value(*node) * field.display_scale;
        if (i) out << ',';
        out << "{\"id\":\"" << field.id << "\",\"tab\":\"" << field.tab
            << "\",\"group\":\"" << json_escape(field.group)
            << "\",\"label\":\"" << json_escape(field.label)
            << "\",\"unit\":\"" << json_escape(field.unit)
            << "\",\"kind\":\"" << field.kind
            << "\",\"value\":" << std::setprecision(12) << value
            << ",\"soft_min\":" << field.soft_min << ",\"soft_max\":" << field.soft_max
            << ",\"hard_min\":" << field.hard_min << ",\"hard_max\":" << field.hard_max
            << ",\"step\":" << field.step
            << ",\"advanced\":" << (field.advanced ? "true" : "false")
            << ",\"high_risk\":" << (field.high_risk ? "true" : "false")
            << ",\"read_only\":" << (field.read_only ? "true" : "false")
            << ",\"restart_required\":" << (field.read_only ? "false" : "true") << '}';
    }
    out << "]}";
    return out.str();
}

std::map<std::string, double> parse_changes(std::string_view body,
                                            std::string &base_revision,
                                            bool &advanced_confirmed)
{
    cv::FileStorage storage(std::string(body), cv::FileStorage::READ |
        cv::FileStorage::MEMORY | cv::FileStorage::FORMAT_JSON);
    if (!storage.isOpened()) throw std::runtime_error("请求不是有效 JSON");
    storage["base_revision"] >> base_revision;
    advanced_confirmed = static_cast<int>(storage["advanced_confirmed"]) != 0;
    const cv::FileNode changes = storage["changes"];
    if (changes.empty() || !changes.isMap()) throw std::runtime_error("changes 必须是对象");
    std::map<std::string, double> result;
    for (auto it = changes.begin(); it != changes.end(); ++it)
    {
        const cv::FileNode node = *it;
        result.emplace(node.name(), static_cast<double>(node));
    }
    return result;
}

void save_changes(const fs::path &config_dir,
                  const std::map<std::string, double> &changes,
                  bool advanced_confirmed)
{
    std::map<std::string, JsonValue> documents;
    for (const char *file : kManagedFiles) documents.emplace(file, parse_file(config_dir / file));
    for (const auto &[id, display_value] : changes)
    {
        const Field *field = field_by_id(id);
        if (!field) throw std::runtime_error("未知参数: " + id);
        if (field->read_only) throw std::runtime_error("只读参数不可修改: " + id);
        if (!std::isfinite(display_value) || display_value < field->hard_min || display_value > field->hard_max)
            throw std::runtime_error("参数超出绝对范围: " + id);
        const bool outside_soft = display_value < field->soft_min || display_value > field->soft_max;
        if ((outside_soft || field->high_risk || field->advanced) && !advanced_confirmed)
            throw std::runtime_error("参数需要高级确认: " + id);
        if (std::string_view(field->kind) == "direction" && display_value != -1.0 && display_value != 1.0)
            throw std::runtime_error("方向参数只能为 -1 或 1");
        if (std::string_view(field->kind) == "mode" && display_value != 2.0 && display_value != 3.0)
            throw std::runtime_error("大小符模式只能为 2 或 3");
        if (std::string_view(field->kind) == "target_mode" && display_value != 0.0 && display_value != 1.0)
            throw std::runtime_error("弹道目标模式只能为叶片或 R 标中心");
        JsonValue *node = find_path(documents.at(field->file), field->path);
        if (!node) throw std::runtime_error("配置路径不存在: " + id);
        const double stored = display_value / field->display_scale;
        if (std::holds_alternative<std::int64_t>(node->value) && std::floor(stored) == stored)
            node->value = static_cast<std::int64_t>(stored);
        else node->value = stored;
    }

    const auto get = [&documents](const char *file, std::vector<std::string> path) {
        JsonValue *node = find_path(documents.at(file), path);
        if (!node) throw std::runtime_error("限位配置缺失");
        return number_value(*node);
    };
    if (get("can.json", {"send","yaw_min_deg"}) >= get("can.json", {"send","yaw_max_deg"}) ||
        get("can.json", {"send","pitch_min_deg"}) >= get("can.json", {"send","pitch_max_deg"}))
        throw std::runtime_error("最小角度必须小于最大角度");

    const fs::path history = config_dir / ".tuning-history";
    const std::string old_revision = revision_for(config_dir);
    const fs::path snapshot = history / (utc_stamp() + "-" + old_revision);
    copy_managed_files(config_dir, snapshot);
    std::ostringstream manifest;
    manifest << "{\"revision\":\"" << old_revision << "\",\"changes\":[";
    std::size_t change_index = 0;
    for (const auto &[id, value] : changes)
    {
        if (change_index++) manifest << ',';
        manifest << "{\"id\":\"" << json_escape(id) << "\",\"value\":" << value << '}';
    }
    manifest << "]}";
    write_text_synced(snapshot / "manifest.json", manifest.str());

    const fs::path journal = config_dir / ".tuning-transaction";
    write_text_synced(journal, snapshot.filename().string());
    try
    {
        for (const auto &[file, document] : documents)
        {
            const fs::path temp = config_dir / (file + ".tuning.tmp");
            write_text_synced(temp, serialize_json(document));
        }
        for (const auto &[file, unused] : documents)
        {
            (void)unused;
            fs::rename(config_dir / (file + ".tuning.tmp"), config_dir / file);
        }
        fsync_path(config_dir);
        fs::remove(journal);
        prune_history(history);
    }
    catch (...)
    {
        copy_managed_files(snapshot, config_dir);
        for (const char *file : kManagedFiles) fs::remove(config_dir / (std::string(file) + ".tuning.tmp"));
        fs::remove(journal);
        throw;
    }
}

void recover_transaction(const fs::path &config_dir)
{
    const fs::path journal = config_dir / ".tuning-transaction";
    if (!fs::is_regular_file(journal)) return;
    std::string snapshot_name = read_text(journal);
    snapshot_name.erase(std::remove_if(snapshot_name.begin(), snapshot_name.end(), [](unsigned char ch) {
        return std::isspace(ch);
    }), snapshot_name.end());
    const fs::path snapshot = config_dir / ".tuning-history" / snapshot_name;
    if (fs::is_directory(snapshot)) copy_managed_files(snapshot, config_dir);
    for (const char *file : kManagedFiles) fs::remove(config_dir / (std::string(file) + ".tuning.tmp"));
    fs::remove(journal);
}

void restore_snapshot(const fs::path &config_dir, const fs::path &source)
{
    const fs::path history = config_dir / ".tuning-history";
    const std::string current_revision = revision_for(config_dir);
    const fs::path current_snapshot = history / (utc_stamp() + "-" + current_revision);
    copy_managed_files(config_dir, current_snapshot);
    write_text_synced(current_snapshot / "manifest.json",
        "{\"revision\":\"" + current_revision + "\",\"changes\":[{\"id\":\"history.restore\"}]}" );

    const fs::path journal = config_dir / ".tuning-transaction";
    write_text_synced(journal, current_snapshot.filename().string());
    try
    {
        for (const char *file : kManagedFiles)
        {
            const fs::path temp = config_dir / (std::string(file) + ".tuning.tmp");
            fs::copy_file(source / file, temp, fs::copy_options::overwrite_existing);
            fsync_path(temp);
        }
        for (const char *file : kManagedFiles)
            fs::rename(config_dir / (std::string(file) + ".tuning.tmp"), config_dir / file);
        fsync_path(config_dir);
        fs::remove(journal);
        prune_history(history);
    }
    catch (...)
    {
        copy_managed_files(current_snapshot, config_dir);
        for (const char *file : kManagedFiles)
            fs::remove(config_dir / (std::string(file) + ".tuning.tmp"));
        fs::remove(journal);
        throw;
    }
}

std::string history_payload(const fs::path &config_dir)
{
    const fs::path history = config_dir / ".tuning-history";
    std::vector<std::string> names;
    if (fs::is_directory(history))
        for (const auto &entry : fs::directory_iterator(history))
            if (entry.is_directory()) names.push_back(entry.path().filename().string());
    std::sort(names.rbegin(), names.rend());
    std::ostringstream out;
    out << "{\"ok\":true,\"items\":[";
    for (std::size_t i = 0; i < names.size(); ++i)
    {
        if (i) out << ',';
        out << "{\"id\":\"" << json_escape(names[i]) << "\"}";
    }
    out << "]}";
    return out.str();
}
} // namespace

ControlPlane &ControlPlane::instance()
{
    static ControlPlane value;
    return value;
}

void ControlPlane::initialize()
{
    std::lock_guard lock(m_mutex);
    if (m_initialized) return;
    if (const char *override_dir = std::getenv("RP_CONFIG_DIR"); override_dir != nullptr && *override_dir != '\0')
        m_config_dir = override_dir;
    else
    {
        const fs::path executable = fs::canonical("/proc/self/exe");
        m_config_dir = (executable.parent_path().parent_path() / "config").string();
    }
    recover_transaction(m_config_dir);
    m_initialized = true;
}

bool ControlPlane::lease_valid_locked(Clock::time_point now) const
{
    return !m_controller_session.empty() && now < m_lease_deadline;
}

bool ControlPlane::owns_control_locked(std::string_view session, Clock::time_point now) const
{
    return lease_valid_locked(now) && session == m_controller_session;
}

void ControlPlane::expire_safety_locked(Clock::time_point now)
{
    if (!lease_valid_locked(now))
    {
        m_controller_session.clear();
        m_armed = false;
        m_arm_prepare_active = false;
    }
    if (!m_gimbal_control_enabled || !m_can_fresh || !m_fire_permit || (m_mode != 2 && m_mode != 3))
    {
        m_armed = false;
        m_arm_prepare_active = false;
    }
}

void ControlPlane::schedule_restart_locked()
{
    m_armed = false;
    m_restart_pending = true;
    const std::string executable = fs::canonical("/proc/self/exe").string();
    std::thread([executable] {
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        ::execl(executable.c_str(), executable.c_str(), static_cast<char *>(nullptr));
        std::_Exit(75);
    }).detach();
}

ControlPlane::HttpResponse ControlPlane::handle_http(std::string_view method,
                                                     std::string_view path,
                                                     std::string_view body,
                                                     std::string_view session,
                                                     bool private_client)
{
    if (!private_client) return json_error(403, "仅允许内网访问");
    initialize();
    const auto now = Clock::now();
    std::lock_guard lock(m_mutex);
    expire_safety_locked(now);
    try
    {
        if (method == "GET" && path == "/api/v1/config")
            return {200, "application/json; charset=utf-8", config_payload(m_config_dir, m_restart_required)};
        if (method == "GET" && path == "/api/v1/history")
            return {200, "application/json; charset=utf-8", history_payload(m_config_dir)};
        if (method == "POST" && path == "/api/v1/control/claim")
        {
            if (session.empty()) return json_error(400, "缺少控制会话");
            if (lease_valid_locked(now) && session != m_controller_session)
                return json_error(409, "已有其他页面持有控制权");
            m_controller_session = session;
            m_lease_deadline = now + kLeaseDuration;
            return {200, "application/json; charset=utf-8", "{\"ok\":true,\"lease_ms\":3000}"};
        }
        if (method == "POST" && path == "/api/v1/control/heartbeat")
        {
            if (!owns_control_locked(session, now)) return json_error(409, "控制租约已失效");
            m_lease_deadline = now + kLeaseDuration;
            return {200, "application/json; charset=utf-8", "{\"ok\":true}"};
        }
        if (method == "POST" && path == "/api/v1/control/release")
        {
            if (owns_control_locked(session, now))
            {
                m_controller_session.clear();
                m_armed = false;
                m_arm_prepare_active = false;
            }
            return {200, "application/json; charset=utf-8", "{\"ok\":true}"};
        }
        if (method == "POST" && (path == "/api/v1/control/gimbal/enable" ||
                                 path == "/api/v1/control/gimbal/disable"))
        {
            if (!owns_control_locked(session, now)) return json_error(409, "未持有控制权");
            m_gimbal_control_enabled = path.ends_with("/enable");
            if (!m_gimbal_control_enabled)
            {
                m_armed = false;
                m_arm_prepare_active = false;
                m_final_fire_request = false;
            }
            return {200, "application/json; charset=utf-8",
                    std::string("{\"ok\":true,\"gimbal_enabled\":") +
                        (m_gimbal_control_enabled ? "true}" : "false}")};
        }
        if (method == "POST" && path == "/api/v1/control/arm/prepare")
        {
            if (!owns_control_locked(session, now)) return json_error(409, "未持有控制权");
            if (!m_gimbal_control_enabled) return json_error(409, "云台介入已关闭");
            if (!m_can_fresh || !m_fire_permit || (m_mode != 2 && m_mode != 3))
                return json_error(409, "CAN、模式或发射许可未就绪");
            m_arm_prepare_active = true;
            m_arm_prepare_time = now;
            return {202, "application/json; charset=utf-8", "{\"ok\":true,\"hold_ms\":2000}"};
        }
        if (method == "POST" && path == "/api/v1/control/arm/commit")
        {
            if (!owns_control_locked(session, now)) return json_error(409, "未持有控制权");
            if (!m_gimbal_control_enabled) return json_error(409, "云台介入已关闭");
            if (!m_arm_prepare_active || now - m_arm_prepare_time < kArmHoldDuration)
                return json_error(409, "长按时间不足 2 秒");
            if (!m_can_fresh || !m_fire_permit || (m_mode != 2 && m_mode != 3))
                return json_error(409, "安全条件已变化");
            m_arm_prepare_active = false;
            m_armed = true;
            return {200, "application/json; charset=utf-8", "{\"ok\":true,\"armed\":true}"};
        }
        if (method == "POST" && path == "/api/v1/control/disarm")
        {
            if (!owns_control_locked(session, now)) return json_error(409, "未持有控制权");
            m_armed = false;
            m_arm_prepare_active = false;
            return {200, "application/json; charset=utf-8", "{\"ok\":true,\"armed\":false}"};
        }
        if (method == "PUT" && path == "/api/v1/config")
        {
            if (!owns_control_locked(session, now)) return json_error(409, "未持有控制权");
            std::string base_revision;
            bool advanced_confirmed = false;
            const auto changes = parse_changes(body, base_revision, advanced_confirmed);
            if (base_revision != revision_for(m_config_dir)) return json_error(409, "配置已被其他页面修改，请刷新");
            save_changes(m_config_dir, changes, advanced_confirmed);
            m_restart_required = true;
            return {200, "application/json; charset=utf-8", config_payload(m_config_dir, true)};
        }
        constexpr std::string_view history_prefix = "/api/v1/history/";
        constexpr std::string_view history_suffix = "/restore";
        if (method == "POST" && path.starts_with(history_prefix) && path.ends_with(history_suffix))
        {
            if (!owns_control_locked(session, now)) return json_error(409, "未持有控制权");
            const std::string id(path.substr(history_prefix.size(),
                path.size() - history_prefix.size() - history_suffix.size()));
            if (id.find('/') != std::string::npos || id.find("..") != std::string::npos)
                return json_error(400, "历史版本标识非法");
            const fs::path source = fs::path(m_config_dir) / ".tuning-history" / id;
            if (!fs::is_directory(source)) return json_error(404, "历史版本不存在");
            restore_snapshot(m_config_dir, source);
            m_restart_required = true;
            return {200, "application/json; charset=utf-8", config_payload(m_config_dir, true)};
        }
        if (method == "POST" && path == "/api/v1/restart")
        {
            if (!owns_control_locked(session, now)) return json_error(409, "未持有控制权");
            if (!m_restart_required) return json_error(409, "没有待生效配置");
            schedule_restart_locked();
            return {202, "application/json; charset=utf-8", "{\"ok\":true,\"restarting\":true}"};
        }
        return json_error(404, "接口不存在");
    }
    catch (const std::exception &error)
    {
        return json_error(422, error.what());
    }
}

bool ControlPlane::automatic_fire_armed()
{
    std::lock_guard lock(m_mutex);
    expire_safety_locked(Clock::now());
    return m_armed;
}

bool ControlPlane::gimbal_control_enabled() const
{
    std::lock_guard lock(m_mutex);
    return m_gimbal_control_enabled;
}

bool ControlPlane::restart_pending() const
{
    std::lock_guard lock(m_mutex);
    return m_restart_pending;
}

void ControlPlane::publish_camera(double fps, double latency_ms, int width, int height)
{
    std::lock_guard lock(m_mutex);
    m_camera_fps = fps;
    m_latency_ms = latency_ms;
    m_image_width = width;
    m_image_height = height;
}

void ControlPlane::publish_detection_overlay(std::string json_array, double confidence)
{
    std::lock_guard lock(m_mutex);
    m_detection_overlay = std::move(json_array);
    m_detection_confidence = confidence;
}

void ControlPlane::publish_pnp_centers(std::string json_array)
{
    std::lock_guard lock(m_mutex);
    m_pnp_centers = std::move(json_array);
}

void ControlPlane::publish_ecs(int mode, bool can_fresh, bool fire_permit,
                               double yaw, double pitch)
{
    std::lock_guard lock(m_mutex);
    m_mode = mode;
    m_can_fresh = can_fresh;
    m_fire_permit = fire_permit;
    m_current_yaw = yaw;
    m_current_pitch = pitch;
    expire_safety_locked(Clock::now());
}

void ControlPlane::publish_fire(bool found, bool algorithm_request, bool final_request,
                                double target_yaw, double target_pitch,
                                bool has_current_point, double current_x, double current_y,
                                bool has_predicted_point, double predicted_x, double predicted_y,
                                int aim_target_mode, int ballistic_status, int fire_block_reason,
                                double cooldown_remaining_s, double target_data_age_s,
                                bool has_rune_center_point, double rune_center_x, double rune_center_y)
{
    std::lock_guard lock(m_mutex);
    m_found = found;
    m_algorithm_fire_request = algorithm_request;
    m_final_fire_request = final_request;
    m_target_yaw = target_yaw;
    m_target_pitch = target_pitch;
    m_has_current_point = has_current_point;
    m_has_rune_center_point = has_rune_center_point;
    m_current_point_x = current_x;
    m_current_point_y = current_y;
    m_rune_center_point_x = rune_center_x;
    m_rune_center_point_y = rune_center_y;
    m_has_predicted_point = has_predicted_point;
    m_predicted_point_x = predicted_x;
    m_predicted_point_y = predicted_y;
    m_aim_target_mode = aim_target_mode;
    m_ballistic_status = ballistic_status;
    m_fire_block_reason = fire_block_reason;
    m_cooldown_remaining_s = cooldown_remaining_s;
    m_target_data_age_s = target_data_age_s;
}

std::string ControlPlane::telemetry_json(std::uint64_t frame_id)
{
    std::lock_guard lock(m_mutex);
    const auto now = Clock::now();
    expire_safety_locked(now);
    const auto uptime = std::chrono::duration_cast<std::chrono::seconds>(now - m_started_at).count();
    std::ostringstream out;
    out << std::fixed << std::setprecision(3)
        << "{\"frame_id\":" << frame_id
        << ",\"uptime_s\":" << uptime
        << ",\"camera\":{\"fps\":" << m_camera_fps << ",\"latency_ms\":" << m_latency_ms
        << ",\"width\":" << m_image_width << ",\"height\":" << m_image_height << "}"
        << ",\"can\":{\"fresh\":" << (m_can_fresh ? "true" : "false")
        << ",\"fire_permit\":" << (m_fire_permit ? "true" : "false") << "}"
        << ",\"mode\":" << m_mode
        << ",\"control\":{\"owned\":" << (lease_valid_locked(now) ? "true" : "false")
        << ",\"armed\":" << (m_armed ? "true" : "false")
        << ",\"gimbal_enabled\":" << (m_gimbal_control_enabled ? "true" : "false")
        << ",\"restart_required\":" << (m_restart_required ? "true" : "false") << "}"
        << ",\"angles\":{\"current_yaw\":" << m_current_yaw
        << ",\"current_pitch\":" << m_current_pitch
        << ",\"target_yaw\":" << m_target_yaw
        << ",\"target_pitch\":" << m_target_pitch << "}"
        << ",\"target\":{\"found\":" << (m_found ? "true" : "false")
        << ",\"confidence\":" << m_detection_confidence;
    if (m_has_current_point)
        out << ",\"current_point\":{\"x\":" << m_current_point_x << ",\"y\":" << m_current_point_y << '}';
    if (m_has_rune_center_point)
        out << ",\"rune_center_point\":{\"x\":" << m_rune_center_point_x << ",\"y\":" << m_rune_center_point_y << '}';
    if (m_has_predicted_point)
        out << ",\"predicted_point\":{\"x\":" << m_predicted_point_x << ",\"y\":" << m_predicted_point_y << '}';
    out << ",\"aim_target_mode\":" << m_aim_target_mode
        << "},\"fire\":{\"algorithm_request\":" << (m_algorithm_fire_request ? "true" : "false")
        << ",\"armed\":" << (m_armed ? "true" : "false")
        << ",\"permit\":" << (m_fire_permit ? "true" : "false")
        << ",\"final_request\":" << (m_final_fire_request ? "true" : "false")
        << ",\"ballistic_status\":\"" << ballistic_status_name(m_ballistic_status) << "\""
        << ",\"block_reason\":\"" << fire_block_reason_name(m_fire_block_reason) << "\""
        << ",\"cooldown_remaining_s\":" << std::max(0.0, m_cooldown_remaining_s)
        << ",\"target_data_age_s\":" << std::max(0.0, m_target_data_age_s) << "}"
        << ",\"detections\":" << m_detection_overlay
        << ",\"pnp_centers\":" << m_pnp_centers << '}';
    return out.str();
}
