#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <thread>

#include "SocketCan.hpp"

namespace
{

std::atomic<bool> g_stop{false};

void handle_signal(int)
{
    g_stop.store(true);
}

std::int16_t read_i16_le(const std::uint8_t *bytes)
{
    const std::uint16_t raw = static_cast<std::uint16_t>(bytes[0]) |
                              (static_cast<std::uint16_t>(bytes[1]) << 8U);
    return static_cast<std::int16_t>(raw);
}

void write_i16_le(std::uint8_t *bytes, std::int16_t value)
{
    const std::uint16_t raw = static_cast<std::uint16_t>(value);
    bytes[0] = static_cast<std::uint8_t>(raw & 0xFFU);
    bytes[1] = static_cast<std::uint8_t>((raw >> 8U) & 0xFFU);
}

double wrap_180(double deg)
{
    double r = std::fmod(deg + 180.0, 360.0);
    if (r < 0.0) r += 360.0;
    return r - 180.0;
}

std::int16_t to_centideg(double deg, double lo, double hi)
{
    const double bounded = std::clamp(deg, lo, hi);
    const long v = std::lround(bounded * 100.0);
    return static_cast<std::int16_t>(std::clamp(v, -32768L, 32767L));
}

struct Options
{
    std::string can_if = "can0";
    std::string axis = "yaw";       // yaw | pitch
    std::string wave = "multisine"; // sine | multisine | step | sawtooth
    std::string out_csv = "logs/motor_id.csv";
    double hz = 100.0;
    double duration_s = 12.0;
    double warmup_s = 1.0;
    double amp_deg = 10.0;
    double period_s = 1.0;
    double min_deg = -180.0;
    double max_deg = 180.0;
    bool custom_limits = false;
    int buff_mode = 1;
};

void print_usage(const char *prog)
{
    std::cout
        << "Usage: " << prog << " [options]\n"
        << "  --axis yaw|pitch          Axis to excite (default: yaw)\n"
        << "  --wave multisine|sine|step|sawtooth  Excitation waveform (default: multisine)\n"
        << "  --can <if>                SocketCAN interface (default: can0)\n"
        << "  --hz <rate>               Control/log frequency in Hz (default: 100)\n"
        << "  --duration <sec>          Excitation duration in seconds (default: 12)\n"
        << "  --warmup <sec>            Hold initial angle before excitation (default: 1.0)\n"
        << "  --amp <deg>               Excitation amplitude in deg (default: 10 for yaw, 6 for pitch)\n"
        << "  --period <sec>            Base waveform period in seconds (default: 1.0)\n"
        << "  --min <deg> --max <deg>   Safety angle limits in deg\n"
        << "  --out <csv_path>          Output CSV path (default: logs/motor_id_<axis>.csv)\n";
}

double compute_offset_deg(const Options &opt, double t_s)
{
    constexpr double kTwoPi = 6.28318530717958647692;
    const double T = std::max(opt.period_s, 0.1);
    if (opt.wave == "sine")
    {
        return opt.amp_deg * std::sin(kTwoPi * t_s / T);
    }
    if (opt.wave == "step")
    {
        const double phase = std::fmod(t_s, T) / T;
        return (phase < 0.5) ? opt.amp_deg : -opt.amp_deg;
    }
    if (opt.wave == "sawtooth")
    {
        const double phase = std::fmod(t_s, T) / T;
        return opt.amp_deg * (2.0 * phase - 1.0);
    }
    // 默认 multisine：覆盖 0.5 Hz ~ 4.0 Hz 多频段，对辨识 wn/zeta/K/delay 信息量最充分
    const double f0 = 1.0 / T;
    const double v =
        0.42 * std::sin(kTwoPi * (0.5 * f0) * t_s) +
        0.33 * std::sin(kTwoPi * (1.3 * f0) * t_s + 0.7) +
        0.25 * std::sin(kTwoPi * (2.7 * f0) * t_s + 1.9);
    return opt.amp_deg * v;
}

can_frame make_tx_frame(
    std::uint8_t seq,
    int buff_mode,
    bool active,
    double pitch_deg,
    double yaw_deg,
    double pitch_min,
    double pitch_max,
    double yaw_min,
    double yaw_max)
{
    // 测参程序始终 shoot_mode = 0（绝对不开火），仅控制云台位置
    const std::uint8_t shoot_mode = 0U;
    const std::uint8_t aim_state = active ? 3U : 2U;
    const std::uint8_t flags = static_cast<std::uint8_t>(
        (shoot_mode & 0x03U) | ((static_cast<std::uint8_t>(buff_mode) & 0x03U) << 2U) | ((aim_state & 0x03U) << 4U));

    can_frame frame{};
    frame.can_id = 0x100U;
    frame.can_dlc = 8;
    frame.data[0] = 0x33U;
    frame.data[1] = flags;
    frame.data[2] = seq;
    frame.data[3] = 0xEEU;
    write_i16_le(frame.data + 4, to_centideg(pitch_deg, pitch_min, pitch_max));
    write_i16_le(frame.data + 6, to_centideg(yaw_deg, yaw_min, yaw_max));
    return frame;
}

}  // namespace

int main(int argc, char **argv)
{
    Options opt;
    bool amp_set = false;
    bool out_set = false;

    for (int i = 1; i < argc; ++i)
    {
        const std::string arg = argv[i];
        auto need_val = [&](const char *name) -> std::string
        {
            if (i + 1 >= argc)
            {
                std::cerr << "Missing value for " << name << "\n";
                std::exit(2);
            }
            return argv[++i];
        };
        if (arg == "-h" || arg == "--help")
        {
            print_usage(argv[0]);
            return 0;
        }
        else if (arg == "--axis") opt.axis = need_val("--axis");
        else if (arg == "--wave") opt.wave = need_val("--wave");
        else if (arg == "--can") opt.can_if = need_val("--can");
        else if (arg == "--hz") opt.hz = std::stod(need_val("--hz"));
        else if (arg == "--duration") opt.duration_s = std::stod(need_val("--duration"));
        else if (arg == "--warmup") opt.warmup_s = std::stod(need_val("--warmup"));
        else if (arg == "--amp") { opt.amp_deg = std::stod(need_val("--amp")); amp_set = true; }
        else if (arg == "--period") opt.period_s = std::stod(need_val("--period"));
        else if (arg == "--min") { opt.min_deg = std::stod(need_val("--min")); opt.custom_limits = true; }
        else if (arg == "--max") { opt.max_deg = std::stod(need_val("--max")); opt.custom_limits = true; }
        else if (arg == "--out") { opt.out_csv = need_val("--out"); out_set = true; }
        else
        {
            std::cerr << "Unknown option: " << arg << "\n";
            print_usage(argv[0]);
            return 2;
        }
    }

    if (opt.axis != "yaw" && opt.axis != "pitch")
    {
        std::cerr << "--axis must be 'yaw' or 'pitch'\n";
        return 2;
    }
    if (!amp_set)
    {
        opt.amp_deg = (opt.axis == "pitch") ? 6.0 : 12.0;
    }
    if (!opt.custom_limits)
    {
        if (opt.axis == "pitch")
        {
            opt.min_deg = -25.0;
            opt.max_deg = 25.0;
        }
        else
        {
            opt.min_deg = -180.0;
            opt.max_deg = 180.0;
        }
    }
    if (!out_set)
    {
        opt.out_csv = "logs/motor_id_" + opt.axis + ".csv";
    }

    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);

    hardware_io::SocketCan rx_can;
    hardware_io::SocketCan tx_can;
    try
    {
        rx_can.open(opt.can_if, {{0x203U, CAN_SFF_MASK}, {0x204U, CAN_SFF_MASK}});
        tx_can.open(opt.can_if);
    }
    catch (const std::exception &e)
    {
        std::cerr << "[motor_id] Failed to open SocketCAN '" << opt.can_if << "': " << e.what() << "\n";
        return 1;
    }

    std::cout << "[motor_id] Waiting for initial 0x203/0x204 feedback on " << opt.can_if << " ...\n";
    bool have_203 = false;
    bool have_204 = false;
    double meas_yaw = 0.0;
    double meas_pitch = 0.0;
    auto last_203 = std::chrono::steady_clock::now();
    auto last_204 = std::chrono::steady_clock::now();

    auto drain_rx = [&]()
    {
        while (const auto frame_opt = rx_can.receive(std::chrono::milliseconds(0)))
        {
            const can_frame &f = *frame_opt;
            const auto now = std::chrono::steady_clock::now();
            const canid_t id = f.can_id & CAN_SFF_MASK;
            if (f.can_dlc != 8) continue;
            if (id == 0x203U && f.data[0] == 0x33U)
            {
                meas_yaw = static_cast<double>(read_i16_le(f.data + 6)) / 100.0;
                have_203 = true;
                last_203 = now;
            }
            else if (id == 0x204U && f.data[7] == 0xEEU)
            {
                meas_pitch = static_cast<double>(read_i16_le(f.data)) / 100.0;
                have_204 = true;
                last_204 = now;
            }
        }
    };

    const auto wait_start = std::chrono::steady_clock::now();
    while (!g_stop.load() && (!have_203 || !have_204))
    {
        if (const auto frame_opt = rx_can.receive(std::chrono::milliseconds(20)))
        {
            const can_frame &f = *frame_opt;
            const auto now = std::chrono::steady_clock::now();
            const canid_t id = f.can_id & CAN_SFF_MASK;
            if (f.can_dlc == 8)
            {
                if (id == 0x203U && f.data[0] == 0x33U)
                {
                    meas_yaw = static_cast<double>(read_i16_le(f.data + 6)) / 100.0;
                    have_203 = true;
                    last_203 = now;
                }
                else if (id == 0x204U && f.data[7] == 0xEEU)
                {
                    meas_pitch = static_cast<double>(read_i16_le(f.data)) / 100.0;
                    have_204 = true;
                    last_204 = now;
                }
            }
        }
        if (std::chrono::steady_clock::now() - wait_start > std::chrono::seconds(5))
        {
            std::cerr << "[motor_id] Timeout waiting for 0x203/0x204 feedback.\n";
            return 1;
        }
    }
    if (g_stop.load()) return 0;

    const double center_yaw = meas_yaw;
    const double center_pitch = meas_pitch;
    std::cout << std::fixed << std::setprecision(2)
              << "[motor_id] Locked center: yaw=" << center_yaw
              << " deg, pitch=" << center_pitch
              << " deg | axis=" << opt.axis
              << " wave=" << opt.wave
              << " amp=" << opt.amp_deg
              << " deg hz=" << opt.hz
              << " duration=" << opt.duration_s << " s\n";

    const std::filesystem::path out_path(opt.out_csv);
    if (out_path.has_parent_path())
    {
        std::error_code ec;
        std::filesystem::create_directories(out_path.parent_path(), ec);
    }
    std::ofstream csv(out_path, std::ios::out | std::ios::trunc);
    if (!csv.is_open())
    {
        std::cerr << "[motor_id] Failed to open output CSV: " << out_path << "\n";
        return 1;
    }
    csv << "elapsed_s,axis,loop_dt_ms,feedback_ok,control_ok,"
           "command_deg,measured_deg,measured_rate_deg_s,"
           "other_command_deg,other_measured_deg\n"
        << std::fixed << std::setprecision(5);

    const auto period = std::chrono::duration_cast<std::chrono::steady_clock::duration>(
        std::chrono::duration<double>(1.0 / std::max(opt.hz, 10.0)));
    const auto start_tp = std::chrono::steady_clock::now();
    auto next_tp = start_tp;
    auto prev_tp = start_tp;
    bool has_prev_meas = false;
    double prev_meas_active = (opt.axis == "yaw") ? meas_yaw : meas_pitch;
    std::uint8_t tx_seq = 0;

    const double total_s = opt.warmup_s + opt.duration_s;
    while (!g_stop.load())
    {
        next_tp += period;
        std::this_thread::sleep_until(next_tp);
        const auto now = std::chrono::steady_clock::now();
        const double elapsed_s = std::chrono::duration<double>(now - start_tp).count();
        const double loop_dt_s = std::chrono::duration<double>(now - prev_tp).count();
        prev_tp = now;

        drain_rx();
        const bool fb_ok =
            (now - last_203 <= std::chrono::milliseconds(50)) &&
            (now - last_204 <= std::chrono::milliseconds(50));

        const bool exciting = elapsed_s >= opt.warmup_s;
        const double offset = exciting ? compute_offset_deg(opt, elapsed_s - opt.warmup_s) : 0.0;

        double cmd_yaw = center_yaw;
        double cmd_pitch = center_pitch;
        if (opt.axis == "yaw")
        {
            cmd_yaw = std::clamp(wrap_180(center_yaw + offset), opt.min_deg, opt.max_deg);
        }
        else
        {
            cmd_pitch = std::clamp(center_pitch + offset, opt.min_deg, opt.max_deg);
        }

        const double pitch_min = (opt.axis == "pitch") ? opt.min_deg : -45.0;
        const double pitch_max = (opt.axis == "pitch") ? opt.max_deg : 45.0;
        const double yaw_min = (opt.axis == "yaw") ? opt.min_deg : -180.0;
        const double yaw_max = (opt.axis == "yaw") ? opt.max_deg : 180.0;

        const can_frame tx = make_tx_frame(
            tx_seq++, opt.buff_mode, fb_ok, cmd_pitch, cmd_yaw,
            pitch_min, pitch_max, yaw_min, yaw_max);
        (void)tx_can.send(tx);

        const double active_cmd = (opt.axis == "yaw") ? cmd_yaw : cmd_pitch;
        const double active_meas = (opt.axis == "yaw") ? meas_yaw : meas_pitch;
        const double other_cmd = (opt.axis == "yaw") ? cmd_pitch : cmd_yaw;
        const double other_meas = (opt.axis == "yaw") ? meas_pitch : meas_yaw;

        double rate = 0.0;
        if (has_prev_meas && loop_dt_s > 1e-4)
        {
            const double diff = (opt.axis == "yaw")
                ? wrap_180(active_meas - prev_meas_active)
                : (active_meas - prev_meas_active);
            rate = diff / loop_dt_s;
        }
        prev_meas_active = active_meas;
        has_prev_meas = true;

        csv << elapsed_s << ',' << opt.axis << ',' << (loop_dt_s * 1000.0) << ','
            << (fb_ok ? 1 : 0) << ',' << (exciting ? 1 : 0) << ','
            << active_cmd << ',' << active_meas << ',' << rate << ','
            << other_cmd << ',' << other_meas << '\n';

        if (elapsed_s >= total_s) break;
    }

    // 退出前先回中再释放接管（aim_state = 2）
    for (int i = 0; i < 10; ++i)
    {
        const can_frame release = make_tx_frame(
            tx_seq++, opt.buff_mode, false, center_pitch, center_yaw,
            -45.0, 45.0, -180.0, 180.0);
        (void)tx_can.send(release);
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }

    csv.close();
    std::cout << "[motor_id] Done. Saved CSV -> " << out_path << "\n";
    return 0;
}
