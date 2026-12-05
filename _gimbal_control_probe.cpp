#include "control_plane.hpp"

#include <chrono>
#include <iostream>
#include <string>
#include <thread>

namespace
{
int failures = 0;

void check(const char *name, bool ok)
{
    std::cout << (ok ? "PASS " : "FAIL ") << name << '\n';
    if (!ok) ++failures;
}

bool contains(const std::string &text, const std::string &needle)
{
    return text.find(needle) != std::string::npos;
}
} // namespace

int main()
{
    auto &control = ControlPlane::instance();
    control.initialize();

    check("default gimbal_control_enabled", control.gimbal_control_enabled());
    check("default telemetry gimbal_enabled=true",
          contains(control.telemetry_json(0), "\"gimbal_enabled\":true"));

    const auto claim = control.handle_http("POST", "/api/v1/control/claim", "", "probe", true);
    check("claim 200", claim.status == 200);

    control.publish_ecs(3, true, true, 0.0, 0.0);

    const auto arm_prepare = control.handle_http("POST", "/api/v1/control/arm/prepare", "", "probe", true);
    std::this_thread::sleep_for(std::chrono::milliseconds(2100));
    const auto arm_commit = control.handle_http("POST", "/api/v1/control/arm/commit", "", "probe", true);
    check("arm prepare 202", arm_prepare.status == 202);
    check("arm commit 200", arm_commit.status == 200);
    check("armed before disable", contains(control.telemetry_json(0), "\"armed\":true"));

    control.publish_fire(true, true, true, 1.0, 2.0,
                         true, 0.25, 0.5, true, 0.3, 0.6,
                         4, 0, 0, 0.0, 0.0, false, 0.0, 0.0);
    check("final request true before disable",
          contains(control.telemetry_json(0), "\"final_request\":true"));

    const auto disable = control.handle_http("POST", "/api/v1/control/gimbal/disable", "", "probe", true);
    check("disable 200", disable.status == 200);
    check("disabled flag", !control.gimbal_control_enabled());

    const auto disabled_telemetry = control.telemetry_json(0);
    check("disabled telemetry gimbal_enabled=false",
          contains(disabled_telemetry, "\"gimbal_enabled\":false"));
    check("disable disarms", contains(disabled_telemetry, "\"armed\":false"));
    check("disable clears final fire request",
          contains(disabled_telemetry, "\"final_request\":false"));
    check("disable keeps algorithm fire request",
          contains(disabled_telemetry, "\"algorithm_request\":true"));
    check("disable keeps prediction target",
          contains(disabled_telemetry, "\"found\":true"));
    check("disable keeps target angles",
          contains(disabled_telemetry, "\"target_yaw\":1.000"));

    control.publish_fire(true, true, false, 1.1, 2.1,
                         true, 0.26, 0.51, true, 0.31, 0.61,
                         4, 0, 1, 0.0, 0.0, false, 0.0, 0.0);
    const auto still_disabled = control.telemetry_json(0);
    check("prediction continues while disabled",
          contains(still_disabled, "\"target_yaw\":1.100"));
    check("gated producer keeps final_request false",
          contains(still_disabled, "\"final_request\":false"));

    const auto prepare_while_disabled = control.handle_http(
        "POST", "/api/v1/control/arm/prepare", "", "probe", true);
    check("arm prepare rejected while disabled", prepare_while_disabled.status == 409);

    const auto enable = control.handle_http("POST", "/api/v1/control/gimbal/enable", "", "probe", true);
    check("enable 200", enable.status == 200);
    check("enabled flag restored", control.gimbal_control_enabled());
    const auto enabled_telemetry = control.telemetry_json(0);
    check("enable does not re-arm", contains(enabled_telemetry, "\"armed\":false"));
    check("enable keeps final_request false until new data",
          contains(enabled_telemetry, "\"final_request\":false"));

    std::cout << "failures=" << failures << '\n';
    return failures == 0 ? 0 : 1;
}
