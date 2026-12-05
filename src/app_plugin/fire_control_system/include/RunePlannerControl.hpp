#pragma once

#include <fstream>
#include <optional>

#include "FireControlSystem.hpp"

namespace app_plugin
{

class RunePlannerControl final : public FireControlSystem
{
public:
    void process(const app::Context &context) override;

private:
    using EcsSubscriber = LatestChannel<ECSData>::Subscriber;
    using TrackSubscriber = LatestBuffer<TrackResult>::Subscriber;
    using FirePublisher = LatestBuffer<FireResult>::Publisher;

    void initialize(const app::Context &context);
    void initialize_csv_log();
    void publish_status(const FireResult &result) const;

    std::optional<EcsSubscriber> m_ecs_input;
    std::optional<TrackSubscriber> m_track_input;
    std::optional<FirePublisher> m_output;
    std::optional<ECSData> m_latest_ecs;
    bool m_visualize = true;
    bool m_csv_enabled = false;
    std::ofstream m_csv_log;
    bool m_initialized = false;
};

} // namespace app_plugin
