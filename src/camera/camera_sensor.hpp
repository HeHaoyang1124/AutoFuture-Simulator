#pragma once

#include "bgfx_renderer.h"

#include <functional>
#include <memory>
#include <string>

#include <rclcpp/rclcpp.hpp>

namespace racing {

class CameraSensor {
public:
    CameraSensor(rclcpp::Node& node, const std::string& param_prefix,
                 double default_publish_rate_hz = 30.0);
    ~CameraSensor();

    CameraSensor(const CameraSensor&) = delete;
    CameraSensor& operator=(const CameraSensor&) = delete;

    int imageWidth() const;
    int imageHeight() const;

    void initialize(const autofuture_sim::NativeWindow* window = nullptr);
    void setFrameHook(std::function<void()> hook);
    void start();
    void stop();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace racing
