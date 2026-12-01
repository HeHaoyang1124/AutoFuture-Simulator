#pragma once

#include <memory>
#include <string>

#include <rclcpp/rclcpp.hpp>

namespace racing {

class LidarSensor {
public:
    LidarSensor(rclcpp::Node& node, const std::string& param_prefix);
    ~LidarSensor();

    LidarSensor(const LidarSensor&) = delete;
    LidarSensor& operator=(const LidarSensor&) = delete;

    void initialize();
    void start();
    void stop();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace racing
