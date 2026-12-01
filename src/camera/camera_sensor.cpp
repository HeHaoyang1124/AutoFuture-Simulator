#include "camera_sensor.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <ament_index_cpp/get_package_share_directory.hpp>
#include <geometry_msgs/msg/pose_array.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <std_msgs/msg/float64.hpp>

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kRenderRateHz = 60.0;

using Vec3 = std::array<double, 3>;
using Quat = std::array<double, 4>;

Vec3 rotate(const Quat& q, const Vec3& v) {
    const double x = q[0], y = q[1], z = q[2], w = q[3];
    const double n = std::sqrt(x * x + y * y + z * z + w * w);
    const double qx = n > 1e-12 ? x / n : 0.0;
    const double qy = n > 1e-12 ? y / n : 0.0;
    const double qz = n > 1e-12 ? z / n : 0.0;
    const double qw = n > 1e-12 ? w / n : 1.0;

    const double r00 = 1.0 - 2.0 * (qy * qy + qz * qz);
    const double r01 = 2.0 * (qx * qy - qz * qw);
    const double r02 = 2.0 * (qx * qz + qy * qw);
    const double r10 = 2.0 * (qx * qy + qz * qw);
    const double r11 = 1.0 - 2.0 * (qx * qx + qz * qz);
    const double r12 = 2.0 * (qy * qz - qx * qw);
    const double r20 = 2.0 * (qx * qz - qy * qw);
    const double r21 = 2.0 * (qy * qz + qx * qw);
    const double r22 = 1.0 - 2.0 * (qx * qx + qy * qy);
    return {
        r00 * v[0] + r01 * v[1] + r02 * v[2],
        r10 * v[0] + r11 * v[1] + r12 * v[2],
        r20 * v[0] + r21 * v[1] + r22 * v[2],
    };
}

autofuture_sim::CameraPose makeCameraPose(const Vec3& basePos, const Quat& baseOri,
                                          const Vec3& offset, double pitchRad) {
    const Vec3 offWorld = rotate(baseOri, offset);
    const Vec3 fwd0 = rotate(baseOri, {1.0, 0.0, 0.0});
    const Vec3 up0 = rotate(baseOri, {0.0, 0.0, 1.0});
    const double cp = std::cos(pitchRad);
    const double sp = std::sin(pitchRad);
    const Vec3 forward = {
        cp * fwd0[0] + sp * up0[0],
        cp * fwd0[1] + sp * up0[1],
        cp * fwd0[2] + sp * up0[2],
    };
    const Vec3 up = {
        -sp * fwd0[0] + cp * up0[0],
        -sp * fwd0[1] + cp * up0[1],
        -sp * fwd0[2] + cp * up0[2],
    };
    autofuture_sim::CameraPose p;
    p.px = static_cast<float>(basePos[0] + offWorld[0]);
    p.py = static_cast<float>(basePos[1] + offWorld[1]);
    p.pz = static_cast<float>(basePos[2] + offWorld[2]);
    p.fx = static_cast<float>(forward[0]);
    p.fy = static_cast<float>(forward[1]);
    p.fz = static_cast<float>(forward[2]);
    p.ux = static_cast<float>(up[0]);
    p.uy = static_cast<float>(up[1]);
    p.uz = static_cast<float>(up[2]);
    return p;
}

double yawFromQuat(const Quat& q) {
    const double x = q[0], y = q[1], z = q[2], w = q[3];
    const double n = std::sqrt(x * x + y * y + z * z + w * w);
    if (n < 1e-12) return 0.0;
    const double qx = x / n, qy = y / n, qz = z / n, qw = w / n;
    return std::atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz));
}

} // namespace

namespace racing {

struct CameraSensor::Impl {
    rclcpp::Node& node;
    std::string prefix;
    double default_publish_rate_hz;

    std::string odom_topic;
    std::string image_topic;
    std::string camera_info_topic;
    std::string frame_id;
    std::string assets_dir;
    std::string blue_cones_topic;
    std::string yellow_cones_topic;
    std::string big_orange_cones_topic;
    std::string steer_topic;
    int image_width = 0;
    int image_height = 0;
    double fov_deg = 0.0;
    Vec3 camera_offset{0.0, 0.0, 0.0};
    double camera_pitch_deg = 0.0;
    double publish_rate = 0.0;
    autofuture_sim::AsphaltParams asphalt_params;

    std::mutex mutex;
    std::optional<std::pair<Vec3, Quat>> latest_odom;
    float latest_steer = 0.0f;
    std::vector<autofuture_sim::TrafficCone> blue_cones;
    std::vector<autofuture_sim::TrafficCone> yellow_cones;
    std::vector<autofuture_sim::TrafficCone> big_orange_cones;

    std::vector<uint8_t> rgb;
    autofuture_sim::NativeWindow window;
    bool has_window = false;
    bool initialized = false;
    std::atomic<bool> running{false};
    std::thread thread;
    std::function<void()> frame_hook;

    rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr image_pub;
    rclcpp::Publisher<sensor_msgs::msg::CameraInfo>::SharedPtr camera_info_pub;
    rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub;
    rclcpp::Subscription<std_msgs::msg::Float64>::SharedPtr steer_sub;
    rclcpp::Subscription<geometry_msgs::msg::PoseArray>::SharedPtr blue_cones_sub;
    rclcpp::Subscription<geometry_msgs::msg::PoseArray>::SharedPtr yellow_cones_sub;
    rclcpp::Subscription<geometry_msgs::msg::PoseArray>::SharedPtr big_orange_cones_sub;

    template <typename T>
    T declare(const std::string& name, const T& def) {
        return node.declare_parameter<T>(prefix + name, def);
    }

    Impl(rclcpp::Node& n, const std::string& p, double default_rate)
        : node(n), prefix(p), default_publish_rate_hz(default_rate) {
        odom_topic = declare<std::string>("odom_topic", "/sensor/odom");
        image_topic = declare<std::string>("image_topic", "/sensor/camera/image");
        camera_info_topic = declare<std::string>("camera_info_topic", "/sensor/camera/camera_info");
        frame_id = declare<std::string>("frame_id", "camera_link");
        image_width = declare<int>("image_width", 960);
        image_height = declare<int>("image_height", 540);
        fov_deg = declare<double>("horizontal_fov_deg", 90.0);
        assets_dir = declare<std::string>("assets_dir", "");
        camera_offset[0] = declare<double>("camera_offset_x", -0.42);
        camera_offset[1] = declare<double>("camera_offset_y", 0.0);
        camera_offset[2] = declare<double>("camera_offset_z", 1.00);
        camera_pitch_deg = declare<double>("camera_pitch_deg", -14.0);
        publish_rate = std::max(1.0, declare<double>("publish_rate_hz", default_publish_rate_hz));
        blue_cones_topic = declare<std::string>("blue_cones_topic", "/map/blue_cones");
        yellow_cones_topic = declare<std::string>("yellow_cones_topic", "/map/yellow_cones");
        big_orange_cones_topic =
            declare<std::string>("big_orange_cones_topic", "/map/big_orange_cones");
        steer_topic = declare<std::string>("steer_topic", "/sensor/steering");

        asphalt_params.tile_meters =
            static_cast<float>(declare<double>("asphalt_tile_meters", 1.6));
        asphalt_params.texture_size = declare<int>("asphalt_texture_size", 2048);
        asphalt_params.seed = static_cast<uint32_t>(declare<int>("asphalt_seed", 2027));
        asphalt_params.parallax_depth_m =
            static_cast<float>(declare<double>("asphalt_parallax_depth_m", 0.003));
        asphalt_params.normal_strength =
            static_cast<float>(declare<double>("asphalt_normal_strength", 1.0));
        asphalt_params.albedo_scale =
            static_cast<float>(declare<double>("asphalt_albedo_scale", 1.0));
        asphalt_params.roughness_offset =
            static_cast<float>(declare<double>("asphalt_roughness_offset", 0.0));
        asphalt_params.wetness = static_cast<float>(declare<double>("asphalt_wetness", 0.0));
        asphalt_params.sparkle_strength =
            static_cast<float>(declare<double>("asphalt_sparkle_strength", 0.80));
        asphalt_params.parallax_enabled = declare<bool>("asphalt_parallax_enabled", true);
        asphalt_params.external_albedo = declare<std::string>("asphalt_external_albedo", "");
        asphalt_params.external_normal = declare<std::string>("asphalt_external_normal", "");
        asphalt_params.external_roughness = declare<std::string>("asphalt_external_roughness", "");

        if (assets_dir.empty()) {
            assets_dir = ament_index_cpp::get_package_share_directory("autofuture_sim");
        }

        image_pub = node.create_publisher<sensor_msgs::msg::Image>(image_topic, rclcpp::QoS(10));
        camera_info_pub = node.create_publisher<sensor_msgs::msg::CameraInfo>(
            camera_info_topic, rclcpp::QoS(rclcpp::KeepLast(1)).reliable().transient_local());

        odom_sub = node.create_subscription<nav_msgs::msg::Odometry>(
            odom_topic, rclcpp::QoS(10),
            [this](const nav_msgs::msg::Odometry::ConstSharedPtr msg) { onOdom(msg); });

        steer_sub = node.create_subscription<std_msgs::msg::Float64>(
            steer_topic, rclcpp::QoS(10),
            [this](const std_msgs::msg::Float64::ConstSharedPtr msg) { onSteering(msg); });

        const auto cones_qos = rclcpp::QoS(rclcpp::KeepLast(1)).reliable().transient_local();
        blue_cones_sub = node.create_subscription<geometry_msgs::msg::PoseArray>(
            blue_cones_topic, cones_qos,
            [this](const geometry_msgs::msg::PoseArray::ConstSharedPtr msg) { onCones(msg, 0); });
        yellow_cones_sub = node.create_subscription<geometry_msgs::msg::PoseArray>(
            yellow_cones_topic, cones_qos,
            [this](const geometry_msgs::msg::PoseArray::ConstSharedPtr msg) { onCones(msg, 1); });
        big_orange_cones_sub = node.create_subscription<geometry_msgs::msg::PoseArray>(
            big_orange_cones_topic, cones_qos,
            [this](const geometry_msgs::msg::PoseArray::ConstSharedPtr msg) { onCones(msg, 2); });
    }

    void onOdom(const nav_msgs::msg::Odometry::ConstSharedPtr& msg) {
        const auto& p = msg->pose.pose.position;
        const auto& o = msg->pose.pose.orientation;
        std::lock_guard<std::mutex> lock(mutex);
        latest_odom = std::make_pair(Vec3{p.x, p.y, p.z}, Quat{o.x, o.y, o.z, o.w});
    }

    void onSteering(const std_msgs::msg::Float64::ConstSharedPtr& msg) {
        std::lock_guard<std::mutex> lock(mutex);
        latest_steer = static_cast<float>(msg->data);
    }

    void onCones(const geometry_msgs::msg::PoseArray::ConstSharedPtr& msg, int type) {
        std::vector<autofuture_sim::TrafficCone> cones;
        cones.reserve(msg->poses.size());
        for (const auto& p : msg->poses) {
            autofuture_sim::TrafficCone c;
            c.x = static_cast<float>(p.position.x);
            c.y = static_cast<float>(p.position.y);
            c.type = type;
            cones.push_back(c);
        }
        std::lock_guard<std::mutex> lock(mutex);
        if (type == 0) {
            blue_cones = std::move(cones);
        } else if (type == 1) {
            yellow_cones = std::move(cones);
        } else {
            big_orange_cones = std::move(cones);
        }
    }

    sensor_msgs::msg::CameraInfo buildCameraInfo() const {
        const double fx = image_width / (2.0 * std::tan(fov_deg * kPi / 180.0 / 2.0));
        const double cx = image_width / 2.0;
        const double cy = image_height / 2.0;

        sensor_msgs::msg::CameraInfo msg;
        msg.header.frame_id = frame_id;
        msg.height = static_cast<uint32_t>(image_height);
        msg.width = static_cast<uint32_t>(image_width);
        msg.distortion_model = "plumb_bob";
        msg.d = {0.0, 0.0, 0.0, 0.0, 0.0};
        msg.k = {fx, 0.0, cx, 0.0, fx, cy, 0.0, 0.0, 1.0};
        msg.r = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
        msg.p = {fx, 0.0, cx, 0.0, 0.0, fx, cy, 0.0, 0.0, 0.0, 1.0, 0.0};
        msg.binning_x = 0;
        msg.binning_y = 0;
        msg.roi.x_offset = 0;
        msg.roi.y_offset = 0;
        msg.roi.height = 0;
        msg.roi.width = 0;
        msg.roi.do_rectify = false;
        return msg;
    }

    void publishCameraInfo(const rclcpp::Time& stamp) {
        auto msg = buildCameraInfo();
        msg.header.stamp = stamp;
        camera_info_pub->publish(msg);
    }

    void publishImage(const rclcpp::Time& stamp) {
        sensor_msgs::msg::Image msg;
        msg.header.stamp = stamp;
        msg.header.frame_id = frame_id;
        msg.height = static_cast<uint32_t>(image_height);
        msg.width = static_cast<uint32_t>(image_width);
        msg.encoding = "rgb8";
        msg.is_bigendian = 0;
        msg.step = static_cast<uint32_t>(image_width * 3);
        msg.data = rgb;
        image_pub->publish(msg);
        publishCameraInfo(stamp);
    }

    void renderLoop(autofuture_sim::BgfxRenderer& renderer) {
        const auto period = std::chrono::duration_cast<std::chrono::steady_clock::duration>(
            std::chrono::duration<double>(1.0 / kRenderRateHz));
        const int publish_every =
            std::max(1, static_cast<int>(std::llround(kRenderRateHz / publish_rate)));
        auto next = std::chrono::steady_clock::now();
        int frame_index = 0;
        std::vector<autofuture_sim::TrafficCone> cones_sent;
        bool first_frame_logged = false;

        auto waitNext = [&]() {
            const auto now = std::chrono::steady_clock::now();
            if (next > now) {
                std::this_thread::sleep_until(next);
            } else if (now - next > period * 4) {
                next = now;
            }
        };

        while (running.load() && rclcpp::ok()) {
            next += period;
            if (frame_hook) frame_hook();
            if (!running.load() || !rclcpp::ok()) break;

            std::optional<std::pair<Vec3, Quat>> odom;
            float steer = 0.0f;
            std::vector<autofuture_sim::TrafficCone> all_cones;
            {
                std::lock_guard<std::mutex> lock(mutex);
                odom = latest_odom;
                steer = latest_steer;
                all_cones.reserve(blue_cones.size() + yellow_cones.size() +
                                  big_orange_cones.size());
                all_cones.insert(all_cones.end(), blue_cones.begin(), blue_cones.end());
                all_cones.insert(all_cones.end(), yellow_cones.begin(), yellow_cones.end());
                all_cones.insert(all_cones.end(), big_orange_cones.begin(),
                                 big_orange_cones.end());
            }
            if (!odom) {
                waitNext();
                continue;
            }

            const bool publish = (frame_index % publish_every) == 0;
            ++frame_index;

            if (all_cones != cones_sent) {
                std::string err;
                if (!renderer.setCones(all_cones, &err)) {
                    RCLCPP_ERROR_THROTTLE(node.get_logger(), *node.get_clock(), 2000,
                                          "bgfx setCones failed: %s", err.c_str());
                    waitNext();
                    continue;
                }
                cones_sent = std::move(all_cones);
                RCLCPP_INFO(node.get_logger(), "Updated bgfx cone map: %zu cones",
                            cones_sent.size());
            }

            const autofuture_sim::CameraPose pose = makeCameraPose(
                odom->first, odom->second, camera_offset, camera_pitch_deg * kPi / 180.0);
            std::string err;
            if (!renderer.setVehiclePose(
                    static_cast<float>(odom->first[0]), static_cast<float>(odom->first[1]),
                    static_cast<float>(odom->first[2]), static_cast<float>(yawFromQuat(odom->second)),
                    &err)) {
                RCLCPP_ERROR_THROTTLE(node.get_logger(), *node.get_clock(), 2000,
                                      "bgfx setVehiclePose failed: %s", err.c_str());
                waitNext();
                continue;
            }
            if (!renderer.setSteering(steer, &err)) {
                RCLCPP_ERROR_THROTTLE(node.get_logger(), *node.get_clock(), 2000,
                                      "bgfx setSteering failed: %s", err.c_str());
                waitNext();
                continue;
            }

            const bool ok = publish ? renderer.render(pose, rgb.data(), rgb.size(), &err)
                                    : renderer.render(pose, nullptr, 0, &err);
            if (!ok) {
                RCLCPP_ERROR_THROTTLE(node.get_logger(), *node.get_clock(), 2000,
                                      "bgfx render failed: %s", err.c_str());
                waitNext();
                continue;
            }
            if (publish) {
                publishImage(node.now());
                if (!first_frame_logged) {
                    first_frame_logged = true;
                    RCLCPP_INFO(node.get_logger(), "Publishing bgfx camera frames (%dx%d RGB8) on %s",
                                image_width, image_height, image_pub->get_topic_name());
                }
            }
            waitNext();
        }
    }

    void run(std::promise<std::pair<bool, std::string>> promise) {
        auto renderer = std::make_unique<autofuture_sim::BgfxRenderer>();
        std::string err;
        if (!renderer->initialize(image_width, image_height, static_cast<float>(fov_deg),
                                  assets_dir, &err, asphalt_params,
                                  has_window ? &window : nullptr)) {
            promise.set_value({false, err});
            return;
        }
        promise.set_value({true, std::string()});
        renderLoop(*renderer);
        renderer->shutdown();
        renderer.reset();
    }

    void stop() {
        running.store(false);
        if (thread.joinable()) thread.join();
    }
};

CameraSensor::CameraSensor(rclcpp::Node& node, const std::string& param_prefix,
                           double default_publish_rate_hz)
    : impl_(std::make_unique<Impl>(node, param_prefix, default_publish_rate_hz)) {}

CameraSensor::~CameraSensor() {
    if (impl_) impl_->stop();
}

int CameraSensor::imageWidth() const { return impl_->image_width; }
int CameraSensor::imageHeight() const { return impl_->image_height; }

void CameraSensor::initialize(const autofuture_sim::NativeWindow* window) {
    if (impl_->initialized) {
        throw std::logic_error("CameraSensor already initialized");
    }
    if (window != nullptr && window->valid()) {
        impl_->window = *window;
        impl_->has_window = true;
    } else {
        impl_->has_window = false;
    }
    impl_->rgb.resize(static_cast<size_t>(impl_->image_width) * impl_->image_height * 3);
    impl_->publishCameraInfo(impl_->node.now());
    impl_->initialized = true;

    RCLCPP_INFO(impl_->node.get_logger(),
                "camera sensor ready: odom=%s image=%s camera_info=%s resolution=%dx%d "
                "fov=%.1fdeg rate=%.1fHz render=60Hz mode=%s asphalt(tile=%.2fm tex=%d "
                "depth=%.1fmm wet=%.2f sparkle=%.2f pom=%d) assets=%s",
                impl_->odom_topic.c_str(), impl_->image_topic.c_str(),
                impl_->camera_info_topic.c_str(), impl_->image_width, impl_->image_height,
                impl_->fov_deg, impl_->publish_rate,
                impl_->has_window ? "window" : "headless", impl_->asphalt_params.tile_meters,
                impl_->asphalt_params.texture_size, impl_->asphalt_params.parallax_depth_m * 1000.0,
                impl_->asphalt_params.wetness, impl_->asphalt_params.sparkle_strength,
                impl_->asphalt_params.parallax_enabled ? 1 : 0, impl_->assets_dir.c_str());
}

void CameraSensor::setFrameHook(std::function<void()> hook) {
    impl_->frame_hook = std::move(hook);
}

void CameraSensor::start() {
    if (!impl_->initialized) {
        throw std::logic_error("CameraSensor must be initialized before start");
    }
    if (impl_->thread.joinable()) return;
    impl_->running.store(true);
    std::promise<std::pair<bool, std::string>> promise;
    auto future = promise.get_future();
    impl_->thread = std::thread(&Impl::run, impl_.get(), std::move(promise));
    auto result = future.get();
    if (!result.first) {
        impl_->running.store(false);
        if (impl_->thread.joinable()) impl_->thread.join();
        throw std::runtime_error("bgfx renderer init failed: " + result.second);
    }
}

void CameraSensor::stop() {
    if (impl_) impl_->stop();
}

} // namespace racing