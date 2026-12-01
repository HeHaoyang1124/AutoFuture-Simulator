#include "lidar_sensor.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <future>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <ament_index_cpp/get_package_share_directory.hpp>
#include <geometry_msgs/msg/pose_array.hpp>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/msg/point_field.hpp>
#include <tf2_ros/static_transform_broadcaster.h>

#include <gz/math/Pose3.hh>
#include <gz/math/Quaternion.hh>
#include <gz/math/Vector3.hh>

#include "PointCloudRenderer.hpp"
#include "mesh_generator.hpp"

namespace {

std::string ResolvePath(const std::string& path, const std::string& share_dir,
                        const std::initializer_list<std::string>& subdirs = {}) {
    namespace fs = std::filesystem;
    if (path.empty()) return {};
    const fs::path given(path);
    if (given.is_absolute()) return path;
    if (fs::exists(given)) return fs::absolute(given).string();
    for (const auto& sub : subdirs) {
        const fs::path candidate = fs::path(share_dir) / sub / given;
        if (fs::exists(candidate)) return fs::absolute(candidate).string();
    }
    const fs::path candidate = fs::path(share_dir) / given;
    if (fs::exists(candidate)) return fs::absolute(candidate).string();
    return path;
}

gz::math::Pose3d PoseFromMsg(const geometry_msgs::msg::Pose& pose) {
    const double w = pose.orientation.w;
    const double x = pose.orientation.x;
    const double y = pose.orientation.y;
    const double z = pose.orientation.z;
    const double norm_sq = w * w + x * x + y * y + z * z;
    gz::math::Quaterniond q(1.0, 0.0, 0.0, 0.0);
    if (norm_sq > 1e-18) {
        q = gz::math::Quaterniond(w, x, y, z).Normalized();
    }
    return gz::math::Pose3d(
        gz::math::Vector3d(pose.position.x, pose.position.y, pose.position.z), q);
}

bool PosesEqual(const std::vector<gz::math::Pose3d>& a,
                const std::vector<gz::math::Pose3d>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!a[i].Pos().Equal(b[i].Pos(), 1e-4)) return false;
        if (!a[i].Rot().Equal(b[i].Rot(), 1e-4)) return false;
    }
    return true;
}

} // namespace

namespace racing {

struct LidarSensor::Impl {
    rclcpp::Node& node;
    std::string prefix;

    gz::math::Pose3d relative_pose;
    int hz_samples = 0;
    int vt_samples = 0;
    double hz_min_angle = 0.0;
    double hz_max_angle = 0.0;
    double vt_min_angle = 0.0;
    double vt_max_angle = 0.0;
    double range_min = 0.0;
    double range_max = 0.0;
    double update_rate = 10.0;
    double max_intensity = 255.0;
    double position_noise_std = 0.0;
    double intensity_noise_std = 0.0;
    std::string frame_id;
    std::string output_topic;
    std::string viz_topic;
    std::string shader_dir;
    std::string channel_table_path;
    std::string odom_topic;
    std::string blue_topic;
    std::string yellow_topic;
    std::string big_orange_topic;

    blgz::PlaneRenderable ground_plane;
    std::vector<blgz::Vertex> blue_cone_vertices;
    std::vector<blgz::Vertex> yellow_cone_vertices;
    std::vector<blgz::Vertex> big_orange_cone_vertices;
    RenderParams render_params;

    std::mutex mutex;
    std::vector<gz::math::Pose3d> blue_cones;
    std::vector<gz::math::Pose3d> yellow_cones;
    std::vector<gz::math::Pose3d> big_orange_cones;
    bool blue_map_received = false;
    bool yellow_map_received = false;
    bool big_orange_map_received = false;
    bool scene_dirty = true;
    gz::math::Pose3d base_pose;
    rclcpp::Time odom_stamp;
    bool have_odom = false;

    std::vector<float> point_cloud_buffer;
    bool initialized = false;
    std::atomic<bool> running{false};
    std::thread thread;

    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr points_pub;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr viz_pub;
    rclcpp::Subscription<geometry_msgs::msg::PoseArray>::SharedPtr blue_sub;
    rclcpp::Subscription<geometry_msgs::msg::PoseArray>::SharedPtr yellow_sub;
    rclcpp::Subscription<geometry_msgs::msg::PoseArray>::SharedPtr big_orange_sub;
    rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub;
    std::shared_ptr<tf2_ros::StaticTransformBroadcaster> static_tf_broadcaster;

    template <typename T>
    T declare(const std::string& name, const T& def) {
        return node.declare_parameter<T>(prefix + name, def);
    }

    Impl(rclcpp::Node& n, const std::string& p) : node(n), prefix(p) {
        const double relative_x = declare<double>("relative_x", 0.0);
        const double relative_y = declare<double>("relative_y", 0.0);
        const double relative_z = declare<double>("relative_z", 0.5);
        const double relative_roll = declare<double>("relative_roll", 0.0);
        const double relative_pitch = declare<double>("relative_pitch", 0.0);
        const double relative_yaw = declare<double>("relative_yaw", 0.0);
        relative_pose = gz::math::Pose3d(
            gz::math::Vector3d(relative_x, relative_y, relative_z),
            gz::math::Quaterniond(relative_roll, relative_pitch, relative_yaw));

        hz_samples = declare<int>("hz_samples", 1200);
        vt_samples = declare<int>("vt_samples", 128);
        hz_min_angle = declare<double>("hz_min_angle", -1.347197551);
        hz_max_angle = declare<double>("hz_max_angle", 1.347197551);
        vt_min_angle = declare<double>("vt_min_angle", -0.221657);
        vt_max_angle = declare<double>("vt_max_angle", 0.221657);
        range_min = declare<double>("range_min", 0.1);
        range_max = declare<double>("range_max", 1000.0);
        update_rate = declare<double>("update_rate", 10.0);
        max_intensity = declare<double>("max_intensity", 255.0);
        position_noise_std = declare<double>("position_noise_std", 0.02);
        intensity_noise_std = declare<double>("intensity_noise_std", 0.10);
        frame_id = declare<std::string>("frame_id", "rslidar");
        output_topic = declare<std::string>("output_topic", "/lidar/points");
        viz_topic = declare<std::string>("viz_topic", "/lidar/viz/points");

        odom_topic = declare<std::string>("odom_topic", "/sensor/odom");
        blue_topic = declare<std::string>("blue_cones_topic", "/map/blue_cones");
        yellow_topic = declare<std::string>("yellow_cones_topic", "/map/yellow_cones");
        big_orange_topic =
            declare<std::string>("big_orange_cones_topic", "/map/big_orange_cones");
        const std::string shader_dir_param = declare<std::string>("shader_dir", "");
        const std::string channel_table_file =
            declare<std::string>("channel_table_file", "AT128_channel.lut.exr");
        const std::string blue_mesh_param =
            declare<std::string>("blue_cone_mesh", "models/blue_cone.glb");
        const std::string yellow_mesh_param =
            declare<std::string>("yellow_cone_mesh", "models/yellow_cone.glb");
        const std::string big_orange_mesh_param =
            declare<std::string>("big_orange_cone_mesh", "models/big_orange_cone.glb");
        const double ground_size_x = declare<double>("ground_size_x", 60.0);
        const double ground_size_y = declare<double>("ground_size_y", 40.0);
        const double ground_z = declare<double>("ground_z", 0.0);
        const double ground_reflectance = declare<double>("ground_reflectance", 0.3);

        if (hz_samples <= 0 || vt_samples <= 0) {
            throw std::runtime_error("hz_samples and vt_samples must be positive");
        }
        if (!(update_rate > 0.0)) {
            throw std::runtime_error("update_rate must be positive");
        }
        if (!(hz_max_angle > hz_min_angle) || !(vt_max_angle > vt_min_angle)) {
            throw std::runtime_error("lidar angle ranges are invalid");
        }
        if (!(range_max > range_min)) {
            throw std::runtime_error("range_max must be greater than range_min");
        }

        const std::string share_dir =
            ament_index_cpp::get_package_share_directory("autofuture_sim");
        shader_dir = shader_dir_param.empty()
                         ? (share_dir + "/shader")
                         : ResolvePath(shader_dir_param, share_dir);
        channel_table_path = ResolvePath(channel_table_file, share_dir, {"lidar"});
        const std::string blue_mesh_path = ResolvePath(blue_mesh_param, share_dir);
        const std::string yellow_mesh_path = ResolvePath(yellow_mesh_param, share_dir);
        const std::string big_orange_mesh_path = ResolvePath(big_orange_mesh_param, share_dir);

        blue_cone_vertices = blgz::LoadMeshVertices(blue_mesh_path);
        if (blue_cone_vertices.empty()) {
            throw std::runtime_error("failed to load blue cone mesh: " + blue_mesh_path);
        }
        yellow_cone_vertices = blgz::LoadMeshVertices(yellow_mesh_path);
        if (yellow_cone_vertices.empty()) {
            throw std::runtime_error("failed to load yellow cone mesh: " + yellow_mesh_path);
        }
        big_orange_cone_vertices = blgz::LoadMeshVertices(big_orange_mesh_path);
        if (big_orange_cone_vertices.empty()) {
            throw std::runtime_error("failed to load big orange cone mesh: " +
                                     big_orange_mesh_path);
        }

        ground_plane = blgz::PlaneRenderable{
            .pose = gz::math::Pose3d(0.0, 0.0, ground_z, 0.0, 0.0, 0.0),
            .normal = {0.0f, 0.0f, 1.0f},
            .axis_u = {1.0f, 0.0f, 0.0f},
            .axis_v = {0.0f, 1.0f, 0.0f},
            .half_size = {static_cast<float>(ground_size_x * 0.5),
                          static_cast<float>(ground_size_y * 0.5)},
            .reflectance = static_cast<float>(ground_reflectance),
        };

        render_params.width = hz_samples;
        render_params.height = vt_samples;
        render_params.hz_min = hz_min_angle;
        render_params.hz_max = hz_max_angle;
        render_params.vt_min = vt_min_angle;
        render_params.vt_max = vt_max_angle;
        render_params.range_min = range_min;
        render_params.range_max = range_max;
        render_params.position_noise_std = position_noise_std;
        render_params.intensity_noise_std = intensity_noise_std;
        render_params.shader_dir = shader_dir;
        render_params.channel_table_path = channel_table_path;

        point_cloud_buffer.resize(
            static_cast<size_t>(hz_samples) * static_cast<size_t>(vt_samples) * 4);

        points_pub = node.create_publisher<sensor_msgs::msg::PointCloud2>(
            output_topic, rclcpp::SensorDataQoS());
        viz_pub = node.create_publisher<sensor_msgs::msg::PointCloud2>(
            viz_topic, rclcpp::QoS(rclcpp::KeepLast(1)).reliable().durability_volatile());

        const auto map_qos =
            rclcpp::QoS(rclcpp::KeepLast(1)).reliable().transient_local();
        blue_sub = node.create_subscription<geometry_msgs::msg::PoseArray>(
            blue_topic, map_qos,
            [this](const geometry_msgs::msg::PoseArray::ConstSharedPtr msg) {
                OnMapCones(msg, 0);
            });
        yellow_sub = node.create_subscription<geometry_msgs::msg::PoseArray>(
            yellow_topic, map_qos,
            [this](const geometry_msgs::msg::PoseArray::ConstSharedPtr msg) {
                OnMapCones(msg, 1);
            });
        big_orange_sub = node.create_subscription<geometry_msgs::msg::PoseArray>(
            big_orange_topic, map_qos,
            [this](const geometry_msgs::msg::PoseArray::ConstSharedPtr msg) {
                OnMapCones(msg, 2);
            });
        odom_sub = node.create_subscription<nav_msgs::msg::Odometry>(
            odom_topic, rclcpp::QoS(10),
            [this](const nav_msgs::msg::Odometry::ConstSharedPtr msg) {
                OnOdom(msg);
            });
    }

    void PublishStaticTf() {
        static_tf_broadcaster =
            std::make_shared<tf2_ros::StaticTransformBroadcaster>(node);
        geometry_msgs::msg::TransformStamped tf;
        tf.header.stamp = node.now();
        tf.header.frame_id = "base_link";
        tf.child_frame_id = frame_id;

        const auto& pos = relative_pose.Pos();
        const auto& rot = relative_pose.Rot();
        tf.transform.translation.x = pos.X();
        tf.transform.translation.y = pos.Y();
        tf.transform.translation.z = pos.Z();
        tf.transform.rotation.x = rot.X();
        tf.transform.rotation.y = rot.Y();
        tf.transform.rotation.z = rot.Z();
        tf.transform.rotation.w = rot.W();
        static_tf_broadcaster->sendTransform(tf);
    }

    void OnOdom(const nav_msgs::msg::Odometry::ConstSharedPtr& msg) {
        const gz::math::Pose3d pose = PoseFromMsg(msg->pose.pose);
        const rclcpp::Time stamp(msg->header.stamp, node.get_clock()->get_clock_type());
        std::lock_guard<std::mutex> lock(mutex);
        base_pose = pose;
        odom_stamp = stamp;
        have_odom = true;
    }

    void OnMapCones(const geometry_msgs::msg::PoseArray::ConstSharedPtr& msg,
                    const int type) {
        std::vector<gz::math::Pose3d> poses;
        poses.reserve(msg->poses.size());
        for (const auto& pose : msg->poses) {
            poses.push_back(PoseFromMsg(pose));
        }
        std::lock_guard<std::mutex> lock(mutex);
        std::vector<gz::math::Pose3d>* target = &big_orange_cones;
        bool* received = &big_orange_map_received;
        if (type == 0) {
            target = &blue_cones;
            received = &blue_map_received;
        } else if (type == 1) {
            target = &yellow_cones;
            received = &yellow_map_received;
        }
        if (!*received || !PosesEqual(poses, *target)) {
            *target = std::move(poses);
            scene_dirty = true;
        }
        *received = true;
    }

    void UploadCurrentScene(blgz::PointCloudRenderer& renderer,
                            const std::vector<gz::math::Pose3d>& blue,
                            const std::vector<gz::math::Pose3d>& yellow,
                            const std::vector<gz::math::Pose3d>& big_orange) {
        std::vector<blgz::PlaneRenderable> planes{ground_plane};
        std::vector<blgz::MeshRenderable> meshes;
        if (!blue.empty()) {
            meshes.push_back(blgz::MeshRenderable{.vertices = blue_cone_vertices,
                                                  .instances = blue});
        }
        if (!yellow.empty()) {
            meshes.push_back(blgz::MeshRenderable{.vertices = yellow_cone_vertices,
                                                  .instances = yellow});
        }
        if (!big_orange.empty()) {
            meshes.push_back(blgz::MeshRenderable{.vertices = big_orange_cone_vertices,
                                                  .instances = big_orange});
        }
        renderer.UploadScene(planes, std::move(meshes));
    }

    void PublishPointCloud(const rclcpp::Time& stamp) {
        const size_t total_points =
            static_cast<size_t>(hz_samples) * static_cast<size_t>(vt_samples);
        if (point_cloud_buffer.size() != total_points * 4) return;

        sensor_msgs::msg::PointCloud2 msg;
        msg.header.stamp = stamp;
        msg.header.frame_id = frame_id;
        msg.height = 1;
        msg.width = 0;
        msg.is_bigendian = false;
        msg.point_step = 16;
        msg.row_step = 0;
        msg.is_dense = true;

        auto add_field = [&msg](const char* name, const uint32_t offset) {
            sensor_msgs::msg::PointField field;
            field.name = name;
            field.offset = offset;
            field.datatype = sensor_msgs::msg::PointField::FLOAT32;
            field.count = 1;
            msg.fields.push_back(field);
        };
        add_field("x", 0);
        add_field("y", 4);
        add_field("z", 8);
        add_field("intensity", 12);

        const char* src = reinterpret_cast<const char*>(point_cloud_buffer.data());
        msg.data.resize(total_points * msg.point_step);

        size_t valid_points = 0;
        for (size_t i = 0; i < total_points; ++i) {
            const float* point = reinterpret_cast<const float*>(src + i * msg.point_step);
            if (point[3] == 0.0f) continue;
            std::memcpy(msg.data.data() + valid_points * msg.point_step, point,
                        msg.point_step);
            ++valid_points;
        }

        msg.data.resize(valid_points * msg.point_step);
        msg.height = static_cast<uint32_t>(valid_points);
        msg.width = 1;
        msg.row_step = msg.point_step;

        points_pub->publish(msg);
        viz_pub->publish(msg);
        RCLCPP_INFO_ONCE(node.get_logger(),
                         "publishing lidar point cloud (%zu valid points) to %s and %s",
                         valid_points, output_topic.c_str(), viz_topic.c_str());
    }

    void renderLoop(blgz::PointCloudRenderer& renderer) {
        const auto period = std::chrono::duration_cast<std::chrono::steady_clock::duration>(
            std::chrono::duration<double>(1.0 / update_rate));
        auto next = std::chrono::steady_clock::now();
        uint32_t frame_counter = 0;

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

            bool ready = false;
            bool dirty = false;
            gz::math::Pose3d base;
            rclcpp::Time stamp;
            std::vector<gz::math::Pose3d> blue;
            std::vector<gz::math::Pose3d> yellow;
            std::vector<gz::math::Pose3d> big_orange;
            {
                std::lock_guard<std::mutex> lock(mutex);
                ready = have_odom && blue_map_received && yellow_map_received &&
                        big_orange_map_received;
                if (ready) {
                    dirty = scene_dirty;
                    base = base_pose;
                    stamp = odom_stamp;
                    if (dirty) {
                        blue = blue_cones;
                        yellow = yellow_cones;
                        big_orange = big_orange_cones;
                    }
                }
            }
            if (!ready) {
                RCLCPP_WARN_THROTTLE(node.get_logger(), *node.get_clock(), 5000,
                                     "waiting for odom and map cones before rendering lidar points");
                waitNext();
                continue;
            }
            if (dirty) {
                UploadCurrentScene(renderer, blue, yellow, big_orange);
                std::lock_guard<std::mutex> lock(mutex);
                scene_dirty = false;
            }

            const gz::math::Pose3d lidar_pose = base * relative_pose;
            renderer.RenderScene(lidar_pose, max_intensity, frame_counter++);
            renderer.ReadRenderResultInto(point_cloud_buffer, hz_samples, vt_samples);
            PublishPointCloud(stamp);
            waitNext();
        }
    }

    void run(std::promise<std::pair<bool, std::string>> promise) {
        auto renderer = std::make_unique<blgz::PointCloudRenderer>();
        if (!renderer->Init(render_params)) {
            promise.set_value({false, "failed to initialize point cloud renderer"});
            return;
        }
        promise.set_value({true, std::string()});
        renderLoop(*renderer);
        renderer.reset();
    }

    void stop() {
        running.store(false);
        if (thread.joinable()) thread.join();
    }
};

LidarSensor::LidarSensor(rclcpp::Node& node, const std::string& param_prefix)
    : impl_(std::make_unique<Impl>(node, param_prefix)) {}

LidarSensor::~LidarSensor() {
    if (impl_) impl_->stop();
}

void LidarSensor::initialize() {
    if (impl_->initialized) {
        throw std::logic_error("LidarSensor already initialized");
    }
    impl_->PublishStaticTf();
    impl_->initialized = true;
    RCLCPP_INFO(impl_->node.get_logger(),
                "lidar ready: %dx%d @ %.1f Hz, rel=(%.3f, %.3f, %.3f, %.3f, %.3f, %.3f), "
                "odom=%s, map=[%s, %s, %s], output=%s, viz=%s, frame=%s",
                impl_->hz_samples, impl_->vt_samples, impl_->update_rate,
                impl_->relative_pose.Pos().X(), impl_->relative_pose.Pos().Y(),
                impl_->relative_pose.Pos().Z(), impl_->relative_pose.Rot().Roll(),
                impl_->relative_pose.Rot().Pitch(), impl_->relative_pose.Rot().Yaw(),
                impl_->odom_topic.c_str(), impl_->blue_topic.c_str(),
                impl_->yellow_topic.c_str(), impl_->big_orange_topic.c_str(),
                impl_->output_topic.c_str(), impl_->viz_topic.c_str(),
                impl_->frame_id.c_str());
}

void LidarSensor::start() {
    if (!impl_->initialized) {
        throw std::logic_error("LidarSensor must be initialized before start");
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
        throw std::runtime_error(result.second);
    }
}

void LidarSensor::stop() {
    if (impl_) impl_->stop();
}

} // namespace racing