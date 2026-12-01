#include <rclcpp/rclcpp.hpp>

#include <geometry_msgs/msg/quaternion.hpp>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <geometry_msgs/msg/twist.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <std_msgs/msg/float64.hpp>
#include <tf2_ros/transform_broadcaster.h>

#include "autofuture_sim/msg/sim_map.hpp"
#include "vehicle_model.hpp"

#include <chrono>
#include <cmath>
#include <memory>
#include <mutex>
#include <string>

namespace {
double QuatToYaw(const geometry_msgs::msg::Quaternion & q) {
    const double siny_cosp = 2.0 * (q.w * q.z + q.x * q.y);
    const double cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z);
    return std::atan2(siny_cosp, cosy_cosp);
}
} // namespace

// 仿真底座 · 通信层（vehicle_dynamics_node）：
//   - 订阅控制指令 /controller/cmd（geometry_msgs/Twist，
//     linear.x=纵向加速度，angular.z=前轮转角；来自 racing_node）；
//   - 订阅 map_node 发布的完整地图 /map/sim_map（含地图哈希与 car_start），
//     地图变化或首次收到时采用新地图并把车辆位姿重置到起点；
//   - 100Hz 周期调用 VehicleModel::update 积分车辆运动学/动力学；
//   - 发布位姿真值 /sensor/odom（nav_msgs/Odometry），
//     供 planning_node / racing_node 闭环控制；
//   - 同时广播 TF world->base_link，供 RViz 单独调试使用。
//
// 职责边界：只承载算法与通信，不参与任何仿真渲染。
class VehicleDynamicsNode : public rclcpp::Node {
public:
    VehicleDynamicsNode() : Node("vehicle_dynamics_node") {
        declare_parameter<std::string>("map_topic", "/map/sim_map");

        state_.x = 0.0;
        state_.y = 0.0;
        state_.yaw = 0.0;
        state_.v_x = 0.0;
        state_.v_y = 0.0;
        state_.steering = 0.0;

        // 整车动力学参数：无默认值，实际值必须由 simulation.yaml 的
        // vehicle_dynamics_node 段注入；缺失时直接报错终止，避免静默兜底。
        // 仿真域与控制域解耦，固定值无需节点广播。
        const auto declare_double = [this](const std::string &name) {
            try {
                declare_parameter<double>(name);
                return get_parameter(name).as_double();
            } catch (const rclcpp::exceptions::ParameterUninitializedException &) {
                RCLCPP_ERROR(get_logger(),
                             "required parameter '%s' not set, "
                             "check autofuture_sim/config/simulation.yaml",
                             name.c_str());
                throw;
            }
        };
        // clang-format off
        param_.max_steer            = declare_double("max_steer");
        param_.inertia.m            = declare_double("mass");
        param_.inertia.g            = declare_double("gravity");
        param_.inertia.I_z          = declare_double("yaw_inertia");
        param_.kinematic.l          = declare_double("wheelbase");
        param_.kinematic.w_front    = declare_double("front_weight_ratio");
        param_.kinematic.axle_width = declare_double("axle_width");
        param_.tire.B               = declare_double("tire_B");
        param_.tire.C               = declare_double("tire_C");
        param_.tire.D               = declare_double("tire_D");
        param_.tire.E               = declare_double("tire_E");
        param_.aero.c_down          = declare_double("aero_downforce");
        param_.aero.c_drag          = declare_double("aero_drag");
        param_.input_ranges.acc.min = declare_double("acc_min");
        param_.input_ranges.acc.max = declare_double("acc_max");
        // clang-format on
        param_.update_derived();

        odom_pub_ = create_publisher<nav_msgs::msg::Odometry>(
            "/sensor/odom", 10);
        steering_pub_ = create_publisher<std_msgs::msg::Float64>(
            "/sensor/steering", 10);
        cmd_sub_ = create_subscription<geometry_msgs::msg::Twist>(
            "/controller/cmd", 10,
            [this](const geometry_msgs::msg::Twist::SharedPtr msg) {
                std::lock_guard<std::mutex> lock(cmd_mutex_);
                latest_cmd_.accel = msg->linear.x;
                latest_cmd_.steering = msg->angular.z;
            });
        map_sub_ = create_subscription<autofuture_sim::msg::SimMap>(
            get_parameter("map_topic").as_string(),
            rclcpp::QoS(rclcpp::KeepLast(1)).reliable().transient_local(),
            [this](const autofuture_sim::msg::SimMap::ConstSharedPtr msg) {
                OnMap(msg);
            });
        tf_ = std::make_unique<tf2_ros::TransformBroadcaster>(*this);

        // 100Hz 积分周期
        timer_ = create_wall_timer(
            std::chrono::milliseconds(10), [this] { Step(); });

        RCLCPP_INFO(get_logger(), "vehicle_dynamics_node ready: init=%.2f %.2f %.2f",
                    state_.x, state_.y, state_.yaw);
    }

private:
    void OnMap(const autofuture_sim::msg::SimMap::ConstSharedPtr msg) {
        if (has_map_ && msg->hash == map_hash_) {
            return;
        }

        has_map_ = true;
        map_hash_ = msg->hash;
        current_map_ = *msg;
        RCLCPP_INFO(get_logger(),
                    "adopted map from map_node: hash=%s cones=%zu/%zu/%zu",
                    map_hash_.c_str(), msg->blue_cones.poses.size(),
                    msg->yellow_cones.poses.size(),
                    msg->big_orange_cones.poses.size());

        const double yaw = QuatToYaw(msg->start.orientation);
        {
            std::lock_guard<std::mutex> lock(cmd_mutex_);
            latest_cmd_ = ControlCommand{0.0, 0.0};
        }
        state_.x = msg->start.position.x;
        state_.y = msg->start.position.y;
        state_.yaw = yaw;
        state_.v_x = 0.0;
        state_.v_y = 0.0;
        state_.r_z = 0.0;
        state_.steering = 0.0;
        RCLCPP_INFO(get_logger(),
                    "reset vehicle pose to map start: x=%.3f y=%.3f yaw=%.3f",
                    state_.x, state_.y, state_.yaw);
    }

    void Step() {
        ControlCommand cmd{0.0, 0.0}; {
            std::lock_guard<std::mutex> lock(cmd_mutex_);
            cmd = latest_cmd_;
        }

        constexpr double dt = 0.01;
        VehicleModel::update(param_, state_, cmd, dt);

        nav_msgs::msg::Odometry odom;
        odom.header.stamp = now();
        odom.header.frame_id = "world";
        odom.child_frame_id = "base_link";
        odom.pose.pose.position.x = state_.x;
        odom.pose.pose.position.y = state_.y;
        odom.pose.pose.position.z = 0.0;
        odom.pose.pose.orientation.x = 0.0;
        odom.pose.pose.orientation.y = 0.0;
        odom.pose.pose.orientation.z = std::sin(state_.yaw * 0.5);
        odom.pose.pose.orientation.w = std::cos(state_.yaw * 0.5);
        odom.twist.twist.linear.x = state_.v_x;
        odom.twist.twist.linear.y = state_.v_y;
        odom.twist.twist.angular.z = state_.r_z;
        odom_pub_->publish(odom);

        std_msgs::msg::Float64 steering;
        steering.data = state_.steering;
        steering_pub_->publish(steering);

        geometry_msgs::msg::TransformStamped tf;
        tf.header = odom.header;
        tf.child_frame_id = odom.child_frame_id;
        tf.transform.translation.x = odom.pose.pose.position.x;
        tf.transform.translation.y = odom.pose.pose.position.y;
        tf.transform.translation.z = odom.pose.pose.position.z;
        tf.transform.rotation = odom.pose.pose.orientation;
        tf_->sendTransform(tf);
    }

    Param param_;
    State state_;

    std::mutex cmd_mutex_;
    ControlCommand latest_cmd_{0.0, 0.0};

    bool has_map_ = false;
    std::string map_hash_;
    autofuture_sim::msg::SimMap current_map_;

    rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr odom_pub_;
    rclcpp::Publisher<std_msgs::msg::Float64>::SharedPtr steering_pub_;
    rclcpp::Subscription<geometry_msgs::msg::Twist>::SharedPtr cmd_sub_;
    rclcpp::Subscription<autofuture_sim::msg::SimMap>::SharedPtr map_sub_;
    std::unique_ptr<tf2_ros::TransformBroadcaster> tf_;
    rclcpp::TimerBase::SharedPtr timer_;
};

int main(int argc, char **argv) {
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<VehicleDynamicsNode>());
    rclcpp::shutdown();
    return 0;
}