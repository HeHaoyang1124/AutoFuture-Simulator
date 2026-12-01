#include <rclcpp/rclcpp.hpp>

#include <geometry_msgs/msg/pose.hpp>
#include <geometry_msgs/msg/pose_array.hpp>
#include "autofuture_sim/msg/sim_map.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

// 锥桶（世界坐标系）。仿真底座的 map 通信层自带文件解析，避免反向
// 依赖业务层的 slam 模块，保持"业务逻辑在 ROS2 节点、仿真渲染与业务解耦"
// 的架构边界。
struct MapRow {
    std::string tag;
    double x = 0.0;
    double y = 0.0;
    double direction = 0.0;
    double x_variance = 0.0;
    double y_variance = 0.0;
    double xy_covariance = 0.0;
};

struct MapData {
    std::vector<MapRow> rows;
    std::vector<MapRow> cones;
    double start_x = 0.0;
    double start_y = 0.0;
    double start_yaw = 0.0;
    std::string hash;
};

static std::string trim(const std::string & s) {
    const auto first = s.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) {
        return {};
    }
    const auto last = s.find_last_not_of(" \t\r\n");
    return s.substr(first, last - first + 1);
}

static std::vector<std::string> split_csv(const std::string & line) {
    std::vector<std::string> fields;
    std::string field;
    std::istringstream iss(line);
    while (std::getline(iss, field, ',')) {
        fields.push_back(trim(field));
    }
    if (!line.empty() && line.back() == ',') {
        fields.emplace_back();
    }
    return fields;
}

static bool parse_double(const std::string & text, double & value) {
    try {
        std::size_t pos = 0;
        const double parsed = std::stod(text, &pos);
        if (pos != text.size()) {
            return false;
        }
        value = parsed;
        return true;
    } catch (const std::exception &) {
        return false;
    }
}

static std::string compute_hash(const std::vector<MapRow> & rows) {
    std::vector<MapRow> sorted = rows;
    std::sort(sorted.begin(), sorted.end(),
              [](const MapRow & a, const MapRow & b) {
                  if (a.tag != b.tag) return a.tag < b.tag;
                  if (a.x != b.x) return a.x < b.x;
                  if (a.y != b.y) return a.y < b.y;
                  if (a.direction != b.direction) return a.direction < b.direction;
                  if (a.x_variance != b.x_variance) return a.x_variance < b.x_variance;
                  if (a.y_variance != b.y_variance) return a.y_variance < b.y_variance;
                  return a.xy_covariance < b.xy_covariance;
              });

    std::ostringstream canonical;
    canonical << std::setprecision(15);
    for (const auto & r : sorted) {
        canonical << r.tag << '|' << r.x << '|' << r.y << '|' << r.direction
                  << '|' << r.x_variance << '|' << r.y_variance << '|'
                  << r.xy_covariance << '\n';
    }
    const std::string data = canonical.str();

    uint64_t hash = 1469598103934665603ULL;
    for (const unsigned char c : data) {
        hash ^= static_cast<uint64_t>(c);
        hash *= 1099511628211ULL;
    }
    std::ostringstream hex;
    hex << std::hex << std::setw(16) << std::setfill('0') << hash;
    return hex.str();
}

// 读取锥桶地图 CSV（列：tag,x,y,direction,x_variance,y_variance,xy_covariance），
// 同时兼容旧的 txt 格式（每行 "<color> <x> <y>"，# 开头为注释）。
static MapData load_map(const std::string & path) {
    MapData map;
    std::ifstream file(path);
    if (!file.is_open()) {
        return map;
    }

    std::string line;
    while (std::getline(file, line)) {
        line = trim(line);
        if (line.empty() || line[0] == '#') {
            continue;
        }

        MapRow row;
        if (line.find(',') != std::string::npos) {
            const auto fields = split_csv(line);
            if (fields.size() < 3) {
                continue;
            }
            row.tag = fields[0];
            if (row.tag.empty() || row.tag == "tag") {
                continue;
            }
            if (!parse_double(fields[1], row.x) || !parse_double(fields[2], row.y)) {
                continue;
            }
            if (fields.size() > 3 && !fields[3].empty()) {
                parse_double(fields[3], row.direction);
            }
            if (fields.size() > 4 && !fields[4].empty()) {
                parse_double(fields[4], row.x_variance);
            }
            if (fields.size() > 5 && !fields[5].empty()) {
                parse_double(fields[5], row.y_variance);
            }
            if (fields.size() > 6 && !fields[6].empty()) {
                parse_double(fields[6], row.xy_covariance);
            }
        } else {
            std::istringstream iss(line);
            if (!(iss >> row.tag >> row.x >> row.y)) {
                continue;
            }
        }

        map.rows.push_back(row);
        if (row.tag == "car_start") {
            map.start_x = row.x;
            map.start_y = row.y;
            map.start_yaw = row.direction;
        } else {
            map.cones.push_back(row);
        }
    }

    if (!map.rows.empty()) {
        map.hash = compute_hash(map.rows);
    }
    return map;
}

static geometry_msgs::msg::Pose make_pose(double x, double y, double yaw) {
    geometry_msgs::msg::Pose pose;
    pose.position.x = x;
    pose.position.y = y;
    pose.position.z = 0.0;
    pose.orientation.x = 0.0;
    pose.orientation.y = 0.0;
    pose.orientation.z = std::sin(yaw * 0.5);
    pose.orientation.w = std::cos(yaw * 0.5);
    return pose;
}

// 仿真底座 · 地图通信层（map_node）：
//   - 读取锥桶地图 CSV（含蓝/黄/大橙锥桶与 car_start）；
//   - 按颜色拆分蓝/黄/大橙三组锥桶，并同时发布完整地图消息（含地图哈希与
//     car_start 起点位姿）；
//   - 10Hz 周期发布 geometry_msgs/PoseArray（/map/blue_cones、
//     /map/yellow_cones、/map/big_orange_cones）与
//     autofuture_sim/SimMap（/map/sim_map），供雷达/相机/动力学等节点消费。
//
// 职责边界：只承载地图数据读取与发布，不参与任何仿真渲染。
class MapNode : public rclcpp::Node {
public:
    MapNode() : Node("map_node") {
        declare_parameter<std::string>("map_csv", "");
        declare_parameter<std::string>("cones_txt", "");
        declare_parameter<double>("rate", 10.0);
        declare_parameter<std::string>("blue_topic", "/map/blue_cones");
        declare_parameter<std::string>("yellow_topic", "/map/yellow_cones");
        declare_parameter<std::string>("big_orange_topic", "/map/big_orange_cones");
        declare_parameter<std::string>("map_topic", "/map/sim_map");

        map_csv_ = get_parameter("map_csv").as_string();
        if (map_csv_.empty()) {
            map_csv_ = get_parameter("cones_txt").as_string();
        }
        const double rate = get_parameter("rate").as_double();

        // transient_local：后启动的订阅者也能拿到最新一帧地图
        const auto map_qos = rclcpp::QoS(rclcpp::KeepLast(1)).reliable().transient_local();
        blue_pub_ = create_publisher<geometry_msgs::msg::PoseArray>(
            get_parameter("blue_topic").as_string(), map_qos);
        yellow_pub_ = create_publisher<geometry_msgs::msg::PoseArray>(
            get_parameter("yellow_topic").as_string(), map_qos);
        big_orange_pub_ = create_publisher<geometry_msgs::msg::PoseArray>(
            get_parameter("big_orange_topic").as_string(), map_qos);
        map_pub_ = create_publisher<autofuture_sim::msg::SimMap>(
            get_parameter("map_topic").as_string(), map_qos);

        const int period_ms = std::max(
            1, static_cast<int>(std::lround(1000.0 / std::max(rate, 1e-3))));
        timer_ = create_wall_timer(
            std::chrono::milliseconds(period_ms), [this]() { publish_map(); });

        RCLCPP_INFO(get_logger(), "map_node ready: '%s' @ %.1f Hz",
                    map_csv_.c_str(), rate);
    }

private:
    void publish_map() {
        const auto map = load_map(map_csv_);
        if (map.rows.empty()) {
            RCLCPP_WARN_ONCE(get_logger(), "no map data read from '%s'",
                             map_csv_.c_str());
            return;
        }

        const auto stamp = now();
        geometry_msgs::msg::PoseArray blue;
        geometry_msgs::msg::PoseArray yellow;
        geometry_msgs::msg::PoseArray big_orange;
        blue.header.stamp = stamp;
        blue.header.frame_id = "world";
        yellow.header.stamp = stamp;
        yellow.header.frame_id = "world";
        big_orange.header.stamp = stamp;
        big_orange.header.frame_id = "world";

        for (const auto & c : map.cones) {
            const auto pose = make_pose(c.x, c.y, c.direction);
            if (c.tag == "blue") {
                blue.poses.push_back(pose);
            } else if (c.tag == "yellow") {
                yellow.poses.push_back(pose);
            } else if (c.tag == "big_orange") {
                big_orange.poses.push_back(pose);
            }
        }

        autofuture_sim::msg::SimMap sim_map;
        sim_map.header.stamp = stamp;
        sim_map.header.frame_id = "world";
        sim_map.hash = map.hash;
        sim_map.start = make_pose(map.start_x, map.start_y, map.start_yaw);
        sim_map.blue_cones = blue;
        sim_map.yellow_cones = yellow;
        sim_map.big_orange_cones = big_orange;

        map_pub_->publish(sim_map);
        blue_pub_->publish(blue);
        yellow_pub_->publish(yellow);
        big_orange_pub_->publish(big_orange);

        if (map.hash != last_hash_) {
            last_hash_ = map.hash;
            RCLCPP_INFO(get_logger(),
                        "publishing map hash=%s: %zu blue + %zu yellow + "
                        "%zu big_orange cones, start=(%.2f, %.2f, %.2f)",
                        map.hash.c_str(), blue.poses.size(),
                        yellow.poses.size(), big_orange.poses.size(),
                        map.start_x, map.start_y, map.start_yaw);
        }
    }

    std::string map_csv_;
    std::string last_hash_;
    rclcpp::Publisher<geometry_msgs::msg::PoseArray>::SharedPtr blue_pub_;
    rclcpp::Publisher<geometry_msgs::msg::PoseArray>::SharedPtr yellow_pub_;
    rclcpp::Publisher<geometry_msgs::msg::PoseArray>::SharedPtr big_orange_pub_;
    rclcpp::Publisher<autofuture_sim::msg::SimMap>::SharedPtr map_pub_;
    rclcpp::TimerBase::SharedPtr timer_;
};

int main(int argc, char **argv) {
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<MapNode>());
    rclcpp::shutdown();
    return 0;
}