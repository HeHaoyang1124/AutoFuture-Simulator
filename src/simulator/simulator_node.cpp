#include <SDL3/SDL.h>

#include "camera_sensor.hpp"
#include "lidar_sensor.hpp"

#include <chrono>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>

#include <geometry_msgs/msg/twist.hpp>
#include <rclcpp/rclcpp.hpp>

namespace racing {

namespace {

class SdlWindow {
public:
    ~SdlWindow() { close(); }

    void open(int width, int height, const std::string& title) {
        if (!SDL_Init(SDL_INIT_VIDEO)) {
            throw std::runtime_error(std::string("SDL_Init failed: ") + SDL_GetError());
        }
        initialized_ = true;
        window_ = SDL_CreateWindow(title.c_str(), width, height, SDL_WINDOW_VULKAN);
        if (!window_) {
            const std::string err = SDL_GetError();
            close();
            throw std::runtime_error("SDL_CreateWindow failed: " + err);
        }
    }

    void close() {
        if (window_) {
            SDL_DestroyWindow(window_);
            window_ = nullptr;
        }
        if (initialized_) {
            SDL_Quit();
            initialized_ = false;
        }
    }

    SDL_Window* handle() const { return window_; }

    autofuture_sim::NativeWindow native() const {
        autofuture_sim::NativeWindow w;
        const SDL_PropertiesID props = SDL_GetWindowProperties(window_);
        if (void* hwnd = SDL_GetPointerProperty(
                props, SDL_PROP_WINDOW_WIN32_HWND_POINTER, nullptr)) {
            w.type = autofuture_sim::NativeWindowType::Win32;
            w.window = hwnd;
            return w;
        }
        if (void* surface = SDL_GetPointerProperty(
                props, SDL_PROP_WINDOW_WAYLAND_SURFACE_POINTER, nullptr)) {
            w.type = autofuture_sim::NativeWindowType::Wayland;
            w.display = SDL_GetPointerProperty(
                props, SDL_PROP_WINDOW_WAYLAND_DISPLAY_POINTER, nullptr);
            w.window = surface;
            return w;
        }
        w.type = autofuture_sim::NativeWindowType::X11;
        w.display = SDL_GetPointerProperty(
            props, SDL_PROP_WINDOW_X11_DISPLAY_POINTER, nullptr);
        w.window = reinterpret_cast<void*>(static_cast<uintptr_t>(
            SDL_GetNumberProperty(props, SDL_PROP_WINDOW_X11_WINDOW_NUMBER, 0)));
        return w;
    }

private:
    SDL_Window* window_ = nullptr;
    bool initialized_ = false;
};

} // namespace

class SimulatorNode : public rclcpp::Node {
public:
    SimulatorNode() : rclcpp::Node("simulator_node") {
        visualize_ = declare_parameter<bool>("visualize", false);
        enable_camera_ = declare_parameter<bool>("enable_camera", true);
        enable_lidar_ = declare_parameter<bool>("enable_lidar", true);
        max_steer_ = declare_parameter<double>("max_steer", 0.52);
        accel_cmd_ = declare_parameter<double>("acc_cmd", 5.0);

        if (!enable_camera_ && !enable_lidar_) {
            throw std::runtime_error(
                "enable_camera and enable_lidar cannot both be false");
        }
        if (visualize_ && !enable_camera_) {
            throw std::runtime_error(
                "visualize=true requires enable_camera=true");
        }

        if (enable_camera_) {
            camera_ = std::make_unique<CameraSensor>(*this, "camera_", 30.0);
        }
        if (enable_lidar_) {
            lidar_ = std::make_unique<LidarSensor>(*this, "lidar_");
        }

        autofuture_sim::NativeWindow native_window;
        if (visualize_) {
            window_.open(camera_->imageWidth(), camera_->imageHeight(),
                         "AutoFuture Simulator");
            native_window = window_.native();
            cmd_pub_ = create_publisher<geometry_msgs::msg::Twist>(
                "/controller/cmd", rclcpp::QoS(10));
        }

        if (camera_) camera_->initialize(visualize_ ? &native_window : nullptr);
        if (lidar_) lidar_->initialize();
        if (camera_) camera_->start();
        if (lidar_) lidar_->start();

        if (visualize_) {
            input_timer_ = create_wall_timer(std::chrono::milliseconds(16),
                                             [this]() { pollInput(); });
        }

        RCLCPP_INFO(get_logger(),
                    "simulator_node ready: enable_camera=%s enable_lidar=%s "
                    "visualize=%s steer=%.2f acc=%.1f",
                    enable_camera_ ? "true" : "false",
                    enable_lidar_ ? "true" : "false",
                    visualize_ ? "true" : "false", max_steer_, accel_cmd_);
    }

    ~SimulatorNode() override {
        if (input_timer_) input_timer_->cancel();
        if (camera_) camera_->stop();
        if (lidar_) lidar_->stop();
        window_.close();
    }

private:
    struct KeyState {
        bool forward = false;
        bool backward = false;
        bool left = false;
        bool right = false;
    };

    void onKey(SDL_Keycode key, bool pressed, bool& close_requested) {
        switch (key) {
            case SDLK_W:
            case SDLK_UP:
                keys_.forward = pressed;
                break;
            case SDLK_S:
            case SDLK_DOWN:
                keys_.backward = pressed;
                break;
            case SDLK_A:
            case SDLK_LEFT:
                keys_.left = pressed;
                break;
            case SDLK_D:
            case SDLK_RIGHT:
                keys_.right = pressed;
                break;
            case SDLK_ESCAPE:
                if (pressed) close_requested = true;
                break;
            default:
                break;
        }
    }

    void pollInput() {
        if (!window_.handle()) return;
        bool close_requested = false;
        SDL_Event ev;
        while (SDL_PollEvent(&ev)) {
            switch (ev.type) {
                case SDL_EVENT_KEY_DOWN:
                case SDL_EVENT_KEY_UP:
                    if (!ev.key.repeat) {
                        onKey(ev.key.key, ev.key.down, close_requested);
                    }
                    break;
                case SDL_EVENT_WINDOW_FOCUS_LOST:
                    keys_ = KeyState{};
                    break;
                case SDL_EVENT_QUIT:
                case SDL_EVENT_WINDOW_CLOSE_REQUESTED:
                    close_requested = true;
                    break;
                default:
                    break;
            }
        }
        if (close_requested) {
            rclcpp::shutdown();
            return;
        }
        publishCommand();
    }

    void publishCommand() {
        geometry_msgs::msg::Twist msg;
        if (keys_.forward && !keys_.backward) {
            msg.linear.x = accel_cmd_;
        } else if (keys_.backward && !keys_.forward) {
            msg.linear.x = -accel_cmd_;
        } else {
            msg.linear.x = 0.0;
        }
        if (keys_.left && !keys_.right) {
            msg.angular.z = max_steer_;
        } else if (keys_.right && !keys_.left) {
            msg.angular.z = -max_steer_;
        } else {
            msg.angular.z = 0.0;
        }
        cmd_pub_->publish(msg);
    }

    bool visualize_ = false;
    bool enable_camera_ = true;
    bool enable_lidar_ = true;
    double max_steer_ = 0.52;
    double accel_cmd_ = 5.0;
    KeyState keys_;
    SdlWindow window_;
    std::unique_ptr<CameraSensor> camera_;
    std::unique_ptr<LidarSensor> lidar_;
    rclcpp::Publisher<geometry_msgs::msg::Twist>::SharedPtr cmd_pub_;
    rclcpp::TimerBase::SharedPtr input_timer_;
};

} // namespace racing

int main(int argc, char** argv) {
    rclcpp::init(argc, argv);
    try {
        auto node = std::make_shared<racing::SimulatorNode>();
        rclcpp::spin(node);
    } catch (const std::exception& e) {
        RCLCPP_FATAL(rclcpp::get_logger("simulator_node"),
                     "simulator_node exited: %s", e.what());
        rclcpp::shutdown();
        return 1;
    }
    rclcpp::shutdown();
    return 0;
}