#pragma once

// ── internal physics engine types ───────────────────────────────

struct PhysicsState {
    double x = 0;
    double y = 0;
    double yaw = 0;
    double v_x = 0;
    double v_y = 0;
    double r_z = 0;

    PhysicsState operator*(double dt) const {
        return {dt * x, dt * y, dt * yaw, dt * v_x, dt * v_y, dt * r_z};
    }
    PhysicsState operator+(const PhysicsState & o) const {
        return {x + o.x, y + o.y, yaw + o.yaw,
                v_x + o.v_x, v_y + o.v_y, r_z + o.r_z};
    }
};

struct Input {
    double acc = 0.0;
    double delta = 0.0;
};

struct Param {
    double max_steer = 0.52;

    struct Inertia  { double m; double g; double I_z; };
    struct Kinematic { double l; double w_front; double axle_width; };
    struct Tire     { double B; double C; double D; double E; };
    struct Aero     { double c_down; double c_drag; };
    struct InputRanges {
        struct Range { double min; double max; };
        Range acc;
        Range delta;
    };

    void update_derived() {
        input_ranges.delta.min = -max_steer;
        input_ranges.delta.max =  max_steer;
    }

    Inertia     inertia;
    Kinematic   kinematic;
    Tire        tire;
    Aero        aero;
    InputRanges input_ranges;
};

// ── public API types ────────────────────────────────────────────

struct State {
    double x = 0.0;
    double y = 0.0;
    double yaw = 0.0;
    double v_x = 0.0;
    double v_y = 0.0;
    double r_z = 0.0;
    double steering = 0.0;
};

struct ControlCommand {
    double accel = 0.0;
    double steering = 0.0;
};

// ── public API ──────────────────────────────────────────────────

namespace VehicleModel {
    void update(const Param & param, State & state,
                const ControlCommand & cmd, double dt);
}