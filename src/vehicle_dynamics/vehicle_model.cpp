#include "vehicle_model.hpp"
#include <cmath>
#include <algorithm>

namespace VehicleModel {
    void clamp_state_vx(PhysicsState &state) {
        state.v_x = std::max(0.0, state.v_x);
    }

    void clamp_input(Input &input, const Param &param) {
        input.acc = std::fmin(std::fmax(input.acc, param.input_ranges.acc.min),
                              param.input_ranges.acc.max);
        input.delta = std::fmin(std::fmax(input.delta, param.input_ranges.delta.min),
                                param.input_ranges.delta.max);
    }

    double compute_slip_angle(const PhysicsState &x, const Input &u,
                            bool is_front, const Param &param) {
        const double v_low = 0.5;
        const double v_high = 1.5;
        double blend;
        if (x.v_x <= v_low) {
            blend = 0.0;
        } else if (x.v_x >= v_high) {
            blend = 1.0;
        } else {
            double t = (x.v_x - v_low) / (v_high - v_low);
            blend = t * t * (3.0 - 2.0 * t);
        }

        double v_x_clamped = std::max(0.5, x.v_x);
        double lever_arm = is_front
                               ? param.kinematic.l * (1.0 - param.kinematic.w_front)
                               : param.kinematic.l * param.kinematic.w_front;
        double half_track = 0.5 * param.kinematic.axle_width;

        double v_y_axle = is_front
                              ? (x.v_y + lever_arm * x.r_z)
                              : (x.v_y - lever_arm * x.r_z);

        double v_x_left = std::max(0.1, v_x_clamped - half_track * x.r_z);
        double v_x_right = std::max(0.1, v_x_clamped + half_track * x.r_z);

        double slip_left = std::atan(v_y_axle / v_x_left);
        double slip_right = std::atan(v_y_axle / v_x_right);
        double slip_axle = 0.5 * (slip_left + slip_right);

        if (is_front) {
            slip_axle -= u.delta;
        }

        return blend * slip_axle;
    }

    PhysicsState compute_state_derivative(const PhysicsState &x, const Input &u,
                                        double Fx, double FyF, double FyR,
                                        const Param &param) {
        const double FyF_tot = 2.0 * FyF;
        const double FyR_tot = 2.0 * FyR;

        PhysicsState x_dot{};

        x_dot.x = std::cos(x.yaw) * x.v_x - std::sin(x.yaw) * x.v_y;
        x_dot.y = std::sin(x.yaw) * x.v_x + std::cos(x.yaw) * x.v_y;
        x_dot.yaw = x.r_z;

        x_dot.v_x = (x.r_z * x.v_y) +
                    (Fx - std::sin(u.delta) * FyF_tot) / param.inertia.m;
        x_dot.v_y = ((std::cos(u.delta) * FyF_tot) + FyR_tot) / param.inertia.m -
                    (x.r_z * x.v_x);

        x_dot.r_z = (std::cos(u.delta) * FyF_tot * param.kinematic.l * (1.0 - param.kinematic.w_front) -
                     FyR_tot * param.kinematic.l * param.kinematic.w_front) /
                    param.inertia.I_z;

        return x_dot;
    }

    PhysicsState apply_kinematic_correction(const PhysicsState &x_in,
                                          const PhysicsState &x_state,
                                          const Input &u, double Fx,
                                          double dt, const Param &param) {
        PhysicsState x = x_in;
        const double v_x_dot = Fx / param.inertia.m;
        const double v = std::hypot(x_state.v_x, x_state.v_y);
        const double v_blend = 0.5 * (v - 1.5);
        const double blend = std::fmax(std::fmin(1.0, v_blend), 0.0);

        x.v_x = blend * x.v_x + (1.0 - blend) * (x_state.v_x + dt * v_x_dot);

        const double v_y = std::tan(u.delta) * x.v_x * param.kinematic.l * param.kinematic.w_front /
                           param.kinematic.l;
        const double r = std::tan(u.delta) * x.v_x / param.kinematic.l;

        x.v_y = blend * x.v_y + (1.0 - blend) * v_y;
        x.r_z = blend * x.r_z + (1.0 - blend) * r;
        return x;
    }

    double compute_drag_force(const PhysicsState &x, const Param &param) {
        return param.aero.c_drag * x.v_x * x.v_x;
    }

    double compute_downforce(const PhysicsState &x, const Param &param) {
        return param.aero.c_down * x.v_x * x.v_x;
    }

    double compute_normal_force(const PhysicsState &x, const Param &param) {
        return param.inertia.g * param.inertia.m + compute_downforce(x, param);
    }

    double compute_longitudinal_force(const PhysicsState &x, const Input &u,
                                    const Param &param) {
        const double acc = x.v_x <= 0.0 && u.acc < 0.0 ? 0.0 : u.acc;
        return acc * param.inertia.m - compute_drag_force(x, param);
    }

    double compute_front_axle_load(double Fz, const Param &param) {
        return 0.5 * param.kinematic.w_front * Fz;
    }

    double compute_rear_axle_load(double Fz, const Param &param) {
        return 0.5 * (1.0 - param.kinematic.w_front) * Fz;
    }

    double compute_lateral_force(double Fz, bool front, double slip_angle,
                               const Param &param) {
        const double Fz_axle =
                front ? compute_front_axle_load(Fz, param) : compute_rear_axle_load(Fz, param);

        const double B = param.tire.B;
        const double C = param.tire.C;
        const double D = param.tire.D;
        const double E = param.tire.E;
        const double mu_y =
                D * std::sin(C * std::atan(B * (1.0 - E) * slip_angle +
                                           E * std::atan(B * slip_angle)));
        return Fz_axle * mu_y;
    }

    void update(const Param &param, State &state, const ControlCommand &cmd, double dt) {
        PhysicsState ps;
        ps.x = state.x;
        ps.y = state.y;
        ps.yaw = state.yaw;
        ps.v_x = state.v_x;
        ps.v_y = state.v_y;
        ps.r_z = state.r_z;

        Input input;
        input.acc = cmd.accel;
        input.delta = cmd.steering;

        clamp_input(input, param);

        double Fz = compute_normal_force(ps, param);
        double slip_angle_front = compute_slip_angle(ps, input, true, param);
        double FyF = compute_lateral_force(Fz, true, slip_angle_front, param);
        double slip_angle_back = compute_slip_angle(ps, input, false, param);
        double FyR = compute_lateral_force(Fz, false, slip_angle_back, param);
        const double Fx = compute_longitudinal_force(ps, input, param);
        const PhysicsState k1 = compute_state_derivative(ps, input, Fx, FyF, FyR, param);

        PhysicsState state_pred = ps + k1 * dt;
        double Fz_pred = compute_normal_force(state_pred, param);
        double slip_angle_front_pred = compute_slip_angle(state_pred, input, true, param);
        double FyF_pred = compute_lateral_force(Fz_pred, true, slip_angle_front_pred, param);
        double slip_angle_back_pred = compute_slip_angle(state_pred, input, false, param);
        double FyR_pred = compute_lateral_force(Fz_pred, false, slip_angle_back_pred, param);
        const double Fx_pred = compute_longitudinal_force(state_pred, input, param);

        const PhysicsState k2 = compute_state_derivative(state_pred, input, Fx_pred, FyF_pred, FyR_pred, param);

        PhysicsState state_rk2 = ps + (k1 + k2) * (dt * 0.5);

        ps = apply_kinematic_correction(state_rk2, ps, input, Fx, dt, param);

        clamp_state_vx(ps);

        state.x = ps.x;
        state.y = ps.y;
        state.yaw = ps.yaw;
        state.v_x = ps.v_x;
        state.v_y = ps.v_y;
        state.r_z = ps.r_z;
        // 对外暴露限幅后的实际前轮转角（与动力学积分使用的值一致）
        state.steering = input.delta;
    }
} // namespace VehicleModel