//Q16.16 Fixed Point Notation Format

#include<stdio.h>
#include<stdint.h>
#include<stdlib.h>

// #define FLOAT_TO_FIXED(x) (x << 16)
// I cannot directly do a bit shift on a floating point number because C Language strictly reserves this for integers

#define FLOAT_TO_FIXED(x) ((int32_t)((x) * 65536.0f))
#define FIXED_TO_FLOAT(x) ((float)(x) / 65536.0f)

int32_t m = FLOAT_TO_FIXED(1.2f);
int32_t g = FLOAT_TO_FIXED(9.81f);
int32_t thrust = FLOAT_TO_FIXED(8.5f);
int32_t c = FLOAT_TO_FIXED(0.15f);
int32_t y_0 = FLOAT_TO_FIXED(100.0f);
int32_t v_0 = FLOAT_TO_FIXED(0.0f);
int32_t dt = FLOAT_TO_FIXED(0.05f);
int32_t sim_time = FLOAT_TO_FIXED(15.0f);
int32_t time = FLOAT_TO_FIXED(0.0f);

struct DroneState {
    int32_t y;
    int32_t v;
};

int32_t fix_mul(int32_t a, int32_t b) {
    return (int32_t)(((int64_t)a * b) >> 16);
}

int32_t fix_div(int32_t a, int32_t b) {
    return (int32_t)((((int64_t)a) << 16) / b);
}

struct DroneState drone_dynamics(int32_t time, struct DroneState state) {
    struct DroneState prime_state;

    prime_state.y = state.v;

    int32_t v_abs = (state.v < 0) ? -state.v : state.v;
    prime_state.v = fix_div((thrust - fix_mul(m,g) - fix_mul(fix_mul(c,state.v),v_abs)),m);
    return prime_state;
}

int main() {
    struct DroneState state;
    state.y = y_0;
    state.v = v_0;

    int32_t half_dt = dt/2;

    while (time < sim_time) {
        struct DroneState k1 = drone_dynamics(time, state);

        struct DroneState k2_input = {state.y + fix_mul(k1.y, half_dt), state.v + fix_mul(k1.v, half_dt)};
        struct DroneState k2 = drone_dynamics(time + half_dt, k2_input);

        struct DroneState k3_input = {state.y + fix_mul(k2.y, half_dt), state.v + fix_mul(k2.v, half_dt)};
        struct DroneState k3 = drone_dynamics(time + half_dt, k3_input);

        struct DroneState k4_input = {state.y + fix_mul(k3.y, dt), state.v + fix_mul(k3.v, dt)};
        struct DroneState k4 = drone_dynamics(time + dt, k4_input);

        int32_t sum_y = k1.y + 2 * k2.y + 2 * k3.y + k4.y;
        int32_t sum_v = k1.v + 2 * k2.v + 2 * k3.v + k4.v;

        state.y += fix_mul(sum_y, dt) / 6;
        state.v += fix_mul(sum_v, dt) / 6;

        time += dt;
    }
    printf("Time: %.2f s, Position: %.2f m, Velocity: %.2f m/s\n", FIXED_TO_FLOAT(time), FIXED_TO_FLOAT(state.y), FIXED_TO_FLOAT(state.v));

}

