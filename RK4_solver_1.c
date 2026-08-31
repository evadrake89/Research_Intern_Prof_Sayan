#include<stdio.h>
#include<stdint.h>
#include<stdlib.h>

#define FLOAT_TO_FIXED(x) ((int32_t)((x) * 65536.0f))
#define FIXED_TO_FLOAT(x) ((float)(x) / 65536.0f)

// Q16.16 Constants
#define FIXED_PI       205887
#define FIXED_TWO_PI   411775
#define FIXED_HALF_PI  102944

int32_t m = FLOAT_TO_FIXED(1.0f);
int32_t k = FLOAT_TO_FIXED(4.0f);
int32_t c = FLOAT_TO_FIXED(2.0f);
int32_t omega = FLOAT_TO_FIXED(2.5f);
int32_t a = FLOAT_TO_FIXED(0.0f);
int32_t dt = FLOAT_TO_FIXED(0.01f);
int32_t sim_time = FLOAT_TO_FIXED(15.0f);
int32_t time = FLOAT_TO_FIXED(0.0f);

int32_t x_0 = FLOAT_TO_FIXED(10.0f);
int32_t v_0 = FLOAT_TO_FIXED(0.0f);

struct state {
    int32_t x;
    int32_t v;
};

int32_t fix_mul(int32_t a, int32_t b) {
    return (int32_t)(((int64_t)a * b) >> 16);
}

int32_t fix_div(int32_t a, int32_t b) {
    return (int32_t)((((int64_t)a) << 16) / b);
}

int32_t wrap_angle(int32_t theta) {
    // 1. Modulo wrap into the [0, 2*PI] domain
    int32_t wrapped = theta % FIXED_TWO_PI;
    
    // Safety check: C's modulo can return negative numbers if input is negative.
    // This forces it to strictly positive [0, 2*PI]
    if (wrapped < 0) {
        wrapped += FIXED_TWO_PI;
    }

    // 2. Shift domain from [0, 2*PI] to [-PI, PI]
    if (wrapped > FIXED_PI) {
        wrapped -= FIXED_TWO_PI;
    }

    // 3. The Symmetry Fold: Fold Quadrants 2 & 3 into Quadrants 1 & 4
    if (wrapped > FIXED_HALF_PI) {
        wrapped = FIXED_PI - wrapped;
    } else if (wrapped < -FIXED_HALF_PI) {
        wrapped = -FIXED_PI - wrapped;
    }

    return wrapped;
}

// Precomputed arctan(2^-i) in Q16.16 format for 16 iterations
const int32_t atan_table[16] = {
    51471, 30385, 16054, 8149, 4090, 2047, 1023, 511,
    255,   127,   63,    31,   15,   7,    3,    1
};

// Calculates sine of a Q16.16 angle (Requires -pi/2 <= theta <= pi/2)
int32_t cordic_sin(int32_t theta) {
    // 1. Initialize the vector
    // The initial X value is the CORDIC gain (0.607252 * 65536)
    int32_t x = 39797; 
    int32_t y = 0;
    
    // Z tracks the "remaining" angle we still need to rotate
    int32_t z = theta; 

    int32_t x_temp, y_temp;

    // 2. The 16-step micro-rotation loop
    for (int i = 0; i < 16; i++) {
        if (z >= 0) {
            // Target is above current vector: rotate counter-clockwise
            x_temp = x - (y >> i);
            y_temp = y + (x >> i);
            z -= atan_table[i];
        } else {
            // Target is below current vector: rotate clockwise
            x_temp = x + (y >> i);
            y_temp = y - (x >> i);
            z += atan_table[i];
        }
        
        // Update the actual coordinates for the next iteration
        x = x_temp;
        y = y_temp;
    }
    
    // 3. After 16 iterations, the Y coordinate is the sine of the angle
    return y; 
}

struct state oscillator_dynamics(int32_t time, struct state s) {
    struct state prime_state;
    prime_state.x = s.v;

    // 1. Calculate theta = omega * t
    int32_t current_angle = fix_mul(omega, time);
    
    // 2. Wrap the angle to the safe [-pi/2, pi/2] bounds
    int32_t safe_angle = wrap_angle(current_angle);
    
    // 3. Generate the Sine wave value using CORDIC
    int32_t sin_val = cordic_sin(safe_angle);

    // 4. Calculate the forcing term: (a * sin(omega * t))
    int32_t forcing_term = fix_mul(a, sin_val);

    prime_state.v = fix_div((forcing_term - fix_mul(k, s.x) - fix_mul(c, s.v)), m);
    
    return prime_state;
}

int main() {
    struct state s;
    s.x = x_0;
    s.v = v_0;

    int32_t half_dt = dt / 2;

    FILE *file = fopen("oscillator_data.csv", "w");
    if (file == NULL) {
        printf("Error: Could not open file for writing.\n");
        return 1; // Exit the program with an error code
    }

    // 3. Write the CSV header row
    fprintf(file, "Time,Position,Velocity\n");

    while (time < sim_time) {

        fprintf(file, "%f,%f,%f\n", 
                FIXED_TO_FLOAT(time), 
                FIXED_TO_FLOAT(s.x), 
                FIXED_TO_FLOAT(s.v));

        struct state k1 = oscillator_dynamics(time, s);

        struct state k2_input = {s.x + fix_mul(k1.x, half_dt), s.v + fix_mul(k1.v, half_dt)};
        struct state k2 = oscillator_dynamics(time + half_dt, k2_input);

        struct state k3_input = {s.x + fix_mul(k2.x, half_dt), s.v + fix_mul(k2.v, half_dt)};
        struct state k3 = oscillator_dynamics(time + half_dt, k3_input);

        struct state k4_input = {s.x + fix_mul(k3.x, dt), s.v + fix_mul(k3.v, dt)};
        struct state k4 = oscillator_dynamics(time + dt, k4_input);

        int32_t sum_x = k1.x + 2 * k2.x + 2 * k3.x + k4.x;
        int32_t sum_v = k1.v + 2 * k2.v + 2 * k3.v + k4.v;

        s.x += fix_mul(sum_x, dt) / 6;
        s.v += fix_mul(sum_v, dt) / 6;

        time += dt;
    }

    fclose(file);

    return 0;
}