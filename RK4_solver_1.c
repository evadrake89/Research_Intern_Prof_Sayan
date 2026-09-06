/*
 * RK4_solver_1.c  –  Fixed-Point RK4 Oscillator
 *
 * EQUATION:  m*x'' + c*x' + k*x = a*sin(omega*t)
 * METHOD:    4th-order Runge-Kutta with fixed-point arithmetic
 *
 * ═══════════════════════════════════════════════════════════════════════════
 *  FIXED-POINT FORMAT  –  change FRAC_BITS here to switch formats:
 *
 *    #define FRAC_BITS  8    →  Q8.8   (int16_t)  scale=2^8=256      range≈±127.99
 *    #define FRAC_BITS 16    →  Q16.16 (int32_t)  scale=2^16=65536   range≈±32767.99  ← default
 *    #define FRAC_BITS 32    →  Q32.32 (int64_t)  scale=2^32≈4.3e9   range≈±2.1e9
 *
 *  Can also be overridden at compile time without editing this file:
 *      gcc -DFRAC_BITS=8  -O2 RK4_solver_1.c -lm -o solver
 * ═══════════════════════════════════════════════════════════════════════════
 */

#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <math.h>

/* ── Format selection ──────────────────────────────────────────────────────── */
#ifndef FRAC_BITS
  #define FRAC_BITS 16
#endif

#if   FRAC_BITS == 8
  typedef int16_t  fixed_t;   /* Q8.8  – 8 integer bits, 8 fractional bits  */
  typedef int32_t  wide_t;    /* double-width accumulator for mul/div        */
#elif FRAC_BITS == 16
  typedef int32_t  fixed_t;   /* Q16.16 – 16 integer bits, 16 fractional bits */
  typedef int64_t  wide_t;    /* double-width accumulator                    */
#elif FRAC_BITS == 32
  typedef int64_t  fixed_t;   /* Q32.32 – 32 integer bits, 32 fractional bits */
  typedef __int128 wide_t;    /* double-width accumulator (GCC/Clang)        */
#else
  #error "FRAC_BITS must be exactly 8, 16, or 32."
#endif

/* Conversion macros – use double precision so they work for all three formats */
#define FLOAT_TO_FIXED(x)  ((fixed_t)((double)(x) * (double)(1LL << FRAC_BITS)))
#define FIXED_TO_FLOAT(x)  ((double)(x)  / (double)(1LL << FRAC_BITS))

/* PI-related constants derived automatically from FRAC_BITS */
#define FIXED_PI      ((fixed_t)(3.14159265358979323846 * (double)(1LL << FRAC_BITS)))
#define FIXED_TWO_PI  ((fixed_t)(6.28318530717958647692 * (double)(1LL << FRAC_BITS)))
#define FIXED_HALF_PI ((fixed_t)(1.57079632679489661923 * (double)(1LL << FRAC_BITS)))

/* Number of CORDIC iterations = FRAC_BITS (one bit of precision per step) */
#define CORDIC_ITERS  FRAC_BITS

/* ── Simulation parameters (patched at runtime by compare_solvers.py) ──────── */
fixed_t m        = FLOAT_TO_FIXED(1.0);
fixed_t k        = FLOAT_TO_FIXED(4.0);
fixed_t c        = FLOAT_TO_FIXED(1.0);
fixed_t omega    = FLOAT_TO_FIXED(5.0);
fixed_t a        = FLOAT_TO_FIXED(10.0);
fixed_t dt       = FLOAT_TO_FIXED(0.01);
fixed_t sim_time = FLOAT_TO_FIXED(40.0);

fixed_t x_0      = FLOAT_TO_FIXED(10.0);
fixed_t v_0      = FLOAT_TO_FIXED(0.0);

/* ── State struct ───────────────────────────────────────────────────────────── */
struct state {
    fixed_t x;
    fixed_t v;
};

/* ── Fixed-point arithmetic ─────────────────────────────────────────────────── */
static inline fixed_t fix_mul(fixed_t p, fixed_t q) {
    return (fixed_t)(((wide_t)p * (wide_t)q) >> FRAC_BITS);
}

static inline fixed_t fix_div(fixed_t p, fixed_t q) {
    return (fixed_t)(((wide_t)p << FRAC_BITS) / (wide_t)q);
}

/* ── Angle wrapping to [-π/2, π/2] for CORDIC input ────────────────────────── */
static fixed_t wrap_angle(fixed_t theta) {
    /* 1. Wrap into [0, 2π] */
    fixed_t w = theta % FIXED_TWO_PI;
    if (w < 0) w += FIXED_TWO_PI;

    /* 2. Shift to [-π, π] */
    if (w > FIXED_PI) w -= FIXED_TWO_PI;

    /* 3. Fold quadrants II & III into I & IV  →  [-π/2, π/2] */
    if      (w >  FIXED_HALF_PI) w =  FIXED_PI - w;
    else if (w < -FIXED_HALF_PI) w = -FIXED_PI - w;

    return w;
}

/* ── CORDIC sine (runtime-initialised so it is exact for any FRAC_BITS) ──────
 *
 *  atan_table[i] = atan(2^-i) in fixed-point  (CORDIC_ITERS entries)
 *  cordic_k_gain = product_{i=0}^{N-1} 1/sqrt(1+2^(-2i))  in fixed-point
 *
 *  Call init_cordic() once before any use of cordic_sin().
 * ─────────────────────────────────────────────────────────────────────────── */
static fixed_t atan_table[CORDIC_ITERS];
static fixed_t cordic_k_gain;

static void init_cordic(void) {
    double gain = 1.0;
    for (int i = 0; i < CORDIC_ITERS; i++) {
        atan_table[i] = (fixed_t)(atan(pow(2.0, -(double)i))
                                  * (double)(1LL << FRAC_BITS));
        gain /= sqrt(1.0 + pow(2.0, -2.0 * (double)i));
    }
    cordic_k_gain = (fixed_t)(gain * (double)(1LL << FRAC_BITS));
}

/* Calculates sin(theta) for theta in [-π/2, π/2] */
static fixed_t cordic_sin(fixed_t theta) {
    fixed_t x = cordic_k_gain;
    fixed_t y = 0;
    fixed_t z = theta;

    for (int i = 0; i < CORDIC_ITERS; i++) {
        fixed_t xn, yn;
        if (z >= 0) {
            xn = x - (y >> i);
            yn = y + (x >> i);
            z -= atan_table[i];
        } else {
            xn = x + (y >> i);
            yn = y - (x >> i);
            z += atan_table[i];
        }
        x = xn;
        y = yn;
    }
    return y;   /* Y component = sin(theta) after CORDIC_ITERS rotations */
}

/* ── Oscillator dynamics  ẍ = (a·sin(ωt) − k·x − c·ẋ) / m ────────────────── */
static struct state oscillator_dynamics(fixed_t t, struct state s) {
    struct state ds;
    ds.x = s.v;

    fixed_t angle       = fix_mul(omega, t);
    fixed_t safe_angle  = wrap_angle(angle);
    fixed_t sin_val     = cordic_sin(safe_angle);
    fixed_t forcing     = fix_mul(a, sin_val);

    ds.v = fix_div(forcing - fix_mul(k, s.x) - fix_mul(c, s.v), m);
    return ds;
}

/* ── Main ────────────────────────────────────────────────────────────────────── */
int main(void) {
    init_cordic();   /* Must be called before cordic_sin() */

    struct state s  = { x_0, v_0 };
    fixed_t t       = FLOAT_TO_FIXED(0.0);
    fixed_t half_dt = dt >> 1;   /* dt/2 via right-shift (exact halving) */

    FILE *file = fopen("oscillator_data.csv", "w");
    if (file == NULL) {
        fprintf(stderr, "Error: Could not open file for writing.\n");
        return 1;
    }

    fprintf(file, "Time,Position,Velocity\n");

    while (t < sim_time) {
        fprintf(file, "%.10f,%.10f,%.10f\n",
                FIXED_TO_FLOAT(t),
                FIXED_TO_FLOAT(s.x),
                FIXED_TO_FLOAT(s.v));

        struct state k1 = oscillator_dynamics(t, s);

        struct state k2_in = { s.x + fix_mul(k1.x, half_dt),
                                s.v + fix_mul(k1.v, half_dt) };
        struct state k2 = oscillator_dynamics(t + half_dt, k2_in);

        struct state k3_in = { s.x + fix_mul(k2.x, half_dt),
                                s.v + fix_mul(k2.v, half_dt) };
        struct state k3 = oscillator_dynamics(t + half_dt, k3_in);

        struct state k4_in = { s.x + fix_mul(k3.x, dt),
                                s.v + fix_mul(k3.v, dt) };
        struct state k4 = oscillator_dynamics(t + dt, k4_in);

        fixed_t sum_x = k1.x + 2*k2.x + 2*k3.x + k4.x;
        fixed_t sum_v = k1.v + 2*k2.v + 2*k3.v + k4.v;

        s.x += fix_mul(sum_x, dt) / 6;
        s.v += fix_mul(sum_v, dt) / 6;

        t += dt;
    }

    fclose(file);
    return 0;
}