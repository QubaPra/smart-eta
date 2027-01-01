/*
 * smart_eta.h - Standalone, zero-dependency, single-header intelligent
 *               progress & ETA estimator (SmartETA) for C99+ and C++17+.
 *
 * Features:
 *   - Drop-in single header: just #include "smart_eta.h" (no separate .c file needed)
 *   - Zero heap allocations, O(1) memory, ~60-120 ns per update
 *   - 100% locale-independent formatting (always uses '.' even under pl_PL / de_DE)
 *   - Exact 1:1 numerical parity with Python, TypeScript, Rust, C#, and Go
 *     implementations verified against spec/test_vectors.json
 *
 * Note on thread safety:
 *   A single smart_eta_t / smart_eta::Estimator instance is not thread-safe.
 *   Synchronize concurrent access externally (e.g. with a mutex).
 *
 * License: MIT
 */

#ifndef SMART_ETA_H
#define SMART_ETA_H

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Empirically tuned constants (exact 1:1 parity across Python/TS/Rust/C#/Go/C/C++). */
#define SMART_ETA_EPS                1e-9
#define SMART_ETA_MAX_FORMAT_SECS    9007199254740992.0 /* 2^53 (~285M years) */
#define SMART_ETA_TAU_FAST           0.8093
#define SMART_ETA_TAU_MID            21.8106
#define SMART_ETA_TAU_SLOW           45.0
#define SMART_ETA_HORIZON_SCALE      52.0505
#define SMART_ETA_HORIZON_POWER      1.4178
#define SMART_ETA_RAMP_TAU           22.9202
#define SMART_ETA_RAMP_GAIN          4.0
#define SMART_ETA_VOL_DAMPING        0.6897
#define SMART_ETA_ACF_GAIN           1.2597
#define SMART_ETA_REGIME_NEG_THRESH  1.6761
#define SMART_ETA_REGIME_POS_THRESH  1.3201
#define SMART_ETA_REGIME_SLOPE       1.2563
#define SMART_ETA_W_FAST_MAX         0.9167
#define SMART_ETA_W_MID_BASE         0.1446
#define SMART_ETA_W_SLOW_BASE        0.2148
#define SMART_ETA_STALL_ALPHA        3.0545
#define SMART_ETA_STALL_BETA         2.1296
#define SMART_ETA_STALL_DUTY_WEIGHT  0.2832
#define SMART_ETA_JENSEN_BOOST       0.0384
#define SMART_ETA_UNC_Q_UP_INIT      (1.282 * 1.25)
#define SMART_ETA_UNC_Q_LO_INIT      (1.282 * 2.00)
#define SMART_ETA_UNC_ACI_GAMMA_S    0.12
#define SMART_ETA_UNC_ACI_GAMMA_M    0.15
#define SMART_ETA_LOMAX_P10_MULT     0.05071861128235722
#define SMART_ETA_LOMAX_P90_MULT     1.9483005303442984

typedef enum smart_eta_status {
    SMART_ETA_OK = 0,
    SMART_ETA_ERR_NULL_PTR = 1,
    SMART_ETA_ERR_INVALID_TOTAL = 2,
    SMART_ETA_ERR_INVALID_START_TIME = 3,
    SMART_ETA_ERR_INVALID_SMOOTHNESS = 4,
    SMART_ETA_ERR_INVALID_MIN_UPDATE_INTERVAL = 5,
    SMART_ETA_ERR_INVALID_INITIAL = 6,
    SMART_ETA_ERR_INVALID_COUNT = 7,
    SMART_ETA_ERR_INVALID_PRIOR = 8,
    SMART_ETA_ERR_INVALID_STAGE_INDEX = 9,
    SMART_ETA_ERR_NO_ACTIVE_STAGE = 10
} smart_eta_status;

typedef struct smart_eta_options {
    double start_time;          /* Initial timestamp in seconds (default 0.0). */
    double smoothness;          /* UI display smoothing in [0.0, 1.0] (default 0.0). */
    double min_update_interval; /* Min seconds between full recalculations (default 0.0). */
    double initial;             /* Starting completed work offset (default 0.0). */
} smart_eta_options;

typedef struct smart_eta_snapshot_data {
    double completed;
    double total;
    double remaining;
    double progress;
    double elapsed_seconds;
    bool has_eta;
    double eta_seconds;
    bool has_speed;
    double speed;
    bool is_stalled;
    bool is_finished;
    bool is_paused;
    bool has_bounds;
    double eta_p10;
    double eta_p90;
} smart_eta_snapshot_t;

typedef struct smart_eta_state {
    double smoothness;
    double min_update_interval;

    double total;
    double initial;
    double completed;
    double elapsed_seconds;
    bool has_eta;
    double eta_seconds;
    bool has_bounds;
    double eta_p10;
    double eta_p90;
    bool has_speed;
    double estimated_speed;
    bool is_stalled;

    double start_time;
    double prev_t;
    double prev_c;
    double last_t;
    bool has_base;
    double base_eta;
    bool is_paused;
    double paused_at;
    double paused_total;

    double num_f, den_f;
    double num_m, den_m;
    double num_s, den_s;

    double act_num, act_den, v_active;

    double vol_var;
    double mu_log;
    bool has_x;
    double x_prev;
    double cov1;
    double var1;
    double n_act;

    double cusum_pos, cusum_neg;

    double stall_dur;
    double stall_ema_num;
    double stall_ema_den;

    bool has_smooth_end;
    double smooth_t_end;

    double last_active_t;
    double burst_count;
    double burst_interval_ema;
    double burst_interval_var;

    double low_flow_dur;
    double low_flow_c0;
    double low_flow_t0;
    double low_flow_v_ema;
    double low_flow_v_var;

    double unc_b_dc;
    double unc_b_dt;
    double unc_mu_x;
    double unc_prev_xb;
    bool unc_has_xb;
    double unc_sig_x2;
    double unc_sig_diff2;
    double unc_n_b;
    double unc_theta;
    double unc_q_up;
    double unc_q_lo;
    bool unc_has_slot_s;
    double unc_slot_s_t;
    double unc_slot_s_c;
    double unc_slot_s_v;
    double unc_slot_s_sig;
    bool unc_has_slot_m;
    double unc_slot_m_t;
    double unc_slot_m_c;
    double unc_slot_m_v;
    double unc_slot_m_sig;
} smart_eta_t;

static inline bool smart_eta__is_finite(double x) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_isfinite(x) != 0;
#else
    return isfinite(x) != 0;
#endif
}

static inline double smart_eta__clamp(double x, double lo, double hi) {
    if (x < lo) return lo;
    if (x > hi) return hi;
    return x;
}

static inline double smart_eta__norm_zero(double x) {
    return x == 0.0 ? 0.0 : x;
}

static inline double smart_eta__ou_phi(double x) {
    if (x < 1e-3) {
        return 1.0 - 0.5 * x + (x * x) / 6.0;
    }
    if (x > 40.0) {
        return 1.0 / x;
    }
    return (1.0 - exp(-x)) / x;
}

static inline double smart_eta__ou_g(double x) {
    if (x < 0.02) {
        return (2.0 / 3.0) * x - 0.5 * x * x + (7.0 / 30.0) * x * x * x;
    }
    if (x > 35.0) {
        return (2.0 * x - 3.0) / (x * x);
    }
    double ex = exp(-x);
    return (2.0 * x - 3.0 + 4.0 * ex - ex * ex) / (x * x);
}

static inline double smart_eta__compute_uncertainty_bounds(smart_eta_t *e, double eta_val) {
    double el = e->elapsed_seconds > 0.5 ? e->elapsed_seconds : 0.5;
    double h_val = eta_val > 0.5 ? eta_val : 0.5;
    double sig_cap = smart_eta__clamp(e->unc_sig_x2, 0.02, 2.0);
    double x_h = e->unc_theta * h_val;
    double var_path = sig_cap * smart_eta__ou_g(x_h);
    double phi_h = smart_eta__ou_phi(x_h);
    double one_m_phi = 1.0 - phi_h;
    double var_mean = (one_m_phi * one_m_phi) * (2.0 * sig_cap / (e->unc_theta * el + 1.5));
    double var_early = 0.08 * exp(-el / 12.0);
    double var_tot = var_path + var_mean + var_early;
    double sig_eta = sqrt(var_tot > 0.0025 ? var_tot : 0.0025);

    if (e->is_stalled) {
        double st_d = e->stall_dur;
        double st_p10 = (SMART_ETA_STALL_ALPHA + st_d) * SMART_ETA_LOMAX_P10_MULT;
        double st_p90 = (SMART_ETA_STALL_ALPHA + st_d) * SMART_ETA_LOMAX_P90_MULT;
        double beta_m1 = SMART_ETA_STALL_BETA - 1.0;
        if (beta_m1 < 0.25) beta_m1 = 0.25;
        double rem_stall = (SMART_ETA_STALL_ALPHA + st_d) / beta_m1;
        double base_tr = eta_val - rem_stall;
        if (base_tr < 0.0) base_tr = 0.0;
        e->eta_p10 = base_tr * exp(-e->unc_q_lo * sig_eta) + st_p10;
        e->eta_p90 = base_tr * exp(e->unc_q_up * sig_eta) + st_p90;
    } else {
        e->eta_p10 = eta_val * exp(-e->unc_q_lo * sig_eta);
        double p90_raw = eta_val * exp(e->unc_q_up * sig_eta);
        double p90_cap = 5.0 * eta_val + 60.0;
        e->eta_p90 = p90_raw < p90_cap ? p90_raw : p90_cap;
    }
    e->has_bounds = true;
    return sig_eta;
}

static inline void smart_eta__update_uncertainty(
    smart_eta_t *e,
    double t,
    double c,
    double dc,
    double dt,
    double remaining,
    double eta_out
) {
    if (dt > 0.0 && dc > 0.0 && !e->is_stalled) {
        e->unc_b_dc += dc;
        e->unc_b_dt += dt;
        if (e->unc_b_dt >= 1.0) {
            double vb = e->unc_b_dc / e->unc_b_dt;
            double xb = log(vb > SMART_ETA_EPS ? vb : SMART_ETA_EPS);
            double a_mu = 1.0 - exp(-e->unc_b_dt / 60.0);
            if (!e->unc_has_xb) {
                e->unc_mu_x = xb;
                e->unc_has_xb = true;
            } else {
                double dx = xb - e->unc_mu_x;
                e->unc_mu_x += a_mu * dx;
                double dx2 = dx * dx;
                if (dx2 > 4.0) dx2 = 4.0;
                e->unc_sig_x2 = (1.0 - a_mu) * e->unc_sig_x2 + a_mu * dx2;
                double ddx = xb - e->unc_prev_xb;
                double ddx_rate = (ddx * ddx) / e->unc_b_dt;
                if (ddx_rate > 6.0) ddx_rate = 6.0;
                e->unc_sig_diff2 = (1.0 - a_mu) * e->unc_sig_diff2 + a_mu * ddx_rate;
                e->unc_n_b += 1.0;
                double sig_x2_safe = e->unc_sig_x2 > 0.02 ? e->unc_sig_x2 : 0.02;
                double th_raw = e->unc_sig_diff2 / (2.0 * sig_x2_safe);
                double th_shrunk = (e->unc_n_b * th_raw + 8.0 * 0.05) / (e->unc_n_b + 8.0);
                e->unc_theta = smart_eta__clamp(th_shrunk, 0.004, 0.80);
            }
            e->unc_prev_xb = xb;
            e->unc_b_dc = 0.0;
            e->unc_b_dt = 0.0;
        }
    }

    double sig_eta = smart_eta__compute_uncertainty_bounds(e, eta_out);
    double eta_safe = eta_out > 1e-6 ? eta_out : 1e-6;
    double v_pred = remaining / eta_safe;
    if (v_pred < SMART_ETA_EPS) v_pred = SMART_ETA_EPS;
    double sig_slot = sig_eta > 0.06 ? sig_eta : 0.06;

    /* 2-slot O(1) Adaptive Conformal Inference (3s and 15s). */
    if (!e->unc_has_slot_s) {
        e->unc_has_slot_s = true;
        e->unc_slot_s_t = t;
        e->unc_slot_s_c = c;
        e->unc_slot_s_v = v_pred;
        e->unc_slot_s_sig = sig_slot;
    } else if (t - e->unc_slot_s_t >= 3.0) {
        double v_real = (c - e->unc_slot_s_c) / (t - e->unc_slot_s_t);
        if (v_real > SMART_ETA_EPS) {
            double z_s = log(e->unc_slot_s_v / v_real) / e->unc_slot_s_sig;
            double ind_up = z_s > e->unc_q_up ? 1.0 : 0.0;
            double ind_lo = (-z_s) > e->unc_q_lo ? 1.0 : 0.0;
            e->unc_q_up = smart_eta__clamp(
                e->unc_q_up + SMART_ETA_UNC_ACI_GAMMA_S * (ind_up - 0.10),
                0.70,
                3.8
            );
            e->unc_q_lo = smart_eta__clamp(
                e->unc_q_lo + SMART_ETA_UNC_ACI_GAMMA_S * (ind_lo - 0.10),
                0.70,
                3.8
            );
        }
        e->unc_slot_s_t = t;
        e->unc_slot_s_c = c;
        e->unc_slot_s_v = v_pred;
        e->unc_slot_s_sig = sig_slot;
    }

    if (!e->unc_has_slot_m) {
        e->unc_has_slot_m = true;
        e->unc_slot_m_t = t;
        e->unc_slot_m_c = c;
        e->unc_slot_m_v = v_pred;
        e->unc_slot_m_sig = sig_slot;
    } else if (t - e->unc_slot_m_t >= 15.0) {
        double v_real = (c - e->unc_slot_m_c) / (t - e->unc_slot_m_t);
        if (v_real > SMART_ETA_EPS) {
            double z_m = log(e->unc_slot_m_v / v_real) / e->unc_slot_m_sig;
            double ind_up = z_m > e->unc_q_up ? 1.0 : 0.0;
            double ind_lo = (-z_m) > e->unc_q_lo ? 1.0 : 0.0;
            e->unc_q_up = smart_eta__clamp(
                e->unc_q_up + SMART_ETA_UNC_ACI_GAMMA_M * (ind_up - 0.10),
                0.70,
                3.8
            );
            e->unc_q_lo = smart_eta__clamp(
                e->unc_q_lo + SMART_ETA_UNC_ACI_GAMMA_M * (ind_lo - 0.10),
                0.70,
                3.8
            );
        }
        e->unc_slot_m_t = t;
        e->unc_slot_m_c = c;
        e->unc_slot_m_v = v_pred;
        e->unc_slot_m_sig = sig_slot;
    }
}

static inline smart_eta_options smart_eta_default_options(void) {
    smart_eta_options o;
    o.start_time = 0.0;
    o.smoothness = 0.0;
    o.min_update_interval = 0.0;
    o.initial = 0.0;
    return o;
}

static inline void smart_eta__init_state(smart_eta_t *e, double total, double start_time, double initial) {
    double tot = smart_eta__norm_zero(total);
    double st = smart_eta__norm_zero(start_time);
    double init_c = smart_eta__norm_zero(initial);

    e->total = tot;
    e->initial = init_c;
    e->completed = init_c;
    e->elapsed_seconds = 0.0;
    e->has_speed = false;
    e->estimated_speed = 0.0;
    e->is_stalled = false;

    e->start_time = st;
    e->prev_t = st;
    e->prev_c = init_c;
    e->last_t = st;
    e->is_paused = false;
    e->paused_at = 0.0;
    e->paused_total = 0.0;

    bool finished = (tot <= 0.0) || (init_c >= tot);
    if (finished) {
        e->has_base = true;
        e->base_eta = 0.0;
        e->has_eta = true;
        e->eta_seconds = 0.0;
        e->has_bounds = true;
        e->eta_p10 = 0.0;
        e->eta_p90 = 0.0;
        e->has_smooth_end = true;
        e->smooth_t_end = st;
    } else {
        e->has_base = false;
        e->base_eta = 0.0;
        e->has_eta = false;
        e->eta_seconds = 0.0;
        e->has_bounds = false;
        e->eta_p10 = 0.0;
        e->eta_p90 = 0.0;
        e->has_smooth_end = false;
        e->smooth_t_end = 0.0;
    }

    e->num_f = 0.0; e->den_f = 0.0;
    e->num_m = 0.0; e->den_m = 0.0;
    e->num_s = 0.0; e->den_s = 0.0;

    e->act_num = 0.0; e->act_den = 0.0; e->v_active = 0.0;

    e->vol_var = 0.04;
    e->mu_log = 0.0;
    e->has_x = false;
    e->x_prev = 0.0;
    e->cov1 = 0.02;
    e->var1 = 0.05;
    e->n_act = 0.0;

    e->cusum_pos = 0.0; e->cusum_neg = 0.0;

    e->stall_dur = 0.0;
    e->stall_ema_num = 0.0;
    e->stall_ema_den = 0.0;

    e->last_active_t = st;
    e->burst_count = 0.0;
    e->burst_interval_ema = 0.0;
    e->burst_interval_var = 0.0;

    e->low_flow_dur = 0.0;
    e->low_flow_c0 = init_c;
    e->low_flow_t0 = st;
    e->low_flow_v_ema = 0.0;
    e->low_flow_v_var = 0.0;

    e->unc_b_dc = 0.0;
    e->unc_b_dt = 0.0;
    e->unc_mu_x = 0.0;
    e->unc_prev_xb = 0.0;
    e->unc_has_xb = false;
    e->unc_sig_x2 = 0.12;
    e->unc_sig_diff2 = 0.015;
    e->unc_n_b = 0.0;
    e->unc_theta = 0.05;
    e->unc_q_up = SMART_ETA_UNC_Q_UP_INIT;
    e->unc_q_lo = SMART_ETA_UNC_Q_LO_INIT;
    e->unc_has_slot_s = false;
    e->unc_slot_s_t = 0.0;
    e->unc_slot_s_c = 0.0;
    e->unc_slot_s_v = 0.0;
    e->unc_slot_s_sig = 0.06;
    e->unc_has_slot_m = false;
    e->unc_slot_m_t = 0.0;
    e->unc_slot_m_c = 0.0;
    e->unc_slot_m_v = 0.0;
    e->unc_slot_m_sig = 0.06;
}

static inline smart_eta_status smart_eta_init(
    smart_eta_t *e,
    double total,
    const smart_eta_options *opts
) {
    smart_eta_options o = opts ? *opts : smart_eta_default_options();
    if (!e) return SMART_ETA_ERR_NULL_PTR;
    if (!smart_eta__is_finite(total) || total < 0.0) return SMART_ETA_ERR_INVALID_TOTAL;
    if (!smart_eta__is_finite(o.start_time)) return SMART_ETA_ERR_INVALID_START_TIME;
    if (!smart_eta__is_finite(o.smoothness)) return SMART_ETA_ERR_INVALID_SMOOTHNESS;
    if (!smart_eta__is_finite(o.min_update_interval) || o.min_update_interval < 0.0) {
        return SMART_ETA_ERR_INVALID_MIN_UPDATE_INTERVAL;
    }
    if (!smart_eta__is_finite(o.initial) || o.initial < 0.0) {
        return SMART_ETA_ERR_INVALID_INITIAL;
    }

    e->smoothness = smart_eta__norm_zero(smart_eta__clamp(o.smoothness, 0.0, 1.0));
    e->min_update_interval = smart_eta__norm_zero(o.min_update_interval);
    smart_eta__init_state(e, total, o.start_time, o.initial);
    return SMART_ETA_OK;
}

/* Atomically resets an existing estimator while preserving smoothness and min_update_interval. */
static inline smart_eta_status smart_eta_reset(smart_eta_t *e, double total, double start_time) {
    if (!e) return SMART_ETA_ERR_NULL_PTR;
    if (!smart_eta__is_finite(total) || total < 0.0) return SMART_ETA_ERR_INVALID_TOTAL;
    if (!smart_eta__is_finite(start_time)) return SMART_ETA_ERR_INVALID_START_TIME;
    smart_eta__init_state(e, total, start_time, 0.0);
    return SMART_ETA_OK;
}

static inline smart_eta_status smart_eta_set_total(smart_eta_t *e, double total) {
    if (!e) return SMART_ETA_ERR_NULL_PTR;
    if (!smart_eta__is_finite(total) || total < 0.0) return SMART_ETA_ERR_INVALID_TOTAL;
    double tot = smart_eta__norm_zero(total);
    e->total = tot;
    if (tot <= 0.0 || e->completed >= tot) {
        e->is_stalled = false;
        e->has_base = true;
        e->base_eta = 0.0;
        e->has_smooth_end = true;
        e->smooth_t_end = e->last_t;
        e->has_eta = true;
        e->eta_seconds = 0.0;
        e->has_bounds = true;
        e->eta_p10 = 0.0;
        e->eta_p90 = 0.0;
        return SMART_ETA_OK;
    }
    if (e->has_speed && e->estimated_speed > SMART_ETA_EPS) {
        double eta = (tot - e->completed) / e->estimated_speed;
        if (smart_eta__is_finite(eta)) {
            e->has_base = true;
            e->base_eta = eta;
            e->has_smooth_end = true;
            e->smooth_t_end = e->last_t + eta;
            e->has_eta = true;
            e->eta_seconds = eta;
            smart_eta__compute_uncertainty_bounds(e, eta);
        }
    }
    return SMART_ETA_OK;
}

static inline void smart_eta_pause(smart_eta_t *e, double timestamp) {
    if (!e || e->is_paused || !smart_eta__is_finite(timestamp)) return;
    e->is_paused = true;
    e->paused_at = timestamp >= e->last_t ? timestamp : e->last_t;
}

static inline void smart_eta_resume(smart_eta_t *e, double timestamp) {
    if (!e || !e->is_paused || !smart_eta__is_finite(timestamp)) return;
    double pause_dur = timestamp - e->paused_at;
    if (pause_dur < 0.0) pause_dur = 0.0;
    e->paused_total += pause_dur;
    e->prev_t += pause_dur;
    e->last_t += pause_dur;
    e->last_active_t += pause_dur;
    e->low_flow_t0 += pause_dur;
    if (e->has_smooth_end) e->smooth_t_end += pause_dur;
    if (e->unc_has_slot_s) e->unc_slot_s_t += pause_dur;
    if (e->unc_has_slot_m) e->unc_slot_m_t += pause_dur;
    e->is_paused = false;
}

static inline bool smart_eta_predict(const smart_eta_t *e, double timestamp, double *out_eta) {
    if (!e) return false;
    if (e->total <= 0.0 || e->completed >= e->total) {
        if (out_eta) *out_eta = 0.0;
        return true;
    }
    if (!e->has_eta) return false;
    if (e->is_paused || !smart_eta__is_finite(timestamp)) {
        if (out_eta) *out_eta = e->eta_seconds;
        return true;
    }
    double dt_since = timestamp - e->last_t;
    double eta = dt_since > 0.0 ? (e->eta_seconds - dt_since) : e->eta_seconds;
    if (eta < 0.0) eta = 0.0;
    if (out_eta) *out_eta = eta;
    return true;
}

static inline double smart_eta__apply_display_smoothing(
    smart_eta_t *e,
    double raw_eta,
    double timestamp,
    double dt
) {
    if (e->smoothness <= 0.0) return raw_eta;
    double t_end_raw = timestamp + raw_eta;
    if (!e->has_smooth_end) {
        e->smooth_t_end = t_end_raw > timestamp ? t_end_raw : timestamp;
        e->has_smooth_end = true;
        return raw_eta;
    }
    double tau_disp = 0.5 + 11.5 * (e->smoothness * e->smoothness);
    double alpha = 1.0 - exp(-dt / tau_disp);
    double blended = (1.0 - alpha) * e->smooth_t_end + alpha * t_end_raw;
    double next_end = blended > timestamp ? blended : timestamp;
    e->smooth_t_end = next_end;
    return next_end - timestamp;
}

static inline bool smart_eta_eta_seconds(const smart_eta_t *e, double *out_eta) {
    if (!e || !e->has_eta) return false;
    if (out_eta) *out_eta = e->eta_seconds;
    return true;
}

static inline bool smart_eta_eta_p10(const smart_eta_t *e, double *out_p10) {
    if (!e || !e->has_bounds) return false;
    if (out_p10) *out_p10 = e->eta_p10;
    return true;
}

static inline bool smart_eta_eta_p90(const smart_eta_t *e, double *out_p90) {
    if (!e || !e->has_bounds) return false;
    if (out_p90) *out_p90 = e->eta_p90;
    return true;
}

static inline bool smart_eta_eta_bounds(
    const smart_eta_t *e,
    double *out_p10,
    double *out_p90
) {
    if (!e || !e->has_bounds) return false;
    if (out_p10) *out_p10 = e->eta_p10;
    if (out_p90) *out_p90 = e->eta_p90;
    return true;
}

static inline bool smart_eta_speed(const smart_eta_t *e, double *out_speed) {
    if (!e || !e->has_speed) return false;
    if (out_speed) *out_speed = e->estimated_speed;
    return true;
}

static inline double smart_eta_remaining(const smart_eta_t *e) {
    if (!e) return 0.0;
    double rem = e->total - e->completed;
    return rem > 0.0 ? rem : 0.0;
}

static inline double smart_eta_progress(const smart_eta_t *e) {
    if (!e) return 0.0;
    if (e->total <= 0.0) return 1.0;
    return smart_eta__clamp(e->completed / e->total, 0.0, 1.0);
}

static inline bool smart_eta_is_finished(const smart_eta_t *e) {
    return e && (e->total <= 0.0 || e->completed >= e->total);
}

static inline bool smart_eta_is_stalled(const smart_eta_t *e) {
    return e && e->is_stalled;
}

static inline smart_eta_snapshot_t smart_eta_snapshot(const smart_eta_t *e) {
    smart_eta_snapshot_t s;
    memset(&s, 0, sizeof(s));
    if (!e) return s;
    s.completed = e->completed;
    s.total = e->total;
    s.remaining = smart_eta_remaining(e);
    s.progress = smart_eta_progress(e);
    s.elapsed_seconds = e->elapsed_seconds;
    s.has_eta = e->has_eta;
    s.eta_seconds = e->eta_seconds;
    s.has_speed = e->has_speed;
    s.speed = e->estimated_speed;
    s.is_stalled = e->is_stalled;
    s.is_finished = smart_eta_is_finished(e);
    s.is_paused = e->is_paused;
    s.has_bounds = e->has_bounds;
    s.eta_p10 = e->eta_p10;
    s.eta_p90 = e->eta_p90;
    return s;
}

/*
 * Updates the estimator with cumulative completed units at monotonic timestamp (seconds).
 * Returns true if an ETA estimate is available (and writes it to *out_eta if non-NULL).
 * Non-finite inputs (NaN / Inf) are safely ignored without corrupting state.
 */
static inline bool smart_eta_update(
    smart_eta_t *e,
    double completed,
    double timestamp,
    double *out_eta
) {
    if (!e) return false;
    if (e->is_paused || !smart_eta__is_finite(completed) || !smart_eta__is_finite(timestamp)) {
        return smart_eta_eta_seconds(e, out_eta);
    }

    double c = completed > e->completed ? completed : e->completed;
    c = smart_eta__norm_zero(c);
    e->completed = c;

    if (e->total <= 0.0 || c >= e->total) {
        if (timestamp > e->last_t) e->last_t = timestamp;
        if (timestamp > e->prev_t) e->prev_t = timestamp;
        e->prev_c = c;
        double el = e->last_t - e->start_time - e->paused_total;
        e->elapsed_seconds = el > 0.0 ? el : 0.0;
        e->is_stalled = false;
        e->has_smooth_end = true;
        e->smooth_t_end = e->last_t;
        e->has_base = true;
        e->base_eta = 0.0;
        e->has_eta = true;
        e->eta_seconds = 0.0;
        e->has_bounds = true;
        e->eta_p10 = 0.0;
        e->eta_p90 = 0.0;
        if (out_eta) *out_eta = 0.0;
        return true;
    }

    if (timestamp <= e->last_t) {
        return smart_eta_eta_seconds(e, out_eta);
    }

    double dt = timestamp - e->prev_t;
    if (dt <= 0.0) {
        return smart_eta_eta_seconds(e, out_eta);
    }

    if (e->min_update_interval > 0.0 && dt < e->min_update_interval && e->has_base) {
        e->last_t = timestamp;
        double el = timestamp - e->start_time - e->paused_total;
        e->elapsed_seconds = el > 0.0 ? el : 0.0;
        double fast_eta = e->base_eta - dt;
        if (fast_eta < 0.0) fast_eta = 0.0;
        e->has_eta = true;
        e->eta_seconds = fast_eta;
        if (out_eta) *out_eta = fast_eta;
        return true;
    }

    double dc = c - e->prev_c;
    e->last_t = timestamp;
    e->prev_t = timestamp;
    e->prev_c = c;
    double el_now = timestamp - e->start_time - e->paused_total;
    e->elapsed_seconds = el_now > 0.0 ? el_now : 0.0;
    double remaining = e->total - c;
    if (remaining < 0.0) remaining = 0.0;

    if (e->elapsed_seconds <= 0.0) {
        return smart_eta_eta_seconds(e, out_eta);
    }

    double work_done = c - e->initial;
    if (work_done < 0.0) work_done = 0.0;
    double v_inst = dc / dt;
    double v_cum = work_done > 0.0 ? (work_done / e->elapsed_seconds) : 0.0;

    /* Bias-corrected continuous-time multi-scale EMAs. */
    double df = exp(-dt / SMART_ETA_TAU_FAST);
    double dm = exp(-dt / SMART_ETA_TAU_MID);
    double ds = exp(-dt / SMART_ETA_TAU_SLOW);

    e->num_f = df * e->num_f + dc;
    e->den_f = df * e->den_f + dt;
    e->num_m = dm * e->num_m + dc;
    e->den_m = dm * e->den_m + dt;
    e->num_s = ds * e->num_s + dc;
    e->den_s = ds * e->den_s + dt;

    double vf_raw = e->den_f > SMART_ETA_EPS ? (e->num_f / e->den_f) : 0.0;
    double vm_raw = e->den_m > SMART_ETA_EPS ? (e->num_m / e->den_m) : 0.0;
    double vs_raw = e->den_s > SMART_ETA_EPS ? (e->num_s / e->den_s) : 0.0;

    /* Detect temporary stall / disconnect. */
    double v_ref = e->v_active;
    if (v_ref <= SMART_ETA_EPS) {
        v_ref = v_cum > vm_raw ? v_cum : vm_raw;
        if (v_ref < SMART_ETA_EPS) v_ref = SMART_ETA_EPS;
    }
    bool raw_stalled = (dc <= 0.0) || (v_inst < 0.05 * v_ref);

    if (raw_stalled && dc > 0.0) {
        if (e->low_flow_dur == 0.0) {
            e->low_flow_c0 = c - dc;
            e->low_flow_t0 = timestamp - dt;
            e->low_flow_v_ema = v_inst;
            e->low_flow_v_var = 0.0;
        } else {
            double vi_s = v_inst > SMART_ETA_EPS ? v_inst : SMART_ETA_EPS;
            double ve_s = e->low_flow_v_ema > SMART_ETA_EPS ? e->low_flow_v_ema : SMART_ETA_EPS;
            double dv_lf = log(vi_s / ve_s);
            double dv2 = dv_lf * dv_lf;
            if (dv2 > 4.0) dv2 = 4.0;
            e->low_flow_v_ema = 0.7 * e->low_flow_v_ema + 0.3 * v_inst;
            e->low_flow_v_var = 0.7 * e->low_flow_v_var + 0.3 * dv2;
        }
        e->low_flow_dur += dt;
        double lf_vol = sqrt(e->low_flow_v_var > 0.0 ? e->low_flow_v_var : 0.0);
        if (e->low_flow_dur >= 5.0 && lf_vol <= 0.28) {
            raw_stalled = false;
            double span_t = timestamp - e->low_flow_t0;
            if (span_t < dt) span_t = dt;
            double v_avg = (c - e->low_flow_c0) / span_t;
            double v_tier = v_avg > v_inst ? v_avg : v_inst;
            e->v_active = v_tier;
            if (e->act_den > e->low_flow_dur) e->act_den = e->low_flow_dur;
            e->act_num = v_tier * e->act_den;
            e->low_flow_dur = 0.0;
        }
    } else {
        e->low_flow_dur = 0.0;
    }

    bool stalled = raw_stalled;
    e->is_stalled = stalled;

    double ds_ema = exp(-dt / 50.0);
    e->stall_ema_num = ds_ema * e->stall_ema_num + (stalled ? dt : 0.0);
    e->stall_ema_den = ds_ema * e->stall_ema_den + dt;

    if (stalled) {
        e->stall_dur += dt;
    } else {
        double gap = timestamp - e->last_active_t;
        if (e->stall_dur > 0.0 && gap > dt * 1.5) {
            e->burst_count += 1.0;
            if (e->burst_count == 1.0) {
                e->burst_interval_ema = gap;
                e->burst_interval_var = 0.0;
            } else {
                double diff_g = gap - e->burst_interval_ema;
                e->burst_interval_ema = 0.7 * e->burst_interval_ema + 0.3 * gap;
                e->burst_interval_var = 0.7 * e->burst_interval_var + 0.3 * (diff_g * diff_g);
            }
        } else if (e->stall_dur == 0.0) {
            e->burst_count = e->burst_count > 0.5 ? (e->burst_count - 0.5) : 0.0;
        }

        double b_ema_s = e->burst_interval_ema > SMART_ETA_EPS ? e->burst_interval_ema : SMART_ETA_EPS;
        double cv_gap_act = sqrt(e->burst_interval_var > 0.0 ? e->burst_interval_var : 0.0) / b_ema_s;
        bool chunked_confirmed = (e->burst_count >= 3.0) && (cv_gap_act < 0.65);

        double eff_dt_act = (chunked_confirmed && e->stall_dur > 0.0) ? gap : dt;
        e->last_active_t = timestamp;
        e->stall_dur = 0.0;

        double da = exp(-eff_dt_act / 25.0);
        e->act_num = da * e->act_num + dc;
        e->act_den = da * e->act_den + eff_dt_act;
        e->v_active = e->act_num / e->act_den;

        if (v_inst > SMART_ETA_EPS && vs_raw > SMART_ETA_EPS && v_cum > SMART_ETA_EPS) {
            double v_obs = chunked_confirmed ? (dc / eff_dt_act) : v_inst;
            if (v_obs < SMART_ETA_EPS) v_obs = SMART_ETA_EPS;
            double dev = log(v_obs / vs_raw);
            double c_dec = exp(-dt / 60.0);
            double a_v = 1.0 - c_dec;
            double dev2 = dev * dev;
            if (dev2 > 4.0) dev2 = 4.0;
            e->vol_var = c_dec * e->vol_var + a_v * dev2;

            double x_inst = log(v_obs);
            if (!e->has_x) {
                e->mu_log = x_inst;
                e->x_prev = x_inst;
                e->has_x = true;
            } else {
                double d_prev = e->x_prev - e->mu_log;
                e->mu_log = c_dec * e->mu_log + a_v * x_inst;
                double d_curr = x_inst - e->mu_log;
                double dc2 = d_curr * d_curr;
                if (dc2 > 5.0) dc2 = 5.0;
                e->var1 = c_dec * e->var1 + a_v * dc2;
                e->cov1 = c_dec * e->cov1 + a_v * smart_eta__clamp(d_prev * d_curr, -2.0, 5.0);
                e->x_prev = x_inst;
                e->n_act += 1.0;
            }

            double diff_cum = smart_eta__clamp(log(v_obs / v_cum), -2.0, 2.0);
            double cp = c_dec * e->cusum_pos + (diff_cum - 0.15) * dt;
            double cn = c_dec * e->cusum_neg + (-diff_cum - 0.15) * dt;
            e->cusum_pos = cp > 0.0 ? cp : 0.0;
            e->cusum_neg = cn > 0.0 ? cn : 0.0;
        }
    }

    double b_ema_s2 = e->burst_interval_ema > SMART_ETA_EPS ? e->burst_interval_ema : SMART_ETA_EPS;
    double cv_gap = sqrt(e->burst_interval_var > 0.0 ? e->burst_interval_var : 0.0) / b_ema_s2;
    double max_b_int = e->burst_interval_ema > 2.0 ? e->burst_interval_ema : 2.0;
    bool is_chunked_mode = (e->burst_count >= 3.0) && (cv_gap < 0.65) && (e->stall_dur <= 1.5 * max_b_int);

    if (v_cum <= SMART_ETA_EPS) {
        e->has_smooth_end = false;
        e->has_base = false;
        e->has_eta = false;
        e->eta_seconds = 0.0;
        e->has_bounds = false;
        e->eta_p10 = 0.0;
        e->eta_p90 = 0.0;
        return false;
    }

    double floor_v = v_cum * 0.03;
    double v_fast = vf_raw > floor_v ? vf_raw : floor_v;
    double v_mid = vm_raw > floor_v ? vm_raw : floor_v;
    double v_slow = vs_raw > floor_v ? vs_raw : floor_v;

    /* Online lag-1 autocorrelation persistence. */
    double shrink = e->n_act / (e->n_act + 12.0);
    double var1_safe = e->var1 > 0.02 ? e->var1 : 0.02;
    double acf1 = smart_eta__clamp(e->cov1 / var1_safe, 0.0, 0.95);
    double acf_eff = (1.0 - shrink) * 0.55 + shrink * acf1;
    double acf_trust = smart_eta__clamp(
        (0.35 + SMART_ETA_ACF_GAIN * acf_eff) / (0.35 + SMART_ETA_ACF_GAIN * 0.65),
        0.2,
        1.0
    );

    /* Remaining horizon gate. */
    double denom_h = v_mid > (v_cum * 0.25) ? v_mid : (v_cum * 0.25);
    double eta_rough = remaining / denom_h;
    double h_short = 1.0 / (1.0 + pow(eta_rough / SMART_ETA_HORIZON_SCALE, SMART_ETA_HORIZON_POWER));

    double vol = sqrt(e->vol_var > 1e-4 ? e->vol_var : 1e-4);
    double vol_trust = 1.0 / (1.0 + SMART_ETA_VOL_DAMPING * vol);

    /* Asymmetric regime-shift detector. */
    double log_mid_cum = log(v_mid / v_cum);
    double z_signed = log_mid_cum / (vol + 0.08);
    double norm_t = e->elapsed_seconds * 0.15 + 4.0;
    if (norm_t < 1.0) norm_t = 1.0;

    double reg_score;
    double reg_thresh;
    if (z_signed < 0.0) {
        reg_score = fabs(z_signed) + 0.5 * (e->cusum_neg / norm_t);
        reg_thresh = SMART_ETA_REGIME_NEG_THRESH;
    } else {
        reg_score = fabs(z_signed) + 0.5 * (e->cusum_pos / norm_t);
        reg_thresh = SMART_ETA_REGIME_POS_THRESH;
    }

    double x_reg = smart_eta__clamp((reg_score - reg_thresh) * SMART_ETA_REGIME_SLOPE, -12.0, 12.0);
    double r_shift = 1.0 / (1.0 + exp(-x_reg));

    /* Physics-bounded early slow-start ramp gate. */
    double early_decay = exp(-e->elapsed_seconds / SMART_ETA_RAMP_TAU);
    double lr = log(v_fast / v_cum);
    double ramp_ratio = lr > 0.0 ? lr : 0.0;
    double ramp_gate = 1.0 - exp(-SMART_ETA_RAMP_GAIN * early_decay * ramp_ratio);

    double max_hr = h_short > ramp_gate ? h_short : ramp_gate;
    double w_fast = SMART_ETA_W_FAST_MAX
        * (0.20 + 0.80 * max_hr)
        * vol_trust
        * acf_trust
        * (0.5 + 0.5 * r_shift)
        + 0.85 * ramp_gate;
    double w_mid = SMART_ETA_W_MID_BASE
        * (0.35 + 0.65 * h_short + 0.9 * r_shift)
        * (0.4 + 0.6 * vol_trust)
        * (0.4 + 0.6 * acf_trust);
    double w_slow = SMART_ETA_W_SLOW_BASE
        * (1.0 - 0.5 * h_short)
        * (1.0 - 0.35 * r_shift)
        * (1.0 - 0.7 * ramp_gate);
    double w_cum_raw = (1.0 - h_short)
        * (1.0 - 0.85 * r_shift)
        * (1.0 - 0.90 * ramp_gate)
        * (0.6 + 0.8 * (1.0 - acf_trust * vol_trust));
    double w_cum = w_cum_raw > 0.02 ? w_cum_raw : 0.02;

    double w_sum = w_fast + w_mid + w_slow + w_cum;
    double v_pred = (w_fast * v_fast + w_mid * v_mid + w_slow * v_slow + w_cum * v_cum) / w_sum;
    double j_exp = SMART_ETA_JENSEN_BOOST * e->vol_var;
    if (j_exp > 0.30) j_exp = 0.30;
    v_pred *= exp(j_exp);

    double raw_eta;
    if (stalled && e->v_active > SMART_ETA_EPS && !is_chunked_mode) {
        double den_s = e->stall_ema_den > SMART_ETA_EPS ? e->stall_ema_den : SMART_ETA_EPS;
        double stall_frac = e->stall_ema_num / den_s;
        double duty_f = 1.0 - SMART_ETA_STALL_DUTY_WEIGHT * stall_frac;
        if (duty_f < 0.20) duty_f = 0.20;
        double v_act_eff = e->v_active * duty_f;
        double v_blend = 0.5 * v_pred + 0.5 * v_act_eff;
        double v_eff = v_blend > floor_v ? v_blend : floor_v;
        double beta_m1 = SMART_ETA_STALL_BETA - 1.0;
        if (beta_m1 < 0.25) beta_m1 = 0.25;
        double rem_stall = (SMART_ETA_STALL_ALPHA + e->stall_dur) / beta_m1;
        e->has_speed = true;
        e->estimated_speed = v_eff;
        raw_eta = (remaining / v_eff) + rem_stall;
    } else if (is_chunked_mode) {
        double v_c = 0.5 * v_cum + 0.3 * v_slow + 0.2 * v_mid;
        double v_chunk = v_c > floor_v ? v_c : floor_v;
        e->has_speed = true;
        e->estimated_speed = v_chunk;
        raw_eta = remaining / v_chunk;
    } else {
        if (v_pred <= SMART_ETA_EPS) {
            e->has_smooth_end = false;
            e->has_base = false;
            e->has_eta = false;
            e->eta_seconds = 0.0;
            e->has_bounds = false;
            e->eta_p10 = 0.0;
            e->eta_p90 = 0.0;
            e->has_speed = false;
            e->estimated_speed = 0.0;
            return false;
        }
        e->has_speed = true;
        e->estimated_speed = v_pred;
        raw_eta = remaining / v_pred;
    }

    if (!smart_eta__is_finite(raw_eta)) {
        e->has_smooth_end = false;
        e->has_base = false;
        e->has_eta = false;
        e->eta_seconds = 0.0;
        e->has_bounds = false;
        e->eta_p10 = 0.0;
        e->eta_p90 = 0.0;
        return false;
    }

    double eta_out = smart_eta__apply_display_smoothing(e, raw_eta, timestamp, dt);
    e->has_base = true;
    e->base_eta = eta_out;
    e->has_eta = true;
    e->eta_seconds = eta_out;
    smart_eta__update_uncertainty(e, timestamp, c, dc, dt, remaining, eta_out);
    if (out_eta) *out_eta = eta_out;
    return true;
}

static inline bool smart_eta_advance(
    smart_eta_t *e,
    double delta,
    double timestamp,
    double *out_eta
) {
    if (!e) return false;
    if (!smart_eta__is_finite(delta)) {
        return smart_eta_eta_seconds(e, out_eta);
    }
    double d = delta > 0.0 ? delta : 0.0;
    return smart_eta_update(e, e->completed + d, timestamp, out_eta);
}

/*
 * Formats remaining seconds into buf (locale-independent, exact 1:1 parity with Python/TS/Rust/C#/Go).
 * Returns the number of characters written (excluding NUL), or 0 if buf is NULL or buf_size == 0.
 */
static inline size_t smart_eta_format_eta(
    double seconds,
    bool has_eta,
    char *buf,
    size_t buf_size
) {
    if (!buf || buf_size == 0) return 0;
    int n;
    if (!has_eta || !smart_eta__is_finite(seconds)) {
        n = snprintf(buf, buf_size, "--:--");
    } else {
        double clamped = seconds <= 0.0 ? 0.0 : seconds;
        if (clamped >= SMART_ETA_MAX_FORMAT_SECS) {
            n = snprintf(buf, buf_size, "--:--");
        } else {
            unsigned long long sec = (unsigned long long)floor(clamped + 0.5);
            if (sec < 60ULL) {
                n = snprintf(buf, buf_size, "%llus", sec);
            } else {
                unsigned long long mins = sec / 60ULL;
                unsigned long long rem_s = sec % 60ULL;
                if (mins < 60ULL) {
                    n = snprintf(buf, buf_size, "%llum %02llus", mins, rem_s);
                } else {
                    unsigned long long hrs = mins / 60ULL;
                    unsigned long long rem_m = mins % 60ULL;
                    if (hrs < 24ULL) {
                        n = snprintf(buf, buf_size, "%lluh %02llum", hrs, rem_m);
                    } else {
                        unsigned long long days = hrs / 24ULL;
                        unsigned long long rem_h = hrs % 24ULL;
                        n = snprintf(buf, buf_size, "%llud %02lluh", days, rem_h);
                    }
                }
            }
        }
    }
    if (n < 0) {
        buf[0] = '\0';
        return 0;
    }
    return (size_t)n >= buf_size ? (buf_size - 1) : (size_t)n;
}

/*
 * Formats calibrated (p10, p90) ETA bounds into buf (e.g. "1m 15s - 2m 10s").
 * Returns the number of characters written (excluding NUL), or 0 if buf is NULL or buf_size == 0.
 */
static inline size_t smart_eta_format_eta_range(
    double low,
    double high,
    bool has_bounds,
    char *buf,
    size_t buf_size
) {
    if (!buf || buf_size == 0) return 0;
    int n;
    if (!has_bounds || !smart_eta__is_finite(low) || !smart_eta__is_finite(high)) {
        n = snprintf(buf, buf_size, "--:--");
    } else {
        char s_lo[48];
        char s_hi[48];
        smart_eta_format_eta(low, true, s_lo, sizeof(s_lo));
        smart_eta_format_eta(high, true, s_hi, sizeof(s_hi));
        if (strcmp(s_lo, s_hi) == 0) {
            n = snprintf(buf, buf_size, "%s", s_lo);
        } else {
            n = snprintf(buf, buf_size, "%s - %s", s_lo, s_hi);
        }
    }
    if (n < 0) {
        buf[0] = '\0';
        return 0;
    }
    return (size_t)n >= buf_size ? (buf_size - 1) : (size_t)n;
}

/*
 * Formats speed into buf using an invariant '.' decimal separator regardless of LC_NUMERIC.
 * Pass NULL or "B" for binary 1024-based byte suffixes (B/s .. TB/s).
 */
static inline size_t smart_eta_format_speed(
    double speed,
    bool has_speed,
    const char *unit,
    char *buf,
    size_t buf_size
) {
    static const char *const k_byte_suffixes[5] = {"B/s", "KB/s", "MB/s", "GB/s", "TB/s"};
    if (!buf || buf_size == 0) return 0;
    const char *u = (unit && unit[0] != '\0') ? unit : "B";
    int n;
    if (!has_speed || !smart_eta__is_finite(speed)) {
        n = snprintf(buf, buf_size, "-- %s/s", u);
    } else {
        double val = speed <= 0.0 ? 0.0 : speed;
        const char *suffix = NULL;
        bool is_bytes = (u[0] == 'B' && u[1] == '\0');
        if (is_bytes) {
            size_t idx = 0;
            while (val >= 1024.0 && idx < 4) {
                val /= 1024.0;
                idx++;
            }
            suffix = k_byte_suffixes[idx];
        }
        /* Locale-independent 1-decimal rounding using integer tenths when within uint64 range. */
        if (val < 1e17) {
            unsigned long long tenths = (unsigned long long)floor(val * 10.0 + 0.5);
            unsigned long long whole = tenths / 10ULL;
            unsigned long long frac = tenths % 10ULL;
            if (is_bytes) {
                n = snprintf(buf, buf_size, "%llu.%llu %s", whole, frac, suffix);
            } else {
                n = snprintf(buf, buf_size, "%llu.%llu %s/s", whole, frac, u);
            }
        } else {
            if (is_bytes) {
                n = snprintf(buf, buf_size, "%.1e %s", val, suffix);
            } else {
                n = snprintf(buf, buf_size, "%.1e %s/s", val, u);
            }
            /* Normalize locale comma decimal separator in numeric prefix to '.'. */
            if (n > 0) {
                size_t limit = (size_t)n < buf_size ? (size_t)n : (buf_size - 1);
                for (size_t i = 0; i < limit && buf[i] != ' '; i++) {
                    if (buf[i] == ',') {
                        buf[i] = '.';
                        break;
                    }
                }
            }
        }
    }
    if (n < 0) {
        buf[0] = '\0';
        return 0;
    }
    return (size_t)n >= buf_size ? (buf_size - 1) : (size_t)n;
}

/* ============================================================================
 * Multi-factor O(K) online ETA estimator (smart_eta_mf_t)
 * Zero heap allocations; fixed compile-time capacity SMART_ETA_MAX_FACTORS.
 * ============================================================================ */

#ifndef SMART_ETA_MAX_FACTORS
#define SMART_ETA_MAX_FACTORS 16
#endif

#define SMART_ETA_MF_R0              0.04
#define SMART_ETA_MF_NU              3.0
#define SMART_ETA_MF_Q_BASE          0.0012
#define SMART_ETA_MF_Q_SHIFT         0.30
#define SMART_ETA_MF_V_INIT          1.8
#define SMART_ETA_MF_V_MIN           0.008
#define SMART_ETA_MF_V_MAX           4.0
#define SMART_ETA_MF_EPS_MIX         0.06
#define SMART_ETA_MF_CUSUM_CLIP      0.70
#define SMART_ETA_MF_CUSUM_THRESH    0.20
#define SMART_ETA_MF_CUSUM_DRIFT     0.18
#define SMART_ETA_MF_CUSUM_DECAY     0.35
#define SMART_ETA_MF_CUSUM_DEADZONE  0.72
#define SMART_ETA_MF_CUSUM_SCALE     1.15
#define SMART_ETA_MF_CUSUM_CAP       4.0
#define SMART_ETA_MF_STEP_CLIP       1.2
#define SMART_ETA_MF_MIN_ALPHA       1e-6
#define SMART_ETA_MF_MAX_ALPHA       1e8
#define SMART_ETA_MF_LO_THETA        (-13.815510557964274)
#define SMART_ETA_MF_HI_THETA        18.420680743952367
#define SMART_ETA_MF_INIT_THETA      2.302585092994046
#define SMART_ETA_MF_DUTY_TAU        40.0
#define SMART_ETA_MF_MIN_DUTY        0.25
#define SMART_ETA_MF_STALL_THRESHOLD 2.0
#define SMART_ETA_MF_LOMAX_ALPHA     2.5
#define SMART_ETA_MF_LOMAX_DENOM     2.5

typedef struct smart_eta_mf_options {
    double start_time;      /* Initial timestamp in seconds (default 0.0). */
    double smoothness;      /* UI display smoothing in [0.0, 1.0] (default 0.0). */
    const double *initial;  /* Optional array of k initial completed values (NULL for zeros). */
} smart_eta_mf_options;

typedef struct smart_eta_mf_state {
    size_t k;
    double smoothness;
    double start_time;
    double last_t;
    double totals[SMART_ETA_MAX_FACTORS];
    double completed[SMART_ETA_MAX_FACTORS];
    double prev_u[SMART_ETA_MAX_FACTORS];
    double theta[SMART_ETA_MAX_FACTORS];
    double v_diag[SMART_ETA_MAX_FACTORS];
    bool initialized;
    double active_time;
    double stall_time;
    double duty_ema;
    double cusum_pos;
    double cusum_neg;
    bool has_eta;
    double disp_eta;
    bool has_raw_eta;
    double raw_eta;
    bool is_done;
    bool is_stalled;
    bool is_paused;
    double paused_at;
    double paused_total;
} smart_eta_mf_t;

static inline smart_eta_mf_options smart_eta_mf_default_options(void) {
    smart_eta_mf_options o;
    o.start_time = 0.0;
    o.smoothness = 0.0;
    o.initial = NULL;
    return o;
}

static inline double smart_eta_mf__effective_time(const smart_eta_mf_t *e, double timestamp) {
    if (e->is_paused) {
        return e->paused_at - e->paused_total;
    }
    return timestamp - e->paused_total;
}

static inline smart_eta_status smart_eta_mf_init(
    smart_eta_mf_t *e,
    const double *totals,
    size_t k,
    const smart_eta_mf_options *opts
) {
    smart_eta_mf_options o = opts ? *opts : smart_eta_mf_default_options();
    if (!e || !totals) return SMART_ETA_ERR_NULL_PTR;
    if (k == 0 || k > (size_t)SMART_ETA_MAX_FACTORS) return SMART_ETA_ERR_INVALID_COUNT;
    if (!smart_eta__is_finite(o.start_time)) return SMART_ETA_ERR_INVALID_START_TIME;
    if (!smart_eta__is_finite(o.smoothness) || o.smoothness < 0.0 || o.smoothness > 1.0) {
        return SMART_ETA_ERR_INVALID_SMOOTHNESS;
    }
    for (size_t j = 0; j < k; j++) {
        if (!smart_eta__is_finite(totals[j]) || totals[j] <= 0.0) {
            return SMART_ETA_ERR_INVALID_TOTAL;
        }
        if (o.initial) {
            if (!smart_eta__is_finite(o.initial[j]) || o.initial[j] < 0.0) {
                return SMART_ETA_ERR_INVALID_INITIAL;
            }
        }
    }

    e->k = k;
    e->smoothness = smart_eta__norm_zero(o.smoothness);
    e->start_time = smart_eta__norm_zero(o.start_time);
    e->last_t = e->start_time;

    bool all_done = true;
    for (size_t j = 0; j < k; j++) {
        double tot = totals[j];
        double init_v = o.initial ? o.initial[j] : 0.0;
        double comp = init_v < tot ? init_v : tot;
        e->totals[j] = tot;
        e->completed[j] = smart_eta__norm_zero(comp);
        e->prev_u[j] = e->completed[j] / tot;
        e->theta[j] = SMART_ETA_MF_INIT_THETA;
        e->v_diag[j] = SMART_ETA_MF_V_INIT;
        if (e->completed[j] < tot) {
            all_done = false;
        }
    }

    e->initialized = false;
    e->active_time = 0.0;
    e->stall_time = 0.0;
    e->duty_ema = 1.0;
    e->cusum_pos = 0.0;
    e->cusum_neg = 0.0;
    e->is_done = all_done;
    e->has_eta = all_done;
    e->disp_eta = 0.0;
    e->has_raw_eta = all_done;
    e->raw_eta = 0.0;
    e->is_stalled = false;
    e->is_paused = false;
    e->paused_at = 0.0;
    e->paused_total = 0.0;
    return SMART_ETA_OK;
}

static inline void smart_eta_mf_pause(smart_eta_mf_t *e, double timestamp) {
    if (!e || e->is_paused || !smart_eta__is_finite(timestamp)) return;
    e->is_paused = true;
    e->paused_at = timestamp;
}

static inline void smart_eta_mf_resume(smart_eta_mf_t *e, double timestamp) {
    if (!e || !e->is_paused || !smart_eta__is_finite(timestamp)) return;
    if (timestamp > e->paused_at) {
        e->paused_total += timestamp - e->paused_at;
    }
    e->is_paused = false;
}

static inline smart_eta_status smart_eta_mf_set_totals(
    smart_eta_mf_t *e,
    const double *totals,
    size_t k
) {
    if (!e || !totals) return SMART_ETA_ERR_NULL_PTR;
    if (k != e->k) return SMART_ETA_ERR_INVALID_COUNT;
    for (size_t j = 0; j < k; j++) {
        if (!smart_eta__is_finite(totals[j]) || totals[j] <= 0.0) {
            return SMART_ETA_ERR_INVALID_TOTAL;
        }
    }
    bool all_done = true;
    for (size_t j = 0; j < k; j++) {
        double scale_ratio = totals[j] / e->totals[j];
        e->theta[j] = smart_eta__clamp(
            e->theta[j] + log(scale_ratio),
            SMART_ETA_MF_LO_THETA,
            SMART_ETA_MF_HI_THETA
        );
        e->totals[j] = totals[j];
        double u = e->completed[j] / e->totals[j];
        e->prev_u[j] = u < 1.0 ? u : 1.0;
        if (e->completed[j] < e->totals[j]) {
            all_done = false;
        }
    }
    e->is_done = all_done;
    if (all_done) {
        e->has_raw_eta = true;
        e->raw_eta = 0.0;
        e->has_eta = true;
        e->disp_eta = 0.0;
    }
    return SMART_ETA_OK;
}

static inline bool smart_eta_mf_eta_seconds(const smart_eta_mf_t *e, double *out_eta) {
    if (!e || !e->has_eta) return false;
    if (out_eta) *out_eta = e->disp_eta;
    return true;
}

static inline double smart_eta_mf_progress(const smart_eta_mf_t *e) {
    if (!e || e->k == 0) return 0.0;
    double sum = 0.0;
    for (size_t j = 0; j < e->k; j++) {
        sum += e->completed[j] / e->totals[j];
    }
    return sum / (double)e->k;
}

static inline bool smart_eta_mf_is_done(const smart_eta_mf_t *e) {
    return e && e->is_done;
}

static inline bool smart_eta_mf_is_stalled(const smart_eta_mf_t *e) {
    return e && e->is_stalled;
}

static inline bool smart_eta_mf_is_paused(const smart_eta_mf_t *e) {
    return e && e->is_paused;
}

static inline double smart_eta_mf_elapsed(const smart_eta_mf_t *e) {
    if (!e) return 0.0;
    double el = e->last_t - e->start_time;
    return el > 0.0 ? el : 0.0;
}

static inline bool smart_eta_mf_update(
    smart_eta_mf_t *e,
    const double *completed,
    size_t k,
    double timestamp,
    double *out_eta
) {
    if (!e || !completed || k != e->k || !smart_eta__is_finite(timestamp)) {
        return smart_eta_mf_eta_seconds(e, out_eta);
    }
    for (size_t j = 0; j < k; j++) {
        if (!smart_eta__is_finite(completed[j]) || completed[j] < 0.0) {
            return smart_eta_mf_eta_seconds(e, out_eta);
        }
    }

    double t = smart_eta_mf__effective_time(e, timestamp);
    double u[SMART_ETA_MAX_FACTORS];
    bool all_done = true;

    for (size_t j = 0; j < k; j++) {
        if (completed[j] > e->completed[j]) {
            e->completed[j] = completed[j] < e->totals[j] ? completed[j] : e->totals[j];
        }
        double uj = e->completed[j] / e->totals[j];
        u[j] = uj < 1.0 ? uj : 1.0;
        if (e->completed[j] < e->totals[j]) {
            all_done = false;
        }
    }

    if (all_done) {
        for (size_t j = 0; j < k; j++) e->prev_u[j] = u[j];
        if (t > e->last_t) e->last_t = t;
        e->is_done = true;
        e->is_stalled = false;
        e->has_raw_eta = true;
        e->raw_eta = 0.0;
        e->has_eta = true;
        e->disp_eta = 0.0;
        if (out_eta) *out_eta = 0.0;
        return true;
    }

    double dt = t - e->last_t;
    if (dt <= 0.0) {
        for (size_t j = 0; j < k; j++) e->prev_u[j] = u[j];
        return smart_eta_mf_eta_seconds(e, out_eta);
    }

    double du[SMART_ETA_MAX_FACTORS];
    double du_sum = 0.0;
    for (size_t j = 0; j < k; j++) {
        double d = u[j] - e->prev_u[j];
        du[j] = d > 0.0 ? d : 0.0;
        du_sum += du[j];
        e->prev_u[j] = u[j];
    }
    e->last_t = t;

    double a_duty = 1.0 - exp(-dt / SMART_ETA_MF_DUTY_TAU);
    if (du_sum <= 1e-12) {
        e->stall_time += dt;
        e->duty_ema = (1.0 - a_duty) * e->duty_ema;
        e->is_stalled = (e->stall_time >= SMART_ETA_MF_STALL_THRESHOLD);
    } else {
        e->active_time += dt;
        e->stall_time = 0.0;
        e->duty_ema = (1.0 - a_duty) * e->duty_ema + a_duty;
        e->is_stalled = false;
        if (!e->initialized) {
            double init_a = smart_eta__clamp(
                dt / du_sum,
                SMART_ETA_MF_MIN_ALPHA,
                SMART_ETA_MF_MAX_ALPHA
            );
            double init_th = log(init_a);
            for (size_t j = 0; j < k; j++) {
                e->theta[j] = init_th;
            }
            e->initialized = true;
        }

        double alphas[SMART_ETA_MAX_FACTORS];
        double pred_dt = 0.0;
        for (size_t j = 0; j < k; j++) {
            alphas[j] = exp(e->theta[j]);
            pred_dt += alphas[j] * du[j];
        }
        if (pred_dt < 1e-9) pred_dt = 1e-9;

        double e_t = log(dt / pred_dt);

        /* 2-Streak CUSUM gate: single outlier stays below deadzone -> shift = 0.0. */
        double c_lr = smart_eta__clamp(
            e_t,
            -SMART_ETA_MF_CUSUM_CLIP,
            SMART_ETA_MF_CUSUM_CLIP
        );

        if (c_lr > SMART_ETA_MF_CUSUM_THRESH) {
            double c_val = e->cusum_pos + c_lr - SMART_ETA_MF_CUSUM_DRIFT;
            e->cusum_pos = c_val < SMART_ETA_MF_CUSUM_CAP ? c_val : SMART_ETA_MF_CUSUM_CAP;
            e->cusum_neg *= SMART_ETA_MF_CUSUM_DECAY;
        } else if (c_lr < -SMART_ETA_MF_CUSUM_THRESH) {
            double c_val = e->cusum_neg - c_lr - SMART_ETA_MF_CUSUM_DRIFT;
            e->cusum_neg = c_val < SMART_ETA_MF_CUSUM_CAP ? c_val : SMART_ETA_MF_CUSUM_CAP;
            e->cusum_pos *= SMART_ETA_MF_CUSUM_DECAY;
        } else {
            e->cusum_pos *= SMART_ETA_MF_CUSUM_DECAY;
            e->cusum_neg *= SMART_ETA_MF_CUSUM_DECAY;
        }

        double peak_c = e->cusum_pos > e->cusum_neg ? e->cusum_pos : e->cusum_neg;
        double shift = smart_eta__clamp(
            (peak_c - SMART_ETA_MF_CUSUM_DEADZONE) / SMART_ETA_MF_CUSUM_SCALE,
            0.0,
            1.0
        );

        double q_vec[SMART_ETA_MAX_FACTORS];
        double hq = 0.0;
        for (size_t j = 0; j < k; j++) {
            double hj = (1.0 - SMART_ETA_MF_EPS_MIX) * ((alphas[j] * du[j]) / pred_dt)
                + SMART_ETA_MF_EPS_MIX * (du[j] / du_sum);
            double vj = e->v_diag[j] + SMART_ETA_MF_Q_BASE * hj + SMART_ETA_MF_Q_SHIFT * shift;
            if (vj > SMART_ETA_MF_V_MAX) vj = SMART_ETA_MF_V_MAX;
            e->v_diag[j] = vj;
            double qj = vj * hj;
            q_vec[j] = qj;
            hq += hj * qj;
        }

        double s0 = hq + SMART_ETA_MF_R0;
        double s0_safe = s0 > 1e-9 ? s0 : 1e-9;
        double w_rob_base = (SMART_ETA_MF_NU + 1.0) / (SMART_ETA_MF_NU + (e_t * e_t) / s0_safe);
        double w_rob = pow(w_rob_base, 1.0 - shift);
        double w_rob_safe = w_rob > 0.015 ? w_rob : 0.015;
        double r_eff = SMART_ETA_MF_R0 / w_rob_safe;

        double s_tot = hq + r_eff;
        if (s_tot > 1e-12) {
            for (size_t j = 0; j < k; j++) {
                double k_gain = q_vec[j] / s_tot;
                double step = smart_eta__clamp(
                    k_gain * e_t,
                    -SMART_ETA_MF_STEP_CLIP,
                    SMART_ETA_MF_STEP_CLIP
                );
                e->theta[j] = smart_eta__clamp(
                    e->theta[j] + step,
                    SMART_ETA_MF_LO_THETA,
                    SMART_ETA_MF_HI_THETA
                );
                double next_v = e->v_diag[j] - (q_vec[j] * q_vec[j]) / s_tot;
                e->v_diag[j] = smart_eta__clamp(next_v, SMART_ETA_MF_V_MIN, SMART_ETA_MF_V_MAX);
            }
        }
    }

    if (!e->initialized) {
        return false;
    }

    double raw_eta = 0.0;
    for (size_t j = 0; j < k; j++) {
        double rem_u = 1.0 - u[j];
        if (rem_u > 0.0) {
            raw_eta += exp(e->theta[j]) * rem_u;
        }
    }

    double duty_safe = e->duty_ema > SMART_ETA_MF_MIN_DUTY ? e->duty_ema : SMART_ETA_MF_MIN_DUTY;
    raw_eta = raw_eta / duty_safe;
    if (e->stall_time >= SMART_ETA_MF_STALL_THRESHOLD) {
        raw_eta += (SMART_ETA_MF_LOMAX_ALPHA + e->stall_time) / SMART_ETA_MF_LOMAX_DENOM;
    }

    e->has_raw_eta = true;
    e->raw_eta = raw_eta;
    if (e->smoothness > 0.0 && e->has_eta) {
        double expected = e->disp_eta - dt;
        if (expected < 0.0) expected = 0.0;
        double tau_disp = 1.5 + 8.0 * e->smoothness;
        double a_disp = 1.0 - exp(-dt / tau_disp);
        e->disp_eta = expected + a_disp * (raw_eta - expected);
    } else {
        e->disp_eta = raw_eta;
    }
    e->has_eta = true;
    if (out_eta) *out_eta = e->disp_eta;
    return true;
}

static inline bool smart_eta_mf_advance(
    smart_eta_mf_t *e,
    const double *deltas,
    size_t k,
    double timestamp,
    double *out_eta
) {
    if (!e || !deltas || k != e->k) {
        return smart_eta_mf_eta_seconds(e, out_eta);
    }
    double next_completed[SMART_ETA_MAX_FACTORS];
    for (size_t j = 0; j < k; j++) {
        if (!smart_eta__is_finite(deltas[j]) || deltas[j] < 0.0) {
            return smart_eta_mf_eta_seconds(e, out_eta);
        }
        next_completed[j] = e->completed[j] + deltas[j];
    }
    return smart_eta_mf_update(e, next_completed, k, timestamp, out_eta);
}

static inline bool smart_eta_mf_predict(
    const smart_eta_mf_t *e,
    double timestamp,
    double *out_eta
) {
    if (!e) return false;
    if (e->is_done) {
        if (out_eta) *out_eta = 0.0;
        return true;
    }
    if (!e->initialized || !e->has_eta) return false;
    if (!smart_eta__is_finite(timestamp)) {
        if (out_eta) *out_eta = e->disp_eta;
        return true;
    }
    double t = smart_eta_mf__effective_time(e, timestamp);
    double dt = t - e->last_t;
    if (dt < 0.0) dt = 0.0;
    double eta = e->disp_eta - dt;
    if (eta < 0.0) eta = 0.0;
    if (out_eta) *out_eta = eta;
    return true;
}

static inline size_t smart_eta_mf_format_eta(
    const smart_eta_mf_t *e,
    char *buf,
    size_t buf_size
) {
    return smart_eta_format_eta(e ? e->disp_eta : 0.0, e && e->has_eta, buf, buf_size);
}

/* ============================================================================
 * Multi-stage pipeline & ML-epoch ETA estimator (smart_eta_stage_t)
 * Zero heap allocations; fixed compile-time capacity SMART_ETA_MAX_STAGES.
 * ============================================================================ */

#ifndef SMART_ETA_MAX_STAGES
#define SMART_ETA_MAX_STAGES 64
#endif

#define SMART_ETA_STAGE_MIN_RATIO            1e-4
#define SMART_ETA_STAGE_COLD_PRIOR_FRAC      0.20
#define SMART_ETA_STAGE_COLD_PRIOR_TAU       0.05
#define SMART_ETA_STAGE_CUR_WEIGHT_HALF      0.08
#define SMART_ETA_STAGE_MIN_STALL_WEIGHT     0.25
#define SMART_ETA_STAGE_SEC_CUR_FRAC         0.06
#define SMART_ETA_STAGE_SEC_WARMUP_RATIO     1.6
#define SMART_ETA_STAGE_SEC_WARMUP_WEIGHT    0.20
#define SMART_ETA_STAGE_SINGLE_SIGMA_BASE    0.50
#define SMART_ETA_STAGE_SINGLE_SIGMA_LOG_M   0.40
#define SMART_ETA_STAGE_FW_SCALE             0.40
#define SMART_ETA_STAGE_FW_SIG_CAP           0.60
#define SMART_ETA_STAGE_WARMUP_RATIO         1.5
#define SMART_ETA_STAGE_EMA_ALPHA            0.45
#define SMART_ETA_STAGE_WARMUP_LIVE_FRAC     0.25
#define SMART_ETA_STAGE_WARMUP_LIVE_MULT     1.2
#define SMART_ETA_STAGE_WARMUP_LIVE_CAP      0.85
#define SMART_ETA_STAGE_WEIGHT_CUR_FRAC      0.20
#define SMART_ETA_STAGE_WEIGHT_CUR_MULT      0.30
#define SMART_ETA_STAGE_DRIFT_SHRINK_C       2.5
#define SMART_ETA_STAGE_DRIFT_MIN            (-0.04)
#define SMART_ETA_STAGE_DRIFT_MAX            0.05

typedef struct smart_eta_stage_options {
    bool priors_are_seconds; /* True if priors are estimated seconds, false for relative weights. */
    double smoothness;       /* UI display smoothing in [0.0, 1.0] (default 0.0). */
    bool has_start_time;     /* True if start_time is explicitly set (default false). */
    double start_time;       /* Optional initial timestamp in seconds. */
} smart_eta_stage_options;

typedef struct smart_eta_stage_state {
    size_t m;
    double priors[SMART_ETA_MAX_STAGES];
    bool priors_are_seconds;
    double smoothness;

    int active_idx;
    bool has_active_eta;
    smart_eta_t active_eta;
    double active_start_t;
    double active_stalled_ticks;
    double active_total_ticks;

    bool stage_completed[SMART_ETA_MAX_STAGES];
    bool has_stage_duration[SMART_ETA_MAX_STAGES];
    double stage_durations[SMART_ETA_MAX_STAGES];

    size_t completed_ratios_count;
    double completed_ratios[SMART_ETA_MAX_STAGES];
    double completed_log_ratios[SMART_ETA_MAX_STAGES];
    double completed_weights[SMART_ETA_MAX_STAGES];
    int completed_indices[SMART_ETA_MAX_STAGES];
    double last_scale;

    bool has_eta;
    double disp_eta;
    bool has_last_t;
    double last_t;

    bool is_paused;
    double paused_at;
    double paused_total;
} smart_eta_stage_t;

static inline smart_eta_stage_options smart_eta_stage_default_options(void) {
    smart_eta_stage_options o;
    o.priors_are_seconds = false;
    o.smoothness = 0.0;
    o.has_start_time = false;
    o.start_time = 0.0;
    return o;
}

static inline double smart_eta_stage__effective_time(const smart_eta_stage_t *e, double timestamp) {
    if (e->is_paused) {
        return e->paused_at - e->paused_total;
    }
    return timestamp - e->paused_total;
}

static inline bool smart_eta_stage_is_done(const smart_eta_stage_t *e) {
    if (!e || e->m == 0) return false;
    for (size_t j = 0; j < e->m; j++) {
        if (!e->stage_completed[j]) return false;
    }
    return true;
}

static inline bool smart_eta_stage_is_paused(const smart_eta_stage_t *e) {
    return e && e->is_paused;
}

static inline bool smart_eta_stage_eta_seconds(const smart_eta_stage_t *e, double *out_eta) {
    if (!e || !e->has_eta) return false;
    if (out_eta) *out_eta = e->disp_eta;
    return true;
}

static inline bool smart_eta_stage_active_eta_seconds(const smart_eta_stage_t *e, double *out_eta) {
    if (!e || !e->has_active_eta) return false;
    return smart_eta_eta_seconds(&e->active_eta, out_eta);
}

static inline double smart_eta_stage_progress(const smart_eta_stage_t *e) {
    if (!e || e->m == 0) return 0.0;
    double total_w = 0.0;
    double done_w = 0.0;
    for (size_t j = 0; j < e->m; j++) {
        total_w += e->priors[j];
        if (e->stage_completed[j]) {
            done_w += e->priors[j];
        } else if ((int)j == e->active_idx && e->has_active_eta) {
            done_w += e->priors[j] * smart_eta_progress(&e->active_eta);
        }
    }
    if (total_w <= 0.0) return 0.0;
    return smart_eta__clamp(done_w / total_w, 0.0, 1.0);
}

static inline smart_eta_status smart_eta_stage_init(
    smart_eta_stage_t *e,
    const double *priors,
    size_t m,
    const smart_eta_stage_options *opts
) {
    smart_eta_stage_options o = opts ? *opts : smart_eta_stage_default_options();
    if (!e || !priors) return SMART_ETA_ERR_NULL_PTR;
    if (m == 0 || m > (size_t)SMART_ETA_MAX_STAGES) return SMART_ETA_ERR_INVALID_COUNT;
    if (!smart_eta__is_finite(o.smoothness) || o.smoothness < 0.0 || o.smoothness > 1.0) {
        return SMART_ETA_ERR_INVALID_SMOOTHNESS;
    }
    if (o.has_start_time && !smart_eta__is_finite(o.start_time)) {
        return SMART_ETA_ERR_INVALID_START_TIME;
    }
    for (size_t j = 0; j < m; j++) {
        if (!smart_eta__is_finite(priors[j]) || priors[j] <= 0.0) {
            return SMART_ETA_ERR_INVALID_PRIOR;
        }
    }

    e->m = m;
    e->priors_are_seconds = o.priors_are_seconds;
    e->smoothness = smart_eta__norm_zero(o.smoothness);
    e->active_idx = -1;
    e->has_active_eta = false;
    e->active_start_t = 0.0;
    e->active_stalled_ticks = 0.0;
    e->active_total_ticks = 0.0;
    e->completed_ratios_count = 0;
    e->last_scale = 1.0;
    e->has_eta = false;
    e->disp_eta = 0.0;
    e->has_last_t = o.has_start_time;
    e->last_t = o.has_start_time ? smart_eta__norm_zero(o.start_time) : 0.0;
    e->is_paused = false;
    e->paused_at = 0.0;
    e->paused_total = 0.0;

    for (size_t j = 0; j < m; j++) {
        e->priors[j] = priors[j];
        e->stage_completed[j] = false;
        e->has_stage_duration[j] = false;
        e->stage_durations[j] = 0.0;
        e->completed_ratios[j] = 0.0;
        e->completed_log_ratios[j] = 0.0;
        e->completed_weights[j] = 0.0;
        e->completed_indices[j] = 0;
    }
    return SMART_ETA_OK;
}

static inline void smart_eta_stage_pause(smart_eta_stage_t *e, double timestamp) {
    if (!e || e->is_paused || !smart_eta__is_finite(timestamp)) return;
    e->is_paused = true;
    e->paused_at = timestamp;
}

static inline void smart_eta_stage_resume(smart_eta_stage_t *e, double timestamp) {
    if (!e || !e->is_paused || !smart_eta__is_finite(timestamp)) return;
    if (timestamp > e->paused_at) {
        e->paused_total += timestamp - e->paused_at;
    }
    e->is_paused = false;
}

static inline void smart_eta_stage_finish(smart_eta_stage_t *e, double timestamp) {
    if (!e || e->active_idx < 0 || !e->has_active_eta || !smart_eta__is_finite(timestamp)) {
        return;
    }
    double t = smart_eta_stage__effective_time(e, timestamp);
    double dur = t - e->active_start_t;
    if (dur < 0.0) dur = 0.0;
    size_t idx = (size_t)e->active_idx;
    if (!e->stage_completed[idx]) {
        e->stage_completed[idx] = true;
        e->has_stage_duration[idx] = true;
        e->stage_durations[idx] = dur;
        if (dur > 0.0 && e->completed_ratios_count < (size_t)SMART_ETA_MAX_STAGES) {
            double r_done = dur / e->priors[idx];
            double tot_ticks = e->active_total_ticks > 1.0 ? e->active_total_ticks : 1.0;
            double rho = 1.0 - (e->active_stalled_ticks / tot_ticks);
            double w = rho * rho;
            if (w < SMART_ETA_STAGE_MIN_STALL_WEIGHT) w = SMART_ETA_STAGE_MIN_STALL_WEIGHT;
            double r_safe = r_done > SMART_ETA_STAGE_MIN_RATIO ? r_done : SMART_ETA_STAGE_MIN_RATIO;
            size_t pos = e->completed_ratios_count++;
            e->completed_ratios[pos] = r_done;
            e->completed_log_ratios[pos] = log(r_safe);
            e->completed_weights[pos] = w;
            e->completed_indices[pos] = (int)idx;
        }
    }
    e->has_active_eta = false;
    e->active_idx = -1;
    e->active_stalled_ticks = 0.0;
    e->active_total_ticks = 0.0;
    e->has_last_t = true;
    e->last_t = t;
    if (smart_eta_stage_is_done(e)) {
        e->has_eta = true;
        e->disp_eta = 0.0;
    }
}

static inline smart_eta_status smart_eta_stage_start(
    smart_eta_stage_t *e,
    size_t index,
    double total,
    double initial,
    double timestamp
) {
    if (!e) return SMART_ETA_ERR_NULL_PTR;
    if (index >= e->m) return SMART_ETA_ERR_INVALID_STAGE_INDEX;
    if (!smart_eta__is_finite(timestamp)) return SMART_ETA_ERR_INVALID_START_TIME;

    double t = smart_eta_stage__effective_time(e, timestamp);
    smart_eta_options opts = smart_eta_default_options();
    opts.smoothness = 0.0;
    opts.initial = initial;
    opts.start_time = t;

    smart_eta_t next_eta;
    smart_eta_status st = smart_eta_init(&next_eta, total, &opts);
    if (st != SMART_ETA_OK) return st;

    if (e->active_idx >= 0 && e->has_active_eta) {
        smart_eta_stage_finish(e, t + e->paused_total);
    }

    e->active_idx = (int)index;
    e->active_start_t = t;
    e->active_stalled_ticks = 0.0;
    e->active_total_ticks = 0.0;
    e->active_eta = next_eta;
    e->has_active_eta = true;
    e->has_last_t = true;
    e->last_t = t;
    return SMART_ETA_OK;
}

static inline smart_eta_status smart_eta_stage_set_total(smart_eta_stage_t *e, double total) {
    if (!e) return SMART_ETA_ERR_NULL_PTR;
    if (!e->has_active_eta || e->active_idx < 0) return SMART_ETA_ERR_NO_ACTIVE_STAGE;
    return smart_eta_set_total(&e->active_eta, total);
}

static inline void smart_eta_stage__compute_stage_and_future(
    const smart_eta_stage_t *e,
    double cur_el,
    double cur_frac,
    double cur_rem,
    double *out_cur_rem_eff,
    double *out_future_eta,
    double *out_scale
) {
    double cur_p = e->priors[(size_t)e->active_idx];

    /* Cold-start prior ONLY when priors_are_seconds is true. */
    double cur_rem_eff;
    if (e->priors_are_seconds && cur_frac < SMART_ETA_STAGE_COLD_PRIOR_FRAC) {
        double prior_cur_rem = cur_p * e->last_scale - cur_el;
        if (prior_cur_rem < 0.0) prior_cur_rem = 0.0;
        double lam_cold = exp(-cur_frac / SMART_ETA_STAGE_COLD_PRIOR_TAU);
        cur_rem_eff = (1.0 - lam_cold) * cur_rem + lam_cold * prior_cur_rem;
    } else {
        cur_rem_eff = cur_rem;
    }

    double rem_list[SMART_ETA_MAX_STAGES];
    size_t rem_count = 0;
    double p_rem = 0.0;
    for (size_t j = 0; j < e->m; j++) {
        if ((int)j != e->active_idx && !e->stage_completed[j]) {
            rem_list[rem_count++] = e->priors[j];
            p_rem += e->priors[j];
        }
    }
    if (p_rem <= 0.0) {
        *out_cur_rem_eff = cur_rem_eff;
        *out_future_eta = 0.0;
        return;
    }

    double cur_ratio = (cur_el + cur_rem_eff) / cur_p;
    if (cur_ratio < SMART_ETA_STAGE_MIN_RATIO) cur_ratio = SMART_ETA_STAGE_MIN_RATIO;
    double tot_ticks = e->active_total_ticks > 1.0 ? e->active_total_ticks : 1.0;
    double cur_rho = 1.0 - (e->active_stalled_ticks / tot_ticks);
    double cf2 = cur_frac * cur_frac;
    double w_cur_base = cf2 / (cf2 + SMART_ETA_STAGE_CUR_WEIGHT_HALF);
    double rho2 = cur_rho * cur_rho;
    if (rho2 < SMART_ETA_STAGE_MIN_STALL_WEIGHT) rho2 = SMART_ETA_STAGE_MIN_STALL_WEIGHT;
    double w_cur = w_cur_base * rho2;

    if (e->priors_are_seconds) {
        double ys[SMART_ETA_MAX_STAGES + 1];
        double ws[SMART_ETA_MAX_STAGES + 1];
        size_t n = e->completed_ratios_count;
        for (size_t i = 0; i < n; i++) {
            ys[i] = e->completed_log_ratios[i];
            ws[i] = e->completed_weights[i];
        }
        if (e->completed_ratios_count >= 2
            && e->completed_ratios[0] > SMART_ETA_STAGE_SEC_WARMUP_RATIO * e->completed_ratios[1]) {
            if (ws[0] > SMART_ETA_STAGE_SEC_WARMUP_WEIGHT) {
                ws[0] = SMART_ETA_STAGE_SEC_WARMUP_WEIGHT;
            }
        }
        if (cur_frac > SMART_ETA_STAGE_SEC_CUR_FRAC) {
            ys[n] = log(cur_ratio);
            ws[n] = w_cur;
            n++;
        }

        double w_sum = 0.0;
        for (size_t i = 0; i < n; i++) w_sum += ws[i];

        double scale;
        if (w_sum <= 1e-6) {
            scale = 1.0;
        } else {
            double wy_sum = 0.0;
            double w_sq = 0.0;
            for (size_t i = 0; i < n; i++) {
                wy_sum += ws[i] * ys[i];
                w_sq += ws[i] * ws[i];
            }
            double y_bar = wy_sum / w_sum;
            double w_sq_safe = w_sq > 1e-9 ? w_sq : 1e-9;
            double n_eff = (w_sum * w_sum) / w_sq_safe;
            double s_y2;
            double sigma_bar2;
            if (n_eff >= 1.5 && n >= 2) {
                double denom = w_sum - w_sq / w_sum;
                if (denom < 0.5) denom = 0.5;
                double wdev2 = 0.0;
                for (size_t i = 0; i < n; i++) {
                    double d = ys[i] - y_bar;
                    wdev2 += ws[i] * d * d;
                }
                s_y2 = wdev2 / denom;
                sigma_bar2 = s_y2 / w_sum;
            } else {
                s_y2 = 0.15;
                sigma_bar2 = SMART_ETA_STAGE_SINGLE_SIGMA_BASE
                    + SMART_ETA_STAGE_SINGLE_SIGMA_LOG_M * fabs(y_bar);
            }

            double tau2 = y_bar * y_bar - sigma_bar2;
            if (tau2 < 0.0) tau2 = 0.0;
            double mu_eb = (tau2 + sigma_bar2) > 1e-9
                ? (tau2 / (tau2 + sigma_bar2)) * y_bar
                : 0.0;

            double delta_fw = 0.0;
            if (rem_count >= 2 && s_y2 > 1e-4 && n_eff >= 1.5) {
                double rem_sq = 0.0;
                for (size_t i = 0; i < rem_count; i++) {
                    rem_sq += rem_list[i] * rem_list[i];
                }
                double h_rem = rem_sq / (p_rem * p_rem);
                double sig_cap = s_y2 < SMART_ETA_STAGE_FW_SIG_CAP ? s_y2 : SMART_ETA_STAGE_FW_SIG_CAP;
                delta_fw = SMART_ETA_STAGE_FW_SCALE
                    * (0.5 * sig_cap - 0.5 * log(1.0 + h_rem * (exp(sig_cap) - 1.0)));
            }
            scale = exp(mu_eb + delta_fw);
        }

        if (out_scale) *out_scale = scale;
        *out_cur_rem_eff = cur_rem_eff;
        *out_future_eta = p_rem * scale;
        return;
    }

    /* Relative weights mode (ML epochs / equal weights). */
    if (e->completed_ratios_count == 0) {
        if (out_scale) *out_scale = cur_ratio;
        *out_cur_rem_eff = cur_rem_eff;
        *out_future_eta = p_rem * cur_ratio;
        return;
    }

    size_t start_k = (e->completed_ratios_count >= 2
        && e->completed_ratios[0] > SMART_ETA_STAGE_WARMUP_RATIO * e->completed_ratios[1])
        ? 1u
        : 0u;
    size_t eff_n = e->completed_ratios_count - start_k;

    double ema_r = e->completed_ratios[start_k];
    for (size_t i = start_k + 1; i < e->completed_ratios_count; i++) {
        ema_r = (1.0 - SMART_ETA_STAGE_EMA_ALPHA) * ema_r
            + SMART_ETA_STAGE_EMA_ALPHA * e->completed_ratios[i];
    }

    double base_r;
    if (e->completed_ratios_count == 1
        && cur_frac > SMART_ETA_STAGE_WARMUP_LIVE_FRAC
        && e->completed_ratios[0] > SMART_ETA_STAGE_WARMUP_RATIO * cur_ratio) {
        double w_b = cur_frac * SMART_ETA_STAGE_WARMUP_LIVE_MULT;
        if (w_b > SMART_ETA_STAGE_WARMUP_LIVE_CAP) w_b = SMART_ETA_STAGE_WARMUP_LIVE_CAP;
        base_r = (1.0 - w_b) * ema_r + w_b * cur_ratio;
    } else if (cur_frac > SMART_ETA_STAGE_WEIGHT_CUR_FRAC) {
        double w_b = SMART_ETA_STAGE_WEIGHT_CUR_MULT * cur_frac;
        base_r = (1.0 - w_b) * ema_r + w_b * cur_ratio;
    } else {
        base_r = ema_r;
    }

    /* Shrunken linear drift for thermal throttling in ML epochs. */
    double b_eff = 0.0;
    if (eff_n >= 3) {
        double n_d = (double)eff_n;
        double sum_x = 0.0;
        double sum_y = 0.0;
        for (size_t i = start_k; i < e->completed_ratios_count; i++) {
            sum_x += (double)e->completed_indices[i];
            sum_y += e->completed_log_ratios[i];
        }
        double xm = sum_x / n_d;
        double ym = sum_y / n_d;
        double sxx = 0.0;
        for (size_t i = start_k; i < e->completed_ratios_count; i++) {
            double dx = (double)e->completed_indices[i] - xm;
            sxx += dx * dx;
        }
        if (sxx > 0.5) {
            double sxy = 0.0;
            for (size_t i = start_k; i < e->completed_ratios_count; i++) {
                sxy += ((double)e->completed_indices[i] - xm) * (e->completed_log_ratios[i] - ym);
            }
            double b_hat = sxy / sxx;
            double sse = 0.0;
            for (size_t i = start_k; i < e->completed_ratios_count; i++) {
                double pred_y = ym + b_hat * ((double)e->completed_indices[i] - xm);
                double err_y = e->completed_log_ratios[i] - pred_y;
                sse += err_y * err_y;
            }
            double dof = n_d - 2.0;
            if (dof < 1.0) dof = 1.0;
            double s2 = sse / dof;
            double s2_over_sxx = s2 / sxx;
            if (s2_over_sxx < 1e-8) s2_over_sxx = 1e-8;
            double se_b = sqrt(s2_over_sxx);
            double se_b_safe = se_b > 1e-3 ? se_b : 1e-3;
            double t_stat = fabs(b_hat) / se_b_safe;
            double t2 = t_stat * t_stat;
            if (t2 < 1e-6) t2 = 1e-6;
            double shrink = 1.0 - SMART_ETA_STAGE_DRIFT_SHRINK_C / t2;
            if (shrink < 0.0) shrink = 0.0;
            b_eff = smart_eta__clamp(b_hat * shrink, SMART_ETA_STAGE_DRIFT_MIN, SMART_ETA_STAGE_DRIFT_MAX);
        }
    }

    if (out_scale) *out_scale = base_r;

    double future_eta;
    if (fabs(b_eff) > 1e-4) {
        future_eta = 0.0;
        for (size_t i = 0; i < rem_count; i++) {
            size_t step_i = i + 1;
            double step_cap = step_i < 10u ? (double)step_i : 10.0;
            future_eta += rem_list[i] * base_r * exp(b_eff * step_cap);
        }
    } else {
        future_eta = p_rem * base_r;
    }

    *out_cur_rem_eff = cur_rem_eff;
    *out_future_eta = future_eta;
}

static inline bool smart_eta_stage_update(
    smart_eta_stage_t *e,
    double completed,
    double timestamp,
    double *out_eta
) {
    if (!e || !e->has_active_eta || e->active_idx < 0 || !smart_eta__is_finite(timestamp)) {
        return smart_eta_stage_eta_seconds(e, out_eta);
    }

    double t = smart_eta_stage__effective_time(e, timestamp);
    double dt = e->has_last_t ? (t - e->last_t) : 0.0;
    e->has_last_t = true;
    e->last_t = t;

    double cur_rem = 0.0;
    bool has_cur = smart_eta_update(&e->active_eta, completed, t, &cur_rem);
    e->active_total_ticks += 1.0;
    if (smart_eta_is_stalled(&e->active_eta)) {
        e->active_stalled_ticks += 1.0;
    }
    if (!has_cur) {
        return smart_eta_stage_eta_seconds(e, out_eta);
    }

    double cur_el = t - e->active_start_t;
    if (cur_el < 0.0) cur_el = 0.0;
    double cur_frac = smart_eta_progress(&e->active_eta);
    double cur_rem_eff = 0.0;
    double future_eta = 0.0;
    smart_eta_stage__compute_stage_and_future(
        e, cur_el, cur_frac, cur_rem, &cur_rem_eff, &future_eta, &e->last_scale
    );
    double raw_eta = cur_rem_eff + future_eta;

    if (e->smoothness > 0.0 && e->has_eta && dt > 0.0) {
        double expected = e->disp_eta - dt;
        if (expected < 0.0) expected = 0.0;
        double tau_disp = 1.0 + 6.0 * e->smoothness;
        double a_disp = 1.0 - exp(-dt / tau_disp);
        e->disp_eta = expected + a_disp * (raw_eta - expected);
    } else {
        e->disp_eta = raw_eta;
    }
    e->has_eta = true;
    if (out_eta) *out_eta = e->disp_eta;
    return true;
}

static inline bool smart_eta_stage_advance(
    smart_eta_stage_t *e,
    double delta,
    double timestamp,
    double *out_eta
) {
    if (!e || !e->has_active_eta || e->active_idx < 0 || !smart_eta__is_finite(delta)) {
        return smart_eta_stage_eta_seconds(e, out_eta);
    }
    double d = delta > 0.0 ? delta : 0.0;
    return smart_eta_stage_update(e, e->active_eta.completed + d, timestamp, out_eta);
}

static inline bool smart_eta_stage_predict(
    const smart_eta_stage_t *e,
    double timestamp,
    double *out_eta
) {
    if (!e) return false;
    if (smart_eta_stage_is_done(e)) {
        if (out_eta) *out_eta = 0.0;
        return true;
    }
    if (!e->has_active_eta || e->active_idx < 0 || !smart_eta__is_finite(timestamp)) {
        return smart_eta_stage_eta_seconds(e, out_eta);
    }
    double t = smart_eta_stage__effective_time(e, timestamp);
    double cur_rem = 0.0;
    if (!smart_eta_predict(&e->active_eta, t, &cur_rem)) {
        return smart_eta_stage_eta_seconds(e, out_eta);
    }
    double cur_el = t - e->active_start_t;
    if (cur_el < 0.0) cur_el = 0.0;
    double cur_frac = smart_eta_progress(&e->active_eta);
    double cur_rem_eff = 0.0;
    double future_eta = 0.0;
    smart_eta_stage__compute_stage_and_future(
        e, cur_el, cur_frac, cur_rem, &cur_rem_eff, &future_eta, NULL
    );
    double eta = cur_rem_eff + future_eta;
    if (out_eta) *out_eta = eta;
    return true;
}

static inline size_t smart_eta_stage_format_eta(
    const smart_eta_stage_t *e,
    char *buf,
    size_t buf_size
) {
    return smart_eta_format_eta(e ? e->disp_eta : 0.0, e && e->has_eta, buf, buf_size);
}

#ifdef __cplusplus
} /* extern "C" */

/* ============================================================================
 * Idiomatic C++17+ wrapper (zero extra dependencies, header-only).
 * Works with or without C++ exceptions (-fno-exceptions / Unreal Engine safe).
 * Define SMART_ETA_NO_CPP before including smart_eta.h to disable the C++ API.
 * ============================================================================ */
#if !defined(SMART_ETA_NO_CPP) && (__cplusplus >= 201703L || (defined(_MSVC_LANG) && _MSVC_LANG >= 201703L))

#include <chrono>
#include <cmath>
#include <cstring>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#if !defined(SMART_ETA_NO_EXCEPTIONS) && \
    (defined(__cpp_exceptions) || defined(__EXCEPTIONS) || defined(_CPPUNWIND))
#define SMART_ETA_HAS_EXCEPTIONS 1
#include <stdexcept>
#else
#define SMART_ETA_HAS_EXCEPTIONS 0
#endif

namespace smart_eta {

struct Options {
    std::optional<double> start_time{};
    double smoothness = 0.0;
    double min_update_interval = 0.0;
    double initial = 0.0;
};

struct Snapshot {
    double completed = 0.0;
    double total = 0.0;
    double remaining = 0.0;
    double progress = 0.0;
    double elapsed_seconds = 0.0;
    std::optional<double> eta_seconds{};
    std::optional<double> speed{};
    bool is_stalled = false;
    bool is_finished = false;
    std::string eta_formatted = "--:--";
    bool is_paused = false;
    std::optional<double> eta_p10{};
    std::optional<double> eta_p90{};
};

[[nodiscard]] inline std::string format_eta(std::optional<double> seconds) {
    char buf[48];
    size_t len = ::smart_eta_format_eta(seconds.value_or(0.0), seconds.has_value(), buf, sizeof(buf));
    return std::string(buf, len);
}

[[nodiscard]] inline std::string format_eta_range(
    std::optional<double> low,
    std::optional<double> high
) {
    char buf[96];
    bool has_b = low.has_value() && high.has_value();
    size_t len = ::smart_eta_format_eta_range(
        low.value_or(0.0),
        high.value_or(0.0),
        has_b,
        buf,
        sizeof(buf)
    );
    return std::string(buf, len);
}

[[nodiscard]] inline std::string format_speed(std::optional<double> speed, const char *unit = "B") {
    size_t unit_len = (unit && unit[0] != '\0') ? std::strlen(unit) : 1u;
    std::string out(64u + unit_len, '\0');
    size_t len = ::smart_eta_format_speed(speed.value_or(0.0), speed.has_value(), unit, &out[0], out.size());
    out.resize(len);
    return out;
}

class Estimator {
public:
    /* Non-throwing factory (works under -fno-exceptions / Unreal Engine). */
    [[nodiscard]] static std::optional<Estimator> try_create(double total, Options opts = {}) noexcept {
        Estimator est;
        ::smart_eta_options c_opts = ::smart_eta_default_options();
        c_opts.start_time = opts.start_time.value_or(0.0);
        c_opts.smoothness = opts.smoothness;
        c_opts.min_update_interval = opts.min_update_interval;
        c_opts.initial = opts.initial;
        if (::smart_eta_init(&est.state_, total, &c_opts) != SMART_ETA_OK) {
            return std::nullopt;
        }
        est.origin_ = std::chrono::steady_clock::now();
        return est;
    }

#if SMART_ETA_HAS_EXCEPTIONS
    explicit Estimator(double total, Options opts = {})
        : origin_(std::chrono::steady_clock::now()) {
        ::smart_eta_options c_opts = ::smart_eta_default_options();
        c_opts.start_time = opts.start_time.value_or(0.0);
        c_opts.smoothness = opts.smoothness;
        c_opts.min_update_interval = opts.min_update_interval;
        c_opts.initial = opts.initial;
        throw_on_error(::smart_eta_init(&state_, total, &c_opts));
    }

    void reset(double total, std::optional<double> start_time = std::nullopt) {
        throw_on_error(try_reset(total, start_time));
    }

    void set_total(double total) {
        throw_on_error(try_set_total(total));
    }
#endif

    [[nodiscard]] ::smart_eta_status try_set_total(double total) noexcept {
        return ::smart_eta_set_total(&state_, total);
    }

    void pause() noexcept { ::smart_eta_pause(&state_, now_seconds()); }
    void pause_at(double timestamp) noexcept { ::smart_eta_pause(&state_, timestamp); }
    void resume() noexcept { ::smart_eta_resume(&state_, now_seconds()); }
    void resume_at(double timestamp) noexcept { ::smart_eta_resume(&state_, timestamp); }
    [[nodiscard]] bool is_paused() const noexcept { return state_.is_paused; }

    [[nodiscard]] std::optional<double> predict() const noexcept {
        return predict_at(now_seconds());
    }

    [[nodiscard]] std::optional<double> predict_at(double timestamp) const noexcept {
        double out = 0.0;
        return ::smart_eta_predict(&state_, timestamp, &out) ? std::optional<double>(out) : std::nullopt;
    }

    [[nodiscard]] ::smart_eta_status try_reset(
        double total,
        std::optional<double> start_time = std::nullopt
    ) noexcept {
        double st = start_time.value_or(0.0);
        ::smart_eta_status status = ::smart_eta_reset(&state_, total, st);
        if (status == SMART_ETA_OK) {
            origin_ = std::chrono::steady_clock::now();
        }
        return status;
    }

    std::optional<double> update(double completed) noexcept {
        return update_at(completed, now_seconds());
    }

    std::optional<double> update_at(double completed, double timestamp) noexcept {
        double out = 0.0;
        if (::smart_eta_update(&state_, completed, timestamp, &out)) {
            return out;
        }
        return std::nullopt;
    }

    std::optional<double> advance(double delta) noexcept {
        return advance_at(delta, now_seconds());
    }

    std::optional<double> advance_at(double delta, double timestamp) noexcept {
        double out = 0.0;
        if (::smart_eta_advance(&state_, delta, timestamp, &out)) {
            return out;
        }
        return std::nullopt;
    }

    [[nodiscard]] double total() const noexcept { return state_.total; }
    [[nodiscard]] double completed() const noexcept { return state_.completed; }
    [[nodiscard]] double remaining() const noexcept { return ::smart_eta_remaining(&state_); }
    [[nodiscard]] double progress() const noexcept { return ::smart_eta_progress(&state_); }
    [[nodiscard]] double elapsed_seconds() const noexcept { return state_.elapsed_seconds; }
    [[nodiscard]] double smoothness() const noexcept { return state_.smoothness; }
    [[nodiscard]] double min_update_interval() const noexcept { return state_.min_update_interval; }
    [[nodiscard]] bool is_stalled() const noexcept { return ::smart_eta_is_stalled(&state_); }
    [[nodiscard]] bool is_finished() const noexcept { return ::smart_eta_is_finished(&state_); }

    [[nodiscard]] std::optional<double> eta_seconds() const noexcept {
        double out = 0.0;
        return ::smart_eta_eta_seconds(&state_, &out) ? std::optional<double>(out) : std::nullopt;
    }

    [[nodiscard]] std::optional<double> eta_p10() const noexcept {
        double out = 0.0;
        return ::smart_eta_eta_p10(&state_, &out) ? std::optional<double>(out) : std::nullopt;
    }

    [[nodiscard]] std::optional<double> eta_p90() const noexcept {
        double out = 0.0;
        return ::smart_eta_eta_p90(&state_, &out) ? std::optional<double>(out) : std::nullopt;
    }

    [[nodiscard]] std::optional<std::pair<double, double>> eta_bounds() const noexcept {
        double lo = 0.0;
        double hi = 0.0;
        if (::smart_eta_eta_bounds(&state_, &lo, &hi)) {
            return std::make_pair(lo, hi);
        }
        return std::nullopt;
    }

    [[nodiscard]] std::optional<double> estimated_speed() const noexcept {
        double out = 0.0;
        return ::smart_eta_speed(&state_, &out) ? std::optional<double>(out) : std::nullopt;
    }

    [[nodiscard]] std::optional<std::chrono::duration<double>> eta_duration() const noexcept {
        auto s = eta_seconds();
        if (!s.has_value()) return std::nullopt;
        return std::chrono::duration<double>(*s);
    }

    [[nodiscard]] std::string format_eta() const { return smart_eta::format_eta(eta_seconds()); }
    [[nodiscard]] std::string format_eta_range() const {
        return smart_eta::format_eta_range(eta_p10(), eta_p90());
    }
    [[nodiscard]] std::string format_speed(const char *unit = "B") const {
        return smart_eta::format_speed(estimated_speed(), unit);
    }

    [[nodiscard]] Snapshot snapshot() const {
        Snapshot s;
        s.completed = completed();
        s.total = total();
        s.remaining = remaining();
        s.progress = progress();
        s.elapsed_seconds = elapsed_seconds();
        s.eta_seconds = eta_seconds();
        s.speed = estimated_speed();
        s.is_stalled = is_stalled();
        s.is_finished = is_finished();
        s.eta_formatted = format_eta();
        s.is_paused = is_paused();
        s.eta_p10 = eta_p10();
        s.eta_p90 = eta_p90();
        return s;
    }

    [[nodiscard]] const ::smart_eta_t &raw() const noexcept { return state_; }

private:
    Estimator() noexcept : origin_(std::chrono::steady_clock::now()) {}

    ::smart_eta_t state_{};
    std::chrono::steady_clock::time_point origin_;

    double now_seconds() const noexcept {
        auto dt = std::chrono::steady_clock::now() - origin_;
        return state_.start_time + std::chrono::duration<double>(dt).count();
    }

#if SMART_ETA_HAS_EXCEPTIONS
    static void throw_on_error(::smart_eta_status st) {
        switch (st) {
            case SMART_ETA_OK: return;
            case SMART_ETA_ERR_INVALID_TOTAL:
                throw std::invalid_argument("smart_eta: total must be finite and >= 0");
            case SMART_ETA_ERR_INVALID_START_TIME:
                throw std::invalid_argument("smart_eta: start_time must be finite");
            case SMART_ETA_ERR_INVALID_SMOOTHNESS:
                throw std::invalid_argument("smart_eta: smoothness must be finite");
            case SMART_ETA_ERR_INVALID_MIN_UPDATE_INTERVAL:
                throw std::invalid_argument("smart_eta: min_update_interval must be finite and >= 0");
            default:
                throw std::invalid_argument("smart_eta: invalid argument");
        }
    }
#endif
};

struct MultiFactorOptions {
    std::optional<double> start_time{};
    double smoothness = 0.0;
    std::vector<double> initial{};
};

class MultiFactorEstimator {
public:
    [[nodiscard]] static std::optional<MultiFactorEstimator> try_create(
        const double *totals,
        size_t k,
        double smoothness = 0.0,
        std::optional<double> start_time = std::nullopt,
        const double *initial = nullptr
    ) noexcept {
        MultiFactorEstimator est;
        ::smart_eta_mf_options c_opts = ::smart_eta_mf_default_options();
        c_opts.start_time = start_time.value_or(0.0);
        c_opts.smoothness = smoothness;
        c_opts.initial = initial;
        if (::smart_eta_mf_init(&est.state_, totals, k, &c_opts) != SMART_ETA_OK) {
            return std::nullopt;
        }
        est.origin_ = std::chrono::steady_clock::now();
        return est;
    }

    [[nodiscard]] static std::optional<MultiFactorEstimator> try_create(
        const std::vector<double> &totals,
        const MultiFactorOptions &opts = {}
    ) noexcept {
        if (!opts.initial.empty() && opts.initial.size() != totals.size()) {
            return std::nullopt;
        }
        const double *init_ptr = opts.initial.empty() ? nullptr : opts.initial.data();
        return try_create(totals.data(), totals.size(), opts.smoothness, opts.start_time, init_ptr);
    }

#if SMART_ETA_HAS_EXCEPTIONS
    explicit MultiFactorEstimator(
        const std::vector<double> &totals,
        const MultiFactorOptions &opts = {}
    ) : origin_(std::chrono::steady_clock::now()) {
        if (!opts.initial.empty() && opts.initial.size() != totals.size()) {
            throw std::invalid_argument("smart_eta: initial length must match totals length");
        }
        ::smart_eta_mf_options c_opts = ::smart_eta_mf_default_options();
        c_opts.start_time = opts.start_time.value_or(0.0);
        c_opts.smoothness = opts.smoothness;
        c_opts.initial = opts.initial.empty() ? nullptr : opts.initial.data();
        throw_on_error(::smart_eta_mf_init(&state_, totals.data(), totals.size(), &c_opts));
    }

    void set_totals(const std::vector<double> &totals) {
        throw_on_error(try_set_totals(totals));
    }
#endif

    [[nodiscard]] ::smart_eta_status try_set_totals(const double *totals, size_t k) noexcept {
        return ::smart_eta_mf_set_totals(&state_, totals, k);
    }

    [[nodiscard]] ::smart_eta_status try_set_totals(const std::vector<double> &totals) noexcept {
        return ::smart_eta_mf_set_totals(&state_, totals.data(), totals.size());
    }

    void pause() noexcept { ::smart_eta_mf_pause(&state_, now_seconds()); }
    void pause_at(double timestamp) noexcept { ::smart_eta_mf_pause(&state_, timestamp); }
    void resume() noexcept { ::smart_eta_mf_resume(&state_, now_seconds()); }
    void resume_at(double timestamp) noexcept { ::smart_eta_mf_resume(&state_, timestamp); }
    [[nodiscard]] bool is_paused() const noexcept { return ::smart_eta_mf_is_paused(&state_); }

    std::optional<double> update(const double *completed, size_t k) noexcept {
        return update_at(completed, k, now_seconds());
    }

    std::optional<double> update(const std::vector<double> &completed) noexcept {
        return update_at(completed.data(), completed.size(), now_seconds());
    }

    std::optional<double> update_at(const double *completed, size_t k, double timestamp) noexcept {
        double out = 0.0;
        if (::smart_eta_mf_update(&state_, completed, k, timestamp, &out)) {
            return out;
        }
        return std::nullopt;
    }

    std::optional<double> update_at(const std::vector<double> &completed, double timestamp) noexcept {
        return update_at(completed.data(), completed.size(), timestamp);
    }

    std::optional<double> advance(const double *deltas, size_t k) noexcept {
        return advance_at(deltas, k, now_seconds());
    }

    std::optional<double> advance(const std::vector<double> &deltas) noexcept {
        return advance_at(deltas.data(), deltas.size(), now_seconds());
    }

    std::optional<double> advance_at(const double *deltas, size_t k, double timestamp) noexcept {
        double out = 0.0;
        if (::smart_eta_mf_advance(&state_, deltas, k, timestamp, &out)) {
            return out;
        }
        return std::nullopt;
    }

    std::optional<double> advance_at(const std::vector<double> &deltas, double timestamp) noexcept {
        return advance_at(deltas.data(), deltas.size(), timestamp);
    }

    [[nodiscard]] std::optional<double> predict() const noexcept {
        return predict_at(now_seconds());
    }

    [[nodiscard]] std::optional<double> predict_at(double timestamp) const noexcept {
        double out = 0.0;
        return ::smart_eta_mf_predict(&state_, timestamp, &out)
            ? std::optional<double>(out)
            : std::nullopt;
    }

    [[nodiscard]] std::optional<double> eta_seconds() const noexcept {
        double out = 0.0;
        return ::smart_eta_mf_eta_seconds(&state_, &out)
            ? std::optional<double>(out)
            : std::nullopt;
    }

    [[nodiscard]] size_t dimensions() const noexcept { return state_.k; }
    [[nodiscard]] double progress() const noexcept { return ::smart_eta_mf_progress(&state_); }
    [[nodiscard]] bool is_done() const noexcept { return ::smart_eta_mf_is_done(&state_); }
    [[nodiscard]] bool is_stalled() const noexcept { return ::smart_eta_mf_is_stalled(&state_); }
    [[nodiscard]] double elapsed() const noexcept { return ::smart_eta_mf_elapsed(&state_); }

    [[nodiscard]] std::vector<double> weights() const {
        std::vector<double> out;
        out.reserve(state_.k);
        for (size_t j = 0; j < state_.k; j++) {
            out.push_back(std::exp(state_.theta[j]));
        }
        return out;
    }

    [[nodiscard]] std::string format_eta() const {
        char buf[48];
        size_t len = ::smart_eta_mf_format_eta(&state_, buf, sizeof(buf));
        return std::string(buf, len);
    }

    [[nodiscard]] const ::smart_eta_mf_t &raw() const noexcept { return state_; }

private:
    MultiFactorEstimator() noexcept : origin_(std::chrono::steady_clock::now()) {}

    ::smart_eta_mf_t state_{};
    std::chrono::steady_clock::time_point origin_;

    double now_seconds() const noexcept {
        auto dt = std::chrono::steady_clock::now() - origin_;
        return state_.start_time + std::chrono::duration<double>(dt).count();
    }

#if SMART_ETA_HAS_EXCEPTIONS
    static void throw_on_error(::smart_eta_status st) {
        switch (st) {
            case SMART_ETA_OK: return;
            case SMART_ETA_ERR_INVALID_COUNT:
                throw std::invalid_argument("smart_eta: invalid factor count");
            case SMART_ETA_ERR_INVALID_TOTAL:
                throw std::invalid_argument("smart_eta: totals must be finite and > 0");
            case SMART_ETA_ERR_INVALID_START_TIME:
                throw std::invalid_argument("smart_eta: start_time must be finite");
            case SMART_ETA_ERR_INVALID_SMOOTHNESS:
                throw std::invalid_argument("smart_eta: smoothness must be in [0.0, 1.0]");
            case SMART_ETA_ERR_INVALID_INITIAL:
                throw std::invalid_argument("smart_eta: initial values must be finite and >= 0");
            default:
                throw std::invalid_argument("smart_eta: invalid argument");
        }
    }
#endif
};

struct StageOptions {
    bool priors_are_seconds = false;
    double smoothness = 0.0;
    std::optional<double> start_time{};
};

class StageEstimator {
public:
    [[nodiscard]] static std::optional<StageEstimator> try_create(
        const double *priors,
        size_t m,
        StageOptions opts = {}
    ) noexcept {
        StageEstimator est;
        ::smart_eta_stage_options c_opts = ::smart_eta_stage_default_options();
        c_opts.priors_are_seconds = opts.priors_are_seconds;
        c_opts.smoothness = opts.smoothness;
        c_opts.has_start_time = opts.start_time.has_value();
        c_opts.start_time = opts.start_time.value_or(0.0);
        if (::smart_eta_stage_init(&est.state_, priors, m, &c_opts) != SMART_ETA_OK) {
            return std::nullopt;
        }
        est.base_time_ = opts.start_time.value_or(0.0);
        est.origin_ = std::chrono::steady_clock::now();
        return est;
    }

    [[nodiscard]] static std::optional<StageEstimator> try_create(
        const std::vector<double> &priors,
        StageOptions opts = {}
    ) noexcept {
        return try_create(priors.data(), priors.size(), opts);
    }

#if SMART_ETA_HAS_EXCEPTIONS
    explicit StageEstimator(const std::vector<double> &priors, StageOptions opts = {})
        : base_time_(opts.start_time.value_or(0.0)),
          origin_(std::chrono::steady_clock::now()) {
        ::smart_eta_stage_options c_opts = ::smart_eta_stage_default_options();
        c_opts.priors_are_seconds = opts.priors_are_seconds;
        c_opts.smoothness = opts.smoothness;
        c_opts.has_start_time = opts.start_time.has_value();
        c_opts.start_time = opts.start_time.value_or(0.0);
        throw_on_error(::smart_eta_stage_init(&state_, priors.data(), priors.size(), &c_opts));
    }

    void start_stage(size_t index, double total, double initial = 0.0) {
        throw_on_error(try_start_stage(index, total, initial));
    }

    void start_stage_at(size_t index, double total, double timestamp, double initial = 0.0) {
        throw_on_error(try_start_stage_at(index, total, timestamp, initial));
    }

    void set_stage_total(double total) {
        throw_on_error(try_set_stage_total(total));
    }
#endif

    [[nodiscard]] ::smart_eta_status try_start_stage(
        size_t index,
        double total,
        double initial = 0.0
    ) noexcept {
        return ::smart_eta_stage_start(&state_, index, total, initial, now_seconds());
    }

    [[nodiscard]] ::smart_eta_status try_start_stage_at(
        size_t index,
        double total,
        double timestamp,
        double initial = 0.0
    ) noexcept {
        return ::smart_eta_stage_start(&state_, index, total, initial, timestamp);
    }

    [[nodiscard]] ::smart_eta_status try_set_stage_total(double total) noexcept {
        return ::smart_eta_stage_set_total(&state_, total);
    }

    void finish_stage() noexcept { ::smart_eta_stage_finish(&state_, now_seconds()); }
    void finish_stage_at(double timestamp) noexcept { ::smart_eta_stage_finish(&state_, timestamp); }

    void pause() noexcept { ::smart_eta_stage_pause(&state_, now_seconds()); }
    void pause_at(double timestamp) noexcept { ::smart_eta_stage_pause(&state_, timestamp); }
    void resume() noexcept { ::smart_eta_stage_resume(&state_, now_seconds()); }
    void resume_at(double timestamp) noexcept { ::smart_eta_stage_resume(&state_, timestamp); }
    [[nodiscard]] bool is_paused() const noexcept { return ::smart_eta_stage_is_paused(&state_); }

    std::optional<double> update(double completed) noexcept {
        return update_at(completed, now_seconds());
    }

    std::optional<double> update_at(double completed, double timestamp) noexcept {
        double out = 0.0;
        if (::smart_eta_stage_update(&state_, completed, timestamp, &out)) {
            return out;
        }
        return std::nullopt;
    }

    std::optional<double> advance(double delta) noexcept {
        return advance_at(delta, now_seconds());
    }

    std::optional<double> advance_at(double delta, double timestamp) noexcept {
        double out = 0.0;
        if (::smart_eta_stage_advance(&state_, delta, timestamp, &out)) {
            return out;
        }
        return std::nullopt;
    }

    [[nodiscard]] std::optional<double> predict() const noexcept {
        return predict_at(now_seconds());
    }

    [[nodiscard]] std::optional<double> predict_at(double timestamp) const noexcept {
        double out = 0.0;
        return ::smart_eta_stage_predict(&state_, timestamp, &out)
            ? std::optional<double>(out)
            : std::nullopt;
    }

    [[nodiscard]] std::optional<double> eta_seconds() const noexcept {
        double out = 0.0;
        return ::smart_eta_stage_eta_seconds(&state_, &out)
            ? std::optional<double>(out)
            : std::nullopt;
    }

    [[nodiscard]] std::optional<double> stage_eta_seconds() const noexcept {
        double out = 0.0;
        return ::smart_eta_stage_active_eta_seconds(&state_, &out)
            ? std::optional<double>(out)
            : std::nullopt;
    }

    [[nodiscard]] int stage_index() const noexcept { return state_.active_idx; }
    [[nodiscard]] size_t stage_count() const noexcept { return state_.m; }
    [[nodiscard]] double progress() const noexcept { return ::smart_eta_stage_progress(&state_); }
    [[nodiscard]] bool is_done() const noexcept { return ::smart_eta_stage_is_done(&state_); }

    [[nodiscard]] std::optional<double> stage_duration(size_t index) const noexcept {
        if (index >= state_.m || !state_.has_stage_duration[index]) return std::nullopt;
        return state_.stage_durations[index];
    }

    [[nodiscard]] std::string format_eta() const {
        char buf[48];
        size_t len = ::smart_eta_stage_format_eta(&state_, buf, sizeof(buf));
        return std::string(buf, len);
    }

    [[nodiscard]] const ::smart_eta_stage_t &raw() const noexcept { return state_; }

private:
    StageEstimator() noexcept : base_time_(0.0), origin_(std::chrono::steady_clock::now()) {}

    ::smart_eta_stage_t state_{};
    double base_time_;
    std::chrono::steady_clock::time_point origin_;

    double now_seconds() const noexcept {
        auto dt = std::chrono::steady_clock::now() - origin_;
        return base_time_ + std::chrono::duration<double>(dt).count();
    }

#if SMART_ETA_HAS_EXCEPTIONS
    static void throw_on_error(::smart_eta_status st) {
        switch (st) {
            case SMART_ETA_OK: return;
            case SMART_ETA_ERR_INVALID_COUNT:
                throw std::invalid_argument("smart_eta: invalid stage count");
            case SMART_ETA_ERR_INVALID_PRIOR:
                throw std::invalid_argument("smart_eta: priors must be finite and > 0");
            case SMART_ETA_ERR_INVALID_STAGE_INDEX:
                throw std::out_of_range("smart_eta: stage index out of range");
            case SMART_ETA_ERR_NO_ACTIVE_STAGE:
                throw std::runtime_error("smart_eta: no active stage");
            case SMART_ETA_ERR_INVALID_TOTAL:
                throw std::invalid_argument("smart_eta: total must be finite and >= 0");
            case SMART_ETA_ERR_INVALID_START_TIME:
                throw std::invalid_argument("smart_eta: start_time must be finite");
            case SMART_ETA_ERR_INVALID_SMOOTHNESS:
                throw std::invalid_argument("smart_eta: smoothness must be in [0.0, 1.0]");
            case SMART_ETA_ERR_INVALID_INITIAL:
                throw std::invalid_argument("smart_eta: initial must be finite and >= 0");
            default:
                throw std::invalid_argument("smart_eta: invalid argument");
        }
    }
#endif
};

} /* namespace smart_eta */

#undef SMART_ETA_HAS_EXCEPTIONS
#endif /* C++17+ */
#endif /* __cplusplus */

#endif /* SMART_ETA_H */
