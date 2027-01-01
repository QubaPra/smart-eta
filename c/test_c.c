#define _CRT_SECURE_NO_WARNINGS
#include "smart_eta.h"

#include <locale.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int g_passed = 0;

#define ASSERT(cond, msg)                                                      \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL: %s (%s:%d)\n", (msg), __FILE__, __LINE__); \
            exit(1);                                                           \
        }                                                                      \
    } while (0)

static const char *skip_ws(const char *p) {
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
    return p;
}

static const char *find_key(const char *p, const char *end, const char *key) {
    char pat[64];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    size_t klen = strlen(pat);
    while (p + klen < end) {
        if (memcmp(p, pat, klen) == 0) {
            p += klen;
            p = skip_ws(p);
            if (*p == ':') return skip_ws(p + 1);
        }
        p++;
    }
    return NULL;
}

static double parse_double(const char *p) {
    return strtod(p, NULL);
}

static void parse_string(const char *p, char *out, size_t cap) {
    ASSERT(*p == '"', "expected '\"'");
    p++;
    size_t i = 0;
    while (*p && *p != '"' && i + 1 < cap) {
        out[i++] = *p++;
    }
    out[i] = '\0';
}

static size_t parse_double_array(const char *p, double *out, size_t max_n) {
    p = skip_ws(p);
    ASSERT(*p == '[', "expected '['");
    p++;
    size_t count = 0;
    while (*p) {
        p = skip_ws(p);
        if (*p == ']') break;
        ASSERT(count < max_n, "array capacity exceeded");
        char *endp = NULL;
        out[count++] = strtod(p, &endp);
        ASSERT(endp != p, "failed to parse double in array");
        p = skip_ws(endp);
        if (*p == ',') p++;
    }
    return count;
}

static const char *find_matching_bracket(const char *open_p, const char *end) {
    ASSERT(open_p && *open_p == '[', "expected '['");
    int depth = 0;
    bool in_str = false;
    for (const char *p = open_p; p < end; p++) {
        if (*p == '"' && (p == open_p || *(p - 1) != '\\')) {
            in_str = !in_str;
        } else if (!in_str) {
            if (*p == '[') depth++;
            else if (*p == ']') {
                depth--;
                if (depth == 0) return p;
            }
        }
    }
    return NULL;
}

static const char *find_matching_brace(const char *open_p, const char *end) {
    ASSERT(open_p && *open_p == '{', "expected '{'");
    int depth = 0;
    bool in_str = false;
    for (const char *p = open_p; p < end; p++) {
        if (*p == '"' && (p == open_p || *(p - 1) != '\\')) {
            in_str = !in_str;
        } else if (!in_str) {
            if (*p == '{') depth++;
            else if (*p == '}') {
                depth--;
                if (depth == 0) return p;
            }
        }
    }
    return NULL;
}

static char *load_spec_vectors(size_t *out_len) {
    FILE *f = fopen("../spec/test_vectors.json", "rb");
    ASSERT(f != NULL, "could not open ../spec/test_vectors.json");
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *buf = (char *)malloc((size_t)sz + 1);
    ASSERT(buf != NULL, "malloc");
    size_t nread = fread(buf, 1, (size_t)sz, f);
    buf[nread] = '\0';
    fclose(f);
    if (out_len) *out_len = nread;
    return buf;
}

static void test_parity_spec_vectors(void) {
    size_t nread = 0;
    char *buf = load_spec_vectors(&nread);
    const char *end = buf + nread;

    const char *cases_arr = find_key(buf, end, "cases");
    ASSERT(cases_arr && *cases_arr == '[', "expected cases array");
    const char *cases_end = find_matching_bracket(cases_arr, end);
    ASSERT(cases_end != NULL, "cases end");

    const char *cur = cases_arr;
    int case_count = 0;
    int step_count = 0;

    while (cur < cases_end) {
        const char *name_p = find_key(cur, cases_end, "name");
        if (!name_p) break;
        char name[64];
        parse_string(name_p, name, sizeof(name));

        const char *tot_p = find_key(name_p, cases_end, "total");
        const char *st_p = find_key(tot_p, cases_end, "start_time");
        const char *sm_p = find_key(st_p, cases_end, "smoothness");
        const char *mi_p = find_key(sm_p, cases_end, "min_update_interval");
        const char *steps_p = find_key(mi_p, cases_end, "steps");
        ASSERT(steps_p && *steps_p == '[', "expected steps array");

        smart_eta_options opts = smart_eta_default_options();
        opts.start_time = parse_double(st_p);
        opts.smoothness = parse_double(sm_p);
        opts.min_update_interval = parse_double(mi_p);

        smart_eta_t est;
        ASSERT(smart_eta_init(&est, parse_double(tot_p), &opts) == SMART_ETA_OK, "init");

        const char *arr_end = find_matching_bracket(steps_p, cases_end);
        ASSERT(arr_end != NULL, "steps end");
        const char *sc = steps_p;
        while (sc < arr_end) {
            const char *comp_p = find_key(sc, arr_end, "completed");
            if (!comp_p) break;
            const char *ts_p = find_key(comp_p, arr_end, "timestamp");
            const char *exp_p = find_key(ts_p, arr_end, "expected_eta");
            const char *fmt_p = find_key(exp_p, arr_end, "expected_formatted");
            const char *p10_p = find_key(fmt_p, arr_end, "expected_p10");
            const char *p90_p = find_key(p10_p, arr_end, "expected_p90");
            const char *rng_p = find_key(p90_p, arr_end, "expected_range");
            ASSERT(fmt_p != NULL && p10_p != NULL && p90_p != NULL && rng_p != NULL, "step fields");

            double completed = parse_double(comp_p);
            double timestamp = parse_double(ts_p);
            char expected_fmt[64];
            char expected_rng[64];
            parse_string(fmt_p, expected_fmt, sizeof(expected_fmt));
            parse_string(rng_p, expected_rng, sizeof(expected_rng));

            double got_eta = 0.0;
            bool has_eta = smart_eta_update(&est, completed, timestamp, &got_eta);
            if (strncmp(exp_p, "null", 4) == 0) {
                ASSERT(!has_eta, "expected null eta");
            } else {
                double want_eta = parse_double(exp_p);
                if (!has_eta || fabs(got_eta - want_eta) > 1e-6) {
                    fprintf(stderr, "Case %s t=%g: got=%.9f want=%.9f\n", name, timestamp, got_eta, want_eta);
                    exit(1);
                }
            }

            char got_fmt[48];
            smart_eta_format_eta(got_eta, has_eta, got_fmt, sizeof(got_fmt));
            if (strcmp(got_fmt, expected_fmt) != 0) {
                fprintf(stderr, "Case %s t=%g: fmt got='%s' want='%s'\n", name, timestamp, got_fmt, expected_fmt);
                exit(1);
            }

            double got_p10 = 0.0;
            double got_p90 = 0.0;
            bool has_bounds = smart_eta_eta_bounds(&est, &got_p10, &got_p90);
            if (strncmp(p10_p, "null", 4) == 0) {
                ASSERT(!has_bounds, "expected null bounds");
                ASSERT(!smart_eta_eta_p10(&est, NULL) && !smart_eta_eta_p90(&est, NULL), "expected null p10/p90");
            } else {
                double want_p10 = parse_double(p10_p);
                double want_p90 = parse_double(p90_p);
                if (!has_bounds || fabs(got_p10 - want_p10) > 1e-6 || fabs(got_p90 - want_p90) > 1e-6) {
                    fprintf(
                        stderr,
                        "Case %s t=%g bounds: got=(%.9f, %.9f) want=(%.9f, %.9f)\n",
                        name, timestamp, got_p10, got_p90, want_p10, want_p90
                    );
                    exit(1);
                }
                double p10_single = 0.0, p90_single = 0.0;
                ASSERT(smart_eta_eta_p10(&est, &p10_single) && p10_single == got_p10, "p10 getter");
                ASSERT(smart_eta_eta_p90(&est, &p90_single) && p90_single == got_p90, "p90 getter");
            }

            char got_rng[64];
            smart_eta_format_eta_range(got_p10, got_p90, has_bounds, got_rng, sizeof(got_rng));
            if (strcmp(got_rng, expected_rng) != 0) {
                fprintf(stderr, "Case %s t=%g: range got='%s' want='%s'\n", name, timestamp, got_rng, expected_rng);
                exit(1);
            }

            step_count++;
            sc = rng_p + 1;
        }
        case_count++;
        cur = arr_end + 1;
    }

    free(buf);
    ASSERT(case_count == 6 && step_count > 50, "parsed all 6 spec cases");
    printf("  [PASS] c99_exact_1_to_1_parity (%d cases, %d steps)\n", case_count, step_count);
    g_passed++;
}

static void test_multifactor_spec_vectors(void) {
    size_t nread = 0;
    char *buf = load_spec_vectors(&nread);
    const char *end = buf + nread;

    const char *mf_arr = find_key(buf, end, "multifactor_cases");
    ASSERT(mf_arr && *mf_arr == '[', "expected multifactor_cases array");
    const char *mf_end = find_matching_bracket(mf_arr, end);
    ASSERT(mf_end != NULL, "multifactor_cases end");

    const char *cur = mf_arr;
    int case_count = 0;
    int step_count = 0;

    while (cur < mf_end) {
        const char *name_p = find_key(cur, mf_end, "name");
        if (!name_p) break;
        char name[64];
        parse_string(name_p, name, sizeof(name));

        const char *totals_p = find_key(name_p, mf_end, "totals");
        const char *sm_p = find_key(totals_p, mf_end, "smoothness");
        const char *st_p = find_key(sm_p, mf_end, "start_time");
        const char *steps_p = find_key(st_p, mf_end, "steps");
        ASSERT(steps_p && *steps_p == '[', "expected mf steps array");

        double totals[SMART_ETA_MAX_FACTORS];
        size_t k = parse_double_array(totals_p, totals, SMART_ETA_MAX_FACTORS);

        smart_eta_mf_options opts = smart_eta_mf_default_options();
        opts.smoothness = parse_double(sm_p);
        opts.start_time = parse_double(st_p);

        smart_eta_mf_t est;
        ASSERT(smart_eta_mf_init(&est, totals, k, &opts) == SMART_ETA_OK, "mf init");

        const char *arr_end = find_matching_bracket(steps_p, mf_end);
        ASSERT(arr_end != NULL, "mf steps end");
        const char *sc = steps_p;
        while (sc < arr_end) {
            const char *comp_p = find_key(sc, arr_end, "completed");
            if (!comp_p) break;
            const char *ts_p = find_key(comp_p, arr_end, "timestamp");
            const char *exp_p = find_key(ts_p, arr_end, "expected_eta");
            const char *fmt_p = find_key(exp_p, arr_end, "expected_formatted");
            ASSERT(fmt_p != NULL, "mf expected_formatted");

            double completed[SMART_ETA_MAX_FACTORS];
            size_t ck = parse_double_array(comp_p, completed, SMART_ETA_MAX_FACTORS);
            ASSERT(ck == k, "mf completed length");
            double timestamp = parse_double(ts_p);
            char expected_fmt[64];
            parse_string(fmt_p, expected_fmt, sizeof(expected_fmt));

            double got_eta = 0.0;
            bool has_eta = smart_eta_mf_update(&est, completed, k, timestamp, &got_eta);
            if (strncmp(exp_p, "null", 4) == 0) {
                ASSERT(!has_eta, "mf expected null eta");
            } else {
                double want_eta = parse_double(exp_p);
                if (!has_eta || fabs(got_eta - want_eta) > 1e-6) {
                    fprintf(stderr, "MF Case %s t=%g: got=%.9f want=%.9f\n", name, timestamp, got_eta, want_eta);
                    exit(1);
                }
            }

            char got_fmt[48];
            smart_eta_mf_format_eta(&est, got_fmt, sizeof(got_fmt));
            if (strcmp(got_fmt, expected_fmt) != 0) {
                fprintf(stderr, "MF Case %s t=%g: fmt got='%s' want='%s'\n", name, timestamp, got_fmt, expected_fmt);
                exit(1);
            }
            step_count++;
            sc = fmt_p + 1;
        }
        case_count++;
        cur = arr_end + 1;
    }

    free(buf);
    ASSERT(case_count == 3 && step_count == 22, "parsed all 3 multifactor_cases");
    printf("  [PASS] c99_multifactor_parity (%d cases, %d steps)\n", case_count, step_count);
    g_passed++;
}

static void test_stage_spec_vectors(void) {
    size_t nread = 0;
    char *buf = load_spec_vectors(&nread);
    const char *end = buf + nread;

    const char *st_arr = find_key(buf, end, "stage_cases");
    ASSERT(st_arr && *st_arr == '[', "expected stage_cases array");
    const char *st_end = find_matching_bracket(st_arr, end);
    ASSERT(st_end != NULL, "stage_cases end");

    const char *cur = st_arr;
    int case_count = 0;
    int step_count = 0;

    while (cur < st_end) {
        const char *name_p = find_key(cur, st_end, "name");
        if (!name_p) break;
        char name[64];
        parse_string(name_p, name, sizeof(name));

        const char *priors_p = find_key(name_p, st_end, "priors");
        const char *pas_p = find_key(priors_p, st_end, "priors_are_seconds");
        const char *sm_p = find_key(pas_p, st_end, "smoothness");
        const char *steps_p = find_key(sm_p, st_end, "steps");
        ASSERT(steps_p && *steps_p == '[', "expected stage steps array");

        double priors[SMART_ETA_MAX_STAGES];
        size_t m = parse_double_array(priors_p, priors, SMART_ETA_MAX_STAGES);

        smart_eta_stage_options opts = smart_eta_stage_default_options();
        opts.priors_are_seconds = (strncmp(pas_p, "true", 4) == 0);
        opts.smoothness = parse_double(sm_p);

        smart_eta_stage_t est;
        ASSERT(smart_eta_stage_init(&est, priors, m, &opts) == SMART_ETA_OK, "stage init");

        const char *arr_end = find_matching_bracket(steps_p, st_end);
        ASSERT(arr_end != NULL, "stage steps end");
        const char *sc = steps_p;
        while (sc < arr_end) {
            const char *obj_open = strchr(sc, '{');
            if (!obj_open || obj_open >= arr_end) break;
            const char *obj_end = find_matching_brace(obj_open, arr_end);
            ASSERT(obj_end != NULL, "stage step obj end");

            const char *act_p = find_key(obj_open, obj_end, "action");
            ASSERT(act_p != NULL, "stage action");
            char action[32];
            parse_string(act_p, action, sizeof(action));

            const char *ts_p = find_key(obj_open, obj_end, "timestamp");
            double timestamp = parse_double(ts_p);

            if (strcmp(action, "start") == 0) {
                const char *idx_p = find_key(obj_open, obj_end, "index");
                const char *tot_p = find_key(obj_open, obj_end, "total");
                size_t idx = (size_t)strtol(idx_p, NULL, 10);
                double total = parse_double(tot_p);
                ASSERT(smart_eta_stage_start(&est, idx, total, 0.0, timestamp) == SMART_ETA_OK, "stage start");
            } else if (strcmp(action, "update") == 0) {
                const char *comp_p = find_key(obj_open, obj_end, "completed");
                const char *exp_p = find_key(obj_open, obj_end, "expected_eta");
                const char *fmt_p = find_key(obj_open, obj_end, "expected_formatted");
                double completed = parse_double(comp_p);
                char expected_fmt[64];
                parse_string(fmt_p, expected_fmt, sizeof(expected_fmt));

                double got_eta = 0.0;
                bool has_eta = smart_eta_stage_update(&est, completed, timestamp, &got_eta);
                double want_eta = parse_double(exp_p);
                if (!has_eta || fabs(got_eta - want_eta) > 1e-6) {
                    fprintf(stderr, "Stage Case %s t=%g: got=%.9f want=%.9f\n", name, timestamp, got_eta, want_eta);
                    exit(1);
                }
                char got_fmt[48];
                smart_eta_stage_format_eta(&est, got_fmt, sizeof(got_fmt));
                if (strcmp(got_fmt, expected_fmt) != 0) {
                    fprintf(stderr, "Stage Case %s t=%g: fmt got='%s' want='%s'\n", name, timestamp, got_fmt, expected_fmt);
                    exit(1);
                }
            } else if (strcmp(action, "finish") == 0) {
                const char *exp_p = find_key(obj_open, obj_end, "expected_eta");
                const char *fmt_p = find_key(obj_open, obj_end, "expected_formatted");
                smart_eta_stage_finish(&est, timestamp);
                double got_eta = 0.0;
                bool has_eta = smart_eta_stage_eta_seconds(&est, &got_eta);
                double want_eta = parse_double(exp_p);
                if (!has_eta || fabs(got_eta - want_eta) > 1e-6) {
                    fprintf(stderr, "Stage Finish %s t=%g: got=%.9f want=%.9f\n", name, timestamp, got_eta, want_eta);
                    exit(1);
                }
                char expected_fmt[64];
                parse_string(fmt_p, expected_fmt, sizeof(expected_fmt));
                char got_fmt[48];
                smart_eta_stage_format_eta(&est, got_fmt, sizeof(got_fmt));
                if (strcmp(got_fmt, expected_fmt) != 0) {
                    fprintf(stderr, "Stage Finish %s t=%g: fmt got='%s' want='%s'\n", name, timestamp, got_fmt, expected_fmt);
                    exit(1);
                }
                ASSERT(smart_eta_stage_is_done(&est), "stage done after finish");
            }
            step_count++;
            sc = obj_end + 1;
        }
        case_count++;
        cur = arr_end + 1;
    }

    free(buf);
    ASSERT(case_count == 3 && step_count == 36, "parsed all 3 stage_cases");
    printf("  [PASS] c99_stage_parity (%d cases, %d steps)\n", case_count, step_count);
    g_passed++;
}

static void test_multifactor_and_stage_lifecycle(void) {
    /* MultiFactor lifecycle: validation, advance, predict, pause/resume, set_totals */
    smart_eta_mf_t mf;
    double bad_tot[2] = {100.0, 0.0};
    double tot[2] = {100.0, 200.0};
    ASSERT(smart_eta_mf_init(NULL, tot, 2, NULL) == SMART_ETA_ERR_NULL_PTR, "mf null");
    ASSERT(smart_eta_mf_init(&mf, tot, 0, NULL) == SMART_ETA_ERR_INVALID_COUNT, "mf k=0");
    ASSERT(smart_eta_mf_init(&mf, bad_tot, 2, NULL) == SMART_ETA_ERR_INVALID_TOTAL, "mf zero total");
    ASSERT(smart_eta_mf_init(&mf, tot, 2, NULL) == SMART_ETA_OK, "mf ok");

    double d1[2] = {25.0, 50.0};
    double eta1 = 0.0;
    ASSERT(smart_eta_mf_advance(&mf, d1, 2, 2.0, &eta1) && eta1 > 0.0, "mf advance");
    ASSERT(fabs(smart_eta_mf_progress(&mf) - 0.25) < 1e-9, "mf progress");

    double pred = 0.0;
    ASSERT(smart_eta_mf_predict(&mf, 3.0, &pred) && fabs(pred - (eta1 - 1.0)) < 1e-9, "mf predict");

    smart_eta_mf_pause(&mf, 4.0);
    ASSERT(smart_eta_mf_is_paused(&mf), "mf paused");
    double pred_paused = 0.0;
    ASSERT(smart_eta_mf_predict(&mf, 100.0, &pred_paused) && fabs(pred_paused - (eta1 - 2.0)) < 1e-9, "mf predict paused");
    smart_eta_mf_resume(&mf, 14.0);
    ASSERT(!smart_eta_mf_is_paused(&mf), "mf resumed");

    double new_tot[2] = {200.0, 400.0};
    ASSERT(smart_eta_mf_set_totals(&mf, new_tot, 2) == SMART_ETA_OK, "mf set_totals");
    ASSERT(fabs(smart_eta_mf_progress(&mf) - 0.125) < 1e-9, "mf progress after set_totals");

    /* Stage lifecycle: validation, advance, predict, pause/resume, set_total, finish */
    smart_eta_stage_t st;
    double priors[2] = {10.0, 20.0};
    double bad_priors[2] = {10.0, -1.0};
    ASSERT(smart_eta_stage_init(NULL, priors, 2, NULL) == SMART_ETA_ERR_NULL_PTR, "stage null");
    ASSERT(smart_eta_stage_init(&st, priors, 0, NULL) == SMART_ETA_ERR_INVALID_COUNT, "stage m=0");
    ASSERT(smart_eta_stage_init(&st, bad_priors, 2, NULL) == SMART_ETA_ERR_INVALID_PRIOR, "stage bad prior");

    smart_eta_stage_options sopts = smart_eta_stage_default_options();
    sopts.priors_are_seconds = true;
    ASSERT(smart_eta_stage_init(&st, priors, 2, &sopts) == SMART_ETA_OK, "stage ok");
    ASSERT(smart_eta_stage_set_total(&st, 50.0) == SMART_ETA_ERR_NO_ACTIVE_STAGE, "stage set_total no active");
    ASSERT(smart_eta_stage_start(&st, 5, 100.0, 0.0, 0.0) == SMART_ETA_ERR_INVALID_STAGE_INDEX, "stage bad idx");
    ASSERT(smart_eta_stage_start(&st, 0, 100.0, 0.0, 0.0) == SMART_ETA_OK, "stage start 0");

    double seta = 0.0;
    ASSERT(smart_eta_stage_advance(&st, 50.0, 5.0, &seta) && seta > 0.0, "stage advance");
    ASSERT(smart_eta_stage_set_total(&st, 200.0) == SMART_ETA_OK, "stage set_total");

    smart_eta_stage_pause(&st, 6.0);
    ASSERT(smart_eta_stage_is_paused(&st), "stage paused");
    double spred = 0.0;
    ASSERT(smart_eta_stage_predict(&st, 50.0, &spred) && spred > 0.0, "stage predict paused");
    smart_eta_stage_resume(&st, 16.0);
    ASSERT(!smart_eta_stage_is_paused(&st), "stage resumed");

    ASSERT(smart_eta_stage_start(&st, 1, 100.0, 0.0, 20.0) == SMART_ETA_OK, "stage start 1");
    ASSERT(st.has_stage_duration[0] && fabs(st.stage_durations[0] - 10.0) < 1e-9, "stage 0 dur excludes pause");
    ASSERT(smart_eta_stage_update(&st, 100.0, 40.0, &seta) && fabs(seta) < 1e-9, "stage 1 done");
    smart_eta_stage_finish(&st, 40.0);
    ASSERT(smart_eta_stage_is_done(&st) && fabs(smart_eta_stage_progress(&st) - 1.0) < 1e-9, "stage all done");

    printf("  [PASS] c99_multifactor_and_stage_lifecycle\n");
    g_passed++;
}

static void test_validation_and_atomic_reset(void) {
    smart_eta_t est;
    smart_eta_options opts = smart_eta_default_options();
    ASSERT(smart_eta_init(NULL, 100.0, NULL) == SMART_ETA_ERR_NULL_PTR, "null ptr");
    ASSERT(smart_eta_init(&est, -1.0, NULL) == SMART_ETA_ERR_INVALID_TOTAL, "neg total");
    ASSERT(smart_eta_init(&est, (double)NAN, NULL) == SMART_ETA_ERR_INVALID_TOTAL, "nan total");
    ASSERT(smart_eta_init(&est, (double)INFINITY, NULL) == SMART_ETA_ERR_INVALID_TOTAL, "inf total");

    opts.start_time = (double)NAN;
    ASSERT(smart_eta_init(&est, 100.0, &opts) == SMART_ETA_ERR_INVALID_START_TIME, "nan start");
    opts = smart_eta_default_options();
    opts.smoothness = (double)INFINITY;
    ASSERT(smart_eta_init(&est, 100.0, &opts) == SMART_ETA_ERR_INVALID_SMOOTHNESS, "inf smooth");
    opts = smart_eta_default_options();
    opts.min_update_interval = -0.1;
    ASSERT(smart_eta_init(&est, 100.0, &opts) == SMART_ETA_ERR_INVALID_MIN_UPDATE_INTERVAL, "neg interval");

    opts = smart_eta_default_options();
    opts.smoothness = 0.5;
    opts.min_update_interval = 0.25;
    ASSERT(smart_eta_init(&est, 100.0, &opts) == SMART_ETA_OK, "valid init");
    double eta1 = 0.0;
    ASSERT(smart_eta_update(&est, 40.0, 2.0, &eta1), "update");

    /* Failed reset leaves state intact. */
    ASSERT(smart_eta_reset(&est, -5.0, 0.0) == SMART_ETA_ERR_INVALID_TOTAL, "bad reset");
    ASSERT(est.completed == 40.0 && est.eta_seconds == eta1, "atomic reset");

    /* Valid reset preserves smoothness & min_update_interval. */
    ASSERT(smart_eta_reset(&est, 200.0, 10.0) == SMART_ETA_OK, "good reset");
    ASSERT(est.total == 200.0 && est.completed == 0.0 && est.smoothness == 0.5 && est.min_update_interval == 0.25, "reset preserved");

    printf("  [PASS] c99_validation_and_atomic_reset\n");
    g_passed++;
}

static void test_edge_cases_and_formatting(void) {
    char buf[64];

    smart_eta_format_eta(0.0, false, buf, sizeof(buf));
    ASSERT(strcmp(buf, "--:--") == 0, "no eta");
    smart_eta_format_eta((double)NAN, true, buf, sizeof(buf));
    ASSERT(strcmp(buf, "--:--") == 0, "nan eta");
    smart_eta_format_eta((double)INFINITY, true, buf, sizeof(buf));
    ASSERT(strcmp(buf, "--:--") == 0, "inf eta");
    smart_eta_format_eta(-5.0, true, buf, sizeof(buf));
    ASSERT(strcmp(buf, "0s") == 0, "neg eta");
    smart_eta_format_eta(44.5, true, buf, sizeof(buf));
    ASSERT(strcmp(buf, "45s") == 0, "44.5");
    smart_eta_format_eta(59.5, true, buf, sizeof(buf));
    ASSERT(strcmp(buf, "1m 00s") == 0, "59.5");
    smart_eta_format_eta(3599.9, true, buf, sizeof(buf));
    ASSERT(strcmp(buf, "1h 00m") == 0, "3599.9");
    smart_eta_format_eta(86399.9, true, buf, sizeof(buf));
    ASSERT(strcmp(buf, "1d 00h") == 0, "86399.9");
    smart_eta_format_eta(90000.0, true, buf, sizeof(buf));
    ASSERT(strcmp(buf, "1d 01h") == 0, "90000");

    smart_eta_format_eta_range(0.0, 0.0, false, buf, sizeof(buf));
    ASSERT(strcmp(buf, "--:--") == 0, "no bounds range");
    smart_eta_format_eta_range((double)NAN, 10.0, true, buf, sizeof(buf));
    ASSERT(strcmp(buf, "--:--") == 0, "nan bounds range");
    smart_eta_format_eta_range(10.0, 10.2, true, buf, sizeof(buf));
    ASSERT(strcmp(buf, "10s") == 0, "equal rounded bounds range");
    smart_eta_format_eta_range(30.8, 204.7, true, buf, sizeof(buf));
    ASSERT(strcmp(buf, "31s - 3m 25s") == 0, "distinct bounds range");

    smart_eta_format_speed(0.0, false, "B", buf, sizeof(buf));
    ASSERT(strcmp(buf, "-- B/s") == 0, "no speed B");
    smart_eta_format_speed(0.0, false, "items", buf, sizeof(buf));
    ASSERT(strcmp(buf, "-- items/s") == 0, "no speed items");
    smart_eta_format_speed(-0.0, true, "B", buf, sizeof(buf));
    ASSERT(strcmp(buf, "0.0 B/s") == 0, "-0.0 speed");
    smart_eta_format_speed(2.5 * 1024.0 * 1024.0 * 1024.0 * 1024.0, true, "B", buf, sizeof(buf));
    ASSERT(strcmp(buf, "2.5 TB/s") == 0, "TB/s");
    smart_eta_format_speed(12.34, true, "items", buf, sizeof(buf));
    ASSERT(strcmp(buf, "12.3 items/s") == 0, "items/s");
    /* Huge value (>= 1e17) scientific branch must still use '.' under comma locales. */
    smart_eta_format_speed(1.5e20, true, "items", buf, sizeof(buf));
    ASSERT(strchr(buf, ',') == NULL && strchr(buf, '.') != NULL, "sci branch uses dot");
    /* Boundary 2^53 and NULL/zero buffers. */
    smart_eta_format_eta(SMART_ETA_MAX_FORMAT_SECS, true, buf, sizeof(buf));
    ASSERT(strcmp(buf, "--:--") == 0, "2^53 boundary");
    ASSERT(smart_eta_format_eta(10.0, true, NULL, 10) == 0, "null buf");
    ASSERT(smart_eta_format_eta(10.0, true, buf, 0) == 0, "zero buf");

    /* total == 0.0 starts finished. */
    smart_eta_t zero_est;
    ASSERT(smart_eta_init(&zero_est, 0.0, NULL) == SMART_ETA_OK, "zero total init");
    ASSERT(smart_eta_is_finished(&zero_est) && smart_eta_progress(&zero_est) == 1.0, "zero finished");

    /* NaN / Inf / backward timestamp / stall / speed query safety. */
    smart_eta_t est;
    ASSERT(smart_eta_init(&est, 100.0, NULL) == SMART_ETA_OK, "init");
    double e1 = 0.0, e2 = 0.0, spd = 0.0;
    ASSERT(smart_eta_update(&est, 20.0, 2.0, &e1), "valid update");
    ASSERT(smart_eta_speed(&est, &spd) && spd > 0.0, "speed query");
    ASSERT(smart_eta_remaining(&est) == 80.0 && !smart_eta_is_stalled(&est), "rem/stall");
    ASSERT(smart_eta_update(&est, (double)NAN, 3.0, &e2) && e2 == e1, "nan ignored");
    ASSERT(smart_eta_update(&est, 30.0, 1.0, &e2) && e2 == e1, "backward t ignored");
    ASSERT(smart_eta_advance(&est, (double)NAN, 3.0, &e2) && e2 == e1, "nan advance");
    /* Stall detection (dc == 0 after advancing prev_c to 30) */
    ASSERT(smart_eta_update(&est, 30.0, 10.0, &e2), "advance prev_c");
    ASSERT(smart_eta_update(&est, 30.0, 20.0, &e2) && smart_eta_is_stalled(&est), "stalled");

    printf("  [PASS] c99_edge_cases_and_locale_invariant_formatting\n");
    g_passed++;
}

static void test_perf(void) {
    smart_eta_t est;
    ASSERT(smart_eta_init(&est, 1e9, NULL) == SMART_ETA_OK, "init");
    const int n = 200000;
    clock_t t0 = clock();
    double sink = 0.0;
    for (int i = 1; i <= n; i++) {
        double out = 0.0;
        smart_eta_update(&est, (double)i * 10.0, (double)i, &out);
        sink += out;
    }
    clock_t t1 = clock();
    double sec = (double)(t1 - t0) / (double)CLOCKS_PER_SEC;
    double ns = (sec * 1e9) / (double)n;
    ASSERT(sink >= 0.0, "sink");
    printf("    C99 smart_eta_update: %.1f ns/update\n", ns);
    printf("  [PASS] c99_perf\n");
    g_passed++;
}

int main(void) {
    setlocale(LC_ALL, "C");
    test_parity_spec_vectors();
    test_multifactor_spec_vectors();
    test_stage_spec_vectors();
    test_multifactor_and_stage_lifecycle();
    test_validation_and_atomic_reset();
    /* Force comma decimal locale if available to verify locale-independent formatting. */
    setlocale(LC_ALL, "pl_PL.UTF-8");
    test_edge_cases_and_formatting();
    setlocale(LC_ALL, "C");
    test_perf();
    printf("\nAll %d C99 tests passed!\n", g_passed);
    return 0;
}
