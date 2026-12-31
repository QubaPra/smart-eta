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

static void test_parity_spec_vectors(void) {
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

    const char *cur = buf;
    const char *end = buf + nread;
    int case_count = 0;
    int step_count = 0;

    while (cur < end) {
        const char *name_p = find_key(cur, end, "name");
        if (!name_p) break;
        char name[64];
        parse_string(name_p, name, sizeof(name));

        const char *tot_p = find_key(name_p, end, "total");
        const char *st_p = find_key(tot_p, end, "start_time");
        const char *sm_p = find_key(st_p, end, "smoothness");
        const char *mi_p = find_key(sm_p, end, "min_update_interval");
        const char *steps_p = find_key(mi_p, end, "steps");
        ASSERT(steps_p && *steps_p == '[', "expected steps array");

        smart_eta_options opts = smart_eta_default_options();
        opts.start_time = parse_double(st_p);
        opts.smoothness = parse_double(sm_p);
        opts.min_update_interval = parse_double(mi_p);

        smart_eta_t est;
        ASSERT(smart_eta_init(&est, parse_double(tot_p), &opts) == SMART_ETA_OK, "init");

        const char *arr_end = strchr(steps_p, ']');
        ASSERT(arr_end != NULL, "steps end");
        const char *sc = steps_p;
        while (sc < arr_end) {
            const char *comp_p = find_key(sc, arr_end, "completed");
            if (!comp_p) break;
            const char *ts_p = find_key(comp_p, arr_end, "timestamp");
            const char *exp_p = find_key(ts_p, arr_end, "expected_eta");
            const char *fmt_p = find_key(exp_p, arr_end, "expected_formatted");
            ASSERT(fmt_p != NULL, "expected_formatted");

            double completed = parse_double(comp_p);
            double timestamp = parse_double(ts_p);
            char expected_fmt[64];
            parse_string(fmt_p, expected_fmt, sizeof(expected_fmt));

            double got_eta = 0.0;
            bool has_eta = smart_eta_update(&est, completed, timestamp, &got_eta);
            if (strncmp(exp_p, "null", 4) == 0) {
                ASSERT(!has_eta, "expected null eta");
            } else {
                double want_eta = parse_double(exp_p);
                if (!has_eta || fabs(got_eta - want_eta) > 1e-6) {
                    fprintf(stderr, "Case %s t=%g: got=%g want=%g\n", name, timestamp, got_eta, want_eta);
                    exit(1);
                }
            }

            char got_fmt[48];
            smart_eta_format_eta(got_eta, has_eta, got_fmt, sizeof(got_fmt));
            if (strcmp(got_fmt, expected_fmt) != 0) {
                fprintf(stderr, "Case %s t=%g: fmt got='%s' want='%s'\n", name, timestamp, got_fmt, expected_fmt);
                exit(1);
            }
            step_count++;
            sc = fmt_p + 1;
        }
        case_count++;
        cur = arr_end + 1;
    }

    free(buf);
    ASSERT(case_count == 5 && step_count > 30, "parsed all 5 spec cases");
    printf("  [PASS] c99_exact_1_to_1_parity (%d cases, %d steps)\n", case_count, step_count);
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
    test_validation_and_atomic_reset();
    /* Force comma decimal locale if available to verify locale-independent formatting. */
    setlocale(LC_ALL, "pl_PL.UTF-8");
    test_edge_cases_and_formatting();
    setlocale(LC_ALL, "C");
    test_perf();
    printf("\nAll %d C99 tests passed!\n", g_passed);
    return 0;
}
