#define _CRT_SECURE_NO_WARNINGS
#include "smart_eta.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#define ASSERT(cond, msg)                                                              \
    do {                                                                               \
        if (!(cond)) {                                                                 \
            std::cerr << "FAIL: " << (msg) << " (" << __FILE__ << ":" << __LINE__ << ")\n"; \
            return 1;                                                                  \
        }                                                                              \
    } while (0)

namespace {

const char *skip_ws(const char *p) {
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
    return p;
}

const char *find_key(const char *p, const char *end, const char *key) {
    char pat[64];
    std::snprintf(pat, sizeof(pat), "\"%s\"", key);
    size_t klen = std::strlen(pat);
    while (p + klen < end) {
        if (std::memcmp(p, pat, klen) == 0) {
            p += klen;
            p = skip_ws(p);
            if (*p == ':') return skip_ws(p + 1);
        }
        p++;
    }
    return nullptr;
}

double parse_double(const char *p) {
    return std::strtod(p, nullptr);
}

std::string parse_string(const char *p) {
    if (!p || *p != '"') return {};
    p++;
    std::string out;
    while (*p && *p != '"') {
        out.push_back(*p++);
    }
    return out;
}

std::vector<double> parse_double_array(const char *p) {
    std::vector<double> out;
    p = skip_ws(p);
    if (!p || *p != '[') return out;
    p++;
    while (*p) {
        p = skip_ws(p);
        if (*p == ']') break;
        char *endp = nullptr;
        double val = std::strtod(p, &endp);
        if (endp == p) break;
        out.push_back(val);
        p = skip_ws(endp);
        if (*p == ',') p++;
    }
    return out;
}

const char *find_matching_delim(const char *open_p, const char *end, char open_c, char close_c) {
    if (!open_p || *open_p != open_c) return nullptr;
    int depth = 0;
    bool in_str = false;
    for (const char *p = open_p; p < end; p++) {
        if (*p == '"' && (p == open_p || *(p - 1) != '\\')) {
            in_str = !in_str;
        } else if (!in_str) {
            if (*p == open_c) depth++;
            else if (*p == close_c) {
                depth--;
                if (depth == 0) return p;
            }
        }
    }
    return nullptr;
}

bool load_spec_vectors(std::string &out) {
    std::FILE *f = std::fopen("../spec/test_vectors.json", "rb");
    if (!f) return false;
    std::fseek(f, 0, SEEK_END);
    long sz = std::ftell(f);
    if (sz <= 0) {
        std::fclose(f);
        return false;
    }
    std::fseek(f, 0, SEEK_SET);
    out.resize(static_cast<size_t>(sz));
    size_t nread = std::fread(&out[0], 1, static_cast<size_t>(sz), f);
    out.resize(nread);
    std::fclose(f);
    return nread > 0;
}

} /* namespace */

int main() {
    using namespace smart_eta;

    std::string spec_json;
    ASSERT(load_spec_vectors(spec_json), "load ../spec/test_vectors.json");
    const char *buf = spec_json.c_str();
    const char *end = buf + spec_json.size();

    // 1. Full 1D spec vector parity (ETA, formatted, p10, p90, range)
    {
        const char *cases_arr = find_key(buf, end, "cases");
        ASSERT(cases_arr && *cases_arr == '[', "expected cases array");
        const char *cases_end = find_matching_delim(cases_arr, end, '[', ']');
        ASSERT(cases_end != nullptr, "cases end");

        const char *cur = cases_arr;
        int case_count = 0;
        int step_count = 0;
        while (cur < cases_end) {
            const char *name_p = find_key(cur, cases_end, "name");
            if (!name_p) break;
            std::string name = parse_string(name_p);

            const char *tot_p = find_key(name_p, cases_end, "total");
            const char *st_p = find_key(tot_p, cases_end, "start_time");
            const char *sm_p = find_key(st_p, cases_end, "smoothness");
            const char *mi_p = find_key(sm_p, cases_end, "min_update_interval");
            const char *steps_p = find_key(mi_p, cases_end, "steps");
            ASSERT(steps_p && *steps_p == '[', "expected 1D steps array");

            Options opts;
            opts.start_time = parse_double(st_p);
            opts.smoothness = parse_double(sm_p);
            opts.min_update_interval = parse_double(mi_p);

            auto maybe = Estimator::try_create(parse_double(tot_p), opts);
            ASSERT(maybe.has_value(), "1D try_create");
            Estimator est = *maybe;

            const char *arr_end = find_matching_delim(steps_p, cases_end, '[', ']');
            ASSERT(arr_end != nullptr, "1D steps end");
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
                ASSERT(fmt_p && p10_p && p90_p && rng_p, "1D step fields");

                double completed = parse_double(comp_p);
                double timestamp = parse_double(ts_p);
                std::string expected_fmt = parse_string(fmt_p);
                std::string expected_rng = parse_string(rng_p);

                auto got_eta = est.update_at(completed, timestamp);
                if (std::strncmp(exp_p, "null", 4) == 0) {
                    ASSERT(!got_eta.has_value(), "expected null 1D eta");
                } else {
                    double want_eta = parse_double(exp_p);
                    if (!got_eta.has_value() || std::fabs(*got_eta - want_eta) > 1e-6) {
                        std::cerr << "1D Case " << name << " t=" << timestamp
                                  << ": got=" << (got_eta ? *got_eta : -1.0)
                                  << " want=" << want_eta << "\n";
                        return 1;
                    }
                }
                ASSERT(est.format_eta() == expected_fmt, "1D format_eta mismatch");

                auto bounds = est.eta_bounds();
                auto snap = est.snapshot();
                if (std::strncmp(p10_p, "null", 4) == 0) {
                    ASSERT(!bounds.has_value() && !est.eta_p10().has_value() && !est.eta_p90().has_value(),
                           "expected null bounds");
                    ASSERT(!snap.eta_p10.has_value() && !snap.eta_p90.has_value(), "snapshot null bounds");
                } else {
                    double want_p10 = parse_double(p10_p);
                    double want_p90 = parse_double(p90_p);
                    ASSERT(bounds.has_value(), "expected non-null bounds");
                    if (std::fabs(bounds->first - want_p10) > 1e-6
                        || std::fabs(bounds->second - want_p90) > 1e-6) {
                        std::cerr << "1D Case " << name << " t=" << timestamp
                                  << " bounds mismatch\n";
                        return 1;
                    }
                    ASSERT(snap.eta_p10.has_value() && *snap.eta_p10 == bounds->first, "snapshot p10");
                    ASSERT(snap.eta_p90.has_value() && *snap.eta_p90 == bounds->second, "snapshot p90");
                }
                ASSERT(est.format_eta_range() == expected_rng, "1D format_eta_range mismatch");

                step_count++;
                sc = rng_p + 1;
            }
            case_count++;
            cur = arr_end + 1;
        }
        ASSERT(case_count == 6 && step_count > 50, "parsed all 6 1D spec cases");
    }

    // 2. Full MultiFactorEstimator spec vector parity (all multifactor_cases)
    {
        const char *mf_arr = find_key(buf, end, "multifactor_cases");
        ASSERT(mf_arr && *mf_arr == '[', "expected multifactor_cases array");
        const char *mf_end = find_matching_delim(mf_arr, end, '[', ']');
        ASSERT(mf_end != nullptr, "multifactor_cases end");

        const char *cur = mf_arr;
        int case_count = 0;
        int step_count = 0;
        while (cur < mf_end) {
            const char *name_p = find_key(cur, mf_end, "name");
            if (!name_p) break;
            std::string name = parse_string(name_p);

            const char *totals_p = find_key(name_p, mf_end, "totals");
            const char *sm_p = find_key(totals_p, mf_end, "smoothness");
            const char *st_p = find_key(sm_p, mf_end, "start_time");
            const char *steps_p = find_key(st_p, mf_end, "steps");
            ASSERT(steps_p && *steps_p == '[', "expected mf steps array");

            std::vector<double> totals = parse_double_array(totals_p);
            MultiFactorOptions opts;
            opts.smoothness = parse_double(sm_p);
            opts.start_time = parse_double(st_p);

            auto maybe = MultiFactorEstimator::try_create(totals, opts);
            ASSERT(maybe.has_value(), "mf try_create");
            MultiFactorEstimator mf = *maybe;

            const char *arr_end = find_matching_delim(steps_p, mf_end, '[', ']');
            ASSERT(arr_end != nullptr, "mf steps end");
            const char *sc = steps_p;
            while (sc < arr_end) {
                const char *comp_p = find_key(sc, arr_end, "completed");
                if (!comp_p) break;
                const char *ts_p = find_key(comp_p, arr_end, "timestamp");
                const char *exp_p = find_key(ts_p, arr_end, "expected_eta");
                const char *fmt_p = find_key(exp_p, arr_end, "expected_formatted");
                ASSERT(fmt_p != nullptr, "mf step fields");

                std::vector<double> completed = parse_double_array(comp_p);
                double timestamp = parse_double(ts_p);
                std::string expected_fmt = parse_string(fmt_p);

                auto got_eta = mf.update_at(completed, timestamp);
                if (std::strncmp(exp_p, "null", 4) == 0) {
                    ASSERT(!got_eta.has_value(), "mf expected null eta");
                } else {
                    double want_eta = parse_double(exp_p);
                    if (!got_eta.has_value() || std::fabs(*got_eta - want_eta) > 1e-6) {
                        std::cerr << "MF Case " << name << " t=" << timestamp
                                  << ": got=" << (got_eta ? *got_eta : -1.0)
                                  << " want=" << want_eta << "\n";
                        return 1;
                    }
                }
                ASSERT(mf.format_eta() == expected_fmt, "mf format_eta mismatch");

                step_count++;
                sc = fmt_p + 1;
            }
            case_count++;
            cur = arr_end + 1;
        }
        ASSERT(case_count == 3 && step_count == 22, "parsed all 3 multifactor_cases");
    }

    // 3. Full StageEstimator spec vector parity (all stage_cases)
    {
        const char *st_arr = find_key(buf, end, "stage_cases");
        ASSERT(st_arr && *st_arr == '[', "expected stage_cases array");
        const char *st_end = find_matching_delim(st_arr, end, '[', ']');
        ASSERT(st_end != nullptr, "stage_cases end");

        const char *cur = st_arr;
        int case_count = 0;
        int step_count = 0;
        while (cur < st_end) {
            const char *name_p = find_key(cur, st_end, "name");
            if (!name_p) break;
            std::string name = parse_string(name_p);

            const char *priors_p = find_key(name_p, st_end, "priors");
            const char *pas_p = find_key(priors_p, st_end, "priors_are_seconds");
            const char *sm_p = find_key(pas_p, st_end, "smoothness");
            const char *steps_p = find_key(sm_p, st_end, "steps");
            ASSERT(steps_p && *steps_p == '[', "expected stage steps array");

            std::vector<double> priors = parse_double_array(priors_p);
            StageOptions opts;
            opts.priors_are_seconds = (std::strncmp(pas_p, "true", 4) == 0);
            opts.smoothness = parse_double(sm_p);

            auto maybe = StageEstimator::try_create(priors, opts);
            ASSERT(maybe.has_value(), "stage try_create");
            StageEstimator st = *maybe;

            const char *arr_end = find_matching_delim(steps_p, st_end, '[', ']');
            ASSERT(arr_end != nullptr, "stage steps end");
            const char *sc = steps_p;
            while (sc < arr_end) {
                const char *obj_open = std::strchr(sc, '{');
                if (!obj_open || obj_open >= arr_end) break;
                const char *obj_end = find_matching_delim(obj_open, arr_end, '{', '}');
                ASSERT(obj_end != nullptr, "stage step obj end");

                const char *act_p = find_key(obj_open, obj_end, "action");
                ASSERT(act_p != nullptr, "stage action");
                std::string action = parse_string(act_p);
                double timestamp = parse_double(find_key(obj_open, obj_end, "timestamp"));

                if (action == "start") {
                    size_t idx = static_cast<size_t>(std::strtol(find_key(obj_open, obj_end, "index"), nullptr, 10));
                    double total = parse_double(find_key(obj_open, obj_end, "total"));
                    ASSERT(st.try_start_stage_at(idx, total, timestamp) == SMART_ETA_OK, "stage start");
                } else if (action == "update") {
                    double completed = parse_double(find_key(obj_open, obj_end, "completed"));
                    double want_eta = parse_double(find_key(obj_open, obj_end, "expected_eta"));
                    std::string expected_fmt = parse_string(find_key(obj_open, obj_end, "expected_formatted"));
                    auto got_eta = st.update_at(completed, timestamp);
                    if (!got_eta.has_value() || std::fabs(*got_eta - want_eta) > 1e-6) {
                        std::cerr << "Stage Case " << name << " t=" << timestamp
                                  << ": got=" << (got_eta ? *got_eta : -1.0)
                                  << " want=" << want_eta << "\n";
                        return 1;
                    }
                    ASSERT(st.format_eta() == expected_fmt, "stage format_eta mismatch");
                } else if (action == "finish") {
                    double want_eta = parse_double(find_key(obj_open, obj_end, "expected_eta"));
                    std::string expected_fmt = parse_string(find_key(obj_open, obj_end, "expected_formatted"));
                    st.finish_stage_at(timestamp);
                    auto got_eta = st.eta_seconds();
                    ASSERT(got_eta.has_value() && std::fabs(*got_eta - want_eta) < 1e-6, "stage finish eta");
                    ASSERT(st.format_eta() == expected_fmt, "stage finish fmt");
                    ASSERT(st.is_done(), "stage done after finish");
                }
                step_count++;
                sc = obj_end + 1;
            }
            case_count++;
            cur = arr_end + 1;
        }
        ASSERT(case_count == 3 && step_count == 36, "parsed all 3 stage_cases");
    }

    // 4. Monotonic steady_clock update() & advance() with positive start_time
    {
        Options opts;
        opts.start_time = 100.0;
        auto maybe = Estimator::try_create(1000.0, opts);
        ASSERT(maybe.has_value(), "try_create monotonic");
        Estimator est = *maybe;
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
        auto eta1 = est.update(100.0);
        ASSERT(eta1.has_value() && *eta1 > 0.0, "monotonic update with start_time");
        ASSERT(est.eta_duration().has_value() && est.eta_duration()->count() > 0.0, "eta_duration");
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
        auto eta2 = est.advance(100.0);
        ASSERT(eta2.has_value() && *eta2 > 0.0 && est.completed() == 200.0, "monotonic advance");
    }

    // 5. Non-throwing try_create / try_reset (Unreal / -fno-exceptions compatible)
    {
        ASSERT(!Estimator::try_create(-1.0).has_value(), "try_create rejects negative");
        auto maybe = Estimator::try_create(100.0, Options{0.0, 0.5, 0.0, 0.0});
        ASSERT(maybe.has_value(), "try_create valid");
        maybe->update_at(50.0, 1.0);
        ASSERT(maybe->try_reset(-5.0) == SMART_ETA_ERR_INVALID_TOTAL && maybe->completed() == 50.0, "atomic try_reset");
        ASSERT(maybe->try_reset(200.0, 0.0) == SMART_ETA_OK && maybe->total() == 200.0 && maybe->smoothness() == 0.5, "try_reset ok");
    }

#if defined(__cpp_exceptions) || defined(__EXCEPTIONS) || defined(_CPPUNWIND)
    // 6. Exception validation & atomic reset
    {
        bool threw = false;
        try {
            Estimator bad(-1.0);
            (void)bad;
        } catch (const std::invalid_argument &) {
            threw = true;
        }
        ASSERT(threw, "negative total throws");

        Estimator est(100.0, Options{0.0, 0.5, 0.0, 0.0});
        est.update_at(50.0, 1.0);
        bool reset_threw = false;
        try {
            est.reset(-5.0);
        } catch (const std::invalid_argument &) {
            reset_threw = true;
        }
        ASSERT(reset_threw && est.completed() == 50.0, "atomic reset");
        est.reset(200.0, 0.0);
        ASSERT(est.total() == 200.0 && est.completed() == 0.0 && est.smoothness() == 0.5, "reset ok");
    }
#endif

    // 7. Formatting helpers (including range and long custom unit)
    {
        ASSERT(format_eta(std::nullopt) == "--:--", "nullopt eta");
        ASSERT(format_eta(90000.0) == "1d 01h", "90000 eta");
        ASSERT(format_eta_range(std::nullopt, 10.0) == "--:--", "nullopt range");
        ASSERT(format_eta_range(10.0, 10.2) == "10s", "equal range");
        ASSERT(format_eta_range(30.8, 204.7) == "31s - 3m 25s", "distinct range");
        ASSERT(format_speed(std::nullopt) == "-- B/s", "nullopt speed");
        ASSERT(format_speed(1024.0 * 1024.0 * 42.5) == "42.5 MB/s", "MB/s");
        std::string long_unit(80, 'x');
        std::string formatted = format_speed(12.34, long_unit.c_str());
        ASSERT(formatted == ("12.3 " + long_unit + "/s"), "no truncation on long unit");
    }

    // 8. MultiFactorEstimator & StageEstimator lifecycle (works under -fno-exceptions)
    {
        ASSERT(!MultiFactorEstimator::try_create(std::vector<double>{}).has_value(), "mf empty rejected");
        MultiFactorOptions mopts;
        mopts.smoothness = 0.0;
        mopts.start_time = 0.0;
        auto maybe_mf = MultiFactorEstimator::try_create({1000.0, 5000.0}, mopts);
        ASSERT(maybe_mf.has_value(), "mf try_create");
        MultiFactorEstimator mf = *maybe_mf;
        auto e1 = mf.update_at({100.0, 0.0}, 2.0);
        ASSERT(e1.has_value() && std::fabs(*e1 - 38.0) < 1e-6, "mf lifecycle step 1");
        auto pred = mf.predict_at(4.0);
        ASSERT(pred.has_value() && std::fabs(*pred - 36.0) < 1e-6, "mf predict");
        mf.pause_at(5.0);
        ASSERT(mf.is_paused(), "mf paused");
        mf.resume_at(15.0);
        ASSERT(!mf.is_paused(), "mf resumed");
        ASSERT(mf.weights().size() == 2 && mf.dimensions() == 2, "mf weights");
        ASSERT(mf.try_set_totals({2000.0, 10000.0}) == SMART_ETA_OK, "mf set_totals");

        ASSERT(!StageEstimator::try_create(std::vector<double>{}).has_value(), "stage empty rejected");
        StageOptions sopts;
        sopts.priors_are_seconds = false;
        sopts.smoothness = 0.0;
        auto maybe_st = StageEstimator::try_create({1.0, 1.0}, sopts);
        ASSERT(maybe_st.has_value(), "stage try_create");
        StageEstimator st = *maybe_st;
        ASSERT(st.try_start_stage_at(0, 50.0, 0.0) == SMART_ETA_OK, "stage start 0");
        ASSERT(st.update_at(25.0, 10.0).has_value(), "stage update 0");
        ASSERT(st.try_start_stage_at(1, 50.0, 20.0) == SMART_ETA_OK, "stage start 1");
        ASSERT(st.stage_duration(0).has_value() && std::fabs(*st.stage_duration(0) - 20.0) < 1e-6, "stage 0 dur");
        ASSERT(st.stage_count() == 2 && st.stage_index() == 1, "stage meta");
        ASSERT(st.predict_at(21.0).has_value(), "stage predict");
        st.pause_at(22.0);
        ASSERT(st.is_paused(), "stage paused");
        st.resume_at(32.0);
        ASSERT(!st.is_paused(), "stage resumed");
    }

#if defined(__cpp_exceptions) || defined(__EXCEPTIONS) || defined(_CPPUNWIND)
    // 9. MultiFactorEstimator & StageEstimator exception checks
    {
        bool mf_threw = false;
        try {
            MultiFactorEstimator bad({-1.0, 10.0});
            (void)bad;
        } catch (const std::invalid_argument &) {
            mf_threw = true;
        }
        ASSERT(mf_threw, "mf invalid total throws");

        bool st_threw = false;
        try {
            StageEstimator st({10.0, 20.0});
            st.set_stage_total(100.0);
        } catch (const std::runtime_error &) {
            st_threw = true;
        }
        ASSERT(st_threw, "stage set_stage_total without active stage throws");
    }
#endif

    std::cout << "All C++17 tests passed!\n";
    return 0;
}
