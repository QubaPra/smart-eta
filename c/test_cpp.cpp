#include "smart_eta.h"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <thread>

#define ASSERT(cond, msg)                                                              \
    do {                                                                               \
        if (!(cond)) {                                                                 \
            std::cerr << "FAIL: " << (msg) << " (" << __FILE__ << ":" << __LINE__ << ")\n"; \
            return 1;                                                                  \
        }                                                                              \
    } while (0)

int main() {
    using namespace smart_eta;

    // 1. Steady 100s parity check against spec/test_vectors.json
    {
        Options opts;
        opts.start_time = 0.0;
        auto maybe = Estimator::try_create(1000.0, opts);
        ASSERT(maybe.has_value(), "try_create steady");
        Estimator est = *maybe;
        ASSERT(!est.update_at(0.0, 0.0).has_value(), "t=0 null");
        ASSERT(est.format_eta() == "--:--", "t=0 fmt");

        auto eta1 = est.update_at(10.0, 1.0);
        ASSERT(eta1.has_value() && std::fabs(*eta1 - 98.850562296) < 1e-6, "t=1 parity");
        ASSERT(est.format_eta() == "1m 39s", "t=1 fmt");

        auto eta20 = est.update_at(200.0, 20.0);
        ASSERT(eta20.has_value() && std::fabs(*eta20 - 79.912001067) < 1e-6, "t=20 parity");
        ASSERT(est.format_eta() == "1m 20s", "t=20 fmt");

        auto snap = est.snapshot();
        ASSERT(snap.completed == 200.0 && snap.remaining == 800.0, "snapshot values");
        ASSERT(snap.eta_formatted == "1m 20s", "snapshot fmt");
        ASSERT(est.eta_duration().has_value() && est.eta_duration()->count() > 79.0, "eta_duration");
    }

    // 2. Monotonic steady_clock update() & advance() with positive start_time
    {
        Options opts;
        opts.start_time = 100.0;
        auto maybe = Estimator::try_create(1000.0, opts);
        ASSERT(maybe.has_value(), "try_create monotonic");
        Estimator est = *maybe;
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
        auto eta1 = est.update(100.0);
        ASSERT(eta1.has_value() && *eta1 > 0.0, "monotonic update with start_time");
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
        auto eta2 = est.advance(100.0);
        ASSERT(eta2.has_value() && *eta2 > 0.0 && est.completed() == 200.0, "monotonic advance");
    }

    // 3. Non-throwing try_create / try_reset (Unreal / -fno-exceptions compatible)
    {
        ASSERT(!Estimator::try_create(-1.0).has_value(), "try_create rejects negative");
        auto maybe = Estimator::try_create(100.0, Options{0.0, 0.5, 0.0});
        ASSERT(maybe.has_value(), "try_create valid");
        maybe->update_at(50.0, 1.0);
        ASSERT(maybe->try_reset(-5.0) == SMART_ETA_ERR_INVALID_TOTAL && maybe->completed() == 50.0, "atomic try_reset");
        ASSERT(maybe->try_reset(200.0, 0.0) == SMART_ETA_OK && maybe->total() == 200.0 && maybe->smoothness() == 0.5, "try_reset ok");
    }

#if defined(__cpp_exceptions) || defined(__EXCEPTIONS) || defined(_CPPUNWIND)
    // 4. Exception validation & atomic reset
    {
        bool threw = false;
        try {
            Estimator bad(-1.0);
            (void)bad;
        } catch (const std::invalid_argument &) {
            threw = true;
        }
        ASSERT(threw, "negative total throws");

        Estimator est(100.0, Options{0.0, 0.5, 0.0});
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

    // 5. Formatting helpers (including long custom unit)
    {
        ASSERT(format_eta(std::nullopt) == "--:--", "nullopt eta");
        ASSERT(format_eta(90000.0) == "1d 01h", "90000 eta");
        ASSERT(format_speed(std::nullopt) == "-- B/s", "nullopt speed");
        ASSERT(format_speed(1024.0 * 1024.0 * 42.5) == "42.5 MB/s", "MB/s");
        std::string long_unit(80, 'x');
        std::string formatted = format_speed(12.34, long_unit.c_str());
        ASSERT(formatted == ("12.3 " + long_unit + "/s"), "no truncation on long unit");
    }

    // 6. MultiFactorEstimator parity & lifecycle (works under -fno-exceptions)
    {
        ASSERT(!MultiFactorEstimator::try_create(std::vector<double>{}).has_value(), "mf empty rejected");
        MultiFactorOptions opts;
        opts.smoothness = 0.0;
        opts.start_time = 0.0;
        auto maybe = MultiFactorEstimator::try_create({1000.0, 5000.0}, opts);
        ASSERT(maybe.has_value(), "mf try_create");
        MultiFactorEstimator mf = *maybe;

        auto e1 = mf.update_at({100.0, 0.0}, 2.0);
        ASSERT(e1.has_value() && std::fabs(*e1 - 38.0) < 1e-6, "mf step 1");
        ASSERT(mf.format_eta() == "38s", "mf step 1 fmt");
        auto e2 = mf.update_at({350.0, 0.0}, 7.0);
        ASSERT(e2.has_value() && std::fabs(*e2 - 33.0) < 1e-6, "mf step 2");
        auto e3 = mf.update_at({700.0, 1.0}, 14.0);
        ASSERT(e3.has_value() && std::fabs(*e3 - 25.99464859) < 1e-6, "mf step 3");
        auto e4 = mf.update_at({750.0, 800.0}, 21.0);
        ASSERT(e4.has_value() && std::fabs(*e4 - 30.394029164) < 1e-6, "mf step 4");
        ASSERT(mf.format_eta() == "30s", "mf step 4 fmt");

        auto pred = mf.predict_at(23.0);
        ASSERT(pred.has_value() && std::fabs(*pred - (*e4 - 2.0)) < 1e-6, "mf predict");
        mf.pause_at(24.0);
        ASSERT(mf.is_paused(), "mf paused");
        mf.resume_at(34.0);
        ASSERT(!mf.is_paused(), "mf resumed");
        ASSERT(mf.weights().size() == 2 && mf.dimensions() == 2, "mf weights");
        ASSERT(mf.try_set_totals({2000.0, 10000.0}) == SMART_ETA_OK, "mf set_totals");
    }

    // 7. StageEstimator parity & lifecycle (works under -fno-exceptions)
    {
        ASSERT(!StageEstimator::try_create(std::vector<double>{}).has_value(), "stage empty rejected");
        StageOptions opts;
        opts.priors_are_seconds = false;
        opts.smoothness = 0.2;
        auto maybe = StageEstimator::try_create({1.0, 1.0, 1.0, 1.0}, opts);
        ASSERT(maybe.has_value(), "stage try_create");
        StageEstimator st = *maybe;

        ASSERT(st.try_start_stage_at(0, 50.0, 0.0) == SMART_ETA_OK, "stage start 0");
        auto s1 = st.update_at(25.0, 12.5);
        ASSERT(s1.has_value() && std::fabs(*s1 - 87.437682156) < 1e-6, "stage 0 mid");
        ASSERT(st.format_eta() == "1m 27s", "stage 0 mid fmt");
        auto s2 = st.update_at(50.0, 25.0);
        ASSERT(s2.has_value() && std::fabs(*s2 - 74.999787661) < 1e-6, "stage 0 end");

        ASSERT(st.try_start_stage_at(1, 50.0, 25.0) == SMART_ETA_OK, "stage start 1");
        auto s3 = st.update_at(25.0, 30.0);
        ASSERT(s3.has_value() && std::fabs(*s3 - 40.386061035) < 1e-6, "stage 1 mid");
        ASSERT(st.format_eta() == "40s", "stage 1 mid fmt");
        ASSERT(st.stage_duration(0).has_value() && std::fabs(*st.stage_duration(0) - 25.0) < 1e-6, "stage 0 dur");
        ASSERT(st.stage_count() == 4 && st.stage_index() == 1, "stage meta");
        ASSERT(st.predict_at(31.0).has_value(), "stage predict");
        st.pause_at(32.0);
        ASSERT(st.is_paused(), "stage paused");
        st.resume_at(42.0);
        ASSERT(!st.is_paused(), "stage resumed");
    }

#if defined(__cpp_exceptions) || defined(__EXCEPTIONS) || defined(_CPPUNWIND)
    // 8. MultiFactorEstimator & StageEstimator exception checks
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
