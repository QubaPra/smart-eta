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

    std::cout << "All C++17 tests passed!\n";
    return 0;
}
