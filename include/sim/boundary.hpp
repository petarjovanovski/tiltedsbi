#pragma once

#include <algorithm>
#include <cmath>

namespace sim {

// project to [0, +inf).
struct ProjectNonnegative {
  static constexpr bool absorbing_at_zero = false;
  static constexpr bool absorb_at_transformed_boundary = false;

  static inline double apply(double x) { return std::max(0.0, x); }
  static inline bool reached_transformed_boundary(double, double) {
    return false;
  }
};

// Absorb at 0 for half-line models.
struct AbsorbAtZero {
  static constexpr bool absorbing_at_zero = true;
  static constexpr bool absorb_at_transformed_boundary = true;

  static inline double apply(double x) { return (x <= 0.0) ? 0.0 : x; }
  static inline bool reached_transformed_boundary(double z,
                                                  double transformed_boundary) {
    return !(z > transformed_boundary);
  }
};

// Fast reflection on [0,1] with rare fmod fallback for large overshoots.
struct ReflectUnitInterval {
  static constexpr bool absorbing_at_zero = false;
  static constexpr bool absorb_at_transformed_boundary = false;

  static inline double reflect(double x) {
    if (x < 0.0) {
      x = -x;
    }
    if (x > 1.0) {
      x = 2.0 - x;
    }

    if (x < 0.0 || x > 1.0) {
      x = std::fmod(x, 2.0);
      if (x < 0.0) {
        x += 2.0;
      }
      if (x > 1.0) {
        x = 2.0 - x;
      }
    }
    return x;
  }

  static inline double apply(double x) { return reflect(x); }
  static inline bool reached_transformed_boundary(double, double) {
    return false;
  }
};

} // namespace sim
