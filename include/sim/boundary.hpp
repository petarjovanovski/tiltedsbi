#pragma once

#include <algorithm>
#include <cmath>

namespace sim {

// project to [0, +inf).
struct Project0 {
  static constexpr bool kAbsorbing = false;
  static constexpr bool kKillOnZMin = false;

  static inline double apply_x(double x) { return std::max(0.0, x); }
  static inline bool hit_z(double, double) { return false; }
};

// Absorb at 0 for half-line models.
struct Absorb0 {
  static constexpr bool kAbsorbing = true;
  static constexpr bool kKillOnZMin = true;

  static inline double apply_x(double x) { return (x <= 0.0) ? 0.0 : x; }
  static inline bool hit_z(double z, double z_min) { return !(z > z_min); }
};

// Fast reflection on [0,1] with rare fmod fallback for large overshoots.
struct Reflect01Fast {
  static constexpr bool kAbsorbing = false;
  static constexpr bool kKillOnZMin = false;

  static inline double reflect01(double x) {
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

  static inline double apply_x(double x) { return reflect01(x); }
  static inline bool hit_z(double, double) { return false; }
};

} // namespace sim
