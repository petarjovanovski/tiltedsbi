#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace util {

// SplitMix64 finalizer, used to derive independent seeds.
inline std::uint64_t splitmix64(std::uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

inline double quantile(std::vector<double> values, double p) {
  if (values.empty()) {
    return 0.0;
  }
  std::sort(values.begin(), values.end());
  const double idx = p * static_cast<double>(values.size() - 1);
  const size_t lo = static_cast<size_t>(idx);
  const double frac = idx - static_cast<double>(lo);
  if (lo + 1 >= values.size()) {
    return values.back();
  }
  return values[lo] * (1.0 - frac) + values[lo + 1] * frac;
}

inline int compute_n_intervals(double total_time, double observation_interval) {
  if (!(total_time >= 0.0)) {
    throw std::runtime_error("total_time must be >= 0");
  }
  if (!(observation_interval > 0.0)) {
    throw std::runtime_error("observation_interval must be > 0");
  }

  const double x = total_time / observation_interval;
  const int n = (int)std::llround(x);
  if (std::fabs(x - (double)n) > 1e-9) {
    throw std::runtime_error("total_time must be an integer multiple of "
                             "observation_interval (or change rounding rule)");
  }
  return n;
}

} // namespace util
