#pragma once
#include <cmath>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <vector>

namespace sim {

struct OnlineNoise {
  int dim = 0;
  std::mt19937_64 gen;
  std::normal_distribution<double> norm{0.0, 1.0};
  double s_full = 0.0;
  double s_half = 0.0;
  bool h_is_set = false;

  OnlineNoise(int dim_, uint64_t seed) : dim(dim_), gen(seed) {
    if (dim <= 0)
      throw std::runtime_error("OnlineNoise: dim must be > 0");
  }

  inline void set_h(double h) {
    if (!(h > 0.0))
      throw std::runtime_error("OnlineNoise: h must be > 0");
    s_full = std::sqrt(h);
    s_half = std::sqrt(0.5 * h);
    h_is_set = true;
  }

  inline void next_full(double *dW) {
    if (!h_is_set)
      throw std::runtime_error("OnlineNoise: call set_h(h) before next_full");
    for (int j = 0; j < dim; ++j)
      dW[j] = s_full * norm(gen);
  }

  inline void next_halves(double *inc) {
    if (!h_is_set)
      throw std::runtime_error("OnlineNoise: call set_h(h) before next_halves");
    for (int j = 0; j < 2 * dim; ++j)
      inc[j] = s_half * norm(gen);
  }
};

inline std::vector<double> generate_base_half_increments(int dim, int n_half,
                                                         double dt_half,
                                                         uint64_t seed) {
  if (dim <= 0)
    throw std::runtime_error("generate_base_half_increments: dim must be > 0");
  if (n_half <= 0)
    throw std::runtime_error(
        "generate_base_half_increments: n_half must be > 0");
  if (!(dt_half > 0.0))
    throw std::runtime_error(
        "generate_base_half_increments: dt_half must be > 0");

  std::mt19937_64 gen(seed);
  std::normal_distribution<double> norm(0.0, 1.0);
  const double s = std::sqrt(dt_half);

  std::vector<double> base((size_t)n_half * (size_t)dim);
  for (int k = 0; k < n_half; ++k) {
    const size_t off = (size_t)k * (size_t)dim;
    for (int j = 0; j < dim; ++j)
      base[off + (size_t)j] = s * norm(gen);
  }
  return base;
}

struct FixedNoise {
  int dim = 0;
  int n_half = 0;
  std::vector<double> base;
  int block_half = 1;
  int cursor = 0;

  FixedNoise(int dim_, std::vector<double> base_half_increments)
      : dim(dim_), base(std::move(base_half_increments)) {
    if (dim <= 0)
      throw std::runtime_error("FixedNoise: dim must be > 0");
    if (base.empty())
      throw std::runtime_error("FixedNoise: base increments empty");
    if (base.size() % (size_t)dim != 0)
      throw std::runtime_error("FixedNoise: base.size() not divisible by dim");
    n_half = (int)(base.size() / (size_t)dim);
    if (n_half <= 0)
      throw std::runtime_error("FixedNoise: n_half must be > 0");
  }

  void reset() { cursor = 0; }

  inline void set_h(double) {}

  void set_block_half(int block) {
    if (block <= 0)
      throw std::runtime_error("FixedNoise: block_half must be > 0");
    if (block > n_half / 2)
      throw std::runtime_error(
          "FixedNoise: block_half too large for stored path");
    block_half = block;
    cursor = 0;
  }

  void next_halves(double *inc) { next_halves(inc, inc + dim); }

  void next_halves(double *a, double *b) {
    const int need = 2 * block_half;
    if (cursor + need > n_half)
      throw std::runtime_error("FixedNoise: path exhausted in next_halves");

    for (int j = 0; j < dim; ++j) {
      a[j] = 0.0;
      b[j] = 0.0;
    }
    for (int r = 0; r < block_half; ++r) {
      const size_t off = (size_t)(cursor + r) * (size_t)dim;
      for (int j = 0; j < dim; ++j)
        a[j] += base[off + (size_t)j];
    }
    for (int r = 0; r < block_half; ++r) {
      const size_t off = (size_t)(cursor + block_half + r) * (size_t)dim;
      for (int j = 0; j < dim; ++j)
        b[j] += base[off + (size_t)j];
    }
    cursor += need;
  }

  void next_full(double *dW) {
    const int len = 2 * block_half;
    if (cursor + len > n_half)
      throw std::runtime_error("FixedNoise: path exhausted in next_full");

    for (int j = 0; j < dim; ++j)
      dW[j] = 0.0;
    for (int r = 0; r < len; ++r) {
      const size_t off = (size_t)(cursor + r) * (size_t)dim;
      for (int j = 0; j < dim; ++j)
        dW[j] += base[off + (size_t)j];
    }
    cursor += len;
  }
};

} // namespace sim