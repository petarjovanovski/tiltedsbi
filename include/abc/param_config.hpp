#pragma once
#include <cmath>
#include <limits>
#include <random>
#include <vector>

namespace abc {

struct UniformPrior {
  double lo = 0.0;
  double hi = 1.0;
  double sample(std::mt19937_64 &gen) const {
    std::uniform_real_distribution<double> dist(lo, hi);
    return dist(gen);
  }
  bool contains(double x) const { return (x >= lo) && (x <= hi); }
  double log_pdf(double x) const {
    if (!(hi > lo) || !contains(x)) {
      return -std::numeric_limits<double>::infinity();
    }
    return -std::log(hi - lo);
  }
};

struct ParamConfig {
  std::vector<double> theta_fixed; // size P
  std::vector<int> random_idx;     // size R
  std::vector<UniformPrior> prior; // size R

  void sample_random(std::mt19937_64 &gen,
                     std::vector<double> &theta_random) const {
    for (int k = 0; k < random_idx.size(); ++k)
      theta_random[k] = prior[k].sample(gen);
  }

  void fill_full(const std::vector<double> &theta_random,
                 std::vector<double> &theta_full) const {
    theta_full = theta_fixed;
    for (int k = 0; k < random_idx.size(); ++k)
      theta_full[random_idx[k]] = theta_random[k];
  }

  bool in_support(const std::vector<double> &theta_random) const {
    for (int k = 0; k < random_idx.size(); ++k) {
      if (!prior[k].contains(theta_random[k]))
        return false;
    }
    return true;
  }

  double log_prior(const std::vector<double> &theta_random) const {
    double lp = 0.0;
    for (int k = 0; k < random_idx.size(); ++k)
      lp += prior[k].log_pdf(theta_random[k]);
    return lp;
  }
};

struct Particle {
  std::vector<double> theta;
  double weight = 0.0;
};

} // namespace abc