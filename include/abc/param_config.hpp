#pragma once
#include <Eigen/Core>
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
  // full parameter vector; inferred parameters are placeholders
  Eigen::VectorXd parameter_template;
  // R inferred indices into parameter_template
  std::vector<int> inferred_indices;
  // size R
  std::vector<UniformPrior> prior;

  void sample_random(std::mt19937_64 &gen,
                     Eigen::VectorXd &inferred_parameters) const {
    for (int k = 0; k < inferred_indices.size(); ++k)
      inferred_parameters[k] = prior[k].sample(gen);
  }

  void fill_full(const Eigen::VectorXd &inferred_parameters,
                 Eigen::VectorXd &full_parameters) const {
    full_parameters = parameter_template;
    for (int k = 0; k < inferred_indices.size(); ++k)
      full_parameters[inferred_indices[k]] = inferred_parameters[k];
  }

  bool in_support(const Eigen::VectorXd &inferred_parameters) const {
    for (int k = 0; k < inferred_indices.size(); ++k) {
      if (!prior[k].contains(inferred_parameters[k]))
        return false;
    }
    return true;
  }

  double log_prior(const Eigen::VectorXd &inferred_parameters) const {
    double lp = 0.0;
    for (int k = 0; k < inferred_indices.size(); ++k)
      lp += prior[k].log_pdf(inferred_parameters[k]);
    return lp;
  }
};

struct Particle {
  Eigen::VectorXd inferred_parameters; // size R, in inferred_indices order
  double weight = 0.0;
};

} // namespace abc
