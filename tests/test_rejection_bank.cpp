#include "abc/bank_abc_smc.hpp"

#include <cassert>
#include <cmath>
#include <limits>
#include <vector>

namespace {

bool close(double x, double y) {
  return std::abs(x - y) < 1e-12;
}

} // namespace

int main() {
  {
    const auto evaluation =
        abc::evaluate_rejection_bank({0.1, 1.0, 2.0, 3.0}, 0.5);
    assert(evaluation.n_pass == 1);
    assert(close(evaluation.likelihood_score, 0.25));
    assert(close(evaluation.representative_distance, 0.1));
  }

  {
    const auto evaluation =
        abc::evaluate_rejection_bank({0.1, 0.3, 1.0, 2.0}, 0.5);
    assert(evaluation.n_pass == 2);
    assert(close(evaluation.likelihood_score, 0.5));
    assert(close(evaluation.representative_distance, 0.2));
  }

  {
    const auto evaluation = abc::evaluate_rejection_bank(
        {0.3, 0.4, std::numeric_limits<double>::quiet_NaN(),
         std::numeric_limits<double>::infinity()},
        0.25);
    assert(evaluation.n_pass == 0);
    assert(close(evaluation.likelihood_score, 0.0));
    assert(close(evaluation.representative_distance, 0.35));
  }

  {
    const double weight = abc::forward_bank_importance_weight(
        0.25, std::log(0.5), 0.5);
    assert(close(weight, 0.25));
    assert(close(abc::forward_bank_importance_weight(0.0, 0.0, 1.0), 0.0));
  }

  {
    abc::ParamConfig config;
    config.random_idx = {0};
    config.prior = {abc::UniformPrior{0.0, 10.0}};
    const std::vector<abc::UniformPrior> box = {
        abc::UniformPrior{4.0, 6.0}};
    const double outside_q = std::exp(
        abc::initial_proposal_log_q({2.0}, config, box, 0.1));
    const double inside_q = std::exp(
        abc::initial_proposal_log_q({5.0}, config, box, 0.1));
    assert(close(outside_q, 0.01));
    assert(close(inside_q, 0.46));
  }

  return 0;
}
