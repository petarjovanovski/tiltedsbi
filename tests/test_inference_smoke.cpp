// Exercise full forward and tilted rounds, bank sizes, and deterministic threading.
#include "abc/bank_abc_smc.hpp"

#include <cassert>
#include <cmath>
#include <random>

namespace {
abc::BankABCSMCResult run(bool tilted, int bank_size, int threads) {
  abc::ParamConfig prior;
  prior.theta_fixed = {0.0};
  prior.random_idx = {0};
  prior.prior = {{-2.0, 2.0}};

  abc::CalibrationData calibration;
  calibration.summary_dim = 1;
  calibration.mu_ref = {0.0};
  calibration.z_obs = {0.0};
  calibration.chol = abc::identity_matrix(1);
  calibration.R = abc::identity_matrix(1);
  calibration.R_inv = abc::identity_matrix(1);
  calibration.guide_R = abc::identity_matrix(1);
  calibration.guide_R_inv = abc::identity_matrix(1);

  abc::BankABCSMCConfig inference;
  inference.n_particles = 24;
  inference.n_rounds = 3;
  inference.bank_size = bank_size;
  inference.n_threads = threads;
  inference.eval_batch_size = 24;
  inference.obs_dim = 1;
  inference.data_length = 1;
  inference.seed = 17;
  inference.h0 = 2.0;
  inference.c_selected = 0.5;
  inference.cap_factor = 100;
  inference.parameter_guidance = tilted;
  inference.threshold_rule = tilted ? abc::BankThresholdRule::RhoWeightedAcceptedMean
                                    : abc::BankThresholdRule::DistanceMedian;
  auto simulate = [](const std::vector<double> &theta, std::uint64_t seed) {
    std::mt19937_64 random(seed);
    std::normal_distribution<double> noise(0.0, 0.5);
    return std::vector<double>{theta[0] + noise(random)};
  };
  auto summarize = [](abc::Tensor3f paths) {
    abc::Matrix result(paths.n, 1);
    for (std::size_t i = 0; i < paths.n; ++i) result(i, 0) = paths.data[i];
    return result;
  };
  return abc::guided_abc_smc(prior, calibration, inference, simulate, summarize);
}
} // namespace

int main() {
  for (bool tilted : {false, true}) {
    for (int bank_size : {1, 5}) {
      const auto serial = run(tilted, bank_size, 1);
      const auto parallel = run(tilted, bank_size, 2);
      assert(serial.rounds.size() == 3);
      assert(parallel.rounds.size() == serial.rounds.size());
      for (std::size_t r = 0; r < serial.rounds.size(); ++r) {
        const auto &a = serial.rounds[r];
        const auto &b = parallel.rounds[r];
        assert(a.summary.cumulative_paths == b.summary.cumulative_paths);
        assert(a.summary.posterior_mean == b.summary.posterior_mean);
        assert(a.particles.size() == 24);
        double weight_sum = 0.0;
        for (std::size_t i = 0; i < a.particles.size(); ++i) {
          assert(a.particles[i].theta == b.particles[i].theta);
          assert(a.particles[i].weight == b.particles[i].weight);
          assert(a.particles[i].theta[0] >= -2.0 && a.particles[i].theta[0] <= 2.0);
          assert(std::isfinite(a.particles[i].weight) && a.particles[i].weight >= 0.0);
          weight_sum += a.particles[i].weight;
        }
        assert(std::abs(weight_sum - 1.0) < 1e-12);
      }
    }
  }
}
