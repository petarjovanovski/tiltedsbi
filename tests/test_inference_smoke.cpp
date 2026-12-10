// Exercise full forward and tilted rounds, bank sizes, and deterministic
// threading.
#include "abc/abc_smc.hpp"
#include "abc/inference_output.hpp"
#include <atomic>
#include <fstream>

#include <cassert>
#include <cmath>
#include <random>

namespace {
abc::InferenceResult run(bool tilted, int bank_size, int threads) {
  abc::ParamConfig prior;
  prior.parameter_template.resize(1);
  prior.parameter_template << 0.0;
  prior.inferred_indices = {0};
  prior.prior = {{-2.0, 2.0}};

  abc::CalibrationData calibration;
  calibration.summary_dim = 1;
  calibration.mu_ref = Eigen::VectorXd::Zero(1);
  calibration.z_obs = Eigen::VectorXd::Zero(1);
  calibration.chol = Eigen::MatrixXd::Identity(1, 1);
  calibration.R = Eigen::MatrixXd::Identity(1, 1);
  calibration.R_inv = Eigen::MatrixXd::Identity(1, 1);
  calibration.guide_R = Eigen::MatrixXd::Identity(1, 1);

  abc::ABCSMCConfig inference;
  inference.number_of_particles = 24;
  inference.maximum_rounds = 3;
  inference.simulations_per_parameter = bank_size;
  inference.number_of_threads = threads;
  inference.observation_dimension = 1;
  inference.number_of_timepoints = 1;
  inference.seed = 17;
  inference.initial_threshold = 2.0;
  inference.tau_squared = 0.5;
  inference.max_attempts_per_particle = 100;
  std::atomic<std::uint64_t> simulator_calls{0};
  auto simulate = [&](const Eigen::VectorXd &theta, std::uint64_t seed) {
    ++simulator_calls;
    std::mt19937_64 random(seed);
    std::normal_distribution<double> noise(0.0, 0.5);
    return std::vector<double>{theta[0] + noise(random)};
  };
  auto summarize = [](abc::TrajectoryBatch paths) {
    Eigen::MatrixXd result(paths.n, 1);
    for (std::size_t i = 0; i < paths.n; ++i)
      result(i, 0) = paths.data[i];
    return result;
  };
  auto result = tilted
                    ? abc::tilted_abc_smc(prior, calibration, inference,
                                          simulate, summarize)
                    : (inference.parameter_guidance
                           ? abc::tilted_abc_smc(prior, calibration, inference,
                                                 simulate, summarize)
                           : abc::forward_abc_smc(prior, calibration, inference,
                                                  simulate, summarize));
  assert(result.rounds.back().summary.cumulative_simulations ==
         simulator_calls);
  return result;
}
} // namespace

int main() {
  for (bool tilted : {false, true}) {
    for (int bank_size : {1, 5}) {
      const auto serial = run(tilted, bank_size, 1);
      for (int threads : {1, 2, 5}) {
        const auto parallel = run(tilted, bank_size, threads);
        const auto repeated = run(tilted, bank_size, threads);
        assert(parallel.rounds.size() == 3);
        std::uint64_t total = 0;
        for (std::size_t r = 0; r < parallel.rounds.size(); ++r) {
          const auto &a = parallel.rounds[r];
          const auto &b = repeated.rounds[r];
          assert(a.summary.cumulative_simulations ==
                 b.summary.cumulative_simulations);
          assert(a.summary.posterior_mean == b.summary.posterior_mean);
          assert(a.particles.size() == 24);
          assert(a.summary.round_simulations >= 24 * bank_size);
          total += a.summary.round_simulations;
          assert(a.summary.cumulative_simulations == total);
          assert(a.summary.round_simulations <=
                 a.summary.number_of_proposals * bank_size);
          assert(a.summary.acceptance_rate ==
                 24. / a.summary.number_of_proposals);
          assert(a.summary.parameter_guidance_active == (tilted && r > 0));
          double weight_sum = 0.0;
          for (std::size_t i = 0; i < a.particles.size(); ++i) {
            assert(a.particles[i].inferred_parameters ==
                   b.particles[i].inferred_parameters);
            assert(a.particles[i].weight == b.particles[i].weight);
            assert(a.particles[i].inferred_parameters[0] >= -2.0 &&
                   a.particles[i].inferred_parameters[0] <= 2.0);
            assert(std::isfinite(a.particles[i].weight) &&
                   a.particles[i].weight >= 0.0);
            weight_sum += a.particles[i].weight;
          }
          assert(std::abs(weight_sum - 1.0) < 1e-12);
        }
      }
    }
  }
  // Constant free energy makes the guided proposal equal the forward proposal.
  abc::ParamConfig prior;
  prior.parameter_template = Eigen::VectorXd::Zero(1);
  prior.inferred_indices = {0};
  prior.prior = {{-2., 2.}};
  abc::ABCSMCConfig settings;
  settings.number_of_particles = 37;
  settings.maximum_rounds = 3;
  settings.number_of_threads = 3;
  settings.initial_threshold = 1.5;
  settings.tau_squared = 1.;
  settings.minimum_acceptance_rate = 0.;
  auto evaluator = [](const Eigen::VectorXd &theta, std::mt19937_64 &,
                      double threshold) {
    auto stats =
        abc::evaluate_squared_distances({theta[0] * theta[0]}, threshold, 0.);
    stats.free_energy = 0.;
    return stats;
  };
  const auto forward = abc::detail::run_abc_smc(prior, settings, evaluator);
  settings.parameter_guidance = true;
  const auto tilted = abc::detail::run_abc_smc(prior, settings, evaluator);
  for (std::size_t round = 0; round < forward.rounds.size(); ++round) {
    assert(std::abs(forward.rounds[round].summary.threshold -
                    tilted.rounds[round].summary.threshold) < 1e-12);
    for (std::size_t i = 0; i < forward.rounds[round].particles.size(); ++i) {
      const auto &a = forward.rounds[round].particles[i];
      const auto &b = tilted.rounds[round].particles[i];
      assert((a.inferred_parameters - b.inferred_parameters).norm() < 1e-12);
      assert(std::abs(a.weight - b.weight) < 1e-12);
    }
  }
  // Compare the Monte Carlo posterior to the known Gaussian ABC likelihood.
  for (bool use_tilt : {false, true}) {
    for (int simulations_per_parameter : {1, 5}) {
      auto benchmark_settings = settings;
      benchmark_settings.number_of_particles = 1500;
      benchmark_settings.maximum_rounds = 2;
      benchmark_settings.simulations_per_parameter = simulations_per_parameter;
      benchmark_settings.parameter_guidance = use_tilt;
      benchmark_settings.threshold_rule =
          use_tilt ? abc::ThresholdRule::TiltWeightedAcceptedDistance
                   : abc::ThresholdRule::MeanAcceptedDistance;
      benchmark_settings.initial_threshold = 1.;
      benchmark_settings.seed = 123;
      auto gaussian_evaluator = [&](const Eigen::VectorXd &theta,
                                    std::mt19937_64 &generator,
                                    double threshold) {
        std::normal_distribution<double> noise(0., 0.5);
        std::vector<double> squared_distances;
        for (int i = 0; i < simulations_per_parameter; ++i) {
          const double summary = theta[0] + noise(generator);
          squared_distances.push_back(summary * summary);
        }
        return abc::evaluate_squared_distances(squared_distances, threshold,
                                               1.);
      };
      const auto benchmark = abc::detail::run_abc_smc(prior, benchmark_settings,
                                                      gaussian_evaluator);
      const auto &last = benchmark.rounds.back().summary;
      // Integrate the exact likelihood Phi((epsilon-theta)/0.5)
      // - Phi((-epsilon-theta)/0.5) over the uniform prior [-2,2].
      const auto cdf = [](double x) {
        return 0.5 * (1. + std::erf(x / std::sqrt(2.)));
      };
      double mass = 0., second_moment = 0.;
      for (int i = 0; i < 20000; ++i) {
        const double theta = -2. + (i + 0.5) * 4. / 20000;
        const double likelihood = cdf((last.threshold - theta) / 0.5) -
                                  cdf((-last.threshold - theta) / 0.5);
        mass += likelihood;
        second_moment += theta * theta * likelihood;
      }
      assert(std::abs(last.posterior_mean[0]) < 0.08);
      assert(std::abs(last.posterior_sd[0] * last.posterior_sd[0] -
                      second_moment / mass) < 0.08);
    }
  }
  // Both public interfaces use identical settings, results, and numerical
  // logic.
  abc::CalibrationData calibration;
  calibration.mu_ref = Eigen::VectorXd::Zero(1);
  calibration.chol = Eigen::MatrixXd::Identity(1, 1);
  calibration.z_obs = Eigen::VectorXd::Zero(1);
  auto matching_settings = settings;
  matching_settings.number_of_particles = 32;
  matching_settings.maximum_rounds = 2;
  matching_settings.number_of_threads = 1;
  matching_settings.simulations_per_parameter = 3;
  matching_settings.observation_dimension = 1;
  matching_settings.number_of_timepoints = 1;
  auto simulate_vector = [](const Eigen::VectorXd &theta, std::uint64_t) {
    return std::vector<double>{std::round(theta[0] * 16.) / 16.};
  };
  auto simulate_pointer = [](const double *theta, std::uint64_t) {
    return std::vector<double>{std::round(theta[0] * 16.) / 16.};
  };
  auto summary_one = [](const std::vector<double> &path) { return path; };
  auto summary_rows = [](abc::TrajectoryBatch paths) {
    Eigen::MatrixXd summaries(paths.n, 1);
    for (std::size_t i = 0; i < paths.n; ++i)
      summaries(i, 0) = paths.data[i];
    return summaries;
  };
  auto distance = [](const std::vector<double> &x,
                     const std::vector<double> &y) {
    return std::abs(x[0] - y[0]);
  };
  for (bool tilted_mode : {false, true}) {
    const auto a =
        tilted_mode
            ? abc::tilted_abc_smc(prior, calibration, matching_settings,
                                  simulate_vector, summary_rows)
            : abc::forward_abc_smc(prior, calibration, matching_settings,
                                   simulate_vector, summary_rows);
    const auto b =
        tilted_mode ? abc::tilted_abc_smc(prior, std::vector<double>{0.},
                                          matching_settings, simulate_pointer,
                                          summary_one, distance)
                    : abc::forward_abc_smc(prior, std::vector<double>{0.},
                                           matching_settings, simulate_pointer,
                                           summary_one, distance);
    assert(a.rounds.size() == 2 && b.rounds.size() == 2);
    for (std::size_t round = 0; round < a.rounds.size(); ++round) {
      assert(a.rounds[round].summary.round_simulations ==
             b.rounds[round].summary.round_simulations);
      assert(a.rounds[round].summary.threshold ==
             b.rounds[round].summary.threshold);
      for (std::size_t i = 0; i < a.rounds[round].particles.size(); ++i) {
        assert(a.rounds[round].particles[i].inferred_parameters ==
               b.rounds[round].particles[i].inferred_parameters);
        assert(a.rounds[round].particles[i].weight ==
               b.rounds[round].particles[i].weight);
      }
    }
  }
  // Failed rounds report actual work and do not emit partially filled
  // populations.
  settings.number_of_particles = 7;
  settings.maximum_rounds = 1;
  settings.max_attempts_per_particle = 2;
  settings.simulations_per_parameter = 3;
  std::atomic<int> rejected_simulations{0};
  auto reject = [&](const Eigen::VectorXd &, std::mt19937_64 &,
                    double threshold) {
    rejected_simulations += 3;
    return abc::evaluate_squared_distances({100., 100., 100.}, threshold, 1.);
  };
  const auto incomplete = abc::detail::run_abc_smc(prior, settings, reject);
  assert(incomplete.rounds.empty() && incomplete.stop_reason == "proposal_cap");
  assert(incomplete.incomplete_round_proposals == 14);
  assert(incomplete.incomplete_round_accepted == 0);
  assert(incomplete.incomplete_round_simulations == 42 &&
         rejected_simulations == 42);

  // Existing plotting columns are retained despite the cleaner C++ field names.
  const auto output =
      std::filesystem::temp_directory_path() / "casr_shared_engine_output_test";
  abc::write_round_files(output, forward.rounds.front(), {"theta"}, 1);
  abc::write_round_summary_csv(output / "round_summary.csv", forward,
                               {"theta"});
  std::ifstream particles_csv(output / "round_00/particles.csv");
  std::string header;
  std::getline(particles_csv, header);
  assert(header == "theta,weight,rb_score,distance2,ess,r_p,free_energy,max_"
                   "rho,rho_accepted_distance2");
  std::ifstream summary_csv(output / "round_summary.csv");
  std::getline(summary_csv, header);
  assert(header.find(
             "number_of_proposals,round_simulations,cumulative_simulations") !=
         std::string::npos);
  assert(header.find("post_mean_theta,post_sd_theta") != std::string::npos);
  assert(header.find("median_normalized_ess") == std::string::npos);
  assert(header.find("median_free_energy") == std::string::npos);
  std::string data_row;
  std::getline(summary_csv, data_row);
  assert(std::count(header.begin(), header.end(), ',') ==
         std::count(data_row.begin(), data_row.end(), ','));
  std::ifstream summary_json(output / "round_00/summary.json");
  const std::string json_text(std::istreambuf_iterator<char>{summary_json}, {});
  assert(json_text.find("median_normalized_ess") == std::string::npos);
  assert(json_text.find("median_free_energy") == std::string::npos);
  assert(json_text.find(",\n}") == std::string::npos);

  std::filesystem::remove_all(output);
}
