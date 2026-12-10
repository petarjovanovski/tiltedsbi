#include "abc/abc_smc.hpp"

#include <atomic>
#include <cassert>
#include <cmath>
#include <limits>
#include <vector>

namespace {

bool close(double x, double y) { return std::abs(x - y) < 1e-12; }

} // namespace

int main() {
  {
    const auto evaluation = abc::evaluate_abc({0.1, 1.0, 2.0, 3.0}, 0.5);

    assert(close(evaluation.likelihood, 0.25));
    assert(close(evaluation.distance, 0.1));
  }

  {
    const auto evaluation = abc::evaluate_abc({0.1, 0.3, 1.0, 2.0}, 0.5);

    assert(close(evaluation.likelihood, 0.5));
    assert(close(evaluation.distance, 0.2));
  }

  {
    const auto evaluation =
        abc::evaluate_abc({0.3, 0.4, std::numeric_limits<double>::quiet_NaN(),
                           std::numeric_limits<double>::infinity()},
                          0.25);

    assert(close(evaluation.likelihood, 0.0));
    assert(close(evaluation.distance, 0.35));
  }

  {
    const double infinity = std::numeric_limits<double>::infinity();
    const auto evaluation = abc::evaluate_abc(
        {0.1, infinity, -infinity, std::numeric_limits<double>::quiet_NaN()},
        infinity);
    assert(close(evaluation.likelihood, 0.25));
    assert(close(evaluation.distance, 0.1));
  }
  // Initial infinite-threshold weights retain the fraction of valid
  // simulations.
  {
    abc::ParamConfig config;
    config.parameter_template = Eigen::VectorXd::Zero(1);
    config.inferred_indices = {0};
    config.prior = {{0., 1.}};
    int calls = 0;
    auto simulate = [&](const double *, std::uint64_t) {
      const int proposal = calls / 3;
      const int replicate = calls++ % 3;
      return std::vector<double>{
          replicate < proposal % 3 ? 0.1
                                   : std::numeric_limits<double>::quiet_NaN()};
    };
    auto summary = [](const std::vector<double> &path) { return path; };
    auto distance = [](const std::vector<double> &path,
                       const std::vector<double> &) { return path[0]; };
    abc::ABCSMCConfig inference_settings;
    inference_settings.maximum_rounds = 1;
    inference_settings.number_of_particles = 2;
    inference_settings.seed = 42;
    inference_settings.max_attempts_per_particle = 100;
    inference_settings.quantile = 0.5;
    inference_settings.minimum_acceptance_rate = 0.;
    inference_settings.simulations_per_parameter = 3;
    inference_settings.number_of_threads = 1;
    const auto result = abc::forward_abc_smc(config, {0.}, inference_settings,
                                             simulate, summary, distance);
    assert(calls == 9 && result.total_simulations == 9);
    assert(close(result.rounds[0].stats[0].likelihood, 1. / 3));
    assert(close(result.rounds[0].stats[1].likelihood, 2. / 3));
    assert(close(result.rounds[0].particles[0].weight, 1. / 3));
    assert(close(result.rounds[0].particles[1].weight, 2. / 3));
  }

  // One fixed quantile governs every completed forward round.
  abc::ParamConfig prior;
  prior.parameter_template = Eigen::VectorXd::Zero(1);
  prior.inferred_indices = {0};
  prior.prior = {{0., 10.}};
  int completed = 0;
  auto simulate = [](const double *theta, std::uint64_t) {
    return std::vector<double>{theta[0]};
  };
  auto summary = [](const std::vector<double> &path) { return path; };
  auto distance = [](const std::vector<double> &a,
                     const std::vector<double> &b) {
    return std::abs(a[0] - b[0]);
  };
  auto callback = [&](int round, const std::vector<abc::Particle> &particles,
                      const std::vector<double> &distances) {
    assert(round == completed++ && particles.size() == 20 &&
           distances.size() == 20);
  };
  abc::ABCSMCConfig inference_settings_2;
  inference_settings_2.maximum_rounds = 3;
  inference_settings_2.number_of_particles = 20;
  inference_settings_2.seed = 42;
  inference_settings_2.max_attempts_per_particle = 10000;
  inference_settings_2.quantile = 0.25;
  inference_settings_2.minimum_acceptance_rate = 0.;
  inference_settings_2.simulations_per_parameter = 3;
  inference_settings_2.number_of_threads = 1;
  inference_settings_2.round_callback = [&](const abc::RoundResult &round) {
    std::vector<double> distances;
    for (const auto &stats : round.stats)
      distances.push_back(std::sqrt(stats.mean_accepted_squared_distance));
    callback(round.summary.round, round.particles, distances);
  };
  const auto result = abc::forward_abc_smc(prior, {0.}, inference_settings_2,
                                           simulate, summary, distance);
  assert(result.quantile == 0.25 && completed == 3);
  assert(std::isinf(result.rounds.front().summary.threshold));
  for (std::size_t round = 1; round < result.rounds.size(); ++round) {
    std::vector<double> squared_distances;
    for (const auto &stats : result.rounds[round - 1].stats)
      squared_distances.push_back(stats.mean_accepted_squared_distance);
    assert(
        close(result.rounds[round].summary.threshold,
              std::sqrt(util::quantile(squared_distances, result.quantile))));
  }
  // A supplied threshold rejects prior draws in the initial round.
  for (int simulations_per_parameter : {1, 3}) {
    abc::ABCSMCConfig inference_settings_3;
    inference_settings_3.maximum_rounds = 1;
    inference_settings_3.number_of_particles = 20;
    inference_settings_3.seed = 42;
    inference_settings_3.max_attempts_per_particle = 10000;
    inference_settings_3.quantile = 0.5;
    inference_settings_3.minimum_acceptance_rate = 0.;
    inference_settings_3.simulations_per_parameter = simulations_per_parameter;
    inference_settings_3.number_of_threads = 1;
    inference_settings_3.initial_threshold = 2.;
    const auto finite = abc::forward_abc_smc(prior, {0.}, inference_settings_3,
                                             simulate, summary, distance);
    assert(finite.rounds.front().summary.threshold == 2.);
    double weight_sum = 0.;
    for (const auto &particle : finite.rounds.front().particles) {
      assert(particle.inferred_parameters[0] < 2.);
      weight_sum += particle.weight;
    }
    assert(close(weight_sum, 1.));
    assert(finite.total_simulations >= 20 * simulations_per_parameter);
  }
  // Uneven quotas, P=1/P=3, and requests for more workers than particles.
  for (int threads : {1, 3, 32}) {
    for (int simulations_per_parameter : {1, 3}) {
      std::atomic<int> simulator_calls{0};
      auto counted_simulate = [&](const double *theta, std::uint64_t seed) {
        ++simulator_calls;
        return std::vector<double>{theta[0] + (seed % 2 ? 0.0 : 1.0)};
      };
      const auto run = [&]() {
        abc::ABCSMCConfig inference_settings_4;
        inference_settings_4.maximum_rounds = 3;
        inference_settings_4.number_of_particles = 17;
        inference_settings_4.seed = 74;
        inference_settings_4.max_attempts_per_particle = 10000;
        inference_settings_4.quantile = 0.5;
        inference_settings_4.minimum_acceptance_rate = 0.;
        inference_settings_4.simulations_per_parameter =
            simulations_per_parameter;
        inference_settings_4.number_of_threads = threads;
        inference_settings_4.initial_threshold = 3.;
        return abc::forward_abc_smc(prior, {0.}, inference_settings_4,
                                    counted_simulate, summary, distance);
      };
      const auto parallel = run();
      assert(parallel.total_simulations == simulator_calls);
      simulator_calls = 0;
      const auto repeated = run();
      for (std::size_t r = 0; r < parallel.rounds.size(); ++r)
        assert(parallel.rounds[r].summary.round_simulations ==
               repeated.rounds[r].summary.round_simulations);
      assert(parallel.total_simulations == simulator_calls);
      int simulation_sum = 0;
      for (std::size_t round = 0; round < parallel.rounds.size(); ++round) {
        const auto &population = parallel.rounds[round].particles;
        assert(population.size() == 17);
        assert(parallel.rounds[round].stats.size() == 17);
        assert(parallel.rounds[round].stats.size() == 17);
        simulation_sum += parallel.rounds[round].summary.round_simulations;
        // Prior proposals are all in support: simulations count every attempt.
        if (round == 0) {
          assert(close(parallel.rounds[round].summary.acceptance_rate,
                       17. * simulations_per_parameter /
                           parallel.rounds[round].summary.round_simulations));
        }
        std::vector<double> raw_weights;
        std::optional<abc::MVNKernel> kernel;
        if (round > 0)
          kernel = abc::MVNKernel::from_particles(
              parallel.rounds[round - 1].particles, 1);
        double weight_sum = 0.;
        for (std::size_t i = 0; i < population.size(); ++i) {
          assert(prior.in_support(population[i].inferred_parameters));
          assert(population[i].inferred_parameters ==
                 repeated.rounds[round].particles[i].inferred_parameters);
          assert(population[i].weight ==
                 repeated.rounds[round].particles[i].weight);
          assert(std::sqrt(parallel.rounds[round]
                               .stats[i]
                               .mean_accepted_squared_distance) <=
                 parallel.rounds[round].summary.threshold);
          const double likelihood = parallel.rounds[round].stats[i].likelihood;
          assert(likelihood > 0. && likelihood <= 1.);
          double raw_weight = likelihood;
          if (round > 0) {
            double proposal_density = 0.;
            for (const auto &parent : parallel.rounds[round - 1].particles) {
              proposal_density +=
                  parent.weight *
                  std::exp(kernel->log_pdf(population[i].inferred_parameters,
                                           parent.inferred_parameters));
            }
            raw_weight *=
                std::exp(prior.log_prior(population[i].inferred_parameters)) /
                proposal_density;
          }
          raw_weights.push_back(raw_weight);
          weight_sum += raw_weight;
        }
        for (std::size_t i = 0; i < population.size(); ++i)
          assert(close(population[i].weight, raw_weights[i] / weight_sum));
      }
      assert(simulation_sum == parallel.total_simulations);
    }
  }
  // With infinite threshold there is no surplus simulation, even with uneven
  // quotas.
  std::atomic<int> initial_calls{0};
  auto initial_simulate = [&](const double *theta, std::uint64_t) {
    ++initial_calls;
    return std::vector<double>{theta[0]};
  };
  abc::ABCSMCConfig inference_settings_5;
  inference_settings_5.maximum_rounds = 1;
  inference_settings_5.number_of_particles = 17;
  inference_settings_5.seed = 42;
  inference_settings_5.max_attempts_per_particle = 10000;
  inference_settings_5.quantile = 0.5;
  inference_settings_5.minimum_acceptance_rate = 0.;
  inference_settings_5.simulations_per_parameter = 3;
  inference_settings_5.number_of_threads = 4;
  const auto initial = abc::forward_abc_smc(
      prior, {0.}, inference_settings_5, initial_simulate, summary, distance);
  assert(initial_calls == 51 && initial.total_simulations == 51);
  assert(initial.rounds.front().summary.acceptance_rate == 1.);
  for (const auto &particle : initial.rounds.front().particles)
    assert(close(particle.weight, 1. / 17));

  // Worker exceptions reach the caller instead of terminating the process.
  bool caught = false;
  try {
    auto failing_simulate = [](const double *,
                               std::uint64_t) -> std::vector<double> {
      throw std::runtime_error("simulation failed");
    };
    abc::ABCSMCConfig inference_settings_6;
    inference_settings_6.maximum_rounds = 1;
    inference_settings_6.number_of_particles = 7;
    inference_settings_6.seed = 42;
    inference_settings_6.max_attempts_per_particle = 2;
    inference_settings_6.quantile = 0.5;
    inference_settings_6.minimum_acceptance_rate = 0.;
    inference_settings_6.simulations_per_parameter = 1;
    inference_settings_6.number_of_threads = 3;
    abc::forward_abc_smc(prior, {0.}, inference_settings_6, failing_simulate,
                         summary, distance);
  } catch (const std::runtime_error &error) {
    caught = std::string(error.what()) == "simulation failed";
  }
  assert(caught);
  caught = false;
  std::atomic<int> rejected_calls{0};
  try {
    auto rejected_simulate = [&](const double *, std::uint64_t) {
      ++rejected_calls;
      return std::vector<double>{10.};
    };
    abc::ABCSMCConfig inference_settings_7;
    inference_settings_7.maximum_rounds = 1;
    inference_settings_7.number_of_particles = 7;
    inference_settings_7.seed = 42;
    inference_settings_7.max_attempts_per_particle = 2;
    inference_settings_7.quantile = 0.5;
    inference_settings_7.minimum_acceptance_rate = 0.;
    inference_settings_7.simulations_per_parameter = 1;
    inference_settings_7.number_of_threads = 3;
    inference_settings_7.initial_threshold = 1.;
    const auto rejected =
        abc::forward_abc_smc(prior, {0.}, inference_settings_7,
                             rejected_simulate, summary, distance);
    assert(rejected.rounds.empty() && rejected.stop_reason == "proposal_cap");
    assert(rejected.incomplete_round_simulations == 14);
  } catch (const std::runtime_error &) {
    caught = true;
  }
  assert(!caught && rejected_calls == 14);
  return 0;
}
