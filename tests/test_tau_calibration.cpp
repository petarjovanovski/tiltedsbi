#include "abc/abc_smc.hpp"
#include "abc/summary_io.hpp"
#include "reference/tau_calibration_before_refactor.hpp"
#include <cassert>

int main() {
  // Includes sampler and calibration together: only one logsumexp definition.
  assert(abc::logsumexp({}) == -std::numeric_limits<double>::infinity());
  assert(std::abs(abc::logsumexp({0.,0.})-std::log(2.)) < 1e-14);
  std::mt19937_64 random(123);
  std::uniform_real_distribution<double> distance(0.,2.);
  std::vector<abc::CalibrationParameter> current(11);
  std::vector<tau_reference::CachedTauBank> previous(11);
  for (int i=0;i<11;++i) {
    current[i].theta = previous[i].theta = Eigen::VectorXd{{double(i)}};
    for (int j=0;j<50;++j) {
      double value=distance(random);
      current[i].q.push_back(value); previous[i].q.push_back(value);
    }
    for(double tau_squared : {1e-4,0.01,0.1,1.,100.}) {
      const auto a=abc::tau_stats(current[i].q,tau_squared);
      const auto b=tau_reference::tau_stats(previous[i].q,tau_squared);
      assert(std::abs(a.ess-b.ess)<1e-9);
      assert(std::abs(a.free_energy-b.free_energy)<1e-9);
      assert(std::abs(a.renyi2-b.renyi2)<1e-9);
      assert(std::abs(a.max_rho-b.max_rho)<1e-9);
      const auto shared=abc::compute_tilted_weights(current[i].q,tau_squared);
      assert(std::abs(a.ess-1./shared.rho_sq)<1e-12);
      assert(std::abs(a.free_energy+shared.logZ)<1e-12);
    }
  }
  const auto current_cache = std::filesystem::temp_directory_path()/"tiltedsbi_tau_current.csv";
  const auto old_cache = std::filesystem::temp_directory_path()/"tiltedsbi_tau_previous.csv";
  abc::write_cached_q_csv(current_cache,current,{"theta"});
  tau_reference::write_cached_q_csv(old_cache,previous,{"theta"});
  auto contents=[](const auto &path) {
    std::ifstream input(path);
    return std::string(std::istreambuf_iterator<char>(input),{});
  };
  assert(contents(current_cache).find("rb_score")==std::string::npos);
  std::vector<Eigen::VectorXd> parameter_rows;
  for (const auto &parameter : current) parameter_rows.push_back(parameter.theta);
  const auto restored_new=abc::read_tau_calibration_cache(current_cache,parameter_rows,50);
  const auto restored_old=abc::read_tau_calibration_cache(old_cache,parameter_rows,50);
  for (std::size_t i=0;i<current.size();++i)
    assert(restored_new[i].q==restored_old[i].q);
  std::filesystem::remove(current_cache); std::filesystem::remove(old_cache);
  double old_lower,old_upper,new_lower,new_upper;
  const double old_tau=tau_reference::find_tau_root(previous,25.,old_lower,old_upper);
  const double new_tau=abc::find_tau_root(current,25.,new_lower,new_upper);
  assert(std::abs(old_tau-new_tau)<1e-11);
  assert(abc::summarize_tau(current,new_tau).median_ess>=25.);
  assert(abc::summarize_tau(current,new_lower).median_ess<=25.+1e-10);

  // Ordinary calibration quantiles interpolate, including the even-sized median.
  const std::vector<abc::CalibrationParameter> even_parameters = {
      {Eigen::VectorXd{{0.}}, {0., 2.}},
      {Eigen::VectorXd{{1.}}, {0., 4.}}};
  const double first_ess = abc::tau_stats(even_parameters[0].q, 1.).ess;
  const double second_ess = abc::tau_stats(even_parameters[1].q, 1.).ess;
  const auto even_summary = abc::summarize_tau(even_parameters, 1.);
  assert(std::abs(even_summary.median_ess - (first_ess + second_ess) / 2.) < 1e-12);
  assert(std::abs(even_summary.q10_ess - util::quantile({first_ess, second_ess}, 0.1)) < 1e-12);
  double even_lower, even_upper;
  const double even_tau = abc::find_tau_root(even_parameters, 1.5, even_lower, even_upper);
  const auto mean_ess = [&](double tau_squared) {
    return (abc::tau_stats(even_parameters[0].q, tau_squared).ess
          + abc::tau_stats(even_parameters[1].q, tau_squared).ess) / 2.;
  };
  assert(mean_ess(even_tau) >= 1.5 - 1e-12);
  assert(mean_ess(even_lower) <= 1.5 + 1e-12);

  // Model-agnostic workflow: only the two closest parameters get P fresh paths.
  abc::TauCalibrationConfig config;
  config.calibration_parameters=2; config.simulations_per_parameter=50;
  config.observation_dimension=1; config.number_of_timepoints=1;
  const std::vector<Eigen::VectorXd> parameters = {
    Eigen::VectorXd{{3.}},Eigen::VectorXd{{1.}},Eigen::VectorXd{{2.}}};
  int simulator_calls=0,summary_calls=0;
  auto simulate=[&](const Eigen::VectorXd &theta,std::uint64_t seed) {
    ++simulator_calls;
    assert(theta[0]==1. || theta[0]==2.);
    return std::vector<double>{theta[0]+double(seed%100)/100.};
  };
  auto summarize=[&](abc::TrajectoryBatch paths) {
    ++summary_calls; assert(paths.n==100);
    Eigen::MatrixXd summaries(paths.n,1);
    for(std::size_t i=0;i<paths.n;++i) summaries(i,0)=paths.data[i];
    return summaries;
  };
  const abc::SummaryWhitening whitening{Eigen::VectorXd::Zero(1),Eigen::MatrixXd::Identity(1,1)};
  const auto result=abc::calibrate_tau(parameters,{3.,1.,2.},whitening,
      Eigen::VectorXd::Zero(1),config,simulate,summarize);
  assert(simulator_calls==100 && summary_calls==1);
  assert(result.cached_distances[0].theta[0]==1. && result.cached_distances[1].theta[0]==2.);
  assert(result.cached_distances[0].q.size()==50 && result.tau_squared>0.);

  // P=50 calibration can feed P=1 tilted inference without generating another calibration set.
  abc::ParamConfig prior;
  prior.parameter_template=Eigen::VectorXd::Zero(1);
  prior.inferred_indices={0}; prior.prior={{0.,3.}};
  abc::CalibrationData calibration;
  calibration.mu_ref=whitening.mean; calibration.chol=whitening.cholesky_factor;
  calibration.z_obs=Eigen::VectorXd::Zero(1);
  abc::ABCSMCConfig inference;
  inference.number_of_particles=8; inference.maximum_rounds=2; inference.simulations_per_parameter=1;
  inference.observation_dimension=1; inference.number_of_timepoints=1; inference.initial_threshold=5.;
  inference.tau_squared=result.tau_squared; inference.parameter_guidance=true;
  int inference_calls=0;
  auto simulate_inference=[&](const Eigen::VectorXd &theta,std::uint64_t) {
    ++inference_calls; return std::vector<double>{theta[0]};
  };
  auto summarize_inference=[](abc::TrajectoryBatch paths) {
    Eigen::MatrixXd summaries(paths.n,1);
    for(std::size_t i=0;i<paths.n;++i) summaries(i,0)=paths.data[i];
    return summaries;
  };
  const auto posterior=abc::tilted_abc_smc(prior,calibration,inference,simulate_inference,summarize_inference);
  assert(posterior.rounds.size()==2 && simulator_calls==100);
  for(const auto &round:posterior.rounds)
    assert(round.summary.round_simulations<=round.summary.number_of_proposals);
  assert(inference_calls==posterior.rounds.back().summary.cumulative_simulations);

  // CSV selection and schema remain compatible, including tied distances.
  const auto file=std::filesystem::temp_directory_path()/"tiltedsbi_tau_selection_test.csv";
  {std::ofstream out(file);out<<"theta,D\n3,2\n1,0.5\n2,0.5\n4,4\n";}
  const auto selected=abc::read_prior_elite(file,0.75,2,1);
  const auto old_selected=tau_reference::read_prior_elite(file,0.75,2,1);
  assert(selected.size()==old_selected.size());
  for(std::size_t i=0;i<selected.size();++i) assert(selected[i]==old_selected[i]);
  std::filesystem::remove(file);
}
