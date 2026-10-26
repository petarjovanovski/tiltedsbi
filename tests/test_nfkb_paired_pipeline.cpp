#include "abc/bank_abc_smc.hpp"
#include "sim/models/nfkb.hpp"

#include <cassert>
#include <cmath>
#include <iostream>

int main() {
  using NF = sim::NFkB;
  NF::set_omega(10000.0);
  const double theta[] = {0.08, 0.074, 2.2e-5, 0.0018, 1.0};
  auto p = NF::params_from_theta(theta);
  for (double limit : {-10.0, 0.0, 0.25, 100.0}) {
    for (double kn : {0.0, 0.1, 0.25, 50.0, 150.0}) {
      double x[NF::dim] = {40, 50, 60, 70, 80, 90, 4, kn,
                           p.TIKK*p.omega-limit, 5, 20, 2};
      double a[NF::n_reactions];
      NF::propensities(x, p, a);
      for (int i = 0; i < NF::dim; ++i) {
        double alpha, beta, drift = 0.0;
        NF::drift_component_params(i, x, p, alpha, beta);
        for (int j = 0; j < NF::n_reactions; ++j) drift += NF::Nu[j][i]*a[j];
        assert(std::abs(alpha+beta*x[i]-drift) < 1e-9*(1+std::abs(drift)));
      }
      const auto rhs = [&](double u) {
        auto y = std::array<double, NF::dim>{};
        std::copy(x, x+NF::dim, y.begin());
        y[7] = u;
        return NF::reaction_propensity(22, y.data(), p)
             - NF::reaction_propensity(23, y.data(), p);
      };
      for (double h : {0.0, 0.125, 5.0}) {
        double numerical = kn;
        const double dt = h/20000;
        for (int step = 0; step < 20000; ++step) {
          const double k1=rhs(numerical), k2=rhs(numerical+dt*k1/2);
          const double k3=rhs(numerical+dt*k2/2), k4=rhs(numerical+dt*k3);
          numerical += dt*(k1+2*k2+2*k3+k4)/6;
        }
        auto cache = NF::make_ndn_drift_cache(theta, 2*h);
        NF::ndn_drift_update<7, true>(x, cache);
        assert(x[7] >= 0.0);
        assert(std::abs(x[7]-numerical) < 1e-6*(1+std::abs(numerical)));
        x[7] = kn;
      }
    }
  }
  // At zero TNF, an inactive branch remains stationary.
  p.TNF = 0.0;
  double x[NF::dim] = {};
  x[7] = 900.0;
  auto cache = NF::make_ndn_drift_cache(theta, 20.0);
  cache.params = p;
  NF::ndn_drift_update<7, true>(x, cache);
  assert(x[7] == 900.0);

  abc::ParamConfig config;
  config.random_idx = {0};
  config.prior = {abc::UniformPrior{0.0, 1.0}};
  std::vector<abc::Particle> previous = {{{0.02}, 0.5}, {{0.55}, 0.5}};
  const auto kernel = abc::MVNKernel::from_particles(previous, 1);
  const auto cdf = [&](double z) { return 0.5*(1+std::erf(z/std::sqrt(2.0))); };
  const auto mixture_mass = [&](double upper) {
    double mass = 0;
    for (const auto &particle : previous) {
      const double mu = particle.theta[0], sd = kernel.L[0];
      mass += particle.weight*(cdf((upper-mu)/sd)-cdf(-mu/sd));
    }
    return mass;
  };
  std::mt19937_64 gen(20261012);
  std::vector<abc::Particle> proposals(120000);
  abc::draw_proposals(gen, config, &previous, proposals);
  int below = 0;
  for (const auto &particle : proposals) {
    assert(config.in_support(particle.theta));
    below += particle.theta[0] <= 0.3;
  }
  const double expected = mixture_mass(0.3)/mixture_mass(1.0);
  assert(std::abs(double(below)/proposals.size()-expected) < 0.006);
  std::cout << "NFkB branch flows and whole-mixture rejection passed\n";
}
