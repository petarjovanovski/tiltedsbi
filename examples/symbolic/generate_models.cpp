// Build-time symbolic analysis. Generated model files contain only numerical
// C++.
#include "sim/models/nfkb.hpp"
#include "sim/symbolic/casr_analysis.hpp"
#include <cassert>
#include <filesystem>
#include <fstream>
#include <iostream>

namespace sy = sim::symbolic;
struct Network {
  std::vector<Symbolic> states, rates;
  std::vector<std::vector<int>> nu;
  std::vector<sy::Binding> bindings;
  std::string includes, setup;
};
std::vector<Symbolic> symbols(int count, const std::string &prefix) {
  std::vector<Symbolic> result;
  for (int i = 0; i < count; ++i)
    result.emplace_back(prefix + std::to_string(i));
  return result;
}
void bind_states(Network &network) {
  for (std::size_t i = 0; i < network.states.size(); ++i)
    network.bindings.push_back(
        {network.states[i], "std::max(0.0,state[" + std::to_string(i) + "])"});
}
Network lv() {
  Network net;
  net.states = symbols(2, "x");
  const auto theta = symbols(3, "theta");
  net.rates = {theta[0] * net.states[0],
               theta[1] * net.states[0] * net.states[1],
               theta[2] * net.states[1]};
  net.nu = {{1, -1, 0}, {0, 1, -1}};
  bind_states(net);
  for (int i = 0; i < 3; ++i)
    net.bindings.push_back({theta[i], "parameters[" + std::to_string(i) + "]"});
  return net;
}
Network repressilator() {
  Network net;
  net.states = symbols(6, "x");
  net.nu.assign(6, std::vector<int>(12));
  Symbolic beta("beta"), gamma("gamma"), hill("hill");
  bind_states(net);
  net.bindings.push_back({beta, "parameters[4]"});
  net.bindings.push_back({gamma, "parameters[5]"});
  for (int gene = 0; gene < 3; ++gene) {
    const int m = 2 * gene, p = m + 1, repressor = gene == 0 ? 5 : m - 1;
    Symbolic production = hill[net.states[repressor]];
    net.rates.push_back(production);
    net.rates.push_back(beta * net.states[m]);
    net.rates.push_back(beta * net.states[p]);
    net.rates.push_back(gamma * net.states[m]);
    net.nu[m][4 * gene] = 1;
    net.nu[p][4 * gene + 1] = 1;
    net.nu[p][4 * gene + 2] = -1;
    net.nu[m][4 * gene + 3] = -1;
    net.bindings.push_back({production, "sim::Repressilator::hill(state[" +
                                            std::to_string(repressor) +
                                            "],parameters)"});
  }
  net.includes = "#include \"sim/models/repressilator.hpp\"\n";
  return net;
}
Network nfkb() {
  Network net;
  net.states = symbols(12, "x");
  net.nu.assign(12, std::vector<int>(25));
  bind_states(net);
  for (int i = 0; i < 12; ++i)
    for (int j = 0; j < 25; ++j)
      net.nu[i][j] = sim::NFkB::Nu[j][i];
  auto param = [&](const std::string &name) {
    Symbolic value(name);
    net.bindings.push_back({value, "p." + name});
    return value;
  };
  const Symbolic omega = param("omega"), scale = param("rate_scale"),
                 kv = param("kv"), ka1a = param("ka1a"), kd1a = param("kd1a"),
                 kc1a = param("kc1a"), kc2a = param("kc2a"),
                 kt2a = param("kt2a"), ki1 = param("ki1"), ke1 = param("ke1"),
                 ke2a = param("ke2a"), ki3a = param("ki3a"),
                 ke3a = param("ke3a"), c1a = param("c1a"), c2a = param("c2a"),
                 c3a = param("c3a"), c4a = param("c4a"), c5a = param("c5a"),
                 c1 = param("c1"), c2 = param("c2"), c3 = param("c3"),
                 c4 = param("c4"), kp = param("kp"), ka = param("ka"),
                 ki = param("ki"), kb = param("kbA20"), tnf = param("TNF");
  const auto &x = net.states;
  Symbolic hill("hill"), clip("clipped_inactive_IKK");
  const Symbolic H = hill[x[3]], inactive = clip[x[7], x[8]];
  net.bindings.push_back({H, "sim::NFkB::reaction_propensity(12,state,p)/"
                             "(p.c1a*p.omega*p.rate_scale)"});
  net.bindings.push_back(
      {inactive, "std::max(0.0,p.TIKK*p.omega-state[7]-state[8])"});
  net.rates = {ka1a * x[1] * x[0] / omega,
               kd1a * x[2],
               kv * ka1a * x[4] * x[3] / omega,
               kd1a * x[5],
               kc1a * x[8] * x[1] / omega,
               kc2a * x[8] * x[2] / omega,
               kt2a * x[11],
               ki1 * x[0],
               ke1 * kv * x[3],
               ke2a * kv * x[5],
               ki3a * x[1],
               ke3a * kv * x[4],
               c1a * omega * H,
               c2a * x[6],
               c3a * x[6],
               c4a * x[1],
               c4a * x[4],
               c5a * x[2],
               c1 * omega * H,
               c2 * x[9],
               c3 * x[9],
               c4 * x[10],
               kp * inactive * kb * omega / (kb * omega + x[10] * tnf),
               tnf * ka * x[7],
               ki * x[8]};
  for (auto &rate : net.rates)
    rate = scale * rate;
  net.includes = "#include \"sim/models/nfkb.hpp\"\n";
  net.setup = "const auto p=sim::NFkB::params_from_theta(parameters);";
  return net;
}
void generate_network(const Network &net, const std::string &name,
                      const std::filesystem::path &directory,
                      std::ostream &report) {
  const auto result = sy::analyze_reactions(net.states, net.rates, net.nu);
  for (std::size_t i = 0; i < result.size(); ++i) {
    const bool separate = name == "GeneratedNFkB" && i == 7;
    assert((result[i].kind == sy::CoordinateKind::separate_treatment) ==
           separate);
    report << name << " coordinate " << i << ": " << result[i].reason << "\n";
  }
  std::ofstream header(directory / (name + ".hpp"));
  sy::write_reaction_model(header, name, result, net.rates, net.nu,
                           net.bindings, "sim::ProjectNonnegative",
                           net.includes, net.setup);
}
void generate_hh(const std::filesystem::path &directory, std::ostream &report) {
  auto x = symbols(4, "x");
  std::vector<Symbolic> drift(4), variance(4);
  std::vector<sy::Binding> bindings;
  for (int i = 0; i < 4; ++i)
    bindings.push_back(
        {x[i], "std::clamp(state[" + std::to_string(i) + "],0.0,1.0)"});
  auto param = [&](const std::string &name) {
    Symbolic value(name);
    bindings.push_back({value, "p." + name});
    return value;
  };
  Symbolic gNa = param("gNa"), gK = param("gK"), gL = param("gL"),
           VNa = param("VNa"), VK = param("VK"), VL = param("VL"),
           C = param("C"), I = param("I_app");
  Symbolic sodium = gNa * (x[1] ^ 3) * x[2], potassium = gK * (x[3] ^ 4);
  drift[0] = (I + sodium * VNa + potassium * VK + gL * VL -
              (sodium + potassium + gL) * x[0]) /
             C;
  for (int i = 1; i < 4; ++i) {
    std::string gate = i == 1 ? "m" : i == 2 ? "h" : "n";
    Symbolic a("alpha_" + gate), b("beta_" + gate);
    Symbolic A = a[x[0]], B = b[x[0]], N = param("N" + gate);
    bindings.push_back({A, "sim::HodgkinHuxley::alpha_" + gate +
                               "(std::clamp(state[0],-100.0,60.0))"});
    bindings.push_back({B, "sim::HodgkinHuxley::beta_" + gate +
                               "(std::clamp(state[0],-100.0,60.0))"});
    drift[i] = A - (A + B) * x[i];
    variance[i] = (A + (B - A) * x[i]) / N;
  }
  const auto result = sy::analyze_equations(x, drift, variance);
  assert(result[0].kind == sy::CoordinateKind::affine_ode);
  for (int i = 1; i < 4; ++i)
    assert(result[i].kind == sy::CoordinateKind::casr);
  for (int i = 0; i < 4; ++i)
    report << "GeneratedHH coordinate " << i << ": " << result[i].reason
           << "\n";
  std::ofstream header(directory / "GeneratedHH.hpp");
  sy::write_component_model(
      header, "GeneratedHH", result, bindings,
      "#include \"sim/models/hodgkin_huxley.hpp\"\n",
      "const auto p=sim::HodgkinHuxley::params_from_theta(parameters);");
}
int main(int argc, char **argv) {
  if (argc != 2)
    throw std::runtime_error(
        "Usage: generate_symbolic_models OUTPUT_DIRECTORY");
  const std::filesystem::path directory = argv[1];
  std::filesystem::create_directories(directory);
  std::ofstream report(directory / "casr_report.txt");
  generate_network(lv(), "GeneratedLV", directory, report);
  generate_network(repressilator(), "GeneratedRepressilator", directory,
                   report);
  generate_network(nfkb(), "GeneratedNFkB", directory, report);
  generate_hh(directory, report);
  // Kn is affine on each branch, but no single affine equation spans the clip.
  Symbolic kn("kn"), limit("limit"), q("q"), r("r");
  const auto active = sy::analyze_equations({kn}, {q * (limit - kn) - r * kn},
                                            {q * (limit - kn) + r * kn});
  const auto inactive = sy::analyze_equations({kn}, {-r * kn}, {r * kn});
  assert(active[0].kind == sy::CoordinateKind::casr &&
         inactive[0].kind == sy::CoordinateKind::casr);
  report << "NF-kB Kn: active branch Kn<L has "
            "(alpha,beta,gamma,delta)=(qL,-q-r,qL,r-q); inactive branch Kn>=L "
            "has (0,-r,0,r). Keep the existing piecewise NDN drift flow; do "
            "not freeze one branch across a crossing.\n";
  report << "HH V: solve its conditional affine ODE separately; the generated "
            "component_params supplies its drift coefficients.\n";

  Symbolic x("x"), y("y");
  assert(sy::analyze_reactions({x}, {x * x}, {{1}})[0].kind ==
         sy::CoordinateKind::separate_treatment);
  assert(sy::analyze_reactions({x, y}, {x * x, y}, {{0, 1}, {1, 0}})[0].kind ==
         sy::CoordinateKind::casr);
  assert(sy::analyze_reactions({x}, {x * x, x * x}, {{1, -1}})[0].kind ==
         sy::CoordinateKind::separate_treatment);
  // Cross-cancellation is allowed: inspect assembled drift AND variance.
  const auto cancel = sy::analyze_reactions({x}, {x * x, 1 - x * x}, {{1, 1}});
  assert(cancel[0].kind == sy::CoordinateKind::casr); // domain 0<=x<=1
  std::cout << "Generated four numerical headers; report: "
            << directory / "casr_report.txt" << "\n";
}
