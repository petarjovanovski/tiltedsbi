#pragma once

// Optional model-construction tool. Generated headers never include
// SymbolicC++.
#include "symbolicc++.h"
#include <array>
#include <cctype>
#include <iomanip>
#include <ostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace sim::symbolic {

enum class CoordinateKind { casr, affine_ode, separate_treatment };
struct Coordinate {
  Symbolic drift, variance, alpha, beta, gamma, delta;
  CoordinateKind kind = CoordinateKind::separate_treatment;
  std::string reason;
};

// Algebraic analysis assumes nonnegative variances on the declared domain.
// State symbols must be independent; domains/boundary policies remain explicit.
inline std::vector<Coordinate>
analyze_equations(const std::vector<Symbolic> &states,
                  const std::vector<Symbolic> &drifts,
                  const std::vector<Symbolic> &variances) {
  if (states.empty() || states.size() != drifts.size() ||
      states.size() != variances.size())
    throw std::runtime_error("CASR analysis: equation dimensions mismatch");
  for (std::size_t i = 0; i < states.size(); ++i) {
    if (states[i].type() != typeid(Symbol) ||
        !CastPtr<const Symbol>(states[i])->parameters.empty())
      throw std::runtime_error(
          "CASR analysis requires independent state symbols");
    for (std::size_t j = 0; j < i; ++j)
      if (states[i] == states[j])
        throw std::runtime_error("Duplicate state symbol");
  }
  std::vector<Coordinate> result(states.size());
  for (std::size_t i = 0; i < states.size(); ++i) {
    auto &coordinate = result[i];
    coordinate.drift = drifts[i];
    coordinate.variance = variances[i];
    if (!(df(drifts[i], states[i], 2) == 0) ||
        !(df(variances[i], states[i], 2) == 0)) {
      coordinate.reason = "Affine dependence not established; nonlinear, "
                          "piecewise or unresolved expression";
      continue;
    }
    coordinate.beta = df(drifts[i], states[i]);
    coordinate.alpha = drifts[i] - coordinate.beta * states[i];
    coordinate.delta = df(variances[i], states[i]);
    coordinate.gamma = variances[i] - coordinate.delta * states[i];
    // Verify extraction rather than accepting a coefficient match alone.
    if (!(df(coordinate.alpha, states[i]) == 0) ||
        !(df(coordinate.gamma, states[i]) == 0)) {
      coordinate.reason =
          "Residual state dependence after coefficient extraction";
      continue;
    }
    coordinate.kind =
        (variances[i] == 0) ? CoordinateKind::affine_ode : CoordinateKind::casr;
    coordinate.reason = coordinate.kind == CoordinateKind::affine_ode
                            ? "Separate deterministic affine ODE"
                            : "Conditional affine drift and variance";
  }
  return result;
}

// nu[species][reaction]; propensities are expressions on the specified domain.
inline std::vector<Coordinate>
analyze_reactions(const std::vector<Symbolic> &states,
                  const std::vector<Symbolic> &propensities,
                  const std::vector<std::vector<int>> &nu) {
  if (nu.size() != states.size() || propensities.empty())
    throw std::runtime_error(
        "CASR analysis: stoichiometry dimensions mismatch");
  std::vector<Symbolic> drift(states.size()), variance(states.size());
  for (std::size_t i = 0; i < states.size(); ++i) {
    if (nu[i].size() != propensities.size())
      throw std::runtime_error("CASR analysis: reaction count mismatch");
    for (std::size_t j = 0; j < propensities.size(); ++j) {
      const int change = nu[i][j];
      if (change == 0)
        continue; // Catalysts do not contribute to this coordinate.
      drift[i] += change * propensities[j];
      variance[i] += change * change * propensities[j];
    }
  }
  return analyze_equations(states, drift, variance);
}

// Bind an independent symbol or an opaque function expression to ordinary C++.
// Opaque functions must declare all state dependencies, e.g. hill[x[5]].
struct Binding {
  Symbolic expression;
  std::string cpp;
};

// Emit supported algebra by traversing the actual tree, never by rewriting '^'.
inline std::string cpp_expression(const Symbolic &expression,
                                  const std::vector<Binding> &bindings) {
  for (const auto &binding : bindings)
    if (expression == binding.expression)
      return "(" + binding.cpp + ")";
  if (expression.type() == typeid(Numeric)) {
    std::ostringstream text;
    text << std::setprecision(17) << std::scientific << double(expression);
    return text.str();
  }
  std::string result;
  if (expression.type() == typeid(Sum)) {
    for (const auto &term : CastPtr<const Sum>(expression)->summands) {
      if (!result.empty())
        result += "+";
      result += cpp_expression(term, bindings);
    }
    return "(" + result + ")";
  }
  if (expression.type() == typeid(Product)) {
    for (const auto &term : CastPtr<const Product>(expression)->factors) {
      if (!result.empty())
        result += "*";
      result += cpp_expression(term, bindings);
    }
    return "(" + result + ")";
  }
  if (expression.type() == typeid(Power)) {
    const auto &arguments = CastPtr<const Symbol>(expression)->parameters;
    auto argument = arguments.begin();
    const Symbolic base = *argument++;
    const Symbolic exponent = *argument;
    const std::string value = cpp_expression(base, bindings);
    if (exponent == -1)
      return "(1.0/" + value + ")";
    if (exponent == 2)
      return "(" + value + "*" + value + ")";
    if (exponent == 3)
      return "(" + value + "*" + value + "*" + value + ")";
    if (exponent == 4)
      return "(" + value + "*" + value + "*" + value + "*" + value + ")";
    return "std::pow(" + value + "," + cpp_expression(exponent, bindings) + ")";
  }
  std::ostringstream text;
  text << expression;
  throw std::runtime_error("No C++ binding for expression: " + text.str());
}

inline void check_identifier(const std::string &name) {
  if (name.empty() ||
      !(std::isalpha(static_cast<unsigned char>(name[0])) || name[0] == '_'))
    throw std::runtime_error("Invalid generated model name");
  for (unsigned char character : name)
    if (!std::isalnum(character) && character != '_')
      throw std::runtime_error("Invalid generated model name");
}

inline void write_component_model(std::ostream &out, const std::string &name,
                                  const std::vector<Coordinate> &coordinates,
                                  const std::vector<Binding> &bindings,
                                  const std::string &includes = "",
                                  const std::string &setup = "") {
  check_identifier(name);
  out << "#pragma once\n#include <cmath>\n#include <algorithm>\n#include "
         "<stdexcept>\n"
      << includes << "\nstruct " << name
      << " {\nstatic constexpr int dim=" << coordinates.size() << ";\n";
  out << "template<int coordinate> static void component_params(const double "
         "*state,const double *parameters,double &alpha,double &beta,double "
         "&gamma,double &delta) {\n"
      << setup << "\n";
  for (std::size_t i = 0; i < coordinates.size(); ++i) {
    const auto &c = coordinates[i];
    out << "if constexpr (coordinate==" << i << ") {\n";
    if (c.kind == CoordinateKind::separate_treatment) {
      out << "throw std::runtime_error(\"Coordinate " << i
          << " requires separate treatment\");\n}\n";
      continue;
    }
    // Cache only bindings used by this coordinate (e.g. a Hill function or gate
    // rate).
    std::vector<Binding> cached;
    for (std::size_t j = 0; j < bindings.size(); ++j)
      cached.push_back(
          {bindings[j].expression, "casr_binding_" + std::to_string(j)});
    const std::array<std::string, 4> expressions = {
        cpp_expression(c.alpha, cached), cpp_expression(c.beta, cached),
        cpp_expression(c.gamma, cached), cpp_expression(c.delta, cached)};
    for (std::size_t j = 0; j < bindings.size(); ++j) {
      const std::string token = "(casr_binding_" + std::to_string(j) + ")";
      bool used = false;
      for (const auto &expression : expressions)
        used = used || expression.find(token) != std::string::npos;
      if (used)
        out << "const double casr_binding_" << j << "=" << bindings[j].cpp
            << ";\n";
    }
    out << "alpha=" << expressions[0] << ";\nbeta=" << expressions[1]
        << ";\ngamma=" << expressions[2] << ";\ndelta=" << expressions[3]
        << ";\nreturn;\n}\n";
  }
  out << "throw std::out_of_range(\"Coordinate index\");\n}\n";
  out << "static void component_params(int coordinate,const double "
         "*state,const double *parameters,double &alpha,double &beta,double "
         "&gamma,double &delta) {switch(coordinate){\n";
  for (std::size_t i = 0; i < coordinates.size(); ++i)
    out << "case " << i << ":return component_params<" << i
        << ">(state,parameters,alpha,beta,gamma,delta);\n";
  out << "default:throw std::out_of_range(\"Coordinate index\");}\n}\n};\n";
}

// Complete CLE adapter: preserve reaction-level shared noise; choose boundaries
// explicitly.
inline void write_reaction_model(std::ostream &out, const std::string &name,
                                 const std::vector<Coordinate> &coordinates,
                                 const std::vector<Symbolic> &propensities,
                                 const std::vector<std::vector<int>> &nu,
                                 const std::vector<Binding> &bindings,
                                 const std::string &boundary_policy,
                                 const std::string &includes = "",
                                 const std::string &setup = "") {
  write_component_model(out, name + "Coefficients", coordinates, bindings,
                        includes, setup);
  out << "#include <algorithm>\n#include \"sim/boundary.hpp\"\nstruct " << name
      << " : " << name << "Coefficients {\nstatic constexpr int n_reactions="
      << propensities.size() << ";\n";
  out << "static constexpr int nu[dim][n_reactions]={";
  for (const auto &row : nu) {
    out << "{";
    for (int value : row)
      out << value << ",";
    out << "},";
  }
  out << "};\n";
  out << "static void propensities(const double *state,const double "
         "*parameters,double *rates) {\n"
      << setup << "\n";
  for (std::size_t j = 0; j < propensities.size(); ++j)
    out << "rates[" << j << "]=" << cpp_expression(propensities[j], bindings)
        << ";\n";
  out << "}\nstatic double aggregate_dB(int coordinate,const double "
         "*state,const double *parameters,const double *increments) {\n"
      << setup << "\nswitch(coordinate) {\n";
  for (std::size_t i = 0; i < nu.size(); ++i) {
    out << "case " << i << ": {\ndouble variance=0.0,increment=0.0;\n";
    for (std::size_t j = 0; j < propensities.size(); ++j)
      if (nu[i][j] != 0) {
        out << "const double rate" << j << "="
            << cpp_expression(propensities[j], bindings) << ";\n"
            << "variance+=" << nu[i][j] * nu[i][j] << "*rate" << j << ";\n"
            << "increment+=" << nu[i][j] << "*std::sqrt(std::max(0.0,rate" << j
            << "))*increments[" << j << "];\n";
      }
    out << "return variance>1e-60 ? increment/std::sqrt(variance) : 0.0;\n}\n";
  }
  out << "default:throw std::out_of_range(\"Coordinate index\");\n}\n}\n";
  out << "static void em_step(double *state,double step_size,const double "
         "*increments,const double *parameters) {\ndouble "
         "rates[n_reactions],amplitude[n_reactions];propensities(state,"
         "parameters,rates);\nfor(int "
         "j=0;j<n_reactions;++j)amplitude[j]=std::sqrt(std::max(0.0,rates[j]));"
         "\n";
  for (std::size_t i = 0; i < nu.size(); ++i) {
    out << "{double drift=0.0,noise=0.0;\n";
    for (std::size_t j = 0; j < propensities.size(); ++j)
      if (nu[i][j] != 0)
        out << "drift+=" << nu[i][j] << "*rates[" << j
            << "];noise+=" << nu[i][j] << "*amplitude[" << j << "]*increments["
            << j << "];\n";
    out << "state[" << i << "]=" << boundary_policy << "::apply(state[" << i
        << "]+drift*step_size+noise);}\n";
  }
  out << "}\n};\n";
}

} // namespace sim::symbolic
