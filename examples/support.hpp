#pragma once
// File IO and summary utilities shared by the small, editable examples.
// Model setup and inference calls intentionally remain in the example .cpp files.
#include "abc/abc_smc.hpp"

#include <filesystem>
#include <fstream>
#include <iomanip>

namespace example {

inline void write_trajectory(const std::filesystem::path &file,
                             const std::vector<std::string> &names,
                             const std::vector<double> &path, double obs_dt) {
  const auto length = path.size() / names.size();
  if (path.size() % names.size() || length < 3)
    throw std::runtime_error("Unexpected trajectory shape");
  if (!file.parent_path().empty()) std::filesystem::create_directories(file.parent_path());
  std::ofstream out(file);
  if (!out) throw std::runtime_error("Cannot write " + file.string());
  out << std::setprecision(17) << "t";
  for (const auto &name : names) out << ',' << name;
  out << '\n';
  for (std::size_t t = 0; t < length; ++t) {
    out << t * obs_dt;
    for (std::size_t d = 0; d < names.size(); ++d) {
      const auto value = path[d * length + t];
      if (!std::isfinite(value)) throw std::runtime_error("Non-finite trajectory");
      out << ',' << value;
    }
    out << '\n';
  }
}

// Select named observation channels; validate the configured sampling grid.
inline std::vector<double> read_trajectory(const std::filesystem::path &file,
    const std::vector<std::string> &names, double total_time, double obs_dt) {
  std::ifstream in(file);
  std::string line, value;
  if (!std::getline(in, line)) throw std::runtime_error("Cannot read " + file.string());
  if (!line.empty() && line.back() == '\r') line.pop_back();
  std::istringstream header(line);
  std::vector<std::string> columns;
  while (std::getline(header, value, ',')) columns.push_back(value);
  if (columns.empty() || columns[0] != "t") throw std::runtime_error("Expected a t column first");
  std::vector<std::size_t> indices;
  for (const auto &name : names) {
    const auto it = std::find(columns.begin(), columns.end(), name);
    if (it == columns.end()) throw std::runtime_error("Missing column " + name);
    indices.push_back(it - columns.begin());
  }
  std::vector<std::vector<double>> channels(names.size());
  std::size_t count = 0;
  while (std::getline(in, line)) {
    if (line.empty() || line == "\r") continue;
    std::istringstream row(line);
    std::vector<double> values;
    while (std::getline(row, value, ',')) values.push_back(std::stod(value));
    if (values.size() != columns.size() ||
        !std::all_of(values.begin(), values.end(), [](double v) { return std::isfinite(v); }) ||
        std::abs(values[0] - count * obs_dt) > 1e-8)
      throw std::runtime_error("Invalid observation row or mismatched sampling grid");
    for (std::size_t d = 0; d < names.size(); ++d) channels[d].push_back(values[indices[d]]);
    ++count;
  }
  const auto intervals = util::compute_n_intervals(total_time, obs_dt);
  if (count != static_cast<std::size_t>(intervals + 1) || count < 3)
    throw std::runtime_error("Observation length does not match configured duration");
  std::vector<double> path;
  for (const auto &channel : channels) path.insert(path.end(), channel.begin(), channel.end());
  return path;
}

// Simple demonstration summaries: mean, SD and lag-one autocorrelation per channel.
// The paper's LV/REP/NF-kB experiments instead use trained summary networks.
inline std::vector<double> time_series_summary(const std::vector<double> &path, int dim) {
  const auto length = path.size() / dim;
  if (path.size() % dim || length < 3) throw std::runtime_error("Invalid summary input");
  std::vector<double> summary;
  for (int d = 0; d < dim; ++d) {
    const auto begin = path.begin() + d * length;
    const double mean = std::accumulate(begin, begin + length, 0.0) / length;
    double variance = 0.0, lag = 0.0;
    for (std::size_t t = 0; t < length; ++t) {
      const double x = begin[t] - mean;
      variance += x * x;
      if (t) lag += x * (begin[t - 1] - mean);
    }
    summary.insert(summary.end(), {mean, std::sqrt(variance / length),
                                   variance > 0.0 ? lag / variance : 0.0});
  }
  return summary;
}

template <typename Simulate, typename Summarize>
std::vector<double> pilot_scales(const abc::ParamConfig &prior, Simulate simulate,
    Summarize summarize, int paths, std::uint64_t seed) {
  if (paths < 2) throw std::runtime_error("Need at least two pilot paths");
  std::mt19937_64 random(seed);
  std::vector<double> mean, variance;
  Eigen::VectorXd theta(prior.inferred_indices.size()), full;
  for (int i = 0; i < paths; ++i) {
    prior.sample_random(random, theta);
    prior.fill_full(theta, full);
    const auto s = summarize(simulate(full.data(), random()));
    if (i == 0) { mean.resize(s.size()); variance.resize(s.size()); }
    for (std::size_t j = 0; j < s.size(); ++j) {
      if (!std::isfinite(s[j])) throw std::runtime_error("Non-finite pilot summary");
      const double delta = s[j] - mean[j];
      mean[j] += delta / (i + 1);
      variance[j] += delta * (s[j] - mean[j]);
    }
  }
  for (auto &v : variance) v = v > 0.0 ? std::sqrt(v / (paths - 1)) : 1.0;
  return variance;
}

inline double scaled_distance(const std::vector<double> &a, const std::vector<double> &b,
                              const std::vector<double> &scale) {
  double squared = 0.0;
  for (std::size_t j = 0; j < a.size(); ++j) squared += std::pow((a[j] - b[j]) / scale[j], 2);
  return std::sqrt(squared);
}

inline void save_particles(const std::filesystem::path &output, int round,
    const std::vector<abc::Particle> &cloud, const std::vector<std::string> &names) {
  std::ostringstream filename;
  filename << "round_" << std::setw(2) << std::setfill('0') << round << ".csv";
  std::ofstream out(output / filename.str());
  if (!out) throw std::runtime_error("Cannot write particles");
  out << std::setprecision(17);
  for (const auto &name : names) out << name << ',';
  out << "weight\n";
  for (const auto &p : cloud) {
    for (double theta : p.inferred_parameters) out << theta << ',';
    out << p.weight << '\n';
  }
}

inline void save_costs(const std::filesystem::path &output, const abc::InferenceResult &result,
                       int pilot_paths) {
  std::ofstream out(output / "round_summary.csv");
  if (!out) throw std::runtime_error("Cannot write round summary");
  out << std::setprecision(17)
      << "round,tolerance,acceptance,inference_paths,cumulative_inference_paths,pilot_paths\n";
  int cumulative = 0;
  for (std::size_t r = 0; r < result.rounds.size(); ++r) {
    cumulative += result.rounds[r].summary.round_simulations;
    out << r << ',' << result.rounds[r].summary.threshold << ',' << result.rounds[r].summary.acceptance_rate << ','
        << result.rounds[r].summary.round_simulations << ',' << cumulative << ',' << pilot_paths << '\n';
  }
}
} // namespace example
