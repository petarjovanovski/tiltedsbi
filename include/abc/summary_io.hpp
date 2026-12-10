#pragma once

#include "abc/neural_summary.hpp"
#include "abc/statistics.hpp"
#include "abc/summary_whitening.hpp"
#include "abc/tau_calibration.hpp"
#include <Eigen/Core>
#include <cctype>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>

namespace abc {

struct DatasetMetadata {
  std::filesystem::path x_bin;
  std::filesystem::path theta_bin;
  std::filesystem::path torchscript;
  int obs_dim = 0;
  int data_length = 0;
  int param_dim = 0;
  bool log_input = false;
  double clip_input_max = 0.0;
};

inline std::filesystem::path resolve_path(const std::filesystem::path &base,
                                          const std::string &path_text) {
  const std::filesystem::path input_path(path_text);
  if (input_path.empty()) {
    return input_path;
  }
  if (input_path.is_absolute()) {
    return input_path;
  }
  const auto cwd_path = std::filesystem::current_path() / input_path;
  if (std::filesystem::exists(cwd_path)) {
    return cwd_path;
  }
  return base / input_path;
}

inline std::string read_text_file(const std::filesystem::path &path) {
  std::ifstream file(path);
  if (!file) {
    throw std::runtime_error("Could not open file: " + path.string());
  }
  std::ostringstream stream;
  stream << file.rdbuf();
  return stream.str();
}

inline std::string json_string(const std::string &text, const std::string &key,
                               const std::string &fallback = "") {
  const std::regex pattern("\\\"" + key + "\\\"\\s*:\\s*\\\"([^\\\"]*)\\\"");
  std::smatch match;
  if (std::regex_search(text, match, pattern)) {
    return match[1].str();
  }
  return fallback;
}

inline double json_number(const std::string &text, const std::string &key,
                          double fallback = nan()) {
  const std::regex pattern("\\\"" + key + "\\\"\\s*:\\s*([-+0-9.eE]+)");
  std::smatch match;
  if (std::regex_search(text, match, pattern)) {
    return std::stod(match[1].str());
  }
  return fallback;
}

inline bool json_bool(const std::string &text, const std::string &key,
                      bool fallback = false) {
  const std::regex pattern("\\\"" + key + "\\\"\\s*:\\s*(true|false)");
  std::smatch match;
  if (std::regex_search(text, match, pattern)) {
    return match[1].str() == "true";
  }
  return fallback;
}

inline std::vector<double> json_number_array(const std::string &text,
                                             const std::string &key) {
  const std::regex pattern("\\\"" + key + "\\\"\\s*:\\s*\\[([^\\]]*)\\]");
  std::smatch match;
  if (!std::regex_search(text, match, pattern)) {
    return {};
  }
  std::vector<double> result;
  std::stringstream stream(match[1].str());
  std::string token;
  while (std::getline(stream, token, ',')) {
    std::string trimmed;
    for (char ch : token) {
      if (!std::isspace(static_cast<unsigned char>(ch))) {
        trimmed.push_back(ch);
      }
    }
    if (!trimmed.empty()) {
      result.push_back(std::stod(trimmed));
    }
  }
  return result;
}

inline DatasetMetadata
load_dataset_metadata(const std::filesystem::path &path) {
  const auto text = read_text_file(path);
  const auto base = path.parent_path();
  DatasetMetadata metadata;
  metadata.x_bin = resolve_path(base, json_string(text, "x_bin"));
  metadata.theta_bin = resolve_path(base, json_string(text, "theta_bin"));
  metadata.torchscript = resolve_path(base, json_string(text, "torchscript"));
  metadata.obs_dim = static_cast<int>(
      json_number(text, "obs_dim", json_number(text, "state_dim", 0.0)));
  metadata.data_length =
      static_cast<int>(json_number(text, "data_length", 0.0));
  metadata.param_dim = static_cast<int>(json_number(text, "param_dim", 0.0));
  metadata.log_input = json_bool(text, "log_input", false);
  metadata.clip_input_max = json_number(text, "clip_input_max", 0.0);
  return metadata;
}

inline TrajectoryBatch read_x_bin(const std::filesystem::path &path) {
  std::ifstream file(path, std::ios::binary);
  if (!file) {
    throw std::runtime_error("Could not open x bin: " + path.string());
  }
  std::uint64_t shape[3] = {0, 0, 0};
  file.read(reinterpret_cast<char *>(shape), sizeof(shape));
  if (!file) {
    throw std::runtime_error("Bad x header: " + path.string());
  }
  TrajectoryBatch result;
  result.n = static_cast<std::size_t>(shape[0]);
  result.d = static_cast<std::size_t>(shape[1]);
  result.l = static_cast<std::size_t>(shape[2]);
  result.data.resize(result.n * result.d * result.l);
  file.read(reinterpret_cast<char *>(result.data.data()),
            static_cast<std::streamsize>(result.data.size() * sizeof(float)));
  if (!file) {
    throw std::runtime_error("Bad x payload: " + path.string());
  }
  return result;
}

inline Eigen::MatrixXf read_theta_bin(const std::filesystem::path &path) {
  std::ifstream file(path, std::ios::binary);
  if (!file) {
    throw std::runtime_error("Could not open theta bin: " + path.string());
  }
  std::uint64_t shape[2] = {0, 0};
  file.read(reinterpret_cast<char *>(shape), sizeof(shape));
  if (!file) {
    throw std::runtime_error("Bad theta header: " + path.string());
  }
  Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> result(
      shape[0], shape[1]);
  file.read(reinterpret_cast<char *>(result.data()),
            result.size() * sizeof(float));
  if (!file)
    throw std::runtime_error("Bad theta payload: " + path.string());
  return result;
}

inline void write_vector_bin(const std::filesystem::path &path,
                             const Eigen::VectorXd &values) {
  const auto parent = path.parent_path();
  if (!parent.empty()) {
    std::filesystem::create_directories(parent);
  }
  std::ofstream file(path, std::ios::binary);
  if (!file) {
    throw std::runtime_error("Could not open vector bin for writing: " +
                             path.string());
  }
  const std::uint64_t number_of_values =
      static_cast<std::uint64_t>(values.size());
  file.write(reinterpret_cast<const char *>(&number_of_values),
             sizeof(number_of_values));
  file.write(reinterpret_cast<const char *>(values.data()),
             static_cast<std::streamsize>(values.size() * sizeof(double)));
}

inline Eigen::VectorXd read_vector_bin(const std::filesystem::path &path) {
  std::ifstream file(path, std::ios::binary);
  if (!file) {
    throw std::runtime_error("Could not open vector bin: " + path.string());
  }
  std::uint64_t number_of_values = 0;
  file.read(reinterpret_cast<char *>(&number_of_values),
            sizeof(number_of_values));
  Eigen::VectorXd values(number_of_values);
  file.read(reinterpret_cast<char *>(values.data()),
            static_cast<std::streamsize>(values.size() * sizeof(double)));
  if (!file) {
    throw std::runtime_error("Bad vector payload: " + path.string());
  }
  return values;
}

inline void write_matrix_bin(const std::filesystem::path &path,
                             const Eigen::MatrixXd &matrix) {
  const auto parent = path.parent_path();
  if (!parent.empty()) {
    std::filesystem::create_directories(parent);
  }
  std::ofstream file(path, std::ios::binary);
  if (!file) {
    throw std::runtime_error("Could not open matrix bin for writing: " +
                             path.string());
  }
  const std::uint64_t shape[2] = {static_cast<std::uint64_t>(matrix.rows()),
                                  static_cast<std::uint64_t>(matrix.cols())};
  file.write(reinterpret_cast<const char *>(shape), sizeof(shape));
  // Disk layout stays row-major even though MatrixXd is column-major.
  const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>
      row_major = matrix;
  file.write(reinterpret_cast<const char *>(row_major.data()),
             row_major.size() * sizeof(double));
}

inline Eigen::MatrixXd read_matrix_bin(const std::filesystem::path &path) {
  std::ifstream file(path, std::ios::binary);
  if (!file) {
    throw std::runtime_error("Could not open matrix bin: " + path.string());
  }
  std::uint64_t shape[2] = {0, 0};
  file.read(reinterpret_cast<char *>(shape), sizeof(shape));
  Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> matrix(
      shape[0], shape[1]);
  file.read(reinterpret_cast<char *>(matrix.data()),
            matrix.size() * sizeof(double));
  if (!file)
    throw std::runtime_error("Bad matrix payload: " + path.string());
  return matrix;
}

struct CalibrationData {
  Eigen::VectorXd mu_ref;
  Eigen::MatrixXd chol;
  Eigen::MatrixXd R;
  Eigen::MatrixXd R_inv;
  Eigen::MatrixXd guide_R;
  Eigen::VectorXd z_obs;
  double h0 = 0.0;
  double c_selected = 0.0;
  std::size_t summary_dim = 0;
};

// Legacy calibration files may specify an additional summary-space metric.
inline std::vector<double>
mahal_q_rows(const Eigen::MatrixXd &summaries, const Eigen::VectorXd &observed,
             const Eigen::MatrixXd &inverse_covariance) {
  std::vector<double> distances(summaries.rows());
  for (Eigen::Index row = 0; row < summaries.rows(); ++row) {
    const Eigen::VectorXd difference =
        summaries.row(row).transpose() - observed;
    distances[row] = difference.dot(inverse_covariance * difference);
  }
  return distances;
}

inline void save_whitening(const std::filesystem::path &directory,
                           const SummaryWhitening &whitening) {
  std::filesystem::create_directories(directory);
  write_vector_bin(directory / "mu_ref.bin", whitening.mean);
  write_matrix_bin(directory / "chol.bin", whitening.cholesky_factor);
}

inline SummaryWhitening load_whitening(const std::filesystem::path &directory) {
  return {read_vector_bin(directory / "mu_ref.bin"),
          read_matrix_bin(directory / "chol.bin")};
}

inline void
save_calibration(const std::filesystem::path &output_directory,
                 const CalibrationData &calibration,
                 const std::vector<double> &tau_squared_grid,
                 const std::string &data_dir, const std::string &model_path,
                 const std::string &metadata_path, const std::string &x_bin,
                 const std::string &theta_bin, const std::string &obs_csv) {
  std::filesystem::create_directories(output_directory);
  write_vector_bin(output_directory / "mu_ref.bin", calibration.mu_ref);
  write_matrix_bin(output_directory / "chol.bin", calibration.chol);
  write_matrix_bin(output_directory / "R.bin", calibration.R);
  write_matrix_bin(output_directory / "guide_R.bin", calibration.guide_R.rows()
                                                         ? calibration.guide_R
                                                         : calibration.R);
  write_vector_bin(output_directory / "z_obs.bin", calibration.z_obs);

  std::ofstream file(output_directory / "summary.json");
  if (!file) {
    throw std::runtime_error("Could not open calibration summary for writing");
  }
  file << "{\n";
  file << "  \"data_dir\": \"" << data_dir << "\",\n";
  file << "  \"model\": \"" << model_path << "\",\n";
  file << "  \"metadata\": \"" << metadata_path << "\",\n";
  file << "  \"x_bin\": \"" << x_bin << "\",\n";
  file << "  \"theta_bin\": \"" << theta_bin << "\",\n";
  file << "  \"obs_csv\": \"" << obs_csv << "\",\n";
  file << "  \"summary_dim\": " << calibration.summary_dim << ",\n";
  file << "  \"h0\": " << calibration.h0 << ",\n";
  file << "  \"c_selected\": " << calibration.c_selected << ",\n";
  file << "  \"c_grid\": [";
  for (std::size_t i = 0; i < tau_squared_grid.size(); ++i) {
    if (i) {
      file << ", ";
    }
    file << tau_squared_grid[i];
  }
  file << "]\n";
  file << "}\n";
}

inline CalibrationData
load_calibration(const std::filesystem::path &directory) {
  const auto text = read_text_file(directory / "summary.json");
  CalibrationData calibration;
  calibration.h0 = json_number(text, "h0", 0.0);
  calibration.c_selected = json_number(text, "c_selected", 0.0);
  calibration.summary_dim =
      static_cast<std::size_t>(json_number(text, "summary_dim", 0.0));
  calibration.mu_ref = read_vector_bin(directory / "mu_ref.bin");
  calibration.chol = read_matrix_bin(directory / "chol.bin");
  calibration.R = read_matrix_bin(directory / "R.bin");
  Eigen::LLT<Eigen::MatrixXd> factor(calibration.R);
  if (factor.info() != Eigen::Success)
    throw std::runtime_error(
        "Calibration distance covariance is not positive definite");
  calibration.R_inv = factor.solve(
      Eigen::MatrixXd::Identity(calibration.R.rows(), calibration.R.cols()));
  const auto guide_r_path = directory / "guide_R.bin";
  if (std::filesystem::exists(guide_r_path)) {
    calibration.guide_R = read_matrix_bin(guide_r_path);
  } else {
    calibration.guide_R = calibration.R;
  }
  calibration.z_obs = read_vector_bin(directory / "z_obs.bin");
  return calibration;
}

#ifdef USE_TORCH
inline SummaryWhitening fit_summary_whitening_from_files(
    const std::filesystem::path &trajectories_file,
    const std::filesystem::path &network_file, bool log_input = false,
    double clip_input_max = 0.0, double ridge = 0.0) {
  auto trajectories = read_x_bin(trajectories_file);
  NeuralSummary network;
  network.load(network_file.string(), trajectories.d, trajectories.l);
  preprocess_paths(trajectories, log_input, clip_input_max);
  const auto summaries = summarize_paths(network, trajectories);
  return fit_summary_whitening(summaries, ridge);
}
#endif

inline std::vector<std::string> split_csv_line(const std::string &line) {
  std::vector<std::string> out;
  std::stringstream ss(line);
  std::string token;
  while (std::getline(ss, token, ',')) {
    out.push_back(token);
  }
  return out;
}

inline std::vector<Eigen::VectorXd> read_theta_csv_leading_columns(
    const std::filesystem::path &path, int param_dim,
    std::vector<std::string> *param_names = nullptr) {
  if (param_dim <= 0) {
    throw std::runtime_error(
        "read_theta_csv_leading_columns: param_dim must be > 0");
  }
  std::ifstream f(path);
  if (!f) {
    throw std::runtime_error("Could not open theta CSV: " + path.string());
  }
  std::string line;
  if (!std::getline(f, line)) {
    throw std::runtime_error("Empty theta CSV: " + path.string());
  }
  const auto header = split_csv_line(line);
  if (static_cast<int>(header.size()) < param_dim) {
    throw std::runtime_error("theta CSV has fewer columns than param_dim: " +
                             path.string());
  }
  if (param_names) {
    param_names->assign(header.begin(), header.begin() + param_dim);
  }

  std::vector<Eigen::VectorXd> rows;
  while (std::getline(f, line)) {
    if (line.empty()) {
      continue;
    }
    const auto cols = split_csv_line(line);
    if (static_cast<int>(cols.size()) < param_dim) {
      continue;
    }
    Eigen::VectorXd theta(static_cast<std::size_t>(param_dim));
    for (int j = 0; j < param_dim; ++j) {
      theta[static_cast<std::size_t>(j)] =
          std::stod(cols[static_cast<std::size_t>(j)]);
    }
    rows.push_back(std::move(theta));
  }
  if (rows.empty()) {
    throw std::runtime_error("No theta rows found in: " + path.string());
  }
  return rows;
}

// Reads theta rows from a prior_diagnostics CSV, sorts by the D column
// (squared Euclidean distance in whitened space, at index param_dim), and
// returns the top n_keep closest thetas.
inline std::vector<Eigen::VectorXd>
read_prior_elite(const std::filesystem::path &path, double elite_frac,
                 int elite_max, int param_dim,
                 std::vector<std::string> *param_names = nullptr,
                 std::vector<double> *distances2 = nullptr) {
  if (param_dim <= 0)
    throw std::runtime_error("read_prior_elite: param_dim must be > 0");
  std::ifstream f(path);
  if (!f)
    throw std::runtime_error("Could not open prior CSV: " + path.string());
  std::string line;
  if (!std::getline(f, line))
    throw std::runtime_error("Empty prior CSV: " + path.string());
  const auto header = split_csv_line(line);
  if (param_names)
    param_names->assign(
        header.begin(),
        header.begin() + std::min(static_cast<int>(header.size()), param_dim));

  // Require at least param_dim + 1 columns (theta cols + D col).
  const int need = param_dim + 1;
  std::vector<std::pair<double, Eigen::VectorXd>> rows_with_d;
  while (std::getline(f, line)) {
    if (line.empty())
      continue;
    const auto cols = split_csv_line(line);
    if (static_cast<int>(cols.size()) < need)
      continue;
    Eigen::VectorXd theta(static_cast<std::size_t>(param_dim));
    for (int j = 0; j < param_dim; ++j)
      theta[static_cast<std::size_t>(j)] =
          std::stod(cols[static_cast<std::size_t>(j)]);
    const double d = std::stod(cols[static_cast<std::size_t>(param_dim)]);
    rows_with_d.emplace_back(d, std::move(theta));
  }
  if (rows_with_d.empty())
    throw std::runtime_error("No theta rows found in: " + path.string());

  std::size_t n_keep = static_cast<std::size_t>(
      std::ceil(elite_frac * static_cast<double>(rows_with_d.size())));
  n_keep = std::max<std::size_t>(1, n_keep);
  if (elite_max > 0)
    n_keep = std::min<std::size_t>(n_keep, static_cast<std::size_t>(elite_max));
  n_keep = std::min(n_keep, rows_with_d.size());

  std::vector<double> candidate_distances;
  for (const auto &row : rows_with_d)
    candidate_distances.push_back(row.first);
  const auto selected = closest_parameter_indices(candidate_distances, n_keep);
  std::vector<Eigen::VectorXd> rows(n_keep);
  if (distances2)
    distances2->resize(n_keep);
  for (std::size_t i = 0; i < n_keep; ++i) {
    if (distances2)
      (*distances2)[i] = rows_with_d[selected[i]].first;
    rows[i] = std::move(rows_with_d[selected[i]].second);
  }
  return rows;
}

inline std::vector<CalibrationParameter>
read_tau_calibration_cache(const std::filesystem::path &path,
                      const std::vector<Eigen::VectorXd> &theta_rows,
                      int simulations_per_parameter) {
  std::ifstream f(path);
  std::string line;
  if (!std::getline(f, line)) {
    throw std::runtime_error("Could not read calibration banks: " +
                             path.string());
  }
  const auto header = split_csv_line(line);
  const std::size_t legacy_diagnostic_columns =
      std::find(header.begin(), header.end(), "rb_score") != header.end() ? 1 : 0;
  std::vector<CalibrationParameter> calibration_parameters;
  calibration_parameters.reserve(theta_rows.size());
  for (const auto &theta : theta_rows) {
    if (!std::getline(f, line)) {
      throw std::runtime_error("Calibration cache has too few banks: " +
                               path.string());
    }
    const auto cols = split_csv_line(line);
    if (cols.size() != theta.size() + legacy_diagnostic_columns + static_cast<std::size_t>(simulations_per_parameter)) {
      throw std::runtime_error("Unexpected calibration bank size: " +
                               path.string());
    }
    for (std::size_t i = 0; i < theta.size(); ++i) {
      if (std::stod(cols[i]) != theta[i]) {
        throw std::runtime_error(
            "Calibration cache does not match the prior elites: " +
            path.string());
      }
    }
    CalibrationParameter parameter;
    parameter.theta = theta;
    for (std::size_t j = theta.size() + legacy_diagnostic_columns; j < cols.size(); ++j) {
      const double q = std::stod(cols[j]);
      if (!(q >= 0.0) || !std::isfinite(q)) {
        throw std::runtime_error("Invalid cached squared distance: " +
                                 path.string());
      }
      parameter.q.push_back(q);
    }
    calibration_parameters.push_back(std::move(parameter));
  }
  if (std::getline(f, line)) {
    throw std::runtime_error("Calibration cache has too many banks: " +
                             path.string());
  }
  return calibration_parameters;
}

inline void write_matrix_csv(const std::filesystem::path &path,
                             const Eigen::MatrixXd &m) {
  std::ofstream f(path);
  if (!f) {
    throw std::runtime_error("Could not open matrix CSV for writing: " +
                             path.string());
  }
  for (std::size_t i = 0; i < m.rows(); ++i) {
    for (std::size_t j = 0; j < m.cols(); ++j) {
      if (j) {
        f << ",";
      }
      f << m(i, j);
    }
    f << "\n";
  }
}

inline void write_cached_q_csv(const std::filesystem::path &path,
                               const std::vector<CalibrationParameter> &calibration_parameters,
                               const std::vector<std::string> &param_names) {
  std::ofstream f(path);
  if (!f) {
    throw std::runtime_error("Could not open cached_q.csv for writing");
  }
  for (std::size_t j = 0; j < param_names.size(); ++j) {
    if (j) {
      f << ",";
    }
    f << param_names[j];
  }
  const int P = calibration_parameters.empty() ? 0 : static_cast<int>(calibration_parameters.front().q.size());
  for (int j = 0; j < P; ++j) {
    f << ",q" << j;
  }
  f << "\n";
  for (const auto &parameter : calibration_parameters) {
    for (std::size_t j = 0; j < parameter.theta.size(); ++j) {
      if (j) {
        f << ",";
      }
      f << parameter.theta[j];
    }
    for (double q : parameter.q) {
      f << "," << q;
    }
    f << "\n";
  }
}

inline void write_per_theta_tau_csv(const std::filesystem::path &path,
                                    const std::vector<CalibrationParameter> &calibration_parameters,
                                    const std::vector<std::string> &param_names,
                                    double tau_squared) {
  std::ofstream f(path);
  if (!f) {
    throw std::runtime_error("Could not open per_theta_tau.csv for writing");
  }
  for (std::size_t j = 0; j < param_names.size(); ++j) {
    if (j) {
      f << ",";
    }
    f << param_names[j];
  }
  f << ",ess_tau,r_p_tau,renyi2_tau,free_energy_tau,max_rho_tau\n";
  for (const auto &parameter : calibration_parameters) {
    const auto st = tau_stats(parameter.q, tau_squared);
    for (std::size_t j = 0; j < parameter.theta.size(); ++j) {
      if (j) {
        f << ",";
      }
      f << parameter.theta[j];
    }
    f << "," << st.ess << "," << st.ess_ratio << ","
      << st.renyi2 << "," << st.free_energy << "," << st.max_rho << "\n";
  }
}

inline void write_tau_curve_csv(const std::filesystem::path &path,
                                const std::vector<CalibrationParameter> &calibration_parameters,
                                double ess_threshold, double tau_squared_lower,
                                double tau_squared_upper) {
  const double grid_lo = std::max(1e-8, tau_squared_lower * 0.5);
  const double grid_hi = std::max(grid_lo * 1.01, tau_squared_upper * 2.0);
  const int n_grid = 21;
  std::ofstream f(path);
  if (!f) {
    throw std::runtime_error("Could not open tau_curve.csv for writing");
  }
  const double P =
      calibration_parameters.empty() ? nan() : static_cast<double>(calibration_parameters.front().q.size());
  f << "tau_squared_internal,tau,q10_ess,median_ess,q10_r_p,median_r_p,"
       "median_free_energy,median_max_rho,ess_threshold,criterion,safe\n";
  for (int i = 0; i < n_grid; ++i) {
    const double a = std::log(grid_lo);
    const double b = std::log(grid_hi);
    const double tau_squared = std::exp(
        a + (b - a) * static_cast<double>(i) / static_cast<double>(n_grid - 1));
    const auto s = summarize_tau(calibration_parameters, tau_squared);
    const int safe =
        (std::isfinite(s.median_ess) && s.median_ess >= ess_threshold) ? 1 : 0;
    f << s.tau_squared << "," << std::sqrt(s.tau_squared) << "," << s.q10_ess
      << "," << s.median_ess << "," << (s.q10_ess / P) << ","
      << (s.median_ess / P) << "," << s.median_free_energy << ","
      << s.median_max_rho << "," << ess_threshold << ",median," << safe << "\n";
  }
}

} // namespace abc
