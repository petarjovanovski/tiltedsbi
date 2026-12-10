// Frozen implementation for whitening and binary compatibility checks.
#pragma once

#include "abc/mvn_kernel.hpp"
#include "abc/neural_summary.hpp"
#include "utilities.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace whitening_reference {
using abc::cholesky_inplace;
#ifdef USE_TORCH
using abc::NeuralSummary;
#endif

struct Matrix {
  std::size_t rows = 0;
  std::size_t cols = 0;
  std::vector<double> data;

  Matrix() = default;
  Matrix(std::size_t r, std::size_t c) : rows(r), cols(c), data(r * c, 0.0) {}
  Matrix(std::size_t r, std::size_t c, double fill)
      : rows(r), cols(c), data(r * c, fill) {}

  inline double &operator()(std::size_t i, std::size_t j) {
    return data[i * cols + j];
  }
  inline double operator()(std::size_t i, std::size_t j) const {
    return data[i * cols + j];
  }
};

struct Tensor3f {
  std::size_t n = 0;
  std::size_t d = 0;
  std::size_t l = 0;
  std::vector<float> data;
};

struct ThetaTable {
  std::size_t n = 0;
  std::size_t p = 0;
  std::vector<float> data;
};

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

using LVMetadata = DatasetMetadata;

struct CalibrationData {
  std::vector<double> mu_ref;
  Matrix chol;
  Matrix R;
  Matrix R_inv;
  Matrix guide_R;
  Matrix guide_R_inv;
  std::vector<double> z_obs;
  double h0 = 0.0;
  double c_selected = 0.0;
  std::size_t summary_dim = 0;
};

inline double nan() { return std::numeric_limits<double>::quiet_NaN(); }

inline std::filesystem::path resolve_path(const std::filesystem::path &base,
                                          const std::string &raw) {
  const std::filesystem::path p(raw);
  if (p.empty()) {
    return p;
  }
  if (p.is_absolute()) {
    return p;
  }
  const auto cwd_path = std::filesystem::current_path() / p;
  if (std::filesystem::exists(cwd_path)) {
    return cwd_path;
  }
  return base / p;
}

inline std::string read_text_file(const std::filesystem::path &path) {
  std::ifstream f(path);
  if (!f) {
    throw std::runtime_error("Could not open file: " + path.string());
  }
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

inline std::string json_string(const std::string &text, const std::string &key,
                               const std::string &fallback = "") {
  const std::regex re("\\\"" + key +
                      "\\\"\\s*:\\s*\\\"([^\\\"]*)\\\"");
  std::smatch m;
  if (std::regex_search(text, m, re)) {
    return m[1].str();
  }
  return fallback;
}

inline double json_number(const std::string &text, const std::string &key,
                          double fallback = nan()) {
  const std::regex re("\\\"" + key +
                      "\\\"\\s*:\\s*([-+0-9.eE]+)");
  std::smatch m;
  if (std::regex_search(text, m, re)) {
    return std::stod(m[1].str());
  }
  return fallback;
}

inline bool json_bool(const std::string &text, const std::string &key,
                      bool fallback = false) {
  const std::regex re("\\\"" + key + "\\\"\\s*:\\s*(true|false)");
  std::smatch m;
  if (std::regex_search(text, m, re)) {
    return m[1].str() == "true";
  }
  return fallback;
}

inline std::vector<double> json_number_array(const std::string &text,
                                             const std::string &key) {
  const std::regex re("\\\"" + key + "\\\"\\s*:\\s*\\[([^\\]]*)\\]");
  std::smatch m;
  if (!std::regex_search(text, m, re)) {
    return {};
  }
  std::vector<double> out;
  std::stringstream ss(m[1].str());
  std::string token;
  while (std::getline(ss, token, ',')) {
    std::string trimmed;
    for (char ch : token) {
      if (!std::isspace(static_cast<unsigned char>(ch))) {
        trimmed.push_back(ch);
      }
    }
    if (!trimmed.empty()) {
      out.push_back(std::stod(trimmed));
    }
  }
  return out;
}

inline DatasetMetadata load_dataset_metadata(const std::filesystem::path &path) {
  const auto text = read_text_file(path);
  const auto base = path.parent_path();
  DatasetMetadata meta;
  meta.x_bin = resolve_path(base, json_string(text, "x_bin"));
  meta.theta_bin = resolve_path(base, json_string(text, "theta_bin"));
  meta.torchscript = resolve_path(base, json_string(text, "torchscript"));
  meta.obs_dim = static_cast<int>(
      json_number(text, "obs_dim", json_number(text, "state_dim", 0.0)));
  meta.data_length = static_cast<int>(json_number(text, "data_length", 0.0));
  meta.param_dim = static_cast<int>(json_number(text, "param_dim", 0.0));
  meta.log_input = json_bool(text, "log_input", false);
  meta.clip_input_max = json_number(text, "clip_input_max", 0.0);
  return meta;
}

inline DatasetMetadata load_lv_metadata(const std::filesystem::path &path) {
  return load_dataset_metadata(path);
}

inline Tensor3f read_x_bin(const std::filesystem::path &path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) {
    throw std::runtime_error("Could not open x bin: " + path.string());
  }
  std::uint64_t hdr[3] = {0, 0, 0};
  f.read(reinterpret_cast<char *>(hdr), sizeof(hdr));
  if (!f) {
    throw std::runtime_error("Bad x header: " + path.string());
  }
  Tensor3f out;
  out.n = static_cast<std::size_t>(hdr[0]);
  out.d = static_cast<std::size_t>(hdr[1]);
  out.l = static_cast<std::size_t>(hdr[2]);
  out.data.resize(out.n * out.d * out.l);
  f.read(reinterpret_cast<char *>(out.data.data()),
         static_cast<std::streamsize>(out.data.size() * sizeof(float)));
  if (!f) {
    throw std::runtime_error("Bad x payload: " + path.string());
  }
  return out;
}

inline ThetaTable read_theta_bin(const std::filesystem::path &path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) {
    throw std::runtime_error("Could not open theta bin: " + path.string());
  }
  std::uint64_t hdr[2] = {0, 0};
  f.read(reinterpret_cast<char *>(hdr), sizeof(hdr));
  if (!f) {
    throw std::runtime_error("Bad theta header: " + path.string());
  }
  ThetaTable out;
  out.n = static_cast<std::size_t>(hdr[0]);
  out.p = static_cast<std::size_t>(hdr[1]);
  out.data.resize(out.n * out.p);
  f.read(reinterpret_cast<char *>(out.data.data()),
         static_cast<std::streamsize>(out.data.size() * sizeof(float)));
  if (!f) {
    throw std::runtime_error("Bad theta payload: " + path.string());
  }
  return out;
}

inline void write_vector_bin(const std::filesystem::path &path,
                             const std::vector<double> &x) {
  const auto parent = path.parent_path();
  if (!parent.empty()) {
    std::filesystem::create_directories(parent);
  }
  std::ofstream f(path, std::ios::binary);
  if (!f) {
    throw std::runtime_error("Could not open vector bin for writing: " +
                             path.string());
  }
  const std::uint64_t n = static_cast<std::uint64_t>(x.size());
  f.write(reinterpret_cast<const char *>(&n), sizeof(n));
  f.write(reinterpret_cast<const char *>(x.data()),
          static_cast<std::streamsize>(x.size() * sizeof(double)));
}

inline std::vector<double> read_vector_bin(const std::filesystem::path &path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) {
    throw std::runtime_error("Could not open vector bin: " + path.string());
  }
  std::uint64_t n = 0;
  f.read(reinterpret_cast<char *>(&n), sizeof(n));
  std::vector<double> x(static_cast<std::size_t>(n));
  f.read(reinterpret_cast<char *>(x.data()),
         static_cast<std::streamsize>(x.size() * sizeof(double)));
  if (!f) {
    throw std::runtime_error("Bad vector payload: " + path.string());
  }
  return x;
}

inline void write_matrix_bin(const std::filesystem::path &path, const Matrix &m) {
  const auto parent = path.parent_path();
  if (!parent.empty()) {
    std::filesystem::create_directories(parent);
  }
  std::ofstream f(path, std::ios::binary);
  if (!f) {
    throw std::runtime_error("Could not open matrix bin for writing: " +
                             path.string());
  }
  const std::uint64_t hdr[2] = {static_cast<std::uint64_t>(m.rows),
                                static_cast<std::uint64_t>(m.cols)};
  f.write(reinterpret_cast<const char *>(hdr), sizeof(hdr));
  f.write(reinterpret_cast<const char *>(m.data.data()),
          static_cast<std::streamsize>(m.data.size() * sizeof(double)));
}

inline Matrix read_matrix_bin(const std::filesystem::path &path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) {
    throw std::runtime_error("Could not open matrix bin: " + path.string());
  }
  std::uint64_t hdr[2] = {0, 0};
  f.read(reinterpret_cast<char *>(hdr), sizeof(hdr));
  Matrix m(static_cast<std::size_t>(hdr[0]), static_cast<std::size_t>(hdr[1]));
  f.read(reinterpret_cast<char *>(m.data.data()),
         static_cast<std::streamsize>(m.data.size() * sizeof(double)));
  if (!f) {
    throw std::runtime_error("Bad matrix payload: " + path.string());
  }
  return m;
}

inline std::vector<double> read_lv_observed_csv(const std::filesystem::path &path) {
  std::ifstream f(path);
  if (!f) {
    throw std::runtime_error("Could not open observed CSV: " + path.string());
  }
  std::string line;
  if (!std::getline(f, line)) {
    throw std::runtime_error("Empty observed CSV: " + path.string());
  }
  std::vector<std::string> header;
  {
    std::stringstream ss(line);
    std::string token;
    while (std::getline(ss, token, ',')) {
      header.push_back(token);
    }
  }
  int prey_idx = -1;
  int predator_idx = -1;
  for (int i = 0; i < static_cast<int>(header.size()); ++i) {
    if (header[i] == "y_prey") {
      prey_idx = i;
    } else if (header[i] == "y_predator") {
      predator_idx = i;
    } else if (header[i] == "prey" && prey_idx < 0) {
      prey_idx = i;
    } else if (header[i] == "predator" && predator_idx < 0) {
      predator_idx = i;
    }
  }
  if (prey_idx < 0 || predator_idx < 0) {
    throw std::runtime_error("Observed CSV missing prey/predator columns: " +
                             path.string());
  }
  std::vector<double> prey;
  std::vector<double> predator;
  while (std::getline(f, line)) {
    if (line.empty()) {
      continue;
    }
    std::stringstream ss(line);
    std::string token;
    std::vector<std::string> cols;
    while (std::getline(ss, token, ',')) {
      cols.push_back(token);
    }
    if (static_cast<int>(cols.size()) <= std::max(prey_idx, predator_idx)) {
      throw std::runtime_error("Malformed observed CSV line: " + line);
    }
    prey.push_back(std::stod(cols[prey_idx]));
    predator.push_back(std::stod(cols[predator_idx]));
  }
  const std::size_t L = prey.size();
  std::vector<double> y(2ULL * L, 0.0);
  for (std::size_t t = 0; t < L; ++t) {
    y[t] = prey[t];
    y[L + t] = predator[t];
  }
  return y;
}

inline void preprocess_paths(Tensor3f &x, bool log_input,
                             double clip_input_max) {
  for (float &v : x.data) {
    double y = std::isfinite(v) ? static_cast<double>(v) : 0.0;
    if (y < 0.0) {
      y = 0.0;
    }
    if (clip_input_max > 0.0 && y > clip_input_max) {
      y = clip_input_max;
    }
    if (log_input) {
      y = std::log1p(y);
    }
    v = static_cast<float>(y);
  }
}

#ifdef USE_TORCH
inline Matrix summarize_paths(NeuralSummary &summary, const Tensor3f &x,
                              std::size_t batch_size = 512) {
  if (x.n == 0 || x.d == 0 || x.l == 0) {
    return Matrix();
  }
  Matrix out;
  std::size_t offset = 0;
  while (offset < x.n) {
    const std::size_t batch = std::min(batch_size, x.n - offset);
    auto tensor = torch::from_blob(
        const_cast<float *>(x.data.data() + offset * x.d * x.l),
        {static_cast<long>(batch), static_cast<long>(x.d),
         static_cast<long>(x.l)},
        torch::TensorOptions().dtype(torch::kFloat32));
    torch::NoGradGuard no_grad;
    auto y = summary.model.forward({tensor}).toTensor().to(torch::kCPU).contiguous();
    if (out.rows == 0) {
      out.rows = x.n;
      out.cols = static_cast<std::size_t>(y.size(1));
      out.data.assign(out.rows * out.cols, 0.0);
    }
    auto acc = y.accessor<float, 2>();
    for (std::size_t i = 0; i < batch; ++i) {
      for (std::size_t j = 0; j < out.cols; ++j) {
        out(offset + i, j) = static_cast<double>(acc[i][j]);
      }
    }
    offset += batch;
  }
  return out;
}
#endif

inline Matrix identity_matrix(std::size_t n) {
  Matrix out(n, n, 0.0);
  for (std::size_t i = 0; i < n; ++i) {
    out(i, i) = 1.0;
  }
  return out;
}

inline std::vector<double> mean_rows(const Matrix &x) {
  std::vector<double> mu(x.cols, 0.0);
  if (x.rows == 0) {
    return mu;
  }
  for (std::size_t i = 0; i < x.rows; ++i) {
    for (std::size_t j = 0; j < x.cols; ++j) {
      mu[j] += x(i, j);
    }
  }
  for (double &v : mu) {
    v /= static_cast<double>(x.rows);
  }
  return mu;
}

inline Matrix covariance_rows(const Matrix &x, const std::vector<double> &mu,
                              double ridge = 0.0) {
  Matrix cov(x.cols, x.cols, 0.0);
  if (x.rows <= 1) {
    for (std::size_t i = 0; i < x.cols; ++i) {
      cov(i, i) = ridge;
    }
    return cov;
  }
  const double denom = static_cast<double>(x.rows - 1);
  for (std::size_t i = 0; i < x.rows; ++i) {
    for (std::size_t a = 0; a < x.cols; ++a) {
      const double da = x(i, a) - mu[a];
      for (std::size_t b = 0; b <= a; ++b) {
        cov(a, b) += da * (x(i, b) - mu[b]);
      }
    }
  }
  for (std::size_t a = 0; a < x.cols; ++a) {
    for (std::size_t b = 0; b <= a; ++b) {
      cov(a, b) /= denom;
      cov(b, a) = cov(a, b);
    }
    cov(a, a) += ridge;
  }
  return cov;
}

inline std::vector<double> solve_lower(const Matrix &L,
                                       const std::vector<double> &b) {
  if (L.rows != L.cols || L.rows != b.size()) {
    throw std::runtime_error("solve_lower dimension mismatch");
  }
  const std::size_t n = L.rows;
  std::vector<double> y(n, 0.0);
  for (std::size_t i = 0; i < n; ++i) {
    double v = b[i];
    for (std::size_t j = 0; j < i; ++j) {
      v -= L(i, j) * y[j];
    }
    y[i] = v / L(i, i);
  }
  return y;
}

inline std::vector<double> solve_upper_from_lower_transpose(
    const Matrix &L, const std::vector<double> &b) {
  if (L.rows != L.cols || L.rows != b.size()) {
    throw std::runtime_error("solve_upper dimension mismatch");
  }
  const std::size_t n = L.rows;
  std::vector<double> x(n, 0.0);
  for (std::size_t ii = 0; ii < n; ++ii) {
    const std::size_t i = n - 1 - ii;
    double v = b[i];
    for (std::size_t j = i + 1; j < n; ++j) {
      v -= L(j, i) * x[j];
    }
    x[i] = v / L(i, i);
  }
  return x;
}

// Compatibility for calibration's row-major Matrix storage until its Eigen review.
inline bool cholesky_inplace(std::vector<double> &values, int dimension) {
  if (dimension <= 0 || values.size() != static_cast<std::size_t>(dimension) * dimension)
    return false;
  Eigen::MatrixXd matrix(dimension, dimension);
  for (int row = 0; row < dimension; ++row)
    for (int col = 0; col < dimension; ++col)
      matrix(row, col) = values[row * dimension + col];
  if (!cholesky_inplace(matrix))
    return false;
  for (int row = 0; row < dimension; ++row)
    for (int col = 0; col < dimension; ++col)
      values[row * dimension + col] = matrix(row, col);
  return true;
}

inline std::vector<double> solve_spd(const Matrix &A,
                                     const std::vector<double> &b) {
  if (A.rows != A.cols || A.rows != b.size()) {
    throw std::runtime_error("solve_spd dimension mismatch");
  }
  std::vector<double> L = A.data;
  if (!cholesky_inplace(L, static_cast<int>(A.rows))) {
    throw std::runtime_error("solve_spd: matrix not SPD");
  }
  Matrix chol(A.rows, A.cols);
  chol.data = std::move(L);
  return solve_upper_from_lower_transpose(chol, solve_lower(chol, b));
}

inline Matrix inverse_spd(const Matrix &A) {
  Matrix inv(A.rows, A.cols, 0.0);
  for (std::size_t j = 0; j < A.cols; ++j) {
    std::vector<double> e(A.rows, 0.0);
    e[j] = 1.0;
    const auto col = solve_spd(A, e);
    for (std::size_t i = 0; i < A.rows; ++i) {
      inv(i, j) = col[i];
    }
  }
  return inv;
}

inline double quadratic_form(const std::vector<double> &x, const Matrix &A) {
  double s = 0.0;
  for (std::size_t i = 0; i < A.rows; ++i) {
    double row = 0.0;
    for (std::size_t j = 0; j < A.cols; ++j) {
      row += A(i, j) * x[j];
    }
    s += x[i] * row;
  }
  return s;
}

inline Matrix whiten_rows(const Matrix &s, const std::vector<double> &mu,
                          const Matrix &chol) {
  Matrix z(s.rows, s.cols);
  for (std::size_t i = 0; i < s.rows; ++i) {
    std::vector<double> diff(s.cols, 0.0);
    for (std::size_t j = 0; j < s.cols; ++j) {
      diff[j] = s(i, j) - mu[j];
    }
    const auto wi = solve_lower(chol, diff);
    for (std::size_t j = 0; j < s.cols; ++j) {
      z(i, j) = wi[j];
    }
  }
  return z;
}

inline std::vector<double> whiten_one(const std::vector<double> &s,
                                      const std::vector<double> &mu,
                                      const Matrix &chol) {
  std::vector<double> diff(s.size(), 0.0);
  for (std::size_t j = 0; j < s.size(); ++j) {
    diff[j] = s[j] - mu[j];
  }
  return solve_lower(chol, diff);
}

inline std::vector<double> mahal_q_rows(const Matrix &z,
                                        const std::vector<double> &z_obs,
                                        const Matrix &R_inv) {
  std::vector<double> q(z.rows, 0.0);
  for (std::size_t i = 0; i < z.rows; ++i) {
    std::vector<double> diff(z.cols, 0.0);
    for (std::size_t j = 0; j < z.cols; ++j) {
      diff[j] = z(i, j) - z_obs[j];
    }
    q[i] = quadratic_form(diff, R_inv);
  }
  return q;
}

inline std::vector<double> euclidean_q_rows(const Matrix &z,
                                            const std::vector<double> &z_obs) {
  std::vector<double> q(z.rows, 0.0);
  for (std::size_t i = 0; i < z.rows; ++i) {
    for (std::size_t j = 0; j < z.cols; ++j) {
      const double d = z(i, j) - z_obs[j];
      q[i] += d * d;
    }
  }
  return q;
}

inline double weighted_quantile(const std::vector<double> &x,
                                const std::vector<double> &w, double q) {
  if (x.size() != w.size() || x.empty()) {
    return nan();
  }
  std::vector<std::pair<double, double>> pairs;
  pairs.reserve(x.size());
  for (std::size_t i = 0; i < x.size(); ++i) {
    if (std::isfinite(x[i]) && std::isfinite(w[i]) && w[i] > 0.0) {
      pairs.emplace_back(x[i], w[i]);
    }
  }
  if (pairs.empty()) {
    return nan();
  }
  std::sort(pairs.begin(), pairs.end(), [](const auto &a, const auto &b) {
    return a.first < b.first;
  });
  double total = 0.0;
  for (const auto &p : pairs) {
    total += p.second;
  }
  double cdf = 0.0;
  for (const auto &p : pairs) {
    cdf += p.second / total;
    if (cdf >= q) {
      return p.first;
    }
  }
  return pairs.back().first;
}

inline double weighted_median(const std::vector<double> &x,
                              const std::vector<double> &w) {
  return weighted_quantile(x, w, 0.5);
}

inline double choose_h(const std::vector<double> &q, double quantile = 0.5) {
  std::vector<double> finite;
  finite.reserve(q.size());
  for (double x : q) {
    if (std::isfinite(x)) {
      finite.push_back(x);
    }
  }
  return std::sqrt(std::max(util::quantile(finite, quantile), 1e-12));
}

inline void save_calibration(const std::filesystem::path &out_dir,
                             const CalibrationData &cal,
                             const std::vector<double> &c_grid,
                             const std::string &data_dir,
                             const std::string &model_path,
                             const std::string &metadata_path,
                             const std::string &x_bin,
                             const std::string &theta_bin,
                             const std::string &obs_csv) {
  std::filesystem::create_directories(out_dir);
  write_vector_bin(out_dir / "mu_ref.bin", cal.mu_ref);
  write_matrix_bin(out_dir / "chol.bin", cal.chol);
  write_matrix_bin(out_dir / "R.bin", cal.R);
  write_matrix_bin(out_dir / "guide_R.bin", cal.guide_R.rows ? cal.guide_R : cal.R);
  write_vector_bin(out_dir / "z_obs.bin", cal.z_obs);

  std::ofstream f(out_dir / "summary.json");
  if (!f) {
    throw std::runtime_error("Could not open calibration summary for writing");
  }
  f << "{\n";
  f << "  \"data_dir\": \"" << data_dir << "\",\n";
  f << "  \"model\": \"" << model_path << "\",\n";
  f << "  \"metadata\": \"" << metadata_path << "\",\n";
  f << "  \"x_bin\": \"" << x_bin << "\",\n";
  f << "  \"theta_bin\": \"" << theta_bin << "\",\n";
  f << "  \"obs_csv\": \"" << obs_csv << "\",\n";
  f << "  \"summary_dim\": " << cal.summary_dim << ",\n";
  f << "  \"h0\": " << cal.h0 << ",\n";
  f << "  \"c_selected\": " << cal.c_selected << ",\n";
  f << "  \"c_grid\": [";
  for (std::size_t i = 0; i < c_grid.size(); ++i) {
    if (i) {
      f << ", ";
    }
    f << c_grid[i];
  }
  f << "]\n";
  f << "}\n";
}

inline CalibrationData load_calibration(const std::filesystem::path &dir) {
  const auto text = read_text_file(dir / "summary.json");
  CalibrationData cal;
  cal.h0 = json_number(text, "h0", 0.0);
  cal.c_selected = json_number(text, "c_selected", 0.0);
  cal.summary_dim = static_cast<std::size_t>(json_number(text, "summary_dim", 0.0));
  cal.mu_ref = read_vector_bin(dir / "mu_ref.bin");
  cal.chol = read_matrix_bin(dir / "chol.bin");
  cal.R = read_matrix_bin(dir / "R.bin");
  cal.R_inv = inverse_spd(cal.R);
  const auto guide_r_path = dir / "guide_R.bin";
  if (std::filesystem::exists(guide_r_path)) {
    cal.guide_R = read_matrix_bin(guide_r_path);
    cal.guide_R_inv = inverse_spd(cal.guide_R);
  } else {
    cal.guide_R = cal.R;
    cal.guide_R_inv = cal.R_inv;
  }
  cal.z_obs = read_vector_bin(dir / "z_obs.bin");
  return cal;
}

} // namespace whitening_reference
