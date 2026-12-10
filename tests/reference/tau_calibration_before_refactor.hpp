// Frozen reference for tau calibration compatibility checks.
#pragma once
#include <Eigen/Core>

#include "abc/summary_io.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tau_reference {
using abc::nan;
// Historical helpers retained only inside the frozen test reference.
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

struct CachedTauBank {
  Eigen::VectorXd theta;
  double rb_score = nan();
  std::vector<double> q;
};

struct TauStats {
  double ess = nan();
  double ess_ratio = nan();
  double renyi2 = nan();
  double free_energy = nan();
  double max_rho = nan();
};

struct TauSummary {
  double tau = nan();
  double q10_ess = nan();
  double median_ess = nan();
  double median_free_energy = nan();
  double median_max_rho = nan();
};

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
// (squared Euclidean distance in whitened space, at index param_dim), and returns
// the top n_keep closest thetas.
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

  // Sort ascending by D.
  std::sort(rows_with_d.begin(), rows_with_d.end(),
            [](const auto &a, const auto &b) { return a.first < b.first; });

  std::size_t n_keep = static_cast<std::size_t>(
      std::ceil(elite_frac * static_cast<double>(rows_with_d.size())));
  n_keep = std::max<std::size_t>(1, n_keep);
  if (elite_max > 0)
    n_keep = std::min<std::size_t>(n_keep, static_cast<std::size_t>(elite_max));
  n_keep = std::min(n_keep, rows_with_d.size());

  std::vector<Eigen::VectorXd> rows(n_keep);
  if (distances2) distances2->resize(n_keep);
  for (std::size_t i = 0; i < n_keep; ++i) {
    if (distances2) (*distances2)[i] = rows_with_d[i].first;
    rows[i] = std::move(rows_with_d[i].second);
  }
  return rows;
}

inline std::vector<CachedTauBank>
read_cached_tau_banks(const std::filesystem::path &path,
                      const std::vector<Eigen::VectorXd> &theta_rows,
                      int bank_size) {
  std::ifstream f(path);
  std::string line;
  if (!std::getline(f, line)) {
    throw std::runtime_error("Could not read calibration banks: " + path.string());
  }
  std::vector<CachedTauBank> banks;
  banks.reserve(theta_rows.size());
  for (const auto &theta : theta_rows) {
    if (!std::getline(f, line)) {
      throw std::runtime_error("Calibration cache has too few banks: " + path.string());
    }
    const auto cols = split_csv_line(line);
    if (cols.size() != theta.size() + 1 + static_cast<std::size_t>(bank_size)) {
      throw std::runtime_error("Unexpected calibration bank size: " + path.string());
    }
    for (std::size_t i = 0; i < theta.size(); ++i) {
      if (std::stod(cols[i]) != theta[i]) {
        throw std::runtime_error("Calibration cache does not match the prior elites: " +
                                 path.string());
      }
    }
    CachedTauBank bank;
    bank.theta = theta;
    bank.rb_score = std::stod(cols[theta.size()]);
    for (std::size_t j = theta.size() + 1; j < cols.size(); ++j) {
      const double q = std::stod(cols[j]);
      if (!(q >= 0.0) || !std::isfinite(q)) {
        throw std::runtime_error("Invalid cached squared distance: " + path.string());
      }
      bank.q.push_back(q);
    }
    banks.push_back(std::move(bank));
  }
  if (std::getline(f, line)) {
    throw std::runtime_error("Calibration cache has too many banks: " + path.string());
  }
  return banks;
}

inline double logsumexp(const std::vector<double> &x, double scale = 1.0) {
  double m = -std::numeric_limits<double>::infinity();
  for (double v : x) {
    m = std::max(m, scale * v);
  }
  double s = 0.0;
  for (double v : x) {
    s += std::exp(scale * v - m);
  }
  return m + std::log(std::max(s, 1e-300));
}

inline TauStats tau_stats(const std::vector<double> &q, double tau) {
  std::vector<double> logw(q.size(), 0.0);
  for (std::size_t i = 0; i < q.size(); ++i) {
    logw[i] = -0.5 * q[i] / tau;
  }
  const double s1 = logsumexp(logw, 1.0);
  const double s2 = logsumexp(logw, 2.0);
  const double log_ess = 2.0 * s1 - s2;
  TauStats out;
  out.ess = std::exp(std::min(log_ess, 700.0));
  out.ess_ratio = out.ess / static_cast<double>(q.size());
  out.renyi2 = -std::log(std::max(out.ess_ratio, 1e-300));
  out.free_energy = std::log(static_cast<double>(q.size())) - s1;
  double m = -std::numeric_limits<double>::infinity();
  for (double v : logw) {
    m = std::max(m, v);
  }
  out.max_rho = std::exp(m - s1);
  return out;
}

inline TauSummary summarize_tau(const std::vector<CachedTauBank> &banks,
                                double tau) {
  std::vector<double> ess;
  std::vector<double> free_energy;
  std::vector<double> max_rho;
  ess.reserve(banks.size());
  free_energy.reserve(banks.size());
  max_rho.reserve(banks.size());
  for (const auto &bank : banks) {
    const auto st = tau_stats(bank.q, tau);
    ess.push_back(st.ess);
    free_energy.push_back(st.free_energy);
    max_rho.push_back(st.max_rho);
  }
  TauSummary out;
  out.tau = tau;
  out.q10_ess =
      weighted_quantile(ess, std::vector<double>(ess.size(), 1.0), 0.1);
  out.median_ess = weighted_median(ess, std::vector<double>(ess.size(), 1.0));
  out.median_free_energy = weighted_median(
      free_energy, std::vector<double>(free_energy.size(), 1.0));
  out.median_max_rho =
      weighted_median(max_rho, std::vector<double>(max_rho.size(), 1.0));
  return out;
}

template <typename ESSExtractor>
inline double find_tau_root(const std::vector<CachedTauBank> &banks,
                            double ess_threshold, double &tau_lo,
                            double &tau_hi, ESSExtractor get_ess) {
  tau_lo = 1e-8;
  if (get_ess(summarize_tau(banks, tau_lo)) >= ess_threshold) {
    tau_hi = tau_lo;
    return tau_lo;
  }
  tau_hi = 1e-4;
  while (get_ess(summarize_tau(banks, tau_hi)) < ess_threshold) {
    tau_lo = tau_hi;
    tau_hi *= 2.0;
    if (tau_hi > 1e6)
      throw std::runtime_error("Could not bracket tau root");
  }
  for (int it = 0; it < 60; ++it) {
    const double tau_mid = std::sqrt(tau_lo * tau_hi);
    if (get_ess(summarize_tau(banks, tau_mid)) >= ess_threshold)
      tau_hi = tau_mid;
    else
      tau_lo = tau_mid;
  }
  return tau_hi;
}

// tau^2 at which the median bank ESS over the cached banks equals
// ess_threshold.
inline double find_tau_root(const std::vector<CachedTauBank> &banks,
                            double ess_threshold, double &tau_lo,
                            double &tau_hi) {
  return find_tau_root(banks, ess_threshold, tau_lo, tau_hi,
                       [](const TauSummary &s) { return s.median_ess; });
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
                               const std::vector<CachedTauBank> &banks,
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
  f << ",rb_score";
  const int P = banks.empty() ? 0 : static_cast<int>(banks.front().q.size());
  for (int j = 0; j < P; ++j) {
    f << ",q" << j;
  }
  f << "\n";
  for (const auto &bank : banks) {
    for (std::size_t j = 0; j < bank.theta.size(); ++j) {
      if (j) {
        f << ",";
      }
      f << bank.theta[j];
    }
    f << "," << bank.rb_score;
    for (double q : bank.q) {
      f << "," << q;
    }
    f << "\n";
  }
}

inline void write_per_theta_tau_csv(const std::filesystem::path &path,
                                    const std::vector<CachedTauBank> &banks,
                                    const std::vector<std::string> &param_names,
                                    double tau) {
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
  f << ",rb_score,ess_tau,r_p_tau,renyi2_tau,free_energy_tau,max_rho_tau\n";
  for (const auto &bank : banks) {
    const auto st = tau_stats(bank.q, tau);
    for (std::size_t j = 0; j < bank.theta.size(); ++j) {
      if (j) {
        f << ",";
      }
      f << bank.theta[j];
    }
    f << "," << bank.rb_score << "," << st.ess << "," << st.ess_ratio << ","
      << st.renyi2 << "," << st.free_energy << "," << st.max_rho << "\n";
  }
}

inline void
write_tau_curve_csv(const std::filesystem::path &path,
                    const std::vector<CachedTauBank> &banks,
                    double ess_threshold, double tau_lo, double tau_hi) {
  const double grid_lo = std::max(1e-8, tau_lo * 0.5);
  const double grid_hi = std::max(grid_lo * 1.01, tau_hi * 2.0);
  const int n_grid = 21;
  std::ofstream f(path);
  if (!f) {
    throw std::runtime_error("Could not open tau_curve.csv for writing");
  }
  const double P =
      banks.empty() ? nan() : static_cast<double>(banks.front().q.size());
  f << "tau_squared_internal,tau,q10_ess,median_ess,q10_r_p,median_r_p,"
       "median_free_energy,median_max_rho,ess_threshold,criterion,safe\n";
  for (int i = 0; i < n_grid; ++i) {
    const double a = std::log(grid_lo);
    const double b = std::log(grid_hi);
    const double tau = std::exp(a + (b - a) * static_cast<double>(i) /
                                        static_cast<double>(n_grid - 1));
    const auto s = summarize_tau(banks, tau);
    const int safe =
        (std::isfinite(s.median_ess) && s.median_ess >= ess_threshold) ? 1 : 0;
    f << s.tau << "," << std::sqrt(s.tau) << "," << s.q10_ess << ","
      << s.median_ess << "," << (s.q10_ess / P) << "," << (s.median_ess / P)
      << "," << s.median_free_energy << "," << s.median_max_rho << ","
      << ess_threshold << ",median,"
      << safe << "\n";
  }
}

} // namespace tau_reference
