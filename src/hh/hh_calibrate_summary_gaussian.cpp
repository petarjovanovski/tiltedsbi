#include "abc/gaussian_calibration.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct Paths {
  std::filesystem::path metadata;
  std::filesystem::path summary_bin;
  std::filesystem::path theta_bin;
  std::filesystem::path observed_summary_csv;
  std::filesystem::path out_dir;
};

Paths resolve_paths(const std::filesystem::path &data_dir,
                    const std::string &metadata,
                    const std::string &out_dir) {
  Paths out;
  out.metadata =
      metadata.empty() ? (data_dir / "summary_metadata.json")
                       : std::filesystem::path(metadata);
  const auto text = abc::read_text_file(out.metadata);
  const auto base = out.metadata.parent_path();
  out.summary_bin = abc::resolve_path(base, abc::json_string(text, "summary_bin"));
  out.theta_bin = abc::resolve_path(base, abc::json_string(text, "theta_bin"));
  out.observed_summary_csv =
      abc::resolve_path(base, abc::json_string(text, "observed_summary_csv"));
  out.out_dir =
      out_dir.empty() ? (data_dir / "gaussian_calibration")
                      : std::filesystem::path(out_dir);
  return out;
}

std::vector<double> read_observed_summary_csv(const std::filesystem::path &path) {
  std::ifstream f(path);
  if (!f) {
    throw std::runtime_error("Could not open observed summary CSV: " +
                             path.string());
  }
  std::string line;
  if (!std::getline(f, line)) {
    throw std::runtime_error("Empty observed summary CSV: " + path.string());
  }
  std::vector<double> out;
  while (std::getline(f, line)) {
    if (line.empty()) {
      continue;
    }
    const std::size_t p = line.find(',');
    if (p == std::string::npos || p + 1 >= line.size()) {
      throw std::runtime_error("Malformed observed summary CSV line: " + line);
    }
    out.push_back(std::stod(line.substr(p + 1)));
  }
  if (out.empty()) {
    throw std::runtime_error("Observed summary CSV has no rows: " +
                             path.string());
  }
  return out;
}

abc::Matrix table_to_matrix(const abc::ThetaTable &table) {
  abc::Matrix out(table.n, table.p, 0.0);
  for (std::size_t i = 0; i < table.n; ++i) {
    for (std::size_t j = 0; j < table.p; ++j) {
      out(i, j) = static_cast<double>(table.data[i * table.p + j]);
    }
  }
  return out;
}

void print_usage() {
  std::cerr
      << "Usage: hh_calibrate_summary_gaussian --data-dir <path> "
         "[--metadata <path>] [--out-dir <path>] [--ridge <float>] "
         "[--h-quantile <float>] [--subset-frac <float>] [--bank-n <int>] "
         "[--diagonal]\n";
}

} // namespace

int main(int argc, char **argv) {
  std::string data_dir_raw;
  std::string metadata_raw;
  std::string out_dir_raw;
  double ridge = 1e-6;
  double h_quantile = 0.5;
  double subset_frac = 0.1;
  int bank_n = 500;
  bool diagonal = false;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--data-dir" && i + 1 < argc) {
      data_dir_raw = argv[++i];
    } else if (arg == "--metadata" && i + 1 < argc) {
      metadata_raw = argv[++i];
    } else if (arg == "--out-dir" && i + 1 < argc) {
      out_dir_raw = argv[++i];
    } else if (arg == "--ridge" && i + 1 < argc) {
      ridge = std::stod(argv[++i]);
    } else if (arg == "--h-quantile" && i + 1 < argc) {
      h_quantile = std::stod(argv[++i]);
    } else if (arg == "--subset-frac" && i + 1 < argc) {
      subset_frac = std::stod(argv[++i]);
    } else if (arg == "--bank-n" && i + 1 < argc) {
      bank_n = std::stoi(argv[++i]);
    } else if (arg == "--diagonal") {
      diagonal = true;
    } else if (arg == "--help" || arg == "-h") {
      print_usage();
      return 0;
    } else {
      print_usage();
      throw std::runtime_error("Unknown or incomplete argument: " + arg);
    }
  }

  if (data_dir_raw.empty()) {
    print_usage();
    throw std::runtime_error("--data-dir is required");
  }
  if (!(ridge > 0.0)) {
    throw std::runtime_error("--ridge must be > 0");
  }
  if (!(h_quantile > 0.0 && h_quantile < 1.0)) {
    throw std::runtime_error("--h-quantile must satisfy 0 < q < 1");
  }
  if (!(subset_frac > 0.0 && subset_frac < 0.5)) {
    throw std::runtime_error("--subset-frac must satisfy 0 < frac < 0.5");
  }
  if (bank_n <= 0) {
    throw std::runtime_error("--bank-n must be > 0");
  }

  const auto data_dir = std::filesystem::path(data_dir_raw);
  const auto paths = resolve_paths(data_dir, metadata_raw, out_dir_raw);
  const auto meta_text = abc::read_text_file(paths.metadata);
  const auto solver = abc::json_string(meta_text, "solver");
  const auto observed_csv = abc::json_string(meta_text, "observed_csv");
  const double dt = abc::json_number(meta_text, "dt", abc::nan());
  const double total_time = abc::json_number(meta_text, "T", abc::nan());
  const double gL_fixed = abc::json_number(meta_text, "gL_fixed", abc::nan());

  const abc::ThetaTable s_ref_raw = abc::read_theta_bin(paths.summary_bin);
  const abc::ThetaTable th_ref = abc::read_theta_bin(paths.theta_bin);
  if (s_ref_raw.n != th_ref.n) {
    throw std::runtime_error("summary/theta sample count mismatch");
  }
  if (th_ref.p != 2) {
    throw std::runtime_error("Expected theta table with P=2 for HH");
  }
  const std::vector<double> s_obs =
      read_observed_summary_csv(paths.observed_summary_csv);
  if (s_ref_raw.p != s_obs.size()) {
    throw std::runtime_error("Observed summary dimension mismatch");
  }

  const abc::Matrix s_ref = table_to_matrix(s_ref_raw);
  abc::CalibrationData cal;
  cal.summary_dim = s_ref.cols;
  cal.mu_ref = abc::mean_rows(s_ref);
  abc::Matrix cov = abc::covariance_rows(s_ref, cal.mu_ref, ridge);
  if (diagonal) {
    for (std::size_t i = 0; i < cov.rows; ++i) {
      for (std::size_t j = 0; j < cov.cols; ++j) {
        if (i != j) {
          cov(i, j) = 0.0;
        }
      }
    }
  }
  abc::Matrix chol = cov;
  if (!abc::cholesky_inplace(chol.data, static_cast<int>(chol.rows))) {
    throw std::runtime_error("Whitening covariance is not SPD");
  }
  cal.chol = chol;
  const abc::Matrix z_ref = abc::whiten_rows(s_ref, cal.mu_ref, cal.chol);
  cal.z_obs = abc::whiten_one(s_obs, cal.mu_ref, cal.chol);
  cal.R = abc::identity_matrix(cal.summary_dim);
  cal.R_inv = abc::identity_matrix(cal.summary_dim);
  cal.guide_R = cal.R;
  cal.guide_R_inv = cal.R_inv;

  std::vector<double> D = abc::mahal_q_rows(z_ref, cal.z_obs, cal.R_inv);
  cal.h0 = abc::choose_h(D, h_quantile);

  std::vector<std::size_t> order(D.size(), 0);
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(),
            [&](std::size_t a, std::size_t b) { return D[a] < D[b]; });
  const std::size_t subset_n =
      std::max<std::size_t>(
          1, static_cast<std::size_t>(std::ceil(subset_frac * D.size())));
  const std::size_t bank_subset_n =
      std::min<std::size_t>(subset_n, static_cast<std::size_t>(bank_n));
  const std::size_t mid_lo =
      (D.size() > subset_n) ? ((D.size() - subset_n) / 2) : 0;
  const std::size_t bad_lo =
      (D.size() > subset_n) ? (D.size() - subset_n) : 0;
  std::vector<char> bank_subset_flag(D.size(), 0);
  for (std::size_t k = 0; k < bank_subset_n; ++k) {
    const std::size_t pos =
        (bank_subset_n == 1)
            ? 0
            : static_cast<std::size_t>(std::llround(
                  static_cast<double>(k) *
                  static_cast<double>(subset_n - 1) /
                  static_cast<double>(bank_subset_n - 1)));
    bank_subset_flag[order[pos]] = 1;
  }

  std::filesystem::create_directories(paths.out_dir);
  abc::write_vector_bin(paths.out_dir / "mu_ref.bin", cal.mu_ref);
  abc::write_matrix_bin(paths.out_dir / "chol.bin", cal.chol);
  abc::write_matrix_bin(paths.out_dir / "R.bin", cal.R);
  abc::write_matrix_bin(paths.out_dir / "guide_R.bin", cal.guide_R);
  abc::write_vector_bin(paths.out_dir / "z_obs.bin", cal.z_obs);

  {
    std::ofstream f(paths.out_dir / "prior_diagnostics.csv");
    if (!f) {
      throw std::runtime_error(
          "Could not open prior_diagnostics.csv for writing");
    }
    f << "gNa,gK,D,kernel_h0,rank,rank_frac,subset,bank_subset\n";
    for (std::size_t rank = 0; rank < order.size(); ++rank) {
      const std::size_t i = order[rank];
      const double gNa = static_cast<double>(th_ref.data[2 * i + 0]);
      const double gK = static_cast<double>(th_ref.data[2 * i + 1]);
      const double kernel_h0 = std::exp(-D[i] / (2.0 * cal.h0 * cal.h0));
      std::string subset = "other";
      if (rank < subset_n) {
        subset = "good";
      } else if (rank >= mid_lo && rank < mid_lo + subset_n) {
        subset = "medium";
      } else if (rank >= bad_lo) {
        subset = "bad";
      }
      f << gNa << "," << gK << "," << D[i] << "," << kernel_h0 << ","
        << rank << ","
        << (static_cast<double>(rank) / static_cast<double>(order.size()))
        << "," << subset << "," << static_cast<int>(bank_subset_flag[i])
        << "\n";
    }
  }

  {
    std::ofstream f(paths.out_dir / "bank_calibration_theta.csv");
    if (!f) {
      throw std::runtime_error(
          "Could not open bank_calibration_theta.csv for writing");
    }
    f << "gNa,gK,D,kernel_h0,rank\n";
    for (std::size_t rank = 0; rank < order.size(); ++rank) {
      const std::size_t i = order[rank];
      if (!bank_subset_flag[i]) {
        continue;
      }
      const double gNa = static_cast<double>(th_ref.data[2 * i + 0]);
      const double gK = static_cast<double>(th_ref.data[2 * i + 1]);
      const double kernel_h0 = std::exp(-D[i] / (2.0 * cal.h0 * cal.h0));
      f << gNa << "," << gK << "," << D[i] << "," << kernel_h0 << ","
        << rank << "\n";
    }
  }

  {
    std::ofstream f(paths.out_dir / "summary.json");
    if (!f) {
      throw std::runtime_error("Could not open summary.json for writing");
    }
    f << "{\n";
    f << "  \"workflow\": \"hh_gaussian_calibration_from_summary_bank\",\n";
    f << "  \"data_dir\": \"" << data_dir.string() << "\",\n";
    f << "  \"metadata\": \"" << paths.metadata.string() << "\",\n";
    f << "  \"summary_bin\": \"" << paths.summary_bin.string() << "\",\n";
    f << "  \"theta_bin\": \"" << paths.theta_bin.string() << "\",\n";
    f << "  \"observed_summary_csv\": \"" << paths.observed_summary_csv.string()
      << "\",\n";
    f << "  \"observed_csv\": \"" << observed_csv << "\",\n";
    f << "  \"solver\": \"" << solver << "\",\n";
    f << "  \"dt\": " << dt << ",\n";
    f << "  \"T\": " << total_time << ",\n";
    f << "  \"gL_fixed\": " << gL_fixed << ",\n";
    f << "  \"n\": " << s_ref.rows << ",\n";
    f << "  \"param_dim\": " << th_ref.p << ",\n";
    f << "  \"summary_dim\": " << cal.summary_dim << ",\n";
    f << "  \"ridge\": " << ridge << ",\n";
    f << "  \"h_quantile\": " << h_quantile << ",\n";
    f << "  \"subset_frac\": " << subset_frac << ",\n";
    f << "  \"subset_n\": " << subset_n << ",\n";
    f << "  \"bank_subset_n\": " << bank_subset_n << ",\n";
    f << "  \"h0\": " << cal.h0 << ",\n";
    f << "  \"c_selected\": " << cal.c_selected << ",\n";
    f << "  \"distance\": \""
      << (diagonal ? "diagonally_standardized_isotropic"
                   : "globally_whitened_isotropic")
      << "\"\n";
    f << "}\n";
  }

  std::cout << "saved_calibration_dir=" << paths.out_dir << "\n";
  std::cout << "saved_diagnostics_csv="
            << (paths.out_dir / "prior_diagnostics.csv") << "\n";
  std::cout << "saved_bank_theta_csv="
            << (paths.out_dir / "bank_calibration_theta.csv") << "\n";
  std::cout << "h0=" << cal.h0 << "\n";
  return 0;
}
