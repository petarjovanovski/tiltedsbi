#include "abc/gaussian_calibration.hpp"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

// PARAM_DIM is read from lightning/metadata.json at runtime

struct Paths {
  std::filesystem::path lightning_metadata;
  std::filesystem::path obs_csv;
  std::filesystem::path out_dir;
};

Paths resolve_paths(const std::filesystem::path &data_dir,
                    const std::string &metadata_raw,
                    const std::string &obs_csv_raw,
                    const std::string &out_dir_raw) {
  Paths out;
  out.lightning_metadata =
      metadata_raw.empty() ? (data_dir / "lightning" / "metadata.json")
                           : std::filesystem::path(metadata_raw);
  if (obs_csv_raw.empty()) {
    const auto meta_text = abc::read_text_file(data_dir / "metadata.json");
    const auto obs_str = abc::json_string(meta_text, "observed_csv");
    out.obs_csv =
        obs_str.empty()
            ? (data_dir / "repressilator_observed_partial_A40.csv")
            : abc::resolve_path(data_dir, obs_str);
  } else {
    out.obs_csv = std::filesystem::path(obs_csv_raw);
  }
  out.out_dir = out_dir_raw.empty() ? (data_dir / "gaussian_calibration")
                                    : std::filesystem::path(out_dir_raw);
  return out;
}

// Read observed channels from repressilator CSV.
// obs_dim=3: reads yP1,yP2,yP3; obs_dim=6: reads yM1,yP1,yM2,yP2,yM3,yP3.
// Returns flat [ch0_0..ch0_L, ch1_0..ch1_L, ...] matching x_bin layout.
std::vector<double>
read_rep_observed_csv(const std::filesystem::path &path, int obs_dim) {
  const char *col_names_3[] = {"yP1", "yP2", "yP3"};
  const char *col_names_6[] = {"yM1", "yP1", "yM2", "yP2", "yM3", "yP3"};
  const char **col_names = (obs_dim == 6) ? col_names_6 : col_names_3;

  std::ifstream f(path);
  if (!f)
    throw std::runtime_error("Could not open observed CSV: " + path.string());
  std::string line;
  if (!std::getline(f, line))
    throw std::runtime_error("Empty observed CSV: " + path.string());
  std::vector<std::string> header;
  {
    std::stringstream ss(line);
    std::string tok;
    while (std::getline(ss, tok, ','))
      header.push_back(tok);
  }
  std::vector<int> idx(obs_dim, -1);
  for (int i = 0; i < static_cast<int>(header.size()); ++i)
    for (int k = 0; k < obs_dim; ++k)
      if (header[i] == col_names[k])
        idx[k] = i;
  for (int k = 0; k < obs_dim; ++k)
    if (idx[k] < 0)
      throw std::runtime_error(std::string("Observed CSV missing column: ") +
                               col_names[k]);
  const int max_idx = *std::max_element(idx.begin(), idx.end());
  std::vector<std::vector<double>> ch(obs_dim);
  while (std::getline(f, line)) {
    if (line.empty()) continue;
    std::stringstream ss(line);
    std::string tok;
    std::vector<std::string> row;
    while (std::getline(ss, tok, ','))
      row.push_back(tok);
    if (static_cast<int>(row.size()) <= max_idx) continue;
    for (int k = 0; k < obs_dim; ++k)
      ch[k].push_back(std::stod(row[idx[k]]));
  }
  const std::size_t L = ch[0].size();
  std::vector<double> y(static_cast<std::size_t>(obs_dim) * L);
  for (int k = 0; k < obs_dim; ++k)
    for (std::size_t t = 0; t < L; ++t)
      y[static_cast<std::size_t>(k) * L + t] = ch[k][t];
  return y;
}

void print_usage() {
  std::cerr
      << "Usage: rep_calibrate_gaussian --data-dir <path> "
         "[--metadata <path>] [--obs-csv <path>] [--out-dir <path>] "
         "[--ridge <float>] [--h-quantile <float>] [--subset-frac <float>] "
         "[--bank-n <int>]\n";
}

} // namespace

int main(int argc, char **argv) {
#ifndef USE_TORCH
  throw std::runtime_error(
      "rep_calibrate_gaussian requires building with -DUSE_TORCH=ON");
#else
  std::string data_dir_raw;
  std::string metadata_raw;
  std::string obs_csv_raw;
  std::string out_dir_raw;
  double ridge = 1e-6;
  double h_quantile = 0.5;
  double subset_frac = 0.1;
  int bank_n = 500;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--data-dir" && i + 1 < argc) {
      data_dir_raw = argv[++i];
    } else if (arg == "--metadata" && i + 1 < argc) {
      metadata_raw = argv[++i];
    } else if (arg == "--obs-csv" && i + 1 < argc) {
      obs_csv_raw = argv[++i];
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
  if (!(ridge > 0.0))
    throw std::runtime_error("--ridge must be > 0");
  if (!(h_quantile > 0.0 && h_quantile < 1.0))
    throw std::runtime_error("--h-quantile must satisfy 0 < q < 1");
  if (!(subset_frac > 0.0 && subset_frac < 0.5))
    throw std::runtime_error("--subset-frac must satisfy 0 < frac < 0.5");
  if (bank_n <= 0)
    throw std::runtime_error("--bank-n must be > 0");

  const auto data_dir = std::filesystem::path(data_dir_raw);
  const auto paths =
      resolve_paths(data_dir, metadata_raw, obs_csv_raw, out_dir_raw);
  const auto meta = abc::load_dataset_metadata(paths.lightning_metadata);
  abc::Tensor3f x_ref = abc::read_x_bin(meta.x_bin);
  const abc::ThetaTable th_ref = abc::read_theta_bin(meta.theta_bin);
  if (th_ref.n != x_ref.n)
    throw std::runtime_error("x/theta sample count mismatch");
  const int param_dim = meta.param_dim > 0 ? meta.param_dim : 4;
  if (static_cast<int>(th_ref.p) != param_dim)
    throw std::runtime_error("theta bin P=" + std::to_string(th_ref.p) +
                             " does not match metadata param_dim=" + std::to_string(param_dim));

  abc::preprocess_paths(x_ref, meta.log_input, meta.clip_input_max);
  abc::NeuralSummary summary;
  summary.load(meta.torchscript.string(), static_cast<int>(x_ref.d),
               static_cast<int>(x_ref.l));
  const abc::Matrix s_ref = abc::summarize_paths(summary, x_ref);

  const int obs_dim = static_cast<int>(x_ref.d);
  const auto y_obs = read_rep_observed_csv(paths.obs_csv, obs_dim);
  abc::Tensor3f obs_tensor;
  obs_tensor.n = 1;
  obs_tensor.d = x_ref.d;
  obs_tensor.l = y_obs.size() / obs_dim;
  obs_tensor.data.resize(y_obs.size());
  for (std::size_t i = 0; i < y_obs.size(); ++i)
    obs_tensor.data[i] = static_cast<float>(y_obs[i]);
  abc::preprocess_paths(obs_tensor, meta.log_input, meta.clip_input_max);
  const abc::Matrix s_obs_mat = abc::summarize_paths(summary, obs_tensor);
  std::vector<double> s_obs(s_obs_mat.cols, 0.0);
  for (std::size_t j = 0; j < s_obs_mat.cols; ++j)
    s_obs[j] = s_obs_mat(0, j);

  abc::CalibrationData cal;
  cal.summary_dim = s_ref.cols;
  cal.mu_ref = abc::mean_rows(s_ref);
  abc::Matrix cov = abc::covariance_rows(s_ref, cal.mu_ref, ridge);
  abc::Matrix chol = cov;
  if (!abc::cholesky_inplace(chol.data, static_cast<int>(chol.rows)))
    throw std::runtime_error("Whitening covariance is not SPD");
  cal.chol = chol;
  const abc::Matrix z_ref = abc::whiten_rows(s_ref, cal.mu_ref, cal.chol);
  cal.z_obs = abc::whiten_one(s_obs, cal.mu_ref, cal.chol);
  cal.R = abc::identity_matrix(cal.summary_dim);
  cal.R_inv = abc::identity_matrix(cal.summary_dim);

  std::vector<double> D(x_ref.n, 0.0);
  for (std::size_t i = 0; i < z_ref.rows; ++i) {
    double s = 0.0;
    for (std::size_t j = 0; j < z_ref.cols; ++j) {
      const double d = z_ref(i, j) - cal.z_obs[j];
      s += d * d;
    }
    D[i] = s;
  }
  cal.h0 = abc::choose_h(D, h_quantile);

  std::vector<std::size_t> order(D.size(), 0);
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(),
            [&](std::size_t a, std::size_t b) { return D[a] < D[b]; });
  const std::size_t subset_n = std::max<std::size_t>(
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
  abc::save_calibration(paths.out_dir, cal, {}, data_dir.string(),
                        meta.torchscript.string(),
                        paths.lightning_metadata.string(),
                        meta.x_bin.string(), meta.theta_bin.string(),
                        paths.obs_csv.string());

  const std::vector<std::string> pnames = (param_dim == 4)
      ? std::vector<std::string>{"alpha0","alpha","n","beta"}
      : (param_dim == 3)
      ? std::vector<std::string>{"alpha","n","beta"}
      : [&]{ std::vector<std::string> v; for(int k=0;k<param_dim;++k) v.push_back("p"+std::to_string(k)); return v; }();

  {
    std::ofstream f(paths.out_dir / "prior_diagnostics.csv");
    if (!f)
      throw std::runtime_error("Could not open prior_diagnostics.csv");
    for (const auto &pn : pnames) f << pn << ",";
    f << "D,kernel_h0,rank,rank_frac,subset,bank_subset\n";
    for (std::size_t rank = 0; rank < order.size(); ++rank) {
      const std::size_t i = order[rank];
      const double kh = std::exp(-D[i] / (2.0 * cal.h0 * cal.h0));
      std::string subset = "other";
      if (rank < subset_n)
        subset = "good";
      else if (rank >= mid_lo && rank < mid_lo + subset_n)
        subset = "medium";
      else if (rank >= bad_lo)
        subset = "bad";
      for (int k = 0; k < param_dim; ++k)
        f << static_cast<double>(th_ref.data[static_cast<std::size_t>(param_dim) * i + static_cast<std::size_t>(k)]) << ",";
      f << D[i] << "," << kh << "," << rank << ","
        << (static_cast<double>(rank) / static_cast<double>(order.size()))
        << "," << subset << "," << static_cast<int>(bank_subset_flag[i])
        << "\n";
    }
  }

  {
    std::ofstream f(paths.out_dir / "bank_calibration_theta.csv");
    if (!f)
      throw std::runtime_error("Could not open bank_calibration_theta.csv");
    for (const auto &pn : pnames) f << pn << ",";
    f << "D,kernel_h0,rank\n";
    for (std::size_t rank = 0; rank < order.size(); ++rank) {
      const std::size_t i = order[rank];
      if (!bank_subset_flag[i])
        continue;
      const double kh = std::exp(-D[i] / (2.0 * cal.h0 * cal.h0));
      for (int k = 0; k < param_dim; ++k)
        f << static_cast<double>(th_ref.data[static_cast<std::size_t>(param_dim) * i + static_cast<std::size_t>(k)]) << ",";
      f << D[i] << "," << kh << "," << rank << "\n";
    }
  }

  {
    std::ofstream f(paths.out_dir / "summary.json");
    if (!f)
      throw std::runtime_error("Could not open summary.json");
    f << "{\n";
    f << "  \"data_dir\": \"" << data_dir.string() << "\",\n";
    f << "  \"metadata\": \"" << paths.lightning_metadata.string() << "\",\n";
    f << "  \"obs_csv\": \"" << paths.obs_csv.string() << "\",\n";
    f << "  \"x_bin\": \"" << meta.x_bin.string() << "\",\n";
    f << "  \"theta_bin\": \"" << meta.theta_bin.string() << "\",\n";
    f << "  \"model\": \"" << meta.torchscript.string() << "\",\n";
    f << "  \"n\": " << x_ref.n << ",\n";
    f << "  \"param_dim\": " << param_dim << ",\n";
    f << "  \"summary_dim\": " << cal.summary_dim << ",\n";
    f << "  \"ridge\": " << ridge << ",\n";
    f << "  \"h_quantile\": " << h_quantile << ",\n";
    f << "  \"subset_frac\": " << subset_frac << ",\n";
    f << "  \"subset_n\": " << subset_n << ",\n";
    f << "  \"bank_subset_n\": " << bank_subset_n << ",\n";
    f << "  \"h0\": " << cal.h0 << ",\n";
    f << "  \"distance\": \"globally_whitened_isotropic\"\n";
    f << "}\n";
  }

  std::cout << "saved_calibration_dir=" << paths.out_dir << "\n";
  std::cout << "h0=" << cal.h0 << "\n";
  return 0;
#endif
}
