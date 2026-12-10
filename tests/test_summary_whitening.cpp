#include "abc/summary_io.hpp"
#include "reference/summary_whitening_before_eigen.hpp"
#include <cassert>
#include <iterator>

std::string bytes(const std::filesystem::path &path) {
  std::ifstream input(path, std::ios::binary);
  return {std::istreambuf_iterator<char>(input), {}};
}

int main() {
  const auto directory = std::filesystem::temp_directory_path() / "tiltedsbi_whitening_test";
  std::filesystem::create_directories(directory);
  for (int dimension = 1; dimension <= 8; ++dimension) {
    Eigen::MatrixXd summaries(100, dimension);
    whitening_reference::Matrix old_summaries(100, dimension);
    std::mt19937_64 random(341 + dimension);
    std::normal_distribution<double> normal;
    for (int i = 0; i < 100; ++i)
      for (int j = 0; j < dimension; ++j)
        summaries(i,j) = old_summaries(i,j) = normal(random) + j;
    for (bool diagonal : {false, true}) {
      const auto fitted = abc::fit_summary_whitening(summaries, 1e-8, diagonal);
      const auto old_mean = whitening_reference::mean_rows(old_summaries);
      auto old_factor = whitening_reference::covariance_rows(old_summaries, old_mean, 1e-8);
      if (diagonal)
        for (int i = 0; i < dimension; ++i)
          for (int j = 0; j < dimension; ++j)
            if (i != j) old_factor(i,j) = 0.;
      assert(whitening_reference::cholesky_inplace(old_factor.data, dimension));
      for (int i = 0; i < dimension; ++i) {
        assert(std::abs(fitted.mean[i]-old_mean[i]) < 1e-12);
        for (int j = 0; j < dimension; ++j)
          assert(std::abs(fitted.cholesky_factor(i,j)-old_factor(i,j)) < 1e-12);
      }
      const auto whitened = abc::whiten_rows(summaries, fitted.mean, fitted.cholesky_factor);
      const auto old_whitened = whitening_reference::whiten_rows(old_summaries, old_mean, old_factor);
      Eigen::VectorXd observed = summaries.row(0).transpose();
      const auto whitened_observed = abc::whiten_one(observed, fitted.mean, fitted.cholesky_factor);
      std::vector<double> old_observed(dimension);
      for (int j = 0; j < dimension; ++j) old_observed[j] = old_whitened(0,j);
      const auto distances = abc::euclidean_q_rows(whitened, whitened_observed);
      const auto old_distances = whitening_reference::euclidean_q_rows(old_whitened, old_observed);
      for (int i = 0; i < 100; ++i) {
        assert(std::abs(distances[i]-old_distances[i]) < 1e-10);
        for (int j = 0; j < dimension; ++j)
          assert(std::abs(whitened(i,j)-old_whitened(i,j)) < 1e-12);
      }
    }
    // Independent check: unregularized whitened data have unit sample covariance.
    const auto fit = abc::fit_summary_whitening(summaries);
    const auto z = abc::whiten_rows(summaries, fit.mean, fit.cholesky_factor);
    assert(z.colwise().mean().norm() < 1e-12);
    assert((z.transpose()*z/99. - Eigen::MatrixXd::Identity(dimension,dimension)).norm() < 1e-11);
    abc::save_whitening(directory, fit);
    const auto loaded = abc::load_whitening(directory);
    assert(loaded.mean == fit.mean && loaded.cholesky_factor == fit.cholesky_factor);
    // A non-square fixture catches accidental column-major serialization.
    abc::write_matrix_bin(directory / "new.bin", summaries);
    whitening_reference::write_matrix_bin(directory / "old.bin", old_summaries);
    assert(bytes(directory / "new.bin") == bytes(directory / "old.bin"));
    assert(abc::read_matrix_bin(directory / "old.bin") == summaries);
  }
  // Legacy complete calibration files can still carry a non-identity distance metric.
  whitening_reference::CalibrationData original;
  original.mu_ref = {1., 2.}; original.z_obs = {0.5, -0.5};
  original.chol = whitening_reference::Matrix(2,2);
  original.R = whitening_reference::Matrix(2,2);
  original.chol(0,0)=2.; original.chol(1,1)=3.; original.chol(1,0)=0.5;
  original.R(0,0)=2.; original.R(1,1)=3.; original.R(0,1)=original.R(1,0)=0.25;
  original.guide_R = original.R;
  original.h0=1.5; original.c_selected=0.25; original.summary_dim=2;
  whitening_reference::save_calibration(directory / "legacy", original, {0.25}, "", "", "", "", "", "");
  auto restored = abc::load_calibration(directory / "legacy");
  assert(restored.mu_ref[1]==2. && restored.z_obs[0]==0.5 && restored.chol(1,0)==0.5);
  assert((restored.R * restored.R_inv - Eigen::MatrixXd::Identity(2,2)).norm() < 1e-12);
  abc::save_calibration(directory / "current", restored, {0.25}, "", "", "", "", "", "");
  for (const auto *name : {"mu_ref.bin", "chol.bin", "R.bin", "guide_R.bin", "z_obs.bin", "summary.json"})
    assert(bytes(directory / "legacy" / name)==bytes(directory / "current" / name));
  // Old parameter tables were row-major float arrays, not double matrices.
  {
    std::ofstream out(directory / "theta.bin", std::ios::binary);
    const std::uint64_t shape[] = {2,3}; const float values[] = {1,2,3,4,5,6};
    out.write(reinterpret_cast<const char*>(shape),sizeof(shape));
    out.write(reinterpret_cast<const char*>(values),sizeof(values));
  }
  const auto parameters = abc::read_theta_bin(directory / "theta.bin");
  assert(parameters.rows()==2 && parameters.cols()==3 && parameters(1,0)==4 && parameters(0,2)==3);
#ifdef USE_TORCH
  // End-to-end file -> network -> summaries -> whitening, without training.
  torch::jit::Module model("test_summary");
  model.define(R"JIT(
    def forward(self, x):
      return torch.mean(x, dim=2)
  )JIT");
  model.save((directory / "network.pt").string());
  const std::uint64_t shape[] = {8,2,3};
  float trajectories[48];
  Eigen::MatrixXd expected_summaries(8,2);
  for(int n=0;n<8;++n)
    for(int d=0;d<2;++d) {
      expected_summaries(n,d) = d ? n*n+1 : n+1;
      for(int t=0;t<3;++t) trajectories[n*6+d*3+t]=expected_summaries(n,d);
    }
  {
    std::ofstream out(directory / "paths.bin",std::ios::binary);
    out.write(reinterpret_cast<const char*>(shape),sizeof(shape));
    out.write(reinterpret_cast<const char*>(trajectories),sizeof(trajectories));
  }
  const auto pipeline = abc::fit_summary_whitening_from_files(directory / "paths.bin",directory / "network.pt");
  const auto expected = abc::fit_summary_whitening(expected_summaries);
  assert(pipeline.mean.isApprox(expected.mean,1e-12));
  assert(pipeline.cholesky_factor.isApprox(expected.cholesky_factor,1e-12));
#endif
  std::filesystem::remove_all(directory);
}
