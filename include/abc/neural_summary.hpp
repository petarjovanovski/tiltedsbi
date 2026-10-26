#pragma once

#include <string>
#include <vector>

#ifdef USE_TORCH
#include <torch/script.h>
#endif

namespace abc {

#ifdef USE_TORCH
struct NeuralSummary {
  torch::jit::script::Module model;
  int n_obs_dims = 0;
  int n_timepoints = 0;

  NeuralSummary() = default;

  void load(const std::string &path, int obs_dims, int timepoints) {
    model = torch::jit::load(path);
    model.eval();
    n_obs_dims = obs_dims;
    n_timepoints = timepoints;
  }

  std::vector<double> operator()(const std::vector<double> &traj) {
    const int L = n_timepoints;
    const int D = n_obs_dims;

    auto tensor = torch::zeros({1, D, L}, torch::kFloat32);
    auto acc = tensor.accessor<float, 3>();
    for (int d = 0; d < D; ++d) {
      for (int t = 0; t < L; ++t) {
        acc[0][d][t] = static_cast<float>(traj[d * L + t]);
      }
    }

    torch::NoGradGuard no_grad;
    auto output = model.forward({tensor}).toTensor();
    auto out_acc = output.accessor<float, 2>();
    const int out_size = output.size(1);
    std::vector<double> result(out_size);
    for (int i = 0; i < out_size; ++i) {
      result[i] = static_cast<double>(out_acc[0][i]);
    }
    return result;
  }
};
#endif

} // namespace abc
