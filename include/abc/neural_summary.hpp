#pragma once

#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef USE_TORCH
#include <torch/script.h>
#endif

namespace abc {

struct TrajectoryBatch {
  std::size_t n = 0;
  std::size_t d = 0;
  std::size_t l = 0;
  std::vector<float> data;
};

#ifdef USE_TORCH
struct NeuralSummary {
  torch::jit::script::Module model;
  int observation_dimension = 0;
  int number_of_timepoints = 0;

  NeuralSummary() = default;

  void load(const std::string &path, int obs_dimension, int timepoints) {
    model = torch::jit::load(path);
    model.eval();
    observation_dimension = obs_dimension;
    number_of_timepoints = timepoints;
  }

  std::vector<double> operator()(const std::vector<double> &trajectory) {
    const int length = number_of_timepoints;
    const int dimension = observation_dimension;

    const std::size_t expected_size =
        static_cast<std::size_t>(dimension) * static_cast<std::size_t>(length);
    if (trajectory.size() != expected_size) {
      throw std::runtime_error("NeuralSummary: trajectory length mismatch");
    }

    auto tensor = torch::zeros({1, dimension, length}, torch::kFloat32);
    auto input_values = tensor.accessor<float, 3>();
    for (int d = 0; d < dimension; ++d) {
      for (int t = 0; t < length; ++t) {
        input_values[0][d][t] = static_cast<float>(trajectory[d * length + t]);
      }
    }

    torch::NoGradGuard no_grad;
    auto output = model.forward({tensor}).toTensor();
    auto output_values = output.accessor<float, 2>();
    const int summary_dimension = output.size(1);
    std::vector<double> result(summary_dimension);
    for (int i = 0; i < summary_dimension; ++i) {
      result[i] = static_cast<double>(output_values[0][i]);
    }
    return result;
  }
};
#endif

inline void preprocess_paths(TrajectoryBatch &x, bool log_input,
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
inline Eigen::MatrixXd summarize_paths(NeuralSummary &summary,
                                       const TrajectoryBatch &x,
                                       std::size_t batch_size = 512) {
  if (x.n == 0 || x.d == 0 || x.l == 0) {
    return Eigen::MatrixXd();
  }
  Eigen::MatrixXd out;
  std::size_t offset = 0;
  while (offset < x.n) {
    const std::size_t batch = std::min(batch_size, x.n - offset);
    auto tensor = torch::from_blob(
        const_cast<float *>(x.data.data() + offset * x.d * x.l),
        {static_cast<long>(batch), static_cast<long>(x.d),
         static_cast<long>(x.l)},
        torch::TensorOptions().dtype(torch::kFloat32));
    torch::NoGradGuard no_grad;
    auto y =
        summary.model.forward({tensor}).toTensor().to(torch::kCPU).contiguous();
    if (out.rows() == 0) {
      out.resize(x.n, y.size(1));
    }
    auto acc = y.accessor<float, 2>();
    for (std::size_t i = 0; i < batch; ++i) {
      for (std::size_t j = 0; j < out.cols(); ++j) {
        out(offset + i, j) = static_cast<double>(acc[i][j]);
      }
    }
    offset += batch;
  }
  return out;
}
#endif

} // namespace abc
