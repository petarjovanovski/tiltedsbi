#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

namespace sim {

struct BrownianNoise {
  int number_of_noise_channels = 0;
  std::mt19937_64 generator;
  std::normal_distribution<double> standard_normal{0.0, 1.0};
  double full_step_sd = 0.0;
  double half_step_sd = 0.0;
  bool step_size_is_set = false;

  BrownianNoise(int number_of_noise_channels_, uint64_t seed)
      : number_of_noise_channels(number_of_noise_channels_), generator(seed) {
    if (number_of_noise_channels <= 0)
      throw std::runtime_error(
          "BrownianNoise: number_of_noise_channels must be > 0");
  }

  inline void set_step_size(double step_size) {
    if (!(step_size > 0.0))
      throw std::runtime_error("BrownianNoise: step_size must be > 0");
    full_step_sd = std::sqrt(step_size);
    half_step_sd = std::sqrt(0.5 * step_size);
    step_size_is_set = true;
  }

  inline void next_full(double *increments) {
    if (!step_size_is_set)
      throw std::runtime_error(
          "BrownianNoise: call set_step_size(step_size) before next_full");
    for (int channel = 0; channel < number_of_noise_channels; ++channel)
      increments[channel] = full_step_sd * standard_normal(generator);
  }

  inline void next_halves(double *increments) {
    if (!step_size_is_set)
      throw std::runtime_error(
          "BrownianNoise: call set_step_size(step_size) before next_halves");
    for (int channel = 0; channel < 2 * number_of_noise_channels; ++channel)
      increments[channel] = half_step_sd * standard_normal(generator);
  }
};

inline std::vector<double>
generate_base_half_increments(int number_of_noise_channels,
                              int number_of_fine_increments,
                              double fine_step_size, uint64_t seed) {
  if (number_of_noise_channels <= 0)
    throw std::runtime_error(
        "generate_base_half_increments: number_of_noise_channels must be > 0");
  if (number_of_fine_increments <= 0)
    throw std::runtime_error(
        "generate_base_half_increments: number_of_fine_increments must be > 0");
  if (!(fine_step_size > 0.0))
    throw std::runtime_error(
        "generate_base_half_increments: fine_step_size must be > 0");

  std::mt19937_64 generator(seed);
  std::normal_distribution<double> standard_normal(0.0, 1.0);
  const double increment_sd = std::sqrt(fine_step_size);

  std::vector<double> fine_increments((size_t)number_of_fine_increments *
                                      (size_t)number_of_noise_channels);
  for (int increment_index = 0; increment_index < number_of_fine_increments;
       ++increment_index) {
    const size_t offset =
        (size_t)increment_index * (size_t)number_of_noise_channels;
    for (int channel = 0; channel < number_of_noise_channels; ++channel)
      fine_increments[offset + (size_t)channel] =
          increment_sd * standard_normal(generator);
  }
  return fine_increments;
}

struct StoredBrownianNoise {
  int number_of_noise_channels = 0;
  int number_of_fine_increments = 0;
  std::vector<double> fine_increments;
  int fine_increments_per_half_step = 1;
  int next_increment_index = 0;

  StoredBrownianNoise(int number_of_noise_channels_,
                      std::vector<double> stored_increments)
      : number_of_noise_channels(number_of_noise_channels_),
        fine_increments(std::move(stored_increments)) {
    if (number_of_noise_channels <= 0)
      throw std::runtime_error(
          "StoredBrownianNoise: number_of_noise_channels must be > 0");
    if (fine_increments.empty())
      throw std::runtime_error(
          "StoredBrownianNoise: fine_increments increments empty");
    if (fine_increments.size() % (size_t)number_of_noise_channels != 0)
      throw std::runtime_error("StoredBrownianNoise: fine_increments.size() "
                               "not divisible by number_of_noise_channels");
    number_of_fine_increments =
        (int)(fine_increments.size() / (size_t)number_of_noise_channels);
    if (number_of_fine_increments <= 0)
      throw std::runtime_error(
          "StoredBrownianNoise: number_of_fine_increments must be > 0");
  }

  void reset() { next_increment_index = 0; }

  // Stored increments already include their time scaling. Coarsening is set
  // by set_coarsening_factor; never rescale the stored path here.
  inline void set_step_size(double) {}

  void set_coarsening_factor(int factor) {
    if (factor <= 0)
      throw std::runtime_error(
          "StoredBrownianNoise: fine_increments_per_half_step must be > 0");
    if (factor > number_of_fine_increments / 2)
      throw std::runtime_error(
          "StoredBrownianNoise: fine_increments_per_half_step too large for "
          "stored path");
    fine_increments_per_half_step = factor;
    next_increment_index = 0;
  }

  void next_halves(double *increments) {
    next_halves(increments, increments + number_of_noise_channels);
  }

  void next_halves(double *first_half, double *second_half) {
    const int required_increments = 2 * fine_increments_per_half_step;
    if (next_increment_index + required_increments > number_of_fine_increments)
      throw std::runtime_error(
          "StoredBrownianNoise: path exhausted in next_halves");

    for (int channel = 0; channel < number_of_noise_channels; ++channel) {
      first_half[channel] = 0.0;
      second_half[channel] = 0.0;
    }
    for (int block_index = 0; block_index < fine_increments_per_half_step;
         ++block_index) {
      const size_t offset = (size_t)(next_increment_index + block_index) *
                            (size_t)number_of_noise_channels;
      for (int channel = 0; channel < number_of_noise_channels; ++channel)
        first_half[channel] += fine_increments[offset + (size_t)channel];
    }
    for (int block_index = 0; block_index < fine_increments_per_half_step;
         ++block_index) {
      const size_t offset =
          (size_t)(next_increment_index + fine_increments_per_half_step +
                   block_index) *
          (size_t)number_of_noise_channels;
      for (int channel = 0; channel < number_of_noise_channels; ++channel)
        second_half[channel] += fine_increments[offset + (size_t)channel];
    }
    next_increment_index += required_increments;
  }

  void next_full(double *increments) {
    const int required_increments = 2 * fine_increments_per_half_step;
    if (next_increment_index + required_increments > number_of_fine_increments)
      throw std::runtime_error(
          "StoredBrownianNoise: path exhausted in next_full");

    for (int channel = 0; channel < number_of_noise_channels; ++channel)
      increments[channel] = 0.0;
    for (int block_index = 0; block_index < required_increments;
         ++block_index) {
      const size_t offset = (size_t)(next_increment_index + block_index) *
                            (size_t)number_of_noise_channels;
      for (int channel = 0; channel < number_of_noise_channels; ++channel)
        increments[channel] += fine_increments[offset + (size_t)channel];
    }
    next_increment_index += required_increments;
  }
};

} // namespace sim