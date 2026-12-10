#include "sim/observation.hpp"
#include "utilities.hpp"
#include <cassert>
#include <limits>

int main() {
  const std::vector<double> trajectory = {10, 11, 12, 20, 21, 22, 30, 31, 32,
                                          40, 41, 42, 50, 51, 52, 60, 61, 62};
  const auto original = trajectory;
  assert(sim::observe_trajectory(trajectory, 6, {1, 3, 5}, 0., 42) ==
         std::vector<double>({20, 21, 22, 40, 41, 42, 60, 61, 62}));
  assert(sim::observe_trajectory(trajectory, 6, {5, 1}, 0., 42) ==
         std::vector<double>({60, 61, 62, 20, 21, 22}));
  assert(trajectory == original);

  // Compare to the former LV/repressilator loops, including seed mixing and
  // draw order.
  for (std::uint64_t seed : {42, 123}) {
    for (double sd : {0., 2.5, 5.}) {
      for (bool lv : {false, true}) {
        const std::vector<double> latent =
            lv ? std::vector<double>(trajectory.begin(), trajectory.begin() + 6)
               : trajectory;
        const std::vector<int> channels =
            lv ? std::vector<int>{0, 1} : std::vector<int>{1, 3, 5};
        const auto mixed_seed =
            util::splitmix64(seed ^ (lv ? 0xBC1D2A64ULL : 0x8A4F9B3DULL));
        const auto observed = sim::observe_trajectory(latent, lv ? 2 : 6,
                                                      channels, sd, mixed_seed);
        std::mt19937_64 generator(mixed_seed);
        std::normal_distribution<double> normal(0., sd > 0. ? sd : 1.);
        std::vector<double> expected(channels.size() * 3);
        for (std::size_t time = 0; time < 3; ++time)
          for (std::size_t component = 0; component < channels.size();
               ++component)
            expected[component * 3 + time] =
                latent[channels[component] * 3 + time] +
                (sd > 0. ? normal(generator) : 0.);
        // libstdc++ may round normal(0, sd) differently from sd * normal(0, 1).
        // Compare the equivalent formulations within floating-point precision;
        // repeated calls to our implementation must still match exactly below.
        for (std::size_t index = 0; index < observed.size(); ++index) {
          const double tolerance = 8.0 * std::numeric_limits<double>::epsilon() *
                                   (1.0 + std::abs(expected[index]));
          assert(std::abs(observed[index] - expected[index]) <= tolerance);
        }
        assert(observed == sim::observe_trajectory(latent, lv ? 2 : 6, channels,
                                                   sd, mixed_seed));
      }
    }
  }
  for (int bad_index : {-1, 6}) {
    bool caught = false;
    try {
      sim::observe_trajectory(trajectory, 6, {bad_index}, 0., 42);
    } catch (const std::runtime_error &) {
      caught = true;
    }
    assert(caught);
  }
  for (double bad_sd : {-1., std::numeric_limits<double>::quiet_NaN()}) {
    bool caught = false;
    try {
      sim::observe_trajectory(trajectory, 6, {1}, bad_sd, 42);
    } catch (const std::runtime_error &) {
      caught = true;
    }
    assert(caught);
  }
  bool caught = false;
  try {
    sim::observe_trajectory({1., 2., 3.}, 2, {0}, 0., 42);
  } catch (const std::runtime_error &) {
    caught = true;
  }
  assert(caught);
}
