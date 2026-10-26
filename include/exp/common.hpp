#pragma once

// Small helpers shared by the experiment drivers.

#include <cmath>
#include <filesystem>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace expu {

// Comma-separated integers, e.g. "40,20,10".
inline std::vector<int> parse_int_list(const std::string &csv) {
  std::vector<int> vals;
  std::stringstream ss(csv);
  std::string tok;
  while (std::getline(ss, tok, ',')) {
    if (!tok.empty()) {
      vals.push_back(std::stoi(tok));
    }
  }
  if (vals.empty()) {
    throw std::runtime_error("Empty integer list");
  }
  return vals;
}

inline void ensure_parent_dir(const std::string &path) {
  const auto parent = std::filesystem::path(path).parent_path();
  if (!parent.empty()) {
    std::filesystem::create_directories(parent);
  }
}

inline double euclidean_distance(const std::vector<double> &a,
                                 const std::vector<double> &b) {
  if (a.size() != b.size()) {
    throw std::runtime_error("Distance vectors must have equal size.");
  }
  double s = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const double d = a[i] - b[i];
    s += d * d;
  }
  return std::sqrt(s);
}

} // namespace expu
