#pragma once

// Output files written by the bank ABC-SMC drivers:
//   <out>/round_XX/particles.csv, <out>/round_XX/summary.json,
//   <out>/latest_round.json and <out>/round_summary.csv.

#include "abc/bank_abc_smc.hpp"

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace abc {

inline std::string pad2(int value) {
  std::ostringstream ss;
  ss << std::setw(2) << std::setfill('0') << value;
  return ss.str();
}

inline void write_particles_csv(const std::filesystem::path &path,
                                const std::vector<Particle> &particles,
                                const std::vector<BankParticleStats> &stats,
                                const std::vector<std::string> &param_names,
                                int bank_size) {
  std::ofstream f(path);
  if (!f) {
    throw std::runtime_error("Could not open particles CSV for writing: " +
                             path.string());
  }
  for (const auto &name : param_names) {
    f << name << ",";
  }
  f << "weight,rb_score,distance2,ess,r_p,free_energy,max_rho,"
       "rho_accepted_distance2\n";
  for (std::size_t i = 0; i < particles.size(); ++i) {
    for (double theta : particles[i].theta) {
      f << theta << ",";
    }
    const auto &st = stats[i];
    f << particles[i].weight << "," << st.rb_score << "," << st.distance2
      << "," << st.ess << "," << st.ess / static_cast<double>(bank_size)
      << "," << st.free_energy << "," << st.max_rho << ","
      << st.rho_accepted_distance2 << "\n";
  }
}

inline void write_round_summary_json(const std::filesystem::path &path,
                                     const BankRoundSummary &s,
                                     int bank_size) {
  std::ofstream f(path);
  if (!f) {
    throw std::runtime_error("Could not open round summary for writing: " +
                             path.string());
  }
  f << "{\n";
  f << "  \"round\": " << s.round << ",\n";
  f << "  \"h\": " << s.h << ",\n";
  f << "  \"h_next\": " << s.h_next << ",\n";
  f << "  \"particle_ess\": " << s.particle_ess << ",\n";
  f << "  \"round_wall_seconds\": " << s.round_wall_seconds << ",\n";
  f << "  \"n_proposed\": " << s.n_proposed << ",\n";
  f << "  \"round_paths\": " << s.round_paths << ",\n";
  f << "  \"cumulative_paths\": " << s.cumulative_paths << ",\n";
  f << "  \"acceptance_rate\": " << s.acceptance_rate << ",\n";
  f << "  \"parameter_guidance_active\": "
    << (s.parameter_guidance_active ? 1 : 0) << ",\n";
  f << "  \"parameter_guide_relative_ess\": "
    << s.parameter_guide_relative_ess << ",\n";
  f << "  \"bank_median_r_p\": "
    << s.bank_weighted_median_ess / static_cast<double>(bank_size) << ",\n";
  f << "  \"bank_median_free_energy\": " << s.bank_weighted_median_free_energy
    << "\n";
  f << "}\n";
}

inline void write_round_summary_csv(const std::filesystem::path &path,
                                    const BankABCSMCResult &result,
                                    const std::vector<std::string> &param_names,
                                    int bank_size) {
  std::ofstream f(path);
  if (!f) {
    throw std::runtime_error("Could not open round summary CSV for writing: " +
                             path.string());
  }
  f << "round,h,h_next,particle_ess,round_wall_seconds,n_proposed,"
       "round_paths,cumulative_paths,acceptance_rate,"
       "parameter_guidance_active,parameter_guide_relative_ess,";
  for (const auto &name : param_names) {
    f << "post_mean_" << name << ",";
  }
  for (const auto &name : param_names) {
    f << "post_sd_" << name << ",";
  }
  f << "bank_median_r_p,bank_median_free_energy\n";
  for (const auto &round : result.rounds) {
    const auto &s = round.summary;
    f << s.round << "," << s.h << "," << s.h_next << "," << s.particle_ess
      << "," << s.round_wall_seconds << "," << s.n_proposed << ","
      << s.round_paths << "," << s.cumulative_paths << ","
      << s.acceptance_rate << "," << (s.parameter_guidance_active ? 1 : 0)
      << "," << s.parameter_guide_relative_ess << ",";
    for (double value : s.posterior_mean) {
      f << value << ",";
    }
    for (double value : s.posterior_sd) {
      f << value << ",";
    }
    f << s.bank_weighted_median_ess / static_cast<double>(bank_size) << ","
      << s.bank_weighted_median_free_energy << "\n";
  }
}

// Writes one completed round (called from the round callback, so partial runs
// keep every finished round on disk).
inline void write_round_files(const std::filesystem::path &out_dir,
                              const BankRoundResult &round,
                              const std::vector<std::string> &param_names,
                              int bank_size) {
  const auto round_dir = out_dir / ("round_" + pad2(round.summary.round));
  std::filesystem::create_directories(round_dir);
  write_particles_csv(round_dir / "particles.csv", round.particles,
                      round.stats, param_names, bank_size);
  write_round_summary_json(round_dir / "summary.json", round.summary,
                           bank_size);
  write_round_summary_json(out_dir / "latest_round.json", round.summary,
                           bank_size);
}

} // namespace abc
