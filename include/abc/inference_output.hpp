#pragma once

// Output files written by the ABC-SMC drivers:
//   <out>/round_XX/particles.csv, <out>/round_XX/summary.json,
//   <out>/latest_round.json and <out>/round_summary.csv.

#include "abc/abc_smc.hpp"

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
                                const std::vector<ParticleDiagnostics> &stats,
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
    for (double theta : particles[i].inferred_parameters) {
      f << theta << ",";
    }
    const auto &st = stats[i];
    f << particles[i].weight << "," << st.likelihood << ","
      << st.mean_accepted_squared_distance << "," << st.summary_ess << ","
      << st.summary_ess / static_cast<double>(bank_size) << ","
      << st.free_energy << "," << st.max_rho << ","
      << st.tilted_accepted_squared_distance << "\n";
  }
}

inline void write_round_summary_json(const std::filesystem::path &path,
                                     const RoundSummary &s) {
  std::ofstream f(path);
  if (!f) {
    throw std::runtime_error("Could not open round summary for writing: " +
                             path.string());
  }
  f << "{\n";
  f << "  \"round\": " << s.round << ",\n";
  f << "  \"threshold\": " << s.threshold << ",\n";
  f << "  \"next_threshold\": " << s.next_threshold << ",\n";
  f << "  \"particle_ess\": " << s.particle_ess << ",\n";
  f << "  \"round_wall_seconds\": " << s.round_wall_seconds << ",\n";
  f << "  \"number_of_proposals\": " << s.number_of_proposals << ",\n";
  f << "  \"round_simulations\": " << s.round_simulations << ",\n";
  f << "  \"cumulative_simulations\": " << s.cumulative_simulations << ",\n";
  f << "  \"acceptance_rate\": " << s.acceptance_rate << ",\n";
  f << "  \"parameter_guidance_active\": "
    << (s.parameter_guidance_active ? 1 : 0) << ",\n";
  f << "  \"parameter_guide_relative_ess\": " << s.parameter_guide_relative_ess
    << "\n";
  f << "}\n";
}

inline void
write_round_summary_csv(const std::filesystem::path &path,
                        const InferenceResult &result,
                        const std::vector<std::string> &param_names) {
  std::ofstream f(path);
  if (!f) {
    throw std::runtime_error("Could not open round summary CSV for writing: " +
                             path.string());
  }
  f << "round,threshold,next_threshold,particle_ess,round_wall_seconds,number_"
       "of_proposals,"
       "round_simulations,cumulative_simulations,acceptance_rate,"
       "parameter_guidance_active,parameter_guide_relative_ess";
  for (const auto &name : param_names) {
    f << ",post_mean_" << name;
  }
  for (const auto &name : param_names) {
    f << ",post_sd_" << name;
  }
  f << "\n";
  for (const auto &round : result.rounds) {
    const auto &s = round.summary;
    f << s.round << "," << s.threshold << "," << s.next_threshold << ","
      << s.particle_ess << "," << s.round_wall_seconds << ","
      << s.number_of_proposals << "," << s.round_simulations << ","
      << s.cumulative_simulations << "," << s.acceptance_rate << ","
      << (s.parameter_guidance_active ? 1 : 0) << ","
      << s.parameter_guide_relative_ess;
    for (double value : s.posterior_mean) {
      f << "," << value;
    }
    for (double value : s.posterior_sd) {
      f << "," << value;
    }
    f << "\n";
  }
}

// Writes one completed round (called from the round callback, so partial runs
// keep every finished round on disk).
inline void write_round_files(const std::filesystem::path &out_dir,
                              const RoundResult &round,
                              const std::vector<std::string> &param_names,
                              int bank_size) {
  const auto round_dir = out_dir / ("round_" + pad2(round.summary.round));
  std::filesystem::create_directories(round_dir);
  write_particles_csv(round_dir / "particles.csv", round.particles, round.stats,
                      param_names, bank_size);
  write_round_summary_json(round_dir / "summary.json", round.summary);
  write_round_summary_json(out_dir / "latest_round.json", round.summary);
}

} // namespace abc
