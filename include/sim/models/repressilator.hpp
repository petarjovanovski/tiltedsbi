#pragma once
#include <algorithm>
#include <cmath>

namespace sim {

struct Repressilator {
  static constexpr int dim = 6;          // [M1, P1, M2, P2, M3, P3]
  static constexpr int n_reactions = 12; // 4 per gene

  // theta = [alpha0, alpha, K, n, beta, gamma]
  static inline double hill(double repressor_protein,
                            const double *parameters) {
    const double alpha0 = parameters[0];
    const double alpha = parameters[1];
    const double K = std::max(parameters[2], 1e-12);
    const double n_h = std::max(parameters[3], 1e-12);
    const double ratio = std::max(0.0, repressor_protein) / K;
    const double powered_ratio = std::pow(ratio, n_h);
    return alpha0 + alpha / (1.0 + powered_ratio);
  }

  static inline int protein_index_for_mrna(int mrna_component) {
    // MATLAB/BCRN convention:
    // M1 <- P3, M2 <- P1, M3 <- P2
    if (mrna_component == 0)
      return 5;
    if (mrna_component == 2)
      return 1;
    return 3;
  }

  static inline void component_params(int component, const double *state,
                                      const double *parameters, double &alpha,
                                      double &beta, double &gamma,
                                      double &delta) {
    const double beta_rate = parameters[4];
    const double gamma_rate = parameters[5];

    if ((component % 2) == 0) {
      const int repressor_index = protein_index_for_mrna(component);
      const double transcription_rate =
          hill(state[repressor_index], parameters);
      alpha = transcription_rate;
      beta = -gamma_rate;
      gamma = transcription_rate;
      delta = gamma_rate;
      return;
    }

    const int mrna_index = component - 1;
    const double mrna = std::max(0.0, state[mrna_index]);
    alpha = beta_rate * mrna;
    beta = -beta_rate;
    gamma = beta_rate * mrna;
    delta = beta_rate;
  }

  static inline int gene_id_from_component(int component) {
    if (component <= 1)
      return 0;
    if (component <= 3)
      return 1;
    return 2;
  }

  static inline double aggregate_dB(int component, const double *state,
                                    const double *parameters,
                                    const double *brownian_increments) {
    const int gene_index = gene_id_from_component(component);
    const int transcription_reaction = 4 * gene_index + 0;
    const int translation_reaction = 4 * gene_index + 1;
    const int protein_degradation_reaction = 4 * gene_index + 2;
    const int mrna_degradation_reaction = 4 * gene_index + 3;
    const double beta_rate = parameters[4];
    const double gamma_rate = parameters[5];

    if ((component % 2) == 0) {
      const int repressor_index = protein_index_for_mrna(component);
      const double mrna = std::max(0.0, state[component]);
      const double transcription_rate =
          hill(state[repressor_index], parameters);
      const double transcription_propensity = transcription_rate;
      const double mrna_degradation_propensity = gamma_rate * mrna;
      const double normalization = std::sqrt(std::max(
          0.0, transcription_propensity + mrna_degradation_propensity));
      if (normalization < 1e-30) {
        return 0.0;
      }
      return (std::sqrt(transcription_propensity) *
                  brownian_increments[transcription_reaction] -
              std::sqrt(mrna_degradation_propensity) *
                  brownian_increments[mrna_degradation_reaction]) /
             normalization;
    }

    const int mrna_index = component - 1;
    const double mrna = std::max(0.0, state[mrna_index]);
    const double protein = std::max(0.0, state[component]);
    const double translation_propensity = beta_rate * mrna;
    const double protein_degradation_propensity = beta_rate * protein;
    const double normalization = std::sqrt(
        std::max(0.0, translation_propensity + protein_degradation_propensity));
    if (normalization < 1e-30) {
      return 0.0;
    }
    return (std::sqrt(translation_propensity) *
                brownian_increments[translation_reaction] -
            std::sqrt(protein_degradation_propensity) *
                brownian_increments[protein_degradation_reaction]) /
           normalization;
  }

  static inline void em_step(double *state, double step_size,
                             const double *brownian_increments,
                             const double *parameters) {
    const double beta_rate = parameters[4];
    const double gamma_rate = parameters[5];

    const double m1 = std::max(0.0, state[0]), p1 = std::max(0.0, state[1]);
    const double m2 = std::max(0.0, state[2]), p2 = std::max(0.0, state[3]);
    const double m3 = std::max(0.0, state[4]), p3 = std::max(0.0, state[5]);

    const double transcription_rate_1 = hill(p3, parameters);
    const double transcription_rate_2 = hill(p1, parameters);
    const double transcription_rate_3 = hill(p2, parameters);

    const double transcription_propensity_1 = transcription_rate_1,
                 translation_propensity_1 = beta_rate * m1,
                 protein_degradation_propensity_1 = beta_rate * p1,
                 mrna_degradation_propensity_1 = gamma_rate * m1;
    const double transcription_propensity_2 = transcription_rate_2,
                 translation_propensity_2 = beta_rate * m2,
                 protein_degradation_propensity_2 = beta_rate * p2,
                 mrna_degradation_propensity_2 = gamma_rate * m2;
    const double transcription_propensity_3 = transcription_rate_3,
                 translation_propensity_3 = beta_rate * m3,
                 protein_degradation_propensity_3 = beta_rate * p3,
                 mrna_degradation_propensity_3 = gamma_rate * m3;

    state[0] = m1 +
               (transcription_propensity_1 - mrna_degradation_propensity_1) *
                   step_size +
               std::sqrt(std::max(0.0, transcription_propensity_1)) *
                   brownian_increments[0] -
               std::sqrt(std::max(0.0, mrna_degradation_propensity_1)) *
                   brownian_increments[3];
    state[1] = p1 +
               (translation_propensity_1 - protein_degradation_propensity_1) *
                   step_size +
               std::sqrt(std::max(0.0, translation_propensity_1)) *
                   brownian_increments[1] -
               std::sqrt(std::max(0.0, protein_degradation_propensity_1)) *
                   brownian_increments[2];

    state[2] = m2 +
               (transcription_propensity_2 - mrna_degradation_propensity_2) *
                   step_size +
               std::sqrt(std::max(0.0, transcription_propensity_2)) *
                   brownian_increments[4] -
               std::sqrt(std::max(0.0, mrna_degradation_propensity_2)) *
                   brownian_increments[7];
    state[3] = p2 +
               (translation_propensity_2 - protein_degradation_propensity_2) *
                   step_size +
               std::sqrt(std::max(0.0, translation_propensity_2)) *
                   brownian_increments[5] -
               std::sqrt(std::max(0.0, protein_degradation_propensity_2)) *
                   brownian_increments[6];

    state[4] = m3 +
               (transcription_propensity_3 - mrna_degradation_propensity_3) *
                   step_size +
               std::sqrt(std::max(0.0, transcription_propensity_3)) *
                   brownian_increments[8] -
               std::sqrt(std::max(0.0, mrna_degradation_propensity_3)) *
                   brownian_increments[11];
    state[5] = p3 +
               (translation_propensity_3 - protein_degradation_propensity_3) *
                   step_size +
               std::sqrt(std::max(0.0, translation_propensity_3)) *
                   brownian_increments[9] -
               std::sqrt(std::max(0.0, protein_degradation_propensity_3)) *
                   brownian_increments[10];

    for (int component = 0; component < dim; ++component) {
      state[component] = std::max(0.0, state[component]);
    }
  }
};

} // namespace sim
