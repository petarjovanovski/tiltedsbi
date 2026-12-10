# Symbolic CASR model construction

This optional tool takes symbolic propensities and stoichiometry, classifies each coordinate, and emits ordinary C++ coefficients and CLE model adapters. SymbolicC++ is used only by the generator. Existing handwritten models are unchanged.

Download and extract [SymbolicC++ 3.35](https://symboliccpp.sourceforge.net/). Its `headers` directory must contain `symbolicc++.h`. The upstream dependency is GPL-licensed and is not vendored or linked into numerical executables.

```bash
cmake -S . -B build-symbolic \
  -DBUILD_SYMBOLIC_MODELS=ON \
  -DSYMBOLICCXX_INCLUDE_DIR=/path/to/SymbolicC++/headers
cmake --build build-symbolic --target test_generated_models
ctest --test-dir build-symbolic -R generated_models --output-on-failure
```

The build writes four headers and `casr_report.txt` in `build-symbolic/generated_models/`. The numerical test deliberately has no SymbolicC++ include path. Without this optional flag the package builds normally without SymbolicC++.

## Interface

`sim/symbolic/casr_analysis.hpp` provides:

- `analyze_reactions(states, propensities, nu)`, where `nu[species][reaction]` is net stoichiometry. It assembles drift and diagonal diffusion variance and checks affine dependence on each coordinate.
- `analyze_equations(states, drifts, variances)` for SDEs such as HH that are supplied directly rather than as reaction networks.
- `write_component_model(...)` emits `component_params` with the same four-coefficient interface as the handwritten models.
- `write_reaction_model(...)` also emits propensities, reaction-noise aggregation, and a joint Euler–Maruyama update. These work with the existing solvers and Lamperti splitting schedules. The boundary policy is chosen explicitly by the caller.

`generate_models.cpp` is a complete example for the four models. For instance, the LV input is simply:

```cpp
std::vector<Symbolic> states = {x1, x2};
std::vector<Symbolic> rates = {theta1*x1, theta2*x1*x2, theta3*x2};
std::vector<std::vector<int>> nu = {{1,-1,0}, {0,1,-1}};
auto coordinates = sim::symbolic::analyze_reactions(states, rates, nu);
```

Coefficient expressions are bound to numerical C++ through `Binding` entries. Opaque rates, such as a Hill function, must declare their state dependencies symbolically (`hill[x5]`) and supply the matching numerical expression. This reuses the original stable Hill/gating-rate implementations. The generator caches used bindings once per coordinate. Unsupported expression trees or missing bindings cause an error rather than emitting unverified C++.

## Results and separate equations

| Model | Result |
| --- | --- |
| LV | Both coordinates CASR. |
| Repressilator | All six coordinates CASR. |
| NF-κB | Eleven coordinates CASR. `Kn`, index 7, remains piecewise and needs a separate update. |
| HH | Three gating coordinates CASR; voltage, index 0, is an affine deterministic ODE. |

For NF-κB, freezing `Ka` and `A` gives `L=TIKK*omega-Ka`, `q=kp*g(A)` and `r=TNF*ka`. The active branch has coefficients `(qL,-q-r,qL,r-q)`; the inactive branch has `(0,-r,0,r)`. The tool verifies each branch separately, but does not choose or integrate threshold crossings. Keep the existing `NFkB::ndn_drift_operator`, which already handles the piecewise drift flow. Generated `component_params(7,...)` throws to prevent treating it as globally affine. The generated propensities and EM update still include its clipping.

HH is tested through its actual drift and variance, not an invented chemical-reaction representation. Its output is a coefficient adapter, including voltage's affine drift and zero variance. The existing voltage ODE update and gate boundary rules remain explicit parts of its solver.

## Domain and performance

Analysis assumes independent state symbols and valid nonnegative propensities/variances on a declared state domain. It checks algebraic structure, not global positivity, existence of solutions or boundary behavior. Projection/clamping at the domain boundary is distinct from the interior CASR equations. A failure to establish zero second derivatives is reported as separate treatment, not a proof of non-affinity. Piecewise expressions require explicitly specified branches.

The generated code contains only `double` arithmetic and ordinary numerical functions: no symbolic substitution, differentiation or interpreted expression evaluation occurs during simulation. Stoichiometric noise aggregation preserves shared reaction increments. Numeric equivalence is checked against the handwritten models on 100 sampled state/parameter configurations, including both IKK branches; LV trajectories are compared under EM and Lamperti splitting. A local coefficient-only timing probe found LV comparable and repressilator faster, but HH approximately twice as slow as its handwritten coefficient function; this is not an end-to-end solver benchmark. The handwritten production models remain unchanged. Exact runtime equivalence is not guaranteed: emitted formulas and compiler optimization can differ from handwritten code and model-specific caches.
