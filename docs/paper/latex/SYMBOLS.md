# Symbol table (self-check, not part of the paper)

One symbol, one meaning; one quantity, one symbol. Conventions: bold = vector/matrix; hat = predicted;
bar = upper bound; tilde = transformed; Δ = increment only; upright subscripts are names.
"First" = section of first appearance (II-A = Section II-A, App = appendix, V-A = setup).

| Symbol | Meaning | First |
|---|---|---|
| F_I, F_T, F_C | inertial, target-body, chaser-body frames | II-A |
| e_C | chaser boresight unit vector (body x-axis) | II-A |
| g=(R,p), ξ=[ω;ν] | pose on SE(3), body twist (angular, translational velocity) | II-A |
| m, J, m_C | mass, inertia matrix, chaser mass | II-A |
| f, Γ | control force, control torque (body) | II-A |
| f_g, Γ_g, μ, p, f_{J2} | gravity force (central + J2) / gravity-gradient torque, gravitational parameter, orbital radius, J2 force | II-A |
| g_r, ξ_r | relative pose and twist | II-A |
| ρ (bold), ρ, v, ρ_T | relative position, range, relative velocity, position in F_T | II-A |
| X | joint state of the two spacecraft | II-A |
| Δt | control period | II-A |
| f̄, Γ̄ | per-axis force / torque bounds (∞-norm) | II-A |
| Δv(t) | velocity increment (propellant) used up to t | II-A |
| R̂_T(t+τ), τ | constant-rate attitude prediction, look-ahead duration from the current time t | II-A |
| s, Ω, T_sp | spin axis, spin rate, spin period | II-A |
| p_port, n_p, p_cap, n | port, port axis, capture point (F_T), port direction in F_I | II-B |
| ℓ(·), ℓ_min, ϑ_c, K | axial coordinate, min axial distance, cone half-angle, approach cone | II-B |
| ρ_s, ℓ_m, K_m | operation-sphere radius, mouth band, mouth region | II-B |
| v_b(d), v_f, v_mg | braking envelope of distance d, envelope floor speed, radial braking margin | II-B |
| S, d_clr, ϑ_v, ϑ_fov, v̄_m, ρ̄ | safe set, clearance, boresight–port angle, field-of-view bound, speed bound in K_m, range bound | II-B |
| R_cap, e_p, e_v, e_att, e_ω | docking attitude in F_T; scalar position, velocity, attitude and angular-velocity capture error magnitudes (eq. errors) | II-B |
| S_cap, t_c, T_hold | capture set, capture time (∞ if not captured), holding time | II-B |
| T_d, B̄, c_t, c_f | deadline, budget, time and propellant weights | II-C |
| t̄_e, T_r | latest entry arrival (absolute time), terminal reserve | II-C |
| τ_p = φ/Ω, η | time to next pass center (fixed line of sight), nominal opportunity margin | II-C |
| h, a=[a_p,a_z], A | stage duration, stage intent (pace intent, along-sweep intent), action box | III-A |
| T_ml, T_pr | mode-logic period, mode-prediction horizon | III-A |
| ρ_m, ρ_m(t) (bold) | mouth radius (also planning keep-out radius), mouth point | III-A |
| S, H, E, D (upright) | execution modes | III-A |
| x, 𝒳 | decision state, its space | IV-A |
| P_E, b, r | macro-step kernel, execution command (intent or direct entry), macro-step reward | IV-A |
| β, λ, δ, φ | sweep-cone half-angle, line-of-sight polar angle, latitude offset, phase | III-B |
| e_r, e_pol, e_az | spin-adapted basis | III-B |
| ψ, ψ̂(τ), ψ̄, φ_w | current and predicted port–line-of-sight angle, entry gate, window phase half-width | III-B |
| v*, v_r*, v_pol*, v_az*, v_bias, v_a | desired stage-end velocity and its components (RWG), closing bias, intent speed scale | III-B |
| k_λ, v̄_pol | latitude gain, saturation | III-B |
| v_r, v_pol, v_az, κ | velocity components, phase-rate ratio | III-B |
| v_g, ρ_g, 𝒫, v̄_st, v_mg,min | stage goal, radial adjustment, single-stage velocity-change bound, margin threshold | III-B |
| T, N, F̄, f̄_p, n, f_I | planning horizon, intervals, 2-norm planning bound (generic), planning thrust bound (stage and entry), interval index, inertial-axes force | II-A, III-C |
| L_f, w | terminal cost, propellant weight in Problem 2 | III-C |
| v_in, n̂ | entry closing speed, predicted port direction | III-C |
| 𝒯, τ_e, ρ_E | arrival durations, entry arrival duration, entry check range | III-C |
| u, q, q̃_n, q_ref, N_c, W, w_u, w_N, A, B, d_0, ū, h_n, ε (bold), w_ε, ε̄ | MPC input, state, tracking error, reference, horizon, state-scale weight, input and terminal weights, linear model and offset, bounds, linearized margins, slack, slack weight and bound | III-D |
| t_k, k, j, 𝒥_k | decision instant/index, control-period index, periods of a macro step | IV-A |
| o, R_s | observation (17 entries, policy and critics), spin-basis matrix | IV-A |
| r_term, χ, G, γ | terminal reward, termination flag, task return, per-decision discount | IV-A |
| Φ, T_go, Φ̄, τ_m, κ̄, |·|_2π | potential (weight c_t), earliest nominal time-to-go (App. B), cap (>0), nominal closing time, phase-rate bound, wrapped angle | IV-A |
| π_θ, Q_ζi, ζ_i^- | policy, critics, target-critic parameters | IV-C |
| 𝓜, ê, τ̂, Δv̂ | mode prediction, predicted entry/descent flag, duration to event or stop, planned velocity increment (including entry transfer if applicable) | IV-B |
| 𝒢, 𝒢_r, 𝒞, a* | grid intents, realizable grid intents, coordination map, nearest realizable grid intent | IV-B |
| 𝒯_L, τ_L, entry(τ_L), 𝒳_lw | direct-entry arrival durations, direct-entry arrival duration, direct entry (execution command), last-window states | IV-B |
| P_C, 𝓑^π, Q^π, Υ | coordinated kernel, soft Bellman operator, its fixed point; Υ feedback law in Problem 1 (II-C) | IV-C |
| r̃, ι=𝕀[·], c_I, U^π, V^π | training reward (shaping and intervention cost), replacement indicator, intervention cost, value of the execution command, soft state value | IV-C |
| J, N_I, Π, π*_c, π*_0 | objective without intervention cost, discounted number of replacements, policy class, optimal policies with and without the cost | IV-C |
| α, 𝓗, Q_tg, 𝓛, 𝒟 | fixed entropy temperature, policy entropy, critic target, losses, replay buffer | IV-C |
| k_1, φ_r, c_w | auxiliary unit vector, line-of-sight azimuth, cosine argument (proofs) | App |
