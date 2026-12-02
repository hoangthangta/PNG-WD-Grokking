# Norm gate: properties

Notation: r = ‖θ‖/ρ, η learning rate, λ_n gate strength, p gate power. The gate step is

    θ ← θ · (1 − η λ_n max(0, r − 1)^p)

1. Gate alone. If r_0 > 1 and η λ_n r_0 (r_0 − 1)^(p−1) ≤ 1, r decreases monotonically to 1 and never
   falls below 1. Otherwise the factor can become negative and is clipped at 0 (overshoot).
2. Rate. With p = 2 the excess x = r − 1 satisfies x_t ≤ x_0 / (1 + η λ_n x_0 t): fast while the
   excess is large, slow near r = 1. For η = 1e-3, λ_n = 8, r_0 = 8 (MNIST) the first step removes
   about 39 % of the norm and r reaches 2 after 34 steps.
3. With training. If the optimizer pushes the norm up with a constant radial update a < 0, the norm
   settles at r* − 1 = (|a| / (λ_n ρ r*))^(1/p). Constrained-norm training is the limit λ_n → ∞.
4. MNIST check (η = 1e-3, r_0 = 8): the condition of (1) holds for all λ_n ≤ 16 with p = 2, but only
   for λ_n = 2 with p = 3, which matches the sensitivity results.

See Appendix "Properties of the Norm Gate" of the paper for the proofs.
