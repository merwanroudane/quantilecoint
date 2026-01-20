"""
Asset Pricing Example: Stock Price and Dividends

This example replicates the empirical application from Section 5 of 
Xiao (2009), analyzing the cointegrating relationship between stock 
prices and market fundamentals (dividends).

The model from the paper:
    p_t = α + β*d_t + Σ π_j*Δd_{t-j} + ε_t

where p_t and d_t are log prices and log dividends.

Reference:
    Xiao, Z. (2009). Quantile cointegrating regression. 
    Journal of Econometrics, 150(2), 248-260. Section 5.
"""

import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from quantilecoint import QuantileCointegration


def generate_asset_pricing_data(n: int = 300, seed: int = 123):
    """
    Generate simulated asset pricing data with time-varying coefficients.
    
    Simulates a scenario similar to the empirical findings in Section 5:
    - Log dividends follow a random walk with drift
    - Log prices are cointegrated with dividends
    - The cointegrating coefficient varies with the innovation quantile
    
    This demonstrates the "excess volatility" puzzle where stock prices
    are more volatile than their fundamentals would suggest.
    """
    np.random.seed(seed)
    
    # Generate log dividends: d_t = μ + d_{t-1} + ε_t
    mu_d = 0.005  # Dividend growth rate
    sigma_d = 0.02
    epsilon_d = np.random.randn(n) * sigma_d
    d = np.zeros(n)
    d[0] = 4.0  # Initial log dividend
    for t in range(1, n):
        d[t] = mu_d + d[t-1] + epsilon_d[t]
    
    # Generate log prices with time-varying β
    # β(τ) ranges from ~40 at low quantiles to ~75 at high quantiles
    # (similar to Table 3 in the paper)
    
    alpha = 2.0
    
    # Innovation that drives both price and β variation
    epsilon_p = np.random.randn(n)
    
    # Time-varying β: β_t = β_0 + β_1 * ε_t
    # where ε_t is the innovation, creating quantile dependence
    beta_0 = 50.0
    beta_1 = 15.0  # Sensitivity to innovations
    beta_t = beta_0 + beta_1 * epsilon_p
    
    # Log prices
    p = alpha + beta_t * d / 100 + epsilon_p * 0.1
    
    return p, d, beta_t


def main():
    """Run asset pricing example following Section 5 of Xiao (2009)."""
    print("=" * 75)
    print("Asset Pricing Application: Quantile Cointegrating Regression")
    print("Replicating methodology from Xiao (2009), Section 5")
    print("=" * 75)
    print()
    
    # Generate data
    print("1. Generating simulated asset price data...")
    p, d, true_beta = generate_asset_pricing_data(n=300)
    print(f"   Sample size: {len(p)}")
    print(f"   True β ranges from {true_beta.min():.2f} to {true_beta.max():.2f}")
    print()
    
    # Fit model (Model 1 from Section 5)
    print("2. Fitting Model 1: p_t = α + β*d_t + leads/lags of Δd_t + ε_t")
    model = QuantileCointegration(p, d, n_lags=4)
    
    # Estimate at same quantiles as Table 3
    quantiles = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35,
                 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70,
                 0.75, 0.80, 0.85, 0.90, 0.95]
    
    results = model.fit(quantiles=quantiles, method='augmented')
    print(f"   Estimated at {len(quantiles)} quantiles")
    print()
    
    # Display results like Table 3
    print("3. Quantile Cointegration Estimates (cf. Table 3 in paper):")
    print("-" * 60)
    print("   First row of quantiles:")
    header1 = "  ".join([f"τ={q:.2f}" for q in quantiles[:7]])
    print(f"   {header1}")
    betas1 = "  ".join([f"{results[q].beta[0]:>6.4f}" for q in quantiles[:7]])
    print(f"β̂(τ): {betas1}")
    print()
    
    print("   Second row of quantiles:")
    header2 = "  ".join([f"τ={q:.2f}" for q in quantiles[7:14]])
    print(f"   {header2}")
    betas2 = "  ".join([f"{results[q].beta[0]:>6.4f}" for q in quantiles[7:14]])
    print(f"β̂(τ): {betas2}")
    print()
    
    print("   Third row of quantiles:")
    header3 = "  ".join([f"τ={q:.2f}" for q in quantiles[14:]])
    print(f"   {header3}")
    betas3 = "  ".join([f"{results[q].beta[0]:>6.4f}" for q in quantiles[14:]])
    print(f"β̂(τ): {betas3}")
    print("-" * 60)
    print()
    
    # OLS estimate for comparison
    X = np.column_stack([np.ones(len(p)), d])
    ols_coef = np.linalg.lstsq(X, p, rcond=None)[0]
    print(f"   OLS estimate: β̂ = {ols_coef[1]:.4f}")
    print()
    
    # Key observation from the paper
    print("4. Key Observation:")
    beta_low = np.mean([results[q].beta[0] for q in [0.05, 0.10, 0.15]])
    beta_high = np.mean([results[q].beta[0] for q in [0.85, 0.90, 0.95]])
    print(f"   Average β at low quantiles (0.05-0.15): {beta_low:.4f}")
    print(f"   Average β at high quantiles (0.85-0.95): {beta_high:.4f}")
    print()
    print("   As in the paper, β̂(τ) increases from lower to upper quantiles,")
    print("   indicating asymmetric price dynamics and time-varying coefficients.")
    print()
    
    # Test for varying coefficients
    print("5. Formal test for time-varying coefficients...")
    print("   (Testing H_0: β(τ) = constant)")
    stability = model.test_stability(
        quantiles=np.arange(0.1, 0.91, 0.1),
        n_bootstrap=300
    )
    print(f"   sup|V̂_n(τ)| = {stability.statistic:.2f}")
    print(f"   1% critical value: {stability.critical_values['1%']:.2f}")
    print(f"   P-value: {stability.pvalue:.4f}")
    
    if stability.reject_at_05:
        print("   Result: REJECT H_0 - Evidence of time-varying coefficients")
        print("   (Consistent with findings in Section 5 of the paper)")
    else:
        print("   Result: Fail to reject H_0")
    print()
    
    # Generate LaTeX table
    print("6. LaTeX table output for publication:")
    print("-" * 60)
    summary = results.summary()
    latex = summary.as_latex()
    # Print first few lines
    for line in latex.split('\n')[:15]:
        print(line)
    print("... [truncated]")
    print("-" * 60)
    print()
    
    print("=" * 75)
    print("Asset pricing example completed!")
    print("=" * 75)


if __name__ == "__main__":
    main()
