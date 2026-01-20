"""
Basic Example: Quantile Cointegrating Regression

This example demonstrates the basic usage of the quantilecoint package
following Xiao (2009) "Quantile cointegrating regression".

Reference:
    Xiao, Z. (2009). Quantile cointegrating regression. 
    Journal of Econometrics, 150(2), 248-260.
"""

import numpy as np
import sys
import os

# Add parent directory to path for relative import
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from quantilecoint import QuantileCointegration


def generate_cointegrated_data(n: int = 200, beta: float = 1.5,
                                alpha: float = 2.0, seed: int = 42):
    """
    Generate cointegrated time series.
    
    y_t = α + β*x_t + u_t
    x_t = x_{t-1} + v_t (random walk)
    """
    np.random.seed(seed)
    
    # Generate integrated regressor
    v = np.random.randn(n)
    x = np.cumsum(v)
    
    # Generate cointegrated dependent variable
    u = np.random.randn(n) * 0.5
    y = alpha + beta * x + u
    
    return y, x


def main():
    """Run basic example."""
    print("=" * 70)
    print("Quantile Cointegrating Regression - Basic Example")
    print("Based on Xiao (2009) Journal of Econometrics")
    print("=" * 70)
    print()
    
    # Generate data
    print("1. Generating cointegrated data...")
    y, x = generate_cointegrated_data(n=200, beta=1.5, alpha=2.0)
    print(f"   Sample size: {len(y)}")
    print(f"   True parameters: α = 2.0, β = 1.5")
    print()
    
    # Fit quantile cointegration model
    print("2. Fitting quantile cointegrating regression...")
    model = QuantileCointegration(y, x, n_lags=4)
    
    # Estimate at multiple quantiles
    quantiles = [0.1, 0.25, 0.5, 0.75, 0.9]
    results = model.fit(quantiles=quantiles, method='augmented')
    
    print(f"   Method: Augmented QR with K=4 leads/lags")
    print(f"   Quantiles estimated: {quantiles}")
    print()
    
    # Display results
    print("3. Coefficient estimates β(τ):")
    print("-" * 50)
    print(f"{'τ':>8} {'Constant':>15} {'β(τ)':>15}")
    print("-" * 50)
    
    for tau in quantiles:
        res = results[tau]
        const = res.alpha
        beta = res.beta[0]
        print(f"{tau:>8.2f} {const:>15.4f} {beta:>15.4f}")
    
    print("-" * 50)
    print()
    
    # Fully-modified estimates at median
    print("4. Fully-modified estimates at τ = 0.5:")
    fm_result = model.fit_fully_modified(tau=0.5)
    print(fm_result.summary())
    print()
    
    # Test for linear restriction
    print("5. Wald test: H_0: β = 1.5")
    R = np.array([[0, 1]])  # Test slope coefficient
    r = np.array([1.5])     # Against value 1.5
    wald_result = model.wald_test(R, r, tau=0.5)
    print(f"   Wald statistic: {wald_result.statistic:.4f}")
    print(f"   P-value: {wald_result.pvalue:.4f}")
    print()
    
    # Test for time-varying coefficients (smaller sample for speed)
    print("6. Stability test (H_0: β constant across τ)...")
    stability = model.test_stability(
        quantiles=np.arange(0.2, 0.81, 0.1),
        n_bootstrap=200
    )
    print(f"   Test statistic: {stability.statistic:.4f}")
    print(f"   5% critical value: {stability.critical_values['5%']:.4f}")
    print(f"   P-value: {stability.pvalue:.4f}")
    print(f"   Conclusion: {'Reject H_0' if stability.reject_at_05 else 'Fail to reject H_0'}")
    print()
    
    # Test for cointegration
    print("7. CUSUM cointegration test (H_0: cointegrated)...")
    coint_result = model.test_cointegration(tau=0.5)
    print(f"   Test statistic: {coint_result.statistic:.4f}")
    print(f"   5% critical value: {coint_result.critical_values['5%']:.4f}")
    print(f"   P-value: {coint_result.pvalue:.4f}")
    print(f"   Conclusion: {'Reject H_0' if coint_result.reject_at_05 else 'Fail to reject H_0'}")
    print()
    
    print("=" * 70)
    print("Example completed successfully!")
    print("=" * 70)


if __name__ == "__main__":
    main()
