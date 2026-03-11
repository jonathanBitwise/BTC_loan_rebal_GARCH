import numpy as np
from arch import arch_model
from scipy.stats import t as t_dist
from dataclasses import dataclass


@dataclass
class GARCHParams:
    """Estimated GARCH(1,1) parameters (percentage-scale internally)."""
    mu: float       # conditional mean  (%/hr)
    omega: float    # variance constant (%²)
    alpha: float    # ARCH coefficient  (dimensionless)
    beta: float     # GARCH coefficient (dimensionless)
    nu: float       # Student-t degrees of freedom

    @property
    def persistence(self) -> float:
        return self.alpha + self.beta

    @property
    def unconditional_var_pct2(self) -> float:
        return self.omega / max(1 - self.persistence, 1e-12)


def fit_garch(log_returns: np.ndarray, dist: str = "t"):
    """Fit GARCH(1,1) with Student-t innovations on *decimal* log returns.

    Returns (GARCHParams, arch_result).
    All GARCHParams are stored in percentage units matching the arch library.
    """
    returns_pct = log_returns * 100
    model = arch_model(
        returns_pct, vol="Garch", p=1, q=1, dist=dist, mean="Constant"
    )
    result = model.fit(disp="off")

    params = GARCHParams(
        mu=result.params["mu"],
        omega=result.params["omega"],
        alpha=result.params["alpha[1]"],
        beta=result.params["beta[1]"],
        nu=result.params.get("nu", 30.0),
    )
    return params, result


def compute_conditional_vol(log_returns: np.ndarray, params: GARCHParams) -> np.ndarray:
    """Propagate GARCH(1,1) variance filter over the full return series.

    Inputs work in %-space for numerical stability.
    Returns conditional standard deviation in **decimal** units.
    """
    returns_pct = log_returns * 100
    n = len(returns_pct)

    sigma2 = np.zeros(n)
    epsilon = returns_pct - params.mu

    # Seed with unconditional variance
    sigma2[0] = params.unconditional_var_pct2

    for i in range(1, n):
        sigma2[i] = (
            params.omega
            + params.alpha * epsilon[i - 1] ** 2
            + params.beta * sigma2[i - 1]
        )

    return np.sqrt(sigma2) / 100  # → decimal


def compute_var(
    sigma_t: float,
    horizon_hours: int,
    confidence: float,
    nu: float,
) -> float:
    """H-hour Value-at-Risk using the standardised Student-t.

    The arch library's t-distribution is *standardised* (variance = 1),
    so we rescale the scipy quantile: q_std = q_raw · √((ν-2)/ν).

    Returns VaR as a **positive decimal** (e.g. 0.08 = 8 % loss).
    """
    raw_q = t_dist.ppf(confidence, nu)
    scale = np.sqrt((nu - 2) / nu) if nu > 2 else 1.0
    std_q = raw_q * scale
    return std_q * sigma_t * np.sqrt(horizon_hours)
