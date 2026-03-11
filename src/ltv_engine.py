import numpy as np
from .garch import compute_var


def compute_bands(sigma_t: float, config, nu: float) -> dict:
    """Derive the full LTV corridor for one time-step.

    Returns dict with keys: target, upper, lower, max_safe, var_h.
    """
    # 1) VaR over the reaction horizon
    var_h = compute_var(sigma_t, config.reaction_hours, config.confidence_level, nu)

    # 2) Maximum LTV that survives a safety_multiplier × VaR move
    #    If LTV = L and price drops by VaR: new_LTV = L · exp(VaR)
    #    Require L · exp(k·VaR) < liquidation  →  L < liq · exp(-k·VaR)
    max_safe = config.liquidation_ltv * np.exp(-config.safety_multiplier * var_h)

    # 3) Target: fraction of max-safe capacity, with floors
    target = max_safe * config.target_utilization
    target = max(target, config.min_target_ltv)
    target = min(target, max_safe - 0.02)  # keep ≥ 2 pp buffer to max-safe

    # 4) Band half-width scales with conditional vol, with floor
    bhw = config.band_width_scale * sigma_t * np.sqrt(config.band_horizon_hours)
    bhw = max(bhw, config.min_band_half_width)
    upper = min(target + bhw, max_safe)
    lower = max(target - bhw, config.min_ltv)

    return {
        "target": target,
        "upper": upper,
        "lower": lower,
        "max_safe": max_safe,
        "var_h": var_h,
    }
