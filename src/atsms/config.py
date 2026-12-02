from dataclasses import dataclass


@dataclass(frozen=True)
class AnalysisConfig:
    # Values below intentionally match the current notebook defaults.
    forecast_steps: int = 1
    p_max: int = 3
    d_max: int = 2
    q_max: int = 3
    garch_p_max: int = 2
    garch_q_max: int = 2
    arch_min_observations: int = 50
    alpha: float = 0.05
