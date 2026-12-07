from .autoregressive import AutoregressiveGenerator
from .base import Generator
from .calendar_seasonal import CalendarSeasonalGenerator
from .cauker import CauKerGenerator
from .composite import CompositeGenerator
from .events_counts import EventsCountsGenerator
from .gaussian_process import GaussianProcessGenerator
from .periodic import ComplexPeriodicGenerator
from .regime_sde import RegimeSDEGenerator
from .sarima import SarimaGenerator
from .tafsut import TafsutGenerator
from .trend_seasonal import TrendSeasonalGenerator

# The seven families of the reference prior (G1..G7), plus calendar seasonality (G8) and SARIMA (G9).
# G9 is not in the training mix: it is the held-out simulator of the val2_external suite.
# G10-G13 (causal graphs, non-stationary SDEs, rhythms, ETS / Croston) were tried and rejected
# (reports/EXPERIMENTS.md); their code is in the git tag `pre-cleanup`.
REGISTRY: dict[str, type[Generator]] = {
    TrendSeasonalGenerator.family: TrendSeasonalGenerator,  # G1
    ComplexPeriodicGenerator.family: ComplexPeriodicGenerator,  # G2
    GaussianProcessGenerator.family: GaussianProcessGenerator,  # G3
    AutoregressiveGenerator.family: AutoregressiveGenerator,  # G4
    RegimeSDEGenerator.family: RegimeSDEGenerator,  # G5
    EventsCountsGenerator.family: EventsCountsGenerator,  # G6
    CompositeGenerator.family: CompositeGenerator,  # G7 (built from the others)
    CalendarSeasonalGenerator.family: CalendarSeasonalGenerator,  # G8 (nested calendar cycles)
    SarimaGenerator.family: SarimaGenerator,  # G9 (stochastic seasonality, SARIMA-2)
    # external priors (reports/research/08_synthetic_generators): official Tafsut generator,
    # forecasting-adapted CauKer
    TafsutGenerator.family: TafsutGenerator,
    CauKerGenerator.family: CauKerGenerator,
}

__all__ = [
    "REGISTRY",
    "Generator",
    "TrendSeasonalGenerator",
    "ComplexPeriodicGenerator",
    "GaussianProcessGenerator",
    "AutoregressiveGenerator",
    "RegimeSDEGenerator",
    "EventsCountsGenerator",
    "CompositeGenerator",
    "CalendarSeasonalGenerator",
    "SarimaGenerator",
]
