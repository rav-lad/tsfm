from .autoregressive import AutoregressiveGenerator
from .base import Generator
from .calendar_seasonal import CalendarSeasonalGenerator
from .causal import CausalGenerator
from .composite import CompositeGenerator
from .events_counts import EventsCountsGenerator
from .gaussian_process import GaussianProcessGenerator
from .nonstationary_sde import NonstationarySDEGenerator
from .periodic import ComplexPeriodicGenerator
from .regime_sde import RegimeSDEGenerator
from .rhythms import RhythmsGenerator
from .sarima import SarimaGenerator
from .statistical import StatisticalGenerator
from .trend_seasonal import TrendSeasonalGenerator

# The seven families of the reference prior (G1..G7), plus calendar seasonality (G8), SARIMA (G9),
# causal graphs (G10), non-stationary SDEs (G11), stochastic rhythms (G12) and statistical models (G13).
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
    CausalGenerator.family: CausalGenerator,  # G10 (temporal causal graphs)
    NonstationarySDEGenerator.family: NonstationarySDEGenerator,  # G11 (time-varying SDE parameters)
    RhythmsGenerator.family: RhythmsGenerator,  # G12 (stochastic rhythms, multi-scale)
    StatisticalGenerator.family: StatisticalGenerator,  # G13 (ETS / state-space / Croston)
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
    "CausalGenerator",
    "NonstationarySDEGenerator",
    "RhythmsGenerator",
    "StatisticalGenerator",
]
