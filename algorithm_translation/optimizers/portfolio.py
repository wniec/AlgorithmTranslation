"""Portfolio of available sub-optimizers.

Add new algorithm classes here. To be selectable on the command line, an optimizer
also needs a ``StateSpec`` in ``algorithm_translation/state/schema.py``.
"""

from algorithm_translation.optimizers.DE import MADDE
from algorithm_translation.optimizers.EDA import AMALGAM, UMDA
from algorithm_translation.optimizers.ES import CMAES
from algorithm_translation.optimizers.PSO import SPSO

PORTFOLIO: dict = {
    "SPSO": SPSO,
    "CMAES": CMAES,
    "MADDE": MADDE,
    "UMDA": UMDA,
    "AMALGAM": AMALGAM,
}
