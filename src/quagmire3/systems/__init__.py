"""3. Surface-process equations on a :class:`quagmire3.Quagmire` surface.

* ``systems.fluvial`` — :class:`ErosionDeposition` (stream power, Quagmire) and
  :class:`ErosionDepositionPrecipitation` (precipitation, uplift, Yuan et al. 2019
  deposition, seasons; goSPL / Husson et al. 2022).
* ``systems.hillslope`` — :class:`HillslopeDiffusion` (linear, nonlinear or threshold
  creep with ``underworld3.systems.Diffusion``).
"""

from .fluvial import ErosionDeposition, ErosionDepositionPrecipitation
from .hillslope import HillslopeDiffusion

__all__ = ["ErosionDeposition", "ErosionDepositionPrecipitation", "HillslopeDiffusion"]
