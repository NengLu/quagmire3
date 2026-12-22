"""5a. Geomorphic analysis of a surface or a saved run (formerly ``uwsp.qixiang``).

After UWG_QiXiang (https://github.com/NengLu/UWG_QiXiang) and landspy
(https://github.com/geolovic/landspy). The figures are in :mod:`quagmire3.vis`.

* ``analysis.outputs`` — :func:`write_output`, :func:`output_steps`, :func:`output_fields`,
  :class:`ModelOutput`: write model steps and read them back as a :class:`quagmire3.Quagmire`;
  :class:`LEMRun`: the same for the LEM output of a coupled run, from any backend.
* ``analysis.network`` — :class:`RiverNetwork`, :class:`Channel`: flow distance,
  :math:`\\chi`, :math:`k_{sn}`, Strahler order, trunks and tributaries, :math:`\\theta`
  sensitivity, slope–area; :func:`tree_integral`, :func:`tree_root`.
* ``analysis.basins`` — :class:`Basins`, :func:`hypsometric_curve`.
* ``analysis.sediment`` — :class:`SedimentBudget`.
"""

from .outputs import write_output, output_steps, output_fields, ModelOutput, LEMRun
from .network import RiverNetwork, Channel, tree_integral, tree_root
from .basins import Basins, hypsometric_curve
from .sediment import SedimentBudget

__all__ = ["write_output", "output_steps", "output_fields", "ModelOutput", "LEMRun", "RiverNetwork", "Channel",
           "tree_integral", "tree_root", "Basins", "hypsometric_curve", "SedimentBudget"]
