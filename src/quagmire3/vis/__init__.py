"""5b. All figures (serial): maps, line plots, 3-D globes.

* ``vis.maps`` — :func:`plot_fields`, :func:`plot_global_fields`, :func:`plot_map`,
  :func:`plot_channels`, :func:`plot_chi_map`, :func:`plot_ksn_map`, :func:`plot_basins`;
  :func:`map_coordinates`, :func:`to_points`, :func:`global_descending`.
* ``vis.profiles`` — :func:`plot_profiles`, :func:`plot_chi_profiles`, :func:`plot_slope_area`,
  :func:`plot_theta_sensitivity`, :func:`plot_hypsometry`, :func:`plot_sediment_budget`.
* ``vis.globe`` — :func:`plot_globe`, :func:`surface_to_pyvista` (pyvista).

matplotlib, cartopy and pyvista are imported only when a function needs them.
"""

from .maps import (map_coordinates, plot_fields, plot_global_fields, plot_map, plot_channels, plot_chi_map,
                   plot_ksn_map, plot_basins, to_points, global_descending)
from .profiles import (plot_profiles, plot_chi_profiles, plot_slope_area, plot_theta_sensitivity,
                       plot_hypsometry, plot_sediment_budget)
from .globe import surface_to_pyvista, plot_globe

__all__ = ["map_coordinates", "plot_fields", "plot_global_fields", "plot_map", "plot_channels", "plot_chi_map",
           "plot_ksn_map", "plot_basins", "to_points", "global_descending", "plot_profiles", "plot_chi_profiles",
           "plot_slope_area", "plot_theta_sensitivity", "plot_hypsometry", "plot_sediment_budget",
           "surface_to_pyvista", "plot_globe"]
