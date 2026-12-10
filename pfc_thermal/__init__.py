"""
PFC Thermal models transient heating of plasma-facing components.

Features:
- Plasma-surface sheath physics from Langmuir probe measurements (Te, Jsat) or parallel heat flux (q_parallel)
- Magnetic field line projection with toroidal tilt angles (uniform or rooftop bevel)
- Circular and square sample cross-sections, centered at (x, y) = (0, 0)
- Radial heat flux profiles: uniform, exponential SOL decay, Gaussian, Eich, or custom
- Vacuum boundary conditions: top radiation loss to vessel
- Surrounding graphite enclosure: gap radiation and optional contact conduction
- High-temperature materials database: Tungsten, Molybdenum, Graphite, Beryllium, CuCrZr, SS316L, and custom
- 3D Finite Volume Method (FVM) and 1D rapid depth solvers
- Publication-quality visualization and data I/O
"""

from .materials import (
    Material,
    Tungsten,
    Graphite,
    Molybdenum,
    Beryllium,
    Copper_CuCrZr,
    StainlessSteel316L,
    get_material,
    MATERIAL_REGISTRY
)
from .geometry import SampleGeometry
from .mesh import SampleSpec, StructuredMesh
from .plasma import LangmuirProbeData, PlasmaHeatSource, JSAT_CONVENTIONS
from .profiles import (
    HeatFluxProfile,
    UniformProfile,
    ExponentialSOLProfile,
    GaussianProfile,
    EichProfile,
    InterpolatedProfile,
    SpatioTemporalProfile,
    CustomProfile
)
from .boundary import BoundaryConditions, ConvectiveCooling, GapClosureModel, STEFAN_BOLTZMANN
from .solver_3d import Solver3D, SimulationResult
from .solver_1d import Solver1D, Result1D
from .simulation import PFCSimulation, SampleSimulation
from .calibration import fit_contact_conductance, FitResult
from .visualization import (
    setup_plot_style,
    plot_temperature_history,
    plot_surface_temperature_map,
    plot_depth_profiles,
    plot_energy_balance,
    plot_summary_dashboard
)
from .data_io import (
    load_langmuir_time_series,
    load_spatiotemporal_profile,
    export_results_to_csv,
    export_results_to_npz
)

from .materials_liquid import (
    LiquidMetal,
    Lithium,
    Tin,
    CPSComposite,
    CPS_W_Lithium,
    CPS_W_Tin,
    CPS_SS_Lithium
)
from .evaporation import (
    EvaporationModel,
    NoEvaporation,
    HertzKnudsenEvaporation,
    create_evaporation_model
)
from .vapor_shielding import (
    VaporShieldingModel,
    NoVaporShielding,
    SigmoidVaporShielding,
    ArealDensityVaporShielding,
    create_vapor_shielding_model
)
from .divertlet import DivertletCavity
from .cps_hydraulics import CPSHydraulics
from .dimes_head.geometry import DiMESHeadGeometry
from .dimes_head.solver import DiMESHeadSolver, HeadResult, RearSupport
from .dimes_head.visualization import plot_head_heat_flux, plot_head_temperature
from .dimes_head.section import plot_button_section, button_section_vertices, interactive_button_section
from .dimes_head.pyvista import (
    head_surface_meshes, head_heat_flux_meshes, head_temperature_grid,
    render_head_heat_flux, render_head_temperature,
)

__version__ = "0.3.0"
__all__ = [
    "plot_button_section", "button_section_vertices", "interactive_button_section",
    "head_surface_meshes", "head_heat_flux_meshes", "head_temperature_grid",
    "render_head_heat_flux", "render_head_temperature",
    "DiMESHeadGeometry", "DiMESHeadSolver", "HeadResult", "RearSupport",
    "plot_head_heat_flux", "plot_head_temperature",
    "PFCSimulation",
    "SampleSimulation",
    "SampleSpec",
    "StructuredMesh",
    "ConvectiveCooling",
    "LiquidMetal",
    "Lithium",
    "Tin",
    "CPSComposite",
    "CPS_W_Lithium",
    "CPS_W_Tin",
    "CPS_SS_Lithium",
    "EvaporationModel",
    "NoEvaporation",
    "HertzKnudsenEvaporation",
    "create_evaporation_model",
    "VaporShieldingModel",
    "NoVaporShielding",
    "SigmoidVaporShielding",
    "ArealDensityVaporShielding",
    "create_vapor_shielding_model",
    "DivertletCavity",
    "CPSHydraulics",
    "Material",
    "Tungsten",
    "Graphite",
    "Molybdenum",
    "Beryllium",
    "Copper_CuCrZr",
    "StainlessSteel316L",
    "get_material",
    "MATERIAL_REGISTRY",
    "SampleGeometry",
    "LangmuirProbeData",
    "PlasmaHeatSource",
    "JSAT_CONVENTIONS",
    "HeatFluxProfile",
    "UniformProfile",
    "ExponentialSOLProfile",
    "GaussianProfile",
    "EichProfile",
    "InterpolatedProfile",
    "SpatioTemporalProfile",
    "CustomProfile",
    "BoundaryConditions",
    "GapClosureModel",
    "STEFAN_BOLTZMANN",
    "Solver3D",
    "SimulationResult",
    "Solver1D",
    "Result1D",
    "fit_contact_conductance",
    "FitResult",
    "setup_plot_style",
    "plot_temperature_history",
    "plot_surface_temperature_map",
    "plot_depth_profiles",
    "plot_energy_balance",
    "plot_summary_dashboard",
    "load_langmuir_time_series",
    "load_spatiotemporal_profile",
    "export_results_to_csv",
    "export_results_to_npz",
]
