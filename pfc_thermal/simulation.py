"""
High-level simulation orchestration for DiMES material thermal modeling.

Provides a unified interface:
- Setup geometry (circular or square, always centered at (0, 0))
- Material selection (W, Mo, C, Be, CuCrZr, 316L, custom)
- Plasma load from Langmuir probes (Te, Jsat) or parallel heat flux q_parallel
- Toroidal tilt amplification
- Radial heat flux profiles (uniform, exponential SOL, Gaussian, Eich)
- Vacuum radiation + graphite enclosure with optional contact conduction
- 3D FVM and 1D rapid solvers
- Publication-quality visualization routines
"""

from copy import deepcopy
from typing import Union, Optional, Literal, Callable, Dict, Any
import warnings
import numpy as np
import matplotlib.pyplot as plt

from .materials import Material, get_material
from .geometry import SampleGeometry
from .mesh import SampleSpec, StructuredMesh
from .plasma import LangmuirProbeData, PlasmaHeatSource, normalize_jsat_convention
from .profiles import (
    HeatFluxProfile,
    UniformProfile,
    ExponentialSOLProfile,
    GaussianProfile,
    EichProfile,
    CustomProfile
)
from .boundary import BoundaryConditions, GapClosureModel, Temperature

JSAT_CONVENTION_WARNING = (
    "jsat_convention was not specified; assuming 'floor_normal' (Jsat per unit floor "
    "area, q_parallel = gamma*Te*Jsat/sin(alpha_B)). DIII-D LANGMUIR tree JSAT is "
    "field-aligned: pass jsat_convention='parallel' for it.")
from .solver_3d import Solver3D, SimulationResult
from .solver_1d import Solver1D, Result1D
from .visualization import (
    plot_temperature_history,
    plot_surface_temperature_map,
    plot_depth_profiles,
    plot_energy_balance,
    plot_summary_dashboard
)


class SampleSimulation:
    """Single-material 1D/3D structured finite-volume simulation driver.

    Can be initialized either with composed domain objects
    (``geometry=SampleSpec(...)``, ``mesh=StructuredMesh(...)``,
    ``material=Tungsten``, ``boundary=BoundaryConditions(...)``,
    ``plasma_source=PlasmaHeatSource(...)``) or with flat convenience keyword
    arguments.

    Example:
    --------
    >>> sim = SampleSimulation(
    ...     material="tungsten",
    ...     cross_section="circular",
    ...     diameter_mm=25.4,       # 1 inch
    ...     thickness_mm=5.0,       # 5 mm
    ...     toroidal_tilt_deg=5.0,  # 5° tilt increases heat flux
    ...     Te_eV=15.0,
    ...     Jsat=2.0e4,             # 2 A/cm^2 per unit floor area
    ...     jsat_convention="floor_normal",
    ...     alpha_B_deg=2.0,        # Field grazing angle
    ...     profile="uniform",      # Homogeneous along X (or "gaussian", "eich")
    ...     h_contact=0.0           # Pure radiation to graphite
    ... )
    >>> result = sim.run(duration=5.0, dt=0.01)
    """

    def __init__(self,
                 # Composed objects (optional; override flat kwargs when supplied)
                 geometry: Optional[Union[SampleSpec, StructuredMesh, SampleGeometry]] = None,
                 mesh: Optional[StructuredMesh] = None,
                 boundary: Optional[BoundaryConditions] = None,
                 # Material
                 material: Union[str, Material] = "tungsten",
                 # Geometry (millimeters)
                 cross_section: Literal["circular", "square", "rectangular"] = "circular",
                 diameter_mm: float = 25.4,
                 width_mm: Optional[float] = None,
                 length_mm: Optional[float] = None,
                 thickness_mm: float = 5.0,
                 toroidal_tilt_deg: float = 5.0,  # [degrees] (default 5° tilt)
                 bevel_type: Literal["uniform", "rooftop", "flat"] = "uniform",
                 nx: Optional[int] = None,
                 ny: Optional[int] = None,
                 nz: Optional[int] = None,
                 # Plasma & Langmuir probe
                 q_parallel: Optional[float] = None,  # [W/m^2]
                 Te_eV: float = 15.0,  # [eV] (illustrative)
                 Jsat: float = 2.0e4,  # [A/m^2] (illustrative; area set by jsat_convention)
                 jsat_convention: Optional[str] = None,  # 'floor_normal' or 'parallel'
                 gamma: float = 7.0,  # sheath factor
                 alpha_B_deg: float = 2.0,  # magnetic grazing angle [degrees]
                 include_recombination: bool = True,  # 13.6 eV deuterium neutralization
                 secondary_electron_emission: float = 0.0,  # delta_e
                 sheath_model: str = "fixed",  # 'fixed' or 'kinetic'
                 plasma_source: Optional[PlasmaHeatSource] = None,
                 # Spatial profile
                 profile: Union[str, HeatFluxProfile, Callable] = "uniform",
                 profile_kwargs: Optional[Dict[str, Any]] = None,
                 # Surface emissivity override (float or callable eps(T))
                 sample_emissivity: Optional[Union[float, Callable]] = None,
                 # Boundary conditions & Contact conduction
                 T_vessel: Temperature = 300.0,  # [K], constant or callable T(t)
                 T_graphite: Temperature = 300.0,  # [K], constant or callable T(t)
                 h_contact: Optional[float] = None,  # [W/(m^2*K)] sets both side and bottom
                 h_contact_side: float = 0.0,
                 h_contact_bottom: float = 0.0,
                 emissivity_graphite: float = 0.85,
                 # Dynamic thermal expansion gap closure
                 gap_closure: bool = False,
                 initial_gap_radial: float = 1.0e-4,  # [m] (100 um clearance)
                 h_contact_closed: float = 1500.0,  # [W/(m^2*K)]
                 gap_model: Optional[GapClosureModel] = None,
                 # Liquid metal, evaporation, vapor shielding & divertlet
                 evaporation: Union[bool, Any] = True,
                 evaporation_coeff: float = 1.0,
                 vapor_shielding: Union[bool, str, Any] = "none",
                 vapor_shielding_kwargs: Optional[Dict[str, Any]] = None,
                 divertlet: bool = False,
                 divertlet_cavity: Optional[Any] = None,
                 divertlet_kwargs: Optional[Dict[str, Any]] = None,
                 cps_hydraulics: Optional[Any] = None):

        # Material setup
        self.material = get_material(material)
        if sample_emissivity is not None:
            # Surface condition sets emissivity; keep the database entry unchanged.
            self.material = deepcopy(self.material)
            self.material.emissivity = sample_emissivity

        # Geometry & structured mesh setup (composed objects take precedence)
        if mesh is not None:
            if not isinstance(mesh, StructuredMesh):
                raise TypeError(f"mesh must be a StructuredMesh, got {type(mesh).__name__}")
            if geometry is not None and geometry is not mesh and geometry is not mesh.spec:
                raise ValueError("Conflicting geometry and mesh arguments; pass either mesh or geometry")
            if any(v is not None for v in (nx, ny, nz)):
                warnings.warn(
                    "nx/ny/nz are ignored when a pre-built StructuredMesh is passed via mesh=...",
                    UserWarning,
                    stacklevel=2,
                )
            self.geometry = mesh
        elif isinstance(geometry, StructuredMesh):
            if any(v is not None for v in (nx, ny, nz)):
                warnings.warn(
                    "nx/ny/nz are ignored when a pre-built StructuredMesh/SampleGeometry is passed via geometry=...",
                    UserWarning,
                    stacklevel=2,
                )
            self.geometry = geometry
        elif isinstance(geometry, SampleSpec):
            self.geometry = StructuredMesh.from_sample(
                geometry,
                nx=31 if nx is None else nx,
                ny=31 if ny is None else ny,
                nz=20 if nz is None else nz,
            )
        elif geometry is not None:
            raise TypeError(
                f"SampleSimulation geometry must be SampleSpec, StructuredMesh, or SampleGeometry, got {type(geometry).__name__}"
            )
        else:
            self.geometry = SampleGeometry(
                cross_section=cross_section,
                diameter_mm=diameter_mm,
                width_mm=width_mm,
                length_mm=length_mm,
                thickness_mm=thickness_mm,
                toroidal_tilt_deg=toroidal_tilt_deg,
                bevel_type=bevel_type,
                nx=31 if nx is None else nx,
                ny=31 if ny is None else ny,
                nz=20 if nz is None else nz,
            )
        self.mesh = self.geometry
        self.spec = self.geometry.spec

        # Plasma heat source setup
        if plasma_source is not None:
            # An explicitly configured source owns its angle and waveform.
            self.plasma = plasma_source
        else:
            if q_parallel is not None:
                self.plasma = PlasmaHeatSource(
                    q_parallel=q_parallel,
                    alpha_B_deg=alpha_B_deg
                )
            else:
                if jsat_convention is None:
                    warnings.warn(JSAT_CONVENTION_WARNING, UserWarning, stacklevel=2)
                    jsat_convention = "floor_normal"
                probe = LangmuirProbeData(
                    Te_eV=Te_eV,
                    Jsat=Jsat,
                    gamma=gamma,
                    alpha_B_deg=alpha_B_deg,
                    include_recombination=include_recombination,
                    secondary_electron_emission=secondary_electron_emission,
                    sheath_model=sheath_model,
                    jsat_convention=normalize_jsat_convention(jsat_convention)
                )
                self.plasma = PlasmaHeatSource(probe_data=probe)

        # Profile setup
        self.profile = self._build_profile(profile, profile_kwargs or {})

        # Boundary conditions setup
        if h_contact is not None:
            h_side = h_contact
            h_bottom = h_contact
        else:
            h_side = h_contact_side
            h_bottom = h_contact_bottom

        if gap_model is not None:
            active_gap_model = gap_model
        elif gap_closure:
            active_gap_model = GapClosureModel(
                initial_gap_radial=initial_gap_radial,
                h_contact_closed=h_contact_closed,
                T_ref=float(T_graphite(0.0)) if callable(T_graphite) else T_graphite,
                enabled=True
            )
        else:
            active_gap_model = None

        # Evaporation setup
        from .evaporation import create_evaporation_model, EvaporationModel, NoEvaporation
        if isinstance(evaporation, EvaporationModel):
            active_evap_model = None if isinstance(evaporation, NoEvaporation) else evaporation
        elif evaporation:
            model = create_evaporation_model(self.material, alpha_e=evaporation_coeff, enabled=True)
            active_evap_model = None if isinstance(model, NoEvaporation) else model
        else:
            active_evap_model = None

        # Vapor shielding setup
        from .vapor_shielding import create_vapor_shielding_model, VaporShieldingModel, NoVaporShielding
        if isinstance(vapor_shielding, VaporShieldingModel):
            active_shielding_model = None if isinstance(vapor_shielding, NoVaporShielding) else vapor_shielding
        elif vapor_shielding and str(vapor_shielding).lower() not in ("none", "false", "off"):
            shield_name = "sigmoid" if vapor_shielding is True else str(vapor_shielding)
            shield_kwargs = dict(vapor_shielding_kwargs or {})
            if shield_name.lower() in ("areal_density", "density", "column"):
                lm = getattr(self.material, "liquid", self.material)
                shield_kwargs.setdefault("molar_mass", getattr(lm, "molar_mass", 0.006941))
            model = create_vapor_shielding_model(shield_name, **shield_kwargs)
            active_shielding_model = None if isinstance(model, NoVaporShielding) else model
        else:
            active_shielding_model = None

        # Divertlet cavity setup
        if divertlet_cavity is not None:
            active_divertlet = divertlet_cavity
        elif divertlet:
            from .divertlet import DivertletCavity
            d_kwargs = dict(divertlet_kwargs or {})
            target_area = float(np.sum(self.geometry.cell_area[self.geometry.mask_2d]))
            molar_mass = (self.material.liquid.molar_mass if hasattr(self.material, "liquid")
                          else (self.material.molar_mass if hasattr(self.material, "molar_mass") else 0.006941))
            d_kwargs.setdefault("target_area_m2", target_area)
            d_kwargs.setdefault("molar_mass", molar_mass)
            active_divertlet = DivertletCavity(**d_kwargs)
        else:
            active_divertlet = None

        # CPS Hydraulics setup
        if cps_hydraulics is not None:
            active_hydraulics = cps_hydraulics
        elif hasattr(self.material, "pore_radius_m"):
            from .cps_hydraulics import CPSHydraulics
            active_hydraulics = CPSHydraulics(
                pore_radius_m=self.material.pore_radius_m,
                porosity=self.material.porosity,
                permeability_m2=self.material.permeability_m2,
                wick_length_m=self.geometry.thickness
            )
        else:
            active_hydraulics = None

        if boundary is not None:
            if not isinstance(boundary, BoundaryConditions):
                raise TypeError(f"boundary must be a BoundaryConditions instance, got {type(boundary).__name__}")
            ignored = []
            if callable(T_vessel) or T_vessel != 300.0:
                ignored.append("T_vessel")
            if callable(T_graphite) or T_graphite != 300.0:
                ignored.append("T_graphite")
            if emissivity_graphite != 0.85:
                ignored.append("emissivity_graphite")
            if h_contact is not None:
                ignored.append("h_contact")
            if h_contact_side != 0.0:
                ignored.append("h_contact_side")
            if h_contact_bottom != 0.0:
                ignored.append("h_contact_bottom")
            if gap_closure:
                ignored.append("gap_closure")
            if gap_model is not None:
                ignored.append("gap_model")
            if evaporation is not True:
                ignored.append("evaporation")
            if evaporation_coeff != 1.0:
                ignored.append("evaporation_coeff")
            if vapor_shielding != "none":
                ignored.append("vapor_shielding")
            if vapor_shielding_kwargs is not None:
                ignored.append("vapor_shielding_kwargs")
            if divertlet:
                ignored.append("divertlet")
            if divertlet_cavity is not None:
                ignored.append("divertlet_cavity")
            if divertlet_kwargs is not None:
                ignored.append("divertlet_kwargs")
            if cps_hydraulics is not None:
                ignored.append("cps_hydraulics")
            if ignored:
                warnings.warn(
                    f"Flat boundary kwargs ({', '.join(ignored)}) are ignored when boundary= is provided",
                    UserWarning,
                    stacklevel=2,
                )
            self.boundary = boundary
        else:
            self.boundary = BoundaryConditions(
                T_vessel=T_vessel,
                T_graphite=T_graphite,
                emissivity_graphite=emissivity_graphite,
                h_contact_side=h_side,
                h_contact_bottom=h_bottom,
                gap_model=active_gap_model,
                evaporation_model=active_evap_model,
                vapor_shielding_model=active_shielding_model,
                divertlet_cavity=active_divertlet,
                cps_hydraulics=active_hydraulics
            )

        # Solver and latest result cache
        self.solver_3d: Optional[Solver3D] = None
        self.last_result: Optional[SimulationResult] = None
        self.last_result_1d: Optional[Result1D] = None
        self._last_run_mode: Optional[str] = None
        self._last_1d_surface_flux_prescribed: bool = False

    def _build_profile(self, profile: Union[str, HeatFluxProfile, Callable],
                       kwargs: Dict[str, Any]) -> HeatFluxProfile:
        """Parse profile specification into a HeatFluxProfile instance."""
        if isinstance(profile, HeatFluxProfile):
            return profile
        if callable(profile):
            return CustomProfile(func=profile)

        p_name = str(profile).strip().lower().replace("-", "_").replace(" ", "_")
        if p_name in ("uniform", "flat", "homogeneous"):
            return UniformProfile()
        elif p_name in ("gaussian", "gauss"):
            return GaussianProfile(**kwargs)
        elif p_name in ("sol", "exponential", "sol_exponential", "exp"):
            return ExponentialSOLProfile(**kwargs)
        elif p_name in ("eich", "eich_profile"):
            return EichProfile(**kwargs)
        else:
            raise ValueError(f"Unknown heat flux profile '{profile}'. "
                             f"Available: 'uniform', 'gaussian', 'sol_exponential', 'eich'")

    def run(self,
            t_total: Optional[float] = None,
            dt: float = 0.01,
            T_initial: float = 300.0,
            method: Literal["implicit", "explicit"] = "implicit",
            snapshot_interval: Optional[float] = None,
            surface_flux=None,
            *,
            duration: Optional[float] = None) -> SimulationResult:
        """
        Run 3D finite volume transient thermal simulation.

        Parameters:
        -----------
        t_total / duration : Simulation time [s] (default 5.0 s)
        dt : Time step [s] (default 0.01 s = 10 ms)
        T_initial : Initial sample temperature [K] (default 300 K)
        method : 'implicit' (nonlinear backward Euler) or 'explicit' (CFL subcycling)
        snapshot_interval : Interval to save full 3D temperature fields [s]
        surface_flux : Incident normal flux [W/m^2], (nx, ny) array or callable of time returning one.

        Returns:
        --------
        result : SimulationResult containing time series, snapshots, and energy balance
        """
        if t_total is not None and duration is not None and not np.isclose(t_total, duration):
            raise ValueError("Pass either duration or t_total, not conflicting values")
        sim_duration = 5.0 if (t_total is None and duration is None) else float(duration if duration is not None else t_total)
        solver = Solver3D(
            geometry=self.geometry,
            material=self.material,
            plasma_source=self.plasma,
            profile=self.profile,
            boundary=self.boundary,
            surface_flux=surface_flux
        )
        result = solver.solve(
            t_total=sim_duration,
            dt=dt,
            T_initial=T_initial,
            method=method,
            snapshot_interval=snapshot_interval
        )
        self.solver_3d = solver
        self.last_result = result
        self._last_run_mode = "3d"
        return self.last_result

    def run_1d(self,
               t_total: Optional[float] = None,
               dt: float = 0.005,
               T_initial: float = 300.0,
               nz: int = 50,
               x: float = 0.0,
               y: float = 0.0,
               method: Literal["implicit", "explicit"] = "implicit",
               surface_flux=None,
               *,
               duration: Optional[float] = None) -> Result1D:
        """
        Run a local depth column at physical coordinates (x, y), default center.

        surface_flux optionally supplies incident W/m^2 at the column as a scalar or callable of time.
        Otherwise applies the configured profile (re-evaluated in time for time-dependent
        profiles) and the local bevel orientation. Lateral conduction and side
        losses require run(), the 3D model. For a rooftop, a column exactly on the
        ridge (y=0) follows the y>=0 (negative tilt) convention.
        """
        g = self.geometry
        if (not np.isfinite(x) or not np.isfinite(y)
                or abs(x) > g.width/2 or abs(y) > g.length/2
                or (g.cross_section == "circular" and x*x+y*y > (g.diameter/2)**2)):
            raise ValueError("The requested 1D column lies outside the sample")

        def profile_factor(t):
            factor = float(self.profile.evaluate_at(x, y, t))
            if not np.isfinite(factor) or factor < 0:
                raise ValueError("Heat-flux profile must be finite and nonnegative")
            return factor

        static_factor = None if surface_flux is not None or self.profile.time_dependent else profile_factor(None)

        def local_flux(t):
            if surface_flux is not None:
                return float(surface_flux(t) if callable(surface_flux) else surface_flux)
            factor = static_factor if static_factor is not None else profile_factor(t)
            return float(self.plasma.calculate_surface_heat_flux(
                t, g.toroidal_tilt_deg, g.bevel_type,
                Y_coord=np.asarray(y), radial_profile_factor=factor))

        if t_total is not None and duration is not None and not np.isclose(t_total, duration):
            raise ValueError("Pass either duration or t_total, not conflicting values")
        sim_duration = 5.0 if (t_total is None and duration is None) else float(duration if duration is not None else t_total)
        solver_1d = Solver1D(
            thickness_mm=self.geometry.thickness_mm,
            material=self.material,
            plasma_source=self.plasma,
            toroidal_tilt_deg=self.geometry.toroidal_tilt_deg,
            nz=nz,
            boundary=self.boundary,
            surface_flux=local_flux
        )
        result_1d = solver_1d.solve(
            t_total=sim_duration,
            dt=dt,
            T_initial=T_initial,
            method=method
        )
        self.last_result_1d = result_1d
        self._last_1d_surface_flux_prescribed = surface_flux is not None
        self._last_run_mode = "1d"
        return self.last_result_1d

    def _flux_summary(self):
        if (self._last_run_mode == "1d" and self.last_result_1d is not None
                and self._last_1d_surface_flux_prescribed):
            flux0 = self.last_result_1d.q_plasma_history[0] / 1e6
            return (f"Prescribed surface heat flux (1D run):\n"
                    f"  Perpendicular heat flux:       {flux0:.2f} MW/m² (t = 0)\n")
        if self.last_result is not None and self.solver_3d is not None and self.solver_3d.surface_flux is not None:
            peak = self.last_result.q_plasma_history[0] / 1e6
            return (f"Prescribed surface heat flux (3D run):\n"
                    f"  Peak perpendicular heat flux:  {peak:.2f} MW/m² (t = 0)\n")
        g = self.geometry
        q_par = self.plasma.get_q_parallel(0.0)
        alpha0 = self.plasma.get_alpha_B(0.0)
        sin_theta = self.plasma.compute_sin_theta_inc(
            toroidal_tilt_deg=g.toroidal_tilt_deg,
            bevel_type=g.bevel_type,
            Y_coord=g.centroid_y,
            t=0.0,
            front_fraction=g.rooftop_front_fraction
        )
        profile = self.profile.evaluate_at(g.centroid_x, g.centroid_y, 0.0)
        flux_map = q_par*np.broadcast_to(sin_theta*profile, g.X.shape)
        q_perp_max = float(np.max(flux_map[g.mask_2d]))
        alpha_text = (f"{alpha0:.2f}° at t=0 (time series)" if self.plasma.alpha_is_time_dependent
                      else f"{alpha0:.2f}°")

        return (
            f"Plasma & Heat Flux Configuration:\n"
            f"  Parallel heat flux q_parallel: {q_par/1e6:.2f} MW/m² (t = 0)\n"
            f"  Field grazing angle (alpha_B): {alpha_text}\n"
            f"  Sample toroidal tilt:          {g.toroidal_tilt_deg:.2f}°\n"
            f"  Peak sin(theta_incidence):     {np.max(sin_theta):.4f}\n"
            f"  Peak perpendicular heat flux:  {q_perp_max/1e6:.2f} MW/m² (t = 0)\n"
            f"  Tilt amplification factor:     {np.max(sin_theta) / np.sin(np.radians(max(alpha0, 0.05))):.2f}x\n"
            f"  Radial profile:                {type(self.profile).__name__}\n"
        )

    def summary(self) -> str:
        """Return formatted summary of model setup and latest simulation results."""
        res_str = ""
        if self.last_result is not None:
            r = self.last_result
            res_str = (
                f"\n--- Simulation Results (t = {r.time[-1]:.2f} s) ---\n"
                f"  Peak surface temperature: {r.peak_temperature:.1f} K "
                f"({r.peak_temperature - 273.15:.1f} °C)\n"
                f"  Final mean surface T:     {r.T_mean_surface[-1]:.1f} K\n"
                f"  Final bottom center T:    {r.T_bottom_center[-1]:.1f} K\n"
                f"  Material melting point:   {self.material.melting_point:.1f} K\n"
                f"  Thermal status:           {'MELTING THRESHOLD REACHED (phase change not modeled)' if r.melted else 'BELOW MELTING THRESHOLD'}\n"
                f"  Energy input:             {r.energy_in[-1]/1e3:.2f} kJ\n"
                f"  Energy radiated (top):    {r.energy_radiated_top[-1]/1e3:.2f} kJ\n"
                f"  Energy lost to graphite:  {r.energy_lost_graphite[-1]/1e3:.2f} kJ\n"
                f"  Energy stored internally: {r.energy_internal_change[-1]/1e3:.2f} kJ\n"
                f"  Max energy closure error: {np.max(np.abs(r.energy_balance_error_percent)):.4f} %\n"
                f"  Gap closure activated:    {'YES (at t = ' + f'{r.gap_closure_time:.2f} s)' if r.gap_closed else ('NO (gap remained open)' if r.gap_radial_history is not None else 'N/A')}"
            )

        info = (
            f"===========================================================\n"
            f"          DiMES Tokamak Divertor Thermal Model             \n"
            f"===========================================================\n"
            f"Material: {self.material.name} ({self.material.description})\n"
            f"Melting Point: {self.material.melting_point} K\n"
            f"\n{self.geometry.summary()}\n\n"
            f"{self._flux_summary()}"
            f"\nBoundary Conditions:\n"
            f"  Vacuum vessel temperature:     {self._temperature_text(self.boundary.T_vessel)}\n"
            f"  Surrounding graphite temp:     {self._temperature_text(self.boundary.T_graphite)}\n"
            f"  Graphite emissivity:           {self.boundary.emissivity_graphite:.2f}\n"
            f"  Contact conductance (side):    {self.boundary.h_contact_side:.1f} W/(m²*K)\n"
            f"  Contact conductance (bottom):  {self.boundary.h_contact_bottom:.1f} W/(m²*K)\n"
            f"  Heat loss mechanism:           {'Pure radiation' if (self.boundary.h_contact_side == 0 and self.boundary.h_contact_bottom == 0) else 'Radiation + Conduction'}\n"
            f"{res_str}\n"
            f"==========================================================="
        )
        return info

    @staticmethod
    def _temperature_text(value) -> str:
        if callable(value):
            return f"time-dependent ({float(value(0.0)):.1f} K at t = 0)"
        return f"{value:.1f} K"

    def plot_overview(self, save_path: Optional[str] = None, show: bool = False) -> plt.Figure:
        """Plot executive 4-panel dashboard."""
        if self.last_result is None:
            raise RuntimeError("Must run simulation before plotting overview. Call sim.run() first.")
        return plot_summary_dashboard(self.last_result, save_path=save_path, show=show)

    def plot_history(self, save_path: Optional[str] = None, show: bool = False) -> plt.Figure:
        """Plot time evolution of temperatures."""
        if self.last_result is None:
            raise RuntimeError("Must run simulation before plotting history. Call sim.run() first.")
        return plot_temperature_history(self.last_result, save_path=save_path, show=show)

    def plot_surface(self, save_path: Optional[str] = None, snapshot_idx: int = -1, show: bool = False) -> plt.Figure:
        """Plot 2D surface temperature distribution."""
        if self.last_result is None:
            raise RuntimeError("Must run simulation before plotting surface. Call sim.run() first.")
        return plot_surface_temperature_map(self.last_result, snapshot_idx=snapshot_idx, save_path=save_path, show=show)

    def plot_depth(self, save_path: Optional[str] = None, show: bool = False) -> plt.Figure:
        """Plot internal depth profiles."""
        if self.last_result is None:
            raise RuntimeError("Must run simulation before plotting depth. Call sim.run() first.")
        return plot_depth_profiles(self.last_result, save_path=save_path, show=show)

    def plot_energy(self, save_path: Optional[str] = None, show: bool = False) -> plt.Figure:
        """Plot energy balance breakdown."""
        if self.last_result is None:
            raise RuntimeError("Must run simulation before plotting energy. Call sim.run() first.")
        return plot_energy_balance(self.last_result, save_path=save_path, show=show)


class PFCSimulation:
    """Backend-agnostic orchestrator for plasma-facing component thermal simulations.

    Supports any solver backend through a single ``run(duration=..., dt=..., T_initial=...)``
    interface:

    - **Pre-built solver:** ``PFCSimulation(solver=cad_solver)``,
      ``PFCSimulation(solver=head_solver)``, ``PFCSimulation(solver=button_solver)``,
      etc.
    - **Multi-material coupled head:** ``PFCSimulation(geometry=DiMESHeadGeometry(...), materials={"sample": Tungsten, "head": Graphite}, ...)``.
    - **Tetrahedral CAD assembly (including actively cooled tiles):**
      ``PFCSimulation(mesh=cad_mesh, h_contact=750.0, convective_cooling=...)``.
    - **Single-material sample:**
      ``PFCSimulation(material="tungsten", width_mm=100.0, ...)`` or
      ``PFCSimulation(geometry=SampleSpec(...), mesh=mesh, material=Tungsten, boundary=bc)``
      delegates to :class:`SampleSimulation`.
    """

    _WRAPPER_ATTRS = frozenset({"_delegate", "solver", "_last_result"})

    def __init__(self, *, solver: Optional[Any] = None, materials: Optional[Dict[str, Any]] = None, **kwargs):
        object.__setattr__(self, "_delegate", None)
        object.__setattr__(self, "solver", None)
        object.__setattr__(self, "_last_result", None)

        if solver is not None:
            if not hasattr(solver, "solve") and not hasattr(solver, "run"):
                raise TypeError(f"solver must provide a .solve() or .run() method, got {type(solver).__name__}")
            if materials is not None or kwargs:
                extra = sorted(list(kwargs.keys()) + (["materials"] if materials is not None else []))
                raise TypeError(f"PFCSimulation(solver=...) does not accept extra configuration kwargs: {extra}")
            object.__setattr__(self, "solver", solver)
            return

        geometry = kwargs.get("geometry")
        mesh = kwargs.get("mesh")

        # Auto-dispatch CADMesh -> CADAssemblySolver
        if mesh is not None and type(mesh).__name__ == "CADMesh":
            from copy import copy as shallow_copy
            from .cad.thermal import CADAssemblySolver
            target_mesh = mesh
            if materials is not None:
                for part_name in materials:
                    if part_name not in mesh.assembly.parts:
                        raise KeyError(
                            f"Unknown CAD part {part_name!r}; available: {list(mesh.assembly.parts)}"
                        )
                # Copy mesh/assembly/parts shallowly so caller's CADMesh is never mutated.
                new_parts = {k: shallow_copy(v) for k, v in mesh.assembly.parts.items()}
                for part_name, mat in materials.items():
                    new_parts[part_name].assign_material(mat)
                new_assembly = shallow_copy(mesh.assembly)
                new_assembly.parts = new_parts
                target_mesh = shallow_copy(mesh)
                target_mesh.assembly = new_assembly
            cad_kwargs = {k: v for k, v in kwargs.items() if k not in ("mesh", "geometry")}
            object.__setattr__(self, "solver", CADAssemblySolver(target_mesh, **cad_kwargs))
            return

        # Auto-dispatch DiMESHeadGeometry / DiMESMultiButtonGeometry -> DiMESHeadSolver
        if geometry is not None and type(geometry).__name__ in ("DiMESHeadGeometry", "DiMESMultiButtonGeometry"):
            from .dimes_head.solver import DiMESHeadSolver
            head_kwargs = {k: v for k, v in kwargs.items() if k != "geometry"}
            if materials is not None:
                head_kwargs["materials"] = materials
            object.__setattr__(self, "solver", DiMESHeadSolver(geometry=geometry, **head_kwargs))
            return

        if materials is not None:
            raise ValueError(
                "materials dict is supported for multi-material geometries (DiMESHeadGeometry, CADMesh); "
                "for single-material samples pass material=..."
            )

        # Single-material sample (composed SampleSpec/StructuredMesh or flat kwargs)
        object.__setattr__(self, "_delegate", SampleSimulation(**kwargs))

    def __setattr__(self, name: str, value: Any) -> None:
        if name in self._WRAPPER_ATTRS:
            object.__setattr__(self, name, value)
            return
        delegate = self.__dict__.get("_delegate")
        if delegate is not None:
            setattr(delegate, name, value)
            return
        solver = self.__dict__.get("solver")
        if solver is not None:
            setattr(solver, name, value)
            return
        object.__setattr__(self, name, value)

    def __setstate__(self, state: Dict[str, Any]) -> None:
        if "_delegate" not in state and "solver" not in state:
            # Restore v0.1.0 flat PFCSimulation / DiMESSimulation pickle into SampleSimulation.
            inner = SampleSimulation.__new__(SampleSimulation)
            inner.__dict__.update(state)
            object.__setattr__(self, "_delegate", inner)
            object.__setattr__(self, "solver", None)
            object.__setattr__(self, "_last_result", state.get("last_result"))
        else:
            self.__dict__.update(state)

    @property
    def last_result(self):
        if self._delegate is not None:
            return self._delegate.last_result
        return self._last_result

    def run(self, duration: Optional[float] = None, *args, t_total: Optional[float] = None, **kwargs):
        """Run the underlying solver backend and cache the result in ``self.last_result``."""
        if t_total is not None and duration is not None and not np.isclose(t_total, duration):
            raise ValueError("Pass either duration or t_total, not conflicting values")
        sim_duration = duration if duration is not None else t_total

        if self._delegate is not None:
            if sim_duration is not None:
                res = self._delegate.run(sim_duration, *args, **kwargs)
            else:
                res = self._delegate.run(*args, **kwargs)
            self._last_result = res
            return res

        if args:
            raise TypeError(
                "When wrapping an explicit solver backend, pass parameters as keywords "
                "(e.g. sim.run(duration=..., dt=..., q_perp=...))"
            )

        if hasattr(self.solver, "solve"):
            if sim_duration is not None:
                kwargs["duration"] = sim_duration
            res = self.solver.solve(**kwargs)
        else:
            if sim_duration is not None:
                kwargs["duration"] = sim_duration
            res = self.solver.run(**kwargs)
        self._last_result = res
        return res

    def __getattr__(self, name: str):
        delegate = self.__dict__.get("_delegate")
        if delegate is not None:
            return getattr(delegate, name)
        solver = self.__dict__.get("solver")
        if solver is not None and hasattr(solver, name):
            return getattr(solver, name)
        raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")


# Compatibility alias for earlier scripts.
DiMESSimulation = PFCSimulation
