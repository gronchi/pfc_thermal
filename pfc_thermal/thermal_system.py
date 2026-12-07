"""Conservative thermal graph shared by the depth and 3D solvers.

Cell masses are fixed at initialization. Boundary faces have their own
temperatures, separated from cell centers by a conductive resistance.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.optimize import brentq
from copy import deepcopy
from .divertlet import K_BOLTZMANN, AVOGADRO

VACUUM_FACE = 3


class ThermalSystem:
    def __init__(self, material, boundary, volumes, edges, faces, side_contact=None):
        self.mat, self.bc = material, boundary
        self.volumes = np.asarray(volumes, float)
        self.size = len(self.volumes)
        self.e1, self.e2, self.earea, self.d1, self.d2 = edges
        self.cells, self.areas, self.distances, self.kinds = faces
        self.side_contact = side_contact
        self._cavity_dt = None
        self._boundary_pressure = self._boundary_density = 0.0
        self.set_time(0.)
        self.rows = np.concatenate((self.e1, self.e2, np.arange(self.size)))
        self.cols = np.concatenate((self.e2, self.e1, np.arange(self.size)))

    def set_time(self, t):
        """Evaluate vessel/graphite reservoir temperatures for forcing time t."""
        self.time = float(t)
        vessel_facing = (self.kinds == 0) | (self.kinds == VACUUM_FACE)
        self.environment = np.where(vessel_facing, self.bc.vessel_temperature(t),
                                    self.bc.graphite_temperature(t))

    def initialize(self, temperature):
        self.initial = float(temperature)
        self.mass = self.mat.rho(np.full(self.size, temperature)) * self.volumes
        if np.any(~np.isfinite(self.mass)) or np.any(self.mass <= 0):
            raise ValueError("Material density must be finite and positive")
        self._cavity_dt = None
        self._boundary_pressure = self._boundary_density = 0.0
        cavity = self.bc.divertlet_cavity
        if cavity is not None:
            cavity.reset()
        hyd = self.bc.cps_hydraulics
        if hyd is not None:
            hyd.reset()
        self.hydraulics_faces = ([deepcopy(hyd) for _ in range(np.sum(self.kinds == 0))]
                                if hyd is not None else [])
        self._reset_step_diagnostics()

    def _reset_step_diagnostics(self):
        self.last_evap_energy = self.last_shield_energy = self.last_evap_mass = 0.0
        self.last_vacuum_energy = 0.0

    def _evap_kwargs(self):
        if self.bc.divertlet_cavity is None:
            return {}
        return {"P_back": self._boundary_pressure,
                "T_vapor": self.bc.divertlet_cavity.T_gas}

    def _shield_kwargs(self):
        cavity = self.bc.divertlet_cavity
        return ({} if cavity is None else
                {"column_density": self._boundary_density*cavity.recess_depth_m})

    def _record_step(self, face, incident, dt, end_time, explicit=False):
        """Use exactly the fluxes that advanced the thermal energy."""
        _, qe, qs, j = self.decompose_face_loss(face, incident)
        top = self.kinds == 0
        areas = self.areas[top]
        self.last_evap_energy += dt*float(np.sum(areas*qe))
        self.last_shield_energy += dt*float(np.sum(areas*qs))
        self.last_evap_mass += dt*float(np.sum(areas*j))
        cavity = self.bc.divertlet_cavity
        if cavity is not None:
            if explicit and not cavity.quasi_steady:
                cavity.update(dt, float(np.average(face[top], weights=areas)),
                              float(np.average(j, weights=areas)))
            else:
                cavity.commit(self._boundary_density, dt)
        lm = getattr(self.mat, "liquid", self.mat)
        if self.hydraulics_faces and hasattr(lm, "P_sat"):
            for hyd, temp, flux in zip(self.hydraulics_faces, face[top], j):
                hyd.update(dt, lm, float(temp), float(flux), end_time)
            aggregate = self.bc.cps_hydraulics
            aggregate.film_thickness_m = min(h.film_thickness_m for h in self.hydraulics_faces)
            dry_times = [h.dryout_time for h in self.hydraulics_faces if h.dryout_occurred]
            aggregate.dryout_occurred = bool(dry_times)
            aggregate.dryout_time = min(dry_times) if dry_times else None

    def _loss(self, face_T, contact, incident=None):
        eps = self.mat.eps(face_T)
        top = self.kinds == 0
        vessel_facing = top | (self.kinds == VACUUM_FACE)
        h = np.empty_like(face_T)
        env = self.environment
        h[vessel_facing] = self.bc.linearized_top_radiation_coeff(
            face_T[vessel_facing], eps[vessel_facing], env[vessel_facing])
        h[~vessel_facing] = self.bc.linearized_graphite_gap_coeff(
            face_T[~vessel_facing], eps[~vessel_facing], env[~vessel_facing])
        eff_contact = np.where(self.kinds == VACUUM_FACE, 0.0, contact)
        loss = (h + eff_contact) * (face_T - env)

        # Evaporative heat loss on top surface faces
        from .evaporation import NoEvaporation
        from .vapor_shielding import NoVaporShielding
        evap = getattr(self.bc, "evaporation_model", None)
        if isinstance(evap, NoEvaporation):
            evap = None
        shielding = getattr(self.bc, "vapor_shielding_model", None)
        if isinstance(shielding, NoVaporShielding):
            shielding = None

        if evap is not None and np.any(top):
            q_evap = evap.heat_flux(face_T[top], **self._evap_kwargs())
            loss[top] += q_evap

        # Vapor shielding on top faces: effective loss += eta_vs * incident
        if shielding is not None and incident is not None and np.any(top):
            m_dot = (evap.mass_flux(face_T[top], **self._evap_kwargs())
                     if evap is not None else np.zeros(np.sum(top)))
            eta_vs = shielding.shielding_fraction(face_T[top], m_dot, **self._shield_kwargs())
            loss[top] += eta_vs * incident[top]

        return loss

    def _loss_and_slope(self, face_T, contact, incident=None):
        loss = self._loss(face_T, contact, incident)
        step = np.maximum(1e-3, np.abs(face_T)*1e-6)
        slope = (self._loss(face_T+step, contact, incident)
                 - self._loss(face_T-step, contact, incident))/(2*step)
        if np.any(slope < -1e-8):
            raise ValueError("Boundary heat loss must be monotone in temperature")
        return loss, np.maximum(slope, 0.)

    def decompose_face_loss(self, face_T, incident=None):
        """
        Decomposes top face heat dissipation into:
        - q_rad: radiation to vessel [W/m^2]
        - q_evap: evaporative cooling flux [W/m^2]
        - q_shield: shielded power absorbed by vapor cloud [W/m^2]
        - m_dot_evap: mass evaporation flux [kg/(m^2*s)]
        """
        top = self.kinds == 0
        eps = self.mat.eps(face_T)
        env = self.environment
        q_rad = self.bc.linearized_top_radiation_coeff(face_T[top], eps[top], env[top]) * (face_T[top] - env[top])

        evap = getattr(self.bc, "evaporation_model", None)
        cavity = getattr(self.bc, "divertlet_cavity", None)
        shielding = getattr(self.bc, "vapor_shielding_model", None)

        if evap is not None and np.any(top):
            m_dot = evap.mass_flux(face_T[top], **self._evap_kwargs())
            q_evap = evap.heat_flux(face_T[top], **self._evap_kwargs())
        else:
            m_dot = np.zeros_like(q_rad)
            q_evap = np.zeros_like(q_rad)

        if shielding is not None and incident is not None and np.any(top):
            eta = shielding.shielding_fraction(face_T[top], m_dot, **self._shield_kwargs())
            q_shield = eta * incident[top]
        else:
            q_shield = np.zeros_like(q_rad)

        return q_rad, q_evap, q_shield, m_dot

    def state(self, T, incident):
        """Solve surface temperature and cavity particle balance together."""
        cavity = self.bc.divertlet_cavity
        if cavity is None:
            return self._state_fixed_pressure(T, incident)
        top = self.kinds == 0
        areas = self.areas[top]
        kg_per_atom = cavity.molar_mass/AVOGADRO
        kt = K_BOLTZMANN*cavity.T_gas
        if not cavity.quasi_steady and self._cavity_dt is None:
            self._boundary_density = cavity.n_vapor
            self._boundary_pressure = cavity.n_vapor*kt
            return self._state_fixed_pressure(T, incident)

        conductance = sum(cavity.conductances())
        if cavity.quasi_steady and conductance == 0:
            raise ValueError("A sealed cavity requires transient mode (quasi_steady=False)")
        storage = (0.0 if cavity.quasi_steady else cavity.volume_m3/self._cavity_dt)

        def balance(pressure):
            self._boundary_pressure = pressure
            self._boundary_density = pressure/kt
            result = self._state_fixed_pressure(T, incident)
            flux = self.decompose_face_loss(result[3], incident)[3]
            source = cavity.target_area_m2*float(np.average(flux, weights=areas))/kg_per_atom
            return (conductance+storage)*pressure/kt - storage*cavity.n_vapor - source

        # Bracket in pressure; evaporation-only source vanishes at large P.
        lower = balance(0.0)
        if lower == 0:
            pressure = 0.0
        else:
            upper = max(1.0, cavity.P_vapor*2)
            for _ in range(100):
                if balance(upper) >= 0:
                    break
                upper *= 2
            else:
                raise RuntimeError("Could not bracket coupled cavity pressure")
            pressure = brentq(balance, 0., upper, xtol=1e-12, rtol=1e-12)
        self._boundary_pressure = pressure
        self._boundary_density = pressure/kt
        return self._state_fixed_pressure(T, incident)

    def _state_fixed_pressure(self, T, incident):
        """Return net cell powers, diagonal stiffness, faces and face losses."""
        k = self.mat.k(T)
        if np.any(~np.isfinite(k)) or np.any(k <= 0):
            raise ValueError("Thermal conductivity must be finite and positive")
        conductance = self.earea/(self.d1/k[self.e1] + self.d2/k[self.e2])
        power = np.zeros(self.size)
        stiffness = np.zeros(self.size)
        exchange = conductance*(T[self.e2]-T[self.e1])
        np.add.at(power, self.e1, exchange)
        np.add.at(power, self.e2, -exchange)
        np.add.at(stiffness, self.e1, conductance)
        np.add.at(stiffness, self.e2, conductance)

        contact = np.zeros(len(self.cells))
        contact[self.kinds == 1] = self.bc.h_contact_bottom
        contact[self.kinds == 2] = (self.side_contact(T) if self.side_contact
                                   else self.bc.h_contact_side)
        resistance = self.distances/k[self.cells]
        center = T[self.cells]
        low = np.minimum(center, self.environment)
        from .evaporation import NoEvaporation
        evap = getattr(self.bc, "evaporation_model", None)
        if evap is not None and not isinstance(evap, NoEvaporation):
            low = np.where(self.kinds == 0, np.minimum(low, 1.0), low)
        high = np.maximum(center+resistance*incident, self.environment)
        face = np.clip(center, low, high)
        # Bracketed Newton solves conduction = incident - nonlinear face loss.
        for _ in range(60):
            loss, slope = self._loss_and_slope(face, contact, incident)
            residual = face-center+resistance*(loss-incident)
            if np.max(np.abs(residual), initial=0.) < 1e-10:
                break
            low = np.where(residual < 0, face, low)
            high = np.where(residual > 0, face, high)
            candidate = face-residual/(1+resistance*slope)
            face = np.where((candidate >= low) & (candidate <= high),
                            candidate, (low+high)/2)
        else:
            raise RuntimeError("Boundary-face temperature iteration did not converge")
        np.add.at(power, self.cells, self.areas*(incident-loss))
        np.add.at(stiffness, self.cells, self.areas*slope/(1+resistance*slope))
        return power, stiffness, conductance, face, loss

    def energy_change(self, T):
        return float(np.sum(self.mass*self.mat.enthalpy_change(T, self.initial)))

    def implicit_step(self, previous, dt, incident):
        """Backward Euler in enthalpy, iterated to a physical power residual.

        Linear solves are for temperature increments, never absolute Kelvin.
        Conductivity and gap-conductance derivatives are lagged in the Jacobian.
        Reservoir temperatures are those of the last set_time call; the solvers
        set the step end time, consistent with backward Euler losses.
        """
        self._reset_step_diagnostics()
        self._cavity_dt = dt
        try:
            T = previous.copy()
            first_power, first_stiffness = self.state(T, incident)[:2]
            scale = max(np.linalg.norm(first_power), np.linalg.norm(self.areas*incident), 1e-8)
            # Round-off floor: net powers are differences of gross conductive flows ~ stiffness*T,
            # so near a hot equilibrium the residual cannot fall below ~eps*stiffness*T.
            tolerance = 1e-9*scale + 1e-11 + 1e-13*np.linalg.norm(first_stiffness*T)
            for _ in range(60):
                power, stiffness, conductance, face, loss = self.state(T, incident)
                stored = self.mass*self.mat.enthalpy_change(T, previous)/dt
                residual = stored-power
                norm = np.linalg.norm(residual)
                if norm <= tolerance:
                    self._record_step(face, incident, dt, self.time)
                    return T, face, loss
                capacity = self.mass*self.mat.cp(T)/dt
                if np.any(~np.isfinite(capacity)) or np.any(capacity <= 0):
                    raise ValueError("Specific heat must be finite and positive")
                diag = capacity+stiffness
                matrix = sp.csr_matrix((np.concatenate((-conductance, -conductance, diag)),
                                       (self.rows, self.cols)), shape=(self.size, self.size))
                preconditioner = spla.LinearOperator(matrix.shape, matvec=lambda v: v/diag)
                delta, info = spla.cg(matrix, -residual, M=preconditioner,
                                     rtol=1e-10, atol=0., maxiter=500)
                if info != 0:
                    delta = spla.spsolve(matrix, -residual)
                # Damping also keeps iterates at physical absolute temperatures.
                damping = 1.
                for _ in range(20):
                    candidate = T+damping*delta
                    if np.all(candidate > 0) and np.all(np.isfinite(candidate)):
                        p = self.state(candidate, incident)[0]
                        candidate_residual = (self.mass*self.mat.enthalpy_change(candidate, previous)/dt-p)
                        if np.linalg.norm(candidate_residual) < norm:
                            T = candidate
                            break
                    damping *= .5
                else:
                    raise RuntimeError("Nonlinear thermal step stalled; reduce dt")
            raise RuntimeError("Nonlinear thermal step did not converge; reduce dt")
        finally:
            self._cavity_dt = None

    def temperature_from_increment(self, T, specific_energy):
        """Invert material enthalpy for an explicit energy increment."""
        T, specific_energy = np.broadcast_arrays(T, specific_energy)
        guess = T + specific_energy/self.mat.cp(T)
        low = np.where(specific_energy >= 0, T, 1e-9)
        high = np.maximum(T, np.maximum(guess, 2*T))
        if np.any(self.mat.enthalpy_change(low, T) > specific_energy):
            raise RuntimeError("Explicit step produced a nonphysical temperature; reduce dt")
        for _ in range(60):
            grow = self.mat.enthalpy_change(high, T) < specific_energy
            if not np.any(grow):
                break
            high = np.where(grow, high*2, high)
        else:
            raise RuntimeError("Could not bracket material enthalpy")
        new = np.clip(guess, low, high)
        for _ in range(100):
            residual = self.mat.enthalpy_change(new, T)-specific_energy
            correction = residual/self.mat.cp(new)
            if np.max(np.abs(correction), initial=0.) < 1e-10:
                return new
            low = np.where(residual <= 0, new, low)
            high = np.where(residual >= 0, new, high)
            candidate = new-correction
            # A latent interval can cause oscillation between sensible branches.
            # Require the Newton step to use at most half the remaining bracket.
            new = np.where((candidate >= low) & (candidate <= high)
                           & (np.abs(correction) <= .5*(high-low)),
                           candidate, (low+high)/2)
        raise RuntimeError("Enthalpy inversion did not converge")

    def explicit_step(self, previous, start, duration, incident_at):
        """Forward Euler in energy, with state-dependent diffusion/loss subcycling."""
        T = previous.copy()
        self._reset_step_diagnostics()
        self._cavity_dt = None
        t, end = start, start+duration
        self.last_step_peak_surface = -np.inf
        self.last_step_peak_any = float(T.max())
        integrated_input = integrated_top = integrated_graphite = 0.
        while t < end:
            self.set_time(t)
            incident = incident_at(t)
            power, stiffness, _, face, loss = self.state(T, incident)
            self.last_step_peak_surface = max(self.last_step_peak_surface,
                                             float(np.max(face[self.kinds == 0])))
            self.last_step_peak_any = max(self.last_step_peak_any, float(face.max()), float(T.max()))
            capacity = self.mass*self.mat.cp(T)
            if np.any(capacity <= 0) or np.any(~np.isfinite(capacity)):
                raise ValueError("Specific heat must be finite and positive")
            limit = np.min(np.divide(.45*capacity, stiffness,
                                    out=np.full_like(capacity, np.inf), where=stiffness > 0))
            # Limit property changes per substep as well as the linear CFL number.
            rate = np.abs(power)/capacity
            limit = min(limit, np.min(np.divide(.05*T, rate,
                        out=np.full_like(T, np.inf), where=rate > 0)))
            cavity = self.bc.divertlet_cavity
            if cavity is not None and not cavity.quasi_steady:
                # Resolve both escape and pressure-suppressed evaporation.
                sink = sum(cavity.conductances())
                evap = self.bc.evaporation_model
                if evap is not None:
                    top = self.kinds == 0
                    dp = max(1e-6, self._boundary_pressure*1e-5)
                    j0 = evap.mass_flux(face[top], **self._evap_kwargs())
                    j1 = evap.mass_flux(face[top], P_back=self._boundary_pressure+dp,
                                        T_vapor=cavity.T_gas)
                    dj = float(np.average((j0-j1)/dp, weights=self.areas[top]))
                    sink += (cavity.target_area_m2*dj*AVOGADRO/cavity.molar_mass
                             * K_BOLTZMANN*cavity.T_gas)
                if sink > 0:
                    limit = min(limit, .2*cavity.volume_m3/sink)
            step = min(end-t, limit)
            if step <= np.finfo(float).eps*max(1., abs(t)):
                raise RuntimeError("Explicit stability timestep is too small; use implicit")
            T = self.temperature_from_increment(T, step*power/self.mass)
            integrated_input += step*float(np.sum(self.areas*incident))
            integrated_top += step*float(np.sum(self.areas[self.kinds == 0]*loss[self.kinds == 0]))
            graphite = (self.kinds == 1) | (self.kinds == 2)
            vacuum = self.kinds == VACUUM_FACE
            integrated_graphite += step*float(np.sum(self.areas[graphite]*loss[graphite]))
            self.last_vacuum_energy += step*float(np.sum(self.areas[vacuum]*loss[vacuum]))
            self._record_step(face, incident, step, t+step, explicit=True)
            t += step
        return T, integrated_input, integrated_top, integrated_graphite
