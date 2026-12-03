from types import SimpleNamespace

import numpy as np

from draw_data import plot_temperature_map
from thermal_simulation import FREEZING_POINT, ThermalSimulation


class ThermalSimulationLinear(ThermalSimulation):
    """
    Vectorised version of ThermalSimulation: same parameters, same
    resistances, same steps of dT and same ice model, but the coefficients
    of every section are evaluated once per hour of weather, so that every
    step is one numpy operation over all the sections, and several steps
    can be combined into one.

    The heat into the water, q1 = (q R1 R2 + Teau R2 + Tair R1)/(Rt R1) - Teau/R1,
    simplifies to

        q1 = (T_eq - Teau) / Rt     with   T_eq = Tair + q R2

    (T_eq = Tair without heating). So one step of section j is

        new_T = T + a_j (T_eq,j - T),   a_j = dT v_j / (V_j cp_j Rt_j)

    then, with the ice model, the water and the ice of the section come to
    equilibrium (ThermalSimulation._ice_balance(): V_g = Q / (rho_g L_f)),
    then every value moves down one section and T_intake enters section 0.
    T_intake and the heating (hence q and the Dittus-Boelter exponent of
    Rconvw) can change from one hour to the next (one value per hour, see
    hour_count()); they are constant during an hour, like the weather.

    Time steps (m = steps_per_hour steps of dT per hour):
      1. No ice in the pipe: steps of dT (_dt_steps()) with
         dt_steps_before_ice=True. Otherwise (default, much faster), the m
         steps of the hour are combined into one closed form
         (_advance_hour()), which gives the same result, and an hour at the
         end of which ice has appeared is simulated again in steps of dT.
      2. Ice in the pipe: steps of one hour (_ice_hour_step()), while the
         sections with ice stay the same (steps of dT otherwise).
      3. With run(exact_freeze=True), an hour at the end of which an event
         searched (see ThermalSimulation.run()) has happened, e.g. the
         blockage with stop_at="blockage", is simulated again from its
         start in steps of dT, which gives the step of the event. Every
         step of the hour of the stop is recorded in `temperatures`, after
         the row of the start of the hour.

    Closed form of the m steps of an hour without ice (temperatures
    relative to Tf):

        C[n] = (1 - a_0)(1 - a_1)...(1 - a_{n-1})              (C[0] = 1)
        S[n] = sum_{j<n} a_j T_eq,j / C[j+1]                    (S[0] = 0)

        n >= m : T_end[n] = C[n] (T_start[n-m] / C[n-m] + S[n] - S[n-m])
                 (water already in the pipe, moved m sections)
        n <  m : T_end[n] = C[n] (T_intake + S[n])
                 (water that entered during the hour at the T_intake of
                 the hour, moved n sections)

    Water that was in the last m sections at the start of the hour has left
    the pipe and is simply not used.

    Step of one hour with ice: the water leaves every section with ice at
    Tf, so the water whose path during the hour crosses a section with ice
    starts again from Tf after the last one, r (T_start/C - S -> -S[r+1]
    above). The ice of a section with ice grows by V_g = Q / (rho_g L_f),
    Q being the heat lost during the hour, (Tf - T_eq) m dT / Rt, less the
    heat brought above Tf by the water entering the section (taken at its
    temperature at the start of the hour). An hour during which ice would
    appear in a section without ice (e.g. a front of water at 0 °C moving
    down the pipe), or all the ice of a section would melt, is simulated in
    steps of dT instead.

    Differences with ThermalSimulation (the approximations):
      - water properties (k, mu, cp, v), hence Re, Pr and Rconvw, are
        evaluated per section at the start of each hour instead of at
        every step;
      - buried: Tsol (for Rray) is found per section at the start of each
        hour by solving Tsol = Tair + (q - q1) Rsurface (fixed-point
        iterations), instead of reusing the value of the previous step;
      - above ground: Tjacket (jacket_temperature(), same procedure as
        ThermalSimulation), hence Rconva and Rray, are evaluated per section
        at the start of each hour instead of at every step;
      - ice: steps of one hour while there is ice (see above), the water
        entering a section with ice being taken at its temperature at the
        start of the hour.
    """

    TEMPERATURE_DTYPE = np.float32
    SURFACE_ITERATIONS = 3   # fixed-point iterations for Tsol (buried)
    # The closed form is only used while prod (1 - a_j) > e^-460 (~1e-200):
    # below, C[n] could underflow. The hour is then simulated in steps of dT.
    MIN_LOG_PRODUCT = -460.0
    ADVECTION = True         # the water moves one section per step

    def __init__(self, *args, dt_steps_before_ice=False, **kwargs):
        """
        dt_steps_before_ice : True: the hours without ice in the pipe are
                              simulated in steps of dT (_dt_steps()).
                              False (default): in one closed form per hour
                              (_advance_hour()), same result, much faster.
        The other parameters: see ThermalSimulation.
        """
        super().__init__(*args, **kwargs)
        self.dt_steps_before_ice = bool(dt_steps_before_ice)
        # Water temperature of each section (K): the state of the simulation
        # (with ice_area).
        self.T_water = self.tube.get_temperatures()

    # ------------------------------------------------- coefficients of an hour
    def _hour_coefficients(self, T_water, T_air, wind_speed, r_conv_air):
        """
        Coefficients of every section for the coming hour, from the water
        temperatures at the start of the hour. Also updates self.T_surface.
        Returns a SimpleNamespace:

            a, T_eq    : a_j and T_eq,j (K) of one step dT
            wall_ratio : Rconvw / Rt: Twall = T + wall_ratio (T_eq - T)
            capacity   : M cp of the water of every section (J/K)
        """
        k_water, mu, cp, v = self.water_properties(T_water)
        r_conv_water = self.water_resistance(T_water, T_air, wind_speed,
                                             r_conv_air)
        if self.above_ground:
            T_surface = self.jacket_temperature(T_water, r_conv_water, T_air,
                                                wind_speed)
        else:
            # Tsol = Tair + (q - q1) Rsurface, with q1 and Rsurface depending
            # on Tsol.
            T_surface = self.T_surface
            for _ in range(self.SURFACE_ITERATIONS):
                r1, r2, r_surface = self.resistances(r_conv_water, T_surface,
                                                     T_air, wind_speed,
                                                     r_conv_air)
                q1 = self.heat_to_water(T_water, T_air, r1, r2)
                T_surface = T_air + (self.q_heating - q1) * r_surface
        self.T_surface = T_surface

        r1, r2, _ = self.resistances(r_conv_water, T_surface, T_air,
                                     wind_speed, r_conv_air)
        capacity = self.volume * cp / v
        a = self.dt / (capacity * (r1 + r2))
        if np.any(a >= 1.0):
            raise ValueError("a_j >= 1: dT is longer than the thermal time "
                             "constant of a section, the explicit step is "
                             "unstable")
        return SimpleNamespace(a=a, T_eq=T_air + self.q_heating * r2,
                               wall_ratio=r_conv_water / (r1 + r2),
                               capacity=capacity)

    def _new_ice(self, T_water, coef):
        """
        Sections where ice starts (without ice), with the coefficients of
        the hour: the water and the inner wall at or below 0 °C, see
        _ice_starts().
        """
        wall = T_water + coef.wall_ratio * (coef.T_eq - T_water)
        return self._ice_starts(T_water, wall)

    def _frozen(self, T_water, ice_area, coef):
        """
        Same as _frozen_sections(), with the coefficients of the hour:
        sections with ice or whose water and inner wall are at or below
        0 °C (without ice model: water at or below 0 °C).
        """
        if not self.ice:
            return T_water <= FREEZING_POINT
        return (ice_area > 0.0) | self._new_ice(T_water, coef)

    def _ice_balance_hour(self, T_water, ice_area, coef, iced):
        """_ice_balance() with the coefficients of the hour."""
        wall = T_water + coef.wall_ratio * (coef.T_eq - T_water)
        return self._ice_balance(T_water, ice_area, coef.capacity, wall, iced)

    # ------------------------------------------------------- steps of dT
    def _dt_steps(self, T_water, ice_area, coef, T_intake, out=None,
                  out_ice=None, find_freeze=False, find_blockage=False,
                  stop_at=None):
        """
        From the water temperatures T_water (K) and the ice ice_area at the
        start of the hour, apply the m steps of dT of the hour one at a
        time, with the coefficients of the hour `coef`
        (_hour_coefficients()), in matrix form:

            T*      = (I - A) T^(k) + A T_eq              heat exchange
            T*, V_g = equilibrium with the ice             _ice_balance()
            T^(k+1) = P T* + T_intake e_0                  advection

        (A = diag(a_j), P: shift by one section, the last section leaving
        the pipe, e_0 = (1, 0, ..., 0)), each one numpy operation over all
        the sections.

        out, out_ice : optional [steps_per_hour, section] arrays; out[k - 1]
              and out_ice[k - 1] receive T^(k) and phi after step k, for
              every step k computed.
        find_freeze, find_blockage, stop_at : events searched and the event
              at which the steps stop, see _simulate_hour_events()

        Returns (T, ice_area, events): the state after the last step
        computed (step of stop_at, or the end of the hour) and the events
        found, as returned by _simulate_hour_events().
        """
        T = np.array(T_water, dtype=float)   # copy: T_water is not modified
        ice_area = np.array(ice_area, dtype=float)
        T_next = np.empty_like(T)
        keep, gain = 1.0 - coef.a, coef.a * coef.T_eq
        record_phi = self.ice and (out_ice is not None or find_freeze
                                   or find_blockage)
        events = {}
        for k in range(1, self.steps_per_hour + 1):
            T *= keep                                       # (I - A) T
            T += gain                                       # + A T_eq
            if self.ice:
                iced = ice_area > 0.0
                if iced.any() or np.any(T <= FREEZING_POINT):
                    T, ice_area = self._ice_balance_hour(T, ice_area, coef,
                                                         iced)
            if self.ADVECTION:
                T_next[0] = T_intake                        # T_intake e_0
                T_next[1:] = T[:-1]                         # P T*
                T, T_next = T_next, T

            phi = ice_area / self.pipe_area if record_phi else None
            if out is not None:
                out[k - 1] = T
            if out_ice is not None:
                out_ice[k - 1] = phi
            if find_freeze and "freeze" not in events:
                frozen = self._frozen(T, ice_area, coef)
                if frozen.any():
                    events["freeze"] = (k, frozen, T.copy(), phi)
            if find_blockage and "blockage" not in events:
                blocked = self._blocked_sections(ice_area)
                if blocked.any():
                    events["blockage"] = (k, blocked, T.copy(), phi)
            if stop_at in events:
                break
        return T, ice_area, events

    # ------------------------------------------------------- one hour at once
    @staticmethod
    def _products(a, T_eq):
        """C[n] and S[n] of the class doc."""
        n_sections = len(a)
        # C[n] = product of (1 - a_j) for j < n
        C = np.empty(n_sections)
        C[0] = 1.0
        np.cumprod(1.0 - a[:-1], out=C[1:])
        if C[-1] == 0.0:
            raise FloatingPointError("product of (1 - a_j) underflowed to 0")
        # S[n] = sum of a_j T_eq,j / C[j+1] for j < n
        S = np.empty(n_sections)
        S[0] = 0.0
        np.cumsum(a[:-1] * T_eq[:-1] / C[1:], out=S[1:])
        return C, S

    def _closed_form_ok(self, a):
        """True if the closed form can be used (no underflow of C[n])."""
        return np.sum(np.log1p(-a)) > self.MIN_LOG_PRODUCT

    def _advance_hour(self, T_water, a, T_eq, T_intake, iced=None):
        """
        Water temperatures after the m = steps_per_hour steps of the hour
        (see the class doc), with water entering at T_intake during the
        hour. All the temperatures are relative to Tf (T - Tf, in K).

        iced : sections with ice during the whole hour (None: none). The
               water leaves them at Tf: their a_j must be 0 (they do not
               count in C and S), the water whose path crosses one of them
               starts again from Tf after the last one, and their own water
               ends the hour at Tf.
        """
        n_sections = len(T_water)
        m = min(self.steps_per_hour, n_sections)  # sections of new water
        C, S = self._products(a, T_eq)
        # U = T / C - S at the start of the path of the water: the same
        # all along a path without ice, T_end[n] = C[n] (U + S[n]).
        U = np.empty(n_sections)
        # Water that entered during the hour (C[0] = 1, S[0] = 0).
        U[:m] = T_intake
        # Water already in the pipe, from section n-m.
        src = slice(0, n_sections - m)
        U[m:] = T_water[src] / C[src] - S[src]
        if iced is not None and iced.any():
            index = np.arange(n_sections)
            # Last section with ice before each section (-1: none).
            last = np.maximum.accumulate(np.where(iced, index, -1))
            before = np.concatenate(([-1], last[:-1]))
            # The path of the water ending in section n crosses sections
            # max(n - m, 0) .. n - 1: restart at Tf (0) after the last ice.
            restart = before >= np.maximum(index - m, 0)
            U[restart] = -S[before[restart] + 1]
        T_end = C * (U + S)
        if iced is not None:
            T_end[iced] = 0.0
        return T_end

    def _arriving_water(self, T_water, a, T_eq, T_intake, iced):
        """
        Temperature of the water entering every section during the hour
        (relative to Tf), taken at the start of the hour: the water that
        leaves the section upstream after one step (Tf if it has ice), and
        T_intake for the first section.
        """
        leaving = np.where(iced, 0.0, T_water + a * (T_eq - T_water))
        return np.concatenate(([T_intake], leaving[:-1]))

    def _ice_hour_step(self, T_water, ice_area, coef, T_intake):
        """
        One step of one hour with ice in the pipe, from the water
        temperatures T_water (K) and the ice ice_area at the start of the
        hour, with the coefficients of the hour `coef`. In m steps of dT:

          - sections with ice: their water stays at Tf. At every step, the
            water entering at T_in (_arriving_water()) loses
            M cp a (T_in - T_eq) to the outside and is brought to Tf; the
            heat lost below Tf freezes:

                rho_g L_f dV_g = m M cp (a (T_in - T_eq) - (T_in - Tf))

            i.e. Q = (Tf - T_eq) m dT / Rt when T_in = Tf (negative: the
            ice melts);
          - sections without ice: closed form (_advance_hour()).

        The sections with ice must stay the same during the hour. Returns
        (T_end, ice_end), or None if the hour must be simulated in steps of
        dT: ice appearing in a section without ice (its water leaving it at
        or below 0 °C, at the start or at the end of the hour), all the ice
        of a section melting, or C[n] too small (see MIN_LOG_PRODUCT).
        """
        iced = ice_area > 0.0
        a = np.where(iced, 0.0, coef.a)
        if not self._closed_form_ok(a):
            return None
        theta = T_water - FREEZING_POINT
        theta_eq = coef.T_eq - FREEZING_POINT
        theta_in = T_intake - FREEZING_POINT
        theta_end = self._advance_hour(theta, a, theta_eq, theta_in, iced)
        # Ice appearing during the hour: the water of a section without ice
        # at or below 0 °C after one step in it, at the start or at the end
        # of the hour.
        for theta_now in (theta, theta_end):
            leaving = FREEZING_POINT + theta_now + coef.a * (theta_eq
                                                             - theta_now)
            if np.any(~iced & self._new_ice(leaving, coef)):
                return None

        arriving = self._arriving_water(theta, coef.a, theta_eq, theta_in,
                                        iced)
        heat = (self.steps_per_hour * coef.capacity
                * (coef.a * (arriving - theta_eq) - arriving))   # J frozen
        ice_end = np.where(iced, ice_area + heat / self._ice_latent, ice_area)
        if np.any(iced & (ice_end <= 0.0)):
            return None   # all the ice of a section melts during the hour
        return (FREEZING_POINT + theta_end,
                np.minimum(ice_end, self.pipe_area))

    def _run_hour(self, hour, out=None, out_ice=None, find_freeze=False,
                  find_blockage=False, stop_at=None):
        """
        Simulate the coming hour (hour: T_air, wind_speed, r_conv_air,
        T_intake) with the time steps of the class doc: one step of one hour
        if there is ice in the pipe (_ice_hour_step()); if there is none,
        steps of dT if dt_steps_before_ice, else one closed form
        (_advance_hour()); and steps of dT from the start of the hour when
        the hour at once is not possible, or ice appears during it (without
        ice before), or an event searched happens during it (see
        _dt_steps() for the other parameters and the events returned).
        """
        T_air, wind_speed, r_conv_air, T_intake = hour
        T_start, ice_start = self.T_water, self.ice_area
        coef = self._hour_coefficients(T_start, T_air, wind_speed, r_conv_air)
        result = None
        if self.ice and np.any(ice_start > 0.0):
            result = self._ice_hour_step(T_start, ice_start, coef, T_intake)
        elif not self.dt_steps_before_ice and self._closed_form_ok(coef.a):
            T_end = FREEZING_POINT + self._advance_hour(
                T_start - FREEZING_POINT, coef.a, coef.T_eq - FREEZING_POINT,
                T_intake - FREEZING_POINT)
            # Ice appearing during the hour: steps of dT.
            if not (self.ice and self._frozen(T_end, ice_start, coef).any()):
                result = T_end, ice_start
        if result is not None:
            T_end, ice_end = result
            replay = ((find_freeze
                       and self._frozen(T_end, ice_end, coef).any())
                      or (find_blockage
                          and self._blocked_sections(ice_end).any()))
            if not replay:
                self.T_water, self.ice_area = T_end, ice_end
                return {}

        # Steps of dT from the start of the hour.
        T, ice_area, events = self._dt_steps(T_start, ice_start, coef,
                                             T_intake, out, out_ice,
                                             find_freeze, find_blockage,
                                             stop_at)
        if (not self.ice and find_freeze and "freeze" not in events
                and result is not None):
            # Only possible through rounding, T_end being within ~1e-12 K
            # of 0 °C: the freeze is at the end of the hour.
            T_end = result[0]
            T = T_end
            if out is not None:
                out[self.steps_per_hour - 1] = T_end
            events["freeze"] = (self.steps_per_hour, T_end <= FREEZING_POINT,
                                T_end.copy(), None)
        self.T_water, self.ice_area = T, ice_area
        return events

    # ---------------------------------------------- hooks of ThermalSimulation
    def _current_temperatures(self):
        return self.T_water

    def _simulate_hour(self, T_air, wind_speed, r_conv_air, T_intake):
        self._run_hour((T_air, wind_speed, r_conv_air, T_intake))

    def _simulate_hour_events(self, T_air, wind_speed, r_conv_air, T_intake,
                              out, out_ice, find_freeze, find_blockage,
                              stop_at):
        """
        The hour with the time steps of the class doc (_run_hour()). If it
        was simulated at once and an event searched has then happened, go
        back to the start of the hour and simulate it again in steps of dT,
        with the same coefficients (_dt_steps()), recording every step in
        `out` and `out_ice`. See ThermalSimulation._simulate_hour_events()
        for the parameters and the events returned.
        """
        return self._run_hour((T_air, wind_speed, r_conv_air, T_intake), out,
                              out_ice, find_freeze, find_blockage, stop_at)

    def run(self, verbose=True, exact_freeze=False, stop_at="freeze"):
        temperatures = super().run(verbose, exact_freeze, stop_at)
        # Leave the final state in the Tube as well.
        self.tube.set_temperatures(self.T_water)
        return temperatures


if __name__ == "__main__":
    # Example values: replace with the ones from the TP.
    # sim = ThermalSimulationLinear(
    #     total_length=5300.0, section_length=1.5,
    #     k_pipe=0.4, pipe_thickness=0.0088, pipe_diameter=0.15,
    #     k_iso=0.022, iso_thickness=0.05,
    #     k_jacket=0.4, jacket_thickness=0.00127,
    #     burial_depth=1, k_soil=2.56, convection_length=10.0,
    #     emissivity=0.9,
    #     T_intake=273.15 + 4, flow_rate=950.0,
    #     heating=7.0,   # W/m, e.g. 5.0 to add the heating element
    #     above_ground=False,
    # )
    sim = ThermalSimulationLinear(
        total_length=5300.0, section_length=1.5,
        k_pipe=0.4, pipe_thickness=0.0088, pipe_diameter=0.15,
        k_iso=0.022, iso_thickness=0.05,
        k_jacket=15.1, jacket_thickness=0.00079,   # 22 ga stainless
        burial_depth=1, k_soil=2.56, convection_length=10.0,
        emissivity=0.22,
        T_intake=273.15 + 0.1, flow_rate=950.0/2,
        heating=13.0,   # W/m, e.g. 5.0 to add the heating element
        above_ground=False,
    )
    sim.run()
    plot_temperature_map(sim)
