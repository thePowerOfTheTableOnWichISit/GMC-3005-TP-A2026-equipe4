import numpy as np

from draw_data import plot_temperature_map
from thermal_simulation import FREEZING_POINT, ThermalSimulation


class ThermalSimulationLinear(ThermalSimulation):
    """
    Vectorised version of ThermalSimulation: same parameters, same
    resistances, same explicit steps of dT, but each hour of weather is
    simulated in one numpy operation instead of steps_per_hour calls to
    _step().

    The heat into the water, q1 = (q R1 R2 + Teau R2 + Tair R1)/(Rt R1) - Teau/R1,
    simplifies to

        q1 = (T_eq - Teau) / Rt     with   T_eq = Tair + q R2

    (T_eq = Tair without heating). So one step of section j is

        new_T = T + a_j (T_eq,j - T),   a_j = dT v_j / (V_j cp_j Rt_j)

    then every value moves down one section and T_intake enters section 0.
    T_intake and the heating (hence q and the Dittus-Boelter exponent of
    Rconvw) can change from one hour to the next (one value per hour, see
    hour_count()); they are constant during an hour, like the weather.
    During an hour, a_j and T_eq,j are evaluated once per section (at the
    start of the hour), so the m = steps_per_hour steps of the hour combine
    exactly into:

        C[n] = (1 - a_0)(1 - a_1)...(1 - a_{n-1})              (C[0] = 1)
        S[n] = sum_{j<n} a_j T_eq,j / C[j+1]                    (S[0] = 0)

        n >= m : T_end[n] = C[n] (T_start[n-m] / C[n-m] + S[n] - S[n-m])
                 (water already in the pipe, moved m sections)
        n <  m : T_end[n] = C[n] (T_intake + S[n])
                 (water that entered during the hour at the T_intake of
                 the hour, moved n sections)

    Without heating (T_eq = Tair everywhere) this is the same as
    T_end[n] = Tair + (T_start[n-m] - Tair) C[n] / C[n-m].
    Water that was in the last m sections at the start of the hour has left
    the pipe and is simply not used.

    With run(exact_freeze=True), an hour at the end of which a section is
    at or below 0 °C is simulated again from its start in single steps,
    with the same a_j and T_eq,j, in matrix form (one numpy operation per
    step for all the sections):

        T^(k+1) = P [ (I - A) T^(k) + A T_eq ] + T_intake e_0

    with A = diag(a_j), P the shift matrix (section j -> j+1, the last
    section leaves the pipe) and e_0 = (1, 0, ..., 0). The first step k
    after which a section is at or below 0 °C gives the time of the freeze,
    see _simulate_hour_to_freeze(). Every step T^(1) .. T^(k) is recorded
    in `temperatures`, after the row of the start of the hour. After m
    steps this is the same as T_end above.

    Differences with ThermalSimulation (the only approximations):
      - water properties (k, mu, cp, v), hence Re, Pr and Rconvw, are
        evaluated per section at the start of each hour instead of at every
        step;
      - buried: Tsol (for Rray) is found per section at the start of each
        hour by solving Tsol = Tair + (q - q1) Rsurface (fixed-point
        iterations), instead of reusing the value of the previous step;
      - above ground: Tjacket (jacket_temperature(), same procedure as
        ThermalSimulation), hence Rconva and Rray, are evaluated per section
        at the start of each hour instead of at every step.
    """

    TEMPERATURE_DTYPE = np.float32
    SURFACE_ITERATIONS = 3   # fixed-point iterations for Tsol (buried)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Water temperature of each section (K): the state of the simulation.
        self.T_water = self.tube.get_temperatures()

    # -------------------------------------------------------- one hour at once
    def _hour_coefficients(self, T_water, T_air, wind_speed, r_conv_air):
        """
        a_j and T_eq,j of every section for the coming hour, from the water
        temperatures at the start of the hour. Also updates self.T_surface.
        """
        k_water, mu, cp, v = self.water_properties(T_water)
        r_conv_water = self.water_convection_resistance(k_water, mu, cp, v)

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
        a = self.dt * v / (self.volume * cp * (r1 + r2))
        if np.any(a >= 1.0):
            raise ValueError("a_j >= 1: dT is longer than the thermal time "
                             "constant of a section, the explicit step is "
                             "unstable")
        T_eq = T_air + self.q_heating * r2
        return a, T_eq

    def _advance_hour(self, T_water, a, T_eq, T_intake):
        """
        Water temperatures after steps_per_hour steps (see class doc), with
        water entering at T_intake (K) during the hour.
        """
        n_sections = len(T_water)
        m = min(self.steps_per_hour, n_sections)  # sections of new water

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

        T_end = np.empty(n_sections)
        # Water that entered during the hour: crossed sections 0 .. n-1.
        T_end[:m] = C[:m] * (T_intake + S[:m])
        # Water already in the pipe: from section n-m, crossed n-m .. n-1.
        src = slice(0, n_sections - m)
        T_end[m:] = C[m:] * (T_water[src] / C[src] + S[m:] - S[src])
        return T_end

    def _steps_to_freeze(self, T_water, a, T_eq, T_intake, out=None):
        """
        From the water temperatures T_water at the start of the hour, apply
        the steps of dT of the hour one at a time, in matrix form,

            T^(k+1) = P [ (I - A) T^(k) + A T_eq ] + T_intake e_0

        (P: shift by one section, A = diag(a_j)), until a section is at or
        below 0 °C. P is applied by writing the result one section further
        down, so each step is one multiply-add over all the sections.

        out : optional [steps_per_hour, section] array; out[k - 1] receives
              T^(k), for every step k computed.

        Returns (k, T^(k)) for the first such step k (1 .. steps_per_hour),
        or (None, T^(m)) if the water stays above 0 °C.
        """
        keep = 1.0 - a[:-1]          # (1 - a_j), sections 0 .. N-2
        gain = a[:-1] * T_eq[:-1]    # a_j T_eq,j
        T = np.array(T_water, dtype=float)   # copy: T_water is not modified
        T_next = np.empty_like(T)
        for k in range(1, self.steps_per_hour + 1):
            T_next[0] = T_intake                       # T_intake e_0
            np.multiply(keep, T[:-1], out=T_next[1:])  # P (I - A) T
            T_next[1:] += gain                         # P A T_eq
            T, T_next = T_next, T
            if out is not None:
                out[k - 1] = T
            if T.min() <= FREEZING_POINT:
                return k, T
        return None, T

    # ---------------------------------------------- hooks of ThermalSimulation
    def _current_temperatures(self):
        return self.T_water

    def _simulate_hour(self, T_air, wind_speed, r_conv_air, T_intake):
        a, T_eq = self._hour_coefficients(self.T_water, T_air, wind_speed,
                                          r_conv_air)
        self.T_water = self._advance_hour(self.T_water, a, T_eq, T_intake)

    def _simulate_hour_to_freeze(self, T_air, wind_speed, r_conv_air,
                                 T_intake, out):
        """
        The whole hour at once (_advance_hour()). If a section is then at or
        below 0 °C, go back to the temperatures of the start of the hour
        and simulate the hour again in single steps of dT, with the same
        coefficients (_steps_to_freeze()), recording every step in `out`
        (out[k - 1]: after step k). Returns the first step k after which a
        section is at or below 0 °C, the state being the one after that
        step, or None (state: the end of the hour, nothing recorded).
        """
        a, T_eq = self._hour_coefficients(self.T_water, T_air, wind_speed,
                                          r_conv_air)
        T_end = self._advance_hour(self.T_water, a, T_eq, T_intake)
        if T_end.min() > FREEZING_POINT:
            self.T_water = T_end
            return None
        # self.T_water still holds the start of the hour.
        step, T_step = self._steps_to_freeze(self.T_water, a, T_eq, T_intake,
                                             out)
        if step is None:
            # Only possible through rounding, T_end being within ~1e-12 K
            # of 0 °C: the freeze is at the end of the hour.
            step, T_step = self.steps_per_hour, T_end
            out[step - 1] = T_end
        self.T_water = T_step
        return step

    def run(self, verbose=True, exact_freeze=False):
        temperatures = super().run(verbose, exact_freeze)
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
        T_intake=273.15 + 0.5, flow_rate=950.0,
        heating=None,   # W/m, e.g. 5.0 to add the heating element
        above_ground=False,
    )
    sim.run()
    plot_temperature_map(sim)
