import math
import time
from datetime import datetime, timedelta

import numpy as np

from air import Air
from draw_data import plot_temperature_map
from ice import Ice
from tube import Tube
from water import Water
from weather_data import WeatherData

STEFAN_BOLTZMANN = 5.670374419e-8  # W/(m^2.K^4)
GRAVITY = 9.81                     # m/s^2
FREEZING_POINT = 273.15            # K (0 °C)


class ThermalSimulation:
    """
    Temperature loss of water flowing in a buried, insulated pipe, driven by
    hourly weather data.

    Thermal path from the water to the outside air (all in series):

        Rconvw -> Rtuyau -> [heater] -> Riso -> Rjacket -> Rsoil -> Rsurface
        |<------ R1 ----->|             |<------------- R2 ------------->|
        with 1/Rsurface = 1/Rconva + 1/Rray,  Rt = R1 + R2

    Optional heating element around the pipe, under the insulation, giving
    q = heating * L (W) per section; the heating can change every hour. The
    heat going into the water is

        q1 = (q R1 R2 + Teau R2 + Tair R1) / (Rt R1) - Teau / R1

    (heat balance at the heater: q = (Th - Teau)/R1 + (Th - Tair)/R2, and
    q1 = (Th - Teau)/R1). Without heating, q = 0 and q1 = (Tair - Teau)/Rt,
    i.e. minus the heat loss.

    Internal convection: Rconvw = 1 / (Nu k_eau pi L), with Re, Pr and k_eau
    at the water temperature of each section (see water_nusselt()): Hausen
    in the entry region (sections that start less than 10 D from the
    inlet), Dittus-Boelter Nu = 0.023 Re^(4/5) Pr^n after, with n = 0.4
    while the heater is on (pipe taken warmer than the water) and n = 0.3
    otherwise (pipe colder than the water).

    Optional above-ground mode (above_ground=True): the pipe is in the air.
    Rsoil = 0 and the outer surface is the jacket, in cross flow:
        Rray   = 1 / (eps sigma (Tj + Tair)(Tj^2 + Tair^2) pi D_ext L)
        Rconva = 1 / (Nu k_f pi L),   Re = V D_ext / nu,   Nu: Churchill-Bernstein
        D_ext  = D + 2 (e_pipe + e_iso + e_jacket)   (outer diameter of the jacket)
    with the air properties at Tfilm = (Tjacket + Tair)/2. Tjacket is not
    known in advance, see jacket_temperature().

    Rconva is the stronger of forced (wind) and natural convection, i.e. the
    smallest resistance: see natural_convection_resistance().

    Ice (ice=True, default). Each section holds a volume of ice
    V_g = A_g L (A_g: ice_area, cross-section of ice, m^2), which stays in
    its section (it does not move with the water). The ice forms from the
    heat Q (J) lost below 0 °C:

        V_g = Q / (rho_g L_f)

    At every step, the water of each section first exchanges heat with the
    outside as without ice (q1 dT above, with the same resistances). Then
    the water and the ice of the section come to equilibrium (see
    _ice_balance()):
      - a section without ice whose water would end below Tf = 0 °C, with
        its inner wall at or below 0 °C as well (see _ice_starts()): the
        water stays at Tf and the heat it would lose below Tf,
        Q = M cp (Tf - T), freezes V_g = Q / (rho_g L_f);
      - a section with ice: the water and the ice stay at Tf. All the heat
        the section loses freezes water (Q = -q1 dT with Teau = Tf), less
        the heat the water entering the section brings above Tf, which
        melts ice. If all the ice melts, the water warms with the rest.
    While the water loses heat its inner wall is colder than the water, so
    the ice starts when the water reaches 0 °C; with the heating on, the
    wall can be warmer than the water, and no ice forms then.
    The resistances do not depend on the ice (no resistance of the ice
    layer, Rconvw of the whole cross-section). The fraction of a section
    filled with ice is phi = A_g / (pi r1^2) = V_g / V (ice_fraction).
    Hypotheses: no supercooling and no ice carried by the water (frazil);
    the sensible heat of the ice is neglected (it stays at 0 °C); the
    expansion of the water as it freezes is ignored (the extra water is
    pushed out of the pipe); the flow rate stays constant, which is only
    meaningful while phi is small: a section counts as blocked once
    phi >= blockage_fraction (see run()). Once a section is full of ice
    (phi = 1), the cooling of the ice is not modelled.

    Parameters
    ----------
    total_length      : total length of the pipe (m), rounded up to a whole
                        number of sections (see Tube): every section has
                        the length section_length
    section_length    : length of one section (m)
    k_pipe            : thermal conductivity of the pipe (W/m.K)
    pipe_thickness    : pipe wall thickness (m)
    pipe_diameter     : pipe inner diameter (m)
    k_iso             : thermal conductivity of the insulation (W/m.K): one
                        value for the whole pipe, or one value per section
                        (array of Tube.section_count(total_length,
                        section_length) values, from the inlet), e.g. to
                        damage the insulation on a few sections. Riso is
                        then computed per section, like every resistance.
    iso_thickness     : insulation thickness (m)
    k_jacket          : thermal conductivity of the jacket (W/m.K)
    jacket_thickness  : jacket thickness (m)
    burial_depth      : z, depth of the pipe under the surface (m)
                        (not used above ground)
    k_soil            : thermal conductivity of the soil (W/m.K)
                        (not used above ground)
    convection_length : Lv, characteristic length of the ground surface for
                        wind convection and radiation (m)
                        (not used above ground)
    emissivity        : emissivity of the outer surface (-): the ground
                        surface, or the jacket above ground
    T_intake          : water temperature at the pipe inlet (K): one value
                        for the whole simulation, or one value per hour of
                        the weather data (array of hour_count(weather)
                        values). The pipe starts full of water at the first
                        value.
    flow_rate        : volumetric flow rate (m^3/day)
    heating           : optional power of the heating element (W/m of pipe,
                        >= 0), like T_intake: one value for the whole
                        simulation, or one value per hour of the weather
                        data (array of hour_count(weather) values).
                        None (default): no heating element (same as 0).
    above_ground      : False (default): pipe buried at burial_depth.
                        True: pipe in the air (see above).
    weather           : optional WeatherData (loaded from the default file
                        if omitted)
    ice               : True (default): ice forms on the pipe wall (see
                        above), with the properties of ice_property.json.
                        False: no phase change, the water stays liquid
                        below 0 °C (previous model).
    blockage_fraction : phi at which a section counts as blocked by the ice
                        (0 < . <= 1, default 0.5), see run()
    """

    def __init__(self, total_length, section_length,
                 k_pipe, pipe_thickness, pipe_diameter,
                 k_iso, iso_thickness,
                 k_jacket, jacket_thickness,
                 burial_depth, k_soil, convection_length, emissivity,
                 T_intake, flow_rate, heating=None, above_ground=False,
                 weather=None, ice=True, blockage_fraction=0.5):
        # ---------------------------------------- hourly weather, flattened
        self.weather = weather if weather is not None else WeatherData()
        (self.hour_labels, self.air_temperatures,
         self.wind_speeds) = self._flatten_weather(self.weather)

        # Inlet water temperature (K) and heating element power (W/m, 0
        # without heating element) of every hour.
        n_hours = len(self.hour_labels)
        self.intake_temperatures = self._hourly_values(T_intake, n_hours,
                                                       "T_intake")
        if heating is None:
            self.hourly_heating = np.zeros(n_hours)
        else:
            self.hourly_heating = self._hourly_values(heating, n_hours,
                                                      "heating")
            if np.any(self.hourly_heating < 0.0):
                raise ValueError("heating must be >= 0")

        tube_params = dict(
            total_length=total_length, section_length=section_length,
            k_pipe=k_pipe, pipe_thickness=pipe_thickness,
            pipe_diameter=pipe_diameter,
            k_iso=k_iso, iso_thickness=iso_thickness,
            k_jacket=k_jacket, jacket_thickness=jacket_thickness,
            water_temperature=self.intake_temperatures[0],
        )
        # Two tubes that swap roles at each time step: `tube` holds the
        # current state, `_next_tube` receives the state of the next step.
        self.tube = Tube(**tube_params)
        self._next_tube = Tube(**tube_params)

        self.pipe_diameter = float(pipe_diameter)
        self.burial_depth = float(burial_depth)
        self.k_soil = float(k_soil)
        self.convection_length = float(convection_length)
        self.emissivity = float(emissivity)
        self.flow_rate = float(flow_rate) / 86400.0  # m^3/day -> m^3/s
        self.above_ground = bool(above_ground)
        if self.flow_rate <= 0:
            raise ValueError("flow_rate must be > 0")

        # Outer diameter of the jacket, D_ext = D + 2 (e_pipe + e_iso + e_jacket).
        # Buried: diameter of the buried cylinder in the soil shape factor.
        # Above ground: used for Re, natural convection and Rray.
        self.outer_diameter = 2.0 * self.tube.r_jacket_out
        if (not self.above_ground
                and 4.0 * self.burial_depth <= self.outer_diameter):
            raise ValueError("ln(4z/D_ext) must be > 0: burial_depth is too small")

        # ------------------------------------------- constant section values
        r = self.tube.r_pipe_in
        self.L = np.array([s.L for s in self.tube])        # section lengths (m)
        self.volume = math.pi * r ** 2 * self.L             # water volume (m^3)
        if self.above_ground:
            self.r_soil = np.zeros_like(self.L)             # no soil
        else:
            self.r_soil = self.soil_resistance(self.L)      # K/W
        self.r_tuyau = np.array([s.r_tuyau for s in self.tube])
        self.r_iso = np.array([s.r_iso for s in self.tube])
        self.r_jacket = np.array([s.r_jacket for s in self.tube])
        # Buried: characteristic length of the ground surface for natural
        # convection, Lca = area / perimeter = Lv L / (2 Lv + 2 L).
        self.natural_convection_length = (
            self.convection_length * self.L
            / (2.0 * self.convection_length + 2.0 * self.L))
        self._lca_cubed = self.natural_convection_length ** 3   # constant

        # --------------------------------------------- internal convection
        # Re = V D / nu = 4 Vdot / (pi D nu): numerator 4 Vdot / (pi D).
        self._reynolds_numerator = (4.0 * self.flow_rate
                                    / (math.pi * self.pipe_diameter))
        # Entry region: indices of the sections that start less than 10 D
        # from the inlet (Hausen), and D/x for each of them, x being the
        # distance from the inlet to the end of the section. The other
        # sections are fully developed (Dittus-Boelter). See water_nusselt().
        x_end = np.cumsum(self.L)
        x_start = x_end - self.L
        self.entry_length = 10.0 * self.pipe_diameter
        self.entry_sections = np.flatnonzero(
            x_start < self.entry_length - 1e-9 * self.tube.section_length)
        self._entry_d_over_x = self.pipe_diameter / x_end[self.entry_sections]

        # ------------------------------------------------- heating element
        # q_heating (W per section) and prandtl_exponent of the current
        # hour, updated by run() at the start of every hour.
        self._set_hour_heating(0)

        # dT: time for the water to cross one section.
        self.dt = math.pi * r ** 2 * self.tube.section_length / self.flow_rate
        self.steps_per_hour = max(1, round(3600.0 / self.dt))

        # ------------------------------------------------------------- ice
        self.ice = bool(ice)
        self.blockage_fraction = float(blockage_fraction)
        if not 0.0 < self.blockage_fraction <= 1.0:
            raise ValueError("blockage_fraction must be > 0 and <= 1")
        self.pipe_area = math.pi * r ** 2        # pi r1^2 (m^2)
        # A_g: cross-section of ice of each section (m^2), fixed to the
        # wall (it does not move with the water).
        self.ice_area = np.zeros(len(self.tube))
        if self.ice:
            # rho_g L_f L (J/m^2): heat released by 1 m^2 of A_g, i.e. by
            # the ice volume A_g L of the section.
            self._ice_latent = Ice.volumetric_latent_heat() * self.L

        # Temperature of the outer surface of each section (K): the ground
        # surface above the pipe, or the jacket above ground. See _step().
        self.T_surface = np.full(len(self.tube), self.air_temperatures[0])

        # Hours where Re*Pr < 0.2 (Churchill-Bernstein out of range, natural
        # convection used instead), see cylinder_convection_resistance().
        self.nusselt_out_of_range_hours = []
        self._re_pr_out_of_range = False

        # Water temperature [row, section] (K), filled by run(): one row at
        # the start of each hour (the first n_hour_rows rows), then, with
        # run(exact_freeze=True), one row per step of dT of the hour of the
        # stop, up to the stop. record_times: time of each row.
        # ice_fractions: phi [row, section] at the same times (ice model
        # only, None otherwise).
        self.temperatures = None
        self.ice_fractions = None
        self.n_hour_rows = None
        self.record_times = None

        # Hours at which the inlet temperature and the heating first change
        # (None if constant), and, from the first of these changes on, the
        # first freeze and the first blockage (filled by run(), see
        # _reset_events() and hours_to_freeze()).
        self.intake_change_hour = self._first_change_hour(
            self.intake_temperatures)
        self.heating_change_hour = self._first_change_hour(
            self.hourly_heating)
        self._reset_events()

    # ----------------------------------------------------------------- events
    # Events recorded by run(), from the first change of the inlet
    # temperature or of the heating on (from the start if both are constant):
    #   "freeze"   : ice model: first ice, i.e. the water and the inner wall
    #                of a section at 0 °C (see _ice_starts()); without ice
    #                model: first water at or below 0 °C
    #   "blockage" : first section with phi >= blockage_fraction (ice model)
    EVENTS = ("freeze", "blockage")

    def _reset_events(self):
        """
        For each event (see EVENTS), all None until it happens:
            first_<event>_hour     : index of the hour
            first_<event>_step     : steps of dT into that hour
            first_<event>_label    : "YYYY-MM-DD HH:00" (or HH:MM:SS)
            first_<event>_time     : datetime
            first_<event>_section  : index of the section (closest to the
                                     inlet)
            first_<event>_position : distance from the inlet (m)
            <event>_temperatures   : water temperature of every section (K)
            <event>_ice_fractions  : phi of every section (ice model)
        """
        for event in self.EVENTS:
            for name in ("hour", "step", "label", "time", "section",
                         "position"):
                setattr(self, f"first_{event}_{name}", None)
            setattr(self, f"{event}_temperatures", None)
            setattr(self, f"{event}_ice_fractions", None)

    # ------------------------------------------------------- hourly inputs
    @staticmethod
    def _flatten_weather(weather):
        """
        Hour labels ("YYYY-MM-DD HH:00"), air temperatures (K) and wind
        speeds (m/s) of every hour of `weather`, in chronological order.
        """
        labels, air_T, wind = [], [], []
        for (year, month), days in zip(weather.months, weather.data):
            for d, hours in enumerate(days):
                for h, row in enumerate(hours):
                    labels.append(f"{year}-{month:02d}-{d + 1:02d} {h:02d}:00")
                    air_T.append(row["Temp"] + 273.15)   # °C -> K
                    wind.append(row["Wind Spd"] / 3.6)    # km/h -> m/s
        return labels, np.array(air_T), np.array(wind)

    @classmethod
    def weather_hour_labels(cls, weather=None):
        """
        Labels ("YYYY-MM-DD HH:00") of the hours simulated with `weather`
        (the default weather file if None), in the order of T_intake and
        heating when they are given hour by hour: T_intake[i] and
        heating[i] are the inlet temperature and heating of the hour
        labels[i].
        """
        if weather is None:
            weather = WeatherData()
        return cls._flatten_weather(weather)[0]

    @classmethod
    def hour_count(cls, weather=None):
        """
        Number of hours simulated with `weather` (the default weather file
        if None), i.e. the length T_intake and heating must have when they
        are given hour by hour. Loading the weather file takes a few
        seconds: load it once
        and give the same WeatherData to the simulation, e.g.

            weather = WeatherData()
            n = ThermalSimulationLinear.hour_count(weather)
            T_intake = ...            # array of n temperatures (K)
            sim = ThermalSimulationLinear(..., T_intake=T_intake,
                                          weather=weather)
        """
        return len(cls.weather_hour_labels(weather))

    @staticmethod
    def _first_change_hour(hourly_values):
        """
        Index of the first hour whose value (inlet temperature or heating)
        differs from the hour before, or None if the value is constant.
        """
        changes = np.flatnonzero(np.diff(hourly_values) != 0.0)
        return int(changes[0]) + 1 if changes.size else None

    @staticmethod
    def _hourly_values(values, n_hours, name):
        """
        Value of every hour (inlet temperature or heating), as an array of
        n_hours values, from one value or from an array of one value per
        hour. `name` is the parameter name, for the error messages.
        """
        values = np.array(values, dtype=float)   # copy
        if values.ndim == 0:
            values = np.full(n_hours, float(values))
        elif values.shape != (n_hours,):
            raise ValueError(
                f"{name} must be one value or one value per hour of the "
                f"weather data ({n_hours} values, see hour_count()), got an "
                f"array of shape {values.shape}")
        if not np.all(np.isfinite(values)):
            raise ValueError(f"{name} contains NaN or infinite values")
        return values

    def _set_hour_heating(self, h):
        """
        Heating of hour h: q = heating * L (W) of every section, and the
        exponent n of Pr in the Dittus-Boelter correlation of the water
        (see water_nusselt()): 0.4 while the heater is on (heating > 0, the
        pipe is taken warmer than the water), 0.3 otherwise (pipe colder
        than the water).
        """
        heating = self.hourly_heating[h]
        self.q_heating = heating * self.L
        self.prandtl_exponent = 0.4 if heating > 0.0 else 0.3

    # ------------------------------------------------------------ resistances
    @staticmethod
    def water_properties(T_water):
        """
        k_eau (W/m.K), mu (Pa.s), cp (J/kg.K) and v (m^3/kg) of the water at
        the temperatures T_water (K), one value per section.
        """
        return tuple(Water.interp_array(name, T_water)
                     for name in ("thermal_conductivity", "viscosity_dynamic",
                                  "specific_heat", "volume_specific"))

    def water_nusselt(self, reynolds, prandtl):
        """
        Nusselt number of the water of every section, from Re and Pr of
        each section (arrays, evaluated at Teau of the section):

        Fully developed, sections that start 10 D or more from the inlet:
            Nu = 0.023 Re^(4/5) Pr^n                       (Dittus-Boelter)
            n = 0.4 while the heater is on (Ttuyau > Teau), 0.3 otherwise
            (Ttuyau < Teau), see _set_hour_heating()
        Entry region, sections that start less than 10 D from the inlet:
            Nu = 3.66 + 0.0668 Gz / (1 + 0.04 Gz^(2/3))             (Hausen)
            Gz = (D/x) Re Pr,  x: distance from the inlet to the end of the
            section
        """
        nusselt = 0.023 * reynolds ** 0.8 * prandtl ** self.prandtl_exponent
        entry = self.entry_sections
        graetz = self._entry_d_over_x * reynolds[entry] * prandtl[entry]
        nusselt[entry] = 3.66 + (0.0668 * graetz
                                 / (1.0 + 0.04 * graetz ** (2.0 / 3.0)))
        return nusselt

    def water_convection_resistance(self, k_water, mu_water, cp_water, v_water):
        """
        Rconvw = 1 / (h pi D L),  h = Nu k_eau / D,  i.e. Rconvw = 1 / (Nu k_eau pi L)
        of every section, with the water properties at Teau of each section
        (arrays, see water_properties()):
            Re = V D / nu = 4 Vdot / (pi D nu),   nu = mu v
            Pr = mu cp / k_eau
        and Nu from water_nusselt().
        """
        reynolds = self._reynolds_numerator / (mu_water * v_water)
        prandtl = mu_water * cp_water / k_water
        nusselt = self.water_nusselt(reynolds, prandtl)
        return 1.0 / (nusselt * k_water * math.pi * self.L)

    def water_resistance(self, T_water, T_air, wind_speed, r_conv_air):
        """
        Rconvw of every section (K/W), for the water temperatures T_water:
        forced convection, with the water properties at Teau (see
        water_convection_resistance()). T_air, wind_speed and r_conv_air
        (conditions of the hour, see _step()) are not used here, but by the
        water at rest (natural convection, see ThermalSimulationStagnant).
        """
        k_water, mu, cp, v = self.water_properties(T_water)
        return self.water_convection_resistance(k_water, mu, cp, v)

    # -------------------------------------------------------------------- ice
    @property
    def ice_fraction(self):
        """
        phi = A_g / (pi r1^2): fraction of the cross-section of every
        section filled with ice (0: no ice, 1: full of ice).
        """
        return self.ice_area / self.pipe_area

    def _ice_balance(self, T_water, ice_area, capacity, T_wall, iced):
        """
        Equilibrium of the water and the ice of every section, after the
        heat exchange of a step (V_g = Q / (rho_g L_f), see the class doc).

        T_water  : water temperature after the exchange (K), possibly below
                   Tf in a section with ice or where ice starts
        ice_area : A_g before the equilibrium (m^2)
        capacity : M cp of the water of every section (J/K)
        T_wall   : inner wall temperature for T_water (K), for the start of
                   the ice (_ice_starts())
        iced     : sections with ice before the step

        In the sections with ice or where ice starts, the enthalpy
        H = M cp (T - Tf) - rho_g L_f V_g (J, latent heat of the ice
        counted negative) gives

            H >= 0 : no ice,  T = Tf + H / (M cp)
            H <  0 : T = Tf,  V_g = -H / (rho_g L_f)   (at most the section)

        The other sections are not changed. Returns (T_water, ice_area).
        """
        active = iced | self._ice_starts(T_water, T_wall)
        if not active.any():
            return T_water, ice_area
        enthalpy = (capacity * (T_water - FREEZING_POINT)
                    - self._ice_latent * ice_area)
        new_ice = np.clip(-enthalpy / self._ice_latent, 0.0, self.pipe_area)
        new_T = FREEZING_POINT + np.maximum(enthalpy, 0.0) / capacity
        return (np.where(active, new_T, T_water),
                np.where(active, new_ice, ice_area))

    @staticmethod
    def _ice_starts(T_water, T_wall):
        """
        Sections without ice where ice starts to form (boolean array): the
        water (T_water, K) and the inner wall of the pipe (T_wall, K) both
        at or below 0 °C.
        """
        return (T_water <= FREEZING_POINT) & (T_wall <= FREEZING_POINT)

    def _frozen_sections(self, T_water, T_air, wind_speed, r_conv_air):
        """
        Sections where the water is frozen (boolean array), for the water
        temperatures T_water (K) and the current ice:

        ice model : sections with ice, or whose water and inner wall are at
                    or below 0 °C (ice forms there, see _ice_starts()):
                    Twall = Teau + q1 Rconvw
        no ice    : sections where the water is at or below 0 °C

        T_air, wind_speed and r_conv_air: conditions of the hour (see
        _step()).
        """
        if not self.ice:
            return T_water <= FREEZING_POINT
        r_conv_water = self.water_resistance(T_water, T_air, wind_speed,
                                             r_conv_air)
        if self.above_ground:
            T_surface = self.jacket_temperature(T_water, r_conv_water, T_air,
                                                wind_speed)
        else:
            T_surface = self.T_surface
        r1, r2, _ = self.resistances(r_conv_water, T_surface, T_air,
                                     wind_speed, r_conv_air)
        q1 = self.heat_to_water(T_water, T_air, r1, r2)
        wall = T_water + q1 * r_conv_water
        return (self.ice_area > 0.0) | self._ice_starts(T_water, wall)

    def soil_resistance(self, L):
        """
        Rsoil = 1 / (S k_soil),  S = 2 pi L / ln(4 z / D_ext)
        (shape factor of the buried cylinder: outer diameter of the jacket)
        """
        shape_factor = 2.0 * math.pi * L / math.log(4.0 * self.burial_depth
                                                    / self.outer_diameter)
        return 1.0 / (shape_factor * self.k_soil)

    def air_convection_conductance(self, T_air, wind_speed):
        """
        Buried: forced convection by the wind on the ground surface, per
        metre of pipe, Nu k_air (W/m.K), with

            Nu = 0.037 Re^(4/5) Pr^(1/3),   Re = V Lv / nu

        i.e. the mean of h_x = 0.0296 Re_x^(4/5) Pr^(1/3) k_air / x over
        [0, Lv] (0.037 = 5/4 * 0.0296). Then h = Nu k_air / Lv and
        Rconva = 1 / (h Lv L) = 1 / (Nu k_air L).

        `T_air` in K and `wind_speed` in m/s, scalars or arrays (e.g. every
        hour at once). Air properties are taken at T_air.
        """
        T_air = np.asarray(T_air, dtype=float)
        wind_speed = np.asarray(wind_speed, dtype=float)
        nu, prandtl, k_air = Air.interp_arrays(
            ("viscosity_kinematic", "prandtl", "thermal_conductivity"), T_air)

        reynolds = np.maximum(wind_speed, 0.0) * self.convection_length / nu
        return 0.037 * reynolds ** 0.8 * prandtl ** (1.0 / 3.0) * k_air

    def air_convection_resistance(self, T_air, wind_speed):
        """
        Rconva = 1 / (Nu k_air L) of every section, for one hour (`T_air`
        and `wind_speed` scalars), see air_convection_conductance().
        With no wind there is no forced convection: returns inf.
        """
        conductance = self.air_convection_conductance(T_air, wind_speed) * self.L
        with np.errstate(divide="ignore"):
            return 1.0 / conductance    # inf where there is no wind

    def cylinder_convection_resistance(self, T_film, wind_speed):
        """
        Above ground, wind across the pipe:

            Rconva = 1 / (Nu k_f pi L)
            Re = V D_ext / nu,  Pr, k_f, nu at the film temperature T_film
            Nu = 0.3 + 0.62 Re^(1/2) Pr^(1/3) / (1 + (0.4/Pr)^(2/3))^(1/4)
                       * (1 + (Re/282000)^(5/8))^(4/5)     (Churchill-Bernstein)

        The correlation needs Re*Pr >= 0.2. Where it is not the case (no
        wind) it is not used: returns inf there, so that natural convection
        is used instead, and the hour is recorded in
        nusselt_out_of_range_hours.
        """
        nu, prandtl, k_air = Air.interp_arrays(
            ("viscosity_kinematic", "prandtl", "thermal_conductivity"), T_film)

        reynolds = np.maximum(wind_speed, 0.0) * self.outer_diameter / nu
        valid = reynolds * prandtl >= 0.2
        if not np.all(valid):
            self._re_pr_out_of_range = True
        nusselt = 0.3 + (0.62 * reynolds ** 0.5 * prandtl ** (1.0 / 3.0)
                         / (1.0 + (0.4 / prandtl) ** (2.0 / 3.0)) ** 0.25
                         * (1.0 + (reynolds / 282000.0) ** (5.0 / 8.0)) ** 0.8)
        resistance = 1.0 / (nusselt * k_air * math.pi * self.L)
        return np.where(valid, resistance, np.inf)

    def natural_convection_resistance(self, T_surface, T_air):
        """
        Natural convection, air properties at Tfilm = (Tsurface + Tair)/2,
        B = 1/Tfilm, and Ra = g B |Tsurface - Tair| Lc^3 / (nu alpha):

        Buried, horizontal plane facing up (Lc = Lca = Lv L / (2 Lv + 2 L)):
            soil warmer than the air: Nu = 0.15 Ra^(1/3)
            soil colder than the air: Nu = 0.52 Ra^(1/5)
            h = k Nu / Lca,   R = 1 / (h Lv L)
        Above ground, horizontal cylinder (Lc = D_ext):
            Nu = (0.6 + 0.387 Ra^(1/6) / (1 + (0.559/Pr)^(9/16))^(8/27))^2
            h = k Nu / D_ext,   R = 1 / (h pi D_ext L)

        |Tsurface - Tair| is used in Ra so that a surface colder than the air
        also gives natural convection. Buried with Tsurface = Tair: Ra = 0,
        h = 0, R = inf.
        """
        T_film = (T_surface + T_air) / 2.0
        nu, alpha, k_air, prandtl = Air.interp_arrays(
            ("viscosity_kinematic", "thermal_diffusivity",
             "thermal_conductivity", "prandtl"), T_film)
        beta = 1.0 / T_film
        delta_T = np.abs(T_surface - T_air)

        if self.above_ground:
            D = self.outer_diameter
            rayleigh = GRAVITY * beta * delta_T * D ** 3 / (nu * alpha)
            nusselt = (0.6 + 0.387 * rayleigh ** (1.0 / 6.0)
                       / (1.0 + (0.559 / prandtl) ** (9.0 / 16.0)) ** (8.0 / 27.0)) ** 2
            h = k_air * nusselt / D
            return 1.0 / (h * math.pi * D * self.L)

        Lca = self.natural_convection_length
        rayleigh = GRAVITY * beta * delta_T * self._lca_cubed / (nu * alpha)
        # Each correlation is only evaluated where it applies (powers of
        # arrays are slow, and usually all sections are on the same side).
        cold = np.asarray(T_surface < T_air)
        if cold.ndim == 0:
            cold = np.full(rayleigh.shape, bool(cold))
        nusselt = np.empty_like(rayleigh)
        nusselt[~cold] = 0.15 * rayleigh[~cold] ** (1.0 / 3.0)   # soil warmer
        nusselt[cold] = 0.52 * rayleigh[cold] ** (1.0 / 5.0)     # soil colder
        h = k_air * nusselt / Lca
        with np.errstate(divide="ignore"):
            return 1.0 / (h * self.convection_length * self.L)

    def radiation_resistance(self, T_surface, T_air):
        """
        Buried:       Rray = 1 / (eps sigma (Tsol + Tair)(Tsol^2 + Tair^2) Lv L)
        Above ground: Rray = 1 / (eps sigma (Tj + Tair)(Tj^2 + Tair^2) pi D_ext L)
                      with D_ext = D + 2 (e_pipe + e_iso + e_jacket)
        """
        h_ray = (self.emissivity * STEFAN_BOLTZMANN
                 * (T_surface + T_air) * (T_surface ** 2 + T_air ** 2))
        if self.above_ground:
            return 1.0 / (h_ray * math.pi * self.outer_diameter * self.L)
        return 1.0 / (h_ray * self.convection_length * self.L)

    def surface_resistance(self, T_surface, T_air, wind_speed, r_conv_air=None):
        """
        1/Rsurface = 1/Rconva + 1/Rray (convection and radiation in parallel).
        Called Rex above ground.

        Rconva is the stronger convection (largest h, so smallest
        resistance) between forced convection by the wind and natural
        convection.

        T_surface  : ground surface (buried) or jacket (above ground) temperature
        r_conv_air : forced-convection Rconva of the hour when already known
                     (buried: it only depends on the air, so run() computes
                     it once per hour)
        """
        if self.above_ground:
            T_film = (T_surface + T_air) / 2.0
            r_forced = self.cylinder_convection_resistance(T_film, wind_speed)
        elif r_conv_air is not None:
            r_forced = r_conv_air
        else:
            r_forced = self.air_convection_resistance(T_air, wind_speed)
        r_natural = self.natural_convection_resistance(T_surface, T_air)
        r_conv = np.minimum(r_forced, r_natural)
        r_ray = self.radiation_resistance(T_surface, T_air)
        return 1.0 / (1.0 / r_conv + 1.0 / r_ray)

    def resistances(self, r_conv_water, T_surface, T_air, wind_speed,
                    r_conv_air=None):
        """
        R1, R2 and Rsurface of every section (K/W):
            R1 = Rtuyau + Rconvw                     (water -> heater)
            R2 = Rsurface + Rsoil + Rjacket + Riso   (heater -> air)
        Rsoil = 0 above ground. r_conv_water: Rconvw of every section, see
        water_resistance().
        """
        r_surface = self.surface_resistance(T_surface, T_air, wind_speed,
                                            r_conv_air)
        r1 = self.r_tuyau + r_conv_water
        r2 = r_surface + self.r_soil + self.r_jacket + self.r_iso
        return r1, r2, r_surface

    def jacket_temperature(self, T_water, r_conv_water, T_air, wind_speed):
        """
        Above ground: temperature of the outer surface of the jacket (K).

          1. first guess:  Tjacket = Tair + 0.1 (Teau - Tair)
          2. Rconva (air properties at Tfilm) and Rray with this guess -> Rex
          3. better value: Tjacket = Tair + (q - q1) Rex
             i.e. the temperature rise across Rex carrying the heat that goes
             to the air. Without heating this is
                 Tjacket = (Rex Teau + Rin Tair) / (Rin + Rex)
             with Rin = Rjacket + Riso + Rtuyau + Rconvw.
        """
        T_jacket = T_air + 0.1 * (T_water - T_air)
        r1, r2, r_ex = self.resistances(r_conv_water, T_jacket, T_air,
                                        wind_speed)
        q1 = self.heat_to_water(T_water, T_air, r1, r2)
        return T_air + (self.q_heating - q1) * r_ex

    def heat_to_water(self, T_water, T_air, r1, r2):
        """
        q1 = (q R1 R2 + Teau R2 + Tair R1) / (Rt R1) - Teau / R1

        Heat flow into the water of every section (W, negative when the
        water loses heat), with q = heating * L (0 without heating).
        """
        q = self.q_heating
        r_total = r1 + r2
        return ((q * r1 * r2 + T_water * r2 + T_air * r1) / (r_total * r1)
                - T_water / r1)

    # ------------------------------------------------------------- time step
    def _step(self, T_air, wind_speed, r_conv_air, T_intake):
        """
        Advance the water by one section (one dT).

        Every section's heat loss is computed from the current tube; the
        resulting temperature of section n is written to section n+1 of the
        next tube and the inlet section gets T_intake (inlet temperature of
        the current hour). The tubes then swap.

        Ice model: after the heat exchange, the water and the ice of every
        section come to equilibrium (_ice_balance(): V_g = Q / (rho_g L_f),
        see the class doc), then the water moves on. The ice stays in its
        section.
        """
        T_water = self.tube.get_temperatures()

        # Water properties, hence Rconvw, at the temperature of each section.
        k_water, mu, cp, v = self.water_properties(T_water)
        r_conv_water = self.water_convection_resistance(k_water, mu, cp, v)

        if self.above_ground:
            self.T_surface = self.jacket_temperature(T_water, r_conv_water,
                                                     T_air, wind_speed)
        r1, r2, r_surface = self.resistances(r_conv_water, self.T_surface,
                                             T_air, wind_speed, r_conv_air)
        q1 = self.heat_to_water(T_water, T_air, r1, r2)   # W into the water

        capacity = self.volume * cp / v                    # M cp (J/K)
        new_T_water = T_water + q1 * self.dt / capacity    # heat gained in dT
        if self.ice:
            # Inner wall for the new water temperature,
            # Twall = T + Rconvw/Rt (T_eq - T), T_eq = Tair + q R2.
            T_eq = T_air + self.q_heating * r2
            wall = new_T_water + r_conv_water / (r1 + r2) * (T_eq - new_T_water)
            new_T_water, self.ice_area = self._ice_balance(
                new_T_water, self.ice_area, capacity, wall,
                self.ice_area > 0.0)

        # Surface temperature: the temperature drop across Rsurface carrying
        # the heat that goes to the air (heater power minus what went into
        # the water). Buried, it is used for Rray at the next step; above
        # ground, jacket_temperature() recomputes it at every step.
        self.T_surface = T_air + (self.q_heating - q1) * r_surface

        shifted = np.empty_like(new_T_water)
        shifted[0] = T_intake
        shifted[1:] = new_T_water[:-1]   # the last section leaves the pipe
        self._next_tube.set_temperatures(shifted)
        self.tube, self._next_tube = self._next_tube, self.tube

    # ------------------------------------------------------------------- run
    # dtype of the saved [hour, section] temperature matrix.
    TEMPERATURE_DTYPE = np.float64

    def _current_temperatures(self):
        """Water temperature (K) of every section right now."""
        return self.tube.get_temperatures()

    def _simulate_hour(self, T_air, wind_speed, r_conv_air, T_intake):
        """Simulate one hour of weather: steps_per_hour steps of dT."""
        for _ in range(self.steps_per_hour):
            self._step(T_air, wind_speed, r_conv_air, T_intake)

    def _blocked_sections(self, ice_area):
        """Sections with phi >= blockage_fraction (boolean array)."""
        return ice_area >= self.blockage_fraction * self.pipe_area

    def _simulate_hour_events(self, T_air, wind_speed, r_conv_air, T_intake,
                              out, out_ice, find_freeze, find_blockage,
                              stop_at):
        """
        Simulate one hour like _simulate_hour(), checking the state after
        every step of dT for the events searched (find_freeze,
        find_blockage, see EVENTS). The steps stop after the step of the
        event `stop_at` if it happens (the rest of the hour is not
        simulated, the state of the simulation being the one after that
        step); otherwise the whole hour is simulated.

        out     : [steps_per_hour, section] array; out[i] receives the water
                  temperatures after step i + 1, for every step simulated
        out_ice : same for phi (None without ice model)

        Returns {event: (k, sections, T_water, phi)} for the events found:
        k (1 .. steps_per_hour) the first step after which it happened,
        `sections` the boolean array of the sections concerned, and the
        water temperatures and phi (None without ice) after that step.
        """
        events = {}
        for k in range(1, self.steps_per_hour + 1):
            self._step(T_air, wind_speed, r_conv_air, T_intake)
            T_water = self._current_temperatures()
            phi = self.ice_fraction if self.ice else None
            out[k - 1] = T_water
            if out_ice is not None:
                out_ice[k - 1] = phi
            if find_freeze and "freeze" not in events:
                frozen = self._frozen_sections(T_water, T_air, wind_speed,
                                               r_conv_air)
                if frozen.any():
                    events["freeze"] = (k, frozen, T_water.copy(), phi)
            if find_blockage and "blockage" not in events:
                blocked = self._blocked_sections(self.ice_area)
                if blocked.any():
                    events["blockage"] = (k, blocked, T_water.copy(), phi)
            if stop_at in events:
                break
        return events

    def run(self, verbose=True, exact_freeze=False, stop_at="freeze"):
        """
        Run the simulation over every hour of the weather data.

        Returns the [row, section] matrix of water temperatures (K),
        `temperatures`: one row at the first step of each hour (the first
        n_hour_rows rows), followed, with exact_freeze, by one row after
        every step of dT of the hour of the stop, the last row being the
        water at the stop. record_times gives the time of each row, and
        ice_fractions phi at the same times (ice model).

        Also records, from the first change of the inlet temperature or of
        the heating on (from the start if both are constant):
          - the freeze: first ice in a section, i.e. its water and inner
            wall at 0 °C (without ice model: first water at or below 0 °C):
            first_freeze_hour, first_freeze_step, first_freeze_label,
            first_freeze_section and first_freeze_position, and the water
            at that time, freeze_temperatures and freeze_ice_fractions
          - the blockage (ice model): first section with
            phi >= blockage_fraction, the same attributes with "blockage"
          (all None if it does not happen). See hours_to_freeze() and
          hours_to_blockage().

        exact_freeze : False (default): the water is checked at the start
                       of every hour only (the recorded temperatures), and
                       the whole weather data is simulated.
                       True: the water is also checked at the end of every
                       hour. When an event has happened during an hour,
                       that hour is simulated again from its start in
                       single steps of dT, checking the water after every
                       step (see _simulate_hour_events()), which gives the
                       step of the event. The simulation stops at the event
                       `stop_at`: `temperatures` holds the hours up to the
                       hour of the stop and the steps of that hour up to
                       the stop, and the state of the simulation (the Tube,
                       the ice) is the one at the stop.
        stop_at      : with exact_freeze, event at which the simulation
                       stops: "freeze" (default, first ice) or "blockage"
                       (ice model: the simulation goes on through the ice
                       until a section is blocked; the times of both
                       events are exact)
        """
        if stop_at not in self.EVENTS:
            raise ValueError(f"stop_at must be one of {self.EVENTS}")
        if stop_at == "blockage" and not self.ice:
            raise ValueError("stop_at='blockage' needs the ice model "
                             "(ice=True)")
        n_hours = len(self.air_temperatures)
        # exact_freeze: room for the steps of dT of the hour of the stop,
        # after the row of the start of that hour.
        extra_rows = self.steps_per_hour if exact_freeze else 0
        n_rows = n_hours + extra_rows
        self.temperatures = np.empty((n_rows, len(self.tube)),
                                     dtype=self.TEMPERATURE_DTYPE)
        self.ice_fractions = (np.empty((n_rows, len(self.tube)),
                                       dtype=np.float32)
                              if self.ice else None)
        self._reset_events()
        freeze_search_start = self._freeze_search_start()
        if self.above_ground:
            # Rconva depends on Tjacket: computed during the simulation.
            conv_air = None
        else:
            # Nu k_air of every hour, computed at once; each hour then gives
            # Rconva = 1 / (Nu k_air L) of every section.
            conv_air = self.air_convection_conductance(self.air_temperatures,
                                                       self.wind_speeds)
        self.nusselt_out_of_range_hours = []
        if verbose:
            added = (f" ({self.tube.added_length:g} m added at the outlet "
                     f"for sections of equal length)"
                     if self.tube.added_length > 0 else "")
            print(f"{len(self.tube)} sections, {self.tube.total_length:g} m"
                  f"{added}, dT = {self.dt:.2f} s, "
                  f"{self.steps_per_hour} steps/hour, {n_hours} hours, "
                  f"{'above ground' if self.above_ground else 'buried'}")

        # Month ("YYYY-MM") of every hour, for the monthly progress log.
        months = [label[:7] for label in self.hour_labels]
        n_months = len(set(months))
        months_done = 0

        start = time.perf_counter()
        month_start = start
        stop = False
        stop_step = 0     # steps of dT into the last hour at the stop
        for h in range(n_hours):
            T_now = self._current_temperatures()
            self.temperatures[h] = T_now
            if self.ice:
                self.ice_fractions[h] = self.ice_fraction

            # Conditions of the hour.
            if conv_air is None:
                r_conv_air = None
            else:
                with np.errstate(divide="ignore"):
                    r_conv_air = 1.0 / (conv_air[h] * self.L)  # inf: no wind
            self._set_hour_heating(h)
            hour_inputs = (self.air_temperatures[h], self.wind_speeds[h],
                           r_conv_air, self.intake_temperatures[h])

            # Events at the start of the hour.
            searching = h >= freeze_search_start
            if searching and self.first_freeze_hour is None:
                frozen = self._frozen_sections(T_now, *hour_inputs[:3])
                if frozen.any():
                    self._record_event("freeze", h, 0, frozen, T_now)
            if searching and self.ice and self.first_blockage_hour is None:
                blocked = self._blocked_sections(self.ice_area)
                if blocked.any():
                    self._record_event("blockage", h, 0, blocked, T_now)
            # exact_freeze: stop as soon as the event stop_at happens (here,
            # if it already had at the inlet temperature or heating change).
            stop = (exact_freeze
                    and getattr(self, f"first_{stop_at}_hour") is not None)

            if not stop:
                self._re_pr_out_of_range = False
                find_freeze = (exact_freeze and searching
                               and self.first_freeze_hour is None)
                find_blockage = (exact_freeze and searching
                                 and stop_at == "blockage"
                                 and self.first_blockage_hour is None)
                if find_freeze or find_blockage:
                    # Steps of the hour recorded after its first row (they
                    # are overwritten by the next hours if it goes on).
                    rows = slice(h + 1, h + 1 + self.steps_per_hour)
                    events = self._simulate_hour_events(
                        *hour_inputs, self.temperatures[rows],
                        None if self.ice_fractions is None
                        else self.ice_fractions[rows],
                        find_freeze, find_blockage, stop_at)
                    for event, (step, sections, T_event, phi) in events.items():
                        self._record_event(event, h, step, sections, T_event,
                                           phi)
                    if stop_at in events:
                        stop, stop_step = True, events[stop_at][0]
                else:
                    self._simulate_hour(*hour_inputs)
                if self._re_pr_out_of_range:
                    self.nusselt_out_of_range_hours.append(self.hour_labels[h])

            if stop:
                if verbose:
                    what = {"freeze": ("Ice" if self.ice else "Water at 0 °C"),
                            "blockage": "Blockage"}[stop_at]
                    label = getattr(self, f"first_{stop_at}_label")
                    print(f"{what} at {label}: simulation stopped "
                          f"(total {time.perf_counter() - start:.1f} s)",
                          flush=True)
                break

            # Log when the last hour of a month has been simulated.
            if verbose and (h + 1 == n_hours or months[h + 1] != months[h]):
                now = time.perf_counter()
                months_done += 1
                print(f"{months[h]} done in {now - month_start:.1f} s "
                      f"(total {now - start:.1f} s), "
                      f"{n_months - months_done} month(s) left", flush=True)
                month_start = now

        # Keep the rows filled: the hours simulated and, after a stop, the
        # steps of dT of the hour of the stop.
        if stop:
            self.n_hour_rows = h + 1
            n_step_rows = stop_step
        else:
            self.n_hour_rows = n_hours
            n_step_rows = 0
        n_rows = self.n_hour_rows + n_step_rows
        self.temperatures = self.temperatures[:n_rows]
        if self.ice:
            self.ice_fractions = self.ice_fractions[:n_rows]
        self.record_times = self._record_times(self.n_hour_rows, n_step_rows)

        if verbose and self.nusselt_out_of_range_hours:
            print(f"Note: Re*Pr < 0.2 during "
                  f"{len(self.nusselt_out_of_range_hours)} hour(s) (no wind): "
                  f"Churchill-Bernstein not valid, natural convection used. "
                  f"See nusselt_out_of_range_hours.")
        if verbose:
            change = self.change_hour
            if change is None:
                reference = "the start"
            else:
                changed = " and ".join(
                    name for name, hour in (("intake", self.intake_change_hour),
                                            ("heating", self.heating_change_hour))
                    if hour == change)
                reference = f"the {changed} change ({self.hour_labels[change]})"
            what = "ice" if self.ice else "0 °C"
            if self.first_freeze_hour is None:
                print(f"No {what} after {reference}.")
            else:
                print(f"First {what}: {self.first_freeze_label}, "
                      f"{self.first_freeze_position:.1f} m from the inlet, "
                      f"{self.hours_to_freeze():g} h after {reference}.")
            if self.ice and self.first_blockage_hour is not None:
                print(f"First blockage (phi >= {self.blockage_fraction:g}): "
                      f"{self.first_blockage_label}, "
                      f"{self.first_blockage_position:.1f} m from the inlet, "
                      f"{self.hours_to_blockage():g} h after {reference}.")
            elif self.ice and self.first_freeze_hour is not None:
                print(f"No blockage (largest phi "
                      f"{float(self.ice_fraction.max()):.3f} at the end).")
        return self.temperatures

    # ------------------------------------------------------- first 0 °C
    @property
    def change_hour(self):
        """
        First hour at which the inlet temperature or the heating changes
        (the earlier of intake_change_hour and heating_change_hour), None
        if both are constant.
        """
        hours = [hour for hour in (self.intake_change_hour,
                                   self.heating_change_hour)
                 if hour is not None]
        return min(hours) if hours else None

    def _freeze_search_start(self):
        """First hour searched for 0 °C: change_hour, or 0 if none."""
        return 0 if self.change_hour is None else self.change_hour

    def _record_event(self, event, h, step, sections, T_water, phi=None):
        """
        Record the event (see EVENTS) of the sections `sections` (boolean
        array, at least one True), in the state `step` steps of dT after
        the start of hour h, with the water temperatures T_water and phi
        (None: the current ice_fraction).
        """
        section = int(np.flatnonzero(sections)[0])   # closest to the inlet
        when = (datetime.strptime(self.hour_labels[h], "%Y-%m-%d %H:%M")
                + timedelta(seconds=step * self.dt))
        values = dict(
            hour=h, step=step, time=when,
            # "YYYY-MM-DD HH:00" at the start of the hour, else to the second.
            label=(self.hour_labels[h] if step == 0
                   else when.strftime("%Y-%m-%d %H:%M:%S")),
            section=section, position=float(self.L[:section].sum()))
        for name, value in values.items():
            setattr(self, f"first_{event}_{name}", value)
        setattr(self, f"{event}_temperatures", np.array(T_water, dtype=float))
        if self.ice:
            phi = self.ice_fraction if phi is None else phi
            setattr(self, f"{event}_ice_fractions", np.array(phi, dtype=float))

    def _record_times(self, n_hour_rows, n_step_rows):
        """
        Time of each row of `temperatures` (numpy datetime64, to the ms):
        the start of the first n_hour_rows hours, then n_step_rows steps of
        dT after the start of the last of them.
        """
        hours = np.array([label.replace(" ", "T")
                          for label in self.hour_labels[:n_hour_rows]],
                         dtype="datetime64[h]").astype("datetime64[ms]")
        if n_step_rows == 0:
            return hours
        offsets = np.round(np.arange(1, n_step_rows + 1) * self.dt * 1000.0)
        steps = hours[-1] + offsets.astype(np.int64).astype("timedelta64[ms]")
        return np.concatenate([hours, steps])

    def hours_to_freeze(self):
        """
        Time (h) between the first change of the inlet temperature or of
        the heating (start of change_hour, or the start of the simulation if
        both are constant) and the freeze: the first ice in any section
        (without ice model: the first water temperature <= 0 °C). None if
        the water never freezes.

        run(exact_freeze=False): the water is only checked at the start of
        each hour, so it froze during the hour before: whole hours, accurate
        to 1 h.
        run(exact_freeze=True): the freeze happens first_freeze_step steps
        of dT into first_freeze_hour, i.e.
            (first_freeze_hour - change_hour) + first_freeze_step dT / 3600
        accurate to one step dT (a few seconds).
        """
        return self._hours_to("freeze")

    def hours_to_blockage(self):
        """
        Same as hours_to_freeze(), up to the first blockage (a section with
        phi >= blockage_fraction), None if no section is blocked. Exact to
        one step dT with run(exact_freeze=True, stop_at="blockage").
        """
        return self._hours_to("blockage")

    def _hours_to(self, event):
        hour = getattr(self, f"first_{event}_hour")
        if hour is None:
            return None
        hours = hour - self._freeze_search_start()
        step = getattr(self, f"first_{event}_step")
        if step:
            hours += step * self.dt / 3600.0
        return hours


if __name__ == "__main__":
    # Example values: replace with the ones from the TP.
    sim = ThermalSimulation(
        total_length=5300.0, section_length=1.5,
        k_pipe=0.4, pipe_thickness=0.0088, pipe_diameter=0.15,
        k_iso=0.022, iso_thickness=0.05,
        k_jacket=0.4, jacket_thickness=0.00127,
        burial_depth=1, k_soil=2.56, convection_length=10.0,
        emissivity=0.9,
        T_intake=273.15 + 4, flow_rate=950.0,
        heating=None,   # W/m, e.g. 5.0 to add the heating element
        above_ground=False,
    )
    sim.run()
    plot_temperature_map(sim)
