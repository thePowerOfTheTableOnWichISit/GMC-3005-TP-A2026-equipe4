import math
import time
from datetime import datetime, timedelta

import numpy as np

from air import Air
from draw_data import plot_temperature_map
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

    Parameters
    ----------
    total_length      : total length of the pipe (m)
    section_length    : length of one section (m)
    k_pipe            : thermal conductivity of the pipe (W/m.K)
    pipe_thickness    : pipe wall thickness (m)
    pipe_diameter     : pipe inner diameter (m)
    k_iso             : thermal conductivity of the insulation (W/m.K)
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
    """

    def __init__(self, total_length, section_length,
                 k_pipe, pipe_thickness, pipe_diameter,
                 k_iso, iso_thickness,
                 k_jacket, jacket_thickness,
                 burial_depth, k_soil, convection_length, emissivity,
                 T_intake, flow_rate, heating=None, above_ground=False,
                 weather=None):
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
        # freeze, up to the freeze. record_times: time of each row.
        self.temperatures = None
        self.n_hour_rows = None
        self.record_times = None

        # Hours at which the inlet temperature and the heating first change
        # (None if constant), and the first recorded water temperature
        # <= 0 °C from the first of these changes on (filled by run()). See
        # hours_to_freeze().
        self.intake_change_hour = self._first_change_hour(
            self.intake_temperatures)
        self.heating_change_hour = self._first_change_hour(
            self.hourly_heating)
        self.first_freeze_hour = None       # index of the hour
        self.first_freeze_step = None       # steps of dT into that hour
        self.first_freeze_label = None      # "YYYY-MM-DD HH:00" (or HH:MM:SS)
        self.first_freeze_time = None       # datetime of the freeze
        self.first_freeze_section = None    # index of the section
        self.first_freeze_position = None   # distance from the inlet (m)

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
        water_convection_resistance().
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

        energy = self.volume * cp * T_water / v           # J
        new_energy = energy + q1 * self.dt                # heat gained during dT
        new_T_water = new_energy * v / (self.volume * cp)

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

    def _simulate_hour_to_freeze(self, T_air, wind_speed, r_conv_air,
                                 T_intake, out):
        """
        Simulate one hour like _simulate_hour(), checking the water after
        every step of dT. Returns the number k (1 .. steps_per_hour) of the
        first step after which a section is at or below 0 °C, the state of
        the simulation being the one after that step (the rest of the hour
        is not simulated), or None if the water stays above 0 °C.

        out : [steps_per_hour, section] array; out[i] receives the water
              temperatures after step i + 1, for every step simulated.
        """
        for k in range(1, self.steps_per_hour + 1):
            self._step(T_air, wind_speed, r_conv_air, T_intake)
            T_water = self._current_temperatures()
            out[k - 1] = T_water
            if T_water.min() <= FREEZING_POINT:
                return k
        return None

    def run(self, verbose=True, exact_freeze=False):
        """
        Run the simulation over every hour of the weather data.

        Returns the [row, section] matrix of water temperatures (K),
        `temperatures`: one row at the first step of each hour (the first
        n_hour_rows rows), followed, with exact_freeze, by one row after
        every step of dT of the hour of the freeze, the last row being the
        water at the freeze. record_times gives the time of each row.

        Also records when, from the first change of the inlet temperature
        or of the heating on (from the start if both are constant), the
        water of a section first is at or below 0 °C: first_freeze_hour,
        first_freeze_step, first_freeze_label, first_freeze_section and
        first_freeze_position (all None if the water never reaches 0 °C).
        See hours_to_freeze().

        exact_freeze : False (default): the water is checked at the start
                       of every hour only (the recorded temperatures), and
                       the whole weather data is simulated.
                       True: the water is also checked at the end of every
                       hour. When it has reached 0 °C during an hour, that
                       hour is simulated again from its start in single
                       steps of dT, checking the water after every step
                       (see _simulate_hour_to_freeze()), which gives the
                       step at which it reaches 0 °C. Every step of that
                       hour is recorded in `temperatures`, after the start
                       of the hour. The simulation then stops there:
                       `temperatures` holds the hours up to the hour of the
                       freeze and the steps of that hour up to the freeze,
                       and the state of the simulation (the Tube) is the
                       one at the freeze.
        """
        n_hours = len(self.air_temperatures)
        # exact_freeze: room for the steps of dT of the hour of the freeze,
        # after the row of the start of that hour.
        extra_rows = self.steps_per_hour if exact_freeze else 0
        self.temperatures = np.empty((n_hours + extra_rows, len(self.tube)),
                                     dtype=self.TEMPERATURE_DTYPE)
        self.first_freeze_hour = self.first_freeze_step = None
        self.first_freeze_label = self.first_freeze_time = None
        self.first_freeze_section = self.first_freeze_position = None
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
            print(f"{len(self.tube)} sections, dT = {self.dt:.2f} s, "
                  f"{self.steps_per_hour} steps/hour, {n_hours} hours, "
                  f"{'above ground' if self.above_ground else 'buried'}")

        # Month ("YYYY-MM") of every hour, for the monthly progress log.
        months = [label[:7] for label in self.hour_labels]
        n_months = len(set(months))
        months_done = 0

        start = time.perf_counter()
        month_start = start
        stop = False
        for h in range(n_hours):
            T_now = self._current_temperatures()
            self.temperatures[h] = T_now
            searching = (self.first_freeze_hour is None
                         and h >= freeze_search_start)
            if searching:
                self._record_freeze(h, T_now)   # at the start of the hour
                searching = self.first_freeze_hour is None
            # exact_freeze: stop as soon as the water is at 0 °C (here, if
            # it already was at the inlet temperature or heating change).
            stop = exact_freeze and self.first_freeze_hour is not None

            if not stop:
                self._re_pr_out_of_range = False
                if conv_air is None:
                    r_conv_air = None
                else:
                    with np.errstate(divide="ignore"):
                        r_conv_air = 1.0 / (conv_air[h] * self.L)  # inf: no wind
                self._set_hour_heating(h)
                hour_inputs = (self.air_temperatures[h], self.wind_speeds[h],
                               r_conv_air, self.intake_temperatures[h])
                if exact_freeze and searching:
                    # Steps of the hour recorded after its first row.
                    step_rows = self.temperatures[h + 1:
                                                  h + 1 + self.steps_per_hour]
                    step = self._simulate_hour_to_freeze(*hour_inputs,
                                                         step_rows)
                    if step is not None:
                        self._record_freeze(h, self._current_temperatures(),
                                            step)
                        stop = True
                else:
                    self._simulate_hour(*hour_inputs)
                if self._re_pr_out_of_range:
                    self.nusselt_out_of_range_hours.append(self.hour_labels[h])

            if stop:
                if verbose:
                    print(f"Water at 0 °C at {self.first_freeze_label}: "
                          f"simulation stopped "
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

        # Keep the rows filled: the hours simulated and, after a stop at
        # the freeze, the steps of dT of the hour of the freeze.
        if stop:
            self.n_hour_rows = h + 1
            n_step_rows = self.first_freeze_step
        else:
            self.n_hour_rows = n_hours
            n_step_rows = 0
        self.temperatures = self.temperatures[:self.n_hour_rows + n_step_rows]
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
            if self.first_freeze_hour is None:
                print(f"The water never reaches 0 °C after {reference}.")
            else:
                print(f"First 0 °C: {self.first_freeze_label}, "
                      f"{self.first_freeze_position:.1f} m from the inlet, "
                      f"{self.hours_to_freeze():g} h after {reference}.")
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

    def _record_freeze(self, h, T_water, step=0):
        """
        Record the freeze if the water of a section is at or below 0 °C in
        T_water, the state `step` steps of dT after the start of hour h.
        """
        frozen = np.flatnonzero(T_water <= FREEZING_POINT)
        if frozen.size:
            section = int(frozen[0])          # closest to the inlet
            self.first_freeze_hour = h
            self.first_freeze_step = step
            self.first_freeze_time = (
                datetime.strptime(self.hour_labels[h], "%Y-%m-%d %H:%M")
                + timedelta(seconds=step * self.dt))
            # "YYYY-MM-DD HH:00" at the start of the hour, else to the second.
            self.first_freeze_label = (
                self.hour_labels[h] if step == 0
                else self.first_freeze_time.strftime("%Y-%m-%d %H:%M:%S"))
            self.first_freeze_section = section
            self.first_freeze_position = float(self.L[:section].sum())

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
        both are constant) and the first water temperature <= 0 °C in any
        section. None if the water never reaches 0 °C.

        run(exact_freeze=False): temperatures are only checked at the start
        of each hour, so the water reached 0 °C during the hour before:
        whole hours, accurate to 1 h.
        run(exact_freeze=True): the freeze happens first_freeze_step steps
        of dT into first_freeze_hour, i.e.
            (first_freeze_hour - change_hour) + first_freeze_step dT / 3600
        accurate to one step dT (a few seconds).
        """
        if self.first_freeze_hour is None:
            return None
        hours = self.first_freeze_hour - self._freeze_search_start()
        if self.first_freeze_step:
            hours += self.first_freeze_step * self.dt / 3600.0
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
