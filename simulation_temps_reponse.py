"""
Time for the ice to block the pipe after a failure: time between the
failure (a change of one parameter) and the moment the first section of the
pipe is 95 % frozen (phi = ice cross-section / pipe cross-section >=
FROZEN_FRACTION, see the ice model of ThermalSimulation), for each
configuration (rows) and failure (columns) of the table of the TP.

Rows (operating state before the failure):
    Tracage thermique    : heat tracing at 13 W/m buried, 20 W/m above
                           ground, intake water at 0 °C
    Chauffage à la pompe : no heat tracing, intake water at 1.48 °C buried,
                           1.55 °C above ground
    each buried (enfouie) or above ground (hors terre).

Columns (failures):
    Tracage thermique brise    : heating -> 0 W/m (NA without heat tracing)
    Chauffage à la pompe brise : intake water -> 0.1 °C (NA with heat
                                 tracing)
    Débit diminue de moitié    : flow rate / 2
    Pompe brise complètement   : flow rate -> 0 (water at rest, see
                                 ThermalSimulationStagnant)
    Isolant brisé sur 3 m      : on INSULATION_BREAK_LENGTH (3 m) of pipe,
                                 the insulation conducts like the soil
                                 (k_iso = k_soil), the rest of the pipe is
                                 intact. The break is where the water is
                                 coldest at the failure (worst case), unless
                                 INSULATION_BREAK_START is set.

Method, for each row, with constant design conditions all along (air at
-45 °C, wind at 72 km/h, the conditions used to size the heat tracing and
the pump heating in simulation_de_cas.py):
  1. Normal operation: the pipe runs in the state before the failure during
     the first WARMUP_MONTHS months of the calendar of the weather data,
     from a pipe full of water at the intake temperature (see warm_up()).
  2. Failure, at 00:00 on the first day of the next month: for each
     failure, a simulation with the parameters after the failure continues
     from the state at the failure (water, outer surface and ice), with the
     same conditions, until a section is 95 % frozen (time to one step dT),
     or for at most HORIZON_DAYS (see hours_to_frozen()). The flow rate and
     k_iso cannot change during one simulation, hence the two simulations.
     The volume of ice in the most frozen section (% of the volume of the
     section, 100 % if the pipe freezes) is also given for each case.

Ice: a section starts to freeze once its water and its inner wall are at
0 °C; then the heat Q it loses below 0 °C freezes V_g = Q / (rho_g L_f)
(see ThermalSimulation). Time steps (see ThermalSimulationLinear): steps
of dT (time for the water to cross one section, 10 s for water at rest)
until the first ice, steps of one hour while the ice grows, and the hour
at the end of which a section is FROZEN_FRACTION frozen again in steps of
dT (DT_STEPS_BEFORE_ICE).

With a flow, the model keeps the flow rate constant while the ice narrows
the pipe (see ThermalSimulation): its results are rough once a section is
mostly blocked.
"""
import math
import time

import numpy as np
import pandas as pd

from thermal_simulation import GRAVITY
from thermal_simulation_linear import ThermalSimulationLinear
from tube import Tube
from water import Water
from weather_data import WeatherData

KELVIN = 273.15   # °C -> K

# Design conditions, constant during the whole study.
T_AIR = -45.0       # °C
WIND_SPEED = 72.0   # km/h

# Pipe (same values as simulation_de_cas.py). above_ground, heating and
# T_intake are set by each row of the table.
PIPE_PARAMS = dict(
    total_length=5300.0, section_length=1.5,
    k_pipe=0.4, pipe_thickness=0.0088, pipe_diameter=0.15,
    k_iso=0.022, iso_thickness=0.05,
    k_jacket=15.1, jacket_thickness=0.00079,   # 22 ga stainless
    burial_depth=1, k_soil=2.56, convection_length=10.0,
    emissivity=0.22,
    flow_rate=950.0,   # m^3/day
)

# W/m, heat tracing on, buried / above ground pipe.
HEAT_TRACING_BURIED = 13.0
HEAT_TRACING_ABOVE_GROUND = 20.0
T_INTAKE_HEAT_TRACING = 0     # °C, intake water with heat tracing
# °C, intake water heated at the pump, buried / above ground pipe.
T_INTAKE_PUMP_HEATING_BURIED = 1.48
T_INTAKE_PUMP_HEATING_ABOVE_GROUND = 1.55
T_INTAKE_PUMP_HEATING_OFF = 0  # °C, intake water when the pump heating fails

# Months of normal operation before the failure.
WARMUP_MONTHS = 4

# A section counts as frozen once phi >= FROZEN_FRACTION.
FROZEN_FRACTION = 1
# Duration simulated after the failure before concluding that no section
# gets frozen (water at rest: about 5 days at -45 °C).
HORIZON_DAYS = 30
# Time steps (see ThermalSimulationLinear): True, steps of dT until the
# first ice, then steps of one hour while the ice grows, and the hour of
# the blockage again in steps of dT. False: the hours without ice in one
# closed form instead of steps of dT (same result, much faster).
DT_STEPS_BEFORE_ICE = False

# Insulation break: on INSULATION_BREAK_LENGTH m of pipe, the insulation
# conducts like the soil (k_iso = k_soil).
INSULATION_BREAK_LENGTH = 3.0   # m
# Distance from the inlet to the start of the break (m). None: the break
# ends at the section where the water is coldest at the failure, the worst
# place (least margin above 0 °C), see insulation_break_start().
INSULATION_BREAK_START = None


# --------------------------------------------------------- water at rest
class ThermalSimulationStagnant(ThermalSimulationLinear):
    """
    Pump stopped: the water stays at rest in the pipe (flow rate 0). Same
    parameters (flow_rate must be 0) and same resistances as
    ThermalSimulationLinear, except:

      - no advection: each section cools (or is heated) in place, the
        inlet temperature is not used;
      - internal convection: natural convection of the water at rest in
        the horizontal pipe instead of forced convection, see
        water_resistance();
      - dT is a fixed time step (time_step, s, dividing one hour) instead of
        the time for the water to cross one section.

    One step of section j is new_T = T + a_j (T_eq,j - T), as in
    ThermalSimulationLinear but without the shift between sections, so the
    k first steps of an hour (a_j and T_eq,j evaluated once per hour) give

        T^(k) = T_eq + (T^(0) - T_eq) (1 - a)^k

    The water tends to T_eq = Tair + q R2: it never freezes if T_eq > 0 °C.

    Ice (ice=True): the same ice model and time steps as
    ThermalSimulationLinear. Once the water and the inner wall of a section
    reach 0 °C, its water stays at Tf and all the heat the section loses
    freezes V_g = Q / (rho_g L_f), with Q = (Tf - T_eq) dT / Rt per step,
    until the section is full of ice (phi = 1).
    """

    ADVECTION = False   # no shift between sections
    # Natural convection: first guess of Nu for the wall temperature, and
    # fixed-point iterations on it (see water_resistance()).
    FIRST_GUESS_NUSSELT = 3.66
    WALL_ITERATIONS = 3

    def __init__(self, *, time_step=10.0, **params):
        if params.get("flow_rate") != 0.0:
            raise ValueError("ThermalSimulationStagnant is for flow_rate = 0")
        # The parent needs a flow rate > 0 to compute dT and Re: any value,
        # both are replaced below.
        super().__init__(**dict(params, flow_rate=1.0))
        self.flow_rate = 0.0
        self._reynolds_numerator = 0.0   # Re = 0: no forced convection
        self.steps_per_hour = max(1, round(3600.0 / time_step))
        self.dt = 3600.0 / self.steps_per_hour

    def natural_convection_water(self, T_water, T_wall, diameter):
        """
        Rconvw = 1 / (h pi D L) = 1 / (Nu k pi L) of every section, natural
        convection of the water at rest inside a horizontal cylinder of
        diameter D = `diameter` (m) whose surface is at T_wall (K)
        (Churchill and Chu):

            Nu = (0.6 + 0.387 Ra^(1/6) / (1 + (0.559/Pr)^(9/16))^(8/27))^2
            Ra = g |beta| |Ts - Teau| D^3 / (nu alpha),   alpha = k / (rho cp)

        with the properties of the water at the film temperature
        (Ts + Teau)/2. |beta| and |Ts - Teau|: water is densest near 4 °C
        (beta < 0 below), and the correlation is the same for a surface
        colder or warmer than the water. With Ts = Teau (or beta = 0 near
        4 °C), Ra = 0 and Nu = 0.36 (conduction).
        """
        T_film = 0.5 * (T_wall + T_water)
        k_water, mu, cp, v = self.water_properties(T_film)
        beta = Water.interp_array("beta", T_film)
        nu = mu * v                   # m^2/s
        alpha = k_water * v / cp      # m^2/s
        prandtl = mu * cp / k_water
        rayleigh = (GRAVITY * np.abs(beta) * np.abs(T_wall - T_water)
                    * diameter ** 3 / (nu * alpha))
        nusselt = (0.6 + 0.387 * rayleigh ** (1.0 / 6.0)
                   / (1.0 + (0.559 / prandtl) ** (9.0 / 16.0)) ** (8.0 / 27.0)
                   ) ** 2
        return 1.0 / (nusselt * k_water * math.pi * self.L)

    def water_resistance(self, T_water, T_air, wind_speed, r_conv_air):
        """
        Rconvw of every section by natural convection of the water at rest
        (natural_convection_water()), with D the inner diameter of the pipe
        and Ts its inner wall, Ts = Teau + q1 Rconvw, which depends on
        Rconvw: found by WALL_ITERATIONS fixed-point iterations, from
        Nu = FIRST_GUESS_NUSSELT.
        """
        k_water = self.water_properties(T_water)[0]
        r_conv = 1.0 / (self.FIRST_GUESS_NUSSELT * k_water * math.pi * self.L)
        for _ in range(self.WALL_ITERATIONS):
            if self.above_ground:
                T_surface = self.jacket_temperature(T_water, r_conv, T_air,
                                                    wind_speed)
            else:
                T_surface = self.T_surface
            r1, r2, _ = self.resistances(r_conv, T_surface, T_air, wind_speed,
                                         r_conv_air)
            q1 = self.heat_to_water(T_water, T_air, r1, r2)
            T_wall = T_water + q1 * r_conv
            r_conv = self.natural_convection_water(T_water, T_wall,
                                                   self.pipe_diameter)
        return r_conv

    def _closed_form_ok(self, a):
        return True   # no product over the sections

    def _advance_hour(self, T_water, a, T_eq, T_intake, iced=None):
        """
        T^(m) above for every section (temperatures relative to Tf); the
        sections `iced` (a_j = 0) stay at Tf.
        """
        T_end = T_eq + (T_water - T_eq) * (1.0 - a) ** self.steps_per_hour
        if iced is not None:
            T_end[iced] = 0.0
        return T_end

    def _arriving_water(self, T_water, a, T_eq, T_intake, iced):
        """No advection: the water of each section stays in it."""
        return T_water


# ------------------------------------------------------- insulation break
def insulation_break_start(state, initial, length=INSULATION_BREAK_LENGTH,
                           start=INSULATION_BREAK_START):
    """
    Distance from the inlet to the start of the insulation break (m), for
    the operating state `state` whose simulation at the failure is
    `initial` (see warm_up()).

    start : distance given (m), or None: the break ends at the end of the
            section where the water is coldest in `initial`, i.e. where the
            water has the least margin above 0 °C (worst case), moved to
            stay inside the pipe (e.g. from the inlet if the coldest water
            is in the first section).
    """
    # Length of the pipe, rounded up to a whole number of sections (Tube).
    total = Tube.rounded_length(state["total_length"], state["section_length"])
    if start is None:
        ends = np.cumsum(Tube.section_lengths(state["total_length"],
                                              state["section_length"]))
        end = float(ends[int(np.argmin(initial.T_water))])
        return min(max(end - length, 0.0), total - length)
    if not 0.0 <= start <= total - length:
        raise ValueError(f"the break of {length:g} m from {start:g} m does "
                         f"not fit in the pipe of {total:g} m")
    return float(start)


def insulation_conductivities(state, start, length, k_break):
    """
    k_iso (W/m.K) of every section, as an array for the simulation (see
    Tube), with the insulation broken from `start` to `start + length` m
    from the inlet: k_break there, state["k_iso"] elsewhere. A section
    partly in the break gets the mean of the two weighted by length (the
    insulation of its two parts conducts in parallel).
    """
    lengths = Tube.section_lengths(state["total_length"],
                                   state["section_length"])
    x_end = np.cumsum(lengths)
    x_start = x_end - lengths
    overlap = np.clip(np.minimum(x_end, start + length)
                      - np.maximum(x_start, start), 0.0, None)
    return state["k_iso"] + overlap / lengths * (k_break - state["k_iso"])


def _break_insulation(state, initial):
    start = insulation_break_start(state, initial)
    return dict(state, k_iso=insulation_conductivities(
        state, start, INSULATION_BREAK_LENGTH, state["k_soil"]))


# ---------------------------------------------------------- table layout
# Rows: operating state before the failure (added to PIPE_PARAMS).
ROWS = {
    "Tracage thermique, isolée, enfouie": dict(
        above_ground=False, heating=HEAT_TRACING_BURIED,
        T_intake=T_INTAKE_HEAT_TRACING),
    "Tracage thermique, isolée, hors terre": dict(
        above_ground=True, heating=HEAT_TRACING_ABOVE_GROUND,
        T_intake=T_INTAKE_HEAT_TRACING),
    "Chauffage à la pompe, isolée, enfouie": dict(
        above_ground=False, heating=0.0,
        T_intake=T_INTAKE_PUMP_HEATING_BURIED),
    "Chauffage à la pompe, isolée, hors terre": dict(
        above_ground=True, heating=0.0,
        T_intake=T_INTAKE_PUMP_HEATING_ABOVE_GROUND),
}

# Columns: failure(state, initial) gives the operating state after the
# failure, from the state before it and its simulation at the failure
# `initial`; None where the failure does not apply (NA).
FAILURES = {
    "Tracage thermique brise":
        lambda s, initial: dict(s, heating=0.0) if s["heating"] > 0.0 else None,
    "Chauffage à la pompe brise":
        lambda s, initial: (dict(s, T_intake=T_INTAKE_PUMP_HEATING_OFF)
                            if s["heating"] == 0.0 else None),
    "Débit diminue de moitié":
        lambda s, initial: dict(s, flow_rate=s["flow_rate"] / 2.0),
    "Pompe brise complètement (débit naturel seulement)":
        lambda s, initial: dict(s, flow_rate=0.0),
    f"Isolant brisé sur {INSULATION_BREAK_LENGTH:g} m (k_iso = k_sol)":
        _break_insulation,
}


# ------------------------------------------------------------ simulations
def constant_weather(weather, start_month, days, T_air=T_AIR,
                     wind_speed=WIND_SPEED):
    """
    Weather of `days` days with the air at T_air (°C) and the wind at
    wind_speed (km/h) at every hour, on the calendar of `weather` (for the
    hour labels) from the first day of its month of index start_month
    (0: the first month). `weather` is not modified.
    """
    n_months, available = start_month, 0
    while available < days:
        if n_months == len(weather.months):
            raise ValueError(f"the weather data has {available} days from "
                             f"its month of index {start_month}, {days} "
                             f"are needed")
        available += len(weather.data[n_months])
        n_months += 1
    conditions = weather.first_months(n_months).with_values(
        **{"Temp": T_air, "Wind Spd": wind_speed})
    conditions.months = conditions.months[start_month:]
    conditions.data = conditions.data[start_month:]
    excess = available - days
    if excess:
        conditions.data[-1] = conditions.data[-1][:-excess]
    return conditions


def make_simulation(state, weather):
    """
    Simulation of the operating state (T_intake in °C), a section counting
    as frozen at phi >= FROZEN_FRACTION; water at rest if the flow rate is 0.
    """
    params = dict(state, T_intake=state["T_intake"] + KELVIN,
                  blockage_fraction=FROZEN_FRACTION, weather=weather,
                  dt_steps_before_ice=DT_STEPS_BEFORE_ICE)
    if state["flow_rate"] == 0.0:
        return ThermalSimulationStagnant(**params)
    return ThermalSimulationLinear(**params)


def warm_up(state, weather):
    """
    Normal operation in the operating state `state` (flow rate > 0) during
    the first WARMUP_MONTHS months of the calendar of `weather`, with
    constant conditions, the pipe being full of water at the intake
    temperature at the start. Returns the simulation, whose state is the
    one at the failure. With constant conditions and plug flow, the pipe is
    in steady state after one residence time (a few hours).

    Raises ValueError if ice forms during these months: that operating
    state already freezes before any failure.
    """
    days = sum(len(days) for days in weather.data[:WARMUP_MONTHS])
    sim = make_simulation(state, constant_weather(weather, 0, days))
    sim.run(verbose=False, exact_freeze=True)
    if sim.first_freeze_hour is not None:
        raise ValueError(f"ice forms at {sim.first_freeze_label}, before any "
                         f"failure (state {state})")
    return sim


def hours_to_frozen(state, initial, weather):
    """
    Time (h) from the failure until a section is FROZEN_FRACTION frozen, in
    the operating state `state` (after the failure), starting from the
    state of the simulation `initial` at the failure (see warm_up()), with
    constant conditions on the calendar of `weather` from the month after
    the normal operation. The simulation runs with exact_freeze=True and
    stop_at="blockage" (time to one step dT), during at most HORIZON_DAYS.

    With constant conditions the hours of the simulation only set when the
    coefficients are evaluated, so the time is counted in steps of dT:
    (hours x steps per hour + steps) x dT.

    Returns (hours, position, phi_max): hours None if no section is frozen
    within HORIZON_DAYS, position the distance from the inlet of the frozen
    section (m), phi_max the fraction of its volume filled with ice of the
    most frozen section, the largest phi of any section during the
    simulation (at the start of every hour and at the stop): 1 (100 %) if
    the pipe freezes with FROZEN_FRACTION = 1, less otherwise.
    """
    sim = make_simulation(state, constant_weather(weather, WARMUP_MONTHS,
                                                  HORIZON_DAYS))
    # Continue from the state at the failure.
    sim.T_water = np.array(initial.T_water, dtype=float)
    sim.tube.set_temperatures(sim.T_water)
    sim.T_surface = np.array(initial.T_surface, dtype=float)
    sim.ice_area = np.array(initial.ice_area, dtype=float)

    sim.run(verbose=False, exact_freeze=True, stop_at="blockage")
    # Most frozen section: largest phi over the sections and the times.
    phi_max = float(sim.ice_fractions.max())
    if sim.first_blockage_hour is None:
        return None, None, phi_max
    steps = (sim.first_blockage_hour * sim.steps_per_hour
             + sim.first_blockage_step)
    return steps * sim.dt / 3600.0, sim.first_blockage_position, phi_max


def run_table(weather=None, verbose=True):
    """
    Simulate every cell of the table (see the module doc).

    weather : optional WeatherData, only used for its calendar; loaded from
              the default file if omitted
    verbose : print every simulation

    Returns (hours, frozen), two DataFrames [row, failure]:
        hours  : times from the failure until a section is FROZEN_FRACTION
                 frozen (h), inf where no section is frozen within
                 HORIZON_DAYS
        frozen : fraction of its volume filled with ice of the most frozen
                 section after the failure (0 .. 1), see hours_to_frozen()
    both NaN where the failure does not apply (NA).
    """
    if weather is None:
        weather = WeatherData()
    hours = pd.DataFrame(np.nan, index=list(ROWS), columns=list(FAILURES))
    frozen = hours.copy()
    for row, operation in ROWS.items():
        before = dict(PIPE_PARAMS, **operation)
        start = time.perf_counter()
        initial = warm_up(before, weather)
        if verbose:
            water = initial.T_water - KELVIN
            print(f"{row}: after {WARMUP_MONTHS} months of normal operation, "
                  f"water from {water.min():.4f} to {water.max():.4f} °C "
                  f"({time.perf_counter() - start:.1f} s)", flush=True)

        for failure, change in FAILURES.items():
            after = change(before, initial)
            if after is None:
                continue   # NA
            start = time.perf_counter()
            h, position, phi_max = hours_to_frozen(after, initial, weather)
            hours.loc[row, failure] = np.inf if h is None else h
            frozen.loc[row, failure] = phi_max
            if verbose:
                outcome = (f"not frozen in {HORIZON_DAYS} days" if h is None
                           else f"frozen after {h:.2f} h, {position:.1f} m "
                                f"from the inlet")
                print(f"    {failure}: {outcome}, most frozen section "
                      f"{phi_max:.1%} ({time.perf_counter() - start:.1f} s)",
                      flush=True)
    return hours, frozen


if __name__ == "__main__":
    start = time.perf_counter()
    hours, frozen = run_table(WeatherData())   # only its calendar is used
    conditions = (f"air à {T_AIR:g} °C et vent à {WIND_SPEED:g} km/h, "
                  f"défaillance après {WARMUP_MONTHS} mois de fonctionnement "
                  f"normal")
    table = hours.map(lambda h: "NA" if np.isnan(h)
                      else f"non atteint ({HORIZON_DAYS} j)" if np.isinf(h)
                      else f"{h:.1f}")
    frozen_table = frozen.map(lambda f: "NA" if np.isnan(f) else f"{f:.1%}")
    with pd.option_context("display.width", 400, "display.max_columns", None,
                           "display.max_colwidth", 80):
        print()
        print(f"Temps (h) entre la défaillance et la première section gelée "
              f"à {FROZEN_FRACTION:.0%}, {conditions}")
        print(table.to_string())
        print()
        print(f"Volume de glace dans la section la plus gelée après la "
              f"défaillance (% du volume de la section), {conditions}")
        print(frozen_table.to_string())
    print(f"\nTotal {time.perf_counter() - start:.1f} s")
