import time

import numpy as np

from draw_data import plot_temperature_map
from thermal_simulation import FREEZING_POINT
from thermal_simulation_linear import ThermalSimulationLinear
from weather_data import WeatherData

KELVIN = 273.15   # °C -> K


def random_switch_hour(hour_labels, rng):
    """
    Index in `hour_labels` ("YYYY-MM-DD HH:00", see
    ThermalSimulation.weather_hour_labels()) of 00:00 of a random day of a
    random month of the first year of the weather data. The month is drawn
    first (each month equally likely), then the day within that month.
    """
    first_year = hour_labels[0][:4]
    months = sorted({label[:7] for label in hour_labels
                     if label[:4] == first_year})
    month = months[rng.integers(len(months))]
    days = sorted({label[:10] for label in hour_labels if label[:7] == month})
    day = days[rng.integers(len(days))]
    # First hour of that day (00:00).
    return next(i for i, label in enumerate(hour_labels)
                if label.startswith(day))


def first_hour_after_first_year(hour_labels):
    """
    Index in `hour_labels` of the first hour of the second year of the
    weather data (00:00 on 1 January).
    """
    first_year = hour_labels[0][:4]
    for i, label in enumerate(hour_labels):
        if label[:4] != first_year:
            return i
    raise ValueError(f"the weather data has no hour after {first_year}")


def step_profile(n_hours, switch, before, after):
    """Array of n_hours values: `before` until hour `switch`, then `after`."""
    values = np.full(n_hours, float(before))
    values[switch:] = after
    return values


def _case_result(sim, switch, labels):
    """Result dict of a simulation that has run, see run_intake_drop_cases()."""
    return dict(
        switch_hour=switch,
        switch_label=labels[switch],
        frozen_before_switch=bool(
            switch > 0 and sim.temperatures[:switch].min() <= FREEZING_POINT),
        freeze_hour=sim.first_freeze_hour,
        freeze_label=sim.first_freeze_label,
        freeze_position=sim.first_freeze_position,
        hours_to_freeze=sim.hours_to_freeze(),
    )


def _run_switch_cases(n, sim_params, hourly_inputs, model, weather, seed,
                      verbose, exact_freeze):
    """
    Run n simulations, each with a switch hour drawn by
    random_switch_hour(). `hourly_inputs(switch, n_hours)` returns the
    simulation parameters that depend on the switch (e.g. T_intake); they
    replace the ones of sim_params. See run_intake_drop_cases() for the
    returned results.
    """
    if weather is None:
        weather = WeatherData()
    labels = model.weather_hour_labels(weather)
    rng = np.random.default_rng(seed)

    results = []
    for i in range(n):
        switch = random_switch_hour(labels, rng)
        params = dict(sim_params, **hourly_inputs(switch, len(labels)))

        start = time.perf_counter()
        sim = model(**params, weather=weather)
        sim.run(verbose=False, exact_freeze=exact_freeze)
        results.append(_case_result(sim, switch, labels))

        if verbose:
            r = results[-1]
            if r["freeze_hour"] is None:
                outcome = "never reaches 0 °C"
            else:
                outcome = (f"0 °C at {r['freeze_label']}, "
                           f"{r['freeze_position']:.1f} m from the inlet, "
                           f"after {r['hours_to_freeze']:g} h")
            print(f"[{i + 1}/{n}] switch {r['switch_label']}: {outcome} "
                  f"({time.perf_counter() - start:.1f} s)", flush=True)
    return results


def run_intake_drop_cases(n, sim_params, model=ThermalSimulationLinear,
                          T_before=10.0, T_after=0.1, weather=None, seed=None,
                          verbose=True, exact_freeze=False):
    """
    Run n simulations of the same pipe. In each one the intake water is at
    T_before (°C) until the switch, then at T_after (°C) for the rest of
    the simulation. The switch happens at 00:00 of a random day of a random
    month of the first year of the weather data (see random_switch_hour()),
    drawn independently for each simulation.

    n          : number of simulations
    sim_params : parameters of `model` (dict, e.g.
                 dict(total_length=5300.0, ...)); T_intake is set here and
                 the weather is given separately
    model      : simulation class, ThermalSimulationLinear (default) or
                 ThermalSimulation (much slower)
    T_before   : intake temperature before the switch (°C)
    T_after    : intake temperature after the switch (°C)
    weather    : optional WeatherData, loaded once from the default file if
                 omitted and shared by every simulation
    seed       : optional seed of the random switch dates, for repeatable
                 runs
    verbose    : print one line per simulation
    exact_freeze : False (default): the freeze is found at the start of an
                 hour (whole hours) and the whole weather data is simulated.
                 True: exact time of the freeze (to one step dT), and each
                 simulation stops at the freeze, which is also much faster
                 (see ThermalSimulation.run()).

    Returns one dict per simulation:
        switch_hour     : index of the hour of the switch
        switch_label    : "YYYY-MM-DD HH:00" of the switch
        frozen_before_switch : True if the water of a section was already
                          at or below 0 °C before the switch (the delay
                          below then does not measure the effect of the
                          switch alone)
        freeze_hour     : index of the first hour, from the switch on, with
                          water <= 0 °C in a section (with exact_freeze:
                          the hour during which it happens) (None if never)
        freeze_label    : "YYYY-MM-DD HH:00" of that hour, or with
                          exact_freeze the time of the freeze,
                          "YYYY-MM-DD HH:MM:SS" (None if never)
        freeze_position : distance from the inlet of the first section at
                          or below 0 °C (m) (None if never)
        hours_to_freeze : time from the switch to the freeze (h): whole
                          hours, or exact to one step dT with exact_freeze
                          (None if never)

    The simulations are not kept: one [hour, section] temperature matrix
    takes a few hundred MB.
    """
    def hourly_inputs(switch, n_hours):
        return dict(T_intake=step_profile(n_hours, switch, T_before + KELVIN,
                                          T_after + KELVIN))

    return _run_switch_cases(n, sim_params, hourly_inputs, model, weather,
                             seed, verbose, exact_freeze)


def run_heating_cut_cases(n, sim_params, model=ThermalSimulationLinear,
                          heating_before=7.0, heating_after=0.0,
                          T_intake=0.1, weather=None, seed=None,
                          verbose=True, exact_freeze=False):
    """
    Same as run_intake_drop_cases(), but the heating switches instead of
    the intake temperature: the heating element gives heating_before (W/m)
    until the switch, then heating_after (W/m) for the rest of the
    simulation, while the intake water stays at T_intake (°C). The switch
    happens at 00:00 of a random day of a random month of the first year
    of the weather data, drawn independently for each simulation.

    sim_params : parameters of `model` (dict); T_intake and heating are set
                 here and the weather is given separately

    The other parameters and the returned results are those of
    run_intake_drop_cases().
    """
    def hourly_inputs(switch, n_hours):
        return dict(T_intake=T_intake + KELVIN,
                    heating=step_profile(n_hours, switch, heating_before,
                                         heating_after))

    return _run_switch_cases(n, sim_params, hourly_inputs, model, weather,
                             seed, verbose, exact_freeze)


def run_cold_intake_drop(sim_params, model=ThermalSimulationLinear,
                         T_air=-45.0, wind_speed=72.0, T_before=10.0,
                         T_after=0.1, weather=None, verbose=True,
                         exact_freeze=True):
    """
    One simulation with the air at T_air (°C) and the wind at wind_speed
    (km/h) at every hour. The intake water is at T_before (°C) during the
    first year of the weather data, then at T_after (°C) from 00:00 on
    1 January of the next year until the end of the simulation.

    sim_params : parameters of `model` (dict); T_intake is set here and the
                 weather is given separately
    model      : simulation class, ThermalSimulationLinear (default) or
                 ThermalSimulation (much slower)
    weather    : optional WeatherData (for its calendar of hours), loaded
                 from the default file if omitted; it is not modified
    verbose    : print the progress of the simulation
    exact_freeze : exact time of the freeze and stop there, see
                 run_intake_drop_cases()

    Returns the result dict of run_intake_drop_cases() for this simulation.
    """
    if weather is None:
        weather = WeatherData()
    cold = weather.with_values(**{"Temp": T_air, "Wind Spd": wind_speed})
    labels = model.weather_hour_labels(cold)
    switch = first_hour_after_first_year(labels)
    T_intake = step_profile(len(labels), switch, T_before + KELVIN,
                            T_after + KELVIN)

    sim = model(**dict(sim_params, T_intake=T_intake), weather=cold)
    sim.run(verbose=verbose, exact_freeze=exact_freeze)
    plot_temperature_map(sim)
    return _case_result(sim, switch, labels)


def min_intake_without_freeze(sim_params, model=ThermalSimulationLinear,
                              T_air=-45.0, wind_speed=72.0, months=6,
                              T_low=0.0, T_high=10.0, tolerance=1e-3,
                              weather=None, verbose=True):
    """
    Lowest constant intake temperature (°C) for which the water never
    reaches 0 °C during `months` months with the air at T_air (°C) and the
    wind at wind_speed (km/h) at every hour (the calendar of the first
    `months` months of the weather data is used).

    Found by bisection on the intake temperature: a warmer intake gives
    warmer water everywhere along the pipe, so the water freezes below some
    intake temperature and never above it. Each trial is a full simulation
    run with exact_freeze=True: a trial that freezes stops at the freeze,
    a trial that does not freeze runs over the whole period.

    sim_params : parameters of `model` (dict, e.g. buried or above ground);
                 T_intake is set here and the weather is given separately
    model      : simulation class, ThermalSimulationLinear (default) or
                 ThermalSimulation (much slower)
    T_low      : starting lower bound (°C); the water must freeze with it
    T_high     : starting upper bound (°C); raised until the water does not
                 freeze
    tolerance  : width of the final bracket (°C)
    weather    : optional WeatherData (for its calendar of hours), loaded
                 from the default file if omitted; it is not modified
    verbose    : print every trial

    Returns a dict:
        T_intake_min      : lowest intake temperature tried without any
                            freeze (°C): the answer, at most `tolerance`
                            above the exact limit
        T_intake_freezing : highest intake temperature tried with a freeze
                            (°C)
        min_water_temperature : lowest water temperature recorded with
                            T_intake_min (°C), and min_position, its
                            distance from the inlet (m)
        trials            : list of (intake temperature (°C), froze), in
                            the order tried
    """
    if weather is None:
        weather = WeatherData()
    conditions = weather.first_months(months).with_values(
        **{"Temp": T_air, "Wind Spd": wind_speed})
    trials = []

    def trial(T_intake):
        """Simulate with a constant intake (°C): (froze, simulation)."""
        start = time.perf_counter()
        sim = model(**dict(sim_params, T_intake=T_intake + KELVIN),
                    weather=conditions)
        sim.run(verbose=False, exact_freeze=True)
        froze = sim.first_freeze_hour is not None
        trials.append((T_intake, froze))
        if verbose:
            outcome = (f"0 °C at {sim.first_freeze_label}, "
                       f"{sim.first_freeze_position:.1f} m from the inlet"
                       if froze else f"no freeze in {months} months")
            print(f"intake {T_intake:9.5f} °C: {outcome} "
                  f"({time.perf_counter() - start:.1f} s)", flush=True)
        return froze, sim

    if not trial(T_low)[0]:
        raise ValueError(f"no freeze with an intake at T_low = {T_low} °C: "
                         f"give a lower T_low")
    froze, sim_high = trial(T_high)
    while froze:   # widen the bracket upwards
        T_low, T_high = T_high, T_high + 2.0 * (T_high - T_low)
        if T_high > 100.0:
            raise ValueError("the water freezes even with an intake at "
                             "100 °C")
        froze, sim_high = trial(T_high)

    while T_high - T_low > tolerance:
        T_mid = 0.5 * (T_low + T_high)
        froze, sim = trial(T_mid)
        if froze:
            T_low = T_mid
        else:
            T_high, sim_high = T_mid, sim

    coldest = np.unravel_index(np.argmin(sim_high.temperatures),
                               sim_high.temperatures.shape)
    return dict(
        T_intake_min=T_high,
        T_intake_freezing=T_low,
        min_water_temperature=float(sim_high.temperatures[coldest]) - KELVIN,
        min_position=float(sim_high.L[:coldest[1]].sum()),
        trials=trials,
    )


def print_summary(results):
    """Number of simulations reaching 0 °C and min/mean/max delay."""
    delays = [r["hours_to_freeze"] for r in results
              if r["hours_to_freeze"] is not None]
    print(f"{len(delays)}/{len(results)} simulation(s) reach 0 °C after "
          f"the switch")
    if delays:
        print(f"Hours from the switch to the first 0 °C: min {min(delays):g}, "
              f"mean {np.mean(delays):g}, max {max(delays):g}")


if __name__ == "__main__":
    # Example values: replace with the ones from the TP.
    params = dict(
        total_length=5300.0, section_length=1.5,
        k_pipe=0.4, pipe_thickness=0.0088, pipe_diameter=0.15,
        k_iso=0.022, iso_thickness=0.05,
        k_jacket=15.1, jacket_thickness=0.00079,   # 22 ga stainless
        burial_depth=1, k_soil=2.56, convection_length=10.0,
        emissivity=0.22,
        flow_rate=950.0,
        heating=None,   # W/m (intake drop cases only)
        above_ground=True,
    )
    weather = WeatherData()   # loaded once for both studies

    # print("Intake 10 °C -> 0.1 °C, no heating")
    # print_summary(run_intake_drop_cases(5, params, weather=weather))

    # print("Heating 7 W/m -> 0 W/m, intake at 0.1 °C")
    # print_summary(run_heating_cut_cases(5, params, weather=weather))

    # print("Air at -45 °C, intake 10 °C -> 0.1 °C after the first year")
    # print(run_cold_intake_drop(params, weather=weather, exact_freeze=True))

    print("Lowest intake without freeze, 6 months at -45 °C and 72 km/h")
    limit = min_intake_without_freeze(params, weather=weather)
    print(f"T_intake_min = {limit['T_intake_min']:.4f} °C "
          f"(freezes at {limit['T_intake_freezing']:.4f} °C), coldest water "
          f"{limit['min_water_temperature']:.4f} °C at "
          f"{limit['min_position']:.1f} m")
