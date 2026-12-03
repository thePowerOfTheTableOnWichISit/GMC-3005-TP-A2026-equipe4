import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

FREEZING_COLOR = "#ff0000"  # bright red for water below 0 °C

# Single-hue sequential ramp (light -> dark = low -> high temperature) for
# T >= 0 °C; anything below the colour scale's minimum (pinned to 0 °C when
# the water freezes) is drawn in FREEZING_COLOR, giving a hard transition.
TEMPERATURE_CMAP = LinearSegmentedColormap.from_list("water_temperature", [
    "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e",
]).with_extremes(under=FREEZING_COLOR)
CONTEXT_COLOR = "#6b6b6b"   # neutral gray for the air temperature
PROFILE_COLOR = "#1757ac"   # water profile at the freeze (from the ramp)
GRID_COLOR = "#e0e0e0"
INK_COLOR = "#1f1f1f"       # markers and text on the ice map

# Ice fraction phi: second sequential context, its own single-hue ramp
# (orange, light -> dark = no ice -> full of ice).
ICE_CMAP = LinearSegmentedColormap.from_list("ice_fraction", [
    "#fdeee4", "#fbcfb2", "#f8a77a", "#f47230", "#d0561b", "#a14112", "#72300d",
])
ICE_PROFILE_COLOR = "#d0561b"


def _block_mean(values, max_size, axis):
    """
    Average `values` along `axis` in consecutive blocks so that at most
    `max_size` blocks remain (the last block may be shorter).
    """
    n = values.shape[axis]
    block = max(1, -(-n // max_size))   # ceil(n / max_size)
    if block == 1:
        return values
    starts = np.arange(0, n, block)
    counts = np.diff(np.append(starts, n))
    sums = np.add.reduceat(values.astype(np.float64), starts, axis=axis)
    shape = [1] * values.ndim
    shape[axis] = len(counts)
    return sums / counts.reshape(shape)


def _section_starts(sim):
    """Distance from the inlet of the start of every section (m)."""
    return np.concatenate([[0.0], np.cumsum(sim.L)[:-1]])


def _freeze_name(sim):
    """Name of the freeze event: first ice (ice model) or first 0 °C."""
    return "first ice" if getattr(sim, "ice", False) else "first 0 °C"


def _style_profile(ax, legend_loc="upper left", legend_frame=False):
    ax.tick_params(labelleft=False)
    ax.grid(color=GRID_COLOR, lw=0.8)
    ax.set_axisbelow(True)
    legend = ax.legend(loc=legend_loc, fontsize="small", frameon=legend_frame)
    if legend_frame:   # opaque, over the lines it crosses
        legend.get_frame().set(facecolor="white", edgecolor="none",
                               alpha=1.0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def _mark_event(ax, x, y, text, color, x_range):
    """
    Cross at (x, y) on a map with its label, on the side of the cross with
    the most room (x_range: limits of the time axis, in date numbers).
    """
    ax.plot(x, y, ls="none", marker="x", ms=10, mew=2.5, color=color,
            clip_on=False, zorder=3)
    left = x > 0.5 * (x_range[0] + x_range[1])   # label to the left
    ax.annotate(text, (x, y), xytext=(-10 if left else 10, 10),
                textcoords="offset points", ha="right" if left else "left",
                va="bottom", color=color,
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=color,
                          lw=0.8))


def _plot_freeze_profile(ax, sim):
    """
    Water temperature along the pipe at the freeze (sim.freeze_temperatures),
    and at the start of that hour (row first_freeze_hour of
    sim.temperatures) if the freeze happens during the hour.
    """
    h, k = sim.first_freeze_hour, sim.first_freeze_step
    start = _section_starts(sim)
    if k > 0:
        ax.plot(sim.temperatures[h] - 273.15, start, color=CONTEXT_COLOR,
                lw=1.0, label=f"{sim.hour_labels[h][11:]} (start of the hour)")
    ax.plot(sim.freeze_temperatures - 273.15, start, color=PROFILE_COLOR,
            lw=1.5, label=f"{sim.first_freeze_label[11:]} ({_freeze_name(sim)})")
    ax.axvline(0.0, color=FREEZING_COLOR, lw=0.8, ls="--")
    T_frozen = sim.freeze_temperatures[sim.first_freeze_section] - 273.15
    ax.plot(T_frozen, sim.first_freeze_position, ls="none", marker="x",
            ms=10, mew=2.5, color=FREEZING_COLOR, zorder=3)
    ax.set_xlabel("Water temperature (°C)")
    ax.set_title(f"Along the pipe, {sim.first_freeze_label[:10]}", loc="left")
    _style_profile(ax)


def _plot_ice_profile(ax, sim):
    """
    Ice fraction phi along the pipe at the first blockage, or at the end of
    the simulation if no section is blocked.
    """
    start = _section_starts(sim)
    blocked = sim.first_blockage_hour is not None
    if blocked:
        phi = sim.blockage_ice_fractions
        label = f"{sim.first_blockage_label[11:]} (first blockage)"
        title = f"Ice, {sim.first_blockage_label[:10]}"
    else:
        phi = sim.ice_fractions[-1]
        label = "end of the simulation"
        title = "Ice at the end"
    ax.plot(phi * 100.0, start, color=ICE_PROFILE_COLOR, lw=1.5, label=label)
    ax.axvline(sim.blockage_fraction * 100.0, color=INK_COLOR, lw=0.8,
               ls="--", label=f"blockage (φ = {sim.blockage_fraction:.0%})")
    if blocked:
        ax.plot(phi[sim.first_blockage_section] * 100.0,
                sim.first_blockage_position, ls="none", marker="x", ms=10,
                mew=2.5, color=INK_COLOR, zorder=3)
    ax.set_xlim(0.0, 100.0)
    ax.set_xlabel("Ice fraction φ (%)")
    ax.set_title(title, loc="left")
    _style_profile(ax, legend_loc="lower right", legend_frame=True)


def plot_temperature_map(sim, save_path=None, max_times=2000, max_positions=1000):
    """
    2-D colour map of the water temperature along the pipe as a function of
    time, with the air temperature below on the same time axis. The map
    shows the water at the start of each hour. When the water freezes
    (first ice, or first 0 °C without ice model), the freeze is marked on
    the map and a panel on the right shows the water along the pipe at the
    freeze (and at the start of that hour): with run(exact_freeze=True)
    the stop happens during the last hour, after the last column of the
    map. With ice, a second map shows the ice fraction phi, with the first
    blockage marked, and a panel on the right phi along the pipe at the
    blockage (or at the end).

    sim           : a ThermalSimulation on which run() has been called
    save_path     : if given (e.g. "temperature_map.png"), save the figure
                    there instead of showing it
    max_times     : maximum number of time columns drawn
    max_positions : maximum number of position rows drawn
                    (the [hour, section] matrix is averaged in blocks down to
                    this size: drawing every cell would be ~10^8 pixels)
    """
    if sim.temperatures is None:
        raise RuntimeError("call run() before plot_temperature_map()")

    # Rows at the start of each hour simulated: fewer than the weather data
    # when the simulation stopped at the freeze. The rows of the steps of
    # dT that follow them (run(exact_freeze=True)) cover a few minutes,
    # too short to be seen on the map: see the profile panel.
    n_hours = sim.n_hour_rows
    times = np.array([label.replace(" ", "T")
                      for label in sim.hour_labels[:n_hours]],
                     dtype="datetime64[h]")
    t_start, t_end = times[0], times[-1] + np.timedelta64(1, "h")

    # [hour, section] (K) -> [position, time] (°C), reduced for drawing.
    water_c = _block_mean(sim.temperatures[:n_hours], max_times, axis=0)
    water_c = _block_mean(water_c, max_positions, axis=1).T - 273.15
    # Water at 0 °C stored in float32 (273.15 K -> 273.14999 K) reads
    # -6e-6 °C: it is at 0 °C, not below (e.g. in contact with ice).
    water_c[(water_c < 0.0) & (water_c > -1e-3)] = 0.0
    air_c = sim.air_temperatures[:n_hours] - 273.15
    x_range = (mdates.date2num(t_start), mdates.date2num(t_end))

    frozen = sim.first_freeze_time is not None
    ice_rows = getattr(sim, "ice_fractions", None)
    has_ice = ice_rows is not None and float(np.max(ice_rows)) > 0.0
    side = frozen or has_ice            # column of profiles on the right
    fig = plt.figure(figsize=(14 if side else 12, 10 if has_ice else 7),
                     layout="constrained")
    grid = fig.add_gridspec(3 if has_ice else 2, 3 if side else 2,
                            height_ratios=[3, 3, 1] if has_ice else [3, 1],
                            width_ratios=[1, 0.02, 0.3] if side else [1, 0.02])
    ax_map = fig.add_subplot(grid[0, 0])
    ax_cbar = fig.add_subplot(grid[0, 1])
    ax_air = fig.add_subplot(grid[-1, 0], sharex=ax_map)

    # ------------------------------------------- water temperature colour map
    # If any cell is below 0 °C, start the blue ramp exactly at 0 °C so every
    # sub-zero cell falls "under" the scale and is drawn in FREEZING_COLOR.
    freezing = water_c.min() < 0.0
    image = ax_map.imshow(
        water_c, cmap=TEMPERATURE_CMAP, aspect="auto", origin="lower",
        interpolation="nearest", vmin=0.0 if freezing else None,
        extent=(mdates.date2num(t_start), mdates.date2num(t_end),
                0.0, sim.tube.total_length),
    )
    ax_map.xaxis_date()
    ax_map.set_ylabel("Position along the pipe (m)\ninlet (0) → outlet")
    ax_map.set_title("Water temperature along the pipe", loc="left")
    ax_map.tick_params(labelbottom=False)
    # extend="min" adds a red triangle below the 0 °C tick on the colour bar.
    fig.colorbar(image, cax=ax_cbar, label="Water temperature (°C)",
                 extend="min" if freezing else "neither")

    # First ice / water at 0 °C (time and distance from the inlet).
    if frozen:
        y = sim.first_freeze_position
        _mark_event(ax_map, mdates.date2num(sim.first_freeze_time), y,
                    f"{_freeze_name(sim)}: {sim.first_freeze_label}, "
                    f"{y:.0f} m", FREEZING_COLOR, x_range)
        _plot_freeze_profile(fig.add_subplot(grid[0, 2], sharey=ax_map), sim)

    # ------------------------------------------------ ice fraction colour map
    if has_ice:
        ax_ice = fig.add_subplot(grid[1, 0], sharex=ax_map, sharey=ax_map)
        ice_c = _block_mean(ice_rows[:n_hours], max_times, axis=0)
        ice_c = _block_mean(ice_c, max_positions, axis=1).T * 100.0
        ice_image = ax_ice.imshow(
            ice_c, cmap=ICE_CMAP, aspect="auto", origin="lower",
            interpolation="nearest", vmin=0.0,
            extent=(mdates.date2num(t_start), mdates.date2num(t_end),
                    0.0, sim.tube.total_length),
        )
        ax_ice.set_ylabel("Position along the pipe (m)\ninlet (0) → outlet")
        ax_ice.set_title("Ice fraction of the cross-section, φ", loc="left")
        ax_ice.tick_params(labelbottom=False)
        ice_cbar = fig.colorbar(ice_image, cax=fig.add_subplot(grid[1, 1]),
                                label="Ice fraction φ (%)")
        blockage = sim.blockage_fraction * 100.0
        if blockage <= ice_image.get_clim()[1]:
            ice_cbar.ax.axhline(blockage, color=INK_COLOR, lw=1.0)
        if sim.first_blockage_time is not None:
            y = sim.first_blockage_position
            _mark_event(ax_ice, mdates.date2num(sim.first_blockage_time), y,
                        f"first blockage (φ ≥ {sim.blockage_fraction:.0%}): "
                        f"{sim.first_blockage_label}, {y:.0f} m",
                        INK_COLOR, x_range)
        for spine in ("top", "right"):
            ax_ice.spines[spine].set_visible(False)
        _plot_ice_profile(fig.add_subplot(grid[1, 2], sharey=ax_map), sim)

    # ---------------------------------------------------- air temperature
    ax_air.plot(times, air_c, color=CONTEXT_COLOR, lw=0.6)
    ax_air.set_xlim(t_start, t_end)
    ax_air.set_ylabel("Air (°C)")
    ax_air.set_title("Air temperature", loc="left")
    ax_air.grid(color=GRID_COLOR, lw=0.8)
    ax_air.set_axisbelow(True)
    for ax in (ax_map, ax_air):
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    if save_path:
        fig.savefig(save_path, dpi=150)
    else:
        plt.show()
    return fig
