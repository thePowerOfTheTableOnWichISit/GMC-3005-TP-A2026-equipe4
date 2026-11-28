import json
import re
from bisect import bisect_right
from pathlib import Path

import numpy as np


class Air:
    """
    Air at atmospheric pressure at a given temperature (K), with thermal
    properties read from air_property.json and linearly interpolated between
    data points.

    Outside the tabulated range, values are linearly extrapolated from the
    two nearest data points.
    """

    DATA_PATH = Path(__file__).parent / "air_property.json"
    _temps = None   # sorted list of tabulated temperatures (K)
    _props = None   # property name -> list of values aligned with _temps

    def __init__(self, temperature):
        self._load_data()
        self.temperature = temperature

    # ------------------------------------------------------------------ data
    @classmethod
    def _load_data(cls):
        if cls._temps is not None:
            return
        text = cls.DATA_PATH.read_text(encoding="utf-8")
        # Tolerate trailing commas (not valid JSON, but easy to leave in).
        text = re.sub(r",\s*([}\]])", r"\1", text)
        raw = json.loads(text)

        rows = sorted((float(t), props) for t, props in raw.items())
        if len(rows) < 2:
            raise ValueError("air_property.json needs at least 2 data points")
        cls._temps = [t for t, _ in rows]
        names = rows[0][1].keys()
        cls._props = {name: [float(p[name]) for _, p in rows] for name in names}
        cls._np_temps = np.array(cls._temps)
        cls._np_props = {name: np.array(v) for name, v in cls._props.items()}

    @classmethod
    def interp_array(cls, name, temperatures):
        """
        Vectorised property lookup: value of the tabulated property `name`
        (e.g. "prandtl", "viscosity_kinematic", "thermal_conductivity") at
        every temperature (K) of `temperatures`. Same interpolation /
        extrapolation rule as the per-object getters.
        """
        cls._load_data()
        temps, values = cls._np_temps, cls._np_props[name]
        T = np.asarray(temperatures, dtype=float)
        i = np.clip(np.searchsorted(temps, T, side="right") - 1, 0, len(temps) - 2)
        T0, T1 = temps[i], temps[i + 1]
        v0, v1 = values[i], values[i + 1]
        return v0 + (v1 - v0) * (T - T0) / (T1 - T0)

    @classmethod
    def interp_arrays(cls, names, temperatures):
        """
        Several properties at once: tuple with interp_array(name, T) for
        each name of `names`. The table segment of each temperature is
        found only once, which is faster than separate interp_array calls.
        """
        cls._load_data()
        temps = cls._np_temps
        T = np.asarray(temperatures, dtype=float)
        i = np.clip(np.searchsorted(temps, T, side="right") - 1, 0, len(temps) - 2)
        T0, T1 = temps[i], temps[i + 1]
        result = []
        for name in names:
            values = cls._np_props[name]
            v0, v1 = values[i], values[i + 1]
            result.append(v0 + (v1 - v0) * (T - T0) / (T1 - T0))
        return tuple(result)

    def _interp(self, name):
        temps, values = self._temps, self._props[name]
        T = self._temperature
        # Index of the segment [i, i+1] to use, clamped so that values
        # outside the table are extrapolated from the end segments.
        i = bisect_right(temps, T) - 1
        i = min(max(i, 0), len(temps) - 2)
        T0, T1 = temps[i], temps[i + 1]
        v0, v1 = values[i], values[i + 1]
        return v0 + (v1 - v0) * (T - T0) / (T1 - T0)

    # ----------------------------------------------------------- temperature
    @property
    def temperature(self):
        """Temperature in K."""
        return self._temperature

    @temperature.setter
    def temperature(self, value):
        self._temperature = float(value)

    def get_temperature(self):
        return self.temperature

    def set_temperature(self, value):
        self.temperature = value

    # ------------------------------------------------------------ properties
    def get_density(self):
        """Density rho (kg/m^3)."""
        return self._interp("density")

    def get_volume_specific(self):
        """Specific volume v = 1/rho (m^3/kg)."""
        return 1.0 / self.get_density()

    def get_viscosity_dynamic(self):
        """Dynamic viscosity mu (Pa*s = N*s/m^2)."""
        return self._interp("viscosity_dynamic")

    def get_viscosity_kinematic(self):
        """Kinematic viscosity nu (m^2/s)."""
        return self._interp("viscosity_kinematic")

    def get_specific_heat(self):
        """Specific heat cp (J/kg*K)."""
        return self._interp("specific_heat")

    def get_thermal_conductivity(self):
        """Thermal conductivity k (W/m*K)."""
        return self._interp("thermal_conductivity")

    def get_thermal_diffusivity(self):
        """Thermal diffusivity alpha (m^2/s)."""
        return self._interp("thermal_diffusivity")

    def get_prandtl(self):
        """Prandtl number Pr."""
        return self._interp("prandtl")

    def __repr__(self):
        return f"Air(T={self._temperature:.2f} K)"


if __name__ == "__main__":
    a = Air(263.15)
    print(a)
    print("rho   =", a.get_density())
    print("cp    =", a.get_specific_heat())
    print("k     =", a.get_thermal_conductivity())
    print("mu    =", a.get_viscosity_dynamic())
    print("nu    =", a.get_viscosity_kinematic())
    print("alpha =", a.get_thermal_diffusivity())
    print("Pr    =", a.get_prandtl())
