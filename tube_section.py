from water import Water


class TubeSection:
    """
    A section of length L of a long tube.

    r_tuyau  : conduction thermal resistance of the pipe wall (K/W)
    r_iso    : conduction thermal resistance of the insulation (K/W)
    r_jacket : conduction thermal resistance of the jacket (K/W)
    L        : length of the section (m)

    The water inside the section is assumed to be at a uniform temperature.
    """

    def __init__(self, r_tuyau, r_iso, r_jacket, L, water=None):
        self.r_tuyau = float(r_tuyau)
        self.r_iso = float(r_iso)
        self.r_jacket = float(r_jacket)
        self.L = float(L)
        self._water = None
        if water is not None:
            self.water = water

    # ----------------------------------------------------------------- water
    @property
    def water(self):
        return self._water

    @water.setter
    def water(self, value):
        if not isinstance(value, Water):
            raise TypeError("water must be a Water instance")
        self._water = value

    def get_water(self):
        return self.water

    def set_water(self, water):
        self.water = water

    # ------------------------------------------------------------ resistance
    @property
    def r_total(self):
        """Pipe wall + insulation + jacket resistances in series."""
        return self.r_tuyau + self.r_iso + self.r_jacket

    def __repr__(self):
        return (f"TubeSection(r_tuyau={self.r_tuyau}, r_iso={self.r_iso}, "
                f"r_jacket={self.r_jacket}, L={self.L}, water={self._water!r})")


if __name__ == "__main__":
    section = TubeSection(r_tuyau=0.01, r_iso=0.5, r_jacket=0.02, L=1.0)
    section.set_water(Water(278.0))
    print(section)
    print("cp of water in section:", section.get_water().get_specific_heat())
