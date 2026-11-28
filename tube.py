import math

import numpy as np

from tube_section import TubeSection
from water import Water


class Tube:
    """
    A long insulated tube split into TubeSection objects.

    Layers, from the inside out: pipe wall -> insulation -> jacket.

    Parameters
    ----------
    total_length      : total length of the tube (m)
    section_length    : length of each section (m). If total_length is not a
                        multiple of it, the last section is shorter.
    k_pipe            : thermal conductivity of the pipe (W/m.K)
    pipe_thickness    : pipe wall thickness (m)
    pipe_diameter     : pipe inner diameter (m)
    k_iso             : thermal conductivity of the insulation (W/m.K)
    iso_thickness     : insulation thickness (m)
    k_jacket          : thermal conductivity of the jacket (W/m.K)
    jacket_thickness  : jacket thickness (m)
    water_temperature : optional initial water temperature (K) for every section
    """

    def __init__(self, total_length, section_length,
                 k_pipe, pipe_thickness, pipe_diameter,
                 k_iso, iso_thickness,
                 k_jacket, jacket_thickness,
                 water_temperature=None):
        self.total_length = float(total_length)
        self.section_length = float(section_length)
        self.k_pipe = float(k_pipe)
        self.pipe_thickness = float(pipe_thickness)
        self.pipe_diameter = float(pipe_diameter)
        self.k_iso = float(k_iso)
        self.iso_thickness = float(iso_thickness)
        self.k_jacket = float(k_jacket)
        self.jacket_thickness = float(jacket_thickness)

        if self.total_length <= 0 or self.section_length <= 0:
            raise ValueError("total_length and section_length must be > 0")

        self.sections = self._build_sections(water_temperature)

    # ----------------------------------------------------------------- radii
    @property
    def r_pipe_in(self):
        return self.pipe_diameter / 2.0

    @property
    def r_pipe_out(self):
        return self.r_pipe_in + self.pipe_thickness

    @property
    def r_iso_out(self):
        return self.r_pipe_out + self.iso_thickness

    @property
    def r_jacket_out(self):
        return self.r_iso_out + self.jacket_thickness

    # ----------------------------------------------------------- resistances
    @staticmethod
    def _r_cyl(r_in, r_out, k, L):
        """Conduction resistance of a cylindrical shell: ln(r_out/r_in)/(2 pi L k)."""
        return math.log(r_out / r_in) / (2.0 * math.pi * L * k)

    def r_tuyau(self, L):
        return self._r_cyl(self.r_pipe_in, self.r_pipe_out, self.k_pipe, L)

    def r_iso(self, L):
        return self._r_cyl(self.r_pipe_out, self.r_iso_out, self.k_iso, L)

    def r_jacket(self, L):
        return self._r_cyl(self.r_iso_out, self.r_jacket_out, self.k_jacket, L)

    # -------------------------------------------------------------- sections
    def _section_lengths(self):
        n_full = int(self.total_length // self.section_length)
        remainder = self.total_length - n_full * self.section_length
        lengths = [self.section_length] * n_full
        if remainder > 1e-9 * self.section_length:
            lengths.append(remainder)
        return lengths

    def _build_sections(self, water_temperature):
        sections = []
        for L in self._section_lengths():
            water = Water(water_temperature) if water_temperature is not None else None
            sections.append(TubeSection(
                r_tuyau=self.r_tuyau(L),
                r_iso=self.r_iso(L),
                r_jacket=self.r_jacket(L),
                L=L,
                water=water,
            ))
        return sections

    # ---------------------------------------------------------- temperatures
    def get_temperatures(self):
        """Water temperature (K) of every section, as a 1-D numpy array."""
        return np.fromiter((s.water.temperature for s in self.sections),
                           dtype=float, count=len(self.sections))

    def set_temperatures(self, temperatures):
        """Set the water temperature (K) of every section from a sequence."""
        if len(temperatures) != len(self.sections):
            raise ValueError(f"expected {len(self.sections)} temperatures, "
                             f"got {len(temperatures)}")
        for section, T in zip(self.sections, temperatures):
            if section.water is None:
                section.water = Water(T)
            else:
                section.water.temperature = T

    def __len__(self):
        return len(self.sections)

    def __getitem__(self, i):
        return self.sections[i]

    def __iter__(self):
        return iter(self.sections)

    def __repr__(self):
        return (f"Tube(total_length={self.total_length}, "
                f"section_length={self.section_length}, n_sections={len(self)})")


if __name__ == "__main__":
    tube = Tube(total_length=10.0, section_length=3.0,
                k_pipe=50.0, pipe_thickness=0.003, pipe_diameter=0.05,
                k_iso=0.04, iso_thickness=0.02,
                k_jacket=0.2, jacket_thickness=0.002,
                water_temperature=278.0)
    print(tube)
    for s in tube:
        print(s)
