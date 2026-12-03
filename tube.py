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
    total_length      : total length of the tube (m). If it is not a multiple
                        of section_length, length is added at the outlet up
                        to the next multiple, so that all the sections have
                        the same length (e.g. 5300 m in sections of 1.5 m:
                        3534 sections, 5301 m). self.total_length is that
                        length, self.added_length the length added.
    section_length    : length of each section (m)
    k_pipe            : thermal conductivity of the pipe (W/m.K)
    pipe_thickness    : pipe wall thickness (m)
    pipe_diameter     : pipe inner diameter (m)
    k_iso             : thermal conductivity of the insulation (W/m.K): one
                        value for every section, or one value per section
                        (array of section_count() values, from the inlet),
                        e.g. to damage the insulation on a few sections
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
        if float(total_length) <= 0 or float(section_length) <= 0:
            raise ValueError("total_length and section_length must be > 0")
        self.section_length = float(section_length)
        # Rounded up to a whole number of sections (see section_lengths()).
        self.total_length = self.rounded_length(total_length, section_length)
        self.added_length = self.total_length - float(total_length)
        self.k_pipe = float(k_pipe)
        self.pipe_thickness = float(pipe_thickness)
        self.pipe_diameter = float(pipe_diameter)
        self.iso_thickness = float(iso_thickness)
        self.k_jacket = float(k_jacket)
        self.jacket_thickness = float(jacket_thickness)

        # Insulation conductivity of every section (W/m.K).
        self.k_iso = self._per_section(
            k_iso, self.section_count(self.total_length, self.section_length),
            "k_iso")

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

    def r_iso(self, L, k_iso):
        """Insulation of a section of length L and conductivity k_iso."""
        return self._r_cyl(self.r_pipe_out, self.r_iso_out, k_iso, L)

    def r_jacket(self, L):
        return self._r_cyl(self.r_iso_out, self.r_jacket_out, self.k_jacket, L)

    # -------------------------------------------------------------- sections
    @classmethod
    def section_lengths(cls, total_length, section_length):
        """
        Length (m) of every section of a tube of total_length split into
        sections of section_length, from the inlet: all equal to
        section_length, the tube being lengthened at the outlet up to a
        whole number of sections if needed (see rounded_length()).
        """
        n_sections = cls.section_count(total_length, section_length)
        return np.full(n_sections, float(section_length))

    @staticmethod
    def section_count(total_length, section_length):
        """
        Number of sections, i.e. the length of a per-section k_iso:
        total_length / section_length rounded up (a remainder below 1e-9 of
        a section, from rounding, does not add a section).
        """
        ratio = float(total_length) / float(section_length)
        return max(1, math.ceil(ratio - 1e-9))

    @classmethod
    def rounded_length(cls, total_length, section_length):
        """
        Length of the tube (m): total_length rounded up to a whole number
        of sections of section_length, e.g. 5300 m -> 5301 m in sections
        of 1.5 m.
        """
        return cls.section_count(total_length, section_length) * float(
            section_length)

    @staticmethod
    def _per_section(values, n_sections, name):
        """
        Value of every section, as an array of n_sections values > 0, from
        one value or from an array of one value per section. `name` is the
        parameter name, for the error messages.
        """
        values = np.array(values, dtype=float)   # copy
        if values.ndim == 0:
            values = np.full(n_sections, float(values))
        elif values.shape != (n_sections,):
            raise ValueError(
                f"{name} must be one value or one value per section "
                f"({n_sections} values, see section_count()), got an array "
                f"of shape {values.shape}")
        if not np.all(np.isfinite(values)) or np.any(values <= 0.0):
            raise ValueError(f"{name} must be finite and > 0")
        return values

    def _build_sections(self, water_temperature):
        sections = []
        lengths = self.section_lengths(self.total_length, self.section_length)
        for L, k_iso in zip(lengths, self.k_iso):
            water = Water(water_temperature) if water_temperature is not None else None
            sections.append(TubeSection(
                r_tuyau=self.r_tuyau(L),
                r_iso=self.r_iso(L, k_iso),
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
