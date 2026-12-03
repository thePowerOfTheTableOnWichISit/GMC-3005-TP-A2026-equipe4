import json
import re
from pathlib import Path


class Ice:
    """
    Properties of ice, read from ice_property.json (one value each, at
    0 °C):

        chaleur_latente      : latent heat of fusion h_sf (kJ/kg in the file)
        densite              : density rho_g (kg/m^3)
        specific_heat        : specific heat cp_g (J/kg.K)
        thermal_conductivity : thermal conductivity k_g (W/m.K)

    Read them with the class methods, in SI units (latent_heat() in J/kg).
    The ice formed in the pipe stays at about 0 °C (see ThermalSimulation),
    so values at 0 °C are enough. The model only uses rho_g and h_sf
    (V_g = Q / (rho_g h_sf)); cp_g and k_g are only loaded (the sensible
    heat and the thermal resistance of the ice are neglected).
    """

    DATA_PATH = Path(__file__).parent / "ice_property.json"
    _props = None

    @classmethod
    def _load_data(cls):
        if cls._props is not None:
            return cls._props
        text = cls.DATA_PATH.read_text(encoding="utf-8")
        # Tolerate trailing commas, like water_property.json.
        text = re.sub(r",\s*([}\]])", r"\1", text)
        props = {name: float(value) for name, value in json.loads(text).items()}
        # chaleur_latente is in kJ/kg: about 334 for water.
        if not 100.0 < props["chaleur_latente"] < 1000.0:
            raise ValueError(
                f"chaleur_latente = {props['chaleur_latente']:g} in "
                f"{cls.DATA_PATH.name}: expected kJ/kg (about 333.7)")
        cls._props = props
        return props

    @classmethod
    def latent_heat(cls):
        """Latent heat of fusion h_sf (J/kg)."""
        return cls._load_data()["chaleur_latente"] * 1e3

    @classmethod
    def density(cls):
        """Density rho_g (kg/m^3)."""
        return cls._load_data()["densite"]

    @classmethod
    def specific_heat(cls):
        """Specific heat cp_g (J/kg.K)."""
        return cls._load_data()["specific_heat"]

    @classmethod
    def thermal_conductivity(cls):
        """Thermal conductivity k_g (W/m.K)."""
        return cls._load_data()["thermal_conductivity"]

    @classmethod
    def volumetric_latent_heat(cls):
        """rho_g h_sf (J/m^3): heat released when 1 m^3 of ice forms."""
        return cls.density() * cls.latent_heat()


if __name__ == "__main__":
    print("h_sf   =", Ice.latent_heat(), "J/kg")
    print("rho_g  =", Ice.density(), "kg/m^3")
    print("k_g    =", Ice.thermal_conductivity(), "W/m.K")
    print("cp_g   =", Ice.specific_heat(), "J/kg.K")
