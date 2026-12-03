"""Consommation annuelle d'énergie et de carburant de chaque solution.

- Chauffage à la pompe au mazout :
    Q = m * cp * (T_c - max(T_s, 0 °C)),     L_mazout = E / (PCI_mazout * eta_ch)
- Traçage thermique alimenté par la centrale diesel d'Hydro-Québec :
    Q = q' * L_tot les mois où T_s < T_c,     L_diesel = E / r_cent

Les puissances sont évaluées mois par mois (températures de TEMP_EAU_SOURCE_C)
puis multipliées par le nombre d'heures du mois.
"""

import numpy as np
import optimisation as opt

HEURES_MOIS = 24 * np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])

# Températures de l'eau
TEMP_EAU_CIBLE_C = 1.52   # T_c, température que l'eau doit atteindre
TEMP_EAU_MIN_C = 0.0  # T_s minimale de l'eau de source

# Traçage thermique (THERMOCABLE C13-240-COJ)
Q_LIN_TRACAGE_W_M = 20.0  # q' (W/m)
LONGUEUR_CONDUITE_M = 5300.0  # L_tot (m)
RENDEMENT_CENTRALE_KWH_L = 3.84  # r_cent, centrale de Puvirnituq (Hydro-Québec, R-4210-2022, p. 63)


def chauffage_pompe(scenario, p):
    """Énergie thermique (kWh/an) et litres de mazout pour chauffer l'eau à la pompe."""
    energie = np.sum(opt.chaleur_mensuelle_kW(scenario, p) * HEURES_MOIS)
    litres = energie / (p.kwh_par_litre_mazout * p.rendement_chaudiere)
    return energie, litres


def tracage(scenario, p):
    """Heures de marche, énergie électrique (kWh/an) et litres de diesel du traçage."""
    t_source = np.array(opt.TEMP_EAU_SOURCE_C[scenario], dtype=float)
    heures = HEURES_MOIS[t_source < p.temp_eau_C].sum()
    energie = Q_LIN_TRACAGE_W_M * LONGUEUR_CONDUITE_M / 1000.0 * heures
    litres = energie / RENDEMENT_CENTRALE_KWH_L
    return heures, energie, litres


def main():
    p = opt.Parametres(temp_eau_C=TEMP_EAU_CIBLE_C, temp_eau_plancher_C=TEMP_EAU_MIN_C)
    print(f"T_c = {p.temp_eau_C} °C, T_s minimale = {p.temp_eau_plancher_C} °C, "
          f"traçage = {Q_LIN_TRACAGE_W_M * LONGUEUR_CONDUITE_M / 1000:.1f} kW\n")
    print(f"{'':10}{'Chauffage à la pompe (mazout)':>32}{'Traçage thermique (diesel)':>42}")
    print(f"{'Scénario':10}{'Énergie (MWh/an)':>18}{'Mazout (L/an)':>14}"
          f"{'Marche (h/an)':>15}{'Énergie (MWh/an)':>18}{'Diesel (L/an)':>15}")
    for sc in ["min", "moy", "max"]:
        e_pompe, l_mazout = chauffage_pompe(sc, p)
        h_trac, e_trac, l_diesel = tracage(sc, p)
        print(f"{sc:10}{e_pompe / 1e3:>18.1f}{l_mazout:>14,.0f}"
              f"{h_trac:>15,.0f}{e_trac / 1e3:>18.1f}{l_diesel:>15,.0f}".replace(",", " "))


if __name__ == "__main__":
    main()
