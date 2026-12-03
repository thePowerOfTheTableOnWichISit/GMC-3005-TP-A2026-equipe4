from dataclasses import dataclass
import numpy as np
import pandas as pd
import utils


@dataclass
class Parametres:
    # Diesel (génératrice du réseau autonome)
    prix_diesel_par_L: float = 2.4636  # $/L
    kwh_par_litre: float = 9.93  # rendement du diesel (kWh/L)
    rendement_generatrice: float = 0.40

    # Chaudière au mazout actuelle
    prix_mazout_par_L: float = 2.3292  # $/L
    kwh_par_litre_mazout: float = 10.7  # rendement du mazout (kWh/L)
    rendement_chaudiere: float = 0.85

    # Panneaux solaires
    cout_installation_pv_par_kW: float = 3407.04  # $/kW
    duree_vie_pv_ans: float = 30.0
    taux_actualisation: float = 0.05788
    entretien_pv_fraction: float = 0.01

    # Eau à chauffer
    debit_kg_s: float = 10.99  # 950 m3/jour
    cp_J_kgK: float = 4200.0
    temp_eau_C: float = 1.82  # température cible
    temp_eau_plancher_C: float = 0.1  # température de source minimale

    # Thermopompe
    rendement_carnot: float = 0.40
    cop_max: float = 3.0
    temp_coupure_C: float = -25.0  # en dessous, on met COP = 1, faq l'élément résistif 

    def kWh_elec_par_litre(self):
        return self.kwh_par_litre * self.rendement_generatrice

    def cout_diesel_par_kWh(self):
        return self.prix_diesel_par_L / self.kWh_elec_par_litre()

    def cout_pv_par_kW_an(self):
        n, i = self.duree_vie_pv_ans, self.taux_actualisation
        annuite = i / (1 - (1 + i) ** -n)
        return self.cout_installation_pv_par_kW * (annuite + self.entretien_pv_fraction)

    def options_cop(self):
        return dict(T_in=self.temp_eau_C, eta=self.rendement_carnot,
                    cop_max=self.cop_max, T_coupure=self.temp_coupure_C)


TEMP_EAU_SOURCE_C = {
    "max": [-2, -2, -2, -3, -3, -3, -2, 4, 1, 0, -2, -3],
    "moy": [-1, -1, -1, -1, -1, 0, 4, 8, 6, 3, 2, -1],
    "min": [-1, -1, -1, -1, -1, 5, 10, 12, 11, 8, 5, 1],
}

def chaleur_mensuelle_kW(scenario, p):
    t_source = np.maximum(np.array(TEMP_EAU_SOURCE_C[scenario], dtype=float), p.temp_eau_plancher_C)
    return p.debit_kg_s * p.cp_J_kgK * np.maximum(p.temp_eau_C - t_source, 0.0) / 1000.0

def chaleur_horaire_kW(mois, scenario, p):
    return chaleur_mensuelle_kW(scenario, p)[np.asarray(mois) - 1]

def charger_horaire(nom_fichier="data/pvwatts_hourly.csv"):
    h = utils.lire_pvwatts(nom_fichier)
    return pd.DataFrame({
        "mois": h["Month"].astype(int),
        "T_ext": h["Ambient Temperature (C)"].astype(float),
        "pv_par_kW": h["AC System Output (W)"].astype(float) / 1000.0,
    })

def demande_electrique(T_ext, chaleur_kW, p):
    return chaleur_kW / utils.cop_thermopompe(T_ext, **p.options_cop())

def cout_mazout(chaleur_kW, p):
    litres = np.sum(chaleur_kW) / (p.kwh_par_litre_mazout * p.rendement_chaudiere)
    return litres, litres * p.prix_mazout_par_L

def tester_puissances_pv(pv_par_kW, demande_elec, puissances, p):
    puissances = np.asarray(puissances, dtype=float)
    diesel = np.maximum(0.0, demande_elec[None, :] - puissances[:, None] * pv_par_kW[None, :]).sum(axis=1)
    return pd.DataFrame({
        "puissance_pv_kW": puissances,
        "diesel_kWh": diesel,
        "cout_total": puissances * p.cout_pv_par_kW_an() + diesel * p.cout_diesel_par_kWh(),
    })

def meilleure_puissance(tableau):
    return tableau.loc[tableau["cout_total"].idxmin()]

def bilan_mensuel(donnees, demande_elec, puissance_pv_kW):
    diesel = np.maximum(0.0, demande_elec - puissance_pv_kW * donnees["pv_par_kW"].to_numpy())
    t = pd.DataFrame({"mois": donnees["mois"], "demande_kWh": demande_elec,
                      "diesel_kWh": diesel, "pv_utilise_kWh": demande_elec - diesel})
    b = t.groupby("mois")[["demande_kWh", "pv_utilise_kWh", "diesel_kWh"]].sum()
    b["part_diesel_pct"] = 100 * b["diesel_kWh"] / b["demande_kWh"]
    return b
