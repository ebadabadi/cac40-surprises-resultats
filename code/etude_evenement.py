# -*- coding: utf-8 -*-
"""
Cas 18 - Résultats financiers supérieurs aux attentes (CAC 40)
Étude d'événement : réaction du cours aux "bonnes surprises" de résultats.

Étapes :
  1. Chargement des cours quotidiens Euronext (actions + indice CAC 40)
  2. Calcul des rendements quotidiens et construction du fichier de données propre
  3. Pour chaque publication : fenêtre d'estimation (120 jours de bourse) et fenêtre d'événement
  4. Méthode du cours : RA = R_action - R_CAC40, CAR[J-1;J+1], test Z = CAR / (sqrt(3) * sigma)
  5. Compléments : modèle de marché (alpha, bêta), autres fenêtres, test t de Student,
     test de Wilcoxon, régression surprise -> CAR, contrôle de la guidance, volumes anormaux
  6. Graphiques

Usage : python etude_evenement.py   (depuis le dossier livrables/)
"""
import os
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ICI = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.dirname(ICI)
DOSSIER_BRUT = os.path.join(RACINE, "donnees", "brut_euronext")
DOSSIER_DONNEES = os.path.join(RACINE, "donnees")
DOSSIER_GRAPH = os.path.join(RACINE, "graphiques")

N_ESTIMATION = 120          # jours de bourse de "bruit" avant l'événement (consigne du cours)
FENETRE_PROF = (-1, 1)      # fenêtre [J-1 ; J+1]
TRAJ = (-10, 10)            # trajectoire du CAR moyen pour le graphique
SEUIL = 0.05

# ---------------------------------------------------------------- 1. Chargement
def lire_euronext(fichier):
    """Lit un export CSV 'Historical Data' d'Euronext (séparateur ;, 3 lignes d'en-tête)."""
    d = pd.read_csv(fichier, sep=";", skiprows=3, index_col=False)
    d["Date"] = pd.to_datetime(d["Date"], format="%d/%m/%Y")
    d = d.sort_values("Date").drop_duplicates("Date").set_index("Date")
    return d[["Close", "Number of Shares"]].rename(columns={"Close": "cloture", "Number of Shares": "volume"})

evts = pd.read_csv(os.path.join(DOSSIER_DONNEES, "evenements_surprises.csv"), sep=";")
cac = lire_euronext(os.path.join(DOSSIER_BRUT, "CAC40.csv"))
cac["rendement"] = cac["cloture"].pct_change()

lignes = []
prix = {}
for code in sorted(evts["code"].unique()):
    d = lire_euronext(os.path.join(DOSSIER_BRUT, f"{code}.csv"))
    # alignement sur le calendrier de l'indice (jours de bourse communs)
    d = d.reindex(cac.index)
    manquants = int(d["cloture"].isna().sum())
    d["cloture"] = d["cloture"].ffill()          # aucun manquant attendu ; sécurité
    d["rendement"] = d["cloture"].pct_change()
    d["rendement_cac40"] = cac["rendement"]
    d["cloture_cac40"] = cac["cloture"]
    d["rendement_anormal_simple"] = d["rendement"] - d["rendement_cac40"]
    prix[code] = d
    t = d.reset_index()
    t.insert(1, "societe", code)
    lignes.append(t)
    if manquants:
        print(f"  {code}: {manquants} cours manquants comblés par report")

base = pd.concat(lignes, ignore_index=True)
base = base.dropna(subset=["rendement"])
base.to_csv(os.path.join(DOSSIER_DONNEES, "cours_quotidiens_actions_cac40.csv"), sep=";", index=False,
            float_format="%.6f", date_format="%Y-%m-%d")

# ---------------------------------------------------------------- 2. Calculs par événement
res, trajs_simple, trajs_mm = [], [], []
for _, e in evts.iterrows():
    d = prix[e["code"]].dropna(subset=["rendement"])
    j0 = pd.Timestamp(e["J0"])
    if j0 not in d.index:
        raise ValueError(f"J0 {j0.date()} absent pour {e['code']}")
    t0 = d.index.get_loc(j0)
    tau = np.arange(len(d)) - t0
    d = d.assign(tau=tau)

    # fenêtre d'estimation : les 120 jours de bourse qui précèdent la fenêtre d'événement [J-121 ; J-2]
    est = d[(d["tau"] >= FENETRE_PROF[0] - N_ESTIMATION) & (d["tau"] < FENETRE_PROF[0])]
    assert len(est) == N_ESTIMATION, (e["code"], len(est))

    # (a) méthode du cours : rendement ajusté du marché (bêta = 1)
    bruit = est["rendement_anormal_simple"]
    sigma = bruit.std(ddof=1)

    # (b) complément : modèle de marché R_i = alpha + beta * R_m + e
    X = sm.add_constant(est["rendement_cac40"])
    mm = sm.OLS(est["rendement"], X).fit()
    alpha, beta = mm.params["const"], mm.params["rendement_cac40"]
    sigma_mm = np.sqrt(mm.scale)
    d["ra_mm"] = d["rendement"] - (alpha + beta * d["rendement_cac40"])

    def car(col, a, b):
        w = d[(d["tau"] >= a) & (d["tau"] <= b)]
        return w[col].sum(), len(w)

    car_prof, L = car("rendement_anormal_simple", *FENETRE_PROF)
    z = car_prof / (np.sqrt(L) * sigma)
    car_mm, _ = car("ra_mm", *FENETRE_PROF)
    z_mm = car_mm / (np.sqrt(L) * sigma_mm)

    ra = d.set_index("tau")["rendement_anormal_simple"]
    vol_moy = est["volume"].mean()
    r = dict(
        id=e["id"], societe=e["societe"], periode=e["periode"], J0=j0.date(),
        surprise_pct=e["surprise_pct"], guidance=e["guidance"],
        RA_Jm1=ra.get(-1), RA_J0=ra.get(0), RA_Jp1=ra.get(1),
        CAR_m1_p1=car_prof, sigma_bruit=sigma, Z=z,
        p_value_bilaterale=2 * (1 - stats.norm.cdf(abs(z))),
        significatif_5pct=abs(z) > 1.96,
        CAR_0_0=car("rendement_anormal_simple", 0, 0)[0],
        CAR_m1_p5=car("rendement_anormal_simple", -1, 5)[0],
        CAR_p2_p10=car("rendement_anormal_simple", 2, 10)[0],
        CAR_m10_m2=car("rendement_anormal_simple", -10, -2)[0],
        beta_mm=beta, alpha_mm=alpha, CAR_mm_m1_p1=car_mm, Z_mm=z_mm,
        volume_J0_sur_moyenne=d.loc[d["tau"] == 0, "volume"].iloc[0] / vol_moy,
    )
    res.append(r)
    w = d[(d["tau"] >= TRAJ[0]) & (d["tau"] <= TRAJ[1])].set_index("tau")
    trajs_simple.append(w["rendement_anormal_simple"].rename(e["id"]))
    trajs_mm.append(w["ra_mm"].rename(e["id"]))

R = pd.DataFrame(res)
R.to_csv(os.path.join(DOSSIER_DONNEES, "resultats_par_evenement.csv"), sep=";", index=False, float_format="%.6f")
AR = pd.concat(trajs_simple, axis=1)          # RA (lignes = tau, colonnes = événements)
ARmm = pd.concat(trajs_mm, axis=1)
AR.to_csv(os.path.join(DOSSIER_DONNEES, "rendements_anormaux_J-10_J+10.csv"), sep=";", float_format="%.6f")

# ---------------------------------------------------------------- 3. Statistiques agrégées
N = len(R)
lignes_txt = []
def p(*a):
    s = " ".join(str(x) for x in a); print(s); lignes_txt.append(s)

p(f"Nombre d'événements : {N}")
p("\n=== Test Z du cours (par événement), fenêtre [J-1;J+1] ===")
p(R[["societe", "periode", "J0", "surprise_pct", "CAR_m1_p1", "sigma_bruit", "Z", "significatif_5pct"]]
  .to_string(index=False, float_format=lambda x: f"{x:.4f}"))
p(f"Événements significatifs à 5 % : {int(R['significatif_5pct'].sum())}/{N}"
  f" (dont positifs : {int(((R['Z'] > 1.96)).sum())})")

p("\n=== Statistiques descriptives des RA et CAR (en %) ===")
desc = (R[["RA_Jm1", "RA_J0", "RA_Jp1", "CAR_m1_p1", "CAR_mm_m1_p1", "CAR_m1_p5", "CAR_p2_p10", "CAR_m10_m2"]] * 100).describe().T
desc["mediane"] = (R[desc.index] * 100).median()
desc["part_positifs"] = (R[desc.index] > 0).mean()
p(desc[["count", "mean", "mediane", "std", "min", "max", "part_positifs"]].round(3).to_string())

p("\n=== Tests sur le CAR moyen (coupe transversale) ===")
tests = []
for col, lib in [("CAR_0_0", "[J0]"), ("CAR_m1_p1", "[J-1;J+1] (cours)"), ("CAR_mm_m1_p1", "[J-1;J+1] modèle de marché"),
                 ("CAR_m1_p5", "[J-1;J+5]"), ("CAR_p2_p10", "[J+2;J+10] (dérive post-annonce)"),
                 ("CAR_m10_m2", "[J-10;J-2] (fuite avant annonce)")]:
    x = R[col]
    t, pv = stats.ttest_1samp(x, 0)
    w = stats.wilcoxon(x)
    se = x.std(ddof=1) / np.sqrt(N)
    ic = stats.t.ppf(0.975, N - 1) * se
    # Z agrégé dans l'esprit du cours : somme des Z individuels / sqrt(N)
    tests.append(dict(fenetre=lib, CAR_moyen_pct=x.mean() * 100, IC95_bas=(x.mean() - ic) * 100,
                      IC95_haut=(x.mean() + ic) * 100, t_student=t, p_bilaterale=pv,
                      p_unilaterale_hausse=pv / 2 if t > 0 else 1 - pv / 2, p_wilcoxon=w.pvalue))
T = pd.DataFrame(tests)
# robustesse : sans l'événement le plus extrême (Kering), pour vérifier qu'un seul cas ne fait pas le résultat
x = R.loc[R["CAR_m1_p1"] != R["CAR_m1_p1"].max(), "CAR_m1_p1"]
t_rob, p_rob = stats.ttest_1samp(x, 0)
p(f"Robustesse - sans le CAR le plus élevé : CAR moyen = {x.mean()*100:.3f} %, t = {t_rob:.3f}, "
  f"p unilatérale = {p_rob/2 if t_rob > 0 else 1-p_rob/2:.4f}")
p(T.round(4).to_string(index=False))
z_agrege = R["Z"].sum() / np.sqrt(N)
p(f"\nZ agrégé (somme des Z / racine(N)) sur [J-1;J+1] : {z_agrege:.3f}  "
  f"-> p bilatérale = {2*(1-stats.norm.cdf(abs(z_agrege))):.4f}")
T.to_csv(os.path.join(DOSSIER_DONNEES, "tests_car_moyen.csv"), sep=";", index=False, float_format="%.6f")

p("\n=== Régression CAR[J-1;J+1] = a + b x surprise(%) ===")
reg = sm.OLS(R["CAR_m1_p1"] * 100, sm.add_constant(R["surprise_pct"])).fit()
p(reg.summary().as_text())
p(f"Corrélation de Pearson : r = {stats.pearsonr(R['surprise_pct'], R['CAR_m1_p1'])[0]:.3f} "
  f"(p = {stats.pearsonr(R['surprise_pct'], R['CAR_m1_p1'])[1]:.3f}) ; "
  f"Spearman : rho = {stats.spearmanr(R['surprise_pct'], R['CAR_m1_p1'])[0]:.3f} "
  f"(p = {stats.spearmanr(R['surprise_pct'], R['CAR_m1_p1'])[1]:.3f})")

p("\n=== Contrôle du biais de guidance : CAR = a + b x surprise + c x (guidance relevée) ===")
R["guidance_relevee"] = (R["guidance"] == "relevée").astype(int)
reg2 = sm.OLS(R["CAR_m1_p1"] * 100, sm.add_constant(R[["surprise_pct", "guidance_relevee"]])).fit()
p(reg2.summary().as_text())
p(R.groupby("guidance")["CAR_m1_p1"].agg(["count", "mean", "median"]).mul([1, 100, 100]).round(3).to_string())

p("\n=== Volumes : volume J0 / volume moyen des 120 jours ===")
p(R["volume_J0_sur_moyenne"].describe().round(2).to_string())
tv, pv_v = stats.ttest_1samp(np.log(R["volume_J0_sur_moyenne"]), 0)
p(f"Test t sur log(volume J0 / moyenne) = 0 : t = {tv:.3f}, p bilatérale = {pv_v:.4f}")

with open(os.path.join(DOSSIER_DONNEES, "sorties_statistiques.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(lignes_txt))

# ---------------------------------------------------------------- 4. Graphiques
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.alpha": .25})
BLEU, ORANGE, GRIS, VERT, ROUGE = "#1f4e79", "#e07b00", "#8a8a8a", "#2e7d32", "#c62828"

# 4.1 trajectoire du CAR moyen avec IC 95 %
car_cum = AR.cumsum()             # CAR depuis J-10
car_cum = car_cum - car_cum.loc[-2]   # recalé à 0 à J-2 (juste avant la fenêtre)
m = car_cum.mean(axis=1) * 100
se = car_cum.std(axis=1, ddof=1) / np.sqrt(N) * 100
ic = stats.t.ppf(0.975, N - 1) * se
car_mm_cum = ARmm.cumsum(); car_mm_cum = (car_mm_cum - car_mm_cum.loc[-2]).mean(axis=1) * 100
fig, ax = plt.subplots(figsize=(8, 4.6))
ax.fill_between(m.index, m - ic, m + ic, color=BLEU, alpha=.15, label="IC à 95 %")
ax.plot(m.index, m, color=BLEU, lw=2.4, marker="o", ms=4, label="CAR moyen (RA = R - R CAC 40)")
ax.plot(car_mm_cum.index, car_mm_cum, color=ORANGE, lw=1.6, ls="--", label="CAR moyen (modèle de marché)")
ax.axvspan(-1, 1, color=ORANGE, alpha=.08)
ax.axvline(0, color=GRIS, lw=1); ax.axhline(0, color="black", lw=.8)
ax.text(0.15, -1.2, "J0 = publication", color=GRIS, va="center")
ax.set_xlabel("Jours de bourse autour de la publication"); ax.set_ylabel("CAR moyen (%)")
ax.set_title(f"Trajectoire du CAR moyen - {N} bonnes surprises de résultats (CAC 40)")
ax.set_xticks(range(TRAJ[0], TRAJ[1] + 1, 2)); ax.legend(loc="upper left", frameon=False)
fig.tight_layout(); fig.savefig(os.path.join(DOSSIER_GRAPH, "1_trajectoire_CAR_moyen.png"), dpi=200); plt.close(fig)

# 4.2 CAR par événement avec significativité
Rs = R.sort_values("CAR_m1_p1")
cols = [VERT if z > 1.96 else (ROUGE if z < -1.96 else GRIS) for z in Rs["Z"]]
fig, ax = plt.subplots(figsize=(8, 0.33 * N + 1.4))
ax.barh(Rs["societe"] + " (" + Rs["periode"] + ")", Rs["CAR_m1_p1"] * 100, color=cols)
for y, (c, z) in enumerate(zip(Rs["CAR_m1_p1"] * 100, Rs["Z"])):
    ax.text(max(c, 0) + 0.3, y, f"Z = {z:.2f}", va="center", ha="left", fontsize=8)
ax.axvline(0, color="black", lw=.8)
ax.set_xlabel("CAR [J-1 ; J+1] (%)")
ax.set_title("CAR [J-1 ; J+1] par publication\nvert : |Z| > 1,96 (significatif à 5 %) - gris : non significatif", fontsize=10)
ax.grid(axis="y", visible=False)
fig.tight_layout(); fig.savefig(os.path.join(DOSSIER_GRAPH, "2_CAR_par_evenement.png"), dpi=200); plt.close(fig)

# 4.3 nuage surprise / CAR + droite de régression
fig, ax = plt.subplots(figsize=(7.5, 5.4))
couleurs = R["guidance"].map({"relevée": VERT, "confirmée": BLEU}).fillna(GRIS)
ax.scatter(R["surprise_pct"], R["CAR_m1_p1"] * 100, c=couleurs, s=55, zorder=3)
for _, r in R.iterrows():
    ax.annotate(r["societe"] + " " + r["periode"].replace("Annuel ", "A"), (r["surprise_pct"], r["CAR_m1_p1"] * 100), fontsize=7.5,
                xytext=(4, 3), textcoords="offset points")
xs = np.linspace(R["surprise_pct"].min(), R["surprise_pct"].max(), 50)
ax.plot(xs, reg.params["const"] + reg.params["surprise_pct"] * xs, color=ORANGE, lw=1.8,
        label=f"CAR = {reg.params['const']:.2f} + {reg.params['surprise_pct']:.3f} x surprise  (R² = {reg.rsquared:.2f}, p = {reg.pvalues['surprise_pct']:.2f})")
ax.scatter([], [], c=VERT, label="guidance relevée"); ax.scatter([], [], c=BLEU, label="guidance confirmée")
ax.scatter([], [], c=GRIS, label="guidance non indiquée")
ax.axhline(0, color="black", lw=.8)
ax.set_xlabel("Ampleur de la surprise (% d'écart au consensus)"); ax.set_ylabel("CAR [J-1 ; J+1] (%)")
ax.set_title("La taille de la surprise explique-t-elle la réaction ?")
ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
fig.tight_layout(); fig.savefig(os.path.join(DOSSIER_GRAPH, "3_regression_surprise_CAR.png"), dpi=200); plt.close(fig)

# 4.4 RA moyen jour par jour
ra_m = AR.mean(axis=1) * 100
fig, ax = plt.subplots(figsize=(8, 3.8))
ax.bar(ra_m.index, ra_m, color=[ORANGE if -1 <= t <= 1 else BLEU for t in ra_m.index])
ax.axhline(0, color="black", lw=.8)
ax.set_xlabel("Jours autour de la publication"); ax.set_ylabel("RA moyen (%)")
ax.set_title("Rendement anormal moyen jour par jour : l'essentiel se joue à J0")
ax.set_xticks(range(TRAJ[0], TRAJ[1] + 1, 2))
fig.tight_layout(); fig.savefig(os.path.join(DOSSIER_GRAPH, "4_RA_moyen_par_jour.png"), dpi=200); plt.close(fig)

# 4.5 exemple : cours de l'action vs CAC 40 (base 100) autour de l'événement le plus fort
top = R.loc[R["CAR_m1_p1"].idxmax()]
e = evts[evts["id"] == top["id"]].iloc[0]
d = prix[e["code"]]
j0 = pd.Timestamp(e["J0"]); i0 = d.index.get_loc(j0)
w = d.iloc[i0 - 20: i0 + 21]
fig, ax = plt.subplots(figsize=(8, 3.8))
ax.plot(w.index, w["cloture"] / w["cloture"].iloc[0] * 100, color=BLEU, lw=2, label=e["societe"])
ax.plot(w.index, w["cloture_cac40"] / w["cloture_cac40"].iloc[0] * 100, color=GRIS, lw=2, label="CAC 40")
ax.axvline(j0, color=ORANGE, lw=1.2, ls="--"); ax.text(j0, ax.get_ylim()[1], " J0", color=ORANGE, va="top")
ax.set_ylabel("Base 100"); ax.legend(frameon=False)
ax.set_title(f"Exemple : {e['societe']} ({e['periode']}), action vs CAC 40 autour de la publication")
fig.autofmt_xdate(); fig.tight_layout()
fig.savefig(os.path.join(DOSSIER_GRAPH, "5_exemple_action_vs_CAC40.png"), dpi=200); plt.close(fig)

print("\nTerminé : données dans donnees/, graphiques dans graphiques/")
