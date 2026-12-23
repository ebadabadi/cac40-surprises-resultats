# Les bonnes surprises de résultats font-elles monter le cours ? 📈

**Étude d'événement sur 14 publications de résultats du CAC 40 (2025-2026)**

![Poster du projet](docs/apercu_poster.jpg)

## La question

Quand une entreprise du CAC 40 publie des résultats **supérieurs au consensus des analystes**, son action monte-t-elle plus que le marché ? Et si oui, la hausse est-elle immédiate, durable, et proportionnelle à l'ampleur de la surprise ?

## Les données

- **14 publications de 10 sociétés** du CAC 40, avec des dates de publication (J0) du 31/07/2025 au 30/10/2026.
- **Résultat publié et consensus** : articles de presse financière (Boursorama, BFM Bourse, Moneyvox, Bourse Direct, ABC Bourse, Upside, Investing.com, France Épargne). La source de chaque consensus est donnée dans [`donnees/evenements_surprises.csv`](donnees/evenements_surprises.csv).
- **Cours et volumes quotidiens** : Euronext, du 06/12/2024 au 04/12/2026. Ils ne sont pas publiés ici, car les conditions d'Euronext limitent leur rediffusion.

## La méthode

1. **Mesurer la surprise** : (publié − consensus) / consensus.
2. **Retirer l'effet marché** : rendement anormal RA = rendement de l'action − rendement du CAC 40. Un modèle de marché (alpha, bêta) sert de vérification.
3. **Cumuler sur 3 jours** : CAR = RA(J−1) + RA(J0) + RA(J+1).
4. **Tester face au bruit** : σ estimé sur 120 séances (J−121 à J−2), Z = CAR / (√3 × σ) pour chaque publication, puis test t de Student et test de Wilcoxon sur les 14 CAR.
5. **Expliquer la réaction** : régression CAR = a + b × surprise, contrôle de la guidance et des volumes.

## Les résultats

| Mesure | Valeur |
|---|---|
| CAR moyen [J−1 ; J+1] | **+3,39 %** (médiane +3,51 %, IC 95 % [0,16 ; 6,63]) |
| Test t | t = 2,27 ; p = 0,021 (unilatéral) |
| Wilcoxon | p = 0,025 |
| RA moyen le jour J0 | +3,34 % |
| CAR positifs | 11 publications sur 14 |
| Publications significatives à 5 % | 5 sur 14, toutes en hausse |
| Sans Kering (+18,4 %) | +2,24 % (p unilatéral = 0,026) |
| Après la publication, [J+2 ; J+10] | −0,96 % (p = 0,45) : pas de dérive |
| Régression surprise → CAR | R² = 0,016 ; p = 0,67 |

![Trajectoire du CAR moyen](graphiques/1_trajectoire_CAR_moyen.png)

![CAR par publication](graphiques/2_CAR_par_evenement.png)

![Régression surprise et CAR](graphiques/3_regression_surprise_CAR.png)

## Ce qu'il faut retenir

- **Battre le consensus fait monter l'action** d'environ 3,4 % de plus que le CAC 40 sur trois jours.
- **L'ajustement est immédiat** : l'essentiel de la hausse se fait le jour de la publication, sans fuite avant ni dérive après, ce qui va dans le sens d'un marché efficient.
- **La taille de la surprise n'explique pas l'ampleur de la réaction** : le marché semble surtout réagir aux perspectives annoncées (guidance).

## Limites

- **Petit échantillon** (14 publications), dans lequel Kering pèse lourd.
- **Consensus tirés de la presse**, sur des indicateurs différents selon les sociétés.
- **Guidance** : le CAR moyen est de +4,37 % quand les objectifs sont relevés (5 cas), +3,79 % quand ils sont confirmés (7 cas) et −0,43 % quand rien n'est indiqué (2 cas), mais l'écart n'est pas significatif (p = 0,77).
- Plusieurs publications tombent le même jour, ce qui surestime un peu le Z agrégé.

## Contenu du dépôt

| Dossier | Contenu |
|---|---|
| [`code/`](code/) | `etude_evenement.py` : tout le traitement, des cours aux graphiques |
| [`donnees/`](donnees/) | Les 14 surprises, les résultats par publication, les rendements anormaux de J−10 à J+10, les tests et les sorties statistiques |
| [`graphiques/`](graphiques/) | Les 5 graphiques produits par le script |
| [`docs/`](docs/) | Le [poster](docs/poster_cas18.pdf) (A1) et le [rapport](docs/rapport_cas18.pdf) (5 pages) |

## Relancer l'analyse

1. Télécharger les historiques de cours sur [live.euronext.com](https://live.euronext.com) (actions et indice CAC 40) et les placer dans `donnees/brut_euronext/`, un fichier par société (par exemple `Kering.csv`, `CAC40.csv`).
2. Installer les bibliothèques : `pip install -r requirements.txt`
3. Lancer : `python code/etude_evenement.py`

## À propos

Projet individuel réalisé en 2e année de **BUT Science des Données** à l'IUT Nice Côte d'Azur (Université Côte d'Azur), en décembre 2026. Le code Python a été écrit avec l'aide de Claude (IA).

**Outils** : Python (pandas, NumPy, SciPy, statsmodels, Matplotlib)

**Références** : Ball et Brown (1968), *Journal of Accounting Research* · Fama (1970), *Journal of Finance* · Bernard et Thomas (1989), *Journal of Accounting Research* · MacKinlay (1997), *Journal of Economic Literature*

📫 [Elodie Badabadi sur LinkedIn](https://www.linkedin.com/in/elodie-essowazim-badabadi-8a9381344/)
