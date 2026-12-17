# Cycle 16 — étapes 2 et 3 sur le dev propre (CPU, aucun score test)

Scripts : `scripts/c16_refs.sh` (références), `scripts/c16_leads.py` (comparaison et décomposition).
Fichiers : `gift/c16_{B0,B1,T0,T1}_devclean.csv`, `leads_config.csv`, `leads_patch.csv`,
`leads_season.csv`, `leads_bias.csv`, `leads_summary.json`.

## Références sur le dev propre (96 configs, 247 343 instances)

| Run | rel. MASE | configs > 1 | durée CPU |
| --- | ---: | ---: | ---: |
| B0 | 0.77027 | 12 | 58 min |
| B1 | 0.77266 | 17 | 69 min |
| T0 | 0.78170 | 15 | 50 min |
| T1 | 0.77842 | 15 | 47 min |

- **Validité :** pour chaque config et chaque run, le MASE recalculé depuis les prévisions sauvegardées
  égale le CSV (écart maximal 0). Les identifiants d'instances égalent ceux de la tâche.
- **Moyenne géométrique sur les deux seeds :** B 0.77146 et T 0.78006, soit B/T = 0.98898.
  L'écart est plus grand que sur l'ancien dev (0.99159).
- **Le dev propre est plus dur que l'ancien :** 0.770 contre 0.756 pour B0. Sur l'ancien dev, une partie
  des labels tombait dans les régions test d'autres configs.

## Étape 2 — B contre T (repli : mesure seulement l'effet du changement de mix calendrier 10 % → 25 %)

g_i = moyenne sur les seeds de log(MASE B_i / MASE T_i). Une valeur positive veut dire que B est derrière.

- **Répartition :** B est derrière sur 30 configs et devant sur 66.
- **Part de 10S :** 61 % de log(B/T) vient des 6 configs 10S. Sans elles, B/T = 0.99537.
- **Leave-one-dataset-out :** B/T reste entre 0.98738 (sans ett1) et 0.99276 (sans bizitobs_application).
  Le signe ne dépend d'aucun dataset.

**Top 10 des déficits de B (g_i > 0)**

| Config | g_i |
| --- | ---: |
| m4_hourly/H/short | +0.0368 |
| ett1/H/short | +0.0305 |
| ett1/15T/short | +0.0282 |
| solar/W/short | +0.0200 |
| saugeen/M/short | +0.0186 |
| covid_deaths/D/short | +0.0171 |
| m_dense/D/short | +0.0161 |
| m4_yearly/A/short | +0.0146 |
| ett2/W/short | +0.0120 |
| solar/H/long | +0.0117 |

**Top 10 des avances de B (g_i < 0)**

| Config | g_i |
| --- | ---: |
| bizitobs_application/10S/long | −0.2072 |
| bizitobs_application/10S/medium | −0.1328 |
| bizitobs_service/10S/long | −0.1185 |
| bizitobs_service/10S/medium | −0.0916 |
| saugeen/D/short | −0.0872 |
| loop_seattle/5T/short | −0.0774 |
| loop_seattle/5T/long | −0.0539 |
| us_births/M/short | −0.0528 |
| loop_seattle/5T/medium | −0.0511 |
| bizitobs_service/10S/short | −0.0483 |

- **Arithmétique seulement (pas un gain atteignable) :** B × exp(−Σ_{g_i>0} g_i / N) = 0.76889. C'est ce
  que vaudrait B s'il égalait T sur les 30 configs où il est derrière, toutes choses égales par ailleurs.
- **Par groupe :** Σ g_i / N vaut −0.0067 sur 10S, −0.0022 sur 5T, et +0.0003 sur H (seul groupe de
  fréquence où B est derrière). Par terme : long −0.0044, medium −0.0037, short −0.0029. Les déficits de B
  sont presque tous en short.

## Étape 3 — dans les prévisions

### Décomposition par pas

La somme des contributions par pas égale le MASE brut de chaque config (vérifié à 1e-9). On a aussi
`by_lead.sum()` = log(B/T) à 1e-12.

| Pas | log(B/T), moyenne des seeds | part | seed 0 | seed 1 |
| --- | ---: | ---: | ---: | ---: |
| 1–16 | −0.00114 | 10 % | −0.00054 | −0.00174 |
| 17–96 | −0.00240 | 22 % | −0.00362 | −0.00118 |
| 97–384 | −0.00261 | 24 % | −0.00451 | −0.00070 |
| 385+ | −0.00493 | 44 % | −0.00605 | −0.00381 |

- **L'avance de B sur T grandit avec le pas** et a le même signe sur les deux seeds dans chaque tranche.
- C'est une répartition comptable, pas causale : les tranches lointaines n'existent que sur medium/long,
  où pèsent les 10S.

### Position dans le patch de sortie (16 pas)

| Mesure | Valeur |
| --- | --- |
| log(erreur au 1er pas d'un patch / erreur au dernier pas du précédent) | +0.0486 |
| même rapport pour deux pas voisins au milieu d'un patch | +0.0206 |
| écart moyen (médiane) | +0.028 (+0.010) |
| configs × seeds où l'écart est positif | 60 % |
| écart moyen de T, pour comparaison | +0.036 |

- **Il y a un petit saut d'erreur aux frontières de patch,** d'environ 1 à 3 %, déjà présent chez T.
  Par fréquence, il est plus fort en D (+0.058) et H (+0.041), et légèrement négatif en 10S.
- **Le pas 1 est 48 % moins erroné que les pas 2 à 16** (moyenne des log −0.66), ce qui est attendu pour
  un pas d'avance ; aucune anomalie là.

### Profils périodiques (47 configs où Seasonal Naive bat Naive)

| Mesure | B | T |
| --- | ---: | ---: |
| rapport d'amplitude, médiane | 0.872 | 0.868 |
| part avec amplitude < 0.9 | 55 % | 63 % |
| part avec un décalage de phase nul | 93 % | — |
| part avec un décalage de phase ≤ 1 pas | 96 % | — |

- **B amortit la saison mais la place bien.** L'amplitude prévue est en médiane inférieure de 13 % à la
  réelle (quartile bas 0.685), alors que la phase est juste dans 96 % des cas.
- **Amortissement le plus fort :** bitbrains 5T long ou medium (0.17 à 0.30) et sz_taxi 15T (0.29).

### Biais signé (y − ŷ) / erreur saisonnière, par tranche (B0 et B1)

| Pas | moyenne | médiane | part positive |
| --- | ---: | ---: | ---: |
| 1–16 | +0.205 | +0.033 | 60 % |
| 17–96 | +0.747 | +0.048 | 60 % |
| 97–384 | −0.022 | −0.002 | 50 % |
| 385+ | −0.084 | +0.007 | 52 % |

- **Les moyennes viennent d'une seule config :** covid_deaths/D/short, une série cumulée en croissance
  forte, où B prévoit trop bas (+59 sur les pas 17–96).
- **En médiane, B sous-prévoit légèrement à court terme** (+0.03 à +0.05 erreur saisonnière) et n'a pas de
  biais au-delà de 96 pas.
