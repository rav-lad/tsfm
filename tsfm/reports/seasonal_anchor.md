# Diagnostic saisonnier sur holdout_v2

MASE médiane par cible. Historique limité à 2048 pas. Oracle rétrospectif par cible ; sélection par MAE sur la fin du passé. Données synthétiques gelées.

| Suite | Cibles | Dernière valeur | Cycle | Oracle | Sélection passée |
|---|---:|---:|---:|---:|---:|
| val2_ar | 1000 | 0.9722 | 0.9307 | 0.8525 | 0.9364 |
| val2_external | 1000 | 2.0501 | 1.4190 | 1.3212 | 1.4969 |
| val2_heavy_tailed | 1000 | 2.2655 | 2.1411 | 1.8826 | 2.1448 |
| val2_intermittent | 1000 | 0.8747 | 0.9129 | 0.8069 | 0.8780 |
| val2_long_context | 500 | 3.8510 | 3.0079 | 2.5275 | 3.1433 |
| val2_long_horizon | 500 | 3.5957 | 2.9398 | 2.7633 | 2.9545 |
| val2_multi_seasonal | 1000 | 2.5391 | 1.6731 | 1.5353 | 1.7061 |
| val2_random_walk | 1000 | 5.5884 | 5.7265 | 5.2840 | 5.6199 |
| val2_regime_shift | 1000 | 4.2220 | 4.2808 | 3.9570 | 4.2755 |
| val2_seasonal | 1000 | 2.7136 | 2.0476 | 1.8507 | 2.0959 |
| val2_short_context | 1000 | 1.9464 | 1.6469 | 1.4619 | 1.7427 |
| val2_short_horizon | 1000 | 1.3413 | 1.2224 | 0.9576 | 1.1427 |

## Findings

Le sélecteur améliore la persistance sur 9 suites sur 12. Sur seasonal et multi_seasonal, le cycle seul bat toutefois le sélecteur ; les médianes N3-long déjà publiées sur ces suites sont encore meilleures. Sur random_walk et regime_shift, le sélecteur dégrade la persistance. Ce diagnostic ne mesure aucun gain sur N3. Prochaine expérience : mesurer les erreurs appariées du checkpoint et du cycle et tester une correction sur validation synthétique indépendante avant entraînement GPU.

## Comparaison appariée avec N3-long

Pilote CPU, 64 épisodes tirés sans remise par suite (graine 3011), 768 fenêtres identiques pour les deux checkpoints. Contexte 2048, requêtes futures complètes, passe simple. La MASE utilise la variation absolue moyenne du contexte tronqué. Pour choisir entre cycle et réseau, on simule une origine antérieure et on compare les MAE sur les observations disponibles de la fin du passé. Le choix oracle utilise les cibles futures uniquement pour mesurer le potentiel maximal de ces deux candidats.

| Mesure | Seed 0 | Seed 1 |
|---|---:|---:|
| Fenêtres où le cycle bat le réseau | 176/768 | 173/768 |
| Rapport oracle / réseau | 0,9430 | 0,9430 |
| Rapport sélecteur / réseau | 1,0206 | 1,0270 |

Rapports calculés par moyenne géométrique des rapports de MASE médiane des 12 suites, à poids égaux. Sur régime changeant, la médiane passe de 3,740 à 4,529 (seed 0) et de 3,702 à 4,514 (seed 1). Sur horizon court, elle passe de 0,908 à 0,840 et de 0,872 à 0,861. Les deux seeds partagent les mêmes fenêtres : ceci contrôle la sensibilité aux poids, sans constituer une réplication sur de nouveaux épisodes.

Décision : écarter cette règle de sélection globale. Le signal sur horizon court reste exploratoire. Aucun entraînement GPU ni mesure GIFT-Eval. Avant un sélecteur appris, confirmer le gain sur de nouveaux épisodes courts et tester les ruptures de phase synthétiques. Commande : python scripts/probe_checkpoint_cycle.py data/holdouts/holdout_v2 runs/approach1/jepa_e0_n3_long/best.pt (répéter avec jepa_e0_n3_long_s1).

## Corrections sans paramètres supplémentaires

128 épisodes par suite, sélection fixe (seed 8201), 12 suites synthétiques. Pour chaque checkpoint, comparaison appariée avec N3-long en passe simple. Les colonnes sont les moyennes géométriques par suite des rapports candidat / témoin des MASE médianes et moyennes. Une valeur inférieure à 1 indique une amélioration.

| Expérience | Rapport des médianes | Rapport des moyennes |
|---|---:|---:|
| harmonics_jepa_e0_n3_long_s1 | 1.00953 | 1.00155 |
| harmonics_jepa_e0_n3_long | 1.00555 | 1.00280 |
| local_ar_jepa_e0_n3_long_s1 | 0.99222 | 1.00457 |
| local_ar_jepa_e0_n3_long | 0.99390 | 1.01121 |
| multiresolution_jepa_e0_n3_long_s1 | 1.00213 | 1.00559 |
| multiresolution_jepa_e0_n3_long | 1.01142 | 0.99757 |

Le modèle multi-résolution utilise les mêmes poids pour prévoir au pas natif et après agrégation par blocs de quatre. La prévision grossière corrige de 25 % le niveau moyen de chaque bloc. Le contexte grossier peut couvrir jusqu'à 8192 pas natifs. Le calcul officiel complet a été lancé sur la seed 1 avec la symétrisation activée.

Le pilote de post-entraînement phase_jump part de N3-long seed 1. Il introduit un changement de phase dans la moitié des composantes calendar_seasonal. Le témoin garde le générateur d'origine. Même seed de flux, budget de 3072 épisodes par bras, batch 12, LR 4e-5, 256 pas. La validation de sélection reste synthétique.

Sur 2304 nouvelles fenêtres synthétiques (192 par suite, namespace val_ood/phase_eval_), les rapports de médianes candidat / N3-long sont 0,99120 (ruptures) et 0,99150 (témoin). Les rapports des moyennes sont 1,00142 et 1,00129. La différence entre les deux entraînements est trop petite et de sens opposé selon la statistique. Aucune amélioration attribuée aux ruptures de phase, aucun passage en production.
La cible Timestral-5M recalculée sur ses 97 lignes est 0,704905349. Le contrôle de couverture et la comparaison en pleine précision sont dans scripts/gift_verdict.py.
Au pas 256, sur 2304 fenêtres indépendantes, le modèle élargi obtient des rapports de MASE de 1,00333 (médianes) et 1,00208 (moyennes) face au témoin de même budget. Aucun avantage établi à ce stade.
