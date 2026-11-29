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
