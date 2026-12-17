# Cycle 16, étape 1 — audit des 96 configs dev (CPU, sans appel au modèle)

Script : `scripts/c16_dev_audit.py` (`--windows` pour l'audit des fenêtres). Sorties dans ce dossier :
`audit_aggregates.json`, `audit_contrib.csv`, `audit_leave_one_out.csv`, `audit_windows.csv`, `audit_windows.log`.
Aucun score test n'est lu.

## Sources et identité des lignes

- `11_calendar25/dev_per_config_B_vs_T.csv` est la fusion de `11_calendar25/gift/c11_B_s{0,1}_dev.csv` et de
  `10_cycle_ctx2/gift/c10_T_s{0,1}_dev.csv`, sur la clé complète dataset/fréquence/horizon. L'écart relatif
  maximal des MASE est de 0 (vérifié).
- `n_instances`, `prediction_length`, `snaive_MASE` et `snaive_WQL` sont identiques entre les 4 runs sur les 96 configs (vérifié).
- Les fenêtres dev, recalculées avec `load_task(split="dev")`, donnent le même nombre d'instances que les CSV
  sur 96 configs sur 96 (vérifié). L'empreinte des identifiants `item@cut` est dans `audit_windows.csv`.
- **Hypothèse, non vérifiée** : les 4 runs ont vu exactement ces identifiants. Aucune prédiction dev n'a été
  sauvegardée : `runs/c10/preds` et `runs/c11/preds` couvrent les 97 configs du test. La logique de découpe
  n'a pas changé entre bc801a8 (création du split dev) et les runs des cycles 10 et 11 : f98f9af n'ajoute que `save_dir`.

## Agrégats (moyenne géométrique des ratios par config, sans arrondi intermédiaire)

| Run | rel. MASE | rel. WQL |
| --- | ---: | ---: |
| B0 | 0.7563751 | 0.6018826 |
| B1 | 0.7567386 | 0.6042191 |
| T0 | 0.7639097 | 0.6082420 |
| T1 | 0.7620422 | 0.6076871 |
| B, moyenne géométrique des seeds | 0.7565568 | |
| T, moyenne géométrique des seeds | 0.7629754 | |

## Configs au-dessus de Seasonal Naive (rel. MASE > 1)

| Définition | B | T |
| --- | ---: | ---: |
| seed 0 | 8 | 10 |
| seed 1 | 7 | 7 |
| au moins une seed | 9 | 11 |
| les deux seeds | 6 | 6 |
| moyenne géométrique des seeds | 7 | 9 |

Le « 10 » du résumé précédent était une erreur : aucune définition ne donne 10 pour B. Les 7 configs en
moyenne géométrique sont bizitobs_application/10S/long et medium, electricity/W/short, ett2/W/short,
m4_daily/D/short, solar/H/short et us_births/M/short. Sur au moins une seed, il faut ajouter
solar/10T/medium et solar/H/long (B0 seulement).

## Contribution signée à log(T/B)

- log(T/B) total = 0.008448, soit B/T = 0.99159. 66 contributions sont positives (B meilleur), 30 négatives.
- Les 6 configs 10S portent **62.8 %** du total (B/T = 0.9186 sur ces 6). Sur les 90 autres, B/T = **0.99666**.
- En retirant tour à tour chaque dataset (`audit_leave_one_out.csv`), B/T reste entre 0.9907 et 0.9947.
  bizitobs_application pèse 38.7 %, bizitobs_service 24.1 %, loop_seattle 14.8 %, ett1 7.9 %.
  Contributions négatives : m4_hourly −4.5 %, jena_weather −2.4 %, covid_deaths −2.1 %, m4_yearly −1.8 %.

## Fenêtres dev et régions test

- Chaque fenêtre dev s'arrête bien avant la région test **de sa propre config** (96 sur 96, vérifié).
- **Mais les labels dev tombent dans la région test d'une autre config de la même série sur 65 configs sur 96.**
  - Même fréquence, autre horizon (40 configs) : la région test d'une config long (horizon 720 × fenêtres)
    est plus longue que celle de la config short. Les labels dev de la short tombent donc dans la région test
    de la long. C'est le cas de 100 % des labels dev pour les 21 configs short qui ont une version medium/long.
  - Autre fréquence, même série (59 configs) : par exemple, les labels dev de ett1/H et ett1/D recouvrent le test de ett1/15T.
  - Les correspondances entre fréquences se font par `item_id` au sein d'une famille de datasets. Ce
    rapprochement est une hypothèse : quand les identifiants diffèrent, le recouvrement est sous-estimé.
- Conséquence : les décisions prises sur dev depuis la recherche 08 ont utilisé des labels qui appartiennent
  au test officiel d'autres configs. Il n'y a aucune fuite vers l'entraînement (100 % synthétique), mais il y a
  un biais de sélection possible, et l'affirmation « aucun label test vu » est fausse au niveau du benchmark.

## Artefacts du 27 novembre (patch 8)

`runs/approach1/jepa_e0_n3_p8` (relance du 30 novembre, patch 8, 4,209,360 paramètres) s'arrête au pas
33 000 sur 62 500 : run incomplet, aucune évaluation GIFT. Il ne compte ni comme preuve ni comme témoin.

## Ce qui reste bloqué

- `probe_tsfm_b.py` n'est pas dans le dépôt. Seule la fin du module a été transmise (fin de `compare_leads`
  et `_selftest`) : `probe`, `calendar_lags` et `lead_parts` manquent.
- Les prédictions dev par fenêtre n'existent pas et doivent être reconstruites sur CPU.
