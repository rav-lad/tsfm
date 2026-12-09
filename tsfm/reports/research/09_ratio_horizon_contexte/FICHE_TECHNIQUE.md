# Fiche technique — meilleur modèle `r09_ctx2` (GIFT-Eval test 0.7701 / 0.7745)

Établie le 2026-12-09 à partir du code (commit `22113c6`, branche `research/synthetic-generators`),
des configs et des logs des runs. Chemins relatifs à `tsfm/`.

## 0. Comparabilité avec Timestral (à lire en premier)

- **Timestral-5M / 28M n'ont pas été réévalués.** Les chiffres viennent des CSV officiels du
  leaderboard copiés tels quels dans `benchmarks/gift_eval/reference/`. On ne connaît ni leur
  longueur de contexte, ni leur traitement des covariables, ni leurs options d'inférence. La
  comparaison oppose donc **nos runs (contexte 2048, notre harness) aux scores publiés de
  Timestral, chacun avec ses propres réglages**. Ce n'est pas une comparaison à contexte égal.
- **Notre harness est une réimplémentation sans gluonts** (`src/tsfm/benchmarks/gift_eval.py`, à
  partir du dépôt officiel au commit 69c919e) : 97 configs, mêmes horizons, mêmes fenêtres
  roulantes, mêmes métriques.
  - **MASE** : contrôle refait le 2026-12-09. Notre Seasonal Naive reproduit le MASE officiel sur
    97 configs sur 97 (écart relatif max 4·10⁻⁸).
  - **WQL** : notre formule suit la définition gluonts (moyenne sur les 9 quantiles de
    2·Σpinball/Σ|y|), mais ce contrôle ne la valide pas. Notre Seasonal Naive est un point forecast,
    alors que le Seasonal Naive officiel est probabiliste, donc les WQL diffèrent par construction.
    Les rel. WQL utilisent le dénominateur officiel.
- **Covariables** : le modèle n'utilise **aucune** covariable. Seule la colonne `target` est lue ;
  `past_feat_dynamic_real` n'est jamais chargée. Les datasets multivariés sont découpés en séries
  univariées (comme `MultivariateToUnivariate` du harness officiel). Je n'ai pas vérifié si
  Timestral utilise les covariables sur GIFT.
- **Inférence** : `scripts/eval_gift.py --max-context 2048 --full-horizon`, symmetric averaging
  activé par défaut. Le modèle prévoit x et −x, puis fait la moyenne réfléchie
  `q_τ = (q_τ(x) − q_{1−τ}(−x))/2`, ce qui double le coût d'inférence. Aucun ensemble de seeds ni
  de contextes.

## 1. Architecture (preset `tsfm`, `src/tsfm/models/forecaster.py`)

| élément | valeur |
|---|---|
| paramètres | **4 247 904** |
| tokenisation | patchs de **16** points ; token = 16 valeurs + 16 bits de masque d'observation (32 dims) → MLP résiduel 32→384→192 ; padding à gauche pour que le dernier patch finisse à l'origine. (Le `sequence.patch_size: 32` des configs de données, hérité de V0, n'est pas lu par le modèle.) |
| encodeur | **6 blocs**, d_model **192**, **3 têtes** (dim 64), SwiGLU 512, RMSNorm pre-norm, RoPE (base 10 000) sur les positions relatives à l'origine (historique −(P−1)..0) |
| attention de l'encodeur | **bidirectionnelle** sur l'historique (masque de padding seulement) |
| prédicteur | **3 blocs** identiques sur [RMSNorm(h) ; K queries futures apprises (positions 1..K)] ; attention pleine entre historique et queries |
| tête | MLP résiduel 192→384→16×9 par query : 16 pas × 9 quantiles |
| prédiction | **directe multi-horizon** jusqu'à 1024 pas (K ≤ 64 queries) ; au-delà, rollout autorégressif avec la médiane réinjectée. Sur GIFT, l'horizon max est 720, donc **jamais de rollout**. `--full-horizon` demande toujours 1024 pas et garde les `pl` premiers (même régime de queries qu'à l'entraînement) |
| longueur entraînée | contexte ≤ **2048** (4M épisodes), puis ≤ **8192** (post-train long) ; horizon ≤ 1024 |
| longueur inférée | **2048** derniers points (`--max-context 2048`) |
| précision | fp32 (le bf16 cassait l'ancrage du niveau) |

## 2. Loss et sortie probabiliste

- **Quantiles** : 9 niveaux, 0.1, 0.2, …, 0.9 (ceux de la WQL GIFT, sans interpolation).
- **Médiane** : dernière valeur observée (dans l'espace du modèle) + offset appris (ancrage
  explicite du niveau).
- **Autres quantiles** : médiane ∓ somme cumulée de softplus, donc **pas de croisement par
  construction**.
- **Loss** : pinball moyennée sur les 9 niveaux, d'abord sur les pas supervisés de chaque série,
  puis sur les séries (`loss_reduction: series`). Un horizon de 1024 pèse ainsi autant qu'un horizon
  de 24.
- **Espace de la loss** : **espace normalisé du modèle** (§4, après asinh), pas l'espace d'origine.
  asinh est monotone, donc les quantiles se transportent exactement vers l'espace brut, mais la
  pondération de la loss diffère de celle d'une pinball en échelle brute.
- **Pas d'objectif auxiliaire** (JEPA retiré, `dense_weight = 0`).

## 3. E4, ctx2, cap2 : définitions opérationnelles

Base commune : `configs/train_v6.yaml` (étend `data_v1.yaml`), modèle `tsfm`, même recette
d'optimisation.

| nom | une phrase | diff de config |
|---|---|---|
| **E4** | moitié prior de base (train_v6), moitié CauKer | `generator_mix` : poids de train_v6 divisés par 2 + `cauker: 0.5` (`train_gen_e4_base_cauker.yaml`) |
| **ctx2** | E4, et quand l'horizon tiré dépasse 2× le contexte, le contexte est retiré au-dessus de H/2 (distribution des horizons inchangée) | E4 + `sequence.max_horizon_ratio: 2`, `sequence.ratio_mode: context` (`train_r09_ctx2.yaml`, idem `_long`) |
| **cap2** | E4, avec l'horizon tiré sous 2× le contexte (contextes inchangés) | E4 + `max_horizon_ratio: 2`, `ratio_mode: horizon` (`train_r09_cap2.yaml`) |

Effet mesuré au stade 4M : E4 a une moyenne L = 795, H = 354, avec 15.5 % d'épisodes H > 2L ;
ctx2 L = 953, H = 354, 0 % ; cap2 L = 795, H = 266, 0 %.

## 4. Normalisation (par fenêtre, causale)

1. **Collate** (`data/normalizers.py`) : médiane / MAD×1.4826 calculées sur les points **observés
   de l'historique seulement** (jamais le futur). Si la MAD < 1e-6, repli sur l'écart-type ; si
   celui-ci < 1e-6 (série constante), échelle 1.
2. **Modèle** (`mean_std_asinh`, N3) : moyenne / écart-type de l'historique observé (déjà
   normalisé), écart-type < 1e-6 → 1, puis `asinh`. La sortie repasse par `sinh` (bornée à ±20) puis
   par les affines inverses.
- **Outliers** : pas d'écrêtage ; asinh compresse les queues.
- **Train et inférence** : même chemin de code (le prédicteur appelle `collate_episodes`).
  Différences : à l'inférence seulement, troncature aux 2048 derniers points, symmetric averaging et
  full horizon. Les NaN du benchmark deviennent des points non observés (masque).

## 5. Corpus synthétique (E4 / ctx2), généré à la volée

Mix effectif : **CauKer 50 %**, regime_sde 10 %, calendar_seasonal 10 %, autoregressive 6.5 %,
trend_seasonal 5 %, complex_periodic 5 %, composite 5 %, events_counts 4.5 %, gaussian_process 4 %.
**Multivarié désactivé** (`multivariate.enabled: false`) : tous les épisodes sont univariés.

| famille | contenu (probabilités du code) |
|---|---|
| **CauKer** (`generators/cauker.py`) | DAG de 6 nœuds (≤ 3 parents). Racines : GP avec 1-7 noyaux KernelSynth (ExpSineSquared, périodes {24, 48, 96, 168, 336, 672, 7, 14, 30, 60, 365, 730, 4, 26, 52, 6, 12, 40, 10}, DotProduct, RBF, RQ, White, Constant) combinés par + / ×, en unités de 512 pas ; moyenne = op(m1, m2) parmi {zéro, linéaire, exponentielle, anomalies éparses}. Non-racines : σ(Wz + b) avec σ ∈ {linéaire, ReLU, sigmoïde, sin, mod, leaky ReLU}. Un nœud tiré uniformément |
| **regime_sde** | regime_ou 0.30, regime_drift 0.20, stochastic_vol 0.20 (type Heston), jump_diffusion 0.15, regime_gbm 0.15 ; 2-3 régimes (chaîne de Markov) |
| **calendar_seasonal** | fréquence : 10S 0.08, 5T 0.12, 10T 0.10, 15T 0.13, 30T 0.05, H 0.26, D 0.14, W 0.06, M 0.06 ; cycles imbriqués (jour / semaine / année) ; profils intrajournaliers : smooth 0.25, trapezoid 0.20, two_peaks 0.18, business 0.15, solar 0.12, pulse 0.10 ; D / W / M : steps 0.6, smooth 0.4 ; amplitude variable par cycle, tendance, bruit |
| **autoregressive** | ar1 0.25, ar_p 0.20, arma 0.15, random_walk 0.15, near_unit_root 0.15, white_noise 0.10 ; AR stables via PACF ; bruit gaussien 0.75 / Student-t 0.25 |
| **trend_seasonal** | tendance : linear 0.3, none 0.2, piecewise 0.2, quadratic 0.1, logistic 0.1, bounded_exp 0.1 ; nombre de saisonnalités {0, 1, 2, 3} avec p = {0.10, 0.45, 0.30, 0.15} ; additif 0.75 / multiplicatif 0.25 ; amortissement none 0.85 / damped 0.10 / growing 0.05 |
| **complex_periodic** | formes d'onde (sans chirp, réservé au holdout) : square, sawtooth, asymmetric_cycle 0.17 chacune ; pulse_train 0.16 ; sine, triangle, multi_period 0.11 chacune ; AM : none 0.7, sinus 0.2, drift 0.1 |
| **events_counts** | (sans bursts, réservé au holdout) : intermittent_demand 0.24, count_process 0.24, promotions 0.18, spikes 0.17, level_shifts 0.17 ; Poisson / NB 50/50 |
| **composite** | combinaison : additive 0.30, modulated 0.25, time_warp 0.20, heteroscedastic 0.15, trend_noise 0.10 ; 0-2 transformations (saturation, soft-clip, softplus, signed power, local clip) |
| **gaussian_process** | 1-4 noyaux parmi rbf 0.20, matern 0.20, periodic 0.25, RQ 0.10, linear 0.15, white 0.10 ; Cholesky ≤ 512 points, RFF au-delà |

- **Périodes** (générateurs hors calendar et CauKer, `base.sample_period`) : 50 % prises dans {7, 12,
  24, 48, 52, 96, 168, 365}, 50 % avec P/L log-uniforme dans [0.02, 0.6] ; au moins 1.5 cycle visible,
  sauf 5 % de cas « ambigus » (P ≤ 2L). Pas d'exclusion de bande P/L (`prior: null`).
- **Bruit** : régimes low / mid / high = 0.35 / 0.40 / 0.25, ratio bruit/signal 0.05 / 0.3 / 1.0
  (× U(0.5, 1.5)) ; bruit gaussien 0.6, Student-t 0.2, AR(1) coloré 0.2.
- **Augmentations** : probabilité 0.45, au plus 3 opérations parmi échelle (1e-2 à 1e2), offset,
  inversion de signe, bruit, outliers (taux 1e-3 à 1e-2, 3 à 8 σ), selon le support.
- **Valeurs manquantes** (historique seulement) : complet 0.70, sparse 0.20 (taux 1-10 %), bloc 0.10
  (5-30 % de L). Le dernier point reste toujours visible, et au moins 16 points sont observés.

## 6. Échantillonnage des fenêtres

- **Une origine par séquence générée.** Chaque épisode est un nouvel enregistrement de longueur
  L + H + slack, avec slack ~ U{0..0.25(L+H)} et l'origine uniforme dans la plage valide. Aucune
  réutilisation d'enregistrement.
- **Stade 4M** : contexte {32: 0.06, 64: 0.08, 128: 0.10, 256: 0.14, 512: 0.20, 1024: 0.22, 2048: 0.20} ;
  horizon {24: 0.10, 48: 0.12, 96: 0.18, 192: 0.18, 336: 0.14, 720: 0.16, 1024: 0.12}, tiré
  indépendamment ; puis **règle ctx2** : si H > 2L, L est retiré dans la distribution des contextes
  restreinte à ≥ ⌈H/2⌉.
- **Post-train long** : contexte {32-512: 0.30, 513-2048: 0.40, 2049-4096: 0.20, 4097-8192: 0.10},
  uniforme dans chaque tranche, une tranche par batch ; mêmes horizons ; règle ctx2 appliquée dans
  la tranche, et si la tranche est trop courte pour l'horizon, c'est l'horizon qui est plafonné.

## 7. Budget d'entraînement (par seed)

| | stade 4M | post-train long |
|---|---|---|
| épisodes (séries) | 4 000 000 | 1 000 000 |
| updates (batch 64 séries) | 62 500 | 15 625 |
| points par épisode, en moyenne (L + H) | 1 307 | 2 168 |
| points synthétiques vus | ≈ 5.2·10⁹ | ≈ 2.2·10⁹ |
| points supervisés (futur) | ≈ 1.4·10⁹ | ≈ 0.36·10⁹ |
| LR / warmup | 1e-3, 500 pas, cosinus jusqu'à 1e-4 | 3e-4, 200 pas, cosinus, init du 4M |
| débit | ≈ 2 650 ép/s | ≈ 1 800 ép/s |

- **Optimiseur** : AdamW, β = (0.9, 0.95), weight decay 0.1 (hors normes et biais), clipping 1.0,
  fp32.
- **Matériel** : 1 NVIDIA L40S (48 vCPU, 44 workers DataLoader), Nebius préemptible.
- **Durée** : environ 25 min (4M) + 9 min (long) d'entraînement par seed.
- **Époques** : générées à la volée et jamais répétées, donc une seule « époque » conceptuelle, sans
  revoir aucune série.
- **Tokens** : un batch fait au plus 64 × (2048/16 + 64) = 12 288 tokens au stade 4M, avec padding au
  plus long contexte du batch.

## 8. Résultats par config et agrégats

- `per_config_test.csv` (97 lignes) : MASE, WQL et ratios au Seasonal Naive officiel pour e4, ctx2
  et cap2 (seeds 0 et 1), Timestral-5M, Timestral-28M et Chronos-Bolt small.
- Script : `scripts/export_gift_per_config.py`. Agrégat = moyenne géométrique sur les 97 configs du
  ratio au Seasonal Naive officiel ; c'est la même fonction que `summarize_research08.py`.
- CSV bruts par run : `gift/r09_*_long.csv` et `../08_synthetic_generators/gift/c_e4_*_long.csv`.
