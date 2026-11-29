# Phase II report: anomaly detection in the air quality data of Kosovo

**Data set:** the cleaned measurements of phase I (EEA Air Quality, country XK, E1a, CC BY 4.0): station-day means
(`data/gold/daily.parquet`) and hourly series (`data/gold/hourly_long/`). This phase first explores the p4 hourly sample, then **detects** anomalies and checks the detections for false
discoveries (section 5); no measured value is changed or removed.

**Approach.** An anomaly (outlier) is an object that differs from most other objects. Following the lecture it can be
caused by a measurement error, by natural variation or by a different mechanism (a real pollution episode), and it has
one of three structures. Every structure needs its own representation of the data and its own methods:

| Section | Analysis | Representation / method | Validation |
|---|---|---|---|
| 0 | Exploratory data analysis | p4 stratified hourly sample; distributions, station/season groups and pollutant associations | summary statistics, pairwise sample counts, Pearson/Spearman and seasonal comparisons |
| 1 | point | station-day: six daily means; KNN distance, LOF, K-Means, Mahalanobis, one-class SVM (z-score baseline) | gain error, sensor at zero, PM2.5 > PM10 |
| 2 | contextual | station-day relative to its station × month; robust z-score and LOF on context residuals | wrong season, wrong station |
| 3 | collective | hourly series of every station and pollutant; isolated-spike, stuck-sensor and drift detectors | spikes, frozen runs, drifts |
| 4 | summary | all flags together; anomaly catalogue | – |
| 5 | avoiding false discoveries | each detection tested against normal behavior; null data, Bonferroni, SK2, base rates, fresh injections, stability and corroboration | separate seeds and independent checks |

The setting is **unsupervised** (no labels), so every method follows the three steps of the lecture – build a profile
of normal behaviour, measure how far every observation is from it (the anomaly score), flag the largest scores – and
every parameter is chosen with **known anomalies injected into a copy of the data**, as in the exercises
(precision, recall, F1).


## Summary

**Goal and data.** Detect anomalies – and remove the false discoveries among them, not the values – in the cleaned
air-quality measurements of Kosovo (12 stations, 2019–2024): station-day means for point and contextual anomalies, hourly series for collective anomalies.

**Approach.** The three types of anomalies of the lecture are detected separately, each with the representation of the
data in which it is visible. Because the data has no labels, every method and parameter was chosen with known anomalies
injected into a copy of the data (as in the exercises), measured with precision, recall, F1 and the threshold-free
PR-AUC; the chosen settings were then applied to the real data.


| type of anomaly | chosen method | F1 | PR-AUC | found in the real data |
|---|---|---|---|---|
| point (station-day) | LOF, n_neighbors = 10 | 0.514 | 0.493 | 133 station-days |
| contextual (station, month, weather) | LOF on residuals, station × month + regional level | 0.3 | 0.229 | 133 station-days |
| collective: isolated spike | spike detector, t = 30 | 0.31 |  | 2,303 hours |
| collective: stuck sensor | run length, L = 4 h | 0.786 |  | 1,093 hours |
| collective: drift | shift against the other stations | 0.03 |  | not detectable (not flagged) |


**Key findings**
1. **LOF is the best point method** (F1 0.51, PR-AUC 0.49; a random score has PR-AUC
   0.01), ahead of Mahalanobis (0.32), the one-class SVM
   (0.29), KNN (0.26) and K-Means (0.15). Isolation
   Forest, the most common method in practice, reaches only 0.13, close to the univariate
   z-score (0.10): it isolates single extreme values, while the anomalies here are unusual
   combinations of normal values.
2. **The methods are complementary, but majority voting is worse.** Mahalanobis finds a sensor reading zero best
   (recall 0.63 vs LOF 0.44), LOF the impossible
   PM2.5 > PM10 (0.64); a vote of ≥ 3 of 5 methods drops to F1 0.29
   because the weaker methods outvote LOF. Final rule: **LOF only**.
3. **The choice does not depend on the threshold.** The method ranking is the same with
   0.5%, 1%, 2% injected anomalies (best method:
   LOF), and the real data alone has 0.5% of days above the usual LOF limit 1.5, so the
   99th-percentile threshold (top 1%) fits the data.
4. **Contextual anomalies need context.** Without it the score is random (ROC-AUC 0.50); comparing every
   day with its station, month and the other stations of the same day (a weather proxy) raises F1 from
   0.20 (station × month) to 0.30. 57% of the real contextual anomalies are values
   *below* the expected level – never visible as global outliers, but a typical sign of an analyzer problem. Repeated alarms point to instruments: e.g. 6 days of unusual O3 at XK0011A in 2023-06.
5. **Temporal faults:** stuck sensors are found reliably – the detector finds
   100% of the stuck hours that phase I removed with fixed rules – spikes partly
   (F1 0.31); a slow drift cannot be separated from natural differences without a reference
   instrument (F1 0.03) and is reported as a limitation.
6. **The anomalies are both real events and faults.** The strongest regional event, 5 stations on the same day at the end of March 2020 with a low PM2.5/PM10 ratio, is the Central Asian dust incursion documented in the literature ([Tositti et al., 2022](https://acp.copernicus.org/articles/22/4047/2022/)). Other examples: an SO2 episode at one station
   (Mitrovica, May 2020), single-hour SO2 and NO peaks near industry and traffic, and runs of NO2 = 0 that were created
   when phase I set small negative readings to zero. That is why no measured value is removed: the reason for every anomaly
   decides whether it is an error or an important pollution episode.
7. **Avoiding false discoveries (section 5).** On simulated data without any anomaly, the 99th-percentile rule still
   flags 133 days, while the Bonferroni correction (the idea of Grubbs' test)
   flags practically none: without a correction for multiple testing, part of every list of anomalies is noise. Every
   detection was therefore checked with independent evidence, evaluated on fresh injections: significance (χ² test on
   log values, Bonferroni) and stability (repeated SRSWOR samples) for point and contextual anomalies (precision
   0.47 → 0.59 and
   0.29 → 0.59, at the cost of recall:
   0.47 → 0.40 and
   0.29 → 0.16; regional episodes such as the dust
   of March 2020 are always kept), corroboration by another analyzer for spikes, and the raw signal for stuck sensors
   (0.68 → 0.91). In the real data,
   57 of 133 point, 110 of
   133 contextual and 119 of
   160 stuck-sensor station-days are false discoveries, and
   250 of 2,260 station-days are removed from the catalogue. The rest are
   labelled measurement error (41, proven by the raw data), real event
   (1,083) or undetermined (886).

**Limitations.** The injected anomalies are simplified models of real faults; there are no confirmed labels for the
real data; the data set has no meteorological data (the other stations are used as a proxy); drift needs a reference
instrument.


## 0. Exploratory data analysis

This section describes the Phase I p4 stratified hourly sample (60,291 rows). P4 creates the sample from
`value_imputed`, so the pollutant columns include p3-imputed values where an interpolation or other approved method
was available; the remaining nulls are reported per pollutant. The EDA reads the sample without changing it. Pollutant
names and units come from `config.yaml`; station type is joined from Phase I station metadata, and the heating-season
flag uses the configured October–April months.

### Distribution and group composition

The summary includes mean and median, sample standard deviation and variance, five percentiles, **SK2 skewness**
(3 × (mean − median) / sample standard deviation), unbiased **Fisher excess kurtosis** (0 for a normal distribution),
**IQR** (Q3 − Q1), and **coefficient of variation** (sample standard deviation / mean × 100%). SK2 is the Pearson
median coefficient used in the lecture; positive values indicate a longer right tail. These statistics describe shape
and spread, not data quality or causal mechanisms.



| pollutant | unit | count | missing | mean | median | sk2 | excess_kurtosis | iqr | cv_pct |
|---|---|---|---|---|---|---|---|---|---|
| SO2 | µg/m³ | 54535 | 5756 | 9.632 | 6.946 | 0.801 | 41.998 | 9.242 | 104.452 |
| PM10 | µg/m³ | 56101 | 4190 | 23.215 | 15.971 | 0.883 | 22.001 | 18.612 | 106.061 |
| PM2_5 | µg/m³ | 56095 | 4196 | 16.743 | 10.652 | 0.942 | 19.8 | 13.025 | 115.867 |
| O3 | µg/m³ | 50473 | 9818 | 45.554 | 42.231 | 0.328 | -0.396 | 47.037 | 66.753 |
| NO2 | µg/m³ | 49697 | 10594 | 14.658 | 10.309 | 0.928 | 7.194 | 14.645 | 95.892 |
| NOx | µg/m³ | 46206 | 14085 | 29.405 | 16.725 | 0.962 | 59.296 | 26.779 | 134.454 |
| CO | mg/m³ | 54615 | 5676 | 0.745 | 0.501 | 0.896 | 12.77 | 0.703 | 109.77 |
| NO | µg/m³ | 46130 | 14161 | 9.146 | 2.76 | 0.963 | 143.238 | 7.433 | 217.515 |



The mean is notably above the median for PM10 (23.22 vs 15.97 µg/m³) and NO (9.15 vs 2.76 µg/m³), consistent with
right-tailed distributions. The log1p histograms show the body and tail together. The seasonal boxplots show PM2.5,
PM10, NO2 and O3 by season on the same transformed scale; fliers are hidden only to keep the boxes readable.

Grouped statistics are saved in `tables/p2_eda_grouped_statistics.csv` for station, station type, season and heating
season. For PM2.5, the highest seasonal mean is in winter (29.11 µg/m³) and
the lowest is in summer (8.97 µg/m³). The heating-season mean is
22.29 µg/m³ compared with 8.84 µg/m³ for the rest of the year. By station type, traffic
has the highest sample mean (21.51 µg/m³) and industrial the lowest
(14.81 µg/m³). These are descriptive differences; station type, season and heating are not
isolated causal factors in this analysis.

The category-count table below shows how the 10% sample is distributed across stations, station types, seasons and
heating months. This context matters when comparing group means: the sample is stratified by station and season, but
the groups do not necessarily have equal numbers of usable measurements for every pollutant.



| variable | category | count | share_pct |
|---|---|---|---|
| station_id | XK0001A | 5258 | 8.721 |
| station_id | XK0002A | 5252 | 8.711 |
| station_id | XK0003A | 5258 | 8.721 |
| station_id | XK0004A | 5258 | 8.721 |
| station_id | XK0005A | 5258 | 8.721 |
| station_id | XK0006A | 5258 | 8.721 |
| station_id | XK0007A | 4474 | 7.421 |
| station_id | XK0008A | 5258 | 8.721 |
| station_id | XK0009A | 5258 | 8.721 |
| station_id | XK0010A | 4564 | 7.57 |
| station_id | XK0011A | 4629 | 7.678 |
| station_id | XK0012A | 4566 | 7.573 |
| station_type | background | 25506 | 42.305 |
| station_type | industrial | 24275 | 40.263 |
| station_type | traffic | 10510 | 17.432 |
| season | autumn | 15333 | 25.432 |
| season | spring | 15008 | 24.893 |
| season | summer | 15016 | 24.906 |
| season | winter | 14934 | 24.77 |
| heating_season | False | 24942 | 41.369 |
| heating_season | True | 35349 | 58.631 |




![p2_eda_distributions](figures/p2_eda_distributions.png)


![p2_eda_seasonal_boxplots](figures/p2_eda_seasonal_boxplots.png)


### Pollutant relationships

Phase I p5 already reports overall Pearson correlation. Here we compare **Pearson r** (linear association, sensitive
to extreme values) with **Spearman rho** (rank association, less sensitive to magnitude outliers), and repeat the
correlations by season. Every pair uses complete observations for that pair; its sample size is included. Similar
Pearson and Spearman values suggest a monotonic association, while a difference can indicate that extreme values or
nonlinear shape affect the linear measure. Neither coefficient establishes causality.

| Pollutant A | Pollutant B | Complete pairs | Pearson r | Spearman rho |
|---|---|---:|---:|---:|
| NOx | NO | 46,110 | 0.951 | 0.877 |
| PM10 | PM2_5 | 56,063 | 0.942 | 0.928 |
| NO2 | NOx | 45,973 | 0.742 | 0.910 |
| PM10 | NOx | 45,779 | 0.589 | 0.549 |
| PM2_5 | NOx | 45,786 | 0.583 | 0.531 |


The strong NOx–NO association (Pearson r = 0.95) is partly expected because Phase I uses the relation
NOx ≈ NO2 + 1.53 × NO. PM10–PM2.5 is also strongly associated (r = 0.94); the
fine-particle fraction is part of total PM10. These relationships are useful checks but are not independent causal
discoveries. O3 is negatively associated with NO (r = -0.34) and NO2
(r = -0.36), but its association with SO2 is weak (r = -0.05).
The negative ozone–nitrogen associations are consistent with ozone titration by NO, but these correlations alone do
not prove that mechanism; season, time of day and station mix can also affect them. The weak O3–SO2 result does not
support a source attribution to industry or power plants.

The seasonal table and figure show how the ozone relationships change across winter, spring, summer and autumn. The
sample has not been adjusted for time of day or station when calculating these correlations, so seasonal changes are
exploratory and may reflect changing composition as well as atmospheric chemistry.



| season | pair | complete_pairs | pearson_r | spearman_rho |
|---|---|---|---|---|
| winter | O3–NO | 11677 | -0.323 | -0.567 |
| winter | O3–NO2 | 11605 | -0.381 | -0.429 |
| winter | SO2–O3 | 12407 | -0.053 | -0.067 |
| spring | O3–NO | 11579 | -0.29 | -0.332 |
| spring | O3–NO2 | 11550 | -0.353 | -0.334 |
| spring | SO2–O3 | 12775 | -0.059 | -0.047 |
| summer | O3–NO | 11149 | -0.394 | -0.403 |
| summer | O3–NO2 | 11197 | -0.229 | -0.227 |
| summer | SO2–O3 | 12087 | -0.091 | -0.076 |
| autumn | O3–NO | 10850 | -0.392 | -0.518 |
| autumn | O3–NO2 | 10867 | -0.312 | -0.338 |
| autumn | SO2–O3 | 12085 | 0.003 | 0.027 |




![p2_eda_correlation_comparison](figures/p2_eda_correlation_comparison.png)


![p2_eda_ozone_seasonal_correlations](figures/p2_eda_ozone_seasonal_correlations.png)


The PM10–PM2.5 scatter plot visualizes the strong positive association (Pearson r = 0.94); PM2.5 is a
component of PM10), while the NO2–NO plot shows a more moderate positive association (Pearson r =
0.51). The plots use a deterministic subset for readability; the reported correlations use all
available pairwise-complete observations. Neither scatter plot establishes a causal relationship.


![p2_eda_scatter_pm10_pm2_5](figures/p2_eda_scatter_pm10_pm2_5.png)


![p2_eda_scatter_no2_no](figures/p2_eda_scatter_no2_no.png)


## 1. Point anomalies

A **point anomaly** is a single observation that differs from the rest of the data (lecture: o₁, o₂ in the figure of
N₁ and N₂). Here an observation is one **station-day**, and it is anomalous when its combination of pollutant levels is
unusual. One method from each of the four families of the lecture, plus the one-class SVM, is applied with the same
threshold rule (a point is an outlier when its score is above the 99th percentile of the scores). Isolation
Forest, the most widely used method in practice, and the univariate z-score are evaluated as comparisons, but they do
not take part in the final decision:

| Method | Family | Score of a point | Parameters analysed |
|---|---|---|---|
| KNN distance | proximity-based | mean distance to the k nearest neighbours (exercise) or distance to the k-th (lecture) | k, distance metric, mean vs k-th |
| Local Outlier Factor (LOF) | density-based | density of the neighbours / density of the point | n_neighbors |
| K-Means | clustering-based | distance to the nearest centroid | K, elbow |
| Mahalanobis distance | statistical (multivariate Gaussian) | (x − x̄) S⁻¹ (x − x̄)ᵀ | classic vs robust covariance, log values, χ² threshold |
| One-class SVM | boundary around the normal data | distance outside the learned boundary | gamma, nu |
| Isolation Forest (comparison) | isolation by random trees (not in the lectures) | how few random splits isolate the point | max_samples, n_estimators |
| z-score (baseline) | statistical (univariate) | largest \|z\| of the day over the pollutants | – |

### 1.1 Feature space
One point = one **station-day**: the daily means of PM10, PM2_5, NO2, O3, SO2, CO (step p4, measured values only, valid days
with ≥ 18 hours). NO and NOx are not used, because they repeat the
information of NO2 (NOx = NO2 + 1.53·NO, phase I). Only days with all six pollutants are kept, because a distance
needs every coordinate: **13,266 station-days from 11 stations**. Daily means are used because a day
is the unit of the limit values and of the episodes, and the distance-based methods have O(n²) complexity (lecture);
the hourly series are analysed separately for temporal anomalies (section 3).

Every pollutant is standardized with the **z-score** (StandardScaler, mean 0, standard deviation 1), as in the
exercise: CO is around 1 mg/m³ and PM10 up to 200 µg/m³, so without scaling the distance would be decided almost only
by PM10 and PM2.5. All pollutants are right-skewed (skewness PM10 2.2, PM2_5 2.4, NO2 1.7, O3 0.2, SO2 3.3, CO 2.8), which matters for the methods that assume a
Gaussian distribution.


| statistic | PM10 | PM2_5 | NO2 | O3 | SO2 | CO |
|---|---|---|---|---|---|---|
| count | 13266.0 | 13266.0 | 13266.0 | 13266.0 | 13266.0 | 13266.0 |
| null_count | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| mean | 24.399 | 17.631 | 16.06 | 46.368 | 10.301 | 0.773 |
| std | 19.183 | 15.799 | 10.2 | 23.351 | 9.089 | 0.766 |
| min | 1.34 | 0.906 | 0.0 | 0.0 | 0.0 | 0.0 |
| 25% | 12.136 | 7.824 | 8.812 | 27.221 | 4.521 | 0.285 |
| 50% | 18.42 | 11.953 | 13.529 | 46.33 | 8.143 | 0.547 |
| 75% | 30.142 | 21.592 | 21.057 | 63.462 | 13.124 | 0.97 |
| max | 166.872 | 155.95 | 107.457 | 122.14 | 115.577 | 7.637 |



### 1.2 How the parameters are evaluated
The real data has no labels that say which days are anomalies (unsupervised setting). The approach of the exercises
is therefore used: to a copy of the data **known anomalies** are added, 133 points
(1%), each a real station-day changed in one of three ways that a faulty instrument produces:

| Injected type | Change | Why it is hard |
|---|---|---|
| gain error | one random pollutant × 2–5 (wrong calibration) | the new value is often still in the normal range |
| sensor at zero | one pollutant that was above its median is set to 0 | a low value is never extreme in skewed data |
| PM2.5 > PM10 | PM2.5 = 1.2–2 × PM10 (physically impossible) | both values stay in their normal range |

The other pollutants stay real, so the anomalies can only be found through the *combination* of the values. Every
setting is evaluated on 3 different injections (seeds 42, 7, 2024);
the tables show the mean and the standard deviation of F1 between them.

- **Precision** = TP / (TP + FP): of the points marked as outliers, the share that are injected anomalies;
- **Recall** = TP / (TP + FN): of the injected anomalies, the share that was found;
- **F1** = 2·P·R / (P + R): the balance of the two, used to choose the best parameter.

Precision, recall and F1 depend on the threshold. Two threshold-free measures check the ranking of the score itself:
- **PR-AUC** (average precision): the mean precision over all recall levels, i.e. how well the anomalies are
  concentrated at the top of the ranking. A random score gets the share of anomalies (≈ 0.01), so
  it is the more informative measure for rare anomalies;
- **ROC-AUC**: the probability that a random anomaly gets a higher score than a random normal day (0.5 = random,
  1 = perfect). With 99% normal days it is easily high, so it is reported but not used for decisions.

The precision is a lower bound: the real data also contains real outliers (pollution episodes), which are counted
as false positives although they are genuinely unusual.

### 1.3 KNN distance (proximity-based): k, metric and score
The exercise uses the mean distance to the k nearest neighbours, the lecture the distance to the k-th neighbour; both
are compared, with the Euclidean and the Manhattan distance (the exercise task). k + 1 neighbours are searched,
because the nearest one is the point itself; k = 1 is not used, because two similar anomalies would hide each other
(lecture figure 10.5). F1 for every k and variant (precision and recall in `tables/o1_knn_evaluation.csv`):


| k | euclidean, mean | euclidean, kth | manhattan, mean | manhattan, kth |
|---|---|---|---|---|
| 3 | 0.262 | 0.247 | 0.215 | 0.22 |
| 5 | 0.247 | 0.227 | 0.212 | 0.197 |
| 10 | 0.227 | 0.19 | 0.195 | 0.182 |
| 15 | 0.212 | 0.18 | 0.19 | 0.17 |
| 20 | 0.195 | 0.175 | 0.18 | 0.16 |
| 30 | 0.185 | 0.165 | 0.17 | 0.14 |
| 50 | 0.172 | 0.14 | 0.16 | 0.135 |



![o1_knn_k](figures/o1_knn_k.png)

F1 falls as k grows: with many neighbours the score becomes the distance to the whole region, so an anomaly just
outside a dense group looks as normal as a point on the edge of the group (the score is sensitive to k, as the lecture
warns). **Euclidean versus Manhattan:** Euclidean is better for every k: the Manhattan distance adds the differences of all six pollutants, so the
small natural differences of the five unchanged pollutants weigh as much as the one changed pollutant, while the
Euclidean distance squares the differences and lets the one large difference dominate. **Mean versus k-th
neighbour:** the mean is equal or better for every k; the mean of
k distances is less noisy than one single distance.
**Choice: k = 3, euclidean, mean** (F1 = 0.262).

### 1.4 Local Outlier Factor (density-based): n_neighbors
LOF compares the density of a point (reciprocal of the mean distance to its k neighbours) with the density of its
neighbours: LOF ≈ 1 normal, LOF ≫ 1 the point is much sparser than its neighbours. Unlike the KNN distance it is
relative, which matters here because the stations have very different levels (variable density): a day that is normal
for an industrial station in Obiliq can be unusual for a background station, and LOF judges every point by its own
neighbourhood.


| n_neighbors | precision | recall | f1 | f1_std | pr_auc | roc_auc |
|---|---|---|---|---|---|---|
| 5 | 0.48 | 0.484 | 0.482 | 0.028 | 0.474 | 0.923 |
| 10 | 0.512 | 0.516 | 0.514 | 0.016 | 0.493 | 0.929 |
| 15 | 0.49 | 0.494 | 0.492 | 0.03 | 0.474 | 0.929 |
| 20 | 0.468 | 0.471 | 0.469 | 0.019 | 0.452 | 0.926 |
| 30 | 0.428 | 0.431 | 0.429 | 0.016 | 0.416 | 0.922 |
| 50 | 0.386 | 0.388 | 0.387 | 0.019 | 0.35 | 0.914 |
| 100 | 0.291 | 0.293 | 0.292 | 0.02 | 0.248 | 0.898 |



![o1_lof_k](figures/o1_lof_k.png)

F1 is highest at n_neighbors = 10. With fewer neighbours the density is estimated from too few
points (F1 0.482 at 5), with more the neighbourhood mixes different groups of
stations and seasons and the local view is lost (F1 0.292 at 100).
**Choice: n_neighbors = 10** (F1 = 0.514).

### 1.5 K-Means (clustering-based): K
Every point is assigned to the nearest of K centroids; the score is the distance to it. The inertia (sum of squared
distances to the own centroid, real data) is used for the elbow method.


| K | inertia | precision | recall | f1 | f1_std | pr_auc | roc_auc |
|---|---|---|---|---|---|---|---|
| 2 | 52449.534 | 0.095 | 0.095 | 0.095 | 0.016 | 0.059 | 0.728 |
| 3 | 44101.414 | 0.082 | 0.083 | 0.082 | 0.007 | 0.059 | 0.737 |
| 4 | 38385.367 | 0.092 | 0.093 | 0.092 | 0.011 | 0.074 | 0.748 |
| 5 | 34172.881 | 0.087 | 0.088 | 0.087 | 0.004 | 0.073 | 0.759 |
| 6 | 30794.174 | 0.119 | 0.12 | 0.12 | 0.022 | 0.077 | 0.761 |
| 8 | 26465.11 | 0.147 | 0.148 | 0.147 | 0.023 | 0.096 | 0.767 |
| 10 | 23680.941 | 0.149 | 0.15 | 0.15 | 0.027 | 0.107 | 0.775 |



![o1_kmeans_k](figures/o1_kmeans_k.png)

The inertia falls steadily without a clear elbow: the station-days do not form a few separate groups but a continuous
cloud (from clean summer days to polluted winter days). With few clusters a centroid stands in the middle of a large,
spread group, so the most distant points are simply the most polluted days and the anomalies are missed (the same
effect as K = 2 in the exercise; lecture: sensitive to the number of clusters). More clusters describe the cloud
better and F1 grows slowly, but even the best K stays far below the other methods, because a centroid describes a
group by a single point and cannot follow its shape. **Choice: K = 10** (F1 =
0.150).

### 1.6 Mahalanobis distance (statistical): covariance and threshold
The multivariate statistical approach of the lecture: the squared distance (x − x̄) S⁻¹ (x − x̄)ᵀ uses the covariance
matrix S, so a day that goes *against* the correlation of the pollutants is far even if every value is normal. Three
variants are compared: **classic** (mean and covariance of all days), **robust (MCD)** (Minimum Covariance
Determinant: estimated from the most central days only, the "robust covariance estimator" of the lecture) and
**classic on log values** (log(1 + x) makes the skewed distributions closer to the Gaussian that the method assumes).


| variant | precision | recall | f1 | f1_std | pr_auc | roc_auc |
|---|---|---|---|---|---|---|
| classic | 0.174 | 0.175 | 0.175 | 0.011 | 0.16 | 0.836 |
| robust (MCD) | 0.164 | 0.165 | 0.165 | 0.02 | 0.153 | 0.82 |
| classic, log values | 0.321 | 0.323 | 0.322 | 0.007 | 0.348 | 0.908 |


The robust variant is not better (F1 0.165): the central days form a narrow ellipse, and in
skewed data every ordinary polluted day lies far outside it. The log transformation helps most
(0.175 → 0.322), because the method works best when its Gaussian
assumption is closer to the truth.

**Static χ² threshold versus percentile.** For Gaussian data the squared Mahalanobis distance follows a χ²
distribution with 6 degrees of freedom, so the threshold χ²(1 − α) should flag a share α of the days:


| covariance | alpha | chi2_threshold | expected_pct | flagged_pct |
|---|---|---|---|---|
| classic | 0.01 | 16.812 | 1.0 | 5.714 |
| classic | 0.001 | 22.458 | 0.1 | 3.882 |
| robust (MCD) | 0.01 | 16.812 | 1.0 | 28.999 |
| robust (MCD) | 0.001 | 22.458 | 0.1 | 23.044 |


At α = 0.01 the classic distance flags 5.7% and the robust one
29.0% instead of 1%. The Gaussian assumption does not hold, so the
static threshold is not reliable and the percentile is used, as the lecture recommends for non-normal data.
**Choice: classic covariance on log values** (F1 = 0.322).

### 1.7 One-class SVM: gamma and nu
The one-class SVM learns a boundary that encloses as much data as possible with minimum volume; with the RBF kernel the
boundary can follow any shape (lecture: it adapts to several clusters, where a single Gaussian envelope fails).
**gamma** sets how tightly the boundary follows the data (small: smooth, almost an ellipse; large: it wraps every small
group), **nu** is the upper limit of the share of points allowed outside the boundary. F1 for every combination:


| gamma | nu=0.01 | nu=0.05 |
|---|---|---|
| 0.05 | 0.18 | 0.13 |
| 0.1 | 0.205 | 0.177 |
| 0.5 | 0.107 | 0.255 |
| 1.0 | 0.047 | 0.287 |
| 2.0 | 0.045 | 0.027 |



![o1_ocsvm_gamma](figures/o1_ocsvm_gamma.png)

The two parameters must fit together. A larger gamma lets the boundary follow the groups of stations and seasons and
F1 rises, but with a large gamma every support vector only "sees" its close surroundings, and a small nu allows only
few support vectors: most days are then far from all of them, get almost the same score, and the ranking collapses
(gamma = 2, nu=0.05: F1 = 0.027). It is the method that is most
sensitive to its parameters. **Choice: gamma = 1, nu=0.05**
(F1 = 0.287).

### 1.8 Isolation Forest (comparison method, not in the lectures)
Isolation Forest is the most common anomaly detector in practice. Many random trees split the data at random values of
random pollutants; a point that is isolated after few splits is different from the rest. **max_samples** is the number
of days every tree sees, **n_estimators** the number of trees. F1 for every combination (all measures in
`tables/o1_iforest_evaluation.csv`):


| max_samples | trees=100 | trees=300 |
|---|---|---|
| 256 | 0.05 | 0.052 |
| 1024 | 0.072 | 0.075 |
| 4096 | 0.112 | 0.11 |
| 8192 | 0.127 | 0.13 |


The number of trees hardly matters; more samples per tree help, because the trees then see more of the structure of
the data. Even the best setting (trees=300, max_samples = 8192) reaches only F1 =
0.130 and PR-AUC = 0.078, far below LOF (0.514 / 0.493)
and close to the univariate z-score (0.097). The reason is how it splits: every split uses one
pollutant at a time, so a day is isolated quickly only when one value is extreme. The injected anomalies are
*combinations* of normal values (a zero, an impossible PM2.5/PM10 ratio), which random one-pollutant splits do not
separate. On the real data its outliers overlap little with those of LOF (Jaccard 0.09). The
most popular method is therefore not the best one for this data, which is why every method was evaluated rather than
chosen by reputation.

### 1.9 Lecture methods that are not used
| Method | Why it is not used for this data |
|---|---|
| Grubbs' test | univariate and assumes a normal distribution, but the daily means are right-skewed; it is made for a few suspects in a small sample (one outlier at a time). For N = 13,266 the critical value is G = 4.62, i.e. just a fixed \|z\| limit; 274 days have a pollutant above it. This is the z-score baseline with another threshold. |
| Likelihood approach | needs a probability model M of the normal data; with a Gaussian M it ranks the days like the Mahalanobis distance (1.6), and a better M would need a mixture model, which is beyond the lectures |
| Density in a fixed radius (DBSCAN) | one radius for all points; the lecture notes that it works poorly with variable density, and LOF (1.4) is its relative version |
| Removing objects / discarding small clusters | needs thresholds for "small" and "far" and repeated clustering; the clustering family is represented by the K-Means distance (1.5) |

### 1.10 Choice of the threshold
The exercises use the 95th percentile (5% outliers). For the best setting of every method:


| method | percentile | precision | recall | f1 |
|---|---|---|---|---|
| KNN | 90.0 | 0.064 | 0.649 | 0.117 |
| KNN | 95.0 | 0.096 | 0.481 | 0.159 |
| KNN | 97.5 | 0.14 | 0.353 | 0.201 |
| KNN | 99.0 | 0.261 | 0.263 | 0.262 |
| KNN | 99.5 | 0.393 | 0.198 | 0.263 |
| LOF | 90.0 | 0.082 | 0.827 | 0.149 |
| LOF | 95.0 | 0.15 | 0.757 | 0.251 |
| LOF | 97.5 | 0.267 | 0.672 | 0.382 |
| LOF | 99.0 | 0.512 | 0.516 | 0.514 |
| LOF | 99.5 | 0.637 | 0.321 | 0.427 |
| K-Means | 90.0 | 0.041 | 0.414 | 0.075 |
| K-Means | 95.0 | 0.058 | 0.293 | 0.097 |
| K-Means | 97.5 | 0.09 | 0.226 | 0.128 |
| K-Means | 99.0 | 0.149 | 0.15 | 0.15 |
| K-Means | 99.5 | 0.209 | 0.105 | 0.14 |
| Mahalanobis | 90.0 | 0.077 | 0.774 | 0.14 |
| Mahalanobis | 95.0 | 0.124 | 0.627 | 0.208 |
| Mahalanobis | 97.5 | 0.178 | 0.449 | 0.255 |
| Mahalanobis | 99.0 | 0.321 | 0.323 | 0.322 |
| Mahalanobis | 99.5 | 0.552 | 0.278 | 0.37 |
| One-class SVM | 90.0 | 0.071 | 0.714 | 0.129 |
| One-class SVM | 95.0 | 0.1 | 0.501 | 0.166 |
| One-class SVM | 97.5 | 0.163 | 0.411 | 0.234 |
| One-class SVM | 99.0 | 0.286 | 0.288 | 0.287 |
| One-class SVM | 99.5 | 0.418 | 0.211 | 0.28 |
| Isolation Forest | 90.0 | 0.044 | 0.441 | 0.08 |
| Isolation Forest | 95.0 | 0.054 | 0.273 | 0.09 |
| Isolation Forest | 97.5 | 0.069 | 0.173 | 0.098 |
| Isolation Forest | 99.0 | 0.129 | 0.13 | 0.13 |
| Isolation Forest | 99.5 | 0.189 | 0.095 | 0.127 |
| z-score | 90.0 | 0.027 | 0.273 | 0.049 |
| z-score | 95.0 | 0.042 | 0.211 | 0.07 |
| z-score | 97.5 | 0.062 | 0.155 | 0.088 |
| z-score | 99.0 | 0.097 | 0.098 | 0.097 |
| z-score | 99.5 | 0.144 | 0.073 | 0.097 |



![o1_threshold](figures/o1_threshold.png)

A lower threshold finds more anomalies but marks many normal days (LOF at the 95th percentile: recall
0.76, precision 0.15); a higher threshold marks fewer but more certain days.
**Choice: the 99th percentile** (top 1%, about 133 station-days per method),
where precision and recall are balanced (LOF: 0.51 / 0.52) and the number of days
can still be checked one by one. The 95th percentile of the exercise would mark about 663 days,
most of them ordinary winter days.

**Is the 99th percentile only chosen because 1% was injected?** Two checks separate the method choice from the
threshold. (1) The evaluation is repeated with 0.5%, 1%, 2% injected
anomalies:


| method | PR-AUC at 0.5% | PR-AUC at 1.0% | PR-AUC at 2.0% |
|---|---|---|---|
| KNN | 0.212 | 0.203 | 0.251 |
| LOF | 0.505 | 0.48 | 0.522 |
| K-Means | 0.08 | 0.098 | 0.117 |
| Mahalanobis | 0.354 | 0.348 | 0.41 |
| One-class SVM | 0.245 | 0.225 | 0.262 |
| Isolation Forest | 0.034 | 0.071 | 0.081 |
| z-score | 0.067 | 0.059 | 0.074 |




| method | best percentile at 0.5% | best percentile at 1.0% | best percentile at 2.0% |
|---|---|---|---|
| KNN | 99.5 | 99.0 | 99.0 |
| LOF | 99.5 | 99.0 | 98.0 |
| K-Means | 99.0 | 99.0 | 99.0 |
| Mahalanobis | 99.5 | 99.5 | 99.0 |
| One-class SVM | 99.5 | 99.0 | 99.0 |
| Isolation Forest | 99.5 | 99.5 | 97.0 |
| z-score | 99.5 | 99.0 | 97.0 |


The ranking of the methods does not change: LOF is the best method for every share, while the percentile with the highest F1 follows the injected share (LOF:
99.5 → 99 → 98). So the *method* is independent of the injection, and the *threshold*
cannot be learned from injected data – it has to be decided from the real data. (2) An estimate from the real data
alone: the common LOF limit 1.5 (LOF ≈ 1 means as dense as the neighbours) is exceeded by 68 station-days
(0.51%):


| lof_above | days | pct |
|---|---|---|
| 1.5 | 68 | 0.513 |
| 2.0 | 2 | 0.015 |


The real data therefore contains about 0.5–1% clear outliers. The 99th percentile (LOF ≥ 1.40) agrees with
this and is slightly inclusive, which suits a screening step whose alarms are checked afterwards.

### 1.11 Comparison and final decision
Best setting of every method at the 99th percentile:


| method | variant | parameter | precision | recall | f1 | f1_std | pr_auc | roc_auc |
|---|---|---|---|---|---|---|---|---|
| KNN | euclidean, mean | 3.0 | 0.261 | 0.263 | 0.262 | 0.022 | 0.239 | 0.875 |
| LOF | - | 10.0 | 0.512 | 0.516 | 0.514 | 0.016 | 0.493 | 0.929 |
| K-Means | - | 10.0 | 0.149 | 0.15 | 0.15 | 0.027 | 0.107 | 0.775 |
| Mahalanobis | classic, log values | 0.0 | 0.321 | 0.323 | 0.322 | 0.007 | 0.348 | 0.908 |
| One-class SVM | nu=0.05 | 1.0 | 0.286 | 0.288 | 0.287 | 0.019 | 0.261 | 0.884 |
| Isolation Forest | trees=300 | 8192.0 | 0.129 | 0.13 | 0.13 | 0.035 | 0.078 | 0.821 |
| z-score | - | 0.0 | 0.097 | 0.098 | 0.097 | 0.007 | 0.062 | 0.685 |


Recall of every method by type of injected anomaly and by changed pollutant (gain error and sensor at zero):


| type | KNN | LOF | K-Means | Mahalanobis | One-class SVM | Isolation Forest | z-score |
|---|---|---|---|---|---|---|---|
| PM2.5 > PM10 | 0.242 | 0.644 | 0.114 | 0.053 | 0.265 | 0.091 | 0.068 |
| gain error | 0.385 | 0.467 | 0.281 | 0.289 | 0.415 | 0.252 | 0.215 |
| sensor at zero | 0.159 | 0.439 | 0.053 | 0.629 | 0.182 | 0.045 | 0.008 |




| pollutant | KNN | LOF | K-Means | Mahalanobis | One-class SVM | Isolation Forest | z-score |
|---|---|---|---|---|---|---|---|
| CO | 0.109 | 0.174 | 0.065 | 0.043 | 0.13 | 0.087 | 0.043 |
| NO2 | 0.256 | 0.385 | 0.205 | 0.513 | 0.282 | 0.128 | 0.154 |
| O3 | 0.31 | 0.405 | 0.262 | 0.476 | 0.333 | 0.238 | 0.19 |
| PM10 | 0.404 | 0.75 | 0.25 | 0.885 | 0.442 | 0.212 | 0.135 |
| PM2_5 | 0.4 | 0.756 | 0.178 | 0.711 | 0.444 | 0.156 | 0.133 |
| SO2 | 0.14 | 0.186 | 0.047 | 0.047 | 0.14 | 0.07 | 0.023 |


The methods see different anomalies. **LOF** finds the impossible PM2.5 > PM10 best (recall
0.64): the two values stay high together, i.e. along the PM10–PM2.5 correlation, so the Mahalanobis
distance hardly grows (recall 0.05), while LOF sees that such a ratio is locally
rare. **Mahalanobis** finds the sensor at zero best (0.63): on log values a zero lies far below every
usual value, while the univariate z-score almost never sees it (0.01), because a
low value is never extreme in right-skewed data. Errors in CO and SO2 are hard for every method: these pollutants
already vary strongly between stations (SO2 near the power plants, CO from heating).

**Threshold-free check.** Is the result an effect of the 99th-percentile threshold? For every method the setting
chosen by F1 is compared with the setting that has the highest PR-AUC:


| method | f1_variant | f1_param | f1 | pr_auc | roc_auc | pr_auc_variant | pr_auc_param | best_pr_auc | same_choice |
|---|---|---|---|---|---|---|---|---|---|
| KNN | euclidean, mean | 3.0 | 0.262 | 0.239 | 0.875 | euclidean, mean | 3.0 | 0.239 | True |
| LOF | - | 10.0 | 0.514 | 0.493 | 0.929 | - | 10.0 | 0.493 | True |
| K-Means | - | 10.0 | 0.15 | 0.107 | 0.775 | - | 10.0 | 0.107 | True |
| Mahalanobis | classic, log values | 0.0 | 0.322 | 0.348 | 0.908 | classic, log values | 0.0 | 0.348 | True |
| One-class SVM | nu=0.05 | 1.0 | 0.287 | 0.261 | 0.884 | nu=0.05 | 1.0 | 0.261 | True |
| Isolation Forest | trees=300 | 8192.0 | 0.13 | 0.078 | 0.821 | trees=300 | 8192.0 | 0.078 | True |
| z-score | - | 0.0 | 0.097 | 0.062 | 0.685 | - | 0.0 | 0.062 | True |


PR-AUC chooses **the same setting for every method** and ranks the methods **in the same order** as F1 (LOF > Mahalanobis > One-class SVM > KNN > K-Means > Isolation Forest > z-score; a random score would get 0.01). The decision therefore does not depend on the chosen threshold. ROC-AUC gives the same picture but squeezes the methods into a narrow range (0.68–0.93) because of the many normal days, which is why PR-AUC is the more useful threshold-free measure here.

**How to combine the methods.** Because the methods are complementary, four combination rules are evaluated on the
same injections:


| rule | flagged_pct | precision | recall | f1 | f1_std |
|---|---|---|---|---|---|
| LOF only | 1.0 | 0.512 | 0.516 | 0.514 | 0.016 |
| LOF or Mahalanobis | 1.717 | 0.359 | 0.622 | 0.455 | 0.012 |
| ≥ 2 of 5 methods | 1.271 | 0.305 | 0.391 | 0.343 | 0.028 |
| ≥ 3 of 5 methods | 0.709 | 0.35 | 0.251 | 0.292 | 0.024 |




| rule | gain error | sensor at zero | PM2.5 > PM10 |
|---|---|---|---|
| LOF only | 0.467 | 0.439 | 0.644 |
| LOF or Mahalanobis | 0.541 | 0.682 | 0.644 |
| ≥ 2 of 5 methods | 0.481 | 0.424 | 0.265 |
| ≥ 3 of 5 methods | 0.378 | 0.159 | 0.212 |


Majority voting is clearly worse (≥ 3 of 5 methods: F1 0.292): the weaker methods outvote LOF on the
anomalies that only LOF finds (PM2.5 > PM10 recall 0.21). LOF or
Mahalanobis finds the most anomalies (recall 0.62, sensor at zero
0.68) but marks 1.7% of the days with a
lower precision (0.36).

**Final decision.** Ranking of the single methods by F1:
LOF 0.514, Mahalanobis 0.322, One-class SVM 0.287, KNN 0.262, K-Means 0.150, Isolation Forest 0.130, z-score 0.097.
- **Point anomaly = LOF only** (highest F1 of all rules: 0.514): LOF is the best method for
  2 of the 3 types (gain error, PM2.5 > PM10), its relative density fits data in which
  every station has its own level, and it is stable between the injections.
- If finding as many faults as possible matters more than false alarms (e.g. a data-quality check before an
  analysis), **LOF or Mahalanobis** is the better rule, because Mahalanobis adds the zero readings.
- K-Means and the univariate z-score are the weakest and are not needed for the decision; the comparison method
  Isolation Forest is also clearly weaker than LOF (1.8).

### 1.12 Point anomalies in the real data
The five methods run with their chosen settings on the 13,266 real station-days (no injected points):

![o1_detected_pca](figures/o1_detected_pca.png)

Number of methods that flag the same day, and the overlap of every pair of methods:


| n_methods | days |
|---|---|
| 0 | 12884 |
| 1 | 221 |
| 2 | 80 |
| 3 | 48 |
| 4 | 25 |
| 5 | 8 |




| pair | common | jaccard |
|---|---|---|
| KNN & LOF | 49 | 0.226 |
| KNN & K-Means | 68 | 0.343 |
| KNN & Mahalanobis | 19 | 0.077 |
| KNN & One-class SVM | 100 | 0.602 |
| LOF & K-Means | 25 | 0.104 |
| LOF & Mahalanobis | 24 | 0.099 |
| LOF & One-class SVM | 52 | 0.243 |
| K-Means & Mahalanobis | 31 | 0.132 |
| K-Means & One-class SVM | 59 | 0.285 |
| Mahalanobis & One-class SVM | 27 | 0.113 |


The methods agree only partly, because they define "different" differently (far away, less dense, far from a
centroid, against the correlation, outside a boundary). The final decision (LOF only) gives **133 point
anomalies**; 86 of them have no pollutant with \|z\| > 3, so they are anomalies only because of
the combination of the pollutants and a univariate rule would not find them.

Per station (share of its days) and the pollutant with the largest \|z\| on these days:


| station_id | outlier_days | days | pct |
|---|---|---|---|
| XK0001A | 15 | 1253 | 1.197 |
| XK0002A | 16 | 1314 | 1.218 |
| XK0003A | 8 | 1369 | 0.584 |
| XK0004A | 16 | 1345 | 1.19 |
| XK0005A | 5 | 1320 | 0.379 |
| XK0006A | 12 | 1310 | 0.916 |
| XK0008A | 11 | 1188 | 0.926 |
| XK0009A | 6 | 998 | 0.601 |
| XK0010A | 6 | 1067 | 0.562 |
| XK0011A | 9 | 1112 | 0.809 |
| XK0012A | 29 | 990 | 2.929 |




| driver | outlier_days |
|---|---|
| CO | 29 |
| PM10 | 26 |
| SO2 | 26 |
| O3 | 24 |
| NO2 | 21 |
| PM2_5 | 7 |


Dates on which the point anomalies appear at several stations at once:


| date | stations | PM10 | PM2_5 | pm25_pm10_ratio | main_driver |
|---|---|---|---|---|---|
| 2020-03-28 | 5 | 112.026 | 58.161 | 0.526 | PM10 |
| 2020-05-15 | 5 | 79.341 | 19.504 | 0.249 | PM10 |
| 2020-03-27 | 4 | 122.156 | 58.113 | 0.475 | PM10 |
| 2020-03-20 | 3 | 56.239 | 41.104 | 0.734 | O3 |
| 2020-03-29 | 3 | 79.347 | 45.858 | 0.57 | PM10 |
| 2021-02-17 | 3 | 80.528 | 75.41 | 0.926 | PM2_5 |
| 2021-08-17 | 3 | 31.563 | 17.584 | 0.563 | O3 |
| 2020-04-10 | 2 | 43.348 | 28.575 | 0.656 | O3 |
| 2021-06-26 | 2 | 25.21 | 8.792 | 0.349 | NO2 |
| 2021-09-18 | 2 | 7.824 | 5.319 | 0.756 | SO2 |

*… 2 more rows in the CSV.*


The largest episode is **2020-03-28**: 5 stations at once, mean PM10 112 µg/m³ with a PM2.5/PM10 ratio of only 0.53 (median of all station-days: 0.72). Many stations together and a low share of fine particles is the pattern of transported coarse dust, not of local smoke from heating (which has a high ratio); such a day is a real event, not a sensor error. **External check:** the episode is documented in the literature as an exceptional incursion of mineral dust from Central Asia (Aralkum desert) over southern Europe on 27–30 March 2020, traced with the Copernicus CAMS dust forecasts ([Tositti et al., 2022, Atmos. Chem. Phys. 22, 4047](https://acp.copernicus.org/articles/22/4047/2022/)); the detection without any labels found exactly these days.

The strongest point anomalies (most methods first, then by LOF; all in `tables/o1_top_outliers.csv`):


| station_id | date | PM10 | PM2_5 | NO2 | O3 | SO2 | CO | driver | driver_z | n_methods | score_lof |
|---|---|---|---|---|---|---|---|---|---|---|---|
| XK0001A | 2020-03-27 | 138.98 | 61.76 | 8.96 | 76.92 | 11.8 | 3.68 | PM10 | 5.97 | 5 | 1.96 |
| XK0001A | 2020-03-28 | 125.87 | 60.16 | 14.4 | 61.17 | 12.84 | 3.91 | PM10 | 5.29 | 5 | 1.92 |
| XK0004A | 2020-05-15 | 69.98 | 18.54 | 21.9 | 23.9 | 98.59 | 0.31 | SO2 | 9.71 | 5 | 1.87 |
| XK0002A | 2020-05-15 | 104.31 | 22.46 | 20.49 | 55.95 | 10.42 | 1.82 | PM10 | 4.17 | 5 | 1.83 |
| XK0001A | 2020-05-15 | 83.42 | 20.35 | 9.81 | 67.85 | 9.61 | 0.47 | PM10 | 3.08 | 5 | 1.79 |
| XK0012A | 2021-11-13 | 102.64 | 70.48 | 1.08 | 16.26 | 5.0 | 2.01 | PM10 | 4.08 | 5 | 1.55 |
| XK0004A | 2020-05-14 | 41.14 | 11.55 | 23.23 | 14.32 | 109.87 | 0.33 | SO2 | 10.96 | 5 | 1.5 |
| XK0004A | 2020-06-05 | 15.87 | 6.89 | 22.12 | 14.73 | 111.41 | 0.21 | SO2 | 11.12 | 5 | 1.48 |
| XK0010A | 2023-07-26 | 27.03 | 7.51 | 5.94 | 106.44 | 37.75 | 0.07 | SO2 | 3.02 | 4 | 2.02 |
| XK0010A | 2023-07-27 | 4.17 | 3.4 | 5.26 | 90.12 | 44.82 | 0.07 | SO2 | 3.8 | 4 | 2.01 |
| XK0004A | 2020-03-28 | 131.16 | 56.47 | 20.8 | 59.86 | 41.79 | 0.09 | PM10 | 5.57 | 4 | 1.97 |
| XK0002A | 2021-08-17 | 42.68 | 22.6 | 28.49 | 78.08 | 14.1 | 5.55 | CO | 6.24 | 4 | 1.95 |
| XK0001A | 2022-01-14 | 97.58 | 86.64 | 61.51 | 14.35 | 3.3 | 5.21 | CO | 5.79 | 4 | 1.88 |
| XK0004A | 2020-05-16 | 57.65 | 26.98 | 22.45 | 11.13 | 115.58 | 0.36 | SO2 | 11.58 | 4 | 1.87 |
| XK0002A | 2020-01-11 | 94.49 | 70.88 | 52.58 | 13.56 | 18.72 | 0.0 | PM10 | 3.65 | 4 | 1.86 |


The list contains both kinds of outliers: **real events** (regional dust and winter smog days on several stations at
once; SO2 episodes at a single station, e.g. Mitrovica in May 2020, while NO2 and CO stay normal, which points to one
local source) and **suspicious values** (e.g. very high daily CO at a station while the particles are moderate), which
need a check of the instrument. This is why the anomalies are only flagged and not removed.


## 2. Contextual anomalies

A **contextual anomaly** is a value that is anomalous only in its context (lecture: 20 °C is normal in May but not in
January). The lecture separates **contextual attributes**, which define the context, from **behavioural attributes**,
whose values are judged. Here the behavioural attributes are the six daily means of section 1, and four contextual
attributes are tested: the **station** (every station has its own sources and level), the **month** (heating season,
sunshine for O3), the **day type** (weekday or weekend, because of traffic) and the **regional level of the day**
(the other stations on the same date, a proxy for the weather). A day with summer values in January, or with the values
of an industrial station at a background station, is globally normal, so the point methods of section 1 cannot see it.

### 2.1 Method: remove the context, then detect
1. **Context profile:** for every context group (e.g. station XK0001A in January) the median and the MAD of
   log(1 + value) of every pollutant: what is usual for that station in that month. The log makes the skewed values
   more symmetric; the median and the MAD are not pulled by the outliers of the group.
2. **Residual:** every value becomes a robust z-score within its group, (log value − median) / (1.4826 · MAD), i.e.
   how unusual it is *for its context*.
3. **Detection on the residuals** with two methods: the **contextual robust z-score** (largest \|residual\| of the
   day, statistical, one pollutant at a time) and **LOF on the residual vectors** (the best point method of section
   1, all pollutants together), with the same 99th-percentile threshold.

**Regional level (weather proxy).** The data set contains no meteorological data, but the weather – wind, thermal
inversion, rain, transported dust – moves all stations of Kosovo together. For the context "station × month + regional level" every log value
is first compared with the mean log value of the *other* stations on the same day (at least three); the residual of
this difference within the station × month group shows what is special about the station on that day, after the
weather of the day has been taken out. Real meteorological data (e.g. ERA5 reanalysis) would be the next step.

The context is the main parameter, from none to the richest: **none**, **station**, **station × season**, **station × month**, **station × month × day type**, **station × month + regional level**; for LOF also
n_neighbors (10, 20, 50, 100).

### 2.2 Evaluation with injected contextual anomalies
As in section 1, 1% known anomalies are added to a copy of the data, now of two
contextual types: **wrong season** (the real values of the same station from a day 150–215 days away, e.g. summer
values in winter) and **wrong station** (the real values of another station on the same date). Every injected day is
a real day, so its values are normal for the data set as a whole.

Contextual robust z-score, by context:


| context | precision | recall | f1 | f1_std | pr_auc | roc_auc |
|---|---|---|---|---|---|---|
| none | 0.005 | 0.005 | 0.005 | 0.004 | 0.01 | 0.498 |
| station | 0.037 | 0.038 | 0.037 | 0.013 | 0.019 | 0.585 |
| station × season | 0.095 | 0.095 | 0.095 | 0.023 | 0.051 | 0.753 |
| station × month | 0.092 | 0.093 | 0.092 | 0.024 | 0.068 | 0.8 |
| station × month × day type | 0.107 | 0.108 | 0.107 | 0.026 | 0.063 | 0.792 |
| station × month + regional level | 0.147 | 0.148 | 0.147 | 0.024 | 0.093 | 0.852 |


LOF on the residuals, F1 by n_neighbors (rows) and context (columns):


| param | none | station | station × season | station × month | station × month × day type | station × month + regional level |
|---|---|---|---|---|---|---|
| 10 | 0.002 | 0.105 | 0.165 | 0.205 | 0.16 | 0.267 |
| 20 | 0.0 | 0.097 | 0.16 | 0.202 | 0.165 | 0.285 |
| 50 | 0.002 | 0.092 | 0.132 | 0.182 | 0.16 | 0.3 |
| 100 | 0.005 | 0.08 | 0.13 | 0.18 | 0.167 | 0.297 |


The same for the threshold-free PR-AUC (a random score gets ≈ 0.01):


| param | none | station | station × season | station × month | station × month × day type | station × month + regional level |
|---|---|---|---|---|---|---|
| 10 | 0.008 | 0.046 | 0.114 | 0.132 | 0.1 | 0.188 |
| 20 | 0.009 | 0.047 | 0.118 | 0.132 | 0.098 | 0.222 |
| 50 | 0.009 | 0.045 | 0.102 | 0.121 | 0.096 | 0.229 |
| 100 | 0.009 | 0.038 | 0.096 | 0.123 | 0.096 | 0.228 |



![o2_context_f1](figures/o2_context_f1.png)

**Without context both methods find nothing** (best recall of any global setting: wrong season 0.005,
wrong station 0.010; the global robust z-score has ROC-AUC 0.50 and PR-AUC
0.010, exactly the values of a random score): this confirms the lecture – a contextual anomaly cannot be
detected by looking at the values alone. Every contextual attribute is then judged by what it adds (best F1 of LOF):
- **station** (0.105) and **month** (station × month 0.205) are the basis:
  every station and every season has its own normal level;
- **day type** (0.167) adds nothing:
  the weekday/weekend difference is small in daily means, and splitting every group in two leaves fewer days to
  estimate what is usual;
- the **regional level** (0.300) helps most: a large part of the day-to-day variation is weather that
  all stations share, and once it is removed, a day that does not belong to its station stands out clearly.

LOF on the residuals is clearly better than the robust z-score (F1 0.300 vs 0.147),
because a wrong day changes several pollutants at once only a little, and LOF sees the whole vector while the robust
z-score sees one pollutant at a time. Recall of the best setting of each method by type:


| context | method | param | wrong season | wrong station |
|---|---|---|---|---|
| station × month + regional level | LOF | 50 | 0.423 | 0.177 |
| station × month + regional level | robust z | 0 | 0.254 | 0.04 |


**Choice: LOF on the residuals, context station × month + regional level, n_neighbors = 50** (F1 = 0.300, PR-AUC =
0.229, 23× a random score). The highest PR-AUC is reached by
LOF, context station × month + regional level, n_neighbors = 50 (0.229),
the same context, so the threshold-free measure confirms the choice. The F1 stays lower than for the point anomalies, because a real day
from another month or station is often similar to a normal day of the right context (e.g. April and May, or two
background stations); only clearly different contexts are found.

### 2.3 Contextual anomalies in the real data
The chosen setting marks **133 station-days**; **119** of them are *not* point anomalies of
section 1, so the context adds anomalies that the global methods do not see. Regional events (e.g. the dust of March
2020, which raised all stations together) are *not* contextual anomalies here, because the regional level removes them.

![o2_value_vs_usual](figures/o2_value_vs_usual.png)

76 of the 133 days are **lower** than expected for their context, the others higher. The most frequent
pollutant is shown below, and the most anomalies fall in month 7 (23 days):


| context_driver | days |
|---|---|
| O3 | 41 |
| PM2_5 | 24 |
| CO | 20 |
| NO2 | 19 |
| SO2 | 16 |
| PM10 | 13 |




| month | days |
|---|---|
| 1 | 13 |
| 2 | 16 |
| 3 | 6 |
| 4 | 3 |
| 5 | 6 |
| 6 | 11 |
| 7 | 23 |
| 8 | 18 |
| 9 | 14 |
| 10 | 8 |
| 11 | 4 |
| 12 | 11 |


Station-pollutant-months with three or more contextual anomalies (`tables/o2_repeated_anomalies.csv`):


| station_id | context_driver | month | days | share_low |
|---|---|---|---|---|
| XK0011A | O3 | 2023-06 | 6 | 1.0 |
| XK0012A | PM2_5 | 2023-08 | 4 | 1.0 |
| XK0012A | O3 | 2023-09 | 4 | 0.0 |
| XK0011A | O3 | 2023-07 | 3 | 1.0 |
| XK0012A | NO2 | 2021-12 | 3 | 1.0 |
| XK0012A | O3 | 2024-02 | 3 | 0.0 |
| XK0008A | NO2 | 2024-03 | 3 | 1.0 |
| XK0008A | PM2_5 | 2021-07 | 3 | 0.0 |


The anomalies are not spread at random: 8 station-pollutant-months have three or more contextual anomalies, the most 6 days of O3 at XK0011A in 2023-06 (100% of them lower than usual). Several unusual days of the same pollutant at the same station in a row are typical of an instrument problem (e.g. an O3 analyzer that measures too low for weeks), not of a single real event.

The strongest contextual anomalies that are not point anomalies (`tables/o2_top_contextual.csv`; the usual value is
what is expected for the station, the month and the regional level of that day):


| station_id | date | context_driver | value | usual_value | context_residual | score_contextual |
|---|---|---|---|---|---|---|
| XK0011A | 2023-07-09 | O3 | 5.68 | 66.27 | -25.42 | 4.15 |
| XK0008A | 2021-07-17 | PM2_5 | 34.03 | 9.2 | 8.1 | 3.21 |
| XK0011A | 2023-07-01 | O3 | 9.18 | 52.16 | -18.2 | 2.77 |
| XK0011A | 2023-07-02 | O3 | 8.95 | 47.87 | -17.52 | 2.75 |
| XK0012A | 2023-08-16 | O3 | 76.89 | 30.13 | 7.96 | 2.65 |
| XK0012A | 2023-08-02 | PM2_5 | 1.52 | 6.98 | -5.64 | 2.49 |
| XK0012A | 2023-08-15 | O3 | 93.04 | 43.32 | 6.53 | 2.48 |
| XK0011A | 2023-07-26 | SO2 | 1.81 | 15.22 | -9.19 | 2.44 |
| XK0009A | 2023-07-02 | O3 | 72.14 | 39.35 | 5.63 | 2.26 |
| XK0012A | 2023-08-14 | SO2 | 1.97 | 20.12 | -5.32 | 2.25 |
| XK0011A | 2023-08-16 | O3 | 7.49 | 51.92 | -11.56 | 2.23 |
| XK0012A | 2023-08-12 | SO2 | 3.03 | 21.1 | -4.62 | 2.22 |


Two kinds stand out. **Too low for the context:** e.g. O3 of a few µg/m³ on a summer day when about 50–65 µg/m³ is
expected, or SO2 near zero at a station that usually measures 15–20 µg/m³. A low value is never a global outlier, but it
is a typical sign of an analyzer that stopped working properly (or a real, very clean day). **Too high for the
context:** e.g. PM2.5 or O3 several times what the station and the other stations of the day suggest, which points to a
local source (a fire, a local emission). Both kinds are flagged for a check, not removed.


## 3. Collective anomalies in the hourly series

A **collective anomaly** is a sequence of related values that is anomalous together, while the single values may look
normal (lecture: the flat segment in an ECG). It needs sequential data, so this section uses the **hourly series** of
every station and pollutant (93 series, 3,697,899 measured hours that passed the cleaning of phase I)
instead of the station-days. Three typical faults of an air-quality analyzer are searched, each with a detector that
fits its shape:

| Fault | Shape in the series | Detector (score) | Parameter |
|---|---|---|---|
| isolated spike | one value jumps up and falls straight back | min(v − previous, v − next) / robust std of the hourly changes | threshold t |
| stuck sensor | the same value repeated hour after hour (a flat line) | length of the run of identical values | minimum length L |
| drift | the station slowly moves away from the others | shift of the last W days against the previous 60 days, relative to the other stations, as a robust z-score | window W, threshold t |

The spike score takes the *smaller* of the two jumps, so the start of a real episode (a rise that is not followed by a
fall) gets a low score; dividing by the robust spread of the hourly changes (1.4826 · MAD) makes quiet and busy series
comparable. For the stuck sensor, runs of 0 are ignored for CO, O3, SO2, NO, which
can really stay below the detection limit in clean air (the same rule as phase I). For the drift the other stations
are the reference: the regional weather moves all stations together and cancels out.

### 3.1 Evaluation with injected faults
Every detector is evaluated with injected faults of its own type (3 seeds): spikes in
0.1% of the hours (value × 3–6), 200
frozen runs of 3–24 hours, and 30 drifts in which a series
grows to 2× its value over 30 days. For the faults that last several points,
precision is counted on points and recall on events (one alarm is enough to find a frozen or drifting sensor).

Isolated spike:


| param | precision | recall | f1 | f1_std |
|---|---|---|---|---|
| t = 10 | 0.116 | 0.656 | 0.198 | 0.001 |
| t = 20 | 0.233 | 0.434 | 0.304 | 0.003 |
| t = 30 | 0.324 | 0.296 | 0.31 | 0.005 |
| t = 50 | 0.493 | 0.159 | 0.24 | 0.009 |
| t = 80 | 0.665 | 0.074 | 0.134 | 0.005 |


Stuck sensor:


| param | precision | recall | f1 | f1_std |
|---|---|---|---|---|
| L = 3 h | 0.579 | 1.0 | 0.733 | 0.005 |
| L = 4 h | 0.679 | 0.935 | 0.786 | 0.002 |
| L = 6 h | 0.779 | 0.785 | 0.782 | 0.007 |
| L = 12 h | 0.93 | 0.462 | 0.617 | 0.022 |


Drift:


| param | precision | recall | f1 | f1_std |
|---|---|---|---|---|
| W = 3 d, t = 3 | 0.014 | 0.411 | 0.028 | 0.007 |
| W = 3 d, t = 4 | 0.011 | 0.167 | 0.02 | 0.008 |
| W = 3 d, t = 5 | 0.008 | 0.056 | 0.014 | 0.014 |
| W = 7 d, t = 3 | 0.016 | 0.322 | 0.03 | 0.01 |
| W = 7 d, t = 4 | 0.011 | 0.144 | 0.019 | 0.004 |
| W = 7 d, t = 5 | 0.01 | 0.067 | 0.016 | 0.009 |
| W = 14 d, t = 3 | 0.013 | 0.267 | 0.025 | 0.009 |
| W = 14 d, t = 4 | 0.011 | 0.122 | 0.019 | 0.002 |
| W = 14 d, t = 5 | 0.009 | 0.044 | 0.011 | 0.014 |



![o3_evaluation](figures/o3_evaluation.png)

- **Stuck sensor** is found reliably: with L = 3 h every run is found but short natural repeats
  also count; longer L misses the short faults. **Choice: L = 4 h** (F1 = 0.786).
- **Spike:** a low threshold finds most spikes but also many short natural peaks (a passing truck, a plume from a
  chimney); a high threshold is precise but misses the smaller spikes. **Choice: t = 30** (F1 =
  0.310); the injected spikes are only 0.1% of the hours, so even a few hundred natural
  peaks lower the precision.
- **Drift is not detectable** with this data: the best setting (W = 7 d, t = 3) finds 32% of the
  drifts, but 98% of its alarms are false. A slow change up to ×2 in a month
  is within the natural day-to-day differences between stations. In practice drift is found with a reference
  instrument at the same place or with regular calibration checks; the detector is therefore **not used** for flags,
  and drift remains a limitation of the analysis.

### 3.2 Check against the rules of phase I (real labels)
Phase I removed 473 hours as spikes and 3171 hours as
stuck with fixed rules. Running the statistical detectors on the raw values of these hours shows whether both
approaches agree on real faults:


| fault | phase1_hours | found_again | share_found | flags_on_kept_hours |
|---|---|---|---|---|
| spike | 473 | 258 | 0.545 | 2248 |
| stuck sensor | 3171 | 3171 | 1.0 | 222 |


The stuck detector finds **100%** of the stuck hours of phase I again, the spike
detector 55% of the spikes: phase I used one threshold per pollutant (P99.9 of the
changes), the detector one per series, so small spikes in very variable series are judged differently. The agreement
on real faults supports both the rules of phase I and the detectors.

### 3.3 Temporal anomalies in the real (cleaned) data
After the cleaning of phase I the detectors still find **2,303 spike hours** and **1,093 stuck
hours** (`data/gold/anomalies_temporal.parquet`):


| pollutant | spike_hours | stuck_hours | hours | spikes_per_1000h |
|---|---|---|---|---|
| CO | 394 | 93 | 477842 | 0.825 |
| NO | 900 | 4 | 397815 | 2.262 |
| NO2 | 109 | 861 | 433861 | 0.251 |
| NOx | 39 | 99 | 404440 | 0.096 |
| PM10 | 90 | 5 | 531247 | 0.169 |
| PM2_5 | 8 | 5 | 531393 | 0.015 |
| SO2 | 763 | 26 | 470896 | 1.62 |



![o3_examples](figures/o3_examples.png)

The strongest spikes:


| station_id | pollutant | ts_utc | v | spike_score |
|---|---|---|---|---|
| XK0009A | SO2 | 2020-07-25 15:00:00+00:00 | 437.7 | 637.7 |
| XK0010A | NO | 2021-11-02 10:00:00+00:00 | 133.1 | 345.4 |
| XK0008A | SO2 | 2021-03-12 10:00:00+00:00 | 198.7 | 323.0 |
| XK0012A | NO | 2020-02-04 20:00:00+00:00 | 132.6 | 270.0 |
| XK0012A | CO | 2020-04-28 13:00:00+00:00 | 14.5 | 261.1 |
| XK0007A | NO2 | 2022-03-25 15:00:00+00:00 | 83.9 | 226.7 |
| XK0011A | SO2 | 2024-08-08 10:00:00+00:00 | 193.4 | 215.5 |
| XK0010A | SO2 | 2020-07-01 10:00:00+00:00 | 115.5 | 178.0 |
| XK0008A | SO2 | 2019-07-08 09:00:00+00:00 | 97.4 | 175.0 |
| XK0012A | NO | 2023-12-19 16:00:00+00:00 | 105.7 | 172.7 |


Spikes are most frequent for NO, SO2 and CO, the pollutants of local sources: a plume from a chimney or the power plant
(SO2) or traffic near the analyzer (NO, CO) can raise a single hour; such hours may be real short events or faults and
need a look at the neighbouring stations. Of the stuck hours, 962 are runs of 0, mostly NO2 at
Brezovica (XK0007A), a remote mountain station. 870 of these zeros exist only because phase I
set small negative readings to 0 (`zero_negative`): the analyzer was measuring noise around zero, i.e. NO2 at the
detection limit, which after the conversion looks like a frozen line. They are therefore low-concentration periods
rather than frozen sensors, and the phase-I rule "0 is not plausible for NO2" is too strict for such a clean station.
The non-zero runs (e.g. CO at Palaj, XK0010A, in 2024) are more likely real frozen values. All of them are flagged,
none is removed.


## 4. Summary: catalogue of all anomalies

Every anomaly type was detected with the representation and the method that fit it, and every choice was checked with
injected anomalies of that type. The overview of the chosen methods (`tables/o4_methods_overview.csv`):


| type | representation | method | precision | recall | f1 |
|---|---|---|---|---|---|
| point | station-day (6 daily means) | LOF + Mahalanobis + KNN + K-Means + SVM, rule: LOF only | 0.512 | 0.516 | 0.514 |
| contextual | station-day minus the station × month profile | LOF on residuals, context station × month + regional level, k = 50 | 0.299 | 0.301 | 0.3 |
| spike | hourly series | isolated spike, t = 30 | 0.324 | 0.296 | 0.31 |
| stuck sensor | hourly series | constant non-zero run, L = 4 h | 0.679 | 0.935 | 0.786 |
| drift | daily series vs other stations | shift of the recent days, W = 7 d, t = 3 | 0.016 | 0.322 | 0.03 |


The F1 values are not comparable between the types (different data and different injected faults), but they show how
reliably each type can be detected: stuck sensors very well, point anomalies well, spikes and contextual anomalies
partly, drift not.

### 4.1 One catalogue
All results are combined into one catalogue (`data/gold/anomaly_catalogue.parquet`): **2,260 station-days**
have at least one anomaly, 46 of them more than one type.


| type | station_days |
|---|---|
| point | 133 |
| contextual | 133 |
| spike | 1885 |
| stuck sensor | 160 |




| types | station_days |
|---|---|
| spike | 1853 |
| stuck sensor | 152 |
| contextual | 111 |
| point | 98 |
| point + spike | 21 |
| point + contextual | 10 |
| contextual + spike | 6 |
| spike + stuck sensor | 3 |
| point + contextual + stuck sensor | 3 |
| point + contextual + spike | 1 |
| contextual + spike + stuck sensor | 1 |
| contextual + stuck sensor | 1 |


The types overlap little: each representation finds its own anomalies, which is why all of them are needed to find
"any" anomaly. Spikes are the most frequent (1,885 station-days) because a single hour is enough.

### 4.2 Where and when

![o4_timeline](figures/o4_timeline.png)


![o4_station_type](figures/o4_station_type.png)



| year | point | contextual | spike | stuck sensor |
|---|---|---|---|---|
| 2019 | 2 | 1 | 147 | 3 |
| 2020 | 56 | 24 | 639 | 8 |
| 2021 | 36 | 27 | 320 | 6 |
| 2022 | 8 | 12 | 337 | 1 |
| 2023 | 12 | 46 | 196 | 5 |
| 2024 | 19 | 23 | 246 | 137 |


Point anomalies are most frequent in 2020 (56 station-days, among them the dust
episode of March 2020 and the SO2 episode in Mitrovica in May 2020, section 1.12). The stuck-sensor alarms
are concentrated at Brezovica (XK0007A, NO2 at zero) and Palaj (XK0010A), which shows that a few instruments cause
most of the technical faults.

### 4.3 Decisions of the anomaly detection
| Decision | Reason |
|---|---|
| Three types of anomalies (point, contextual, collective) with their own representation | the lecture's structure of anomalies; one representation cannot show all types |
| Every choice evaluated with injected anomalies of its type (3 seeds) | the real data has no labels; injection gives precision, recall and F1 |
| Point anomalies: LOF, threshold 99th percentile; Mahalanobis as an optional addition | best F1 of all methods and combination rules; Mahalanobis adds the zero readings |
| Majority voting is not used | the weaker methods outvote LOF (lower F1) |
| Isolation Forest only as a comparison | not in the lectures and clearly weaker than LOF on this data |
| Threshold: 99th percentile | the method ranking does not depend on the injected share; the real data has ≈ 0.5–1% clear outliers (LOF > 1.5) |
| Contextual anomalies: LOF on the residuals of the station × month profile after removing the regional level of the day | without context the F1 is ≈ 0; the regional level (weather proxy) gives the best context |
| Temporal anomalies: isolated-spike and stuck-sensor detectors; drift not flagged | drift cannot be separated from natural differences without a reference instrument |
| Static thresholds (\|z\| > 3, χ², Grubbs) are not used | the data is not Gaussian; the χ² threshold marks several times the expected share |
| Anomalies are flagged, not removed | many are real events (dust, smog, local emissions); removal needs the reason for every anomaly |


## 5. Avoiding false discoveries

Sections 1–4 *detect* anomalies; this section removes the detections that are **not real anomalies**. Seen as a
statistical test, every detection is a decision about one object – a station-day, an hour, a run of hours – with the
null hypothesis H0: *the object is normal*. A **false discovery** is a type I error: a normal object that is flagged.
A missed anomaly is a type II error. Among the flagged objects the share of false discoveries is the **false discovery
rate**, FDR = FP / (TP + FP) = 1 − precision.

The lecture names three causes of an anomaly (week VI): a measurement error, a different mechanism (a real event) and
natural variation ("values in the tails of a Gaussian distribution"). A detection caused by natural variation is a
false discovery, and so is a detection whose claimed cause turns out to be wrong (a "frozen sensor" whose raw signal was
moving). The lecture's rule is that anomalies caused by errors are corrected or removed, while anomalies from a
different mechanism are of the greatest interest. This section therefore gives every detection one of four verdicts:
**false discovery** (removed from the catalogue), **measurement error** (only where the raw data prove it),
**real event** or **undetermined** (a real anomaly whose cause cannot be decided from the data, with the evidence in
the column `reason`).

The section is built from the methods of the lectures: the statistical approach of week VII (z-score threshold,
Mahalanobis distance as the test statistic, Grubbs' test, which divides α by 2N because N values are tested – the same
idea as the Bonferroni correction used here), the skewness coefficient and the log transform of week X, simple random
sampling without replacement (weeks III and V) for the stability of a detection, and precision, recall and F1 of the
exercises. Two additions come from basic statistics: Bayes' theorem (base-rate fallacy) and, only as a comparison, the
Benjamini–Hochberg correction.

### 5.1 Why the detections contain false discoveries
**Multiple testing.** o1 and o2 test 13,266 station-days, o3 about 3.7 million hours. If a test
has a false positive rate α, then on N normal objects it makes about α·N false discoveries, even when there is
no anomaly at all. To show this, the rules were applied to **5 simulated data sets without any
anomaly** (null data): a multivariate Gaussian with the robust covariance of the standardized log values of the real
station-days, of the same size. On this data every flagged day is false by construction:


| rule | false discoveries on null data (mean) | % of days | discoveries on real data | % of real days |
|---|---|---|---|---|
| 99th percentile of the LOF score (rule of o1–o2) | 133.0 | 1.003 | 133 | 1.003 |
| \|z\| > 3 for any pollutant (static threshold) | 176.4 | 1.33 | 509 | 3.837 |
| χ² test, α = 0.01 per day, no correction | 134.0 | 1.01 | 1284 | 9.679 |
| χ² test, Bonferroni α = 0.05/N | 0.4 | 0.003 | 268 | 2.02 |
| χ² test, Benjamini–Hochberg q = 0.05 | 0.4 | 0.003 | 907 | 6.837 |



![o5_null_data](figures/o5_null_data.png)

- The **percentile rule of o1–o2** always flags 1% of the days, so on data without anomalies it
  makes 133 false discoveries. It ranks the days well (sections 1–2), but it does not
  test whether the top 1% are really different.
- The static threshold **|z| > 3** of the lecture is tested for 6 pollutants per day. It makes
  176 false discoveries on null data, more than the 0.27% of a single test,
  because six chances per day add up.
- The **χ² test without a correction** keeps its promise on null data (≈ 1% at α = 0.01), but that still means
  134 false days.
- **Bonferroni** (every day must have p < α/N, the same idea as α/(2N) in Grubbs' test) makes
  0.4 false discoveries: practically none. The probability of even one false
  discovery among all N days stays below α. For comparison, the **Benjamini–Hochberg** correction, which allows a share
  q of false discoveries among the discoveries, also makes 0.4. On the real data it is
  less strict than Bonferroni (907 vs 268 days).

**Skewness (week X).** The χ² test assumes a Gaussian. The pollutants are right-skewed, so a high but normal day would
look extreme. Pearson's coefficient SK2 = 3·(mean − median)/sd of the station-day means, before and after log(1 + x):


| pollutant | sk2_values | sk2_log_values |
|---|---|---|
| PM10 | 0.94 | 0.21 |
| PM2_5 | 1.08 | 0.45 |
| NO2 | 0.74 | -0.02 |
| O3 | 0.01 | -0.76 |
| SO2 | 0.71 | -0.14 |
| CO | 0.89 | 0.63 |


The log brings SK2 close to 0 for the right-skewed pollutants. O3 is already almost symmetric
(SK2 = 0.01), and the log makes it left-skewed (-0.76). The test is
therefore done on the log values, but it remains an approximation: on the real data the χ² test flags
9.7% of the days at α = 0.01 and 5.1% at α = 0.001, many
times the expected share. The tails are heavier than Gaussian, so the p-values are too small for many normal days. This
is why the χ² test is not used alone. It is one piece of evidence together with stability (5.2).

**Base-rate fallacy.** Real anomalies are rare. By Bayes' theorem, the probability that an alarm is real is
P(anomaly | alarm) = TPR·π / (TPR·π + FPR·(1 − π)), where π is the share of real anomalies. With the recall (TPR) and
the false positive rate of the point detector measured on fresh injections, P(anomaly | alarm) is 0.47 when
1% of the days are anomalous, 0.08 at 0.1% and 0.91 at 10%:

![o5_base_rate](figures/o5_base_rate.png)

(For the spikes the curve passes the injected share of 0.1% at the precision of section 3.)
The share of real anomalies in the real data is not known. If it is lower than the injected 1%, most alarms of the
detectors are false, even with an F1 that looks good on the injected data.

**Winner's curse.** o1–o3 chose every parameter as the best of many settings, and reported the F1 on the *same*
injections. The best of many noisy estimates is usually too high. Every chosen setting was therefore evaluated again on
**fresh injections** (seeds 101, 202, 303), which were never used for a choice:


| type | f1_selection_seeds | f1_fresh_seeds | difference |
|---|---|---|---|
| point | 0.514 | 0.469 | -0.045 |
| contextual | 0.3 | 0.292 | -0.007 |
| spike | 0.31 | 0.318 | 0.008 |
| stuck sensor | 0.786 | 0.789 | 0.002 |


The point detector loses 0.045 F1 on fresh injections. It had the largest grid of settings,
so it is also the most optimistic one. The other detectors lose almost nothing. The same check for every n_neighbors of
LOF:


| param | f1_selection | f1_fresh | rank_selection | rank_fresh |
|---|---|---|---|---|
| 5.0 | 0.482 | 0.444 | 3 | 4 |
| 10.0 | 0.514 | 0.469 | 1 | 3 |
| 15.0 | 0.492 | 0.479 | 2 | 1 |
| 20.0 | 0.469 | 0.472 | 4 | 2 |
| 30.0 | 0.429 | 0.444 | 5 | 5 |
| 50.0 | 0.387 | 0.404 | 6 | 6 |
| 100.0 | 0.292 | 0.302 | 7 | 7 |


On fresh injections n_neighbors = 15 is first (0.479) and the chosen
n_neighbors = 10 is rank 3 (0.469). The difference between the best
values (about 0.01) is smaller than the spread between seeds. The *ranking* is stable (small and medium neighbourhoods
are best, 50–100 are clearly worse), but the exact optimum is not a real finding. All numbers below are therefore
reported on the fresh injections. The checks are chosen on the selection seeds and evaluated on the fresh ones.

### 5.2 Checks of the detections
Every detection is checked with evidence that the detector itself did not use. Every check is evaluated like the
detectors, with injected anomalies whose labels are known. The check is chosen on the selection seeds and reported on
the fresh seeds, with **F0.5** = (1 + β²)·P·R / (β²·P + R), β = 0.5. This is the F1 of the exercises (β = 1) with a
weight: precision counts more than recall, because the goal of this step is to remove false discoveries. F1 is not
suitable here: every check also removes a few true anomalies, and F1 weighs a lost true anomaly as much as a removed
false one. With F1 no check of the point anomalies would be chosen, even one that removes two to three false alarms for
every true one (see the tables; F1 is shown next to F0.5). Recall still counts, so a check that removes everything is not
chosen.

| Detection | Check | Idea |
|---|---|---|
| point (station-day) | significance + stability | the day is significantly far from the normal profile (robust Mahalanobis on the log values, χ² p-value, Bonferroni over all days) and it is flagged again in repeated random samples of the data |
| contextual (station-day) | significance + stability | the same on the context residuals of section 2 |
| isolated spike (hour) | corroboration | a plume or a fire raises pollutants that are measured by *different* analyzers of the station in the same hour; a fault of one analyzer does not. NO/NO2/NOx (one analyzer) and PM10/PM2.5 (one monitor) cannot confirm each other |
| stuck sensor (run of hours) | provenance | the flat line must exist in the *raw* signal; a flat line that appears only after the cleaning of phase I is not a frozen analyzer (a chance test of the run length is shown as an explanation) |

**Stability** uses sampling from the lectures: 20 simple random samples without replacement (SRSWOR),
each with 80% of the days, are drawn; the detector runs on every sample alone. Stability
is the share of the samples in which the day is flagged again by the same detector and threshold. A day that is only just above the threshold, or
whose low density depends on a few neighbours, appears and disappears. It is fragile, and therefore a likely false
discovery.

**Point anomalies** (LOF, n_neighbors = 10; fresh injections):


| check | precision | recall | f1 | F0.5 | false_discoveries |
|---|---|---|---|---|---|
| none (detector alone) | 0.468 | 0.471 | 0.469 | 0.468 | 71.3 |
| stable ≥ 0.5 | 0.508 | 0.444 | 0.473 | 0.493 | 57.3 |
| stable ≥ 0.7 | 0.538 | 0.429 | 0.477 | 0.512 | 49.0 |
| stable ≥ 0.9 | 0.589 | 0.398 | 0.475 | 0.537 | 37.0 |
| significant, Bonferroni α = 0.01 | 0.684 | 0.223 | 0.336 | 0.484 | 13.7 |
| significant, Bonferroni α = 0.05 | 0.668 | 0.248 | 0.362 | 0.499 | 16.3 |
| significant, Bonferroni α = 0.1 | 0.643 | 0.258 | 0.368 | 0.495 | 19.0 |
| significant (α = 0.05) and stable ≥ 0.5 | 0.685 | 0.241 | 0.356 | 0.5 | 14.7 |


Both kinds of evidence remove more false than true detections: significance removes the days that are locally sparse
for LOF but not unusual for the multivariate model, and stability removes the borderline days. The stricter the check,
the higher the precision and the lower the recall. (A further rule, PM2.5 above PM10 beyond the tolerance of phase
I = physically impossible = measurement error, never fires: phase I already removed these hours.)
**Choice (highest F0.5): stable ≥ 0.9**. Precision rises from 0.47 to
0.59 (FDR from 0.53 to
0.41), and recall falls from 0.47 to
0.40.

**Contextual anomalies** (LOF on the residuals of section 2; fresh injections):


| check | precision | recall | f1 | F0.5 | false_discoveries |
|---|---|---|---|---|---|
| none (detector alone) | 0.291 | 0.293 | 0.292 | 0.291 | 95.0 |
| stable ≥ 0.5 | 0.375 | 0.238 | 0.291 | 0.336 | 53.0 |
| stable ≥ 0.7 | 0.414 | 0.193 | 0.263 | 0.336 | 35.7 |
| stable ≥ 0.9 | 0.594 | 0.163 | 0.255 | 0.387 | 14.3 |
| significant, Bonferroni α = 0.01 | 0.33 | 0.253 | 0.287 | 0.311 | 68.3 |
| significant, Bonferroni α = 0.05 | 0.324 | 0.263 | 0.29 | 0.31 | 73.0 |
| significant, Bonferroni α = 0.1 | 0.317 | 0.266 | 0.289 | 0.306 | 76.0 |
| significant (α = 0.05) and stable ≥ 0.5 | 0.396 | 0.231 | 0.292 | 0.347 | 46.7 |


Here significance separates little: at α = 0.05 it keeps 108 of 134
flagged days. The residuals are robust z-scores with heavy tails, so most days in the top 1% have a tiny p-value.
Stability separates much better: a wrong-season or wrong-station day stays unusual in every sample, while a normal day
at the edge of its context group does not. **Choice (highest F0.5): stable ≥ 0.9**. Precision rises from
0.29 to 0.59, at the cost of recall
(0.29 → 0.16); F1 falls from
0.29 to 0.25. The contextual detector was the least
precise detector (71% of its alarms false), so the check removes most of its alarms: the
remaining ones are much more reliable, but 44%
of the real contextual anomalies that the detector found are removed as well. This is the price of the strict check, and the reason why the removed days stay in the catalogue
with their reason.

**Spikes** (t = 30; fresh injections; precision on hours, recall on spikes):


| check | precision | recall | f1 | F0.5 | false_discoveries |
|---|---|---|---|---|---|
| none (detector alone) | 0.331 | 0.306 | 0.318 | 0.326 | 2282.7 |
| not corroborated (other analyzer ≤ 2) | 0.465 | 0.25 | 0.325 | 0.397 | 1064.0 |
| not corroborated (other analyzer ≤ 3) | 0.444 | 0.264 | 0.331 | 0.391 | 1226.0 |
| not corroborated (other analyzer ≤ 5) | 0.415 | 0.278 | 0.333 | 0.378 | 1449.0 |
| not corroborated (other analyzer ≤ 10) | 0.376 | 0.293 | 0.329 | 0.356 | 1796.3 |
| not corroborated (other analyzer ≤ 20) | 0.347 | 0.301 | 0.322 | 0.337 | 2092.7 |


On the injected data, 2,283 of 3,413 alarms are natural peaks.
These are much more often corroborated by another analyzer than the injected faults are. But the check also has a
cost: 18% of the injected faults that the detector found are corroborated *by chance* (another
analyzer happens to change strongly in the same hour) and are lost. The lower the limit t of the other analyzer, the
more false alarms are removed, but also the more real faults (14% at t = 3, 18%
at t = 2). The grid stops at t = 2 on purpose: below about two robust standard deviations a change of
another analyzer is ordinary hour-to-hour noise, and "corroborated" would only mean that another pollutant changed at
all. **Choice:
not corroborated (other analyzer ≤ 2)**. Precision rises from 0.33 to 0.47.
A corroborated spike is not deleted as an anomaly. It is a **real short event** (e.g. traffic or a plume that raises NO
and CO together), so it is a false discovery *of a sensor fault*. An uncorroborated spike is **undetermined**, a
possible fault: a real plume can also reach only one analyzer, e.g. SO2 from a chimney near the station, and the data
cannot tell the two apart.

**Stuck sensors** (L = 4 h; fresh injections; precision on hours, recall on runs):


| check | precision | recall | f1 | F0.5 | false_discoveries |
|---|---|---|---|---|---|
| none (detector alone) | 0.685 | 0.93 | 0.789 | 0.723 | 1093.7 |
| raw signal also constant | 0.914 | 0.928 | 0.921 | 0.917 | 222.3 |


Expected number of runs ≥ 4 equal values by chance (geometric null) and the flagged runs in the real data:


| pollutant | expected_by_chance | flagged_runs | runs_of_zero | raw_varies | significant |
|---|---|---|---|---|---|
| CO | 2.829 | 22 | 0 | 0 | 0 |
| NO | 2.424 | 1 | 0 | 0 | 0 |
| NO2 | 1.605 | 137 | 136 | 124 | 62 |
| NOx | 0.001 | 16 | 15 | 7 | 16 |
| O3 | 0.594 | 0 | 0 | 0 | 0 |
| PM10 | 0.0 | 1 | 1 | 0 | 1 |
| PM2_5 | 0.0 | 1 | 1 | 0 | 1 |
| SO2 | 0.812 | 6 | 0 | 0 | 0 |


The provenance check removes almost all false discoveries of the stuck detector: precision rises from
0.68 to 0.91, with practically the same
recall. In the real data, 124 of the 137 flagged NO2 runs are runs of 0 whose
**raw values varied**. Phase I set the small negative readings of a clean station to 0, which made the line flat after
the cleaning. The analyzer was measuring noise around zero, not frozen (section 3.3 already pointed at this).
**Choice: raw signal also constant**.

The chance test (column `significant`: p = q^(L−1) < α/m with Bonferroni over all m runs) is shown, but it is **not used
as a check**. Over millions of runs Bonferroni is so strict that a single 4-hour run in a series with coarse values can
never be significant, although such runs occur many times more often than chance allows (e.g. CO:
22 flagged runs where 2.8 are expected). As a check, it would remove real
frozen runs.


![o5_checks](figures/o5_checks.png)

Summary of the chosen checks (fresh injections):


| type | check | precision_before | recall_before | f1_before | fbeta_before | precision_after | recall_after | f1_after | fbeta_after |
|---|---|---|---|---|---|---|---|---|---|
| point | stable ≥ 0.9 | 0.468 | 0.471 | 0.469 | 0.468 | 0.589 | 0.398 | 0.475 | 0.537 |
| contextual | stable ≥ 0.9 | 0.291 | 0.293 | 0.292 | 0.291 | 0.594 | 0.163 | 0.255 | 0.387 |
| spike | not corroborated (other analyzer ≤ 2) | 0.331 | 0.306 | 0.318 | 0.326 | 0.465 | 0.25 | 0.325 | 0.397 |
| stuck sensor | raw signal also constant | 0.685 | 0.93 | 0.789 | 0.723 | 0.914 | 0.928 | 0.921 | 0.917 |



### 5.3 False discoveries removed from the real catalogue
The chosen checks were applied to the real detections of sections 1–3:


| type | false discovery | measurement error | real event | undetermined |
|---|---|---|---|---|
| point | 57 | 0 | 26 | 50 |
| contextual | 110 | 0 | 0 | 23 |
| spike (hours) | 0 | 0 | 1228 | 1075 |
| stuck sensor (hours) | 871 | 222 | 0 | 0 |



![o5_verdicts](figures/o5_verdicts.png)

- **Point:** 57 of 133 days are not confirmed and
  removed. 26 days belong to a **regional episode**: ≥ 3 stations flagged on the
  same date (2020-03-20, 2020-03-27, 2020-03-28, 2020-03-29, 2020-05-15, 2021-02-17, 2021-08-17). They are kept as real events, also the 11 of them that
  are not stable on their own: the stations are counted *before* any day is removed, because the agreement of several
  independent stations is evidence of its own (like the second analyzer for a spike). It is strong evidence: if the
  detector flagged days at random, a date with ≥ 3 flagged stations would be expected
  0.1 times in the whole period; there are 7. The
  dust episode of March 2020 (section 1.12) is therefore kept completely. A window of ±1 day is not used: by chance it
  would already give 3 "regional" dates.
- **Contextual:** 110 of 133 days are removed.
  11 confirmed days repeat at the same station, pollutant and month in the same direction. This points to
  an instrument problem, but without the log of the instrument it is not proven, so they stay undetermined with this
  reason. The largest group: 3 days of O3 at XK0011A in 2023-06, all lower than usual.
- **Spikes:** 1,228 of 2,303 spike hours are
  corroborated by another analyzer (real short events), and 1,075 are isolated (possible faults,
  undetermined).
- **Stuck sensors:** 871 of 1,093 stuck hours
  are false discoveries (the raw signal varied), and 222 hours are frozen in the raw signal
  too.

Station-days of the catalogue of section 4 by type, before and after removing the false discoveries (a spike day stays
in the catalogue as a real event or an error):


| type | detected | confirmed | removed | removed_pct |
|---|---|---|---|---|
| point | 133 | 76 | 57 | 42.857 |
| contextual | 133 | 23 | 110 | 82.707 |
| spike | 1885 | 1885 | 0 | 0.0 |
| stuck sensor | 160 | 41 | 119 | 74.375 |


Verdict of the station-days (the most serious verdict of the detections of the day):


| verdict | station_days |
|---|---|
| real event | 1083 |
| undetermined | 886 |
| false discovery | 250 |
| measurement error | 41 |


Of the 2,260 station-days of the catalogue, **250 are removed**, because every detection of the
day is a false discovery. They remain in `data/gold/anomaly_catalogue_verified.parquet` with `removed = true` and the
reason, so the decision can be traced and reversed. Evidence on the kept days (a kept day can also carry a removed
detection, e.g. a confirmed spike and an unconfirmed point anomaly):


| reason | station_days |
|---|---|
| spike: corroborated by another analyzer | 1058 |
| spike: isolated (possible fault) | 955 |
| stuck: frozen raw signal | 41 |
| point: regional episode | 26 |
| point: not confirmed (stable ≥ 0.9) | 12 |
| contextual: not confirmed (stable ≥ 0.9) | 12 |
| contextual: repeated in the month (suspected instrument problem) | 11 |
| stuck: raw signal varies | 4 |


The removed point anomalies with the lowest stability (least reproducible), for example:


| station_id | date | PM10 | PM2_5 | NO2 | O3 | SO2 | CO | p_point | stability_point |
|---|---|---|---|---|---|---|---|---|---|
| XK0012A | 2023-12-05 | 60.4 | 51.6 | 20.9 | 35.0 | 7.1 | 1.8 | 0.202 | 0.0 |
| XK0003A | 2020-10-19 | 25.9 | 17.7 | 22.8 | 3.1 | 13.2 | 0.4 | 0.0 | 0.0 |
| XK0006A | 2021-06-26 | 24.0 | 8.2 | 11.8 | 81.8 | 9.5 | 0.1 | 0.107 | 0.062 |
| XK0001A | 2022-08-18 | 9.1 | 6.0 | 38.8 | 41.8 | 21.8 | 1.2 | 0.011 | 0.071 |
| XK0012A | 2024-11-19 | 38.2 | 32.5 | 6.2 | 16.7 | 8.2 | 2.2 | 0.001 | 0.077 |
| XK0008A | 2024-07-18 | 17.7 | 10.6 | 7.1 | 102.9 | 22.8 | 0.4 | 0.266 | 0.125 |
| XK0002A | 2023-07-19 | 40.0 | 16.0 | 5.8 | 50.0 | 33.5 | 0.4 | 0.007 | 0.143 |
| XK0002A | 2022-11-02 | 68.6 | 34.6 | 22.4 | 16.1 | 6.7 | 1.2 | 0.042 | 0.188 |
| XK0012A | 2024-11-17 | 31.6 | 28.7 | 4.6 | 30.9 | 4.7 | 1.9 | 0.001 | 0.188 |
| XK0008A | 2024-07-27 | 8.7 | 5.2 | 10.4 | 98.0 | 26.9 | 0.3 | 0.298 | 0.2 |


These days are flagged only for some samples of the data: whether they are in the top 1% depends on which other days
are present, not on the day itself. This is natural variation: the cause that the lecture does not count as a real
anomaly.

### 5.4 Decisions on false discoveries
| Decision | Reason |
|---|---|
| Every detection is treated as a test of H0 "normal"; the false discoveries are the type I errors | there is no label; the error rate has to be controlled, not only the ranking |
| Bonferroni correction (α/N) instead of a fixed α per object | on null data a fixed α or the percentile rule makes about α·N false discoveries, Bonferroni practically none; it is the idea of Grubbs' test of the lecture (α/2N) |
| Benjamini–Hochberg only as a comparison | it is not part of the lectures; on null data it gives the same result as Bonferroni |
| The test on log values | the pollutants are right-skewed (SK2 > 0, week X); the log brings SK2 close to 0 |
| Every check evaluated with injected anomalies, chosen on the selection seeds and reported on fresh seeds | avoids the winner's curse of choosing and reporting on the same data |
| F0.5 (the F1 of the exercises with more weight on precision) for the choice | the goal is to remove false discoveries; with F1 no check of the point anomalies would be chosen, while recall still prevents removing too much |
| The chance test of stuck runs is shown, not used | Bonferroni over millions of runs would remove real frozen runs that are far more frequent than chance |
| Stability with repeated SRSWOR samples | a real anomaly does not depend on which other days are in the data |
| The χ² p-value is never used alone | the real data has heavier tails than a Gaussian (9.7% of the days below α = 0.01) |
| A corroborated spike is a real event, not a fault | a fault of one analyzer cannot appear in an independent instrument at the same hour |
| An isolated spike is undetermined, not a measurement error | a real plume can reach a single analyzer; "measurement error" only where the raw data prove it |
| Regional episodes counted before the removal, on the same date | the agreement of ≥ 3 stations is independent evidence (0.1 such dates expected by chance); a ±1 day window would be too loose |
| A flat line that exists only after cleaning is a false discovery | the raw signal shows that the analyzer was not frozen |
| False discoveries are removed from the catalogue, the measurements are not changed | removing a detection is a decision about the alarm, not about the value; measurement errors are marked (`verdict`) so that the next analysis can exclude them |

