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




![p2_eda_distributions](../figures/p2_eda_distributions.png)


![p2_eda_seasonal_boxplots](../figures/p2_eda_seasonal_boxplots.png)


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




![p2_eda_correlation_comparison](../figures/p2_eda_correlation_comparison.png)


![p2_eda_ozone_seasonal_correlations](../figures/p2_eda_ozone_seasonal_correlations.png)


The PM10–PM2.5 scatter plot visualizes the strong positive association (Pearson r = 0.94); PM2.5 is a
component of PM10), while the NO2–NO plot shows a more moderate positive association (Pearson r =
0.51). The plots use a deterministic subset for readability; the reported correlations use all
available pairwise-complete observations. Neither scatter plot establishes a causal relationship.


![p2_eda_scatter_pm10_pm2_5](../figures/p2_eda_scatter_pm10_pm2_5.png)


![p2_eda_scatter_no2_no](../figures/p2_eda_scatter_no2_no.png)
