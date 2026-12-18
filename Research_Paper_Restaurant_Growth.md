# Restaurant Growth Potential Modeling & Strategic Classification for SkyCity Auckland Restaurants & Bars

**Unified Mentor Capstone · Applied Data Science & Hospitality Strategy**  
**Portfolio Scope:** 1,696 Auckland Restaurant Branches · 30 Raw Dimensions · 4 Subregions · 8 Cuisines · 4 Operating Segments

---

## Abstract

Traditional hospitality dashboards emphasize backward-looking revenue summaries while overlooking structural fragility. This study introduces **Restaurant Growth Potential Modeling**, a multi-algorithm analytical framework classifying **1,696 Auckland restaurants** (`NZD 77.74M` monthly revenue; `NZD 7.87M` net profit; `10.12%` blended margin) by *sustainable growth readiness*. Using Yeo-Johnson normalization (reducing maximum absolute skewness from **1.84** to **0.71**), dual-manifold reduction (**PCA** and **t-SNE**), and a four-algorithm clustering ensemble (**K-Means**, **Ward Hierarchical**, **Gaussian Mixture Models**, and **DBSCAN**), we identify **four robust strategic archetypes** validated by a minimum Davies-Bouldin index (**1.452**) and peak cross-model agreement (**ARI(K-Means, GMM) = 0.577**). Key findings reveal: (1) an acute **Channel Profit Paradox**, where Uber Eats and DoorDash drive **61.2%** of gross revenue but only **5.2%** of net profit; (2) **100% of unprofitable venues (408/408)** reside in the **Full-service** segment (`90.3%` loss rate, `87.5%` average prime cost); (3) **100% of venues (1,696/1,696)** save per-order costs via self-delivery (`mean NZD 8.44/order`), representing **`+NZD 2.61M/month` (`+NZD 31.35M/year`)** under a realistic 25% aggregator-to-direct migration; and (4) **five exact structural couplings** uncovered via forensic auditing.

---

## 1. Data Forensics & Structural Integrity Audit

Prior to modeling, automated forensic checks across all 1,696 records × 30 fields confirmed zero missing values and zero duplicate records, alongside five exact structural properties essential for unbiased interpretation:

1. **Order Conservation:** `InStoreOrders + UberEatsOrders + DoorDashOrders + SelfDeliveryOrders = MonthlyOrders` exactly across all rows (`max error = 0`).
2. **`InStoreShare` Definition Quirk:** The raw `InStoreShare` field computes the *ratio* `InStoreOrders / DeliveryOrders` (`max diff = 0.00245`), rather than share of total orders. This study corrects the metric to `InStorePctTotal = InStoreOrders / MonthlyOrders`.
3. **Linear Delivery Unit Economics:** `DeliveryCostPerOrder` scales nearly identically with `DeliveryRadiusKM` (**r = 0.999998**, slope **NZD 0.295/km**).
4. **Subregion ↔ GrowthFactor Coupling:** `GrowthFactor` maps strictly 1-to-1 to `Subregion` (`CBD: 0.99`, `North Shore: 1.03`, `West Auckland: 1.04`, `South Auckland: 1.05`).
5. **Cuisine ↔ Delivery Channel Mix:** `UE_share`, `DD_share`, and `SD_share` sum identically to `1.000` and are fixed by `CuisineType` (`Pizza: 45% SD` vs `Chicken Dishes / Japanese / Kebabs: 15% SD`).

---

## 2. Exploratory Analysis & The Channel Profit Paradox

Across the portfolio, total monthly gross revenue reaches **NZD 77,739,306.80**, yielding **NZD 7,866,306.13** in monthly net profit (`10.12%` margin). Profit concentration is starkly asymmetric:

- **In-Store Dining:** `NZD 14.28M` revenue (`18.4%`) → **`NZD 3.83M` net profit (`48.7%` of total profit, `26.80%` margin)**; `0` unprofitable venues.
- **Self-Delivery:** `NZD 15.85M` revenue (`20.4%`) → **`NZD 3.63M` net profit (`46.1%` of total profit, `22.89%` margin)**; `90` unprofitable (`5.3%`).
- **Uber Eats:** `NZD 30.82M` revenue (`39.6%`) → **`NZD 0.26M` net profit (`3.3%` of total profit, `0.84%` margin)**; `538` unprofitable (`31.7%`).
- **DoorDash:** `NZD 16.79M` revenue (`21.6%`) → **`NZD 0.15M` net profit (`1.9%` of total profit, `0.90%` margin)**; `538` unprofitable (`31.7%`).

Crucially, **every single restaurant (1,696/1,696)** earns higher unit contribution on self-delivery than on third-party aggregators (saving **NZD 3.09–14.33/order**, mean **NZD 8.44/order**).

---

## 3. Methodology: Dual-Manifold Reduction & Four-Algorithm Clustering

Twenty-three numerical features spanning growth, volume, channel mix, costs, unit economics, and logistics density were normalized via **Yeo-Johnson power transformation** and standardized to zero mean / unit variance. **PCA** retained **6 principal components** explaining **`86.68%`** of total variance (`PC1` Cost Pressure & Margin Resilience, `PC2` Volume & Scale, `PC3` Channel Leverage, `PC4` Spatial Logistics). A **t-SNE manifold** (`perplexity = 35`) cross-verified non-linear cluster separability.

| k | Silhouette (↑) | Davies-Bouldin (↓) | Calinski-Harabasz (↑) | GMM BIC (↓) | ARI (K-Means vs GMM ↑) |
|---|---:|---:|---:|---:|---:|
| 3 | 0.2311 | 1.509 | 542.0 | 37,865 | 0.428 |
| 4 | 0.2233 | 1.452 | 506.0 | 37,526 | 0.577 |
| 5 | 0.2078 | 1.571 | 448.6 | 37,540 | 0.514 |
| 6 | 0.2013 | 1.514 | 412.9 | 36,861 | 0.403 |
| 7 | 0.2054 | 1.488 | 389.5 | 37,548 | 0.658 |
| 8 | 0.2090 | 1.438 | 374.1 | 37,374 | 0.425 |

We select **`k = 4`** as the optimal structural segmentation: Davies-Bouldin hits a clear local minimum (`1.452`), GMM BIC drops steeply from `k=3` to `k=4` before plateauing at `k=5`, and K-Means–GMM consensus peaks at **`ARI = 0.577`** (`ARI(K-Means, Ward) = 0.593`, `ARI(Ward, GMM) = 0.505`). **DBSCAN** (`ε = 2.54`, `min_samples = 12`) flags **25** geometric outliers, while **GMM soft membership** highlights **148 borderline/transitioning venues** (`max probability < 0.72`).

---

## 4. Strategic Archetypes & Growth Potential Index (GPI)

| Archetype | n | Avg Orders | AOV | Prime Cost | Margin | Agg Share | SD Share | Avg Profit/mo | Avg GPI |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Direct-Channel Flagships | 377 | 1,398 | $38.94 | 63.1% | 19.3% | 65.0% | 35.0% | NZD 10,444 | 56.7 |
| Scaled Aggregator Engines | 424 | 1,359 | $38.56 | 61.5% | 15.6% | 80.8% | 19.2% | NZD 8,072 | 45.1 |
| Sub-Scale Boutiques | 461 | 720 | $38.50 | 64.0% | 13.8% | 78.9% | 21.1% | NZD 3,827 | 39.8 |
| High-Cost Margin Bleeders | 434 | 1,346 | $38.13 | 87.4% | -5.8% | 74.7% | 25.3% | NZD -2,899 | 39.4 |

The composite **Growth Potential Index (GPI, 0–100)** integrates four balanced pillars: **Growth & Scale (25%)**, **Cost Resilience (30%)**, **Direct Channel Leverage (25%)**, and **Logistics Yield (20%)**. Under **400 Dirichlet weight perturbations**, GPI achieves a median Spearman rank correlation of **ρ = 0.946** with **`84.2%` top-quartile stability** — confirming robust capital prioritization even when board risk preferences shift.

---

## 5. Margin Fragility Stress Test & Counterfactual Economics

- **+2pp Prime Cost Shock:** Total profit drops `-19.8%` (`NZD 7.87M → 6.31M`); loss-making branches rise to `434` (`25.6%`).
- **+5pp Prime Cost Shock:** Total profit plunges **`-49.4%`** (`NZD 7.87M → 3.98M`); `464` branches (`27.4%`) turn unprofitable.
- **Channel Migration Upside:** A pragmatic **25% shift** of Uber Eats + DoorDash orders into self-delivery unlocks **`+NZD 2.61M/month` (`+NZD 31.35M/year`)**; full theoretical migration represents **`+NZD 10.45M/month`**.

---

## 6. Strategic Recommendations & Governance Roadmap

1. **Immediate Turnaround — Full-Service Cost Reset (`High-Cost Margin Bleeders`):** Target the 408 loss-making Full-service venues with labour rostering optimization, menu engineering, and prime-cost ceilings below `72%`.
2. **Direct-Channel Migration (`Scaled Aggregator Engines`):** Prioritize high-volume, low-self-delivery cuisines (`Chicken`, `Japanese`, `Kebabs`, `Indian`, `Thai`) with loyalty incentives and first-party ordering UX to shift 25% of aggregator demand.
3. **Scale & Replicate (`Direct-Channel Flagships`):** Protect in-store margin anchors and expand capital toward `North Shore`, `West Auckland`, and `South Auckland` where structural `GrowthFactor` sits at `1.03–1.05`.
4. **Demand Density Focus (`Sub-Scale Boutiques`):** Trim extreme `14–18 km` delivery radii to raise `Orders/km` density and reduce per-order delivery cost before funding new store openings.

---

## 7. Limitations

Because `Subregion` deterministically encodes `GrowthFactor` and `CuisineType` encodes delivery channel mix, causal elasticity claims cannot be inferred from cross-sectional data alone. Future work should incorporate longitudinal monthly time series, courier capacity constraints, and customer churn under aggregator-to-direct migration.
