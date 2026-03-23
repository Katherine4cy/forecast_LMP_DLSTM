# Input Data Visualization Report

## Overview

This document presents the visualization of all input features used for DLMP (Distribution Locational Marginal Price) forecasting. The dataset spans from **2025-01-01** to **2026-03-17**, containing **10,584 hourly records**.

---

## Data Statistics Summary

| Variable    | Min     | Max      | Mean     | Std    |
|-------------|---------|----------|----------|--------|
| Price       | 20.08   | 150.00   | 53.43    | 14.97  |
| Load        | 545.81  | 1974.49  | 1165.82  | 260.95 |
| Wind        | 16.59   | 300.00   | 175.79   | 80.09  |
| Solar       | 0.00    | 195.61   | 31.05    | 42.62  |
| Renewable   | 16.59   | 478.74   | 206.84   | 80.54  |
| Temperature | -5.00   | 40.00    | 16.17    | 9.88   |

---

## All Input Data Overview

This combined view shows all six input features over the entire time period, providing a comprehensive overview of the temporal patterns and relationships between different variables.

![All Data Overview](00_all_data_overview.png)

---

## 1. Electricity Price (LMP)

Locational Marginal Price exhibits:
- **Base range**: 20-150 $/MWh
- **Daily peaks**: Morning (7-9h) and evening (18-21h) peaks
- **Weekly pattern**: Higher prices on weekdays
- **Seasonal variation**: Higher in summer and winter
- **Random spikes**: Occasional price peaks (2% probability) representing supply-demand tensions

![Electricity Price](01_price.png)

**Key Observations:**
- Clear diurnal pattern with double peaks
- Strong correlation with load demand
- Price volatility increases during extreme weather conditions

---

## 2. System Load

System load characteristics:
- **Base load**: 800-1200 MW
- **Peak patterns**: Morning (8h) and evening (19h) peaks
- **Weekly cycle**: Workdays ~12% higher than weekends
- **Seasonal**: Higher in summer (cooling) and winter (heating)

![System Load](02_load.png)

**Key Observations:**
- Distinct Gaussian mixture pattern for dual peaks
- Strong correlation with temperature
- Consistent daily patterns with seasonal modulation

---

## 3. Wind Power Generation

Wind generation features:
- **Average output**: 100-200 MW (~10-15% of load)
- **High variability**: Significant random fluctuations
- **Diurnal pattern**: Higher output at night
- **Seasonal**: Stronger in winter-spring, weaker in summer

![Wind Power](03_wind.png)

**Key Observations:**
- Log-normal distribution captures wind variability
- Occasional rapid changes (5% probability)
- Capacity limit: 300 MW

---

## 4. Solar Power Generation

Solar PV characteristics:
- **Output period**: 6h-18h (daylight hours)
- **Peak time**: Around noon (12h)
- **Gaussian profile**: Bell-shaped daily curve
- **Seasonal**: Higher in summer, lower in winter
- **Weather impact**: 60% clear, 25% cloudy, 15% overcast

![Solar Power](04_solar.png)

**Key Observations:**
- Zero output at night
- Weather-dependent variability
- Peak output correlates with summer solstice
- Capacity limit: 250 MW

---

## 5. Total Renewable Energy

Combined wind and solar generation:
- **Range**: 16.59-478.74 MW
- **Average**: 206.84 MW (~18% of average load)
- **Complementary patterns**: Wind stronger at night, solar during day

![Renewable Energy](05_renewable.png)

**Key Observations:**
- More stable than individual sources
- Natural smoothing effect from combination
- Critical for grid balancing and price formation

---

## 6. Temperature

Temperature patterns:
- **Range**: -5°C to 40°C
- **Daily variation**: ±6°C (peak at 14h, minimum at 5h)
- **Seasonal**: 12°C amplitude (summer peak ~July 21, winter low ~Jan 21)
- **Weather noise**: Normal distribution with 2°C std

![Temperature](06_temperature.png)

**Key Observations:**
- Strong driver for load patterns
- Sinusoidal seasonal variation
- Direct impact on heating/cooling demand

---

## Input Features Summary for DLMP Forecasting

Based on the reference paper analysis, the complete input feature set includes:

### Continuous Variables:
1. **price** - Electricity price (LMP) in $/MWh
2. **load** - System aggregate load in MW
3. **wind** - Wind power generation in MW
4. **solar** - Solar PV generation in MW
5. **renewable** - Total renewable generation (wind + solar) in MW
6. **temperature** - Ambient temperature in °C

### Temporal Features:
7. **hour** - Hour of day (0-23)
8. **day_of_week** - Day of week (0=Monday, 6=Sunday)
9. **month** - Month (1-12)

### Additional Features (from paper):
- Historical price lags (previous day, previous week)
- Node location features (for multi-node systems)
- Forecasted values (for day-ahead prediction)

---

## Data Generation Methodology

All data is synthetically generated using statistical models that capture real power system characteristics:

- **Price**: Base + daily pattern + weekly cycle + seasonality + random noise + spikes
- **Load**: Base + Gaussian mixture (dual peaks) + weekly + seasonal + noise
- **Wind**: Base + diurnal + seasonal + log-normal noise + sudden changes
- **Solar**: Base + Gaussian (noon peak) + seasonal + weather factors
- **Temperature**: Base + sinusoidal daily + sinusoidal seasonal + noise

Random seed = 42 for reproducibility.

---

## Next Steps

This input data will be used to:
1. Train LSTM/BLSTM models for DLMP forecasting
2. Evaluate prediction accuracy for day-ahead forecasts
3. Analyze spatial-temporal dependencies in multi-node systems
4. Compare different forecasting architectures

---

**Generated on:** 2026-03-18  
**Data version:** v1  
**Time period:** 2025-01-01 to 2026-03-17  
**Total records:** 10,584 hours
