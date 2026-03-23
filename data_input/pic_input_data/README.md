# Input Data Visualizations

This folder contains all visualizations for the DLMP forecasting input data.

## 📄 Main Document

**[visual_input_data.md](visual_input_data.md)** - Complete visualization report with all images and analysis

## 🖼️ Generated Images

| File | Description | Size |
|------|-------------|------|
| `00_all_data_overview.png` | Combined view of all 6 input features | 1.4 MB |
| `01_price.png` | Electricity price (LMP) time series | 489 KB |
| `02_load.png` | System load time series | 529 KB |
| `03_wind.png` | Wind power generation | 384 KB |
| `04_solar.png` | Solar PV generation | 674 KB |
| `05_renewable.png` | Total renewable energy | 422 KB |
| `06_temperature.png` | Temperature variation | 644 KB |

## 📊 Data Summary

- **Time period:** 2025-01-01 to 2026-03-17
- **Total records:** 10,584 hours
- **Features:** 6 continuous variables + 3 temporal features
- **Resolution:** 300 DPI (publication quality)

## 🔄 Regeneration

To regenerate these visualizations:

```bash
cd data_input
python visual_input_data.py
```

## 📈 Input Features

1. **price** - Electricity price ($/MWh)
2. **load** - System load (MW)
3. **wind** - Wind generation (MW)
4. **solar** - Solar generation (MW)
5. **renewable** - Total renewable (MW)
6. **temperature** - Ambient temperature (°C)

Plus temporal features: hour, day_of_week, month

---

**Last updated:** 2026-03-18
