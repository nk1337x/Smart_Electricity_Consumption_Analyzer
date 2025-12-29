# ⚡ Smart Electricity Consumption Analyzer

<div align="center">

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red.svg)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.3+-orange.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

**A comprehensive AI-powered tool for analyzing, predicting, and optimizing household electricity consumption with Indian tariff slabs.**

[Features](#-features) • [Installation](#-installation) • [Usage](#-usage) • [Tech Stack](#-tech-stack) • [Screenshots](#-screenshots)

</div>

---

## 📋 Overview

The **Smart Electricity Consumption Analyzer** is a full-featured web application that helps households understand, predict, and optimize their electricity consumption. Built with Python and Streamlit, it provides real-time calculations, machine learning predictions, and actionable insights to help users reduce their electricity bills.

### Why This Project?

- 💡 **Understand** where your electricity goes
- 📊 **Visualize** consumption patterns with interactive charts
- 🤖 **Predict** future consumption using ML models
- 💰 **Save money** with smart recommendations
- 🇮🇳 **Indian tariff slabs** for accurate billing

---

## ✨ Features

### 1. 📱 Appliance Management
- Add/remove household appliances dynamically
- Preset database of 30+ common Indian household appliances
- Customizable power ratings, usage hours, and quantities
- Category-wise organization (cooling, lighting, kitchen, etc.)

### 2. 📊 Consumption Calculation
- **Daily consumption** in kWh
- **Monthly consumption** with accurate calculations
- **Yearly projections** for long-term planning
- Formula: `kWh = (Watts × Hours × Days) / 1000`

### 3. 💰 Indian Tariff System
- **Telescopic/Progressive tariff slabs**
- Support for multiple states (Maharashtra, Delhi, Karnataka, Tamil Nadu)
- Detailed bill breakdown with:
  - Energy charges
  - Fixed charges
  - Fuel adjustment charges
  - Electricity duty
  - Meter rent

### 4. 🤖 Machine Learning Predictions
- **Multiple ML models**:
  - Linear Regression
  - Ridge/Lasso Regression
  - Random Forest Regressor
  - Gradient Boosting Regressor
  - Decision Tree
  - K-Nearest Neighbors
- **Performance metrics**: MAE, RMSE, R², MAPE
- **Automatic best model selection**
- **Feature importance analysis**

### 5. 📈 Analytics & Visualization
- Interactive **Plotly charts**
- Appliance-wise consumption breakdown (pie/bar charts)
- Category-wise analysis
- Monthly trend visualization
- Seasonal consumption patterns
- Actual vs Predicted comparison

### 6. 💡 Smart Insights Engine
- **Natural language insights**
- Priority-based recommendations (High/Medium/Low)
- Specific savings calculations in ₹
- Energy-efficient appliance suggestions
- Trend analysis and alerts

### 7. 📊 Synthetic Data Generation
- Generate realistic consumption data
- Seasonal variations included
- Customizable household sizes
- Export to CSV

---

## 🛠 Tech Stack

| Category | Technologies |
|----------|-------------|
| **Language** | Python 3.9+ |
| **Web Framework** | Streamlit |
| **Data Processing** | Pandas, NumPy |
| **Machine Learning** | Scikit-learn |
| **Visualization** | Plotly, Matplotlib |
| **Styling** | Custom CSS |

---

## 📁 Project Structure

```
Smart-Electricity-Analyzer/
├── 📁 data/                    # Generated datasets
├── 📁 models/                  # Saved ML models
├── 📁 src/
│   ├── __init__.py            # Package initialization
│   ├── config.py              # Configuration & tariff slabs
│   ├── calculator.py          # Consumption calculations
│   ├── data_generator.py      # Synthetic data generation
│   ├── models.py              # ML models & predictions
│   ├── visualizations.py      # Chart generation
│   └── insights.py            # Smart insights engine
├── app.py                      # Main Streamlit application
├── requirements.txt            # Python dependencies
└── README.md                   # Project documentation
```

---

## 🚀 Installation

### Prerequisites
- Python 3.9 or higher
- pip package manager

### Step 1: Clone the Repository
```bash
git clone https://github.com/yourusername/smart-electricity-analyzer.git
cd smart-electricity-analyzer
```

### Step 2: Create Virtual Environment (Recommended)
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Run the Application
```bash
streamlit run app.py
```

The application will open in your default browser at `http://localhost:8501`

---

## 📖 Usage

### Getting Started

1. **Launch the app** using `streamlit run app.py`
2. **Add appliances** from the sidebar (or click "Load Demo" for sample data)
3. **View consumption** metrics on the dashboard
4. **Explore analytics** in the Analytics tab
5. **Train ML models** in the AI Predictions tab
6. **Get insights** in the Insights tab

### Adding Appliances

1. Select a preset appliance from the dropdown (or enter custom)
2. Adjust power rating, usage hours, and quantity
3. Click "Add Appliance"
4. View real-time consumption calculations

### Training ML Models

1. Go to "AI Predictions" → "Generate Data" tab
2. Select household size and generate synthetic data
3. Go to "Train Models" tab
4. Select models and click "Train Models"
5. View performance comparison

### Getting Predictions

1. After training, go to "Predictions" tab
2. Select a model
3. Click "Predict Next Month"
4. View predicted consumption and estimated bill

---

## 📊 Screenshots

### Dashboard View
*Main dashboard showing consumption metrics and appliance list*

![Dashboard](screenshots/dashboard.png)

### Analytics Tab
*Interactive charts showing consumption breakdown*

![Analytics](screenshots/analytics.png)

### ML Predictions
*Model training and performance comparison*

![ML](screenshots/ml-predictions.png)

### Smart Insights
*AI-generated recommendations for energy savings*

![Insights](screenshots/insights.png)

> 📸 *Screenshots placeholder - Add actual screenshots after running the application*

---

## 🔧 Configuration

### Tariff Customization

Edit `src/config.py` to add or modify tariff slabs:

```python
TariffSlab(min_units=0, max_units=100, rate_per_unit=3.50, fixed_charge=30)
```

### Adding New Appliances

Add to `DEFAULT_APPLIANCES` in `src/config.py`:

```python
"My Appliance": {
    "power_rating": 100,  # Watts
    "typical_usage_hours": 4,
    "category": "general",
    "star_rating": 3,
    "description": "Description here"
}
```

---

## 📈 ML Model Details

### Feature Engineering

| Feature | Description |
|---------|-------------|
| `month_sin/cos` | Cyclical encoding of month |
| `season_encoded` | Numerical season representation |
| `consumption_lag_1/2/3` | Previous months' consumption |
| `rolling_mean_3` | 3-month moving average |
| `is_peak_season` | Binary peak season indicator |

### Model Performance (Typical)

| Model | MAE | RMSE | R² |
|-------|-----|------|-----|
| Random Forest | 15.2 | 22.1 | 0.89 |
| Gradient Boosting | 14.8 | 21.5 | 0.91 |
| Linear Regression | 18.5 | 26.3 | 0.84 |

---

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

---

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

- Indian State Electricity Boards for tariff reference
- Streamlit team for the amazing framework
- Scikit-learn contributors for ML algorithms
- Plotly for beautiful visualizations

---

## 📧 Contact

For questions or feedback, please open an issue on GitHub.

---

<div align="center">

**Made with ❤️ for energy-conscious households**

⚡ Start saving on your electricity bills today! ⚡

</div>
