# SmartBiz AI – Project Plan

## 1. Project Goal
Build a Machine Learning based Smart Inventory & Demand Forecasting System
that helps businesses predict demand, avoid stockouts, detect overstock,
and decide how much to reorder.

## 2. Target Users
Retail stores, supermarkets, pharmacies, wholesalers, distributors, SMEs.

## 3. Core Modules
1. Executive Dashboard
2. Sales Data Analysis
3. Demand Forecasting
4. Inventory Monitoring
5. Stock Shortage Prediction
6. Overstock Detection
7. Smart Reorder Recommendations
8. Product Performance Analysis
9. Revenue Forecasting
10. Business Intelligence Reports

## 4. Technology Stack
- Language: Python
- Data: Pandas, NumPy
- Visualization: Plotly, Matplotlib, Seaborn
- ML: Scikit-learn, XGBoost, Random Forest, Linear Regression, Gradient Boosting
- Time Series: Prophet or ARIMA
- App: Streamlit
- Database: SQLite (PostgreSQL-compatible design)
- Environment: Windows, VS Code, venv, Git/GitHub

## 5. Key Dataset Columns (target)
Date, Product ID, Product Name, Category, Units Sold, Unit Price, Revenue,
Available Stock, Supplier, Lead Time, Reorder Level, Inventory Cost

## 6. Important Rules
- Only one development step at a time.
- Chronological train/test split (no data leakage).
- No fake metrics: every number must come from real data or real calculation.
- ML predictions and rule-based inventory calculations are kept separate.
- Documentation is written only after development is validated.

## 7. Progress Log
- [ ] Phase 1: Planning
- [ ] Phase 2: Environment setup
- [ ] Phase 3: Folder structure