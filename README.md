# 💳 Smart Expense Categorizer & Budget Forecaster

An interactive Machine Learning & Financial Analytics web application built with **Python**, **Scikit-Learn**, **Pandas**, and **Streamlit**.

This project automatically classifies raw transaction descriptions into standardized expense categories using TF-IDF feature extraction and a Random Forest Classifier, visualizes spending metrics, and forecasts upcoming budget requirements.

---

## 🌟 Key Features

* **🤖 AI Transaction Categorization:** Real-time text classification of expense descriptions (e.g., `"Starbucks Coffee #492"` $\rightarrow$ `Food & Dining`, `"Chevron Gas"` $\rightarrow$ `Transportation`).
* **📁 Batch Processing:** Upload CSV files to automatically predict categories for hundreds of transactions at once and download the categorized output.
* **📊 Analytics Dashboard:** Interactive Plotly charts showing category spending breakdowns, monthly spending trends, and summary metrics.
* **🔮 Predictive Budget Forecaster:** Historical spending analysis to project next month's total and category-level budget requirements.
* **📈 In-App Model Evaluation:** Live classification reports showing Precision, Recall, F1-Score, and accuracy scores with one-click model retraining.

---

## 🛠️ Tech Stack

* **Language:** Python 3.9+
* **Machine Learning:** Scikit-Learn (`TfidfVectorizer`, `RandomForestClassifier`)
* **Data Processing & Serialization:** Pandas, NumPy, Joblib
* **Visualization:** Plotly Express, Streamlit
* **Environment:** Virtual environment (`venv`)

---

## 📂 Project Structure

```
smart-expense-tracker/
├── app.py                   # Main Streamlit web application & UI tabs
├── model.py                 # ML Categorizer & Budget Forecaster engine
├── data_generator.py        # Synthetic financial data generator script
├── data/
│   └── sample_expenses.csv  # Sample pre-populated expense dataset
├── models/
│   └── categorizer_model.pkl # Saved trained ML model binary
├── requirements.txt         # Project Python dependencies
├── .gitignore               # Ignored files for Git repository
└── README.md                # Project documentation
```

---

## 🚀 Getting Started

### 1. Clone or Open in VS Code
Open VS Code and navigate to the project directory:
```bash
cd smart-expense-tracker
```

### 2. Set Up Virtual Environment & Install Dependencies
```bash
# Create virtual environment
python3 -m venv venv

# Activate virtual environment
# On macOS/Linux:
source venv/bin/activate
# On Windows:
# venv\Scripts\activate

# Install required packages
pip install -r requirements.txt
```

### 3. Generate Initial Data & Train Model
```bash
# Generate sample transaction dataset
python data_generator.py

# Train the ML model
python model.py
```

### 4. Run the Streamlit Dashboard
```bash
streamlit run app.py
```
Open your browser at `http://localhost:8501` to view the running app!

---

## 📤 How to Push This Project to GitHub

Follow these steps in your VS Code terminal to upload this project to your GitHub account:

### Step 1: Initialize Git Repository
```bash
git init
git add .
git commit -m "Initial commit: Smart Expense Categorizer & Budget Forecaster"
```

### Step 2: Create a New Repository on GitHub
1. Go to [GitHub.com](https://github.com) and click the **"+"** icon in the top-right $\rightarrow$ **New repository**.
2. Name your repository: `smart-expense-tracker`
3. Leave it as **Public**. Do **NOT** initialize with a README, .gitignore, or license (we already created them).
4. Click **Create repository**.

### Step 3: Link & Push Code to GitHub
Copy and run the commands provided by GitHub (replace `YOUR_USERNAME` with your actual GitHub username):

```bash
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/smart-expense-tracker.git
git push -u origin main
```

🎉 **Congratulations! Your project is now live on GitHub!**
