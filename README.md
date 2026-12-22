# ML-Based Student Performance Prediction System

A complete, beginner-friendly Machine Learning web application built with **Python**, **Scikit-learn**, **Pandas**, **NumPy**, **Matplotlib**, **Seaborn**, **Joblib**, and **Streamlit**.

This project analyzes student academic and lifestyle data to predict **Final Exam Marks (out of 100)**, classify the student into a performance tier, visualize key trends in an interactive dashboard, and offer **personalized study suggestions**.

> **Important Note on Dataset:** `student_performance.csv` contains **600 synthetic sample student records** created specifically for learning and college project demonstration. It does **not** contain real student data.

---

## Features

- **Interactive Executive Dashboard**
  - Total Students, Average Marks, Highest Marks, and Lowest Marks KPI cards
  - Student Performance Distribution (Histogram + KDE curve with mean & median)
  - Performance Category Breakdown chart (`Excellent`, `Good`, `Average`, `Poor`)
  - Study Hours vs Exam Marks scatter + regression trendline
  - Attendance vs Exam Marks scatter + regression trendline
  - Expandable dataset preview with category filters
- **Student Input Form & Real-Time Prediction**
  - Accepts Student Name, Age, Gender, Study Hours/Day, Attendance %, Previous Exam Marks, Assignment Completion %, Sleep Hours, Internet Access, and Extracurricular Activities
  - Predicts Final Exam Marks out of 100 using a real Scikit-learn **Linear Regression** pipeline
  - Categorizes results into:
    - **Excellent:** 80–100
    - **Good:** 60–79
    - **Average:** 40–59
    - **Poor:** Below 40
  - Provides **personalized study suggestions** tailored to the student's actual inputs
  - Displays a **Student vs Dataset Average** comparison chart
- **Model Evaluation & Diagnostics Page**
  - Live MAE, MSE, RMSE, R² Score, and 5-fold Cross-Validation results
  - Comparison against a Naive Mean Baseline predictor
  - Actual vs Predicted scatter plot, Residual distribution plot, and Feature Coefficient chart
- **About & Dataset Page**
  - Clear ML pipeline overview, grading rules, synthetic dataset notice, and summary statistics

---

## Model Performance Summary (Held-Out 20% Test Set)

| Model / Split | MAE | MSE | RMSE | R² Score |
| :--- | :---: | :---: | :---: | :---: |
| Naive Baseline (Mean Predictor) | 12.84 | 240.05 | 15.49 | 0.0000 |
| Linear Regression (Train — 480 rows) | 3.37 | 17.80 | 4.22 | 0.9285 |
| **Linear Regression (Test — 120 rows)** | **3.32** | **17.05** | **4.13** | **0.9290** |
| 5-Fold Cross-Validation (Train) | — | — | 4.33 ± 0.19 | 0.9232 ± 0.0133 |

---

## Technologies Used

- **Python** (3.13 compatible)
- **Pandas & NumPy** — data handling and statistics
- **Scikit-learn** — train-test split, preprocessing pipeline, Linear Regression, metrics
- **Joblib** — saving and loading the trained model (`student_model.pkl`)
- **Matplotlib & Seaborn** — statistical visualizations
- **Streamlit** — interactive web interface
- **ReportLab & Pillow** — college project report PDF (`project_report.pdf`)

---

## Project Folder Structure

```text
Student_Performance_Prediction/
│
├── .streamlit/
│   └── config.toml            # Light blue & white Streamlit theme
├── screenshots/
│   ├── dashboard.png          # Actual screenshot of Dashboard page
│   ├── student_input.png      # Actual screenshot of Student Input Form
│   └── prediction_result.png  # Actual screenshot of Prediction Result
├── .gitignore                 # Keeps .venv & __pycache__ out of GitHub
├── app.py                     # Main Streamlit web application
├── train_model.py             # Dataset generator, audit, ML training & saving
├── student_performance.csv    # 600 synthetic sample student records
├── student_model.pkl          # Trained Scikit-learn Pipeline (via Joblib)
├── requirements.txt           # Required Python libraries
├── project_report.pdf         # Complete 17-section college project report
└── README.md                  # Project guide (this file)
```

---

## Installation & Setup (Windows)

Follow these simple steps in **PowerShell** or **Command Prompt**:

### 1. Open the project folder
```powershell
cd C:\Users\DELL\Desktop\Student_Performance_Prediction
```

### 2. Create and activate a virtual environment (recommended)
```powershell
python -m venv .venv
.venv\Scripts\activate
```

### 3. Install required libraries
```powershell
pip install -r requirements.txt
```

### 4. (Optional) Retrain the Machine Learning model
`student_performance.csv` and `student_model.pkl` are already included. If you want to retrain the model or regenerate fresh synthetic data:
```powershell
python train_model.py
```
To regenerate a brand-new synthetic dataset and retrain:
```powershell
python train_model.py --regenerate --samples 600
```

---

## How to Run the Application (Windows)

With your virtual environment activated (`.venv` shown in your terminal prompt):

```powershell
streamlit run app.py
```

Or run it directly without activating first:

```powershell
.venv\Scripts\python.exe -m streamlit run app.py
```

Streamlit will automatically open your default browser at:
```text
http://localhost:8501
```

To stop the application, press **`Ctrl + C`** in the terminal window.

---

## How to Use the Application

1. **Dashboard:** View overall KPIs, marks distribution, performance tier counts, and scatter plots for study hours & attendance vs marks.
2. **Predict Marks:** Enter a student's name, age, gender, study habits, attendance, previous marks, assignments, sleep, internet access, and extracurricular status, then click **Predict Final Exam Marks**.
3. **Model Evaluation:** Inspect MAE, MSE, RMSE, R² Score, baseline comparison, residual plots, and feature coefficients (great for your college viva!).
4. **About & Dataset:** Read the synthetic data notice, ML workflow, grading tiers, and numeric statistics.

---

## How to Take Screenshots on Windows

1. Open the running app in your browser (`http://localhost:8501`).
2. Press **`Win + Shift + S`** to open Windows Snipping Tool.
3. Capture the **Dashboard**, **Student Input Form**, and **Prediction Result** screens.
4. Save them inside the `screenshots/` folder as:
   - `screenshots/dashboard.png`
   - `screenshots/student_input.png`
   - `screenshots/prediction_result.png`

---

## How to Upload This Project to GitHub

1. Create a new empty repository on [GitHub](https://github.com) named `Student-Performance-Prediction-System`.
2. Open PowerShell inside the project folder and run:
   ```powershell
   git init
   git add .
   git commit -m "Initial commit: ML-Based Student Performance Prediction System"
   git branch -M main
   git remote add origin https://github.com/<YOUR-USERNAME>/Student-Performance-Prediction-System.git
   git push -u origin main
   ```
   *(The included `.gitignore` automatically skips `.venv/` and `__pycache__/` so only clean project files are uploaded.)*

---

## License / Disclaimer

This project is intended strictly for educational purposes and college academic submission. All predictions are generated from a synthetic sample dataset and should not be used for real-world academic grading decisions.
