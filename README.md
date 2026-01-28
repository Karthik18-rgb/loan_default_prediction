### Loan Default Prediction System 🚀
- An end‑to‑end Data Science + Machine Learning + Streamlit + SQL project that predicts whether a loan applicant is likely to default. Includes model training, evaluation (F1, ROC‑AUC), interactive dashboard, prediction history stored in a database, and analytics visualizations.

# Note
- Dataset not included due to size. Download from: https://www.kaggle.com/datasets/nabihazahid/loan-prediction-dataset-2025

## 📌 Features
- Data cleaning & preprocessing using Scikit‑learn Pipelines
- **Models:** Random Forest & XGBoost
- **Model evaluation:** F1 Score, ROC‑AUC, ROC Curve
- Interactive Streamlit Web App
- Prediction history stored in SQLite database
- **Analytics dashboard:** Total predictions, Default rate, Average loan amount
- Confusion matrix (Plotly)
- ROC Curve (Plotly)
- Export prediction history to CSV

## 🧠 Machine Learning Workflow
- Load dataset (Kaggle loan dataset)
- Data cleaning using SimpleImputer
- Feature scaling using StandardScaler
- Categorical encoding using OneHotEncoder
- Train models using pipelines
- Evaluate using F1 Score & ROC‑AUC
- Save best model
- Deploy using Streamlit

## 📁 Project Structure
ThakurKarthikSingh_LoanDefaultPredictionSystemProject/ 
│ 
├── app.py 
├── train_model.py 
├── database.py 
├── data/ 
│ └── loan_dataset.csv 
├── model/ 
| ├── best_model.pkl 
│ ├── confusion_matrix.npy 
│ ├── roc_data.npy 
│ └── metrics.txt 
├── screenshots/ 
│ └── roc_curve.png 
├── requirements.txt 
└── README.md 

## ⚙️ Installation & Setup
# 1 Create virtual environment
- python -m venv venv 
- Activate:
- Windows
- venv\Scripts\activate 
- Mac/Linux
- source venv/bin/activate 

# 2 Install dependencies
- pip install -r requirements.txt 

# 3 Train model
python train_model.py 

# 4 Run application
streamlit run app.py 

# 📊 Model Performance (example)
Metric    Value
F1 Score  ~0.69
ROC AUC   ~0.88 
- The ROC curve is displayed both in the sidebar and main dashboard.

## 🗄️ Database
- Uses SQLite
# Stores: 
- Applicant features
- Prediction result
- Probability
- Timestamp

# Supports:
- Viewing history
- Filtering by risk
- Exporting CSV

## 🧪 Example Predictions
- Project tested using:
- 10 Low‑risk samples
- 5 High‑risk samples
- For confusion matrix & analytics visualization.

## 🛠 Tech Stack
- Python
- Pandas, NumPy
- Scikit‑learn
- XGBoost
- Streamlit
- SQLite
- Plotly
- Matplotlib / Seaborn

## 👨‍💻 Author
- Karthik Singh
- Data Science & ML Enthusiast

## ⭐ Future Improvements
- Authentication system
- REST API deployment (FastAPI)
- Cloud database (PostgreSQL)
- Model monitoring
- Auto retraining

## 📜 License
- This project is for educational & internship purposes.
- 🔥 Built with effort, debugging, and patience 😄