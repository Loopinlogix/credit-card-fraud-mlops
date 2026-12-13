Credit Card Fraud Detection MLOps Project

Project Overview

This project implements an end-to-end Machine Learning Operations (MLOps) pipeline for detecting fraudulent credit card transactions using XGBoost. The solution demonstrates the complete machine learning lifecycle, including data preprocessing, model training, API deployment, containerization, version control, continuous integration, and deployment readiness.

The goal is to accurately identify fraudulent transactions while following MLOps best practices to ensure the model is scalable, maintainable, and production-ready.

Dataset Instructions
Dataset Source:

https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

The dataset is not included in this repository because the file exceeds GitHub's size limit.

Download Steps
Download the dataset from Kaggle.
Extract the file:
creditcard.csv
Create the folder:
data/
Place the dataset in:
data/creditcard.csv
Expected structure:

project-root/
└── data/
    └── creditcard.csv
Installation Instructions
Clone Repository
git clone https://github.com/Loopinlogix/credit-card-fraud-mlops.git
cd credit-card-fraud-mlops
Create Virtual Environment
Windows:

python -m venv venv
Activate:

.\venv\Scripts\Activate.ps1
Install Dependencies
pip install -r requirements.txt
Docker Instructions
Build Docker Image
docker build -t fraud-api .
Run Docker Container
docker run -p 8000:8000 fraud-api
Docker Compose
Start:

docker compose up
Stop:

docker compose down
API Instructions
Start API Locally
python -m uvicorn api.main:app --reload
Open Swagger UI
http://localhost:8000/docs
API Endpoints
Home Endpoint
GET /
Response:

{
  "message": "Credit Card Fraud Detection API"
}
Prediction Endpoint
POST /predict
Example Request:

{
  "Time": 0,
  "V1": -1.3,
  "V2": 0.6,
  "V3": 1.2,
  "V4": 0.3,
  "V5": 0.1,
  "V6": 0.2,
  "V7": -0.1,
  "V8": 0.1,
  "V9": 0.2,
  "V10": -0.2,
  "V11": 0.1,
  "V12": 0.3,
  "V13": -0.1,
  "V14": 0.2,
  "V15": 0.1,
  "V16": 0.0,
  "V17": 0.1,
  "V18": -0.1,
  "V19": 0.1,
  "V20": 0.0,
  "V21": 0.1,
  "V22": 0.1,
  "V23": 0.0,
  "V24": 0.1,
  "V25": 0.1,
  "V26": 0.0,
  "V27": 0.0,
  "V28": 0.0,
  "Amount": 100
}
Example Response:

{
  "prediction": 0,
  "fraud_probability": 0.0012
}
Technologies Used
Python
Pandas
Scikit-Learn
XGBoost
SMOTE
FastAPI
Docker
Docker Compose
GitHub
GitHub Actions
CI/CD
GitHub Actions automatically executes tests whenever changes are pushed to the repository.

Workflow location:

.github/workflows/ci.yml
Author
Crystal MacNeil

Machine Learning Operations (MLOps) Final Project
