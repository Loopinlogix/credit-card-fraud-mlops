Credit Card Fraud Detection MLOps Project

Project Overview

This project implements an end-to-end MLOps pipeline for detecting fraudulent credit card transactions using XGBoost. The solution includes data preprocessing, model training, API deployment with FastAPI, Docker containerization, and CI/CD using GitHub Actions.

Dataset Instructions
Dataset:

https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

Download creditcard.csv and place it in:

data/creditcard.csv
The dataset is not included in this repository due to GitHub file size limitations.

Installation Instructions
Create a virtual environment and install dependencies:

python -m venv venv
pip install -r requirements.txt
Train the model:

python src/train.py
Docker Instructions
Build the image:

docker build -t fraud-api .
Run the container:

docker run -p 8000:8000 fraud-api
Or use Docker Compose:

docker compose up
API Instructions
Start the API:

python -m uvicorn api.main:app --reload
Open Swagger documentation:

http://localhost:8000/docs
Available endpoints:

GET /
POST /predict
Technologies Used
Python
XGBoost
FastAPI
Docker
Docker Compose
GitHub Actions
Scikit-Learn
SMOTE


Author: Crystal MacNeil
