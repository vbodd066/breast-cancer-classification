# Breast Cancer Diagnosis ML App

This project demonstrates a full end-to-end machine learning workflow for
breast cancer diagnosis, combining a neural network classifier with a modern
web interface.

## Overview

- Trained a neural network on the UCI Breast Cancer dataset
- Performed hyperparameter and seed sweeps
- Deployed the trained model behind a FastAPI service
- Built a Next.js + Tailwind frontend for interactive inference

## Architecture

Frontend (Next.js)
→ API Route Proxy
→ FastAPI Backend
→ TensorFlow Model

## Running Locally

### Backend
cd backend

python -m venv venv

source venv/bin/activate

pip install -r requirements.txt

python sweep.py

uvicorn api:app --reload

### Frontend
cd frontend

npm install

npm run dev


Visit http://localhost:3000.

### Notes

- This project is intended as a portfolio demonstration and runs locally.
- It was made partially by following the tutorial available here (https://www.youtube.com/watch?v=WGNI-k20GNo) and then developed further by myself/