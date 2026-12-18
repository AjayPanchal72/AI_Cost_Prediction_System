# AI Cost Prediction System

An end-to-end Machine Learning and interactive analytics application built with **Python**, **Streamlit**, **Scikit-learn**, **Pandas**, **NumPy**, **Plotly**, **Matplotlib**, **Seaborn**, and **tiktoken** to forecast and optimize Large Language Model (LLM) API costs based on token consumption, prompt caching, workload type, and provider rate cards.

## Project Files

| File | Description |
| :--- | :--- |
| `app.py` | Complete Streamlit web application with live token counting, ML cost & output-token predictors, EDA visualizations, model diagnostics, and batch CSV forecasting |
| `ai_token_cost_dataset.csv` | 1,500-row AI API token usage & cost telemetry dataset spanning 41 models across OpenAI, Anthropic, Google Gemini, DeepSeek, and Mistral |
| `requirements.txt` | Python library dependencies |
| `AI_Cost_Prediction_Project_Report.pdf` | Project report with architecture overview, dataset & ML evaluation summary, and application screenshots |

## Key Features

1. **Interactive Token & Cost Predictor**: Supports both manual token configuration and live prompt tokenization via `tiktoken`, predicting output tokens, per-request cost, monthly/annual budget projections, and cross-provider model savings.
2. **Analytics & EDA Dashboard**: Interactive spend trends, task-level cost breakdowns, token-to-cost scatter plots, and Seaborn feature correlation heatmaps.
3. **ML Model Evaluation**: Compares `Linear Regression`, `Ridge Regression`, `Random Forest`, and `Gradient Boosting` pipelines across `R²`, `MAE`, and `RMSE` with Actual vs. Predicted and Feature Importance diagnostics.
4. **Batch Prediction & Dataset Explorer**: Upload CSV workloads for batch cost forecasting and inspect the 41-model rate card.

## Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```
