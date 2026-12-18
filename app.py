"""
AI Cost Prediction System (Token & Model Economics Predictor)
-----------------------------------------------------------
A machine learning and analytics application built with Streamlit, Scikit-learn,
Pandas, NumPy, Plotly, Matplotlib, Seaborn, and tiktoken to predict LLM API costs
from token counts, caching behavior, prompt text, and model pricing tiers.
"""

from __future__ import annotations

import os
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
import streamlit as st
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    import tiktoken
except ImportError:  # pragma: no cover
    tiktoken = None


DATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ai_token_cost_dataset.csv")


st.set_page_config(
    page_title="AI Cost Prediction System",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle styling for KPI cards and clean visual hierarchy
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    div[data-testid="stMetric"] {
        background: linear-gradient(135deg, rgba(30,41,59,0.06), rgba(59,130,246,0.07));
        border: 1px solid rgba(100,116,139,0.22);
        border-radius: 12px;
        padding: 14px 16px;
    }
    .highlight-box {
        padding: 14px 18px;
        border-radius: 10px;
        background: rgba(16, 185, 129, 0.08);
        border-left: 4px solid #10b981;
        margin-bottom: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_dataset(path: str) -> pd.DataFrame:
    """Load and enrich the AI token usage and cost dataset."""
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    df["month"] = df["date"].dt.to_period("M").astype(str)
    df["input_cost_usd"] = (df["uncached_input_tokens"] / 1_000_000.0) * df["input_rate_per_1m"]
    df["cached_cost_usd"] = (df["cached_tokens"] / 1_000_000.0) * df["cached_rate_per_1m"]
    df["output_cost_usd"] = (df["output_tokens"] / 1_000_000.0) * df["output_rate_per_1m"]
    df["no_cache_cost_usd"] = (
        (df["input_tokens"] / 1_000_000.0) * df["input_rate_per_1m"] + df["output_cost_usd"]
    )
    df["cache_savings_usd"] = np.maximum(0.0, df["no_cache_cost_usd"] - df["total_cost_usd"])
    return df


@st.cache_data
def build_model_catalog(df: pd.DataFrame) -> pd.DataFrame:
    """Extract unique per-model rate-card metadata from the dataset."""
    catalog = (
        df.sort_values("long_context_triggered")
        .groupby(["provider", "model", "model_id"], as_index=False)
        .agg(
            context_window=("context_window", "max"),
            input_rate_per_1m=("input_rate_per_1m", "min"),
            cached_rate_per_1m=("cached_rate_per_1m", "min"),
            output_rate_per_1m=("output_rate_per_1m", "min"),
            avg_latency_ms=("latency_ms", "mean"),
            supports_caching=("cached_tokens", lambda s: bool((s > 0).any())),
        )
    )
    return catalog.sort_values(["provider", "input_rate_per_1m", "model"]).reset_index(drop=True)


def count_prompt_tokens(text: str, model_id: str) -> Tuple[int, str]:
    """Count exact BPE tokens using tiktoken when available, falling back to heuristic."""
    if not text.strip():
        return 0, "empty"
    if tiktoken is not None:
        try:
            enc = tiktoken.get_encoding("o200k_base")
            return len(enc.encode(text)), "tiktoken (o200k_base)"
        except Exception:
            try:
                enc = tiktoken.get_encoding("cl100k_base")
                return len(enc.encode(text)), "tiktoken (cl100k_base)"
            except Exception:
                pass
    # Fallback heuristic (~4 chars per token)
    return max(1, int(round(len(text) / 3.9))), "heuristic (~3.9 chars/token)"


def make_regressor(name: str, log_target: bool = False):
    """Return a configured scikit-learn regression estimator (optionally log-scaled for costs)."""
    if name == "Linear Regression":
        return LinearRegression()
    if name == "Ridge Regression":
        return Ridge(alpha=1.0, random_state=42)
    if name == "Random Forest":
        base = RandomForestRegressor(n_estimators=180, max_depth=14, random_state=42, n_jobs=-1)
    elif name == "Gradient Boosting":
        base = GradientBoostingRegressor(n_estimators=220, learning_rate=0.06, max_depth=4, random_state=42)
    else:
        raise ValueError(f"Unsupported model: {name}")

    if log_target:
        # Log1p on millidollars prevents negative cost predictions and preserves relative accuracy across scales
        return TransformedTargetRegressor(
            regressor=base,
            func=lambda y: np.log1p(np.maximum(0.0, y) * 1000.0),
            inverse_func=lambda z: np.expm1(np.clip(z, -20.0, 20.0)) / 1000.0,
        )
    return base


@st.cache_resource
def train_ml_models(df: pd.DataFrame) -> Dict[str, dict]:
    """
    Train two complementary ML pipelines:
      1. Pre-Execution Cost Predictor: predicts total_cost_usd BEFORE generation (without output_tokens).
      2. Output Token Predictor: predicts expected output_tokens from prompt/task/model features.
      3. Full-Telemetry Cost Predictor: predicts total_cost_usd when input, cached, and output tokens are known.
    """
    cat_cols = ["provider", "model", "task_type"]

    pre_num_cols = [
        "prompt_chars",
        "input_tokens",
        "cached_tokens",
        "cache_hit_ratio",
        "temperature",
        "long_context_triggered",
        "input_rate_per_1m",
        "cached_rate_per_1m",
        "output_rate_per_1m",
    ]
    full_num_cols = pre_num_cols + ["output_tokens", "total_tokens"]

    model_names = ["Linear Regression", "Ridge Regression", "Random Forest", "Gradient Boosting"]

    def _fit_suite(feature_cols_num, target_col, log_target: bool = False):
        features = cat_cols + feature_cols_num
        X = df[features]
        y = df[target_col]
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        results = {}
        metrics_rows = []
        for mname in model_names:
            preproc = ColumnTransformer(
                transformers=[
                    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
                    ("num", StandardScaler(), feature_cols_num),
                ]
            )
            pipe = Pipeline([("prep", preproc), ("reg", make_regressor(mname, log_target=log_target))])
            pipe.fit(X_train, y_train)
            preds = np.maximum(0.0, pipe.predict(X_test))

            r2 = float(r2_score(y_test, preds))
            mae = float(mean_absolute_error(y_test, preds))
            rmse = float(root_mean_squared_error(y_test, preds))
            metrics_rows.append({"Model": mname, "R2 Score": r2, "MAE": mae, "RMSE": rmse})
            results[mname] = {
                "pipeline": pipe,
                "y_test": y_test.values,
                "y_pred": preds,
                "r2": r2,
                "mae": mae,
                "rmse": rmse,
            }
        metrics_df = pd.DataFrame(metrics_rows).sort_values("R2 Score", ascending=False).reset_index(drop=True)
        best_name = metrics_df.iloc[0]["Model"]
        return {
            "models": results,
            "metrics": metrics_df,
            "best_name": best_name,
            "best_pipeline": results[best_name]["pipeline"],
            "features": features,
        }

    return {
        "pre_cost": _fit_suite(pre_num_cols, "total_cost_usd", log_target=True),
        "out_tokens": _fit_suite(pre_num_cols, "output_tokens", log_target=False),
        "full_cost": _fit_suite(full_num_cols, "total_cost_usd", log_target=True),
    }


def extract_feature_importance(pipeline: Pipeline, top_n: int = 12) -> pd.DataFrame:
    """Extract feature importance or absolute coefficients from a fitted pipeline."""
    prep: ColumnTransformer = pipeline.named_steps["prep"]
    reg = pipeline.named_steps["reg"]
    if hasattr(reg, "regressor_"):
        reg = reg.regressor_
    feat_names = prep.get_feature_names_out()
    clean_names = [n.replace("cat__", "").replace("num__", "") for n in feat_names]

    if hasattr(reg, "feature_importances_"):
        scores = reg.feature_importances_
    elif hasattr(reg, "coef_"):
        scores = np.abs(reg.coef_)
    else:
        return pd.DataFrame(columns=["Feature", "Importance"])

    imp_df = (
        pd.DataFrame({"Feature": clean_names, "Importance": scores})
        .sort_values("Importance", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )
    return imp_df


def compute_exact_cost(
    input_tokens: int,
    cached_tokens: int,
    output_tokens: int,
    in_rate: float,
    cached_rate: float,
    out_rate: float,
) -> Tuple[float, float, float, float]:
    """Compute exact uncached input, cached input, output, and total USD costs."""
    uncached = max(0, input_tokens - cached_tokens)
    c_in = (uncached / 1_000_000.0) * in_rate
    c_cache = (cached_tokens / 1_000_000.0) * cached_rate
    c_out = (output_tokens / 1_000_000.0) * out_rate
    return c_in, c_cache, c_out, c_in + c_cache + c_out


def main() -> None:
    if not os.path.exists(DATA_PATH):
        st.error(f"Dataset not found at `{DATA_PATH}`.")
        st.stop()

    df = load_dataset(DATA_PATH)
    catalog = build_model_catalog(df)
    ml_suite = train_ml_models(df)

    # Sidebar
    st.sidebar.title("🤖 AI Cost Predictor")
    st.sidebar.caption("Token Economics & ML Cost Forecasting")

    page = st.sidebar.radio(
        "Navigation",
        [
            "Cost Predictor & Simulator",
            "Analytics & EDA Dashboard",
            "ML Model Evaluation",
            "Batch Prediction & Dataset",
        ],
    )

    st.sidebar.divider()
    st.sidebar.markdown("**Dataset Snapshot**")
    st.sidebar.write(f"• Records: **{len(df):,}**")
    st.sidebar.write(f"• Providers: **{df['provider'].nunique()}**")
    st.sidebar.write(f"• Models: **{df['model'].nunique()}**")
    st.sidebar.write(
        f"• Best Full-Cost R²: **{ml_suite['full_cost']['metrics'].iloc[0]['R2 Score']:.4f}**"
    )
    st.sidebar.write(
        f"• Best Output-Token R²: **{ml_suite['out_tokens']['metrics'].iloc[0]['R2 Score']:.4f}**"
    )

    st.title("AI Cost Prediction System")
    st.caption(
        "Predict LLM API costs from input/output tokens, prompt caching, context tier, and model pricing across OpenAI, Anthropic, Google Gemini, DeepSeek, and Mistral."
    )

    # ------------------------------------------------------------------ #
    # PAGE 1: COST PREDICTOR & SIMULATOR
    # ------------------------------------------------------------------ #
    if page == "Cost Predictor & Simulator":
        st.subheader("1. Interactive Token & Cost Predictor")

        col_left, col_right = st.columns([1.15, 1.0], gap="large")

        with col_left:
            providers = sorted(catalog["provider"].unique())
            default_prov_idx = providers.index("OpenAI") if "OpenAI" in providers else 0
            selected_provider = st.selectbox("AI Provider", providers, index=default_prov_idx)

            provider_models = catalog[catalog["provider"] == selected_provider]
            model_list = provider_models["model"].tolist()
            default_model_idx = model_list.index("GPT-6.2 Sol") if "GPT-6.2 Sol" in model_list else 0
            selected_model = st.selectbox("Model", model_list, index=default_model_idx)
            model_row = provider_models[provider_models["model"] == selected_model].iloc[0]

            task_types = sorted(df["task_type"].unique())
            default_task_idx = task_types.index("Code Generation") if "Code Generation" in task_types else 0
            selected_task = st.selectbox("Workload / Task Type", task_types, index=default_task_idx)

            input_mode = st.radio(
                "Token Input Method",
                ["Manual Token Slider / Entry", "Live Prompt Text (tiktoken)"],
                horizontal=True,
            )

            if input_mode == "Live Prompt Text (tiktoken)":
                default_prompt = (
                    "Analyze the quarterly customer support transcripts, extract top 5 recurring "
                    "product issues, classify sentiment, and generate an executive JSON summary."
                )
                prompt_text = st.text_area("Paste Prompt / Document", value=default_prompt, height=120)
                counted_tokens, tok_method = count_prompt_tokens(prompt_text, model_row["model_id"])
                multiplier = st.number_input(
                    "Repeat / Context Multiplier (e.g., RAG chunks)",
                    min_value=1,
                    max_value=500,
                    value=10,
                    step=1,
                )
                input_tokens = max(1, counted_tokens * multiplier)
                prompt_chars = len(prompt_text) * multiplier
                st.info(f"Tokenized `{counted_tokens:,}` base tokens via `{tok_method}` × {multiplier} = **{input_tokens:,} input tokens**.")
            else:
                input_tokens = st.number_input(
                    "Input Tokens",
                    min_value=10,
                    max_value=int(model_row["context_window"]),
                    value=12000,
                    step=500,
                )
                prompt_chars = int(round(input_tokens * 3.9))

            c1, c2 = st.columns(2)
            with c1:
                max_cache = 0.85 if model_row["supports_caching"] else 0.0
                cache_pct = st.slider(
                    "Prompt Cache Hit (%)",
                    min_value=0,
                    max_value=int(max_cache * 100),
                    value=30 if model_row["supports_caching"] else 0,
                    disabled=not model_row["supports_caching"],
                )
                cache_hit_ratio = cache_pct / 100.0
                cached_tokens = int(round(input_tokens * cache_hit_ratio))
            with c2:
                temperature = st.slider("Temperature", min_value=0.0, max_value=1.0, value=0.25, step=0.05)

            daily_requests = st.number_input(
                "Expected Daily API Requests", min_value=1, max_value=10_000_000, value=1500, step=100
            )

            output_mode = st.radio(
                "Output Token Estimation Mode",
                ["Auto-Predict Output Tokens via ML", "Specify Expected Output Tokens"],
                horizontal=True,
            )

            # Determine effective rates (check long-context rows in dataset if any)
            model_hist = df[df["model"] == selected_model]
            lc_rows = model_hist[model_hist["long_context_triggered"] == 1]
            long_ctx_triggered = 0
            in_rate = float(model_row["input_rate_per_1m"])
            cached_rate = float(model_row["cached_rate_per_1m"])
            out_rate = float(model_row["output_rate_per_1m"])
            if not lc_rows.empty and input_tokens > 272_000:
                long_ctx_triggered = 1
                in_rate = float(lc_rows["input_rate_per_1m"].iloc[0])
                cached_rate = float(lc_rows["cached_rate_per_1m"].iloc[0])
                out_rate = float(lc_rows["output_rate_per_1m"].iloc[0])

            pre_features = pd.DataFrame(
                [
                    {
                        "provider": selected_provider,
                        "model": selected_model,
                        "task_type": selected_task,
                        "prompt_chars": prompt_chars,
                        "input_tokens": input_tokens,
                        "cached_tokens": cached_tokens,
                        "cache_hit_ratio": cache_hit_ratio,
                        "temperature": temperature,
                        "long_context_triggered": long_ctx_triggered,
                        "input_rate_per_1m": in_rate,
                        "cached_rate_per_1m": cached_rate,
                        "output_rate_per_1m": out_rate,
                    }
                ]
            )

            predicted_out_tokens = int(
                max(20, round(float(ml_suite["out_tokens"]["best_pipeline"].predict(pre_features)[0])))
            )

            if output_mode == "Specify Expected Output Tokens":
                output_tokens = st.number_input(
                    "Expected Output Tokens",
                    min_value=1,
                    max_value=200_000,
                    value=predicted_out_tokens,
                    step=50,
                )
            else:
                output_tokens = predicted_out_tokens
                st.caption(
                    f"ML ({ml_suite['out_tokens']['best_name']}) predicts **{output_tokens:,} output tokens** for `{selected_task}` on `{selected_model}`."
                )

        # Build full telemetry row & predict
        full_features = pre_features.copy()
        full_features["output_tokens"] = output_tokens
        full_features["total_tokens"] = input_tokens + output_tokens

        ml_pre_cost = float(max(0.0, ml_suite["pre_cost"]["best_pipeline"].predict(pre_features)[0]))
        ml_full_cost = float(max(0.0, ml_suite["full_cost"]["best_pipeline"].predict(full_features)[0]))
        c_in, c_cache, c_out, exact_cost = compute_exact_cost(
            input_tokens, cached_tokens, output_tokens, in_rate, cached_rate, out_rate
        )
        monthly_cost = exact_cost * daily_requests * 30
        annual_cost = exact_cost * daily_requests * 365

        with col_right:
            st.markdown("### Prediction Output")
            m1, m2 = st.columns(2)
            m1.metric("Predicted Request Cost (ML)", f"${ml_full_cost:.6f}")
            m2.metric("Exact Rate-Card Cost", f"${exact_cost:.6f}")

            m3, m4 = st.columns(2)
            m3.metric("Monthly Spend (30d)", f"${monthly_cost:,.2f}")
            m4.metric("Annual Spend (365d)", f"${annual_cost:,.2f}")

            st.markdown(
                f"""
                <div class="highlight-box">
                <b>Token & Rate Summary ({selected_model})</b><br/>
                • Context Window: <b>{int(model_row['context_window']):,}</b> tokens |
                  Input: <b>${in_rate:.2f}/1M</b> | Cached: <b>${cached_rate:.3f}/1M</b> | Output: <b>${out_rate:.2f}/1M</b><br/>
                • Pre-Execution ML Forecast (before knowing output tokens): <b>${ml_pre_cost:.6f}/req</b>
                </div>
                """,
                unsafe_allow_html=True,
            )

            breakdown_df = pd.DataFrame(
                {
                    "Component": ["Uncached Input", "Cached Input", "Output Generation"],
                    "Cost (USD)": [c_in, c_cache, c_out],
                }
            )
            fig_bd = px.bar(
                breakdown_df,
                x="Component",
                y="Cost (USD)",
                color="Component",
                text_auto=".6f",
                title="Per-Request Cost Breakdown (USD)",
                color_discrete_sequence=["#3b82f6", "#10b981", "#f59e0b"],
            )
            fig_bd.update_layout(showlegend=False, height=300, margin=dict(t=45, b=20, l=20, r=20))
            st.plotly_chart(fig_bd, width="stretch")

        st.divider()
        st.subheader("2. Cross-Provider Cost Optimization Recommendations")
        st.caption(
            f"Comparing all models supporting ≥ {input_tokens:,} context tokens for `{input_tokens:,}` input & `{output_tokens:,}` output tokens."
        )

        eligible = catalog[catalog["context_window"] >= (input_tokens + output_tokens)].copy()
        opt_rows = []
        for _, r in eligible.iterrows():
            eff_cached = int(round(input_tokens * cache_hit_ratio)) if r["supports_caching"] else 0
            _, _, _, alt_cost = compute_exact_cost(
                input_tokens,
                eff_cached,
                output_tokens,
                float(r["input_rate_per_1m"]),
                float(r["cached_rate_per_1m"]),
                float(r["output_rate_per_1m"]),
            )
            savings_pct = ((exact_cost - alt_cost) / exact_cost * 100.0) if exact_cost > 0 else 0.0
            opt_rows.append(
                {
                    "Provider": r["provider"],
                    "Model": r["model"],
                    "Cost / Req (USD)": round(alt_cost, 6),
                    "Monthly Cost (USD)": round(alt_cost * daily_requests * 30, 2),
                    "Savings vs Selected (%)": round(savings_pct, 1),
                    "Est. Latency (ms)": int(round(r["avg_latency_ms"])),
                }
            )
        opt_df = pd.DataFrame(opt_rows).sort_values("Cost / Req (USD)").reset_index(drop=True)
        st.dataframe(opt_df.head(12), width="stretch", hide_index=True)

    # ------------------------------------------------------------------ #
    # PAGE 2: ANALYTICS & EDA DASHBOARD
    # ------------------------------------------------------------------ #
    elif page == "Analytics & EDA Dashboard":
        st.subheader("Exploratory Data Analysis & Token Cost Insights")

        f1, f2 = st.columns(2)
        with f1:
            sel_providers = st.multiselect(
                "Filter Providers", sorted(df["provider"].unique()), default=sorted(df["provider"].unique())
            )
        with f2:
            sel_tasks = st.multiselect(
                "Filter Task Types", sorted(df["task_type"].unique()), default=sorted(df["task_type"].unique())
            )

        fdf = df[df["provider"].isin(sel_providers) & df["task_type"].isin(sel_tasks)]
        if fdf.empty:
            st.warning("No rows match the selected filters.")
            st.stop()

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Total API Requests", f"{len(fdf):,}")
        k2.metric("Total Tokens Processed", f"{fdf['total_tokens'].sum() / 1e6:.2f}M")
        k3.metric("Total API Spend", f"${fdf['total_cost_usd'].sum():,.2f}")
        k4.metric("Prompt Cache Savings", f"${fdf['cache_savings_usd'].sum():,.2f}")

        c1, c2 = st.columns(2)
        with c1:
            monthly_prov = fdf.groupby(["month", "provider"], as_index=False)["total_cost_usd"].sum()
            fig_trend = px.line(
                monthly_prov,
                x="month",
                y="total_cost_usd",
                color="provider",
                markers=True,
                title="Monthly AI API Spend by Provider (USD)",
                labels={"month": "Month", "total_cost_usd": "Total Cost (USD)", "provider": "Provider"},
            )
            st.plotly_chart(fig_trend, width="stretch")

        with c2:
            task_summary = (
                fdf.groupby("task_type", as_index=False)
                .agg(avg_cost=("total_cost_usd", "mean"), avg_tokens=("total_tokens", "mean"))
                .sort_values("avg_cost", ascending=False)
            )
            fig_task = px.bar(
                task_summary,
                x="task_type",
                y="avg_cost",
                color="avg_tokens",
                title="Average Cost per Request by Task Type",
                labels={"task_type": "Task Type", "avg_cost": "Avg Cost (USD)", "avg_tokens": "Avg Tokens"},
                color_continuous_scale="Blues",
            )
            st.plotly_chart(fig_task, width="stretch")

        c3, c4 = st.columns(2)
        with c3:
            fig_scatter = px.scatter(
                fdf.sample(min(700, len(fdf)), random_state=42),
                x="total_tokens",
                y="total_cost_usd",
                color="provider",
                size="output_rate_per_1m",
                hover_data=["model", "task_type", "cache_hit_ratio"],
                title="Total Tokens vs. Request Cost (USD)",
                labels={"total_tokens": "Total Tokens", "total_cost_usd": "Total Cost (USD)"},
            )
            st.plotly_chart(fig_scatter, width="stretch")

        with c4:
            # Seaborn + Matplotlib statistical correlation heatmap
            num_cols = [
                "input_tokens",
                "cached_tokens",
                "output_tokens",
                "input_rate_per_1m",
                "output_rate_per_1m",
                "latency_ms",
                "total_cost_usd",
            ]
            corr = fdf[num_cols].corr()
            fig_hm, ax = plt.subplots(figsize=(6.5, 4.4))
            sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", linewidths=0.5, ax=ax)
            ax.set_title("Feature Correlation Heatmap (Seaborn)")
            plt.tight_layout()
            st.pyplot(fig_hm)
            plt.close(fig_hm)

    # ------------------------------------------------------------------ #
    # PAGE 3: ML MODEL EVALUATION
    # ------------------------------------------------------------------ #
    elif page == "ML Model Evaluation":
        st.subheader("Scikit-learn Regression Model Training & Evaluation")

        target_choice = st.radio(
            "Select Prediction Target",
            [
                "Full-Telemetry Cost Prediction (total_cost_usd)",
                "Pre-Execution Cost Prediction (total_cost_usd without output_tokens)",
                "Output Token Prediction (output_tokens)",
            ],
            horizontal=False,
        )
        key = (
            "full_cost"
            if target_choice.startswith("Full-Telemetry")
            else ("pre_cost" if target_choice.startswith("Pre-Execution") else "out_tokens")
        )
        suite = ml_suite[key]

        st.markdown("#### Model Comparison Metrics (80/20 Train-Test Split)")
        metrics_disp = suite["metrics"].copy()
        metrics_disp["R2 Score"] = metrics_disp["R2 Score"].map(lambda v: round(v, 4))
        metrics_disp["MAE"] = metrics_disp["MAE"].map(lambda v: round(v, 5))
        metrics_disp["RMSE"] = metrics_disp["RMSE"].map(lambda v: round(v, 5))
        st.dataframe(metrics_disp, width="stretch", hide_index=True)

        chosen_model = st.selectbox(
            "Inspect Model Diagnostics",
            suite["metrics"]["Model"].tolist(),
            index=0,
        )
        res = suite["models"][chosen_model]

        c1, c2 = st.columns(2)
        with c1:
            diag_df = pd.DataFrame({"Actual": res["y_test"], "Predicted": res["y_pred"]})
            fig_ap = px.scatter(
                diag_df,
                x="Actual",
                y="Predicted",
                opacity=0.65,
                title=f"Actual vs. Predicted ({chosen_model}, R² = {res['r2']:.4f})",
            )
            max_val = float(max(diag_df["Actual"].max(), diag_df["Predicted"].max()))
            fig_ap.add_trace(
                go.Scatter(
                    x=[0, max_val],
                    y=[0, max_val],
                    mode="lines",
                    name="Ideal Fit (y = x)",
                    line=dict(color="red", dash="dash"),
                )
            )
            st.plotly_chart(fig_ap, width="stretch")

        with c2:
            imp_df = extract_feature_importance(res["pipeline"], top_n=12)
            fig_imp = px.bar(
                imp_df.sort_values("Importance", ascending=True),
                x="Importance",
                y="Feature",
                orientation="h",
                title=f"Top 12 Influential Features ({chosen_model})",
                color="Importance",
                color_continuous_scale="Teal",
            )
            st.plotly_chart(fig_imp, width="stretch")

    # ------------------------------------------------------------------ #
    # PAGE 4: BATCH PREDICTION & DATASET
    # ------------------------------------------------------------------ #
    else:
        st.subheader("Batch CSV Cost Predictor & Dataset Explorer")

        st.markdown("#### 1. Batch Cost Prediction via CSV Upload")
        sample_cols = [
            "provider",
            "model",
            "task_type",
            "prompt_chars",
            "input_tokens",
            "cached_tokens",
            "cache_hit_ratio",
            "temperature",
            "long_context_triggered",
            "input_rate_per_1m",
            "cached_rate_per_1m",
            "output_rate_per_1m",
        ]
        sample_batch = df[sample_cols].head(10).copy()
        st.download_button(
            label="Download Sample Batch Input CSV",
            data=sample_batch.to_csv(index=False).encode("utf-8"),
            file_name="sample_ai_cost_batch.csv",
            mime="text/csv",
        )

        uploaded = st.file_uploader("Upload CSV for Batch Token & Cost Prediction", type=["csv"])
        if uploaded is not None:
            batch_df = pd.read_csv(uploaded)
            missing = [c for c in sample_cols if c not in batch_df.columns]
            if missing:
                st.error(f"Uploaded CSV is missing required columns: {missing}")
            else:
                pred_out = np.maximum(
                    10, np.round(ml_suite["out_tokens"]["best_pipeline"].predict(batch_df[sample_cols]))
                ).astype(int)
                batch_full = batch_df[sample_cols].copy()
                batch_full["output_tokens"] = pred_out
                batch_full["total_tokens"] = batch_full["input_tokens"] + pred_out
                pred_cost = np.maximum(
                    0.0, ml_suite["full_cost"]["best_pipeline"].predict(batch_full)
                )
                result_df = batch_df.copy()
                result_df["predicted_output_tokens"] = pred_out
                result_df["predicted_cost_usd"] = np.round(pred_cost, 6)
                st.success(
                    f"Predicted costs for {len(result_df)} rows — Total Estimated Spend: ${result_df['predicted_cost_usd'].sum():,.4f}"
                )
                st.dataframe(result_df, width="stretch")
                st.download_button(
                    label="Download Predicted Results CSV",
                    data=result_df.to_csv(index=False).encode("utf-8"),
                    file_name="predicted_ai_costs.csv",
                    mime="text/csv",
                )

        st.divider()
        st.markdown("#### 2. Dataset & Model Rate-Card Explorer")
        tab_data, tab_rates = st.tabs(["Dataset Preview (1,500 Rows)", "41-Model Rate Card"])
        with tab_data:
            st.dataframe(df.head(100), width="stretch", hide_index=True)
        with tab_rates:
            st.dataframe(catalog, width="stretch", hide_index=True)


if __name__ == "__main__":
    main()
