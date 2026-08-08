import os
import io
import pandas as pd
import plotly.express as px
import streamlit as st
from model import ExpenseCategorizer, BudgetForecaster
import data_generator

# Streamlit Page Configuration
st.set_page_config(
    page_title="Smart Expense Categorizer",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Minimalist Custom CSS
st.markdown("""
<style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 700;
        color: #0F172A;
        text-align: center;
        margin-top: 1rem;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        font-size: 1.05rem;
        color: #64748B;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 1rem;
        text-align: center;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
    }
    .metric-value {
        font-size: 1.6rem;
        font-weight: 700;
        color: #0F172A;
    }
    .metric-label {
        font-size: 0.8rem;
        color: #64748B;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .forecast-card {
        background-color: #F0FDF4;
        border: 1px solid #BBF7D0;
        border-radius: 12px;
        padding: 1.2rem;
        text-align: center;
        margin-bottom: 1.5rem;
    }
    .forecast-value {
        font-size: 2rem;
        font-weight: 800;
        color: #15803D;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def get_model():
    """Loads or trains the ML categorizer model."""
    categorizer = ExpenseCategorizer()
    model_path = "models/categorizer_model.pkl"
    data_path = "data/sample_expenses.csv"

    if categorizer.load_model(model_path):
        return categorizer

    if not os.path.exists(data_path):
        df_new = data_generator.generate_expenses(400)
        os.makedirs("data", exist_ok=True)
        df_new.to_csv(data_path, index=False)

    df_expenses = pd.read_csv(data_path)
    categorizer.train(df_expenses)
    categorizer.save_model(model_path)
    return categorizer


def get_sample_csv_bytes():
    """Returns sample_expenses.csv bytes for easy download in app."""
    sample_path = "data/sample_expenses.csv"
    if not os.path.exists(sample_path):
        os.makedirs("data", exist_ok=True)
        df_sample = data_generator.generate_expenses(400)
        df_sample.to_csv(sample_path, index=False)
    with open(sample_path, "rb") as f:
        return f.read()


categorizer_model = get_model()

# Header
st.markdown('<div class="main-title">💳 Smart Expense Categorizer</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Upload your bank CSV statement to automatically analyze expenses, categorize transactions, and forecast next month\'s budget.</div>', unsafe_allow_html=True)

# ------------------------------------------------------------------------------
# STEP 1: FILE UPLOAD ZONE
# ------------------------------------------------------------------------------
st.markdown("### 📤 Step 1: Upload Bank Statement")

col_up, col_demo = st.columns([3, 1])

with col_up:
    uploaded_file = st.file_uploader(
        "Upload your bank CSV statement (Must contain a 'Description' column)",
        type=["csv"]
    )

with col_demo:
    st.markdown("#### Need a test file?")
    st.markdown("Download our sample bank statement CSV to test the app:")
    st.download_button(
        label="📥 Download Sample CSV",
        data=get_sample_csv_bytes(),
        file_name="sample_expenses.csv",
        mime="text/csv",
        use_container_width=True
    )

st.markdown("---")

# ------------------------------------------------------------------------------
# STEP 2: ANALYZE DATA (ONLY IF FILE IS UPLOADED)
# ------------------------------------------------------------------------------
if uploaded_file is None:
    st.info("ℹ️ **No file uploaded yet.** Upload a CSV bank statement above (or click **Download Sample CSV**) to calculate your categorized expenses and view next month's budget forecast.")
    
    st.markdown("<br>", unsafe_allow_html=True)
    with st.expander("🔍 Test a Single Transaction Description (Optional)"):
        single_desc = st.text_input("Enter transaction text:", placeholder="e.g. Starbucks Coffee, Uber Ride, Target Store")
        if st.button("Categorize Single Purchase"):
            if single_desc.strip():
                res = categorizer_model.predict([single_desc])[0]
                st.success(f"**Predicted Category:** `{res['category']}` (Confidence: `{res['confidence']}%`)")
            else:
                st.warning("Please enter a description.")

else:
    # Read uploaded CSV
    df_raw = pd.read_csv(uploaded_file)
    
    # Detect description, amount, and date columns
    desc_col = None
    amount_col = None
    date_col = None
    
    for col in df_raw.columns:
        col_lower = col.lower()
        if not desc_col and col_lower in ["description", "desc", "transaction", "payee", "title", "name"]:
            desc_col = col
        if not amount_col and col_lower in ["amount", "amt", "price", "cost", "value", "spent"]:
            amount_col = col
        if not date_col and col_lower in ["date", "time", "timestamp"]:
            date_col = col

    if not desc_col:
        st.error("❌ Could not find a 'Description' column in your CSV. Please ensure your CSV has a column header named 'Description'.")
    else:
        # Run ML Categorizer
        descriptions = df_raw[desc_col].astype(str).tolist()
        predictions = categorizer_model.predict(descriptions)

        df_processed = df_raw.copy()
        df_processed["Category"] = [p["category"] for p in predictions]
        df_processed["Confidence_%"] = [p["confidence"] for p in predictions]

        st.markdown("### 📊 Step 2: Categorized Expenses & Overview")

        # Summary Metrics
        m1, m2, m3, m4 = st.columns(4)

        with m1:
            st.markdown(f'<div class="metric-card"><div class="metric-label">Total Transactions</div><div class="metric-value">{len(df_processed)}</div></div>', unsafe_allow_html=True)

        if amount_col:
            total_spent = df_processed[amount_col].sum()
            avg_spent = df_processed[amount_col].mean()
            top_cat = df_processed.groupby('Category')[amount_col].sum().idxmax()
            
            # Calculate months count
            num_months = 1
            if date_col:
                try:
                    dates = pd.to_datetime(df_processed[date_col])
                    num_months = max(dates.dt.to_period('M').nunique(), 1)
                except Exception:
                    num_months = 1

            monthly_avg = total_spent / num_months
            
            with m2:
                st.markdown(f'<div class="metric-card"><div class="metric-label">Total Cumulative Spent ({num_months} mos)</div><div class="metric-value">${total_spent:,.2f}</div></div>', unsafe_allow_html=True)
            with m3:
                st.markdown(f'<div class="metric-card"><div class="metric-label">Avg Monthly Spend</div><div class="metric-value">${monthly_avg:,.2f}</div></div>', unsafe_allow_html=True)
            with m4:
                st.markdown(f'<div class="metric-card"><div class="metric-label">Top Category</div><div class="metric-value" style="font-size:1.2rem;">{top_cat}</div></div>', unsafe_allow_html=True)
        else:
            top_cat = df_processed['Category'].mode()[0]
            with m2:
                st.markdown(f'<div class="metric-card"><div class="metric-label">Top Category</div><div class="metric-value" style="font-size:1.2rem;">{top_cat}</div></div>', unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # Visual Charts
        c1, c2 = st.columns(2)

        with c1:
            st.markdown("#### Spending Breakdown by Category")
            if amount_col:
                cat_df = df_processed.groupby('Category')[amount_col].sum().reset_index()
                fig_pie = px.pie(cat_df, values=amount_col, names='Category', hole=0.4, color_discrete_sequence=px.colors.qualitative.Set2)
            else:
                cat_df = df_processed['Category'].value_counts().reset_index()
                cat_df.columns = ['Category', 'Count']
                fig_pie = px.pie(cat_df, values='Count', names='Category', hole=0.4, color_discrete_sequence=px.colors.qualitative.Set2)
            
            st.plotly_chart(fig_pie, use_container_width=True)

        with c2:
            st.markdown("#### Transactions Count by Category")
            count_df = df_processed['Category'].value_counts().reset_index()
            count_df.columns = ['Category', 'Count']
            fig_bar = px.bar(count_df, x='Category', y='Count', color='Category', text_auto=True)
            fig_bar.update_layout(showlegend=False)
            st.plotly_chart(fig_bar, use_container_width=True)

        st.markdown("---")

        # ----------------------------------------------------------------------
        # STEP 3: NEXT MONTH BUDGET FORECAST
        # ----------------------------------------------------------------------
        st.markdown("### 🔮 Step 3: Projected Next Month Budget Forecast")
        st.markdown("Based on your uploaded statement's spending patterns, here is your estimated budget requirement for next month:")

        # Prepare forecast data
        df_for_forecast = df_processed.copy()
        if amount_col and amount_col != "Amount":
            df_for_forecast["Amount"] = df_for_forecast[amount_col]
        if not date_col:
            df_for_forecast["Date"] = "2026-08-01"
        else:
            df_for_forecast["Date"] = df_for_forecast[date_col]

        forecast_res = BudgetForecaster.forecast_next_month(df_for_forecast)
        proj_total = forecast_res["total_forecast"]
        proj_cats = forecast_res["category_forecast"]

        fc_col1, fc_col2 = st.columns([1, 1])

        with fc_col1:
            st.markdown(f'''
            <div class="forecast-card">
                <div class="metric-label" style="color: #166534;">Estimated Next Month Budget Needed</div>
                <div class="forecast-value">${proj_total:,.2f}</div>
            </div>
            ''', unsafe_allow_html=True)

            st.markdown("##### Category Budget Allocation:")
            df_fc_table = pd.DataFrame(list(proj_cats.items()), columns=["Category", "Projected Budget ($)"]).sort_values(by="Projected Budget ($)", ascending=False)
            st.dataframe(df_fc_table, use_container_width=True, hide_index=True)

        with fc_col2:
            fig_fc_bar = px.bar(
                df_fc_table,
                x="Category",
                y="Projected Budget ($)",
                color="Category",
                title="Category Budget Breakdown",
                text_auto=".2f"
            )
            fig_fc_bar.update_layout(showlegend=False)
            st.plotly_chart(fig_fc_bar, use_container_width=True)

        st.markdown("---")

        # Categorized Table & Download Button
        st.markdown("### 📄 Categorized Transactions Table")
        st.dataframe(df_processed, use_container_width=True, hide_index=True)

        csv_buffer = io.StringIO()
        df_processed.to_csv(csv_buffer, index=False)
        st.download_button(
            label="📥 Download Categorized CSV Statement",
            data=csv_buffer.getvalue(),
            file_name="categorized_expenses.csv",
            mime="text/csv",
            type="primary"
        )
