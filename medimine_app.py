import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import os

# Page Configuration
st.set_page_config(
    page_title="MediMine: Heart Disease Analytics",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- 1. DATA LOADING ---
@st.cache_data
def load_data():
    # Attempt to load the separate CSV file
    file_path = 'heart_disease_data.csv'
    if os.path.exists(file_path):
        df = pd.read_csv(file_path)
    else:
        # Fallback if file is missing (for safety)
        st.error("Dataset file not found! Please ensure 'heart_disease_data.csv' is in the repository.")
        return pd.DataFrame()
    
    df['RiskLabel'] = df['HeartDisease'].map({1: 'High Risk', 0: 'Low Risk'})
    return df

df = load_data()

# Check if data loaded correctly
if df.empty:
    st.stop()

# --- 2. MODEL TRAINING ---
X = df[['Age', 'RestingBP', 'Cholesterol', 'MaxHeartRate']]
y = df['HeartDisease']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
accuracy = accuracy_score(y_test, model.predict(X_test))

# --- 3. SIDEBAR NAVIGATION ---
with st.sidebar:
    st.header("❤️ MediMine")
    st.caption("Data Mining Student Project")
    st.markdown("---")
    
    page = st.radio("Navigation", ["Dashboard", "Raw Dataset", "Visualizations", "Prediction Model"])
    
    st.markdown("---")
    st.metric("Model Accuracy", f"{accuracy:.1%}")
    st.info("Dataset: Submitted Heart Disease Records")

# --- 4. PAGE CONTENT ---

if page == "Dashboard":
    st.title("🏥 Project Dashboard")
    st.markdown("Overview of patient demographics and heart disease prevalence from the provided dataset.")
    
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Total Patients", len(df))
    with c2:
        high_risk_count = df[df['HeartDisease'] == 1].shape[0]
        st.metric("High Risk Cases", high_risk_count, f"{high_risk_count/len(df):.1%} of total")
    with c3:
        st.metric("Avg Cholesterol", int(df['Cholesterol'].mean()), "mg/dl")
    with c4:
        st.metric("Avg Resting BP", int(df['RestingBP'].mean()), "mm Hg")
        
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Risk Distribution by Sex")
        fig_pie = px.sunburst(df, path=['Sex', 'RiskLabel'], color='RiskLabel', 
                              color_discrete_map={'High Risk': '#EF553B', 'Low Risk': '#636EFA'})
        st.plotly_chart(fig_pie, use_container_width=True)
    with col2:
        st.subheader("Age Distribution")
        fig_hist = px.histogram(df, x="Age", color="RiskLabel", nbins=15,
                                color_discrete_map={'High Risk': '#EF553B', 'Low Risk': '#636EFA'})
        st.plotly_chart(fig_hist, use_container_width=True)

elif page == "Raw Dataset":
    st.title("📂 Patient Data Repository")
    st.markdown("This table reflects the contents of the `heart_disease_data.csv` file.")
    
    filter_risk = st.multiselect("Filter by Risk Status", options=['High Risk', 'Low Risk'], default=['High Risk', 'Low Risk'])
    filtered_df = df[df['RiskLabel'].isin(filter_risk)]
    
    st.dataframe(filtered_df, use_container_width=True)
    st.caption(f"Showing {len(filtered_df)} records.")

elif page == "Visualizations":
    st.title("📊 Data Mining & Visualization")
    tab1, tab2 = st.tabs(["Correlation Analysis", "3D Mining"])
    
    with tab1:
        st.subheader("Cholesterol vs. Age")
        fig_scatter = px.scatter(df, x="Age", y="Cholesterol", color="RiskLabel", size="RestingBP",
                                 color_discrete_map={'High Risk': '#EF553B', 'Low Risk': '#636EFA'})
        st.plotly_chart(fig_scatter, use_container_width=True)
        
    with tab2:
        st.subheader("3D Cluster Analysis")
        fig_3d = px.scatter_3d(df, x='Age', y='MaxHeartRate', z='RestingBP',
                              color='RiskLabel', opacity=0.8,
                              color_discrete_map={'High Risk': '#EF553B', 'Low Risk': '#636EFA'})
        st.plotly_chart(fig_3d, use_container_width=True)

elif page == "Prediction Model":
    st.title("🤖 AI Diagnostic Assistant")
    st.markdown("Input patient vitals to see how the model classifies risk based on the learned patterns.")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        p_age = st.number_input("Age", 20, 100, 55)
        p_bp = st.slider("Resting Blood Pressure", 80, 200, 130)
        p_chol = st.slider("Cholesterol", 100, 500, 240)
        p_hr = st.slider("Max Heart Rate", 60, 220, 140)
        predict_btn = st.button("Analyze Risk", type="primary")

    with col2:
        if predict_btn:
            input_data = pd.DataFrame({'Age': [p_age], 'RestingBP': [p_bp], 'Cholesterol': [p_chol], 'MaxHeartRate': [p_hr]})
            prediction = model.predict(input_data)[0]
            probability = model.predict_proba(input_data)[0][1]
            
            if prediction == 1:
                st.error(f"High Risk Detected ({probability:.1%} Prob.)")
                st.info("Medical recommendation: Targeted screenings for cardiovascular symptoms.")
            else:
                st.success(f"Low Risk ({probability:.1%} Prob.)")
                st.info("Medical recommendation: General wellness monitoring.")
            
            fig_gauge = go.Figure(go.Indicator(
                mode = "gauge+number",
                value = probability * 100,
                gauge = {'axis': {'range': [0, 100]}, 'bar': {'color': "#EF553B" if prediction == 1 else "#2ECC71"}}
            ))
            st.plotly_chart(fig_gauge, use_container_width=True)