[README.md](https://github.com/user-attachments/files/25796197/README.md)
# ❤️ MediMine: Heart Disease Analytics

**MediMine** is a data-driven Streamlit application designed for heart disease risk analysis and prediction. Built as a data mining student project, it provides an interactive dashboard to explore patient demographics, visualize complex data relationships, and utilize a machine learning model for risk assessment.

Try here: https://medimineapp-metzg9ygmuabhzuoe5uslp.streamlit.app/

## 🚀 Features

-   **Interactive Dashboard**: Real-time metrics on patient totals, high-risk case prevalence, and average health indicators (Cholesterol, Blood Pressure).
-   **Data Exploration**: A raw dataset viewer with filtering capabilities to inspect individual patient records.
-   **Advanced Visualizations**:
    -   Sunburst charts for sex-based risk distribution.
    -   Age distribution histograms.
    -   3D Cluster Analysis (Age vs. Max Heart Rate vs. Resting BP).
    -   Interactive scatter plots for correlation analysis.
-   **AI Diagnostic Assistant**: A Random Forest classifier that predicts heart disease risk based on Age, Resting Blood Pressure, Cholesterol, and Max Heart Rate.

## 🛠️ Tech Stack

-   **Frontend/App Framework**: [Streamlit](https://streamlit.io/)
-   **Data Analysis**: [Pandas](https://pandas.pydata.org/), [NumPy](https://numpy.org/)
-   **Visualizations**: [Plotly Express & Graph Objects](https://plotly.com/python/)
-   **Machine Learning**: [Scikit-learn](https://scikit-learn.org/) (Random Forest Classifier)

## 📦 Installation & Setup

1.  **Clone the repository**:
    ```bash
    git clone https://github.com/your-username/medimine-app.git
    cd medimine-app
    ```

2.  **Create a virtual environment** (optional but recommended):
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows: venv\Scripts\activate
    ```

3.  **Install dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

4.  **Run the application**:
    ```bash
    streamlit run medimine_app.py
    ```

## 📊 Dataset

The application uses `heart_disease_data.csv`, which includes clinical features such as:
-   `Age`: Patient's age.
-   `Sex`: Patient's gender.
-   `RestingBP`: Resting blood pressure (mm Hg).
-   `Cholesterol`: Serum cholesterol (mg/dl).
-   `MaxHeartRate`: Maximum heart rate achieved.
-   `HeartDisease`: Target variable (1 = High Risk, 0 = Low Risk).

## 🤖 Prediction Model

The underlying model is a **Random Forest Classifier** trained on the provided dataset. It achieves its accuracy by analyzing non-linear relationships between vital signs and heart disease risk. Accuracy metrics are displayed live in the sidebar of the application.

## 📝 License

This project is for educational purposes as part of a Data Mining curriculum.
