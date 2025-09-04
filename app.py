import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# -----------------------------
# 1. Upload dataset
# -----------------------------
st.title("🎓 Student Performance Analyzer")

uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

    # -----------------------------
    # 2. Show summary stats
    # -----------------------------
    st.subheader("Dataset Preview")
    st.dataframe(df.head())

    st.subheader("Summary Statistics")
    st.write(df.describe())

    # Detect numeric columns (subjects)
    numeric_cols = df.select_dtypes(include=["int64", "float64"]).columns.tolist()
    #Remove avg column from data if it exists
    if 'average_score' in numeric_cols:
        numeric_cols.remove('average_score')
    st.write("Detected Subjects:", numeric_cols)


    # -----------------------------
    # 3. Visualizations
    # -----------------------------
    st.subheader("Correlation Heat Map")

    # Correlation heatmap
    fig, ax = plt.subplots()
    sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm", ax=ax)
    st.pyplot(fig)

    #Distribution of score in Gender and subjects
    subject=st.selectbox("Select Subject",numeric_cols)

    st.subheader("Boxplot by gender and Math score")
    fig, ax = plt.subplots()
    sns.boxplot(x='gender',y=df[subject],data=df,ax=ax)
    st.pyplot(fig)


    # Average scores barplot
    if "average_score" in df.columns:
        st.subheader("Score Distribution By Group")
        fig, ax = plt.subplots()
        sns.violinplot(x='Groups',y='average_score',data=df,ax=ax)
        st.pyplot(fig)
        st.subheader("Average ScoreBar Plot")
        fig, ax = plt.subplots()
        sns.barplot(x="parental level of education", y="average_score", data=df, errorbar=None, ax=ax)
        plt.xticks(rotation=45)
        st.pyplot(fig)

    
    # 4. User Input → Pass/Fail
    
    st.subheader("Predict Student Result")

    students_score = {}
    for col in numeric_cols:
        students_score[col] = st.number_input(f"{col} Score",0,100,50)
    

    avg_score = sum(students_score.values())/len(students_score)
    if st.button("Check Result"):
        if avg_score >= 50:
            st.success(f"✅ Student Passed! (Average: {avg_score:.2f})")
        else:
            st.error(f"❌ Student Failed! (Average: {avg_score:.2f})")

    
    # 5. Optional Filters
   
    st.subheader("Filter Students")

    gender = st.selectbox("Select Gender", ["All"] + df["gender"].unique().tolist())
    if gender != "All":
        st.dataframe(df[df["gender"] == gender])

    prep = st.selectbox("Select Test Preparation", ["All"] + df["test preparation course"].unique().tolist())
    if prep != "All":
        st.dataframe(df[df["test preparation course"] == prep])
