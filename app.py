import streamlit as st
import pandas as pd
import pickle


# Configure page settings
st.set_page_config(
    # Title and icon for the browser
    page_title="Perfume recomondation",
    page_icon="🪷",
    # Make the content take up the width of the page
    layout="wide",
)
# Main title and short description
st.write("""
# Perfume recomndiation 

This app predicts your perfect **Perfume**!
""")

# Load trained ML model
model = pickle.load(open("perfume_model.pkl", "rb"))
# Load label encoders
encoders = pickle.load(open("encoders.pkl", "rb"))
# Load scaler used for Age normalization
scaler = pickle.load(open("scaler.pkl", "rb"))
# Load original dataset
df = pd.read_csv("cperfume_dataset.csv")

# Title for user inputt section
st.write("## Find your perfect scent!")
# Create 2-column layout
col1, col2 = st.columns(2)

with col1:
      # Age slider input
    age = st.slider("Age", 15, 60, 25)
   

with col2:
    # Dropdown selections using encoder classes
    gender = st.selectbox("Gender", encoders["Gender"].classes_)
    weather = st.selectbox("Weather", encoders["Weather"].classes_)
    occasion = st.selectbox("Occasion", encoders["Occasion"].classes_)
    strength = st.selectbox("Strength", encoders["Strength"].classes_)

# Predection button
if st.button("Get Recommendation"):
    age_scaled = scaler.transform([[age]])[0][0]  # Scale age value using saved scaler
    input_data = pd.DataFrame([[                  # Create dataframe for prediction input
        age_scaled,
        encoders["Gender"].transform([gender])[0],
        encoders["Weather"].transform([weather])[0],
        encoders["Occasion"].transform([occasion])[0],
        encoders["Strength"].transform([strength])[0]
    ]], columns=["Age","Gender","Weather","Occasion","Strength"])


    pred = model.predict(input_data)[0]                                 # Predict scent class
    probs = model.predict_proba(input_data)[0]                          # Predict probability for all scent classes
    result = encoders["Preferred_Scent"].inverse_transform([pred])[0]   # Convert encoded prediction back to scent name
    labels = encoders["Preferred_Scent"].classes_                       # Get all scent labels

    # Create dataframe for probabilities
    prob_df = pd.DataFrame({
        "Scent": labels,
        "Probability": probs
    }).sort_values(by="Probability", ascending=False)
    # Display result
    st.success(f"Recommended Scent: {result}")                  # Show recommended scent

  
    # Scatter plot
    # Use full dataset (not filtered)
    scatter_df = df[["Age", "Preferred_Scent", "Gender"]].dropna().copy()

    # Convert scent to numeric
    scatter_df["Scent_code"] = scatter_df["Preferred_Scent"].astype("category").cat.codes

    # Plot title
    st.write("## People with similar preferences")
  
# Convert scent to numeric for plotting

    st.scatter_chart(
        scatter_df,
        x="Age",
        y="Preferred_Scent",
        color="Gender"
    )



    # Similar scents
    st.write("""
             ----
    ## You may also like

    """)

    similar = prob_df.iloc[1:4]      # Get top 3 alternative recommendations

    cols = st.columns(3)             # Create 3 columns for displaying alternatives
    for i, (_, row) in enumerate(similar.iterrows()):
        with cols[i]:
              # Display scent name
            st.write(f"""### 
                     {row['Scent']}
                    """)
              # Display  matching precentage
            st.write(f"""
                     Match: {row['Probability']:.2%}
                    """)



    # Feature importance
    st.write("## Why this recommendation?")
     # Get feature importance from model
    importance = model.feature_importances_
    # Create dataframe for visualization
    feat_df = pd.DataFrame({
        "Feature": ["Age","Gender","Weather","Occasion","Strength"],
        "Importance": importance
    }).sort_values(by="Importance", ascending=False)
    # Display area chart
    st.area_chart(feat_df.set_index("Feature"))