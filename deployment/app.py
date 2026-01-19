
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from huggingface_hub import hf_hub_download

# Configuration
MODEL_REPO_ID = "Abhik19/sales-forecast-model"
MODEL_FILENAME = "best_model.joblib"
ENCODERS_FILENAME = "encoders.joblib"

# Page Setup
st.set_page_config(
    page_title="Sales Forecast Predictor",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Sales Forecast Predictor")
st.markdown("### Predict Product Store Sales Revenue")
st.divider()

# Load model from Hugging Face Hub
@st.cache_resource(show_spinner=False)
def load_model_from_hub():
    """Load the trained model from Hugging Face Hub"""
    try:
        model_path = hf_hub_download(repo_id=MODEL_REPO_ID, filename=MODEL_FILENAME)
        model = joblib.load(model_path)
        
        encoders_path = hf_hub_download(repo_id=MODEL_REPO_ID, filename=ENCODERS_FILENAME)
        encoders = joblib.load(encoders_path)
        
        return model, encoders, None
    except Exception as e:
        return None, None, str(e)

with st.spinner("🔄 Loading model from Hugging Face Hub..."):
    model, encoders, error = load_model_from_hub()

if error:
    st.error(f"❌ Failed to load model: {error}")
    st.stop()

st.success("✅ Model loaded successfully!")

# Input Section
st.subheader("📝 Enter Product & Store Details")

col1, col2 = st.columns(2)

with col1:
    st.markdown("**📦 Product Information**")
    
    product_weight = st.number_input(
        "Product Weight (kg)",
        min_value=0.0,
        max_value=30.0,
        value=12.0,
        step=0.1
    )
    
    product_allocated_area = st.slider(
        "Product Allocated Area Ratio",
        min_value=0.0,
        max_value=0.5,
        value=0.05,
        step=0.01
    )
    
    product_mrp = st.number_input(
        "Product MRP (₹)",
        min_value=0.0,
        max_value=300.0,
        value=150.0,
        step=1.0
    )
    
    product_sugar_content = st.selectbox(
        "Sugar Content",
        ["Low Fat", "Regular", "No Sugar"]
    )
    
    product_type = st.selectbox(
        "Product Type",
        ["Dairy", "Soft Drinks", "Meat", "Fruits and Vegetables", "Household",
         "Baking Goods", "Snack Foods", "Frozen Foods", "Breakfast",
         "Health and Hygiene", "Hard Drinks", "Canned", "Breads",
         "Starchy Foods", "Others", "Seafood"]
    )

with col2:
    st.markdown("**🏪 Store Information**")
    
    store_age = st.number_input(
        "Store Age (years)",
        min_value=1,
        max_value=50,
        value=15,
        step=1
    )
    
    store_size = st.selectbox(
        "Store Size",
        ["Small", "Medium", "High"]
    )
    
    store_location_city_type = st.selectbox(
        "City Type",
        ["Tier 1", "Tier 2", "Tier 3"]
    )
    
    store_type = st.selectbox(
        "Store Type",
        ["Supermarket Type1", "Supermarket Type2", "Supermarket Type3", "Grocery Store"]
    )

st.divider()

# Prediction
if st.button("🔮 Predict Sales Revenue", type="primary", use_container_width=True):
    with st.spinner("Calculating prediction..."):
        
        # Encode categorical features
        try:
            sugar_encoded = encoders["Product_Sugar_Content"].transform([product_sugar_content])[0]
        except:
            sugar_encoded = 0
        
        try:
            type_encoded = encoders["Product_Type"].transform([product_type])[0]
        except:
            type_encoded = 0
        
        try:
            size_encoded = encoders["Store_Size"].transform([store_size])[0]
        except:
            size_encoded = 1
        
        try:
            location_encoded = encoders["Store_Location_City_Type"].transform([store_location_city_type])[0]
        except:
            location_encoded = 1
        
        try:
            store_type_encoded = encoders["Store_Type"].transform([store_type])[0]
        except:
            store_type_encoded = 1
        
        # Create input DataFrame
        input_data = pd.DataFrame({
            "Product_Weight": [product_weight],
            "Product_Allocated_Area": [product_allocated_area],
            "Product_MRP": [product_mrp],
            "Store_Age": [store_age],
            "Product_Sugar_Content_Encoded": [sugar_encoded],
            "Product_Type_Encoded": [type_encoded],
            "Store_Size_Encoded": [size_encoded],
            "Store_Location_City_Type_Encoded": [location_encoded],
            "Store_Type_Encoded": [store_type_encoded]
        })
        
        # Make prediction
        prediction = model.predict(input_data)[0]
        
        # Display result
        st.divider()
        st.subheader("🎯 Prediction Result")
        st.success(f"### 💰 Predicted Sales Revenue: ₹ {prediction:,.2f}")
        
        # Show input summary
        with st.expander("📊 View Input Data"):
            st.dataframe(input_data.T.rename(columns={0: "Value"}))

st.divider()
st.markdown("**Built with:** MLOps Pipeline | Streamlit | Hugging Face")
