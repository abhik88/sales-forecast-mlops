
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from huggingface_hub import hf_hub_download

# Configuration
MODEL_REPO_ID = "Abhik19/sales-forecast-model"
MODEL_FILENAME = "best_model.joblib"
ENCODERS_FILENAME = "encoders.joblib"

# Define feature columns in exact order used during training
FEATURE_COLUMNS = [
    "Product_Weight",
    "Product_Allocated_Area", 
    "Product_MRP",
    "Store_Age",
    "Product_Sugar_Content_Encoded",
    "Product_Type_Encoded",
    "Store_Size_Encoded",
    "Store_Location_City_Type_Encoded",
    "Store_Type_Encoded"
]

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
        ["Low Sugar", "Regular", "No Sugar"]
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
        ["Supermarket Type1", "Supermarket Type2", "Departmental Store", "Food Mart"]
    )

st.divider()

# Prediction
if st.button("🔮 Predict Sales Revenue", type="primary", use_container_width=True):
    with st.spinner("Calculating prediction..."):
        
        # Encode categorical features safely
        def safe_encode(encoder_dict, key, value, default=0):
            try:
                return encoder_dict[key].transform([value])[0]
            except:
                return default
        
        sugar_encoded = safe_encode(encoders, "Product_Sugar_Content", product_sugar_content, 0)
        type_encoded = safe_encode(encoders, "Product_Type", product_type, 0)
        size_encoded = safe_encode(encoders, "Store_Size", store_size, 1)
        location_encoded = safe_encode(encoders, "Store_Location_City_Type", store_location_city_type, 1)
        store_type_encoded = safe_encode(encoders, "Store_Type", store_type, 1)
        
        # Create input array in exact feature order (use numpy array to avoid feature name issues)
        input_values = np.array([[
            product_weight,
            product_allocated_area,
            product_mrp,
            store_age,
            sugar_encoded,
            type_encoded,
            size_encoded,
            location_encoded,
            store_type_encoded
        ]])
        
        # Make prediction using numpy array
        prediction = model.predict(input_values)[0]
        
        # Display result
        st.divider()
        st.subheader("🎯 Prediction Result")
        st.success(f"### 💰 Predicted Sales Revenue: ₹ {prediction:,.2f}")
        
        # Show input summary
        with st.expander("📊 View Input Data"):
            input_df = pd.DataFrame([input_values[0]], columns=FEATURE_COLUMNS)
            st.dataframe(input_df.T.rename(columns={0: "Value"}))

st.divider()
st.markdown("**Built with:** MLOps Pipeline | Streamlit | Hugging Face")
