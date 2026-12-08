
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Foodie | Delivery Predictor",
    page_icon="🛵",
    layout="wide"
)

st.markdown("""
<style>

/* Main background */
.stApp {
    background: linear-gradient(135deg, #fff8f0 0%, #fff0df 100%);
    color: #3b2416 !important;
}

.block-container {
    padding-top: 2rem;
    max-width: 1050px;
}

/* Headings */
h1, h2, h3, h4, h5 {
    color: #7c2d12 !important;
}

/* Hero banner */
.hero {
    background: linear-gradient(110deg, #f97316, #fb923c);
    padding: 25px 28px;
    border-radius: 20px;
    color: white;
    margin-bottom: 20px;
}

.hero h1 {
    color: white !important;
    margin: 0;
    font-size: 2.1rem;
}

.hero p {
    color: white !important;
    margin: 7px 0 0 0;
}

/* General text */
p, label, .stMarkdown,
[data-testid="stCaptionContainer"] {
    color: #3b2416 !important;
}

/* Section cards */
.section {
    background: #ffffff;
    padding: 16px 18px;
    border: 1px solid #fed7aa;
    border-radius: 16px;
    margin: 8px 0 14px 0;
}

/* Dropdown selection box */
div[data-baseweb="select"] > div {
    background-color: #ffffff !important;
    border: 1px solid #ea9b62 !important;
    border-radius: 10px !important;
    color: #3b2416 !important;
}

/* Selected dropdown value */
div[data-baseweb="select"] span,
div[data-baseweb="select"] input {
    color: #3b2416 !important;
    -webkit-text-fill-color: #3b2416 !important;
    background-color: transparent !important;
}

/* Dropdown arrow */
div[data-baseweb="select"] svg {
    fill: #7c2d12 !important;
}

/* Open dropdown menu */
div[data-baseweb="popover"],
div[data-baseweb="popover"] > div,
div[data-baseweb="popover"] ul {
    background-color: #fffaf5 !important;
    color: #3b2416 !important;
}

/* Dropdown options */
div[data-baseweb="popover"] li {
    background-color: #fffaf5 !important;
    color: #3b2416 !important;
}

/* Dropdown option text */
div[data-baseweb="popover"] li *,
div[data-baseweb="popover"] li span {
    color: #3b2416 !important;
    -webkit-text-fill-color: #3b2416 !important;
}

/* Selected and hovered dropdown option */
div[data-baseweb="popover"] li:hover,
div[data-baseweb="popover"] li[aria-selected="true"] {
    background-color: #ffedd5 !important;
    color: #7c2d12 !important;
}

/* Radio buttons */
.stRadio label,
.stRadio p,
.stRadio span {
    color: #3b2416 !important;
}

/* Radio circles */
.stRadio input {
    accent-color: #ea580c !important;
}

/* Number input */
.stNumberInput input {
    background-color: #ffffff !important;
    color: #3b2416 !important;
    -webkit-text-fill-color: #3b2416 !important;
    border: 1px solid #ea9b62 !important;
    border-radius: 10px !important;
}

/* Number input buttons */
.stNumberInput button {
    background-color: #ffedd5 !important;
    color: #7c2d12 !important;
}

/* Slider */
.stSlider div[data-baseweb="slider"] {
    color: #ea580c !important;
}

/* Main buttons */
.stButton > button,
.stFormSubmitButton > button {
    background: #ea580c !important;
    color: white !important;
    border: 0;
    border-radius: 12px;
    height: 3rem;
    font-weight: 700;
    width: 100%;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    background: #c2410c !important;
    color: white !important;
}

/* Metrics */
[data-testid="stMetric"] {
    background: #ffffff;
    border: 1px solid #fed7aa;
    padding: 12px;
    border-radius: 14px;
}

[data-testid="stMetricValue"],
[data-testid="stMetricLabel"] {
    color: #3b2416 !important;
}

/* Prediction alerts */
[data-testid="stAlert"] {
    color: #3b2416 !important;
}

</style>

<div class="hero">
    <h1>🛵 Foodie</h1>
    <p>Discover customer preferences for online food delivery</p>
</div>
""", unsafe_allow_html=True)


@st.cache_resource
def load_files():
    return (
        joblib.load("food_delivery_model.pkl"),
        joblib.load("food_delivery_scaler.pkl")
    )


try:
    model, scaler = load_files()
except FileNotFoundError:
    st.error(
        "Please keep food_delivery_model.pkl and "
        "food_delivery_scaler.pkl in the same folder as app.py."
    )
    st.stop()


st.write("### 🍽️ Customer profile")
st.caption(
    "Choose the options below, then select Predict to view the model's result."
)


with st.form("food_form"):

    st.markdown(
        '<div class="section">**👤 About the customer**</div>',
        unsafe_allow_html=True
    )

    a, b, c = st.columns(3)

    with a:
        age = st.number_input(
            "Age", min_value=18, max_value=100,
            value=25, step=1
        )

    with b:
        gender = st.radio(
            "Gender", ["Female", "Male"], horizontal=True
        )

    with c:
        marital = st.selectbox(
            "Marital status",
            ["Single", "Married", "Prefer not to say"]
        )

    st.markdown(
        '<div class="section">**💼 Lifestyle & family**</div>',
        unsafe_allow_html=True
    )

    a, b, c = st.columns(3)

    with a:
        occupation = st.selectbox(
            "Occupation",
            ["Student", "Employee", "Self Employeed", "House wife"]
        )

    with b:
        education = st.selectbox(
            "Education",
            ["School", "Graduate", "Post Graduate", "Ph.D", "Uneducated"]
        )

    with c:
        family = st.select_slider(
            "Family size",
            options=list(range(1, 11)),
            value=3
        )

    st.markdown(
        '<div class="section">**🛍️ Delivery preferences**</div>',
        unsafe_allow_html=True
    )

    a, b, c = st.columns(3)

    with a:
        income = st.selectbox(
            "Monthly income",
            [
                "No Income",
                "Below Rs.10000",
                "10000 to 25000",
                "25000 to 50000",
                "More than 50000"
            ]
        )

    with b:
        customer = st.selectbox(
            "Customer type",
            ["Existing customer", "New customer"]
        )

    with c:
        partner = st.radio(
            "Preferred delivery partner",
            ["Swiggy", "Zomato"],
            horizontal=True
        )

    a, b = st.columns(2)

    with a:
        feedback = st.radio(
            "Previous delivery feedback",
            ["Positive", "Negative"],
            horizontal=True
        )

    with b:
        pin = st.number_input(
            "PIN code (6 digits)",
            min_value=100000,
            max_value=999999,
            value=413512,
            step=1
        )

    submitted = st.form_submit_button(
        "🔮 Predict delivery preference"
    )


if submitted:

    income_map = {
        "No Income": 0,
        "Below Rs.10000": 1,
        "10000 to 25000": 2,
        "25000 to 50000": 3,
        "More than 50000": 4
    }

    row = pd.DataFrame([{
        "Age": age,
        "Gender": {"Female": 0, "Male": 1}[gender],
        "Marital Status": {
            "Married": 0,
            "Prefer not to say": 1,
            "Single": 2
        }[marital],
        "Occupation": {
            "Employee": 0,
            "House wife": 1,
            "Self Employeed": 2,
            "Student": 3
        }[occupation],
        "Monthly Income": income_map[income],
        "Educational Qualifications": {
            "Graduate": 0,
            "Ph.D": 1,
            "Post Graduate": 2,
            "School": 3,
            "Uneducated": 4
        }[education],
        "Family size": family,
        "Customer Type": {
            "Existing customer": 0,
            "New customer": 1
        }[customer],
        "Pin code": pin,
        "Feedback": {
            "Negative": 0,
            "Positive": 1
        }[feedback],
        "Online Delivery Partner": {
            "Swiggy": 0,
            "Zomato": 1
        }[partner]
    }])

    try:
        if hasattr(scaler, "feature_names_in_"):
            row = row[list(scaler.feature_names_in_)]

        prediction = model.predict(scaler.transform(row))[0]

        st.markdown("---")
        st.subheader("📊 Prediction result")

        if str(prediction).strip().lower() in ["1", "yes", "true"]:
            st.success(
                "🍔 Likely to prefer online food delivery!"
            )
            st.balloons()

        else:
            st.info(
                "🏡 Unlikely to prefer online food delivery."
            )

    except Exception as e:
        st.error(
            "Prediction failed. The input encodings and feature "
            "order must match your training notebook."
        )
        st.caption(f"Technical detail: {e}")


st.markdown("---")
st.caption("Built with 🧡 Streamlit and Machine Learning")
