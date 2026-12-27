
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Personality Type Predictor",
    page_icon="🧠",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent


# ==================================================
# 2. CUSTOM CSS
# ==================================================

st.markdown("""
<style>

.stApp {
    background-color: #f5f6fa;
}

.main-title {
    text-align: center;
    color: #49358f;
    font-size: 38px;
    font-weight: 800;
    margin-bottom: 5px;
}

.subtitle {
    text-align: center;
    color: #62677a;
    font-size: 16px;
    margin-bottom: 25px;
}

.section-heading {
    background-color: #ece8fb;
    padding: 13px 17px;
    border-radius: 10px;
    color: #49358f;
    font-size: 21px;
    font-weight: 700;
    margin-top: 15px;
    margin-bottom: 18px;
}

.feature-label {
    color: #25243a;
    font-size: 15px;
    font-weight: 650;
    margin-bottom: -8px;
}

.result-card {
    background: linear-gradient(120deg, #49358f, #8065d9);
    padding: 30px;
    border-radius: 18px;
    text-align: center;
    color: white;
    margin: 20px 0;
}

.result-card h2 {
    color: white;
    font-size: 22px;
}

.result-card h1 {
    color: white;
    font-size: 38px;
}

div.stButton > button {
    background-color: #49358f;
    color: white;
    border-radius: 10px;
    height: 50px;
    font-weight: bold;
    font-size: 17px;
    border: none;
}

div.stButton > button:hover {
    background-color: #35236e;
    color: white;
}

div[data-testid="stMetric"] {
    background-color: white;
    padding: 15px;
    border-radius: 12px;
    border: 1px solid #e5e1f0;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# 3. LOAD MODEL AND SCALER
# ==================================================

@st.cache_resource
def load_model():

    model = joblib.load(BASE_DIR / "personality_model.pkl")
    scaler = joblib.load(BASE_DIR / "scaler.pkl")

    return model, scaler


try:
    model, scaler = load_model()

except Exception as e:
    st.error(f"Error loading model or scaler: {e}")
    st.stop()


# ==================================================
# 4. PERSONALITY MAPPING
# ==================================================

personality_mapping = {
    0: "Ambivert",
    1: "Extrovert",
    2: "Introvert"
}


# ==================================================
# 5. FEATURE COLUMNS
# KEEP SAME ORDER AS MODEL TRAINING
# ==================================================

feature_columns = [
    'social_energy',
    'alone_time_preference',
    'talkativeness',
    'deep_reflection',
    'group_comfort',
    'party_liking',
    'listening_skill',
    'empathy',
    'organization',
    'leadership',
    'risk_taking',
    'public_speaking_comfort',
    'curiosity',
    'routine_preference',
    'excitement_seeking',
    'friendliness',
    'planning',
    'spontaneity',
    'adventurousness',
    'reading_habit',
    'sports_interest',
    'online_social_usage',
    'travel_desire',
    'gadget_usage',
    'work_style_collaborative',
    'decision_speed'
]


# ==================================================
# 6. FEATURE GROUPS
# ==================================================

feature_groups = {

    "🌍 Social Behavior": [
        'social_energy',
        'alone_time_preference',
        'talkativeness',
        'group_comfort',
        'party_liking',
        'listening_skill',
        'empathy',
        'friendliness',
        'public_speaking_comfort',
        'online_social_usage'
    ],

    "🧠 Thinking & Decision Making": [
        'deep_reflection',
        'organization',
        'leadership',
        'risk_taking',
        'curiosity',
        'decision_speed',
        'planning'
    ],

    "🎯 Lifestyle & Interests": [
        'routine_preference',
        'excitement_seeking',
        'spontaneity',
        'adventurousness',
        'reading_habit',
        'sports_interest',
        'travel_desire',
        'gadget_usage'
    ],

    "💼 Work Preferences": [
        'work_style_collaborative'
    ]
}


# ==================================================
# 7. HEADER
# ==================================================

st.markdown(
    '<div class="main-title">🧠 Personality Type Predictor</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Discover your personality type using Machine Learning'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


# ==================================================
# 8. SIDEBAR
# ==================================================

with st.sidebar:

    st.title("🧠 About Project")

    st.write(
        "This application predicts personality type "
        "using a Logistic Regression classification model."
    )

    st.divider()

    st.subheader("⚙️ Model Information")

    st.write("**Algorithm:** Logistic Regression")
    st.write("**Task:** Classification")
    st.write("**Feature Scaling:** StandardScaler")
    st.write("**Total Features:** 26")
    st.write("**Input Range:** 1 to 10")

    st.divider()

    st.subheader("Personality Classes")

    st.write("0 → Ambivert")
    st.write("1 → Extrovert")
    st.write("2 → Introvert")

    st.divider()

    st.info(
        "Provide your responses honestly to get a prediction "
        "based on the patterns learned by the model."
    )


# ==================================================
# 9. USER INPUT SECTION
# ==================================================

st.markdown("## 📋 Enter Your Personality Details")

st.write(
    "Rate all 26 features according to your preferences."
)

st.caption(
    "1 = Very Low  |  5 = Moderate  |  10 = Very High"
)

input_data = {}

with st.form("personality_form"):

    for group_name, features in feature_groups.items():

        st.markdown(
            f'<div class="section-heading">{group_name}</div>',
            unsafe_allow_html=True
        )

        left_col, right_col = st.columns(2)

        for index, feature in enumerate(features):

            if index % 2 == 0:
                current_col = left_col
            else:
                current_col = right_col

            with current_col:

                display_name = feature.replace(
                    "_", " "
                ).title()

                st.markdown(
                    f'<div class="feature-label">'
                    f'{display_name}</div>',
                    unsafe_allow_html=True
                )

                input_data[feature] = st.slider(
                    label=feature,
                    min_value=1,
                    max_value=10,
                    value=5,
                    step=1,
                    key=f"slider_{feature}",
                    label_visibility="collapsed"
                )

    st.divider()

    submitted = st.form_submit_button(
        "🔍 Predict My Personality",
        use_container_width=True
    )


# ==================================================
# 10. PREDICTION
# ==================================================

if submitted:

    try:

        # Create DataFrame with all 26 features
        input_df = pd.DataFrame(
            [[input_data[col] for col in feature_columns]],
            columns=feature_columns
        )

        # Apply saved StandardScaler
        input_scaled = scaler.transform(input_df)

        # Predict numeric personality class
        prediction = model.predict(input_scaled)[0]

        # Convert numeric class into text
        personality_name = personality_mapping.get(
            int(prediction),
            "Unknown Personality"
        )

        # Get prediction probabilities
        probabilities = model.predict_proba(input_scaled)[0]

        # Convert model classes into personality names
        personality_names = [
            personality_mapping.get(int(cls), "Unknown Personality")
            for cls in model.classes_
        ]

        # Calculate prediction probability
        confidence = np.max(probabilities) * 100

        st.divider()

        # ==================================================
        # 11. DISPLAY RESULT
        # ==================================================

        st.markdown("## 🎉 Your Prediction Result")

        st.markdown(
            f"""
            <div class="result-card">
                <h2>Your Predicted Personality Type</h2>
                <h1>{personality_name}</h1>
                <p>Estimated Class Probability: {confidence:.2f}%</p>
            </div>
            """,
            unsafe_allow_html=True
        )

        # Display metrics
        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "Personality Type",
                personality_name
            )

        with col2:
            st.metric(
                "Prediction Probability",
                f"{confidence:.2f}%"
            )

        with col3:
            st.metric(
                "Features Submitted",
                "26 / 26"
            )

        st.divider()

        # ==================================================
        # 12. PERSONALITY PROBABILITY ANALYSIS
        # ==================================================

        st.markdown("## 📊 Personality Prediction Analysis")

        probability_df = pd.DataFrame({
            "Personality Type": personality_names,
            "Probability (%)": probabilities * 100
        })

        probability_df = probability_df.sort_values(
            by="Probability (%)",
            ascending=False
        )

        # Display chart
        st.bar_chart(
            probability_df.set_index("Personality Type")
        )

        # Display probability table
        st.dataframe(
            probability_df.style.format({
                "Probability (%)": "{:.2f}%"
            }),
            use_container_width=True,
            hide_index=True
        )

        st.divider()

        # ==================================================
        # 13. USER INPUT SUMMARY
        # ==================================================

        st.markdown("## 📝 Your Submitted Input Details")

        response_df = pd.DataFrame({
            "Feature Name": [
                feature.replace("_", " ").title()
                for feature in feature_columns
            ],
            "Your Response": [
                input_data[feature]
                for feature in feature_columns
            ]
        })

        st.dataframe(
            response_df,
            use_container_width=True,
            hide_index=True
        )

        st.success(
            "Your personality prediction was completed successfully!"
        )

    except Exception as e:

        st.error(f"Prediction Error: {e}")


# ==================================================
# 14. FOOTER
# ==================================================

st.divider()

st.markdown(
    """
    <div style="text-align:center; color:#777;">
        <h4>🧠 Personality Type Predictor</h4>
        <p>Developed using Python, Streamlit and Machine Learning</p>
        <p>For educational purposes only. This is not a psychological diagnosis.</p>
    </div>
    """,
    unsafe_allow_html=True
)
