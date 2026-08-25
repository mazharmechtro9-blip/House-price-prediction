import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error

# ---------- Page Config ----------
st.set_page_config(page_title="Estate Valuation | AI Price Model", page_icon="🏛️", layout="centered")

# ---------- Custom Styling ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,400;9..144,600;9..144,700&family=Inter:wght@400;500;600&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* Hide default streamlit chrome for a cleaner product feel */
#MainMenu, footer, header {visibility: hidden;}

.hero {
    padding: 8px 0 4px 0;
    border-bottom: 1px solid #2A3140;
    margin-bottom: 28px;
}
.hero-eyebrow {
    font-size: 12px;
    letter-spacing: 3px;
    text-transform: uppercase;
    color: #C9A227;
    font-weight: 600;
    margin-bottom: 6px;
}
.hero-title {
    font-family: 'Fraunces', serif;
    font-size: 40px;
    font-weight: 600;
    color: #EDE9DF;
    line-height: 1.15;
    margin-bottom: 10px;
}
.hero-sub {
    font-size: 15px;
    color: #9098A8;
    line-height: 1.6;
    max-width: 540px;
}

.section-label {
    font-family: 'Fraunces', serif;
    font-size: 13px;
    letter-spacing: 2px;
    text-transform: uppercase;
    color: #6C93A0;
    font-weight: 600;
    margin: 30px 0 14px 0;
    border-left: 3px solid #6C93A0;
    padding-left: 10px;
}

div[data-testid="stVerticalBlockBorderWrapper"] {
    background: #1B212B;
    border: 1px solid #2A3140;
    border-radius: 10px;
}

.result-card {
    background: linear-gradient(135deg, #1E2530 0%, #171C24 100%);
    border: 1px solid #C9A227;
    border-radius: 12px;
    padding: 28px 30px;
    margin-top: 20px;
    text-align: center;
}
.result-label {
    font-size: 12px;
    letter-spacing: 2px;
    text-transform: uppercase;
    color: #9098A8;
    margin-bottom: 6px;
}
.result-value {
    font-family: 'Fraunces', serif;
    font-size: 46px;
    font-weight: 700;
    color: #C9A227;
    line-height: 1.1;
}
.result-caption {
    font-size: 13px;
    color: #6C93A0;
    margin-top: 10px;
}

.gauge-wrap {
    margin-top: 22px;
}
.gauge-track {
    position: relative;
    height: 8px;
    border-radius: 4px;
    background: linear-gradient(90deg, #2A3140 0%, #4A5A6E 50%, #C9A227 100%);
    margin: 10px 0 6px 0;
}
.gauge-marker {
    position: absolute;
    top: -5px;
    width: 3px;
    height: 18px;
    background: #EDE9DF;
    border-radius: 2px;
}
.gauge-labels {
    display: flex;
    justify-content: space-between;
    font-size: 11px;
    color: #6C7688;
}

.stButton>button {
    background: #C9A227;
    color: #12161D;
    font-weight: 600;
    border: none;
    border-radius: 6px;
    padding: 10px 0;
    letter-spacing: 0.5px;
}
.stButton>button:hover {
    background: #E0B830;
    color: #12161D;
}

footer-note {
    font-size: 12px;
    color: #4E5666;
}
</style>
""", unsafe_allow_html=True)

# ---------- Hero ----------
st.markdown("""
<div class="hero">
    <div class="hero-eyebrow">Automated Valuation Model</div>
    <div class="hero-title">What is this property worth?</div>
    <div class="hero-sub">A regression model trained on 5,000 US housing records estimates
    market value from income levels, home age, room count, and population density in the area.</div>
</div>
""", unsafe_allow_html=True)


# ---------- Load & Train Model ----------
@st.cache_resource
def load_and_train():
    df = pd.read_csv("USA_Housing.csv")
    df.drop("Address", axis=1, inplace=True)
    df.dropna(inplace=True)

    X = df.drop("Price", axis=1)
    y = df["Price"]

    scaler = StandardScaler().fit(X)
    X_scaled = scaler.transform(X)

    x_train, x_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=101
    )

    model = LinearRegression()
    model.fit(x_train, y_train)

    rmse = np.sqrt(mean_squared_error(y_test, model.predict(x_test)))
    price_min, price_max = y.min(), y.max()

    ranges = {
        "income": (X["Avg. Area Income"].min(), X["Avg. Area Income"].max()),
        "age": (X["Avg. Area House Age"].min(), X["Avg. Area House Age"].max()),
        "rooms": (X["Avg. Area Number of Rooms"].min(), X["Avg. Area Number of Rooms"].max()),
        "bedrooms": (X["Avg. Area Number of Bedrooms"].min(), X["Avg. Area Number of Bedrooms"].max()),
        "population": (X["Area Population"].min(), X["Area Population"].max()),
    }

    return model, scaler, X.columns.tolist(), rmse, price_min, price_max, ranges


try:
    model, scaler, feature_columns, rmse, price_min, price_max, ranges = load_and_train()
    model_ready = True
except FileNotFoundError:
    model_ready = False
    st.error("⚠️ 'USA_Housing.csv' not found. Place the dataset in the same folder as this app.")

if model_ready:

    st.markdown('<div class="section-label">Property & Area Details</div>', unsafe_allow_html=True)

    with st.container(border=True):
        col1, col2 = st.columns(2)

        with col1:
            income = st.number_input(
                "Avg. Area Income ($)",
                float(ranges["income"][0]), float(ranges["income"][1]), 68000.0, step=1000.0
            )
            house_age = st.slider(
                "House Age (years)",
                float(ranges["age"][0]), float(ranges["age"][1]), 6.0
            )
            rooms = st.slider(
                "Number of Rooms",
                float(ranges["rooms"][0]), float(ranges["rooms"][1]), 7.0
            )

        with col2:
            bedrooms = st.slider(
                "Number of Bedrooms",
                float(ranges["bedrooms"][0]), float(ranges["bedrooms"][1]), 4.0
            )
            population = st.number_input(
                "Area Population",
                float(ranges["population"][0]), float(ranges["population"][1]), 36000.0, step=500.0
            )

        st.write("")
        predict_clicked = st.button("Estimate Property Value", use_container_width=True)

    if predict_clicked:
        input_dict = {
            "Avg. Area Income": income,
            "Avg. Area House Age": house_age,
            "Avg. Area Number of Rooms": rooms,
            "Avg. Area Number of Bedrooms": bedrooms,
            "Area Population": population,
        }
        input_df = pd.DataFrame([input_dict])[feature_columns]
        input_scaled = scaler.transform(input_df)
        prediction = model.predict(input_scaled)[0]

        # Position on the price gauge (clamped 0-100%)
        position_pct = max(0, min(100, (prediction - price_min) / (price_max - price_min) * 100))

        st.markdown(f"""
        <div class="result-card">
            <div class="result-label">Estimated Market Value</div>
            <div class="result-value">${prediction:,.0f}</div>
            <div class="result-caption">Model average error: ± ${rmse:,.0f} on unseen data</div>
            <div class="gauge-wrap">
                <div class="gauge-track">
                    <div class="gauge-marker" style="left: {position_pct}%;"></div>
                </div>
                <div class="gauge-labels">
                    <span>${price_min:,.0f}</span>
                    <span>Dataset Range</span>
                    <span>${price_max:,.0f}</span>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.write("")
    st.markdown(
        '<div class="footer-note">Built by Muhammad Mazhar Nawaz — Linear Regression model, '
        'trained and evaluated on the USA Housing dataset (RMSE ≈ $100,500).</div>',
        unsafe_allow_html=True
    )
