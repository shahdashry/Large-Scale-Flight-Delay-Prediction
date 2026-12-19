
import streamlit as st
import pandas as pd
import joblib
from datetime import date
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="Flight Delay Prediction",
    page_icon="✈️",
    layout="wide"
)


# Custom UI Styling
st.markdown("""

""", unsafe_allow_html=True)

st.markdown("""

""", unsafe_allow_html=True)

st.markdown("""

""", unsafe_allow_html=True)

st.markdown("""

""", unsafe_allow_html=True)

st.markdown("""
<style>
    .stApp {
        background-color: #F3F6FB;
        color: #172B4D;
    }

    .block-container {
        max-width: 1150px;
        padding-top: 2.5rem;
        padding-bottom: 3rem;
    }

    h1 {
        color: #12345A !important;
        font-weight: 800 !important;
    }

    h2, h3 {
        color: #174A7E !important;
        font-weight: 700 !important;
    }

    [data-testid="stWidgetLabel"] p {
        color: #29445F !important;
        font-weight: 600;
    }

    div.stButton > button {
        background-color: #1769AA;
        color: white;
        border: none;
        border-radius: 10px;
        padding: 0.7rem 1rem;
        font-weight: 700;
        transition: 0.2s;
    }

    div.stButton > button:hover {
        background-color: #125487;
        color: white;
    }

    hr {
        border-color: #DCE5F0;
    }
</style>
""", unsafe_allow_html=True)

# Model path
MODEL_PATH = Path(__file__).parent / "models" / "flight_delay_model.joblib"
# Load trained model
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

model = load_model()

# Input options
AIRLINE_OPTIONS = [
    "9E", "AA", "AS", "B6", "DL", "F9", "G4", "HA",
    "MQ", "NK", "OH", "OO", "QX", "UA", "WN", "YV", "YX"
]

AIRPORT_OPTIONS = ['ABE', 'ABI', 'ABQ', 'ABR', 'ABY', 'ACK', 'ACT', 'ACV', 'ACY', 'ADK', 'ADQ', 'AEX', 'AGS', 'AKN', 'ALB', 'ALO', 'ALS', 'ALW', 'AMA', 'ANC', 'APN', 'ASE', 'ATL', 'ATW', 'ATY', 'AUS', 'AVL', 'AVP', 'AZA', 'AZO', 'BDL', 'BET', 'BFF', 'BFL', 'BGM', 'BGR', 'BHM', 'BIH', 'BIL', 'BIS', 'BJI', 'BKG', 'BLI', 'BLV', 'BMI', 'BNA', 'BOI', 'BOS', 'BPT', 'BQK', 'BQN', 'BRD', 'BRO', 'BRW', 'BTM', 'BTR', 'BTV', 'BUF', 'BUR', 'BWI', 'BZN', 'CAE', 'CAK', 'CDB', 'CDC', 'CDV', 'CGI', 'CHA', 'CHO', 'CHS', 'CID', 'CIU', 'CKB', 'CLE', 'CLL', 'CLT', 'CMH', 'CMI', 'CMX', 'CNY', 'COD', 'COS', 'COU', 'CPR', 'CRP', 'CRW', 'CSG', 'CVG', 'CWA', 'CYS', 'DAB', 'DAL', 'DAY', 'DBQ', 'DCA', 'DDC', 'DEC', 'DEN', 'DFW', 'DHN', 'DIK', 'DLG', 'DLH', 'DRO', 'DRT', 'DSM', 'DTW', 'DVL', 'EAR', 'EAT', 'EAU', 'ECP', 'EGE', 'EKO', 'ELM', 'ELP', 'ERI', 'ESC', 'EUG', 'EVV', 'EWN', 'EWR', 'EYW', 'FAI', 'FAR', 'FAT', 'FAY', 'FCA', 'FLG', 'FLL', 'FLO', 'FNT', 'FOD', 'FSD', 'FSM', 'FWA', 'GCC', 'GCK', 'GEG', 'GFK', 'GGG', 'GJT', 'GNV', 'GPT', 'GRB', 'GRI', 'GRK', 'GRR', 'GSO', 'GSP', 'GST', 'GTF', 'GTR', 'GUC', 'GUM', 'HDN', 'HGR', 'HHH', 'HIB', 'HLN', 'HNL', 'HOB', 'HOU', 'HPN', 'HRL', 'HSV', 'HTS', 'HVN', 'HYA', 'HYS', 'IAD', 'IAG', 'IAH', 'ICT', 'IDA', 'ILG', 'ILM', 'IMT', 'IND', 'INL', 'ISP', 'ITH', 'ITO', 'JAC', 'JAN', 'JAX', 'JFK', 'JLN', 'JMS', 'JNU', 'JST', 'KOA', 'KTN', 'LAN', 'LAR', 'LAS', 'LAW', 'LAX', 'LBB', 'LBE', 'LBF', 'LBL', 'LCH', 'LCK', 'LEX', 'LFT', 'LGA', 'LGB', 'LIH', 'LIT', 'LNK', 'LRD', 'LSE', 'LWB', 'LWS', 'LYH', 'MAF', 'MBS', 'MCI', 'MCO', 'MCW', 'MDT', 'MDW', 'MEI', 'MEM', 'MFE', 'MFR', 'MGM', 'MHK', 'MHT', 'MIA', 'MKE', 'MKG', 'MLB', 'MLI', 'MLU', 'MOB', 'MOT', 'MQT', 'MRY', 'MSN', 'MSO', 'MSP', 'MSY', 'MTJ', 'MVY', 'MYR', 'OAJ', 'OAK', 'OGD', 'OGG', 'OGS', 'OKC', 'OMA', 'OME', 'ONT', 'ORD', 'ORF', 'ORH', 'OTH', 'OTZ', 'OWB', 'PAE', 'PAH', 'PBG', 'PBI', 'PDX', 'PGD', 'PGV', 'PHF', 'PHL', 'PHX', 'PIA', 'PIB', 'PIE', 'PIH', 'PIR', 'PIT', 'PLN', 'PNS', 'PPG', 'PQI', 'PRC', 'PSC', 'PSE', 'PSG', 'PSM', 'PSP', 'PUB', 'PUW', 'PVD', 'PVU', 'PWM', 'RAP', 'RDD', 'RDM', 'RDU', 'RFD', 'RHI', 'RIC', 'RIW', 'RKS', 'RNO', 'ROA', 'ROC', 'ROW', 'RST', 'RSW', 'SAF', 'SAN', 'SAT', 'SAV', 'SBA', 'SBN', 'SBP', 'SCC', 'SCE', 'SCK', 'SDF', 'SEA', 'SFB', 'SFO', 'SGF', 'SGU', 'SHD', 'SHR', 'SHV', 'SIT', 'SJC', 'SJT', 'SJU', 'SLC', 'SLN', 'SMF', 'SMX', 'SNA', 'SPI', 'SPN', 'SPS', 'SRQ', 'STC', 'STL', 'STS', 'STT', 'STX', 'SUN', 'SUX', 'SWF', 'SWO', 'SYR', 'TBN', 'TLH', 'TOL', 'TPA', 'TRI', 'TTN', 'TUL', 'TUS', 'TVC', 'TWF', 'TXK', 'TYR', 'TYS', 'USA', 'VCT', 'VEL', 'VLD', 'VPS', 'WRG', 'WYS', 'XNA', 'XWA', 'YAK', 'YKM', 'YUM']


st.markdown("""
<style>
.hero {
    background: linear-gradient(120deg, #102D50, #1769AA);
    padding: 32px;
    border-radius: 18px;
    color: white;
    margin-bottom: 20px;
}

.hero-content {
    display: flex;
    align-items: center;
    gap: 18px;
}

.hero-icon {
    font-size: 45px;
}

.hero h1 {
    color: white !important;
    margin: 0;
    font-size: 32px;
}

.hero p {
    color: #DCEBFA;
    margin: 6px 0 0 0;
}

.hero-description {
    color: #EAF3FC;
    margin-top: 22px;
    font-size: 15px;
}

[data-testid="stVerticalBlockBorderWrapper"] {
    background: white;
    border-radius: 14px;
    border-color: #DCE5F0;
}

div.stButton > button {
    background: #1769AA;
    color: white;
    border-radius: 10px;
    border: none;
    min-height: 48px;
    font-weight: 700;
}

div.stButton > button:hover {
    background: #125487;
    color: white;
}

.footer {
    text-align: center;
    padding: 20px;
    color: #54708C;
    border-top: 1px solid #DCE5F0;
}

.footer p {
    font-weight: bold;
    margin-bottom: 4px;
}
</style>
""", unsafe_allow_html=True)
# Header
st.markdown("""
<div class="hero">
    <div class="hero-content">
        <div class="hero-icon">✈️</div>
        <div>
            <h1>Flight Delay Prediction</h1>
            <p>Smart Machine Learning Flight Prediction System</p>
        </div>
    </div>
    <div class="hero-description">
        Predict flight departure delays before takeoff
        using Machine Learning.
    </div>
</div>
""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# Flight Information
st.markdown("### ✈️ Flight Information")
st.markdown(
    "Enter the scheduled flight details to predict its delay status."
)

with st.container(border=True):

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### 📅 Schedule Details")

        flight_date = st.date_input(
            "Flight Date",
            value=date(2025, 1, 1),
            min_value=date(2021, 1, 1),
            max_value=date(2027, 12, 31)
        )

        year = flight_date.year
        month = flight_date.month
        day_of_month = flight_date.day
        is_weekend = int(flight_date.weekday() >= 5)

        departure_hour = st.selectbox(
            "Departure Hour",
            list(range(24)),
            format_func=lambda x: f"{x:02d}:00"
        )

        arrival_hour = st.selectbox(
            "Arrival Hour",
            list(range(24)),
            format_func=lambda x: f"{x:02d}:00"
        )

    with col2:
        st.markdown("#### 🛫 Flight Details")

        op_carrier = st.selectbox(
            "Airline",
            AIRLINE_OPTIONS
        )

        origin = st.selectbox(
            "Origin Airport",
            AIRPORT_OPTIONS
        )

        dest = st.selectbox(
            "Destination Airport",
            AIRPORT_OPTIONS,
            index=1
        )

        crs_elapsed = st.number_input(
            "Scheduled Flight Duration (minutes)",
            min_value=1.0,
            max_value=1500.0,
            value=120.0
        )

st.markdown("<br>", unsafe_allow_html=True)

# Prediction
predict_clicked = st.button(
    "✈️  Predict Flight Delay",
    use_container_width=True
)

if predict_clicked:

    if origin == dest:
        st.error(
            "Origin and destination airports must be different."
        )

    else:
        input_data = pd.DataFrame([{
            "year": year,
            "month": month,
            "day_of_month": day_of_month,
            "op_carrier": op_carrier,
            "origin": origin,
            "dest": dest,
            "arrival_hour": arrival_hour,
            "crs_elapsed": crs_elapsed,
            "departure_hour": departure_hour,
            "is_weekend": is_weekend
        }])

        prediction = model.predict(input_data)[0]
        probability = model.predict_proba(input_data)[0][1]

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("### Prediction Result")

        with st.container(border=True):

            result_col1, result_col2 = st.columns([2, 1])

            with result_col1:
                st.markdown("#### Delay Probability")
                st.metric(
                    "Probability of Delay",
                    f"{probability:.2%}"
                )

                st.progress(float(probability))

                st.caption(
                    "Probability of departure delay (15 minutes or more)"
                )

            with result_col2:
                st.markdown("#### Predicted Status")

                if prediction == 1:
                    st.error("⚠️ DELAYED")
                else:
                    st.success("✓ NOT DELAYED")

                st.caption(
                    "Based on the Random Forest model"
                )

        st.info(
            "Note: This result is a machine learning prediction, "
            "not a guarantee of actual flight status."
        )

st.markdown("<br>", unsafe_allow_html=True)

st.markdown("""
<div class="footer">
    <p>✈️ Flight Delay Prediction</p>
    <span>Machine Learning Project | Random Forest Model</span>
</div>
""", unsafe_allow_html=True)
