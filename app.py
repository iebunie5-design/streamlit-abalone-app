import streamlit as st
import joblib
import pandas as pd

st.set_page_config(page_title="전복 자동 등급 판정기", layout="centered")

@st.cache_resource
def load_model():
    return joblib.load("abalone_grader.joblib")

artifact = load_model()
pipe = artifact["pipeline"]
q20 = artifact["q20"]
q80 = artifact["q80"]

st.title("🦪 전복 자동 등급 판정기")
st.caption("입력값(현장 측정)으로 살 무게를 예측하고 등급/추천 판매 방식을 안내합니다.")

with st.form("input_form"):
    sex = st.selectbox("성별(Sex)", ["M", "F", "I"])
    length = st.number_input("길이(Length)", min_value=0.0, value=0.55, step=0.001, format="%.3f")
    diameter = st.number_input("지름(Diameter)", min_value=0.0, value=0.42, step=0.001, format="%.3f")
    height = st.number_input("높이(Height)", min_value=0.0, value=0.14, step=0.001, format="%.3f")
    whole = st.number_input("전체무게(Whole weight)", min_value=0.0, value=0.90, step=0.001, format="%.3f")

    submitted = st.form_submit_button("예측하기")

if submitted:
    X = pd.DataFrame([{
        "Sex": sex,
        "Length": length,
        "Diameter": diameter,
        "Height": height,
        "Whole weight": whole
    }])

    y_pred = float(pipe.predict(X)[0])

    # 등급 판정
    if y_pred >= q80:
        grade = "A"
        recommend = "프리미엄/활전복/선물세트(고급 포장 추천)"
    elif y_pred <= q20:
        grade = "C"
        recommend = "가공용(죽/볶음/소분/급식용) 또는 프로모션 판매"
    else:
        grade = "B"
        recommend = "일반 판매/구이용/탕용(표준 포장)"

    st.subheader("✅ 결과")
    st.metric("예측 살 무게(Shucked weight)", f"{y_pred:.4f}")
    st.write(f"**등급:** {grade}")
    st.write(f"**추천 판매/가공 방식:** {recommend}")

    with st.expander("등급 기준(분위수) 보기"):
        st.write(f"- C: ≤ {q20:.4f}")
        st.write(f"- B: {q20:.4f} ~ {q80:.4f}")
        st.write(f"- A: ≥ {q80:.4f}")
