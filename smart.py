import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

# 웹 앱 제목
st.set_page_config(page_title="스마트 홈 전력 예측", layout="wide")
st.title("⚡ 스마트 홈 전력 소비 패턴 예측 앱")
st.write("CSV 데이터를 업로드하고 학습/테스트 비율을 조절하여 전력 패턴을 예측해 보세요.")

# 사이드바: 파일 업로드 및 데이터 분할 비율 설정
st.sidebar.header("⚙️ 설정 (Settings)")
uploaded_file = st.sidebar.file_uploader("전력 데이터 CSV 파일 업로드", type=["csv"])

train_ratio = st.sidebar.slider("Train 데이터 비율 (%)", min_value=50, max_value=90, value=80, step=5) / 100.0

if uploaded_file is not None:
    # 1. 데이터 로드
    df = pd.read_csv(uploaded_file)
    st.subheader("📊 업로드된 데이터 미리보기")
    st.dataframe(df.head())

    # 컬럼 선택
    cols = df.columns.tolist()
    
    col1, col2, col3 = st.columns(3)
    with col1:
        time_col = st.selectbox("시간/날짜 컬럼 (Timestamp)", cols, index=0)
    with col2:
        target_col = st.selectbox("예측 대상 컬럼 (Target)", cols, index=cols.index("Power_kWh") if "Power_kWh" in cols else 1)
    with col3:
        feature_cols = st.multiselect("학습에 사용할 특성 (Features)", [c for c in cols if c not in [time_col, target_col]], default=[c for c in cols if c not in [time_col, target_col]])

    if st.button("🚀 예측 실행하기") and feature_cols:
        # 2. Train / Test 시계열 분할 (순서 유지)
        train_size = int(len(df) * train_ratio)
        train_df = df.iloc[:train_size]
        test_df = df.iloc[train_size:]

        X_train, y_train = train_df[feature_cols], train_df[target_col]
        X_test, y_test = test_df[feature_cols], test_df[target_col]

        # 3. 모델 학습 (Random Forest)
        with st.spinner("Random Forest 모델 학습 중..."):
            model = RandomForestRegressor(n_estimators=100, random_state=42)
            model.fit(X_train, y_train)
            predictions = model.predict(X_test)

        # 4. 결과 지표 계산
        mse = mean_squared_error(y_test, predictions)
        r2 = r2_score(y_test, predictions)

        st.success("학습 완료!")
        
        # 지표 출력
        m_col1, m_col2, m_col3 = st.columns(3)
        m_col1.metric("학습 데이터 수", f"{len(train_df):,}개")
        m_col2.metric("테스트 데이터 수", f"{len(test_df):,}개")
        m_col3.metric("결정계수 (R² Score)", f"{r2:.3f}")

        # 5. 실제값 vs 예측값 그래프 그리기
        st.subheader("📈 전력 소비 패턴 예측 비교 그래프")
        
        fig, ax = plt.subplots(figsize=(14, 5))
        ax.plot(test_df[time_col], y_test.values, label="Actual (실제 사용량)", color="#1f77b4", linewidth=1.5)
        ax.plot(test_df[time_col], predictions, label="Predicted (예측 사용량)", color="#ff7f0e", linestyle="--", linewidth=1.5)
        
        ax.set_title("Smart Home Power Consumption: Actual vs Predicted", fontsize=14)
        ax.set_xlabel("Timestamp", fontsize=10)
        ax.set_ylabel(target_col, fontsize=10)
        ax.legend(loc="upper right")
        
        # X축 라벨이 너무 빽빽하지 않게 조절
        plt.xticks(rotation=45)
        ax.xaxis.set_major_locator(plt.MaxNLocator(10))
        
        st.pyplot(fig)

else:
    st.info("👈 왼쪽 사이드바에서 스마트 홈 전력 소비 데이터 CSV 파일을 업로드해 주세요.")