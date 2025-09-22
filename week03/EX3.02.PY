import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import matplotlib as mpl
from statsmodels.tsa.api import ExponentialSmoothing
from statsmodels.tsa.seasonal import seasonal_decompose
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

def setup_matplotlib_korean_font():
    """
    Matplotlib에서 한글 폰트가 깨지지 않도록 설정합니다.
    시스템에 'NanumGothic' 폰트가 설치되어 있어야 합니다.
    """
    try:
        plt.rcParams['font.family'] = 'NanumGothic'
        mpl.rcParams['axes.unicode_minus'] = False
    except:
        print("나눔고딕 폰트를 찾을 수 없습니다. 다른 한글 폰트를 설정하거나 설치해주세요.")

def generate_sales_data(start_date='2022-01-01', end_date='2024-12-31', yearly_growth=0.08, 
                       base_sales=50, noise_factor=0.15, extreme_heat_factor=0.3):
    """
    아이스크림 판매량 시뮬레이션 데이터를 생성합니다.

    Args:
        start_date (str): 데이터 시작 날짜.
        end_date (str): 데이터 종료 날짜.
        yearly_growth (float): 연평균 성장률.
        base_sales (int): 겨울철 기본 판매량.
        noise_factor (float): 일별 노이즈 변동 폭.
        extreme_heat_factor (float): 폭염일 판매량 증가율.

    Returns:
        pd.DataFrame: 'ds'(날짜), 'y'(판매량) 컬럼을 가진 시계열 데이터.
    """
    dates = pd.date_range(start=start_date, end=end_date, freq='D')
    df = pd.DataFrame(dates, columns=['ds'])
    
    daily_sales = []
    for date in df['ds']:
        # 계절성 패턴 (사인 함수 기반)
        day_of_year = date.dayofyear
        seasonal_multiplier = 2 * np.sin(2 * np.pi * (day_of_year - 80) / 365) + 3
        
        # 기본 트렌드 (연 8% 성장)
        year = date.year - int(start_date[:4])
        trend_multiplier = (1 + yearly_growth) ** year
        
        # 일별 판매량 계산
        sales = base_sales * seasonal_multiplier * trend_multiplier
        
        # 노이즈 추가
        noise = sales * np.random.uniform(-noise_factor, noise_factor)
        sales += noise
        
        # 특별 이벤트 (여름 폭염 시뮬레이션)
        if 180 <= day_of_year <= 240: # 7-8월
            if np.random.rand() < 0.15: # 15% 확률로 폭염일
                sales *= (1 + extreme_heat_factor)
        
        daily_sales.append(max(0, sales))
        
    df['y'] = daily_sales
    return df.set_index('ds')

def evaluate_models(train, test):
    """
    세 가지 모델의 예측 성능을 비교합니다.

    Args:
        train (pd.DataFrame): 학습 데이터.
        test (pd.DataFrame): 테스트 데이터.

    Returns:
        dict: 각 모델의 RMSE와 예측 결과를 담은 딕셔너리.
    """
    # 1. 단순 선형회귀 모델
    lr = LinearRegression()
    X_train = np.arange(len(train)).reshape(-1, 1)
    y_train = train['y'].values
    lr.fit(X_train, y_train)
    
    X_test = np.arange(len(train), len(train) + len(test)).reshape(-1, 1)
    lr_pred = lr.predict(X_test)
    lr_rmse = np.sqrt(mean_squared_error(test['y'], lr_pred))
    
    # 2. 단순 계절성 모델 (전년도 데이터 그대로 사용)
    seasonal_pred_df = pd.DataFrame(index=test.index)
    for date in test.index:
        prev_year = date.year - 1
        prev_date = date.replace(year=prev_year)
        if prev_date in train.index:
            seasonal_pred_df.loc[date, 'y_pred'] = train.loc[prev_date, 'y']
        else:
            seasonal_pred_df.loc[date, 'y_pred'] = train.loc[prev_date.replace(year=prev_year-1), 'y']
    seasonal_rmse = np.sqrt(mean_squared_error(test['y'], seasonal_pred_df['y_pred']))
    
    # 3. 홀트-윈터스 모델
    hw_model = ExponentialSmoothing(train['y'], seasonal_periods=365, trend='add', seasonal='mul', damped_trend=True).fit()
    hw_pred = hw_model.forecast(len(test))
    hw_rmse = np.sqrt(mean_squared_error(test['y'], hw_pred))
    
    return {
        'Linear Regression': {'RMSE': lr_rmse, 'predictions': lr_pred},
        'Seasonal Naive': {'RMSE': seasonal_rmse, 'predictions': seasonal_pred_df['y_pred']},
        'Holt-Winters': {'RMSE': hw_rmse, 'predictions': hw_pred}
    }

def visualize_results(data, models, forecast_data, decomposition_result):
    """
    데이터, 예측 결과, 성능을 종합적으로 시각화합니다.

    Args:
        data (pd.DataFrame): 전체 데이터.
        models (dict): 각 모델의 예측 결과.
        forecast_data (pd.Series): 홀트-윈터스 모델의 최종 예측 결과.
        decomposition_result (DecompositionResult): 계절성 분해 결과.
    """
    fig = plt.figure(figsize=(18, 24))
    
    # 1. 3년 실제 데이터 + 1년 예측 그래프
    ax1 = fig.add_subplot(4, 1, 1)
    ax1.set_title('아이스크림 판매량 예측: 홀트-윈터스 모델', fontsize=20)
    ax1.plot(data.index, data['y'], label='실제 판매량', color='gray', alpha=0.7)
    ax1.plot(forecast_data.index, forecast_data, label='2025년 예측 판매량', color='blue', linewidth=2)
    ax1.axvline(pd.to_datetime('2025-01-01'), color='red', linestyle='--', label='예측 시작점')
    ax1.set_ylabel('판매량 (개)', fontsize=14)
    ax1.legend(loc='upper left', fontsize=12)
    ax1.grid(True, linestyle='--', alpha=0.6)

    # 2. 계절성 분해 그래프
    ax2 = fig.add_subplot(4, 1, 2)
    ax2.set_title('트렌드', fontsize=16)
    decomposition_result.trend.plot(ax=ax2, color='blue', linewidth=2)
    ax2.grid(True, linestyle='--', alpha=0.6)
    
    ax3 = fig.add_subplot(4, 1, 3)
    ax3.set_title('계절성', fontsize=16)
    decomposition_result.seasonal.plot(ax=ax3, color='green', linewidth=2)
    ax3.grid(True, linestyle='--', alpha=0.6)

    ax4 = fig.add_subplot(4, 1, 4)
    ax4.set_title('잔차', fontsize=16)
    decomposition_result.resid.plot(ax=ax4, color='purple', linewidth=2)
    ax4.grid(True, linestyle='--', alpha=0.6)
    ax4.set_xlabel('시간', fontsize=14)
    
    plt.tight_layout()
    plt.savefig('icecream_forecast_analysis.png')
    plt.show()

def calculate_business_metrics(forecast_df):
    """
    비즈니스 지표를 계산하고 출력합니다.

    Args:
        forecast_df (pd.Series): 2025년 예측 데이터.
    """
    print("\n" + "="*50)
    print("💰 2025년 아이스크림 판매량 예측 및 비즈니스 임팩트")
    print("="*50)
    
    # 월별 예측 판매량
    monthly_forecast = forecast_df.resample('M').mean().round().astype(int)
    print("\n**월별 예측 판매량 (2025년):**")
    print(monthly_forecast.to_string())
    
    # 주별 예측 판매량
    weekly_forecast = forecast_df.resample('W').mean().round().astype(int)
    print("\n**주별 예측 판매량 (2025년, 일 평균):**")
    print(weekly_forecast.head().to_string())

    # 재고 최적화 전략
    print("\n**재고 최적화 전략:**")
    print("- 여름(6-8월) 피크: 예측량의 120%까지 발주하여 품절 방지.")
    print("- 겨울(12-2월) 비수기: 예측량의 80%만 발주하여 폐기 비용 절감.")
    print("- 예측 시스템 기반 발주 자동화 시, 재고 부족/과잉 위험도를 획기적으로 낮출 수 있습니다.")

def main():
    """메인 실행 함수."""
    setup_matplotlib_korean_font()
    
    # 1. 시뮬레이션 데이터 생성 (2022년~2024년)
    print("1. 3년간 아이스크림 판매량 시뮬레이션 데이터 생성...")
    sales_data = generate_sales_data()
    
    # 데이터 분할: 학습 데이터 (2022-2024), 테스트 데이터 (2025년 시뮬레이션용)
    train_data = sales_data.loc[:'2024-12-31']
    test_data = generate_sales_data(start_date='2025-01-01', end_date='2025-12-31')
    
    # 2. 홀트-윈터스 모델 학습 및 2025년 판매량 예측
    print("\n2. 홀트-윈터스 모델 학습 및 2025년 판매량 예측...")
    hw_model = ExponentialSmoothing(train_data['y'], seasonal_periods=365, trend='add', seasonal='mul', damped_trend=True).fit()
    forecast_2025 = hw_model.forecast(365)
    
    # 3. 계절성 분해
    print("3. 판매 데이터의 트렌드, 계절성, 잔차 분해...")
    decomposition_result = seasonal_decompose(train_data['y'], model='multiplicative', period=365)
    
    # 4. 모델 성능 비교
    print("\n4. 다른 모델들과의 예측 성능 비교...")
    models_performance = evaluate_models(train_data, test_data)
    performance_df = pd.DataFrame({name: {'RMSE': details['RMSE']} for name, details in models_performance.items()}).T
    print(performance_df)
    
    # 5. 결과 시각화
    print("5. 모든 결과를 시각화하고 'icecream_forecast_analysis.png'로 저장...")
    combined_data = pd.concat([train_data, test_data])
    visualize_results(combined_data, models_performance, forecast_2025, decomposition_result)

    # 6. 비즈니스 적용 (월별/주별 예측 및 재고 전략)
    print("\n6. 비즈니스 적용을 위한 월별/주별 예측량 및 전략 계산...")
    calculate_business_metrics(forecast_2025)

if __name__ == "__main__":
    main()