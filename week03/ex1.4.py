import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import matplotlib as mpl

def generate_sensor_data(n_points=36, true_temp=25, noise_range=2, freq='5min'):
    """
    온도 센서 데이터를 생성합니다.
    실제 온도(25°C)에 랜덤 노이즈를 추가하여 센서 측정값을 모사합니다.

    Args:
        n_points (int): 생성할 데이터 포인트 수
        true_temp (int): 실제 온도 값
        noise_range (int): 노이즈의 최대 변동 범위
        freq (str): 측정 간격 (예: '1min', '5min', '15min')

    Returns:
        pd.Series: 생성된 온도 센서 데이터
    """
    # 지정된 간격과 포인트 수로 인덱스 생성
    timestamps = pd.date_range(start='2025-09-19 09:00', periods=n_points, freq=freq)
    
    # 실제 온도에 -noise_range ~ +noise_range 범위의 랜덤 노이즈 추가
    noise = np.random.uniform(-noise_range, noise_range, n_points)
    data = true_temp + noise
    
    return pd.Series(data, index=timestamps)

def apply_moving_average(data, windows):
    """
    이동평균 필터를 적용하여 데이터를 평활화합니다.

    Args:
        data (pd.Series): 원본 시계열 데이터
        windows (list): 적용할 윈도우 크기(분) 리스트

    Returns:
        dict: 각 윈도우 크기별로 평활화된 데이터를 담고 있는 딕셔너리
    """
    smoothed_data = {}
    for window in windows:
        # rolling().mean() 함수를 사용하여 이동평균 계산
        # center=False로 설정하여 현재 시점 이전의 데이터만 사용 (실시간 처리에 적합)
        smoothed_data[f'{window}분 평균'] = data.rolling(window=window, min_periods=1, center=False).mean()
    return smoothed_data

def plot_results(original_data, smoothed_data):
    """
    원본 데이터와 평활화된 데이터를 시각화합니다.

    Args:
        original_data (pd.Series): 원본 데이터
        smoothed_data (dict): 평활화된 데이터 딕셔너리
    """
    plt.figure(figsize=(15, 8))
    plt.plot(original_data, label='원본 데이터', color='gray', alpha=0.6, marker='o', markersize=3)
    
    colors = ['blue', 'green', 'red']
    for i, (label, data) in enumerate(smoothed_data.items()):
        plt.plot(data, label=label, color=colors[i], linewidth=2)
        
    plt.title('이동평균을 이용한 센서 노이즈 제거', fontsize=18)
    plt.xlabel('시간', fontsize=12)
    plt.ylabel('온도 (°C)', fontsize=12)
    plt.legend(loc='upper right', fontsize=10)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig('moving_average_result.png')
    plt.show()

def evaluate_noise_reduction(original_data, smoothed_data):
    """
    각 윈도우별 노이즈 제거 성능을 평가합니다.

    Args:
        original_data (pd.Series): 원본 데이터
        smoothed_data (dict): 평활화된 데이터 딕셔너리

    Returns:
        pd.DataFrame: 각 윈도우별 표준편차와 감소율을 담은 데이터프레임
    """
    results = {}
    original_std = original_data.std()
    
    results['원본'] = {'표준편차': original_std, '감소율 (%)': 0.0}
    
    for label, data in smoothed_data.items():
        # 이동평균 적용 후 표준편차 계산. 첫 몇 개 데이터는 NaN이 될 수 있으므로 제외하고 계산
        smoothed_std = data.dropna().std()
        reduction_rate = ((original_std - smoothed_std) / original_std) * 100
        results[label] = {'표준편차': smoothed_std, '감소율 (%)': reduction_rate}
        
    return pd.DataFrame(results).T

# 메인 실행 블록
if __name__ == "__main__":
    # 한글 폰트 설정
    try:
        plt.rcParams['font.family'] = 'NanumGothic'
        mpl.rcParams['axes.unicode_minus'] = False # 마이너스 폰트 깨짐 방지
    except:
        print("나눔고딕 폰트를 찾을 수 없습니다. 다른 한글 폰트를 설정하거나 설치해주세요.")
        
    # 1. 샘플 데이터 생성
    print("1. 샘플 데이터 생성 중...")
    # 3시간 (180분)을 5분 간격으로 나누면 36개의 데이터 포인트
    sensor_data = generate_sensor_data(n_points=36, freq='5min')
    
    # 2. 이동평균 계산
    print("2. 이동평균 계산 중...")
    # 측정 간격이 5분으로 바뀌었으므로, 윈도우 크기도 조정
    # 10분, 30분, 60분 윈도우는 각각 2개, 6개, 12개 데이터 포인트를 의미
    windows_to_apply = [10, 30, 60]
    smoothed_data = apply_moving_average(sensor_data, windows_to_apply)
    
    # 3. 원본 vs 평활화 결과 시각화
    print("3. 결과 시각화 및 'moving_average_result.png' 파일 저장 중...")
    plot_results(sensor_data, smoothed_data)
    
    # 4. 및 5. 최적 윈도우 크기 추천 및 성능 평가
    print("\n4. 및 5. 노이즈 제거 성능 평가 및 최적 윈도우 추천")
    performance_df = evaluate_noise_reduction(sensor_data, smoothed_data)
    print(performance_df)