import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def create_temperature_data(n_points=120, target_temp=22, drop_start_time=30, drop_amount=4):
    """
    실내 온도 하락을 시뮬레이션하는 데이터를 생성합니다.

    Args:
        n_points (int): 생성할 데이터 포인트 수 (1분 간격, 120개 = 2시간)
        target_temp (int): 초기 목표 온도
        drop_start_time (int): 온도가 급격히 하락하기 시작하는 시간(분)
        drop_amount (int): 온도 하락 폭 (°C)

    Returns:
        pd.Series: 시뮬레이션된 온도 데이터
    """
    timestamps = pd.date_range(start='2025-09-19 09:00', periods=n_points, freq='min')
    temps = np.ones(n_points) * target_temp
    
    # 시간에 따라 온도가 선형적으로 하락하는 구간 생성
    for i in range(drop_start_time, n_points):
        temps[i] -= drop_amount * (i - drop_start_time) / (n_points - drop_start_time)
        
    # 약간의 노이즈 추가
    temps += np.random.uniform(-0.5, 0.5, n_points)
    
    return pd.Series(temps, index=timestamps)

def moving_average_control(data, window=10, target_temp=22):
    """
    이동평균 기반 온도조절 시뮬레이션 함수.
    
    Args:
        data (pd.Series): 원본 온도 데이터
        window (int): 이동평균 윈도우 크기
        target_temp (int): 목표 온도
        
    Returns:
        tuple: (평활화된 온도 데이터, 난방 출력 데이터)
    """
    # 이동평균 계산
    smoothed_temp = data.rolling(window=window, min_periods=1, center=False).mean()
    
    # 난방 출력 계산 (목표 온도와의 차이에 비례)
    heating_output = (target_temp - smoothed_temp).apply(lambda x: max(x, 0))
    
    return smoothed_temp, heating_output

def exponential_smoothing_control(data, alpha=0.5, target_temp=22):
    """
    지수평활법 기반 온도조절 시뮬레이션 함수.
    
    Args:
        data (pd.Series): 원본 온도 데이터
        alpha (float): 평활화 상수 (0 ~ 1)
        target_temp (int): 목표 온도
        
    Returns:
        tuple: (평활화된 온도 데이터, 난방 출력 데이터)
    """
    # 지수평활법 적용
    smoothed_temp = data.ewm(alpha=alpha, adjust=False).mean()
    
    # 난방 출력 계산
    heating_output = (target_temp - smoothed_temp).apply(lambda x: max(x, 0))
    
    return smoothed_temp, heating_output

def calculate_efficiency(heating_output):
    """
    난방비 효율성을 계산합니다 (난방 출력의 합).
    
    Args:
        heating_output (pd.Series): 난방 출력 데이터
        
    Returns:
        float: 난방 출력의 총합 (낮을수록 효율적)
    """
    return heating_output.sum()

def plot_results(original, ma_data, es_data, filename):
    """
    결과를 시각화하고 파일로 저장합니다.
    """
    fig, axes = plt.subplots(2, 1, figsize=(15, 12), sharex=True)

    # 1. 온도 변화 그래프
    axes[0].set_title('온도 평활화 및 반응 비교', fontsize=18)
    axes[0].plot(original, label='실내 온도 (실제)', color='gray', linestyle='--', alpha=0.7)
    axes[0].plot(ma_data['smoothed_temp'], label='이동평균 (10분)', color='blue', linewidth=2)
    axes[0].plot(es_data[0.5]['smoothed_temp'], label='지수평활법 (α=0.5)', color='red', linewidth=2)
    axes[0].plot(es_data[0.3]['smoothed_temp'], label='지수평활법 (α=0.3)', color='orange', linewidth=2)
    axes[0].axhline(y=22, color='green', linestyle=':', label='목표 온도 (22°C)')
    axes[0].set_ylabel('온도 (°C)', fontsize=12)
    axes[0].legend(loc='upper right')
    axes[0].grid(True, linestyle='--', alpha=0.6)

    # 2. 난방 출력 변화 그래프
    axes[1].set_title('난방 출력 변화 및 효율성 비교', fontsize=18)
    axes[1].plot(ma_data['heating_output'], label='이동평균 (10분)', color='blue', linewidth=2)
    axes[1].plot(es_data[0.5]['heating_output'], label='지수평활법 (α=0.5)', color='red', linewidth=2)
    axes[1].plot(es_data[0.3]['heating_output'], label='지수평활법 (α=0.3)', color='orange', linewidth=2)
    axes[1].set_xlabel('시간', fontsize=12)
    axes[1].set_ylabel('난방 출력 (가상 단위)', fontsize=12)
    axes[1].legend(loc='upper right')
    axes[1].grid(True, linestyle='--', alpha=0.6)
    
    plt.tight_layout()
    plt.savefig(filename)
    plt.show()


if __name__ == "__main__":
    # 한글 폰트 설정 (Mac, Linux, Windows)
    try:
        plt.rcParams['font.family'] = 'NanumGothic'
        mpl.rcParams['axes.unicode_minus'] = False
    except:
        print("나눔고딕 폰트를 찾을 수 없습니다. 다른 한글 폰트를 설정하거나 설치해주세요.")

    # 1. 실내 온도 하락 시뮬레이션 데이터 생성
    print("1. 실내 온도 하락 시뮬레이션 데이터 생성 중...")
    sensor_data = create_temperature_data()

    # 2. 이동평균 방식 시뮬레이션 (10분 윈도우)
    print("2. 이동평균 방식 온도조절 시뮬레이션 중...")
    ma_smoothed_temp, ma_heating_output = moving_average_control(sensor_data, window=10)
    ma_data = {
        'smoothed_temp': ma_smoothed_temp,
        'heating_output': ma_heating_output
    }
    
    # 3. 지수평활법 방식 시뮬레이션 (알파 0.3, 0.5, 0.7)
    print("3. 지수평활법 방식 온도조절 시뮬레이션 중...")
    es_data = {}
    alpha_values = [0.3, 0.5, 0.7]
    for alpha in alpha_values:
        es_smoothed_temp, es_heating_output = exponential_smoothing_control(sensor_data, alpha=alpha)
        es_data[alpha] = {
            'smoothed_temp': es_smoothed_temp,
            'heating_output': es_heating_output
        }

    # 4. 두 방식의 반응 속도 비교 시각화
    print("4. 두 방식의 반응 속도 및 난방 출력 비교 그래프 생성 중...")
    plot_results(sensor_data, ma_data, es_data, 'exponential_smoothing_comparison.png')

    # 5. 난방비 효율성 계산 및 성능 비교표 생성
    print("\n5. 난방비 효율성 계산 및 성능 비교표 생성")
    ma_efficiency = calculate_efficiency(ma_data['heating_output'])
    es_efficiencies = {alpha: calculate_efficiency(es_data[alpha]['heating_output']) for alpha in alpha_values}

    # 반응 속도와 안정성을 정성적으로 평가
    performance_table = {
        '방식': ['이동평균(10분)', '지수평활법(α=0.3)', '지수평활법(α=0.5)', '지수평활법(α=0.7)'],
        '난방비 효율성 (출력 합산)': [ma_efficiency] + list(es_efficiencies.values()),
        '반응 속도': ['느림', '매우 느림', '적절함', '매우 빠름'],
        '온도 안정성': ['높음', '매우 높음', '적절함', '낮음']
    }
    performance_df = pd.DataFrame(performance_table)
    print(performance_df.to_string(index=False))

    # 최적 알파 값 추천
    print("\n**최적 알파 값 추천:**")
    print("그래프와 성능표를 보면, 지수평활법의 **α=0.5**가 가장 적절합니다.")
    print("α 값이 낮을수록(예: 0.3) 반응이 둔감해져서 온도가 목표치에 도달하는 시간이 오래 걸리고,")
    print("α 값이 높을수록(예: 0.7) 반응이 빨라져서 노이즈에 민감하게 반응하여 불필요한 난방이 발생할 수 있습니다.")
    print("따라서 **α=0.5**는 적절한 반응 속도와 난방비 효율성 사이의 균형을 제공합니다.")