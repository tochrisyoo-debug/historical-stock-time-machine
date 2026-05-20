import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import datetime
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# --------------------------------------------------
# 페이지 설정 및 테마 스타일 가이드 구성
# --------------------------------------------------
st.set_page_config(
    page_title="Historical Stock Time Machine: 1986 to Today",
    page_icon="⏱️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 다크 테마 금융 터미널 느낌의 고급 커스텀 CSS 주입
st.markdown("""
<style>
    .main-title {
        font-size: 2.8rem !important;
        font-weight: 800;
        background: -webkit-linear-gradient(45deg, #FF4B4B, #FF8F00, #FFD600);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .subtitle {
        font-size: 1.1rem;
        color: #A0AEC0;
        margin-bottom: 2rem;
    }
    .disclaimer-box {
        background-color: #1A1C24;
        border-left: 5px solid #FFCC00;
        border-radius: 6px;
        padding: 1rem 1.5rem;
        margin-bottom: 1.5rem;
        color: #E2E8F0;
    }
    .metric-container {
        background-color: #151821;
        border: 1px solid #2D3748;
        border-radius: 10px;
        padding: 1.2rem;
        text-align: center;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .metric-label {
        font-size: 0.85rem;
        color: #A0AEC0;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-bottom: 0.5rem;
    }
    .metric-val-green {
        font-size: 1.8rem;
        font-weight: 700;
        color: #10B981;
    }
    .metric-val-red {
        font-size: 1.8rem;
        font-weight: 700;
        color: #EF4444;
    }
    .metric-val-neutral {
        font-size: 1.8rem;
        font-weight: 700;
        color: #3B82F6;
    }
    .metric-desc {
        font-size: 0.8rem;
        color: #718096;
        margin-top: 0.3rem;
    }
    .narrative-card {
        background-color: #0F172A;
        border-left: 6px solid #FF4B4B;
        border-radius: 8px;
        padding: 1.5rem;
        margin: 1.5rem 0;
        color: #F1F5F9;
        font-size: 1.05rem;
        line-height: 1.7;
    }
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# 공통 포맷팅 헬퍼 함수
# --------------------------------------------------
def format_money(val):
    """지수 표기법(scientific notation) 없이 가독성 좋은 달러 금액으로 변환"""
    if pd.isna(val) or val is None:
        return "N/A"
    return f"${val:,.2f}"

def format_multiple(val):
    """수익률 배수 포맷팅"""
    if pd.isna(val) or val is None:
        return "N/A"
    return f"{val:,.1f}x"

def format_percent(val):
    """퍼센트 포맷팅"""
    if pd.isna(val) or val is None:
        return "N/A"
    return f"{val:,.2f}%"


# --------------------------------------------------
# 핵심 비즈니스 로직 함수 정의 (정밀 백테스트 알고리즘)
# --------------------------------------------------

@st.cache_data(ttl=3600)
def fetch_stock_data(ticker, start_date, end_date):
    """yfinance를 통한 무중단 주가 데이터 다운로드 (문자열 날짜 형식 변환 호환 추가)"""
    try:
        start_str = start_date.strftime('%Y-%m-%d') if hasattr(start_date, 'strftime') else str(start_date)
        end_str = end_date.strftime('%Y-%m-%d') if hasattr(end_date, 'strftime') else str(end_date)
        data = yf.download(ticker, start=start_str, end=end_str, progress=False)
        if data is None or data.empty:
            return None
        return data
    except Exception:
        return None

def clean_stock_data(data):
    """시계열 인덱스 중복 제거, timezone 제거, 다중인덱스 열 차단 등 원천 가공"""
    if data is None or data.empty:
        return None
    cleaned = data.copy()
    
    # 1. MultiIndex Columns 일련의 플랫(Flat) 가공
    if isinstance(cleaned.columns, pd.MultiIndex):
        cleaned.columns = cleaned.columns.get_level_values(0)
        
    # 2. 문자열 트리밍 및 중복 열 이름 방지
    cleaned.columns = [str(c).strip() for c in cleaned.columns]
    cleaned = cleaned.loc[:, ~cleaned.columns.duplicated()]
    
    # 3. 누락된 컬럼 교차 정의
    if 'Adj Close' not in cleaned.columns and 'Close' in cleaned.columns:
        cleaned['Adj Close'] = cleaned['Close']
    elif 'Close' not in cleaned.columns and 'Adj Close' in cleaned.columns:
        cleaned['Close'] = cleaned['Adj Close']
        
    if 'Close' not in cleaned.columns or 'Adj Close' not in cleaned.columns:
        return None
        
    # 4. 시간대 인덱스 결측치 처리 및 중복 일자 정제
    cleaned.index = cleaned.index.tz_localize(None)
    cleaned = cleaned[~cleaned.index.duplicated(keep='first')]
    cleaned = cleaned.dropna(subset=['Close', 'Adj Close'])
    
    # 5. 핵심 데이터를 1차원 숫자 배열로 변환 강제
    for col in ['Open', 'High', 'Low', 'Close', 'Adj Close', 'Volume']:
        if col in cleaned.columns:
            if isinstance(cleaned[col], pd.DataFrame):
                cleaned[col] = cleaned[col].iloc[:, 0]
            cleaned[col] = pd.to_numeric(cleaned[col], errors='coerce')
            
    return cleaned

@st.cache_data(ttl=86400)
def get_company_info(ticker):
    """기업 세부 메타 정보 획득 (속도 향상을 위해 fast_info 우선 사용 적용)"""
    try:
        t = yf.Ticker(ticker)
        info = {}
        if hasattr(t, 'fast_info'):
            info['longName'] = t.fast_info.get('name', ticker)
            info['quoteType'] = t.fast_info.get('quoteType', 'EQUITY')
        else:
            info = t.info
            
        name = info.get('longName') or info.get('shortName') or ticker
        quote_type = info.get('quoteType') or 'EQUITY'
        return {"name": name, "type": quote_type}
    except Exception:
        return {"name": ticker, "type": "EQUITY"}

def find_all_time_low(data, price_col):
    """주어진 분석 범위 안에서 역사적 최저점 탐색"""
    if data is None or data.empty or price_col not in data.columns:
        return None, None
    try:
        low_idx = data[price_col].idxmin()
        if isinstance(low_idx, (pd.Series, pd.Index)):
            low_idx = low_idx[0]
        low_val = data.loc[low_idx, price_col]
        if isinstance(low_val, pd.Series):
            low_val = float(low_val.iloc[0])
        else:
            low_val = float(low_val)
        return low_idx, low_val
    except Exception:
        return None, None

def find_high_after_low(data, low_date, price_col):
    """최저점 매수일(low_date) 이후 찾아온 역사적 최고점과 날짜 반환"""
    if data is None or data.empty or price_col not in data.columns or low_date is None:
        return None, None
    try:
        sub_data = data.loc[low_date:]
        if len(sub_data) < 1:
            return None, None
        high_idx = sub_data[price_col].idxmax()
        if isinstance(high_idx, (pd.Series, pd.Index)):
            high_idx = high_idx[0]
        high_val = sub_data.loc[high_idx, price_col]
        if isinstance(high_val, pd.Series):
            high_val = float(high_val.iloc[0])
        else:
            high_val = float(high_val)
        return high_idx, high_val
    except Exception:
        return None, None

def find_best_buy_sell_pair(data, price_col, min_holding_years=None):
    """
    O(N) 선형 시간 복잡도로 최소 보유 기간 조건을 만족하는 역사상 최대 수익 매수·매도 조합 탐색.
    """
    if data is None or len(data) < 2 or price_col not in data.columns:
        return None
    
    prices = data[price_col].values.astype(float)
    dates = data.index
    
    best_buy_idx = -1
    best_sell_idx = -1
    max_ratio = -1.0
    
    if min_holding_years is None or min_holding_years == 0:
        min_idx_so_far = 0
        for t in range(1, len(prices)):
            if prices[t] < prices[min_idx_so_far]:
                min_idx_so_far = t
            
            denom = prices[min_idx_so_far]
            if denom <= 0:
                continue
                
            ratio = prices[t] / denom
            if ratio > max_ratio and t > min_idx_so_far:
                max_ratio = ratio
                best_buy_idx = min_idx_so_far
                best_sell_idx = t
    else:
        target_days = int(365.25 * min_holding_years)
        valid_buy_limit = -1
        min_idx_so_far = -1
        
        for t in range(len(prices)):
            while (valid_buy_limit + 1) < t and (dates[t] - dates[valid_buy_limit + 1]).days >= target_days:
                valid_buy_limit += 1
                if min_idx_so_far == -1 or prices[valid_buy_limit] < prices[min_idx_so_far]:
                    min_idx_so_far = valid_buy_limit
            
            if min_idx_so_far != -1:
                denom = prices[min_idx_so_far]
                if denom <= 0:
                    continue
                ratio = prices[t] / denom
                if ratio > max_ratio:
                    max_ratio = ratio
                    best_buy_idx = min_idx_so_far
                    best_sell_idx = t
                    
    if best_buy_idx == -1 or best_sell_idx == -1:
        return None
        
    return dates[best_buy_idx], dates[best_sell_idx]

def calculate_ending_value(initial_investment, buy_price, sell_price):
    """최종 자산 가치 산출 (제로 에러 방지)"""
    if buy_price <= 0:
        return 0.0
    return float(initial_investment * (sell_price / buy_price))

def calculate_cagr(initial_value, ending_value, years):
    """연평균 복리수익률(CAGR) 산출 (지수 오버플로 방지)"""
    if years <= 0 or initial_value <= 0 or ending_value <= 0:
        return 0.0
    try:
        return float((ending_value / initial_value) ** (1.0 / years) - 1.0) * 100.0
    except Exception:
        return 0.0

def calculate_drawdowns(data, price_col):
    """최대 낙폭(Drawdown) 분석 데이터프레임 고속 연산 생성"""
    if data is None or data.empty or price_col not in data.columns:
        df = pd.DataFrame(index=data.index if data is not None else [])
        df[price_col] = 0.0
        df['Peak'] = 0.0
        df['Drawdown'] = 0.0
        return df
    df = data[[price_col]].copy()
    df['Peak'] = df[price_col].cummax()
    df['Drawdown'] = np.where(df['Peak'] > 0, (df[price_col] / df['Peak']) - 1.0, 0.0)
    return df

def calculate_crash_statistics(data, price_col):
    """역사적 위험 시계열 분석을 통한 폭락 견딤 횟수 분석"""
    if data is None or data.empty or price_col not in data.columns:
        return 0.0, 0, 0, 0
    dd_df = calculate_drawdowns(data, price_col)
    dds = dd_df['Drawdown'].values
    
    def count_episodes(threshold):
        blocks = 0
        in_block = False
        for val in dds:
            if val <= threshold:
                if not in_block:
                    blocks += 1
                    in_block = True
            else:
                if in_block and val > (threshold + 0.05): # 약간의 완충을 통한 노이즈 카운팅 방지
                    in_block = False
        return blocks

    crash_50 = count_episodes(-0.50)
    crash_70 = count_episodes(-0.70)
    crash_80 = count_episodes(-0.80)
    
    max_dd = dd_df['Drawdown'].min() * 100.0 if not dd_df['Drawdown'].empty else 0.0
    return max_dd, crash_50, crash_70, crash_80

def calculate_rolling_one_year_returns(data, price_col):
    """1년(영업일 기준 약 252일) 기준 최고 및 최악의 연간 수익률 분석"""
    if data is None or len(data) < 252 or price_col not in data.columns:
        return "데이터 부족", "데이터 부족"
    df = data[[price_col]].copy()
    df['Prev_Year'] = df[price_col].shift(252)
    df['Return_1Y'] = (df[price_col] / df['Prev_Year'] - 1.0) * 100.0
    
    max_1y = df['Return_1Y'].max()
    min_1y = df['Return_1Y'].min()
    
    if pd.isna(max_1y):
        max_1y = "데이터 부족"
    if pd.isna(min_1y):
        min_1y = "데이터 부족"
        
    return max_1y, min_1y


# --------------------------------------------------
# 단일 종목 완전 분석 수행 모듈
# --------------------------------------------------
def analyze_single_ticker(ticker, initial_investment, start_date, end_date, price_col, min_holding_years):
    raw_data = fetch_stock_data(ticker, start_date, end_date)
    cleaned = clean_stock_data(raw_data)
    if cleaned is None or len(cleaned) < 5:
        return None
    
    info = get_company_info(ticker)
    
    # 1. 역사적 최저가 분석
    atl_date, atl_price = find_all_time_low(cleaned, price_col)
    if atl_date is None:
        return None
        
    atl_close_real = cleaned.loc[atl_date, 'Close']
    if isinstance(atl_close_real, pd.Series):
        atl_close_real = atl_close_real.iloc[0]
    atl_vol = cleaned.loc[atl_date, 'Volume'] if 'Volume' in cleaned.columns else 0.0
    if isinstance(atl_vol, pd.Series):
        atl_vol = atl_vol.iloc[0]
        
    # 최저점 기준 현재 보유 시뮬레이션
    current_price = float(cleaned[price_col].iloc[-1])
    atl_held_ending = calculate_ending_value(initial_investment, atl_price, current_price)
    
    # 2. 최저가 이후 최고가 매도 시나리오
    peak_after_low_date, peak_after_low_price = find_high_after_low(cleaned, atl_date, price_col)
    
    # 3. 완벽한 타이밍의 거래 탐색
    best_pair = find_best_buy_sell_pair(cleaned, price_col, min_holding_years)
    if best_pair is None:
        return None
    bb_date, bs_date = best_pair
    
    bb_price = float(cleaned.loc[bb_date, price_col])
    bs_price = float(cleaned.loc[bs_date, price_col])
    
    # 성과 지표 계산
    opt_ending_val = calculate_ending_value(initial_investment, bb_price, bs_price)
    opt_return_multiple = bs_price / bb_price if bb_price > 0 else 0.0
    opt_total_return_pct = (opt_return_multiple - 1.0) * 100.0 if opt_return_multiple > 0 else 0.0
    
    hold_days = (bs_date - bb_date).days
    hold_years = hold_days / 365.25
    opt_cagr = calculate_cagr(initial_investment, opt_ending_val, hold_years)
    
    # 4. 현재까지 보유(Hold until today) 벤치마크
    start_price = float(cleaned[price_col].iloc[0])
    bh_ending_val = calculate_ending_value(initial_investment, start_price, current_price)
    bh_return_pct = (current_price / start_price - 1.0) * 100.0 if start_price > 0 else 0.0
    total_days = (cleaned.index[-1] - cleaned.index[0]).days
    total_years = total_days / 365.25
    bh_cagr = calculate_cagr(initial_investment, bh_ending_val, total_years)
    
    # 최적 매매 후 현재까지 계속 보유했을 시의 가치
    opt_held_ending_val = calculate_ending_value(initial_investment, bb_price, current_price)
    
    # 5. 최대 낙폭 및 리스크 지표
    max_dd, crash_50, crash_70, crash_80 = calculate_crash_statistics(cleaned, price_col)
    max_1y_ret, min_1y_ret = calculate_rolling_one_year_returns(cleaned, price_col)
    
    # 최적 거래 기간의 최대 낙폭 산출
    optimal_period_df = cleaned.loc[bb_date:bs_date]
    opt_max_dd, _, _, _ = calculate_crash_statistics(optimal_period_df, price_col)
    
    # 현재 최고점 대비 낙폭 수치
    hist_peak_price = float(cleaned[price_col].max())
    curr_dd_from_peak = (current_price / hist_peak_price - 1.0) * 100.0 if hist_peak_price > 0 else 0.0

    return {
        "ticker": ticker,
        "company_name": info["name"],
        "quote_type": info["type"],
        "data_start": cleaned.index[0],
        "data_end": cleaned.index[-1],
        "trading_days": len(cleaned),
        "atl_date": atl_date,
        "atl_price": atl_price,
        "atl_close_real": float(atl_close_real),
        "atl_volume": float(atl_vol),
        "atl_held_ending": atl_held_ending,
        "peak_after_low_date": peak_after_low_date,
        "peak_after_low_price": peak_after_low_price,
        "best_buy_date": bb_date,
        "best_sell_date": bs_date,
        "best_buy_price": bb_price,
        "best_sell_price": bs_price,
        "best_return_multiple": opt_return_multiple,
        "best_total_return_pct": opt_total_return_pct,
        "best_ending_value": opt_ending_val,
        "best_cagr": opt_cagr,
        "holding_years": hold_years,
        "holding_days": hold_days,
        "buy_hold_ending": bh_ending_val,
        "buy_hold_return_pct": bh_return_pct,
        "buy_hold_cagr": bh_cagr,
        "opt_held_ending": opt_held_ending_val,
        "max_drawdown": max_dd,
        "opt_period_max_drawdown": opt_max_dd,
        "crash_50": crash_50,
        "crash_70": crash_70,
        "crash_80": crash_80,
        "max_1y_ret": max_1y_ret,
        "min_1y_ret": min_1y_ret,
        "current_drawdown": curr_dd_from_peak,
        "df": cleaned
    }


# --------------------------------------------------
# 시각화 컴포넌트 함수 정의
# --------------------------------------------------
def plot_price_chart(data, price_col, best_buy_date, best_sell_date, all_time_low_date):
    """로그 스케일 및 일반 스케일 주가 추이와 임계점 매핑 차트"""
    fig = go.Figure()
    
    # 주가 실선 플로팅
    fig.add_trace(go.Scatter(
        x=data.index,
        y=data[price_col],
        mode='lines',
        name='주가 추이',
        line=dict(color='#4F46E5', width=1.5),
        opacity=0.8
    ))
    
    # 역사적 최저점(ATL) 바인딩
    if all_time_low_date in data.index:
        atl_val = data.loc[all_time_low_date, price_col]
        if isinstance(atl_val, pd.Series):
            atl_val = atl_val.iloc[0]
        fig.add_trace(go.Scatter(
            x=[all_time_low_date],
            y=[atl_val],
            mode='markers+text',
            name='역사적 최저점(ATL)',
            marker=dict(color='#F59E0B', size=11, symbol='star'),
            text=["역사적 최저가"],
            textposition="bottom center"
        ))
    
    # 최적 매수 타이밍 매핑
    if best_buy_date in data.index:
        bb_val = data.loc[best_buy_date, price_col]
        if isinstance(bb_val, pd.Series):
            bb_val = bb_val.iloc[0]
        fig.add_trace(go.Scatter(
            x=[best_buy_date],
            y=[bb_val],
            mode='markers+text',
            name='타임머신 매수점',
            marker=dict(color='#10B981', size=13, symbol='triangle-up', line=dict(color='white', width=1.5)),
            text=["최적 매수일"],
            textposition="top center"
        ))
    
    # 최적 매도 타이밍 매핑
    if best_sell_date in data.index:
        bs_val = data.loc[best_sell_date, price_col]
        if isinstance(bs_val, pd.Series):
            bs_val = bs_val.iloc[0]
        fig.add_trace(go.Scatter(
            x=[best_sell_date],
            y=[bs_val],
            mode='markers+text',
            name='타임머신 매도점',
            marker=dict(color='#EF4444', size=13, symbol='triangle-down', line=dict(color='white', width=1.5)),
            text=["최적 매도일"],
            textposition="top center"
        ))

    fig.update_layout(
        title="📈 역사적 가격 트렌드 및 최적의 매매 노드 매핑",
        template='plotly_dark',
        xaxis=dict(showgrid=True, gridcolor='#1E293B', title="연도"),
        yaxis=dict(showgrid=True, gridcolor='#1E293B', type="log", title="조정 주가 (Log Scale, $)"),
        hovermode='x unified',
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=40, r=40, t=50, b=40)
    )
    return fig

def plot_investment_growth(data, price_col, initial_investment, buy_date):
    """최적 매수 타이밍 진입 시의 모의 투자 자산 성장 곡선"""
    if data is None or buy_date not in data.index:
        return go.Figure()
    sub_df = data.loc[buy_date:].copy()
    if len(sub_df) == 0:
        return go.Figure()
        
    start_price = sub_df[price_col].iloc[0]
    if start_price <= 0:
        return go.Figure()
    sub_df['Portfolio_Value'] = (sub_df[price_col] / start_price) * initial_investment
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=sub_df.index,
        y=sub_df['Portfolio_Value'],
        mode='lines',
        name='포트폴리오 평가액',
        line=dict(color='#10B981', width=2),
        fill='tozeroy',
        fillcolor='rgba(16, 185, 129, 0.08)'
    ))
    
    fig.update_layout(
        title=f"💰 최적 매수일 진입 후 자산 성장 추이 (초기 가입금: {format_money(initial_investment)})",
        template='plotly_dark',
        xaxis=dict(showgrid=True, gridcolor='#1E293B', title="기간"),
        yaxis=dict(showgrid=True, gridcolor='#1E293B', title="포트폴리오 가치 ($)"),
        hovermode='x unified',
        margin=dict(l=40, r=40, t=50, b=40)
    )
    return fig

def plot_drawdown_chart(data, price_col):
    """최대 자산 낙폭(Drawdown) 영역 차트"""
    dd_df = calculate_drawdowns(data, price_col)
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=dd_df.index,
        y=dd_df['Drawdown'] * 100.0,
        mode='lines',
        name='실시간 낙폭(%)',
        line=dict(color='#EF4444', width=1.2),
        fill='tozeroy',
        fillcolor='rgba(239, 68, 68, 0.15)'
    ))
    
    fig.update_layout(
        title="📉 전고점 대비 하락률 (Drawdown %)",
        template='plotly_dark',
        xaxis=dict(showgrid=True, gridcolor='#1E293B', title="연도"),
        yaxis=dict(showgrid=True, gridcolor='#1E293B', title="하락폭 (%)", suffix="%"),
        hovermode='x unified',
        margin=dict(l=40, r=40, t=50, b=40)
    )
    return fig


# --------------------------------------------------
# 웹 인터페이스 사이드바 컨트롤 패널 구성
# --------------------------------------------------
st.sidebar.image("https://img.icons8.com/color/96/time-machine.png", width=70)
st.sidebar.title("Temporal Control Panel")
st.sidebar.markdown("이동할 차원의 주식 시계열 및 필터 매개변수를 지정하세요.")

mode = st.sidebar.radio(
    "🧭 분석 시뮬레이션 모드 선택",
    ["단일 종목 집중 분석 (Single)", "다중 종목 성능 비교 (Multi)", "역사적 마켓 스캐너 (Scanner)"]
)

# 기본 입력 세션 구성
st.sidebar.markdown("---")
st.sidebar.subheader("🎯 핵심 모의 장치 구성")

if mode == "단일 종목 집중 분석 (Single)":
    ticker_input = st.sidebar.text_input("분석할 미국 주식 티커 입력 (예: NVDA)", "NVDA").strip().upper()
elif mode == "다중 종목 성능 비교 (Multi)":
    ticker_input = st.sidebar.text_area(
        "비교 대상 티커 목록 (쉼표구분)", 
        "NVDA, AAPL, MSFT, AMZN, NFLX, TSLA, AMD, MNST, CELH, ISRG"
    )
else:
    # 스캐너 기본 티커 셋
    ticker_input = st.sidebar.text_area(
        "스캔 대상 티커 목록",
        "NVDA, AAPL, MSFT, AMZN, NFLX, TSLA, AMD, MNST, CELH, ISRG, REGN, HD, COST, ORLY, CMG, BKNG, MELI, AVGO, ASML, LRCX, KLAC, SNPS, CDNS, INTU, CPRT, UNH, TMO, DHR, GOOGL, META, CRM, ADBE, AMAT, QCOM, MU"
    )

start_date_input = st.sidebar.date_input(
    "분석 시작일 지정", 
    value=datetime.date(1986, 1, 1),
    min_value=datetime.date(1980, 1, 1),
    max_value=datetime.date.today() - datetime.timedelta(days=90)
)

end_date_input = st.sidebar.date_input(
    "분석 종료일 지정",
    value=datetime.date.today()
)

initial_invest = st.sidebar.number_input(
    "초기 투자 시드머니 ($)", 
    min_value=100.0, 
    max_value=1e12, 
    value=100000.0, 
    step=10000.0,
    format="%.2f"
)

price_basis = st.sidebar.selectbox(
    "주가 분석 지표 기준",
    ["Adjusted Close (배당/지분반영 조정종가)", "Close (일반 수정 종가)"]
)
price_col = "Adj Close" if price_basis.startswith("Adjusted") else "Close"

min_holding_period = st.sidebar.selectbox(
    "최소 필수 보유 기간 (Lock-up)",
    ["제한 없음 (None)", "1년 (1 Year)", "3년 (3 Years)", "5년 (5 Years)", "10년 (10 Years)"]
)
min_years_map = {
    "제한 없음 (None)": None,
    "1년 (1 Year)": 1.0,
    "3년 (3 Years)": 3.0,
    "5년 (5 Years)": 5.0,
    "10년 (10 Years)": 10.0
}
min_holding_years = min_years_map[min_holding_period]

st.sidebar.markdown("---")
st.sidebar.subheader("🛡️ 고급 필터 및 스캔 조건")
exclude_etfs = st.sidebar.checkbox("ETF 거래 상품 제외", value=False)
exclude_low_liq = st.sidebar.checkbox("저유동성 종목 제외 (거래일 평균 5,000주 미만)", value=False)
exclude_penny = st.sidebar.checkbox("동전주 제외 (시작 시점 1달러 미만 페니스탁)", value=False)


# --------------------------------------------------
# 메인 레이아웃 타이틀 영역 및 경고 시스템 바인딩
# --------------------------------------------------
st.markdown("<div class='main-title'>⏱️ Historical Stock Time Machine: 1986 to Today</div>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>미국 증권시장 40여 년 역사의 숨겨진 저점과 완벽한 수익률 피크 노드를 실시간 추적합니다.</div>", unsafe_allow_html=True)

# 필수 명시 조항 경고문 상단 게시
st.markdown(
    """
    <div class='disclaimer-box'>
        <b>🛡️ 역사 분석 시뮬레이션 및 데이터 한계 경고 (Disclaimers)</b><br>
        • 본 분석 시스템에서 추출되는 결과는 과거의 모든 시계열 데이터를 완전하게 조회한 뒤 수행한 사후적(Hindsight) 백테스트 결과입니다. 실제 투자 상황에서는 역사적 최저점과 최점 고점을 실시간으로 예측해 거래하는 것이 불가능합니다. 본 도구는 학습 및 시나리오 분석용이며 투자 권유가 아닙니다.<br>
        • <b>yfinance 무료 금융 피드</b>는 티커 변경(HANS → MNST 등), 상장폐지(Delisted) 기업 누락으로 인한 <b>생존편향(Survivorship Bias)</b>을 완벽히 필터링하지 못할 수 있습니다. 상업적 목적의 완전한 검증을 위해서는 CRSP, Bloomberg, FactSet, Refinitiv 등의 상용 엔진 이용을 강력히 권장합니다.
    </div>
    """, 
    unsafe_allow_html=True
)


# --------------------------------------------------
# 실행부 분기 처리 (선택 모드별 뷰 구현)
# --------------------------------------------------

if mode == "단일 종목 집중 분석 (Single)":
    if not ticker_input:
        st.warning("분석할 티커 기호를 입력해 주세요.")
        st.stop()
        
    with st.spinner(f"차원 균열을 통해 {ticker_input}의 주가 우주를 다운로드 중..."):
        res = analyze_single_ticker(ticker_input, initial_invest, start_date_input, end_date_input, price_col, min_holding_years)
        
    if res is None:
        st.error(f"❌ '{ticker_input}' 종목 데이터를 가져오는데 실패했거나 분석 조건을 충족하지 못했습니다.")
        st.info("💡 팁: 해당 기간 내 비정상 거래정지 상태이거나 상장 전 상태일 수 있습니다. 시작일을 조정하거나 다른 티커를 분석해보세요.")
        st.stop()
        
    # 필터 체크
    is_etf = res["quote_type"] == "ETF"
    is_low_liq = res["df"]["Volume"].mean() < 5000 if 'Volume' in res["df"].columns else True
    is_penny = res["df"][price_col].iloc[0] < 1.0
    
    # 필터 경고 표시 및 세션 정지 처리
    if exclude_etfs and is_etf:
        st.warning(f"⚠️ ETF 필터 작동: 입력된 티커 {ticker_input}는 ETF 상품이므로 제외 요건을 충족했습니다.")
        st.stop()
    if exclude_low_liq and is_low_liq:
        st.warning(f"⚠️ 저유동성 필터 작동: 입력된 티커 {ticker_input}는 평균 거래량이 5,000주 미만이므로 분석 대상에서 필터링되었습니다.")
        st.stop()
    if exclude_penny and is_penny:
        st.warning(f"⚠️ 페니스탁 필터 작동: 입력된 티커 {ticker_input}는 첫 분석 시작점 주가가 $1 미만이므로 제외 요건을 충족했습니다.")
        st.stop()

    # 특정 티커 및 지배 구조 변경 주의 대상 명시 경고
    special_tickers = ["MNST", "HANS", "GOOG", "GOOGL", "META", "FB", "BKNG", "PCLN", "AVGO", "BRCM"]
    if any(stk in ticker_input for stk in special_tickers):
        st.warning(
            f"💡 **특수 티커 데이터 연속성 주의:** 분석하신 {ticker_input}은 과거 상호 변경(예: Monster Beverage의 이전 명칭 Hansen Natural 등)이나 "
            "주식 분할/구조조정 이력을 가집니다. yfinance 등 무료 피드는 이러한 인수 합병 및 구 티커 세션 데이터 유실 위험이 높으니 교차 확인을 필정하시기 바랍니다."
        )

    # ------------------ TOP METRIC CARDS ------------------
    st.subheader(f"📊 {res['company_name']} ({res['ticker']}) 종합 자원 탐색 분석")
    st.caption(f"기준 데이터 세그먼트: {res['data_start'].strftime('%Y-%m-%d')} ~ {res['data_end'].strftime('%Y-%m-%d')} (총 {res['trading_days']:,} 영업일)")
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f"""
        <div class="metric-container">
            <div class="metric-label">⏱️ 최대 성과 매수일</div>
            <div class="metric-val-neutral">{res['best_buy_date'].strftime('%Y-%m-%d')}</div>
            <div class="metric-desc">조정주가: {format_money(res['best_buy_price'])}</div>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown(f"""
        <div class="metric-container">
            <div class="metric-label">💰 최대 성과 매도일</div>
            <div class="metric-val-neutral">{res['best_sell_date'].strftime('%Y-%m-%d')}</div>
            <div class="metric-desc">조정주가: {format_money(res['best_sell_price'])}</div>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown(f"""
        <div class="metric-container">
            <div class="metric-label">🚀 역사상 최대 수익 배수</div>
            <div class="metric-val-green">{format_multiple(res['best_return_multiple'])}</div>
            <div class="metric-desc">총 수익률: {format_percent(res['best_total_return_pct'])}</div>
        </div>
        """, unsafe_allow_html=True)
    with col4:
        st.markdown(f"""
        <div class="metric-container">
            <div class="metric-label">📈 연평균 복리수익률 (CAGR)</div>
            <div class="metric-val-green">{format_percent(res['best_cagr'])}</div>
            <div class="metric-desc">보유 기간: {res['holding_years']:.2f}년 ({res['holding_days']:,}일)</div>
        </div>
        """, unsafe_allow_html=True)

    # ------------------ 상세 결과 스플릿 패널 ------------------
    st.markdown("<br>", unsafe_allow_html=True)
    tab1, tab2, tab3 = st.tabs(["🕒 타임머신 가상 투자 내역", "📉 위험 분석 및 변동성 프로파일", "📊 데이터베이스 일련 정보"])
    
    with tab1:
        # 가상의 타임라인 양적 평가 테이블
        st.markdown("### 💵 투자 시드머니에 따른 최대 수확 가치 비교")
        seed_amounts = [10000.0, 100000.0, 1000000.0]
        seed_data = []
        for seed in seed_amounts:
            end_val = calculate_ending_value(seed, res['best_buy_price'], res['best_sell_price'])
            bh_val = calculate_ending_value(seed, res['df'][price_col].iloc[0], float(res['df'][price_col].iloc[-1]))
            diff = end_val - bh_val
            seed_data.append({
                "투자 금액": format_money(seed),
                "타임머신 매도 가치 (최고점)": format_money(end_val),
                "매도 이익 (Profit)": format_money(end_val - seed),
                "단순 보유 가치 (현재까지 Hold)": format_money(bh_val),
                "백만분율 격차 대비 추가 이익": format_money(diff)
            })
        st.table(pd.DataFrame(seed_data))

        # 템포럴 퀀텀 시나리오 상세 요약 서술 카드
        st.markdown(f"""
        <div class="narrative-card">
            ⚡ <b>시간 왜곡 투자 시나리오:</b><br>
            당신이 타임머신을 탑승하여 <b>{res['best_buy_date'].strftime('%Y년 %m월 %d일')}</b>로 시간 이동을 해 
            <b>{format_money(initial_invest)}</b>을 <b>{res['company_name']}</b> 주식에 집중 예치했다면, 
            당시 평단가는 조정 가 기준 단돈 <b>{format_money(res['best_buy_price'])}</b>에 불과했습니다.<br><br>
            이후 역사 속 고난의 구간인 <b>{res['holding_days']:,}일</b> 동안 계좌를 잠근 채 인내한 후, 역사적 영광의 피크 시점인 
            <b>{res['best_sell_date'].strftime('%Y년 %m월 %d일')}</b>(당시 종가 <b>{format_money(res['best_sell_price'])}</b>)에 
            보유 전량을 장내 매도했다면 최종 평가금은 무려 <b>{format_money(res['best_ending_value'])}</b>으로 불어나게 됩니다!<br><br>
            이로 인해 발생한 누적 매매 차익은 <b>{format_money(res['best_ending_value'] - initial_invest)}</b>이며, 
            이 기간 동안의 복리 기준 연평균 성장 속도(CAGR)는 <b>{format_percent(res['best_cagr'])}</b>에 도달합니다. 
            만약 최고점에 매도하지 않고 오늘날까지 포지션을 강제로 계속 유지했다면 자산가치는 <b>{format_money(res['opt_held_ending'])}</b>이 됩니다. (최고점 대비 <b>{format_percent(res['current_drawdown'])}</b> 손실 발생 상태)
        </div>
        """, unsafe_allow_html=True)

        # 차트 출력 파트
        st.plotly_chart(plot_price_chart(res['df'], price_col, res['best_buy_date'], res['best_sell_date'], res['atl_date']), use_container_width=True)
        st.plotly_chart(plot_investment_growth(res['df'], price_col, initial_invest, res['best_buy_date']), use_container_width=True)

    with tab2:
        st.markdown("### ⚠️ 장기 동반 침체 기간 및 낙폭 위기 프로파일링")
        st.markdown("수만 퍼센트의 우상향 신화 뒤에는 고통스러운 계좌 반토막 구간들이 다수 은폐되어 있었습니다.")
        
        col_risk1, col_risk2 = st.columns(2)
        with col_risk1:
            st.metric("역사상 최대 영구자본손실 위험(MDD)", f"{res['max_drawdown']:.2f}%")
            st.metric("타임머신 투자 운용 기간 중 최대 낙폭(MDD)", f"{res['opt_period_max_drawdown']:.2f}%")
            st.metric("현재 역사적 최고점 대비 하락 수준", f"{res['current_drawdown']:.2f}%")
        with col_risk2:
            st.metric("영업일 기준 50% 이상 반토막 폭락 횟수", f"{res['crash_50']}회")
            st.metric("영업일 기준 70% 이상 초토화 하락 횟수", f"{res['crash_70']}회")
            st.metric("영업일 기준 80% 이상 원금 소멸 하락 횟수", f"{res['crash_80']}회")

        # 롤링 연간 수익률 분석 출력
        st.markdown("---")
        st.subheader("📊 역사적 단기 극한 기동성 (Rolling 1-Year Return)")
        col_roll1, col_roll2 = st.columns(2)
        with col_roll1:
            if isinstance(res['max_1y_ret'], str):
                st.metric("최상의 단일 1개년 성과", res['max_1y_ret'])
            else:
                st.metric("최상의 단일 1개년 성과 (최적의 1년)", f"+{res['max_1y_ret']:.2f}%")
        with col_roll2:
            if isinstance(res['min_1y_ret'], str):
                st.metric("최악의 단일 1개년 성과", res['min_1y_ret'])
            else:
                st.metric("최악의 단일 1개년 성과 (지옥의 1년)", f"{res['min_1y_ret']:.2f}%")

        st.plotly_chart(plot_drawdown_chart(res['df'], price_col), use_container_width=True)

    with tab3:
        # 원본 데이터 검증용 테이블 아웃풋
        st.subheader("🔍 백테스팅 데이터베이스 테이블 인스펙터")
        inspect_df = res['df'][['Open', 'High', 'Low', 'Close', 'Adj Close', 'Volume']].copy()
        inspect_df.index = inspect_df.index.strftime('%Y-%m-%d')
        st.dataframe(inspect_df, use_container_width=True)
        
        csv_data = inspect_df.to_csv()
        st.download_button(
            label="📥 정제된 역사 주가 전용 로 데이터 다운로드 (CSV)",
            data=csv_data,
            file_name=f"{ticker_input}_temporal_timeseries.csv",
            mime="text/csv"
        )


# --------------------------------------------------
# 다중 종목 성능 비교 분석 모듈 (Multi)
# --------------------------------------------------
elif mode == "다중 종목 성능 비교 (Multi)":
    if not ticker_input:
        st.warning("비교 분석을 수행할 티커 리스트를 입력하세요.")
        st.stop()
        
    tickers_list = list(dict.fromkeys([t.strip().upper() for t in ticker_input.replace("\n", ",").split(",") if t.strip()]))
    if len(tickers_list) == 0:
        st.warning("비교 분석을 수행할 유효한 티커 기호가 없습니다.")
        st.stop()
        
    st.info(f"총 {len(tickers_list)}개의 티커를 다차원 분석합니다. (네트워크 지연 속도에 따라 최대 몇 분이 소요될 수 있습니다.)")
    
    # 테이블 정렬 필터 기준 배치
    sort_criterion = st.selectbox(
        "정렬 기준 컬럼 선택",
        ["최대 수익률 배수 높은 순", "10만 달러 투자 가치 정점 높은 순", "CAGR 연평균 높은 순", "현재까지 보유 평가액 순", "최대 하락률(MDD) 낮은 순"]
    )
    
    comparative_results = []
    failed_tickers = []
    
    progress_bar = st.progress(0)
    for idx, tk in enumerate(tickers_list):
        progress_val = min(1.0, max(0.0, (idx + 1) / len(tickers_list)))
        progress_bar.progress(progress_val)
        res = analyze_single_ticker(tk, initial_invest, start_date_input, end_date_input, price_col, min_holding_years)
        
        if res is None:
            failed_tickers.append(tk)
            continue
            
        # 개별 필터 조건 만족 여부 처리
        if exclude_etfs and res["quote_type"] == "ETF":
            continue
        if exclude_low_liq and 'Volume' in res["df"].columns and res["df"]["Volume"].mean() < 5000:
            continue
        if exclude_penny and res["df"][price_col].iloc[0] < 1.0:
            continue
            
        comparative_results.append(res)
        
    progress_bar.empty()
    
    if len(comparative_results) == 0:
        st.error("조건에 부합하는 분석 데이터 로드에 성공한 종목이 없습니다.")
        if failed_tickers:
            st.error(f"실패한 티커 목록: {', '.join(failed_tickers)}")
        st.stop()
        
    # 비교 마스터 테이블 가공 및 매핑
    comparison_table_data = []
    for rank, r in enumerate(comparative_results):
        warning_msg = "정상"
        if r["ticker"] in ["MNST", "HANS", "GOOG", "GOOGL", "META", "FB", "BKNG", "PCLN", "AVGO", "BRCM"]:
            warning_msg = "티커 이전 변경 이력 존재"
            
        comparison_table_data.append({
            "티커 (Ticker)": r["ticker"],
            "기업명 (Company)": r["company_name"],
            "데이터 개시일": r["data_start"].strftime('%Y-%m-%d'),
            "최저점 일자": r["atl_date"].strftime('%Y-%m-%d'),
            "최저가 기준 ($)": round(r["atl_price"], 4),
            "최적 매매 Buy일": r["best_buy_date"].strftime('%Y-%m-%d'),
            "최적 매매 Sell일": r["best_sell_date"].strftime('%Y-%m-%d'),
            "매수 단가 ($)": round(r["best_buy_price"], 4),
            "매도 단가 ($)": round(r["best_sell_price"], 4),
            "최대 수익률 배수": r["best_return_multiple"],
            "1만 달러 가치 정점": r["best_return_multiple"] * 10000.0,
            "10만 달러 가치 정점": r["best_return_multiple"] * 100000.0,
            "100만 달러 가치 정점": r["best_return_multiple"] * 1000000.0,
            "현재까지 계속 보유 평가액 ($)": r["opt_held_ending"],
            "CAGR (%)": r["best_cagr"],
            "최대 낙폭 MDD (%)": r["max_drawdown"],
            "50% 폭락 횟수": r["crash_50"],
            "70% 폭락 횟수": r["crash_70"],
            "경고 및 참고 항목": warning_msg
        })
        
    df_comparison = pd.DataFrame(comparison_table_data)
    
    # 정렬 작동 방식 스위치
    if sort_criterion == "최대 수익률 배수 높은 순":
        df_comparison = df_comparison.sort_values(by="최대 수익률 배수", ascending=False)
    elif sort_criterion == "10만 달러 투자 가치 정점 높은 순":
        df_comparison = df_comparison.sort_values(by="10만 달러 가치 정점", ascending=False)
    elif sort_criterion == "CAGR 연평균 높은 순":
        df_comparison = df_comparison.sort_values(by="CAGR (%)", ascending=False)
    elif sort_criterion == "현재까지 보유 평가액 순":
        df_comparison = df_comparison.sort_values(by="현재까지 계속 보유 평가액 ($)", ascending=False)
    elif sort_criterion == "최대 하락률(MDD) 낮은 순":
        df_comparison = df_comparison.sort_values(by="최대 낙폭 MDD (%)", ascending=True)

    # 순위 컬럼 바인딩
    df_comparison.insert(0, "순위 (Rank)", range(1, len(df_comparison) + 1))
    
    # 테이블 표시용 출력 자료 가독성 인코딩 전용 복제물 생성
    display_df = df_comparison.copy()
    display_df["최저가 기준 ($)"] = display_df["최저가 기준 ($)"].map(format_money)
    display_df["매수 단가 ($)"] = display_df["매수 단가 ($)"].map(format_money)
    display_df["매도 단가 ($)"] = display_df["매도 단가 ($)"].map(format_money)
    display_df["최대 수익률 배수"] = display_df["최대 수익률 배수"].map(format_multiple)
    display_df["1만 달러 가치 정점"] = display_df["1만 달러 가치 정점"].map(format_money)
    display_df["10만 달러 가치 정점"] = display_df["10만 달러 가치 정점"].map(format_money)
    display_df["100만 달러 가치 정점"] = display_df["100만 달러 가치 정점"].map(format_money)
    display_df["현재까지 계속 보유 평가액 ($)"] = display_df["현재까지 계속 보유 평가액 ($)"].map(format_money)
    display_df["CAGR (%)"] = display_df["CAGR (%)"].map(format_percent)
    display_df["최대 낙폭 MDD (%)"] = display_df["최대 낙폭 MDD (%)"].map(lambda x: f"{x:.2f}%")
    
    st.subheader(f"⚔️ 다중 포지션 시간차 투자 대조표")
    st.dataframe(display_df, use_container_width=True, hide_index=True)
    
    # 계산 실패 리스트가 있는 경우 출력부 하단 경보
    if failed_tickers:
        st.warning(f"⚠️ **데이터 탐색 불가 종목 알림 ({len(failed_tickers)}건):** {', '.join(failed_tickers)} 데이터가 유실되었거나 정상적인 시계열에 바인딩하지 못해 금번 분석 세션에서 자동으로 생략되었습니다.")


# --------------------------------------------------
# 시장 스캐너 및 유망 하이 멀티배거 탐색부 (Scanner)
# --------------------------------------------------
elif mode == "역사적 마켓 스캐너 (Scanner)":
    st.subheader("🔍 1986 ~ Today 역사적 메가 멀티배거 시장 탐색기")
    st.markdown("시장에 유입된 자산 중 역사적 저점에 사서 최고점에 판매 시 가장 극단적인 가치 배수를 이룩한 초우량 역사적 탑 리스트를 추적합니다.")
    
    # 리스트 업로드 방식 인터페이스 추가 설계
    upload_file = st.file_uploader("사용자 커스텀 티커 목록 (CSV 업로드, 'Ticker' 컬럼 필수)", type=["csv"])
    
    if upload_file is not None:
        try:
            udf = pd.read_csv(upload_file)
            ticker_col = None
            for col in udf.columns:
                if col.lower() == 'ticker':
                    ticker_col = col
                    break
            if ticker_col is not None:
                scan_list = udf[ticker_col].dropna().unique().tolist()
            else:
                scan_list = udf.iloc[:, 0].dropna().unique().tolist()
                st.info(f"💡 'Ticker' 컬럼을 명시적으로 찾지 못하여 파일의 첫 번째 열({udf.columns[0]})을 분석 대상 티커 목록으로 자동 자동 사용합니다.")
            
            scan_list = list(dict.fromkeys([str(t).strip().upper() for t in scan_list if str(t).strip()]))
        except Exception as ex:
            st.error(f"파일을 읽는 도중 오류가 발생했습니다: {ex}")
            st.stop()
    else:
        st.caption("기본으로 로드된 검증된 주력 우량주 35개 목록을 기준으로 일괄 타임 스캔을 실행합니다.")
        scan_list = list(dict.fromkeys([t.strip().upper() for t in ticker_input.replace("\n", ",").split(",") if t.strip()]))

    st.markdown(f"스캔 목록에 포함된 총 **{len(scan_list)}**개 종목 분석을 준비 중...")
    
    top_n = st.slider("최대 탑 랭킹 출력 수", min_value=5, max_value=100, value=20)
    
    if st.button("🚀 역사적 멀티배거 탐색 시동 실행"):
        scan_results = []
        scan_failures = []
        
        scanner_progress = st.progress(0)
        for i, tk in enumerate(scan_list):
            progress_val = min(1.0, max(0.0, (i + 1) / len(scan_list)))
            scanner_progress.progress(progress_val)
            res = analyze_single_ticker(tk, initial_invest, start_date_input, end_date_input, price_col, min_holding_years)
            
            if res is None:
                scan_failures.append(tk)
                continue
                
            # 필터 적용
            if exclude_etfs and res["quote_type"] == "ETF":
                continue
            if exclude_low_liq and 'Volume' in res["df"].columns and res["df"]["Volume"].mean() < 5000:
                continue
            if exclude_penny and res["df"][price_col].iloc[0] < 1.0:
                continue
                
            scan_results.append(res)
            
        scanner_progress.empty()
        
        if len(scan_results) == 0:
            st.error("스캐너 분석을 정상 통과한 주식 종목이 존재하지 않습니다. 필터 기준이 너무 가혹하거나 네트워크 오류일 수 있습니다.")
            st.stop()
            
        # 데이터프레임 빌딩 및 정렬 가시화
        scan_list_mapped = []
        for r in scan_results:
            scan_list_mapped.append({
                "티커": r["ticker"],
                "기업명": r["company_name"],
                "거래 시작일": r["data_start"].strftime('%Y-%m-%d'),
                "최적 매수 타이밍": r["best_buy_date"].strftime('%Y-%m-%d'),
                "최적 매도 타이밍": r["best_sell_date"].strftime('%Y-%m-%d'),
                "최적 매수가": r["best_buy_price"],
                "최적 매도가": r["best_sell_price"],
                "역사상 최대 배수": r["best_return_multiple"],
                "1만달러 정점액": r["best_return_multiple"] * 10000.0,
                "10만달러 정점액": r["best_return_multiple"] * 100000.0,
                "100만달러 정점액": r["best_return_multiple"] * 1000000.0,
                "CAGR": r["best_cagr"],
                "역대 최대 낙폭": r["max_drawdown"],
                "현재까지 보유시 평가액": r["opt_held_ending"],
                "고점 대비 현재 낙폭": r["current_drawdown"]
            })
            
        scanner_df = pd.DataFrame(scan_list_mapped)
        scanner_df = scanner_df.sort_values(by="역사상 최대 배수", ascending=False).head(top_n)
        scanner_df.insert(0, "랭킹 (Rank)", range(1, len(scanner_df) + 1))
        
        # 포맷팅 리패키징
        formatted_scanner_df = scanner_df.copy()
        formatted_scanner_df["최적 매수가"] = formatted_scanner_df["최적 매수가"].map(format_money)
        formatted_scanner_df["최적 매도가"] = formatted_scanner_df["최적 매도가"].map(format_money)
        formatted_scanner_df["역사상 최대 배수"] = formatted_scanner_df["역사상 최대 배수"].map(format_multiple)
        formatted_scanner_df["1만달러 정점액"] = formatted_scanner_df["1만달러 정점액"].map(format_money)
        formatted_scanner_df["10만달러 정점액"] = formatted_scanner_df["10만달러 정점액"].map(format_money)
        formatted_scanner_df["100만달러 정점액"] = formatted_scanner_df["100만달러 정점액"].map(format_money)
        formatted_scanner_df["CAGR"] = formatted_scanner_df["CAGR"].map(format_percent)
        formatted_scanner_df["역대 최대 낙폭"] = formatted_scanner_df["역대 최대 낙폭"].map(lambda x: f"{x:.2f}%")
        formatted_scanner_df["현재까지 보유시 평가액"] = formatted_scanner_df["현재까지 보유시 평가액"].map(format_money)
        formatted_scanner_df["고점 대비 현재 낙폭"] = formatted_scanner_df["고점 대비 현재 낙폭"].map(lambda x: f"{x:.2f}%")

        st.subheader(f"🏆 주식 역사상 초고배율 멀티배거 스캔 Top {top_n} 리포트")
        st.dataframe(formatted_scanner_df, use_container_width=True, hide_index=True)
        
        if scan_failures:
            st.info(f"💡 **일시적 스캔 실패 제외 종목 ({len(scan_failures)}건):** {', '.join(scan_failures)}")