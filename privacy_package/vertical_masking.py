"""
데이터 활용권 담보 — 컬럼(변수) 단위 정보 거래 실험
-------------------------------------------------------
1) 하나의 데이터셋을 [정보이용자(대출자) 보유 컬럼] / [정보제공자(차입자) 컬럼]으로 수직 분할
2) 정보제공자 컬럼을 여러 기법 x 강도(약/중/강)로 마스킹
3) 공개 블록 조합 x 마스킹에 따른 정보이용자 이윤 변화율 분석
예측모델: MLP(신경망)로 통일

가정
- 두 기관은 같은 고객을 공유하며, 블랙박스(제3자)가 고객 ID로 결합한다(수직 연합학습 상황).
- 정보제공자는 모든 고객에 대해 '마스킹된' 컬럼만 공개한다 → 학습/평가 모두 마스킹본 사용.
- 정보이용자의 활용권 = 텔레마케팅 대상 선정. 가입 1건 수익 R, 전화 1통 비용 C.
  예측 가입확률 p > C/R 인 고객에게만 전화(기대이익 > 0 규칙).
"""
import itertools, sys, time
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.metrics import average_precision_score, roc_auc_score

DATA = pd.read_csv('privacy_package/bank-direct-marketing-campaigns.csv')
SEEDS = list(range(3))
R, C = 50.0, 5.0 #성공시 수익과 비용 함수

# ---------------- 1. 수직 분할 ----------------
USER_COLS = ['emp.var.rate', 'cons.price.idx', 'cons.conf.idx', 'euribor3m', 'nr.employed']  # 정보이용자: 거시/시장 정보
BLOCKS = {  # 정보제공자: 거래 대상 블록
    '개인정보': ['age', 'job', 'marital', 'education'],
    '신용정보': ['default', 'housing', 'loan'],
    '캠페인':   ['contact', 'month', 'day_of_week', 'campaign', 'pdays', 'previous', 'poutcome'],
}
QI = ['age', 'job', 'marital', 'education']  # 준식별자(k-익명성 계산용)

JOB_MAP = {  # 일반화 위계: 12 → 4 → 2
    'admin.': ('사무', '화이트'), 'management': ('관리', '화이트'), 'entrepreneur': ('관리', '화이트'),
    'self-employed': ('관리', '화이트'), 'technician': ('기술', '블루'), 'blue-collar': ('기술', '블루'),
    'services': ('서비스', '블루'), 'housemaid': ('서비스', '블루'), 'retired': ('비경제', '기타'),
    'student': ('비경제', '기타'), 'unemployed': ('비경제', '기타'), 'unknown': ('unknown', 'unknown')}
EDU_MAP = {
    'basic.4y': ('기초', '비대졸'), 'basic.6y': ('기초', '비대졸'), 'basic.9y': ('기초', '비대졸'),
    'high.school': ('고졸', '비대졸'), 'professional.course': ('전문', '대졸'),
    'university.degree': ('대졸', '대졸'), 'illiterate': ('기초', '비대졸'), 'unknown': ('unknown', 'unknown')}

LEVELS = {0: '없음', 1: '약', 2: '중', 3: '강'}

# ---------------- 2. 마스킹 기법 ----------------
def m_generalize(D, lv, rng):
    """일반화: 수치 구간화, 범주 위계 상향. 강 = 준식별 범주 삭제 수준"""
    D = D.copy()
    if 'age' in D:       D['age'] = (D['age'] // {1: 5, 2: 10, 3: 20}[lv]) * {1: 5, 2: 10, 3: 20}[lv] #5세/10세/20세 단위로 구간화
    if 'job' in D:       D['job'] = D['job'].map(lambda j: JOB_MAP[j][0] if lv == 1 else JOB_MAP[j][1] if lv == 2 else '*') #3개 순위로 map
    if 'education' in D: D['education'] = D['education'].map(lambda e: EDU_MAP[e][0] if lv == 1 else EDU_MAP[e][1] if lv == 2 else '*')
    if 'marital' in D and lv == 3: D['marital'] = '*' #3개 순위로 map
    if 'campaign' in D:  D['campaign'] = np.minimum(D['campaign'], {1: 10, 2: 5, 3: 2}[lv]) #상한 정함
    if 'previous' in D:  D['previous'] = np.minimum(D['previous'], {1: 3, 2: 1, 3: 0}[lv]) #상한 정함
    if 'pdays' in D:
        if lv == 1: D['pdays'] = np.where(D['pdays'] == 999, 999, (D['pdays'] // 5) * 5)
        if lv >= 2: D['pdays'] = (D['pdays'] != 999).astype(int) if lv == 2 else 0
    if 'month' in D and lv >= 2: #월/분기/무구분 
        q = {'mar': 'Q1', 'apr': 'Q2', 'may': 'Q2', 'jun': 'Q2', 'jul': 'Q3', 'aug': 'Q3', 'sep': 'Q3',
             'oct': 'Q4', 'nov': 'Q4', 'dec': 'Q4'}
        D['month'] = D['month'].map(q) if lv == 2 else '*'
    if 'day_of_week' in D and lv >= 2: D['day_of_week'] = '*'
    for c in ['default', 'housing', 'loan', 'contact', 'poutcome']:   # 이진/소범주: 강에서만 삭제
        if c in D and lv == 3: D[c] = '*'
    return D

def m_noise(D, lv, rng):
    """교란(DP 유사): 범주 = 무작위응답(확률 p로 균등 재추출), 수치 = Laplace(scale = b*std)"""
    D = D.copy(); p = {1: .1, 2: .3, 3: .6}[lv]; b = {1: .25, 2: .75, 3: 2.0}[lv]
    for c in D:
        if D[c].dtype == object or str(D[c].dtype) in ('str', 'string', 'category'):
            m = rng.random(len(D)) < p
            D.loc[m, c] = rng.choice(D[c].unique(), m.sum())
        else:
            D[c] = D[c] + rng.laplace(0, b * D[c].std(), len(D))
    return D

def m_suppress(D, lv, rng):
    """셀 억제: 확률 q로 값 결측 처리(범주 '*', 수치 NaN→중앙값 대체 + 결측 플래그 없음)"""
    D = D.copy(); q = {1: .2, 2: .5, 3: .8}[lv]
    for c in D:
        m = rng.random(len(D)) < q
        if D[c].dtype == object or str(D[c].dtype) in ('str', 'string', 'category'):
            D[c] = D[c].astype(object); D.loc[m, c] = '*'
        else:
            D[c] = D[c].astype(float); D.loc[m, c] = D[c].median()
    return D

METHODS = {'일반화': m_generalize, '교란(DP형)': m_noise, '셀억제': m_suppress}

# ---------------- 프라이버시/왜곡 지표 ----------------
def k_anonymity(D):
    q = [c for c in QI if c in D]
    return int(D.groupby(q).size().min()) if q else np.nan

def preservation(D0, D1):
    """원본 보존율: 마스킹 후에도 원래 값과 동일한 셀 비율(수치는 원값 대비 |차이|<1e-9)"""
    same = []
    for c in D0:
        a, b = D0[c].values, D1[c].values
        if D0[c].dtype == object or str(D0[c].dtype) in ('str', 'string'):
            same.append(np.mean(a.astype(str) == b.astype(str)))
        else:
            same.append(np.mean(np.abs(a.astype(float) - b.astype(float)) < 1e-9))
    return float(np.mean(same))

# ---------------- 3. NN 학습 + 이윤 ----------------
def run_nn(Xtr, ytr, Xte, yte, seed):
    cat = [c for c in Xtr if not pd.api.types.is_numeric_dtype(Xtr[c])]
    num = [c for c in Xtr if c not in cat]
    pre = ColumnTransformer([('n', StandardScaler(), num),
                             ('c', OneHotEncoder(handle_unknown='ignore', min_frequency=20), cat)])
    A = pre.fit_transform(Xtr); B = pre.transform(Xte)
    nn = MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-3, batch_size=256, learning_rate_init=1e-3,
                       max_iter=60, early_stopping=True, n_iter_no_change=6, random_state=seed)
    nn.fit(A, ytr); p = nn.predict_proba(B)[:, 1]
    call = p > C / R
    profit = (R * yte[call] - C).sum() / len(yte) * 1000   # 고객 1,000명당 이윤
    top = p >= np.quantile(p, 0.8)                         # 예산 고정: 상위 20%에게만 전화
    profit_top20 = (R * yte[top] - C).sum() / len(yte) * 1000
    return dict(auc=roc_auc_score(yte, p), prauc=average_precision_score(yte, p),
                profit=profit, profit_top20=profit_top20, call_rate=call.mean())

def main():
    df = DATA
    y = (df['y'] == 'yes').astype(int).values
    X = df.drop(columns='y')
    for c in X:
        if not pd.api.types.is_numeric_dtype(X[c]): X[c] = X[c].astype(object)

    combos = [list(s) for r in range(1, len(BLOCKS) + 1) for s in itertools.combinations(BLOCKS, r)]
    rows, t0 = [], time.time()
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        idx_tr, idx_te = train_test_split(np.arange(len(X)), test_size=.3, random_state=seed, stratify=y)
        ytr, yte = y[idx_tr], y[idx_te]
        # 기준선: 정보이용자 컬럼만
        base = run_nn(X.iloc[idx_tr][USER_COLS], ytr, X.iloc[idx_te][USER_COLS], yte, seed)
        call_all = (R * yte - C).sum() / len(yte) * 1000
        oracle = (R - C) * yte.sum() / len(yte) * 1000
        rows.append(dict(seed=seed, blocks='(없음)', method='-', level=0, **base, k=np.nan, preserve=np.nan,
                         base_profit=base['profit'], base_top20=base['profit_top20'], base_prauc=base['prauc'],
                         call_all=call_all, oracle=oracle))
        for blocks in combos:
            pcols = sum((BLOCKS[b] for b in blocks), [])
            D0 = X[pcols]
            settings = [('원본', None, 0)] + [(m, f, lv) for m, f in METHODS.items() for lv in (1, 2, 3)]
            for mname, f, lv in settings:
                D1 = D0 if f is None else f(D0, lv, rng)
                Xall = pd.concat([X[USER_COLS], D1], axis=1)
                r = run_nn(Xall.iloc[idx_tr], ytr, Xall.iloc[idx_te], yte, seed)
                rows.append(dict(seed=seed, blocks='+'.join(blocks), method=mname, level=lv, **r,
                                 k=k_anonymity(D1), preserve=preservation(D0, D1),
                                 base_profit=base['profit'], base_top20=base['profit_top20'], base_prauc=base['prauc'],
                                 call_all=call_all, oracle=oracle))
            print(f"seed {seed} | {'+'.join(blocks):<18} done  ({time.time()-t0:.0f}s)", flush=True)
    res = pd.DataFrame(rows)
    res['dProfit'] = res['profit'] - res['base_profit']
    res['profit_change_rate'] = res['dProfit'] / res['base_profit']
    res['top20_change_rate'] = (res['profit_top20'] - res['base_top20']) / res['base_top20']
    res['dPRAUC'] = res['prauc'] - res['base_prauc']
    res.to_csv("result.csv", index=False, encoding='utf-8-sig')
    print('saved', "result.csv")
    return res

if __name__ == '__main__':
    main()
