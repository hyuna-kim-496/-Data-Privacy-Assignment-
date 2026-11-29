#data랑 processed data를 불러오는 코드


import os 
import pandas as pd
from importlib import resources
from importlib import resources
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import make_pipeline

data = pd.read_csv('privacy_package/bank-direct-marketing-campaigns.csv')

#종속변수 전처리
data['y'] = data['y'].map({'yes': 1, 'no': 0})

#독립변수 전처리
x = data.drop(columns="y")

cat_cols = x.select_dtypes(include="object").columns
num_cols = x.select_dtypes(exclude="object").columns

preprocess = ColumnTransformer([
    ("num", StandardScaler(), num_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
])

x_processed = preprocess.fit_transform(x)

# 컬럼명 추출
feature_names = preprocess.get_feature_names_out()

# DataFrame 변환
data_processed = pd.DataFrame(
    x_processed.toarray() if hasattr(x_processed, "toarray") else x_processed,
    columns=feature_names,
    index=data.index
)

# 종속변수 추가
data_processed['y'] = data['y']

# 결과 확인
data_processed.head()
data_processed.columns #62개 독립변수 + 1개 종속변수 = 63개 컬럼

