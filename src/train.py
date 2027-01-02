import numpy as np 
import pandas as pd
from matplotlib import pyplot as plt
from features import  add_features
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from lightgbm import LGBMRegressor
from sklearn.preprocessing import FunctionTransformer
from sklearn.metrics import root_mean_squared_error


#%load_ext autoreload
#%autoreload 2

 
housing = fetch_california_housing()
X =pd.DataFrame(housing.data,columns=housing.feature_names)
y =pd.Series(housing.target)
X_train,X_test,y_train,y_test = train_test_split(X,y,random_state=0,test_size=0.25)

best_params = {
    "learning_rate": 0.013191281792488062,
    "n_estimators": 1165,
    "num_leaves": 170,
    "min_child_samples": 6,
    "subsample": 0.9254097358902884,
    "colsample_bytree": 0.5397698239583663,
}


pipe = Pipeline([("features",FunctionTransformer(add_features)),("model",LGBMRegressor(**best_params,subsample_freq=1, random_state=0, verbose=-1))])

pipe.fit(X_train,y_train)


y_pred = pipe.predict(X_test)
rmse = root_mean_squared_error(y_test, y_pred)
print(f'テストデータのRMSE: {rmse:.4f}')

