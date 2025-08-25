from sklearn.linear_model import *
from sklearn.preprocessing import PolynomialFeatures
from sklearn.tree import DecisionTreeRegressor
from preprocessing import prep
import pandas as pd
import numpy as np


def lin_reg(ticker, start, end):
    # prepare training and test data with features
    train, test = prep(ticker, start, end)
    x_train = train[['rsi','ewm','rol_vol']]
    y_train = train['target']

    # initialize and fit linear regression model
    lr = LinearRegression()
    lr.fit(x_train, y_train)

    # prepare test set for evaluation
    x_test = test[['rsi','ewm','rol_vol']]
    y_test = test['target']
    preds = lr.predict(x_test)

    # combine train and test sets for easier last row extraction

    full_df = pd.concat([train, test], ignore_index=True)
    last_row = full_df.iloc[[-1]] 

    # predict tomorrow's predicted price
    x_predict = last_row[['rsi', 'ewm', 'rol_vol']]
    pred = lr.predict(x_predict)[0]

    print(f"Tomorrow's predicted close price using linear regression for {ticker} is: ${pred:.2f}")

    return lr, pred


def poly_reg(ticker, start, end, degree=2):
    # prepare training data
    train, test = prep(ticker, start, end)
    x_train = train[['rsi','ewm','rol_vol']]
    y_train = train['target']

    # expand features into polynomial terms
    poly = PolynomialFeatures(degree=degree, include_bias=False)
    x_train_poly = poly.fit_transform(x_train)

    # fit polynomial regression
    lr = LinearRegression()
    lr.fit(x_train_poly, y_train)

    # get latest data row for prediction
    full_df = pd.concat([train, test], ignore_index=True)
    last_row = full_df.iloc[[-1]]
    x_predict = last_row[['rsi','ewm','rol_vol']]
    x_predict_poly = poly.transform(x_predict)

    # predict tomorrow's price
    pred = lr.predict(x_predict_poly)[0]

    print(f"Tomorrow's predicted close price using polynomial regression (degree={degree}) for {ticker} is: ${pred:.2f}")

    return lr, pred

def tree_reg(ticker, start, end, max_depth=None, random_state=42):

    #prepare training data
    train, test = prep(ticker, start, end)
    x_train = train[['rsi','ewm','rol_vol']]
    y_train = train['target']

    # initialize and train decision tree model  
    model = DecisionTreeRegressor(max_depth=max_depth, random_state=random_state)
    model.fit(x_train, y_train)

    # get last row from combined data set 
    full_df = pd.concat([train, test], ignore_index=True)
    last_row = full_df.iloc[[-1]]
    x_predict = last_row[['rsi','ewm','rol_vol']]

    #predict tomorrow's close price
    pred = model.predict(x_predict)[0]

    print(f"Tomorrow's predicted close price using decision tree regression for {ticker} is: ${pred:.2f}")

    return model, pred