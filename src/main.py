"""합성 금융 데이터의 신용 회귀와 연체 분류."""
import json
import joblib
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LogisticRegression, Ridge
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score, f1_score,
                             mean_absolute_error, precision_score, r2_score, recall_score,
                             roc_auc_score, root_mean_squared_error)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def preprocessing():
    """Train에서 수치형과 범주형 처리를 각각 학습한다."""
    return ColumnTransformer([
        ('num', make_pipeline(SimpleImputer(strategy='median'), StandardScaler()),
         make_column_selector(dtype_include=np.number)),
        ('cat', make_pipeline(SimpleImputer(strategy='most_frequent'), OneHotEncoder(handle_unknown='ignore')),
         make_column_selector(dtype_exclude=np.number)),
    ])


def rule(row):
    """연체 기록, 부채, 소득, 카드 수를 이용한 다섯 규칙이다."""
    if row.overdue_count_6m >= 3:
        return 1
    if row.overdue_count_6m >= 2 and row.debt_ratio > .5:
        return 1
    if row.overdue_count_6m >= 1 and row.annual_income < 2700:
        return 1
    if row.annual_income < 2200 and row.debt_ratio > .7:
        return 1
    if row.credit_card_count >= 7 and row.debt_ratio >= .9 and row.overdue_count_6m >= 1:
        return 1
    return 0


def measures(y, pred):
    """연체(1)의 분류 지표를 계산한다."""
    return dict(accuracy=accuracy_score(y, pred), precision=precision_score(y, pred, zero_division=0),
                recall=recall_score(y, pred, zero_division=0), f1=f1_score(y, pred, zero_division=0))


def main():
    """규칙, 로지스틱, 랜덤 포레스트, Ridge 및 Lasso를 비교한다."""
    df = pd.read_csv('finance_data.csv')
    x, y = df.drop(columns=['credit_score', 'is_overdue']), df.is_overdue
    train, test = train_test_split(df.index, test_size=.2, random_state=42, stratify=y)
    x_train, x_test, y_train, y_test = x.loc[train], x.loc[test], y.loc[train], y.loc[test]
    search = GridSearchCV(
        make_pipeline(preprocessing(), RandomForestClassifier(n_estimators=70, random_state=42,
                                                               class_weight='balanced')),
        {'randomforestclassifier__max_depth': [5, 10, None],
         'randomforestclassifier__min_samples_leaf': [3, 12]}, scoring='f1',
        cv=StratifiedKFold(5, shuffle=True, random_state=42))
    rule_prediction = x_test.apply(rule, axis=1)
    results = {'rule': dict(measures(y_test, rule_prediction), auc=roc_auc_score(y_test, rule_prediction)),
               'regression': {}}
    out = Path('outputs')
    out.mkdir(exist_ok=True)
    figure, axis = plt.subplots()
    for name, model in [('logistic', make_pipeline(preprocessing(), LogisticRegression(class_weight='balanced'))),
                        ('forest', search)]:
        model.fit(x_train, y_train)
        pred, probs = model.predict(x_test), model.predict_proba(x_test)[:, 1]
        results[name] = dict(measures(y_test, pred), auc=roc_auc_score(y_test, probs))
        RocCurveDisplay.from_predictions(y_test, probs, name=name, ax=axis)
        if name == 'forest':
            results[name]['best_params'] = search.best_params_
            cm = ConfusionMatrixDisplay.from_predictions(y_test, pred)
            cm.figure_.savefig(out/'confusion.png')
            plt.close(cm.figure_)
            decisions = np.select([probs < .35, probs >= .65], ['approve', 'reject'], default='review')
            results['example_policy_counts'] = pd.Series(decisions).value_counts().to_dict()
            fitted = search.best_estimator_
            joblib.dump(fitted, out/'credit_forest.joblib')
            fig, ax = plt.subplots()
            importance = pd.Series(fitted[-1].feature_importances_, index=fitted[0].get_feature_names_out())
            importance.sort_values().plot.barh(ax=ax)
            fig.tight_layout()
            fig.savefig(out/'importance.png')
            plt.close(fig)
    figure.savefig(out/'roc.png')
    plt.close(figure)
    alphas = [.01, .1, 1, 10, 100]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for cls, ax in zip((Ridge, Lasso), axes):
        coefficients = []
        for alpha in alphas:
            model = make_pipeline(preprocessing(), cls(alpha=alpha)).fit(x_train, df.credit_score.loc[train])
            prediction, truth = model.predict(x_test).clip(0, 1000), df.credit_score.loc[test]
            results['regression'][f'{cls.__name__}:{alpha}'] = dict(
                rmse=root_mean_squared_error(truth, prediction), mae=mean_absolute_error(truth, prediction),
                r2=r2_score(truth, prediction))
            coefficients.append(model[-1].coef_)
        for feature, values in zip(model[0].get_feature_names_out(), np.array(coefficients).T):
            ax.semilogx(alphas, values, label=feature.split('__')[-1])
        ax.set(title=cls.__name__, xlabel='Alpha', ylabel='Coefficient')
    axes[1].legend(fontsize='small')
    fig.tight_layout()
    fig.savefig(out/'coefficients.png')
    (out/'results.json').write_text(json.dumps(results, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
