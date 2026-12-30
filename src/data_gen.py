"""과제 원문의 규칙과 난수 호출 순서를 재현한다."""
import numpy as np
import pandas as pd


def generate():
    """연체와 신용 점수 타겟을 포함하는 10,000개 행을 생성한다."""
    n = 10000
    rng = np.random.RandomState(42)
    data = pd.DataFrame({
        'age': rng.randint(20, 70, n),
        'annual_income': rng.normal(5000, 2000, n).round(0),
        'spending_score': rng.randint(1, 100, n),
        'debt_ratio': rng.uniform(0, 1, n).round(2),
        'credit_card_count': rng.randint(1, 10, n),
        'overdue_count_6m': rng.poisson(.5, n),
    })
    data['annual_income'] = data.annual_income.clip(lower=1500)
    data['credit_score'] = (300 + data.annual_income/100*3 - data.overdue_count_6m*50
                            - data.debt_ratio*100 + rng.normal(0, 30, n)).clip(0, 1000).round(0)
    data['is_overdue'] = ((data.credit_score < data.credit_score.quantile(.15))
                          & (rng.rand(n) > .2)).astype(int)
    return data.sample(frac=1, random_state=42).reset_index(drop=True)


if __name__ == '__main__':
    generate().to_csv('finance_data.csv', index=False)
