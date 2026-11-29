import numpy as np  

def objective(Q_hat, Q, P, C):
    """
    Q_hat: 예측 구매자 수 (의사결정 변수)
    Q: 실제 구매자 수
    P: 시장가격
    C: 단위 비용
    """

    revenue = P * min(Q, Q_hat)
    cost = C * Q_hat

    profit = revenue - cost

    return profit

def find_optimal_Q(Q, P, C):

    Q_candidates = np.arange(0, Q * 2 + 1)

    profits = [
        objective(q_hat, Q, P, C)
        for q_hat in Q_candidates
    ]

    optimal_Q = Q_candidates[np.argmax(profits)]
    max_profit = max(profits)

    return optimal_Q, max_profit