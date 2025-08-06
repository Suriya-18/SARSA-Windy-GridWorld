import numpy as np
import matplotlib.pyplot as plt
import random

ROWS, COLS = 7, 10
START, GOAL = (3, 0), (3, 7)
WIND = [0, 0, 0, 1, 1, 1, 2, 2, 1, 0]
ACTIONS = [(-1, 0), (1, 0), (0, 1), (0, -1)]
EPSILON, ALPHA, GAMMA = 0.1, 0.5, 1.0

def step(state, action):
    r, c = state
    dr, dc = ACTIONS[action]
    nr, nc = min(max(r + dr - WIND[c], 0), ROWS - 1), min(max(c + dc, 0), COLS - 1)
    return (nr, nc)

def epsilon_greedy(Q, state):
    return np.random.choice(len(ACTIONS)) if np.random.rand() < EPSILON else np.argmax(Q[state])

def sarsa():
    Q = {(r, c): np.zeros(len(ACTIONS)) for r in range(ROWS) for c in range(COLS)}
    data, t = [], 0
    while t < 8000:
        s, a, steps = START, epsilon_greedy(Q, START), 0
        while s != GOAL:
            ns, na = step(s, a), epsilon_greedy(Q, step(s, a))
            Q[s][a] += ALPHA * (-1 + GAMMA * Q[ns][na] - Q[s][a])
            s, a, steps, t = ns, na, steps + 1, t + 1
        data.append((t, steps))
    return data
data = sarsa()
t, l = zip(*data)
avg_len, opt = np.mean(l), 15

plt.plot(t, l)
plt.xlabel('Time steps')
plt.ylabel('Episode length')
plt.title('SARSA on Windy Gridworld')
plt.grid(True)
plt.show()

plt.figure(figsize=(10, 6))
plt.plot(t, l, label='Actual', alpha=0.7)
plt.axhline(opt, color='red', ls='--', label='Optimal (15 steps)')
plt.axhline(avg_len, color='green', ls='--', label=f'Avg ≈ {avg_len:.0f}')
plt.text(t[-1]*0.6, opt + 0.5, 'Optimal Path', color='red')
plt.text(t[-1]*0.4, avg_len + 0.5, 'Average with ε-greedy', color='green')
plt.xlabel('Time steps')
plt.ylabel('Episode length')
plt.title('SARSA on Windy Gridworld: Optimal vs Actual')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
