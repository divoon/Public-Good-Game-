import random
import matplotlib.pyplot as plt
import numpy as np

# Параметры игры
N = 20              # количество игроков
T = 50              # количество раундов
endowment = 10      # капитал каждого игрока в начале раунда
multiplier = 1.6    # коэффициент общественного возврата

strategies = ["Cooperator", "FreeRider", "Conditional", "Random"]

players = []
for i in range(N):
    strategy = random.choice(strategies)
    players.append({
        "strategy": strategy,
        "score": 0,
        "last_contribution": 0
    })

history = {s: [] for s in strategies}

for t in range(T):
    contributions = []
    for p in players:
        if p["strategy"] == "Cooperator":
            c = endowment
        elif p["strategy"] == "FreeRider":
            c = 0
        elif p["strategy"] == "Conditional":
            avg_prev = np.mean([x["last_contribution"] for x in players]) if t > 0 else endowment / 2
            c = avg_prev
        elif p["strategy"] == "Random":
            c = random.uniform(0, endowment)
        else:
            c = 0
        p["last_contribution"] = c
        contributions.append(c)
    
    total_contribution = sum(contributions)
    public_return = multiplier * total_contribution
    individual_share = public_return / N
    
    for p, c in zip(players, contributions):
        payoff = (endowment - c) + individual_share
        p["score"] = p["score"] + payoff

    for s in strategies:
        avg_score = np.mean([p["score"] for p in players if p["strategy"] == s])
        history[s].append(avg_score)

plt.figure(figsize=(10, 6))
for s in strategies:
    plt.plot(history[s], label=s)
plt.xlabel("Raund")
plt.ylabel("Score")
plt.title("Public Goods Game Simulation")
plt.legend()
plt.grid(True)
plt.show()