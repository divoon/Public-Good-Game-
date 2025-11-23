import numpy as np
import matplotlib.pyplot as plt
import random

class Strategy:
    name = "BaseStrategy"
    def decide(self, player, game_state):
        raise NotImplementedError

class Cooperator(Strategy):
    name = "Cooperator"
    def decide(self, player, game_state):
        return game_state["endowment"]

class FreeRider(Strategy):
    name = "FreeRider"
    def decide(self, player, game_state):
        return 0  

class TitForTat(Strategy):
    name = "TitForTat"
    def decide(self, player, game_state):
        if game_state["round"] == 0:
            return game_state["endowment"] / 2
        
        others_contributions = [p["last_contribution"] for p in game_state["players"] if p != player]
        avg_others = np.mean(others_contributions) if others_contributions else 0
        return min(game_state["endowment"], max(0, avg_others))

class Greedy(Strategy):
    name = "Greedy"
    def decide(self, player, game_state):
        return 2

class ConditionalCooperator(Strategy):
    name = "Conditional"
    def decide(self, player, game_state):
        if game_state["round"] == 0:
            return game_state["endowment"] / 2
        avg_prev = np.mean([p["last_contribution"] for p in game_state["players"]])
        return min(game_state["endowment"], max(0, avg_prev))

class RandomStrategy(Strategy):
    name = "Random"
    def decide(self, player, game_state):
        return random.uniform(0, game_state["endowment"])

class LinearModelStrategy(Strategy):
    name = "ML_Agent"
    def __init__(self, learning_rate=0.01):
        self.learning_rate = learning_rate
        self.weights = np.random.randn(4) * 0.1
        self.last_features = np.zeros(4)
        self.last_contribution = 0
        self.last_payoff = 0

    def predict(self, features):
        return float(np.dot(self.weights, features))

    def update(self, reward):
        """Онлайн-обновление модели (SGD)"""
        y_pred = np.dot(self.weights, self.last_features)
        error = reward - y_pred
        self.weights += self.learning_rate * error * self.last_features

    def decide(self, player, game_state):
        endowment = game_state["endowment"]
        round_idx = game_state["round"]

        avg_contrib = np.mean([p["last_contribution"] for p in game_state["players"]])
        avg_score = np.mean([p["score"] for p in game_state["players"]])

        if round_idx == 0:
            contrib = endowment * 0.5
        else:
            # признаки: bias, свой вклад, средний вклад, средний счёт
            features = np.array([
                1.0,
                self.last_contribution / endowment,
                avg_contrib / endowment,
                avg_score / endowment
            ])
            self.last_features = features

            # модель предсказывает "оптимальную долю вклада"
            pred = np.clip(self.predict(features), 0, 1)
            contrib = pred * endowment

        self.last_contribution = contrib
        return contrib

class PublicGoodsGame:
    def __init__(self, num_players=30, rounds=100, endowment=10, multiplier=1.6, selection_rate=0.3, mutation_rate=0.05):
        self.N = num_players
        self.T = rounds
        self.endowment = endowment
        self.multiplier = multiplier
        self.selection_rate = selection_rate
        self.mutation_rate = mutation_rate

        self.available_strategies = [
            FreeRider(), ConditionalCooperator(),
            RandomStrategy(), Greedy(), TitForTat(), LinearModelStrategy()
        ]

        self.players = [
            {
                "strategy": random.choice(self.available_strategies),
                "score": 0.0,
                "last_contribution": 0.0
            }
            for _ in range(self.N)
        ]
        self.history = {s.name: [] for s in self.available_strategies}

    def play_round(self, round_idx):
        contributions = []
        for p in self.players:
            game_state = {
                "round": round_idx,
                "endowment": self.endowment,
                "players": self.players
            }
            c = p["strategy"].decide(p, game_state)
            c = max(0, min(self.endowment, c))
            p["last_contribution"] = c
            contributions.append(c)

        total = sum(contributions)
        shared = self.multiplier * total / self.N

        for p, c in zip(self.players, contributions):
            payoff = (self.endowment - c) + shared
            if isinstance(p["strategy"], LinearModelStrategy):
                p["strategy"].update(payoff / self.endowment)
            p["score"] += payoff

    def evolve(self):
        sorted_players = sorted(self.players, key=lambda p: p["score"], reverse=True)
        num_selected = int(self.selection_rate * self.N)
        top_players = sorted_players[:num_selected]
        bottom_players = sorted_players[-num_selected:]

        for loser in bottom_players:
            parent = random.choice(top_players)
            new_strategy = parent["strategy"]

            if random.random() < self.mutation_rate:
                new_strategy = random.choice(self.available_strategies)

            loser["strategy"] = new_strategy
            loser["score"] = 0
            loser["last_contribution"] = 0

        # уменьшаем прошлые очки
        for p in self.players:
            p["score"] *= 0.9

    def record_history(self):
        for s in self.available_strategies:
            avg_score = np.mean([p["score"] for p in self.players if p["strategy"].name == s.name])
            self.history[s.name].append(avg_score)

    def play(self):
        for t in range(self.T):
            self.play_round(t)
            self.evolve()
            self.record_history()

    def plot(self):
        plt.figure(figsize=(10, 6))
        for s in self.available_strategies:
            plt.plot(self.history[s.name], label=s.name)
        plt.xlabel("Раунд")
        plt.ylabel("Средний счёт")
        plt.title("Public Goods Game (включая ML стратегию)")
        plt.legend()
        plt.grid(True)
        plt.show()

game = PublicGoodsGame(num_players=500, rounds=100,endowment=50, multiplier=1.6, selection_rate=0.3, mutation_rate=0.05)
game.play()
game.plot()