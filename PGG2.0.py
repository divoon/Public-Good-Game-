import random
import numpy as np
import matplotlib.pyplot as plt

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

class Greedy(Strategy):
    name = "Greedy"
    def decide(self, plater, game_state):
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


class PublicGoodsGame:
    def __init__(self, num_players=20, rounds=50, endowment=10, multiplier=1.6, strategies=None):
        self.N = num_players
        self.T = rounds
        self.endowment = endowment
        self.multiplier = multiplier
        self.strategies = strategies or [Cooperator(), FreeRider(), ConditionalCooperator(), RandomStrategy(),Greedy()]
        
        self.players = [
            {
                "strategy": random.choice(self.strategies),
                "score": 0.0,
                "last_contribution": 0.0
            }
            for _ in range(self.N)
        ]
        
        self.history = {s.name: [] for s in self.strategies}

    def play(self):
        for t in range(self.T):
            contributions = []
            for p in self.players:
                game_state = {
                    "round": t,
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
                p["score"] += payoff

            for s in self.strategies:
                avg_score = np.mean([p["score"] for p in self.players if p["strategy"].name == s.name])
                self.history[s.name].append(avg_score)

    def plot(self):
        plt.figure(figsize=(10, 6))
        for s in self.strategies:
            plt.plot(self.history[s.name], label=s.name)
        plt.xlabel("round")
        plt.ylabel("Score")
        plt.title("Public Goods Game Simulation")
        plt.legend()
        plt.grid(True)
        plt.show()



game = PublicGoodsGame(num_players=30, rounds=60)
game.play()
game.plot()