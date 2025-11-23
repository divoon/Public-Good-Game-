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
class TitForTat(Strategy):
    name = "TitForTat"
    def decide(self, player, game_state):
        if game_state["round"] == 0:
            return game_state["endowment"] / 2
        
        others_contributions = [p["last_contribution"] for p in game_state["players"] if p != player]
        avg_others = np.mean(others_contributions) if others_contributions else 0
        
        return min(game_state["endowment"], max(0, avg_others))
    def _calculate_trend(self):
        if len(self.memory) < 3:
            return 0
        
        recent_avg = np.mean(self.memory[-1])
        previous_avg = np.mean(self.memory[-2])
        old_avg = np.mean(self.memory[-3])
        
        if recent_avg > previous_avg > old_avg:
            return 1
        elif recent_avg < previous_avg < old_avg:
            return -1
        else:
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
    def __init__(self, num_players=30, rounds=100, endowment=10, multiplier=1.6, selection_rate=0.3, mutation_rate=0.05):
        self.N = num_players
        self.T = rounds
        self.endowment = endowment
        self.multiplier = multiplier
        self.selection_rate = selection_rate
        self.mutation_rate = mutation_rate
        
        self.available_strategies = [Cooperator(), FreeRider(), ConditionalCooperator(), RandomStrategy(), Greedy(), 
                                     TitForTat()]
        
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

        #на каждом шаге предыдущие заслуги преименьшаются, чтобы выбиралась стратегия наиболее приспособленная, а не случайно обогатевшая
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
        plt.xlabel("Round")
        plt.ylabel("Score")
        plt.title("Public Goods Game evolution and mutation")
        plt.legend()
        plt.grid(True)
        plt.show()


game = PublicGoodsGame(num_players=500, rounds=100,endowment=50, multiplier=1.6, selection_rate=0.3, mutation_rate=0.05)
game.play()
game.plot()