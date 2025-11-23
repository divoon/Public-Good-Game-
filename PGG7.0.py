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

class DeepSeek(Strategy):
    name = "DeepSeek"
    
    def decide(self, player, game_state):
        current_round = game_state["round"]
        endowment = game_state["endowment"]
        
        if current_round == 0:
            return endowment / 2
        
        others_contributions = [p["last_contribution"] for p in game_state["players"] if p != player]
        avg_others_contribution = np.mean(others_contributions) if others_contributions else 0
        
        base_contribution = min(avg_others_contribution, endowment)
        
        total_rounds = game_state.get("total_rounds", 50)
        rounds_left = total_rounds - current_round
        
        if rounds_left < total_rounds * 0.1:
            reduction_factor = rounds_left / (total_rounds * 0.1)
            base_contribution *= reduction_factor
        
        noise = random.uniform(-0.5, 0.5)
        final_contribution = max(0, min(endowment, base_contribution + noise))
        
        return final_contribution
    
class Perplexity(Strategy):
    name = "Perplexity"
    
    def decide(self, player, game_state):
        if game_state["round"] == 0:
            return game_state["endowment"] / 2
        avg_prev = np.mean([p["last_contribution"] for p in game_state["players"]])
        contribution = avg_prev * 0.8
        return max(0, min(game_state["endowment"], contribution))
    
class ChatGPT(Strategy):
    name = "ChatGPT"

    def decide(self, player, game_state):
        endowment = game_state["endowment"]

        if game_state["round"] == 0:
            player.setdefault("prev_payoff", 0)
            player.setdefault("current_contribution", endowment / 2)
            return player["current_contribution"]

        avg_group = np.mean([p["last_contribution"] for p in game_state["players"]])

        prev_score = player.get("last_score", 0)
        trend = avg_group - player["last_contribution"]

        new_contribution = player["last_contribution"] + 0.3 * trend

        new_contribution = max(0, min(endowment, new_contribution))

        player["current_contribution"] = new_contribution

        return new_contribution

class YandexGPT(Strategy):
    name = "YandexGPT"
    
    def __init__(self):
        self.recent_contributions = [] 
        self.win_streak = 0
        self.punish_mode = 0 

    def decide(self, player, game_state):
        round_num = game_state["round"]
        endowment = game_state["endowment"]
        
        if round_num < 5:
            contribution = endowment / 2
            self.recent_contributions.append(contribution)
            return contribution

        prev_contributions = [p["last_contribution"] for p in game_state["players"]]
        avg_prev = np.mean(prev_contributions)
        
        self.recent_contributions.append(avg_prev)
        if len(self.recent_contributions) > 5:
            self.recent_contributions.pop(0)
        
        long_term_avg = np.mean(self.recent_contributions)
        
        if self.punish_mode > 0:
            self.punish_mode -= 1
            return 0 
        
        threshold_high = 0.6 * endowment
        threshold_low = 0.4 * endowment
        
        if long_term_avg >= threshold_high:
            contribution = endowment * 0.9
        elif long_term_avg < threshold_low:
            contribution = endowment * 0.1
        else:
            contribution = long_term_avg * 0.9
        
        contribution = max(0, min(endowment, contribution))
        
        return contribution

class GoogleAI(Strategy):
    name = "GoogleAI"
    def decide(self, player, game_state):
        if game_state["round"] == 0:
            return game_state["endowment"] / 2

        other_players_contributions = [
            p["last_contribution"] 
            for p in game_state["players"] 
        ]
        
        if not other_players_contributions:
            avg_prev = game_state["endowment"] / 2
        else:
            avg_prev = np.mean(other_players_contributions)
        
        contribution = avg_prev
        return min(game_state["endowment"], max(0, contribution))


class PublicGoodsGame:
    def __init__(self, num_players=30, rounds=100, endowment=10, multiplier=1.6, selection_rate=0.3, mutation_rate=0.05):
        self.N = num_players
        self.T = rounds
        self.endowment = endowment
        self.multiplier = multiplier
        self.selection_rate = selection_rate
        self.mutation_rate = mutation_rate
        
        self.available_strategies = [DeepSeek(),Perplexity(),ChatGPT(),YandexGPT(),GoogleAI(),
                                     FreeRider(), ConditionalCooperator(),RandomStrategy(), 
                                     Greedy(), TitForTat()]
        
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


num_simulations = 40
all_histories = []

for i in range(num_simulations):
    game = PublicGoodsGame(num_players=500, rounds=100,endowment=50, multiplier=1.6, selection_rate=0.3, mutation_rate=0.05)
    game.play()
    all_histories.append(game.history)

average_history = {}
strategy_names = list(all_histories[0].keys())

for strategy_name in strategy_names:
    strategy_scores = []
    
    for round_idx in range(len(all_histories[0][strategy_name])):
        round_scores = [hist[strategy_name][round_idx] for hist in all_histories]
        strategy_scores.append(np.mean(round_scores))
    
    average_history[strategy_name] = strategy_scores


plt.figure(figsize=(10, 6))
for strategy_name, scores in average_history.items():
    plt.plot(scores, label=strategy_name)
plt.xlabel("round")
plt.ylabel("Score")
plt.title(f"Public Goods Game Simulation - Average of {num_simulations} runs")
plt.legend()
plt.grid(True)
plt.show()

final_scores = {}
for strategy_name in strategy_names:
    final_scores[strategy_name] = average_history[strategy_name][-1]

sorted_strategies = sorted(final_scores.items(), key=lambda x: x[1], reverse=True)

for rank, (strategy_name, score) in enumerate(sorted_strategies, 1):
    print(f"{rank}. {strategy_name}: {score:.2f}")