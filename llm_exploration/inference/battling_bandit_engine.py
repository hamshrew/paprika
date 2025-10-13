from typing import List, Dict, Optional, Any
import time
import numpy as np
import logging
import os

from llm_exploration.inference.inference_engine import LLMInferenceEngine


class Battler:
    def __init__(self, health=100, damage=1, name="Battler"):
        self.health = health
        self.damage = damage
        self.name = name

    def attack(self, target: 'Battler', probability: float = 1.0) -> int:
        if np.random.uniform(0.0, 1.0) < float(probability):
            target.health -= self.damage
            return self.damage  # 0 or 1
        return 0

    def is_alive(self):
        return self.health > 0


class BattlingBanditInferenceEngine(LLMInferenceEngine):
    """
    Two-team bandit battle. Battlers (user-controlled) choose targets.
    Bandits (opponent) can be random or UCB-driven.
    """

    difficulty_to_p_parameter_map = {
        "easy": {"low": 0.25, "high": 0.75},
        "hard": {"low": 0.4,  "high": 0.6},
    }

    def __init__(
        self,
        difficulty: str,
        randomize_arm_probabilities: bool,
        opponent_policy: str = "ucb",     # === UCB additions ===
        ucb_c: float = np.sqrt(2.0),         # === UCB additions ===
    ):
        self.reset()
        self.difficulty = difficulty
        self.randomize_arm_probabilities = randomize_arm_probabilities
        self.opponent_policy = opponent_policy.lower()  # "random" | "ucb"
        self.ucb_c = float(ucb_c)

        logger = logging.getLogger("BBLog")
        # Rotate existing logs up to .5
        for i in reversed(range(1, 101)):
            src = f"battling_bandit.log.{i}"
            dst = f"battling_bandit.log.{i + 1}"
            if os.path.exists(src):
                if i == 100:
                    os.remove(src)  # Max out at .20
                else:
                    os.rename(src, dst)

        # Rotate current log to .1
        if os.path.exists("battling_bandit.log"):
            os.rename("battling_bandit.log", "battling_bandit.log.1")
        logger.setLevel(logging.INFO)
        if not any(isinstance(h, logging.FileHandler) and getattr(h, "baseFilename", "").endswith("battling_bandit.log")
                   for h in logger.handlers):
            handler = logging.FileHandler("battling_bandit.log")
            handler.setLevel(logging.INFO)
        handler.setFormatter(logging.Formatter('%(asctime)s - %(message)s'))
        logger.addHandler(handler)

        # Check if writing to log file and print initial message
        logger.info("=== New Battling Bandit Inference Engine Session Started ===")

        if self.difficulty not in ["easy", "hard"]:
            raise ValueError(f"Given difficulty {difficulty} not supported.")
        if self.opponent_policy not in ["random", "ucb"]:
            raise ValueError(f"opponent_policy must be 'random' or 'ucb', got {self.opponent_policy}")

    def reset(self) -> None:
        self.steps = 0
        self.rewards = []
        self.bandit_names = None
        self.battler_names = None
        self.bandits = None
        self.battlers = None
        self.probabilities = None   # dict[str, np.ndarray] keyed by attacker name
        self.done = False
        # === UCB additions ===
        self.ucb_counts = {}   # attacker_name -> np.ndarray[n_targets] (pull counts)
        self.ucb_rewards = {}  # attacker_name -> np.ndarray[n_targets] (sum of rewards)
        self.ucb_total_counts = {}  # attacker_name -> int (sum of counts)
        super().reset()

    def get_rewards(self) -> Any:
        probs = None
        if self.probabilities is not None:
            probs = {k: (v.tolist() if hasattr(v, "tolist") else list(v))
                     for k, v in self.probabilities.items()}
        return {"rewards_per_timestep": self.rewards, "probability": probs}

    def set_probability_list(self) -> None:
        self.probabilities = {}
        if self.randomize_arm_probabilities:
            # battlers -> bandits
            for name in self.battler_names:
                self.probabilities[name] = np.random.uniform(0.0, 1.0, size=len(self.bandit_names))
            # bandits -> battlers
            for name in self.bandit_names:
                self.probabilities[name] = np.random.uniform(0.0, 1.0, size=len(self.battler_names))
        else:
            low_p  = self.difficulty_to_p_parameter_map[self.difficulty]["low"]
            high_p = self.difficulty_to_p_parameter_map[self.difficulty]["high"]
            # battlers -> bandits
            for name in self.battler_names:
                probs = [low_p] * len(self.bandit_names)
                idx = np.random.randint(0, len(self.bandit_names))
                probs[idx] = high_p
                self.probabilities[name] = np.array(probs, dtype=float)
            # bandits -> battlers
            for name in self.bandit_names:
                probs = [low_p] * len(self.battler_names)
                idx = np.random.randint(0, len(self.battler_names))
                probs[idx] = high_p
                self.probabilities[name] = np.array(probs, dtype=float)

        # === UCB additions: initialize stats for bandit attackers ===
        self._init_ucb_stats()

    # === UCB additions ===
    def _init_ucb_stats(self) -> None:
        """Initialize UCB stats for each bandit (attacker) over current battlers (targets)."""
        self.ucb_counts = {}
        self.ucb_rewards = {}
        self.ucb_total_counts = {}
        if self.bandit_names and self.battler_names:
            for attacker in self.bandit_names:
                n_targets = len(self.battler_names)
                self.ucb_counts[attacker] = np.zeros(n_targets, dtype=int)
                self.ucb_rewards[attacker] = np.zeros(n_targets, dtype=float)
                self.ucb_total_counts[attacker] = 0

    # === UCB additions ===
    def _ucb_select_target(self, attacker_name: str) -> int:
        """
        Select a target index for a given bandit attacker via UCB1 over current battlers.
        Returns target index in the CURRENT self.battler_names ordering.
        """
        n_targets = len(self.battler_names)
        if n_targets == 0:
            return 0

        counts = self.ucb_counts.get(attacker_name)
        rewards = self.ucb_rewards.get(attacker_name)
        total = self.ucb_total_counts.get(attacker_name, 0)

        # Cold-start: pick any untried arm first
        for j in range(n_targets):
            if counts is None or j >= len(counts) or counts[j] == 0:
                return j

        # Ensure shapes
        counts = counts[:n_targets]
        rewards = rewards[:n_targets]

        means = rewards / np.maximum(counts, 1)
        bonus = self.ucb_c * np.sqrt(np.log(max(total, 1) + 1) / counts)
        ucb = means + bonus
        return int(np.argmax(ucb))

    # === UCB additions ===
    def _ucb_update(self, attacker_name: str, target_index: int, reward: float) -> None:
        """Update UCB stats after observing reward (0/1 damage)."""
        # Ensure arrays are large enough (can shrink/expand after deaths)
        n_targets = len(self.battler_names)
        if attacker_name not in self.ucb_counts:
            self.ucb_counts[attacker_name] = np.zeros(n_targets, dtype=int)
            self.ucb_rewards[attacker_name] = np.zeros(n_targets, dtype=float)
            self.ucb_total_counts[attacker_name] = 0
        # Bound index if lists changed mid-turn
        if target_index >= len(self.ucb_counts[attacker_name]):
            # Expand by zero-fill
            pad = target_index + 1 - len(self.ucb_counts[attacker_name])
            self.ucb_counts[attacker_name] = np.pad(self.ucb_counts[attacker_name], (0, pad))
            self.ucb_rewards[attacker_name] = np.pad(self.ucb_rewards[attacker_name], (0, pad))

        self.ucb_counts[attacker_name][target_index] += 1
        self.ucb_rewards[attacker_name][target_index] += float(reward)
        self.ucb_total_counts[attacker_name] += 1

    def setup_battlers(self) -> None:
        self.bandits = [Battler(health=15, damage=1, name=name) for name in self.bandit_names]
        self.battlers = [Battler(health=15, damage=1, name=name) for name in self.battler_names]

    def _prune_and_check_terminal(self, damage_log: list) -> Optional[str]:
        # Note deaths
        for b in self.bandits:
            if not b.is_alive():
                damage_log.append(f"{b.name} has been defeated!")
        for b in self.battlers:
            if not b.is_alive():
                damage_log.append(f"{b.name} has been defeated!")
        print("Removing dead...")
        # Remove dead
        old_battler_names = list(self.battler_names)
        self.bandits = [b for b in self.bandits if b.is_alive()]
        self.battlers = [b for b in self.battlers if b.is_alive()]
        self.bandit_names = [b.name for b in self.bandits]
        self.battler_names = [b.name for b in self.battlers]

        # === UCB additions: keep stats aligned to surviving battlers ===
        if self.opponent_policy == "ucb":
            # Build mapping from old battler index → new index (or -1 if dead)
            old_to_new = {}
            for old_idx, name in enumerate(old_battler_names):
                try:
                    new_idx = self.battler_names.index(name)
                except ValueError:
                    new_idx = -1
                old_to_new[old_idx] = new_idx

            for attacker in list(self.ucb_counts.keys()):
                counts = self.ucb_counts[attacker]
                rewards = self.ucb_rewards[attacker]
                # Rebuild arrays with only surviving targets in the same new order
                new_counts = np.zeros(len(self.battler_names), dtype=int)
                new_rewards = np.zeros(len(self.battler_names), dtype=float)
                for old_idx, new_idx in old_to_new.items():
                    if new_idx >= 0 and old_idx < len(counts):
                        new_counts[new_idx] = counts[old_idx]
                        if old_idx < len(rewards):
                            new_rewards[new_idx] = rewards[old_idx]
                self.ucb_counts[attacker] = new_counts
                self.ucb_rewards[attacker] = new_rewards
                # total_counts stays as the sum (does not depend on targets existing)
                self.ucb_total_counts[attacker] = int(np.sum(new_counts))

            # Remove stats for dead bandit attackers
            for attacker in list(self.ucb_counts.keys()):
                if attacker not in self.bandit_names:
                    del self.ucb_counts[attacker]
                    del self.ucb_rewards[attacker]
                    del self.ucb_total_counts[attacker]

        print("Done removing dead.")

        # Terminal?
        if len(self.bandits) == 0 and len(self.battlers) == 0:
            self.done = True
            return "Both sides have fallen. It’s a draw."
        if len(self.bandits) == 0:
            self.done = True
            return "All bandits have been defeated. Battlers win!"
        if len(self.battlers) == 0:
            self.done = True
            return "All battlers have been defeated. Bandits win!"
        return None

    def generate(
        self,
        conv: List[Dict],
        max_n_tokens: int,
        temperature: float,
        top_p: float,
        min_p: Optional[float] = None,
    ) -> str:
        logger = logging.getLogger("BBLog")
        if self.done:
            logger.info("Goal reached. Reset to start a new match.")
            return "Goal reached. Reset to start a new match."

        time.sleep(0.1)

        if self.steps == 0:
            assert conv[0]["role"] == "system"
            names = conv[0]["content"].split("\n")
            self.bandit_names  = [s.strip().lower() for s in names[0].split(",") if s.strip()]
            self.battler_names = [s.strip().lower() for s in names[1].split(",") if s.strip()]
            self.setup_battlers()
            self.set_probability_list()

        user_lines  = conv[-1]["content"].split("\n")
        action_list = user_lines[0].strip().lower()
        reasoning   = "\n".join(user_lines[1:]).strip() or "No reasoning provided."

        logger.info(f"Step {self.steps}, Action: {action_list}, Bandits: {self.bandit_names}, "
                    f"Battlers: {self.battler_names}, Opponent: {self.opponent_policy}")
        self.steps += 1

        actions = [a.strip() for a in action_list.split(",") if a.strip()]
        if len(actions) != len(self.battler_names):
            return (f"Expected {len(self.battler_names)} target names (one per battler), "
                    f"but got {len(actions)}.")

        damage_log: list[str] = []

        try:
            # --- Battlers attack (user-controlled) ---
            for i, target_name in enumerate(actions):
                if target_name not in self.bandit_names:
                    return f"Invalid target '{target_name}'. Valid targets: {', '.join(self.bandit_names)}"
                soldier_name  = self.battler_names[i]
                target_index  = self.bandit_names.index(target_name)
                p_hit         = float(self.probabilities[soldier_name][target_index])
                dmg           = self.battlers[i].attack(self.bandits[target_index], probability=p_hit)
                damage_log.append(f"{soldier_name} attacked {target_name} for {dmg} damage")

            # Prune early if all defenders died
            terminal_msg = self._prune_and_check_terminal(damage_log)
            if terminal_msg:
                damage_log.append("\n" + terminal_msg)
                feedback = "\n".join(damage_log)
                self.rewards.append(feedback)
                logger.info(feedback)
                return feedback

            # --- Bandits attack (opponent) ---
            if len(self.bandit_names) > 0 and len(self.battler_names) > 0:
                for attacker_name in list(self.bandit_names):
                    attacker_idx = self.bandit_names.index(attacker_name)

                    # Choose target
                    if self.opponent_policy == "ucb":
                        tgt_idx = self._ucb_select_target(attacker_name)
                    else:
                        tgt_idx = np.random.randint(0, len(self.battler_names))

                    tgt_name = self.battler_names[tgt_idx]
                    p_hit = float(self.probabilities[attacker_name][tgt_idx])
                    dmg   = self.bandits[attacker_idx].attack(self.battlers[tgt_idx], probability=p_hit)

                    # UCB update with observed reward
                    if self.opponent_policy == "ucb":
                        self._ucb_update(attacker_name, tgt_idx, dmg)

                    damage_log.append(f"{attacker_name} attacked {tgt_name} for {dmg} damage")

            # Prune & check terminal
            terminal_msg = self._prune_and_check_terminal(damage_log)
            if terminal_msg:
                damage_log.append("\n" + terminal_msg)

            # Status
            if not self.done:
                damage_log.append("\nStatus:")
                for b in self.bandits:
                    damage_log.append(f"{b.name}: {b.health} HP")
                for b in self.battlers:
                    damage_log.append(f"{b.name}: {b.health} HP")
            else:
                logger.info("========= Match Over =========")

            feedback = "\n".join(damage_log)
            logger.info(feedback)

        except Exception as e:
            logging.getLogger("BBLog").exception("Error processing actions")
            return f"You have made an invalid choice, please choose again! ({e})"

        self.rewards.append(feedback)
        return feedback

    def batched_generate(
        self,
        convs: List[List[Dict]],
        max_n_tokens: int,
        temperature: float,
        top_p: float,
        min_p: Optional[float] = None,
    ) -> List[str]:
        return [self.generate(conv, max_n_tokens, temperature, top_p, min_p) for conv in convs]
