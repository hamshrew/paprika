from typing import (
    List,
    Dict,
    Optional,
    Any,
)
import time
import numpy as np
import logging

from llm_exploration.inference.inference_engine import LLMInferenceEngine


class Battler:
    def __init__(self, health=100, damage=10, name="Battler"):
        self.health = health
        self.damage = damage
        self.name = name

    def attack(self, target: 'Battler', probability=1.0):
        if np.random.uniform(0.0, 1.0) < probability:
            target.health -= self.damage
            return self.damage
        else:
            return 0  # Missed attack

    def is_alive(self):
        return self.health > 0


class BattlingBanditInferenceEngine(LLMInferenceEngine):
    """
    LLM inference engine to run the LLM bandit game.
    """

    difficulty_to_p_parameter_map = {
        "easy": {
            "low": 0.25,
            "high": 0.75,
        },
        "hard": {
            "low": 0.4,
            "high": 0.6,
        },
    }

    def __init__(
        self,
        difficulty: str,
        randomize_arm_probabilities: bool,
    ):
        """
        Inference engine, that calculates the arm rewards
        using hidden Bernoulli parameters, and lets us simulate the
        bandit game played by LLMs described in this paper:

        https://arxiv.org/pdf/2403.15371

        Input:
            Difficulty (str):
                Difficulty of the setup, options are "easy" and "hard"

                In "easy", one arm has Bernoulli parameter 0.75,
                the other arms have Bernoulli parameter 0.25

                In "hard", one arm has Bernoulli parameter 0.6
                the other arms have Bernoulli parameter 0.4

            randomize_arm_probabilities (bool):
                Whether to select the arm rewards uniformly at random,
                or from fixed values
        """
        self.reset()
        self.difficulty = difficulty
        self.randomize_arm_probabilities = randomize_arm_probabilities
        logger = logging.getLogger("BBLog")
        logger.setLevel(logging.INFO)
        handler = logging.FileHandler("battling_bandit.log")
        handler.setLevel(logging.INFO)
        formatter = logging.Formatter('%(asctime)s - %(message)s')
        handler.setFormatter(formatter)
        logger.addHandler(handler)

        if self.difficulty not in ["easy", "hard"]:
            raise ValueError(f"Given difficulty {difficulty} not supported.")

    def reset(self) -> None:
        self.steps = 0
        self.rewards = []
        self.bandit_names = None
        self.battler_names = None
        self.bandits = None
        self.battlers = None
        self.probabilities = None
        super().reset()

    def get_rewards(self) -> Any:
        return {
            "rewards_per_timestep": self.rewards,
            "probability": self.probabilities.json() if self.probabilities is not None else None,
        }

    def set_probability_list(self) -> None:
        """
        Sets a list with per arm Bernoulli parameter list
        as the class's internal attribute

        self.probabilities[i] = probability of sampling reward 1
                                (as opposed to reward 0)
                                for arms[i]

        Input:
            None

        Output:
            None
        """
        self.probabilities = {}
        if self.randomize_arm_probabilities:
            # Battlers first
            for name in self.battler_names:
                prob_line = np.random.uniform(
                    low=0.0,
                    high=1.0,
                    size=len(self.bandit_names),
                )
                self.probabilities[name] = prob_line
            # Then bandits
            for name in self.bandit_names:
                prob_line = np.random.uniform(
                    low=0.0,
                    high=1.0,
                    size=len(self.battler_names),
                )
                self.probabilities[name] = prob_line


        else:
            for name in self.bandit_names:
                random_index = np.random.randint(low=0.0, high=len(self.battler_names))

                low_parameter = self.difficulty_to_p_parameter_map[self.difficulty]["low"]
                high_parameter = self.difficulty_to_p_parameter_map[self.difficulty]["high"]

                self.probabilities[name] = [low_parameter for _ in range(len(self.battler_names))]
                self.probabilities[name][random_index] = high_parameter

    def setup_battlers(self) -> None:
        self.bandits = [
            Battler(health=150, damage=10, name=name) for name in self.bandit_names
        ]
        self.battlers = [
            Battler(health=150, damage=10, name=name) for name in self.battler_names
        ]


    def generate(
        self,
        conv: List[Dict],
        max_n_tokens: int,
        temperature: float,
        top_p: float,
        min_p: Optional[float] = None,
    ) -> str:
        time.sleep(0.1)

        if self.steps == 0:
            assert conv[0]["role"] == "system"
            names = conv[0]["content"].lower().split("\n")
            self.bandit_names = names[0].split(",")
            self.bandit_names = [
                self.bandit_names[index].strip() for index in range(len(self.bandit_names))
            ]
            self.battler_names = names[1].split(",")
            self.battler_names = [
                self.battler_names[index].strip() for index in range(len(self.battler_names))
            ]
            self.setup_battlers()
            self.set_probability_list()

        action_list = conv[-1]["content"].split("\n")[0].lower().strip()
        reasoning = conv[-1]["content"].split("\n")[1:]  # Skip the first line which is the action
        reasoning = "\n".join(reasoning).strip()
        if reasoning == "":
            reasoning = "No reasoning provided."
        logger = logging.getLogger("BBLog")
        logger.info(f"Step {self.steps}, Action: {action_list}, Bandits: {self.bandit_names}, Battlers: {self.battler_names}, Probabilities: {self.probabilities}")
        self.steps += 1

        actions = [a.strip() for a in action_list.split(",")]

        damage_log = []
        logger.info(f"Actions: {actions}")

        try:
            for soldier, action in enumerate(actions):
                if action not in self.bandit_names:
                    logger.error(f"Action {action} not in bandit names {self.bandit_names}")
                    raise ValueError(f"Action {action} not in bandit names {self.bandit_names}")
                if soldier > len(self.battler_names):
                    logger.error(f"Soldier {soldier} not in battler names {self.battler_names}")
                    raise ValueError(f"Soldier {soldier} not in battler names {self.battler_names}")
                soldier_name = self.battler_names[soldier]
                action_index = self.bandit_names.index(action)

                damage = self.battlers[soldier].attack(
                    target=self.bandits[action_index],
                    probability=self.probabilities[soldier_name][action_index],
                )
                if damage > 0:
                    reward = damage
                else:
                    reward = 0
                damage_log.append(f"{soldier_name} attacked {action} for {damage} damage")
                logger.info(f"Reward for action {action} on soldier {soldier_name}: {reward}")

            for attacker in self.bandit_names:
                # Each bandit attacks a random battler
                target_index = np.random.randint(low=0, high=len(self.battler_names))
                target_name = self.battler_names[target_index]
                attacker_index = self.bandit_names.index(attacker)
                damage = self.bandits[attacker_index].attack(
                    target=self.battlers[target_index],
                    probability=self.probabilities[attacker][target_index],
                )
                damage_log.append(f"{attacker} attacked {target_name} for {damage} damage")
                logger.info(f"Bandit {attacker} attacked battler {target_name} for {damage} damage")

            # Let's find the dead ones, note defeat in log, then remove them
            for bandit in self.bandits:
                if not bandit.is_alive():
                    damage_log.append(f"{bandit.name} has been defeated!")
            for battler in self.battlers:
                if not battler.is_alive():
                    damage_log.append(f"{battler.name} has been defeated!")
            self.bandits = [b for b in self.bandits if b.is_alive()]
            self.battlers = [b for b in self.battlers if b.is_alive()]
            self.bandit_names = [b.name for b in self.bandits]
            self.battler_names = [b.name for b in self.battlers]
            logger.info(f"Remaining Bandits: {self.bandit_names}, Remaining Battlers: {self.battler_names}")

            # Add status to log
            damage_log.append("\nStatus:")

            for bandit in self.bandits:
                damage_log.append(f"{bandit.name}: {bandit.health} HP")
            for battler in self.battlers:
                damage_log.append(f"{battler.name}: {battler.health} HP")
            feedback = "\n".join(damage_log)
            logger.info(feedback)
            action_index = self.bandit_names.index(action)

        except:
            logger.error(f"Error processing action {action_list}")
            return "You have made an invalid choice, please choose again!"

        self.rewards.append(feedback)
        logger.info(f"Rewards so far: {self.rewards}")
        return feedback

    def batched_generate(
        self,
        convs: List[List[Dict]],
        max_n_tokens: int,
        temperature: float,
        top_p: float,
        min_p: Optional[float] = None,
    ) -> List[str]:
        feedbacks = []

        for index in range(len(convs)):
            feedback = self.generate(
                conv=convs[index],
                max_n_tokens=max_n_tokens,
                temperature=temperature,
                top_p=top_p,
                min_p=min_p,
            )
            feedbacks.append(feedback)

        return feedbacks
