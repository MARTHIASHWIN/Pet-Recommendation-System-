import os
import random
import time
import numpy as np
from flask import Flask, request, render_template, url_for, redirect

# -------------------------
# CONFIG
# -------------------------
app = Flask(__name__, template_folder="templates")

DATA_DIR = "data"
os.makedirs(DATA_DIR, exist_ok=True)

PETS = ["dog_labrador", "dog_pug", "cat_siamese", "parrot_macaw", "goldfish"]

N_BUDGET = 3
N_FAMILY = 2
N_ALLERGY = 2
N_TIME = 3
N_STATES = N_BUDGET * N_FAMILY * N_ALLERGY * N_TIME

Q_TABLE_PATH = os.path.join(DATA_DIR, "q_table.npy")


def get_state(budget, family, allergy, time_avail):
    b = 0 if budget < 2000 else (1 if budget < 4000 else 2)
    f = 0 if family < 4 else 1
    a = 1 if str(allergy).lower() == "yes" else 0
    t = 0 if time_avail < 5 else (1 if time_avail < 10 else 2)
    return (b, f, a, t)

def state_to_index(state_tuple):
    b, f, a, t = state_tuple
    return (b * 12) + (f * 6) + (a * 3) + t

def index_to_state(idx):
    t = idx % 3
    idx //= 3
    a = idx % 2
    idx //= 2
    f = idx % 2
    idx //= 2
    b = idx
    return (b, f, a, t)

def time_daily_to_weekly(hours):
    try:
        return float(hours) * 7
    except:
        return 7

def reward_for(pet, state_idx):
    b, f, a, t = index_to_state(state_idx)

    constraints = {
        "dog_labrador": {"budget": 2, "family": 0, "allergy": 0, "time": 2},
        "dog_pug": {"budget": 1, "family": 0, "allergy": 0, "time": 1},
        "cat_siamese": {"budget": 1, "family": 0, "allergy": 0, "time": 1},
        "parrot_macaw": {"budget": 1, "family": 1, "allergy": 1, "time": 0},
        "goldfish": {"budget": 0, "family": 1, "allergy": 1, "time": 0}
    }

    c = constraints[pet]
    reward = 10
    if b < c["budget"]:
        reward -= 10
    if t < c["time"]:
        reward -= 10
    if a == 1 and pet in ["dog_labrador", "dog_pug", "cat_siamese"]:
        reward -= 5
    if reward == 10:
        reward += 5
    return reward

class QLearningAgent:
    def __init__(self, alpha=0.5, gamma=0.9, epsilon=0.1):
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.actions = PETS
        self.q_table = np.zeros((N_STATES, len(PETS)))

    def choose_action_index(self, state_idx):
        if random.random() < self.epsilon:
            return random.randrange(len(PETS))
        return int(np.argmax(self.q_table[state_idx]))

    def choose_action(self, state_idx):
        return PETS[self.choose_action_index(state_idx)]

    def update(self, s, a, r, s2):
        best_next = np.max(self.q_table[s2])
        self.q_table[s][a] += self.alpha * (r + self.gamma * best_next - self.q_table[s][a])

    def reset(self):
        self.q_table[:] = 0

    def policy(self):
        return {str(index_to_state(i)): PETS[np.argmax(self.q_table[i])] for i in range(N_STATES)}

    def save(self):
        np.save(Q_TABLE_PATH, self.q_table)

    def load(self):
        if os.path.exists(Q_TABLE_PATH):
            self.q_table = np.load(Q_TABLE_PATH)
            return True
        return False

agent = QLearningAgent()
agent.load()

def train_agent(episodes=1000):
    global agent

    start = time.time()
    for ep in range(episodes):
        b = random.choice([0, 1, 2])
        f = random.choice([0, 1])
        a = random.choice([0, 1])
        t = random.choice([0, 1, 2])
        s = state_to_index((b, f, a, t))
        for step in range(10):
            a_idx = agent.choose_action_index(s)
            pet = PETS[a_idx]
            r = reward_for(pet, s)
            next_b = min(2, max(0, b + random.choice([-1, 0, 1])))
            next_t = min(2, max(0, t + random.choice([-1, 0, 1])))
            s2 = state_to_index((next_b, f, a, next_t))
            agent.update(s, a_idx, r, s2)

            s = s2

    duration = time.time() - start
    agent.save()

    return {
        "episodes": episodes,
        "duration_s": round(duration, 2),
        "avg_q": float(np.mean(agent.q_table)),
        "max_q": float(np.max(agent.q_table)),
    }
@app.route("/")
def index():
    return redirect(url_for("qlearn_route"))

@app.route("/qlearn", methods=["GET", "POST"])
def qlearn_route():
    context = {}

    if request.method == "POST":
        try:
            budget = int(request.form["budget"])
            family = int(request.form["family"])
            allergy = request.form["allergy"]
            time_avail = float(request.form["time"])
            weekly = time_daily_to_weekly(time_avail)
            s_idx = state_to_index(get_state(budget, family, allergy, weekly))
            if np.all(agent.q_table == 0):
                if weekly >= 70 and budget >= 4000:
                    qpet = "dog_labrador"
                elif weekly >= 35 and budget >= 2000:
                    qpet = "dog_pug"
                else:
                    qpet = "goldfish"
            else:
                qpet = agent.choose_action(s_idx)

            context = {
                "budget": budget,
                "family": family,
                "allergy": allergy,
                "time": time_avail,
                "qpet": qpet
            }
        except Exception:
            context["error"] = "Invalid input."
    return render_template("qlearn.html", **context)

@app.route("/q_learning_simulate", methods=["GET", "POST"])
def q_learning_simulate():
    if request.method == "POST":
        try:
            episodes = int(request.form.get("episodes", 1000))
            seed = request.form.get("seed")

            if seed:
                random.seed(int(seed))
                np.random.seed(int(seed))
            agent.reset()
            stats = train_agent(episodes)
            policy = agent.policy()
            q_table = agent.q_table.tolist()

            return render_template(
                "q_learning_results.html",
                comparison=stats,
                policy=policy,
                q_table=q_table,
                q_table_pets=PETS
            )
        except Exception as e:
            return f"Error: {e}", 500
    return render_template("q_learning_form.html")


# -------------------------
# START APP
# -------------------------

if __name__ == "__main__":
    app.run(debug=True)
