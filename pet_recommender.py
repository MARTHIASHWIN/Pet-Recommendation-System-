import numpy as np
import random
import time
from flask import Flask, render_template, request, url_for, redirect

# --- [FLASK SETUP & GLOBALS] ---
app = Flask(__name__)

# Q-Learning Globals
agent_trained = False
# The five possible actions (pets)
pets = ["dog_labrador", "dog_pug", "cat_siamese", "parrot_macaw", "goldfish"]
# 3 (Budget) * 2 (Family) * 2 (Allergy) * 3 (Time) = 36 states
n_states = 3 * 2 * 2 * 3 
agent = None 


# ----------------------------------------------------------------------
## 🧠 Q-LEARNING CORE
# ----------------------------------------------------------------------

# --- [STATE MAPPING FUNCTIONS] ---
def get_state(budget, family, allergy, time_avail_weekly):
    """Maps raw user input to a discrete state tuple (B, F, A, T)."""
    # Budget (B): 0 (<2k), 1 (<4k), 2 (≥4k)
    budget_lvl = 0 if budget < 2000 else (1 if budget < 4000 else 2) 
    # Family (F): 0 (<4 members), 1 (≥4 members)
    family_lvl = 0 if family < 4 else 1                                 
    # Allergy (A): 0 (No), 1 (Yes)
    allergy_lvl = 1 if str(allergy).lower() == "yes" else 0             
    # Time (T): 0 (<5h/w), 1 (<10h/w), 2 (≥10h/w)
    time_lvl = 0 if time_avail_weekly < 5 else (1 if time_avail_weekly < 10 else 2) 
    return (budget_lvl, family_lvl, allergy_lvl, time_lvl)

def state_to_index(state_tuple):
    """Maps tuple-state (B, F, A, T) -> single index (0-35) for Q-table."""
    b, f, a, t = state_tuple
    # Calculation: (b * 2*2*3) + (f * 2*3) + (a * 3) + t
    return int((b * 12) + (f * 6) + (a * 3) + t)

def index_to_state(idx):
    """Maps index -> tuple-state (B, F, A, T)."""
    t = idx % 3
    idx //= 3
    a = idx % 2
    idx //= 2
    f = idx % 2
    idx //= 2
    b = idx
    return (b, f, a, t)

# --- [REWARD FUNCTION] ---
def reward_for(pet, state_idx):
    """Determines reward based on pet needs vs. user state constraints."""
    state = index_to_state(state_idx)
    budget_lvl, family_lvl, allergy_lvl, time_lvl = state
    
    # Pet requirements (0=low, 1=med, 2=high). Note: Values are relative to the state levels.
    # Time requirement is set lower for Macaw/Goldfish because they fit into low-time slot 0.
    constraints = {
        "dog_labrador": {"budget": 2, "family": 0, "allergy": 0, "time": 2}, # High Budget/Time
        "dog_pug":      {"budget": 1, "family": 0, "allergy": 0, "time": 1}, # Medium Budget/Time
        "cat_siamese":  {"budget": 1, "family": 0, "allergy": 0, "time": 1}, # Medium Budget/Time
        "parrot_macaw": {"budget": 1, "family": 1, "allergy": 1, "time": 0}, # Flexible Time, High Allergy Potential
        "goldfish":     {"budget": 0, "family": 1, "allergy": 1, "time": 0}  # Low Budget/Time
    }
    
    c = constraints.get(pet, {})
    reward = 10 # Base reward for suitability

    # Check for core mismatches (penalties)
    
    # Budget check: User's budget level (budget_lvl) must meet or exceed pet's required budget level (c["budget"])
    if budget_lvl < c["budget"]:
        reward -= 10 # Major penalty
        
    # Time check: User's time level (time_lvl) must meet or exceed pet's required time level (c["time"])
    if time_lvl < c["time"]:
        reward -= 10 # Major penalty

    # Family check: Large dog is slightly better if family size is 4+ (family_lvl=1)
    if pet == "dog_labrador" and family_lvl == 1:
        reward += 2 # Bonus for better fit
    
    # Allergy check: If user has allergies (allergy_lvl=1) and pet is high allergen (dogs/cats)
    if allergy_lvl == 1 and pet in ["dog_labrador", "dog_pug", "cat_siamese"]:
        reward -= 5 # Penalty for higher risk
        
    # Reward for perfect fit
    if reward == 10:
        reward += 5
        
    return reward

# --- [AGENT CLASS] ---
class QLearningAgent:
    def __init__(self, n_states, actions, alpha=0.5, gamma=0.9, epsilon=0.1):
        self.n_states = n_states
        self.actions = actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.q_table = np.zeros((n_states, len(actions)))
    
    def choose_action_index(self, state_idx):
        # Epsilon-greedy exploration
        if random.random() < self.epsilon:
            return random.randrange(len(self.actions))
        # Exploitation (choose best known action)
        return int(np.argmax(self.q_table[state_idx]))
    
    def choose_action(self, state_idx):
        # Fallback in case state_idx is out of bounds (should not happen if mapped correctly)
        if state_idx >= self.n_states or state_idx < 0:
            return random.choice(self.actions)
        return self.actions[self.choose_action_index(state_idx)]
    
    def update(self, state_idx, action_idx, reward, next_state_idx):
        # Q-Learning Update Rule
        best_next = np.max(self.q_table[next_state_idx])
        old_value = self.q_table[state_idx, action_idx]
        self.q_table[state_idx, action_idx] += self.alpha * (reward + self.gamma * best_next - old_value)
    
    def reset_q_table(self):
        self.q_table = np.zeros_like(self.q_table)
    
    def get_q_table(self):
        return self.q_table.copy()

# --- [TRAINING ROUTINE] ---
def train_agent(agent, episodes=1000, max_steps_per_episode=10):
    for ep in range(episodes):
        # Initialize start state randomly within bounds (0-35)
        # B: 0, 1, 2; F: 0, 1; A: 0, 1; T: 0, 1, 2
        b = random.choice([0, 1, 2])
        f = random.choice([0, 1])
        a = random.choice([0, 1])
        t = random.choice([0, 1, 2])
        current_state_tuple = (b, f, a, t)
        state_idx = state_to_index(current_state_tuple)
        
        for step in range(max_steps_per_episode):
            # 1. Choose Action (Pet)
            a_idx = agent.choose_action_index(state_idx)
            pet = pets[a_idx]
            
            # 2. Get Reward
            r = reward_for(pet, state_idx)
            
            # 3. Simulate Next State (Small random perturbation in budget/time, family/allergy usually stable)
            next_b = min(2, max(0, current_state_tuple[0] + random.choice([-1, 0, 1])))
            next_t = min(2, max(0, current_state_tuple[3] + random.choice([-1, 0, 1])))
            next_state_tuple = (next_b, current_state_tuple[1], current_state_tuple[2], next_t)
            next_state_idx = state_to_index(next_state_tuple)
            
            # 4. Update Q-Table
            agent.update(state_idx, a_idx, r, next_state_idx)
            
            # 5. Move to Next State
            state_idx = next_state_idx
            current_state_tuple = next_state_tuple
            
            # Stop episode if an optimal choice (high reward) is made
            if r >= 15 and step > 0:
                break
    return agent

def get_weekly_time(time_per_day):
    """Converts hours per day input into hours per week."""
    # Assuming the user meant hours/day, convert to hours/week.
    # The minimum input is 1, max is 24.
    return time_per_day * 7


def recommend_qlearning(budget, family, allergy, time_per_day):
    """Helper function to get Q-Learning recommendation."""
    global agent
    time_weekly = get_weekly_time(time_per_day)

    if agent is None or not agent_trained:
        # Simple fallback policy if not trained
        if time_weekly >= 70 and budget >= 4000: return "dog_labrador"
        if time_weekly >= 35 and budget >= 2000: return "dog_pug"
        return "goldfish"
        
    s_tuple = get_state(budget, family, allergy, time_weekly)
    s_idx = state_to_index(s_tuple)
    return agent.choose_action(s_idx)

# ----------------------------------------------------------------------
## 💻 FLASK Q-LEARNING ROUTES
# ----------------------------------------------------------------------

@app.route("/")
def index():
    """Sets the main homepage to the Q-Learning Recommendation Form."""
    # This renders the main dashboard HTML where the form resides
    return redirect(url_for('qlearn_route'))

@app.route("/qlearn", methods=["GET", "POST"])
def qlearn_route():
    """Endpoint for user to get a pet recommendation from the trained agent."""
    global agent_trained

    # Default values for form
    context = {
        "budget": 3000,
        "family": 2,
        "allergy": "no",
        "time": 10,
        "qpet": None,
        "error": None,
        "agent_trained": agent_trained
    }
    
    if request.method == "POST":
        try:
            # Inputs from the Q-Learning Recommendation section in the HTML
            context["budget"] = int(request.form.get("budget", 3000))
            context["family"] = int(request.form.get("family", 2))
            context["allergy"] = request.form.get("allergy", "no")
            context["time"] = float(request.form.get("time", 10)) # hours per day
            
            # Get recommendation
            pet = recommend_qlearning(
                context["budget"], 
                context["family"], 
                context["allergy"], 
                context["time"]
            )
            context["qpet"] = pet
            
        except ValueError:
            context["error"] = "Invalid input for Budget/Time/Family. Please enter valid numbers."
        except Exception as e:
             context["error"] = f"An error occurred: {str(e)}. Please check inputs."

    return render_template("form.html", **context)


@app.route("/q_learning_simulate", methods=["GET", "POST"])
def q_learning_simulate():
    """Handles the training and displays the Q-Table/Policy results."""
    global agent_trained
    global agent
    
    if request.method == "POST":
        # --- TRAIN LOGIC ---
        try:
            episodes = int(request.form.get("episodes", 1000))
            if episodes <= 0: episodes = 1000
        except ValueError:
            episodes = 1000

        # Seed handling for reproducibility
        seed_val = request.form.get("seed", None)
        if seed_val:
            try:
                seed_int = int(seed_val)
                random.seed(seed_int)
                np.random.seed(seed_int)
            except:
                pass

        if agent is None:
            agent = QLearningAgent(n_states, pets, alpha=0.5, gamma=0.9, epsilon=0.1)
        else:
            agent.reset_q_table()
            
        start_time = time.time()
        train_agent(agent, episodes=episodes, max_steps_per_episode=10)
        duration = time.time() - start_time

        # Prepare results
        q_table = agent.get_q_table()
        policy = {}
        for s_idx in range(n_states):
            s_tuple = index_to_state(s_idx)
            best_action = pets[int(np.argmax(q_table[s_idx]))]
            policy[str(s_tuple)] = best_action

        avg_q = float(np.mean(q_table))
        max_q = float(np.max(q_table))
        comparison = {
            "avg_q": f"{avg_q:.3f}",
            "max_q": f"{max_q:.3f}",
            "episodes": episodes,
            "duration_s": f"{duration:.2f}s"
        }

        agent_trained = True

        return render_template(
            "q_learning_results.html",
            q_table=q_table.tolist(),
            q_table_pets=pets,
            policy=policy,
            comparison=comparison
        )

    else:
        # --- GET LOGIC ---
        # If agent is not trained, display a placeholder/error message
        if not agent_trained:
            # Redirect to the form if the user tries to view results without training first
            return redirect(url_for('qlearn_route'))

        # If agent is trained, display current results
        q_table = agent.get_q_table()
        policy = {}
        for s_idx in range(n_states):
            s_tuple = index_to_state(s_idx)
            best_action = pets[int(np.argmax(q_table[s_idx]))]
            policy[str(s_tuple)] = best_action

        avg_q = float(np.mean(q_table))
        max_q = float(np.max(q_table))
        comparison = {
            "avg_q": f"{avg_q:.3f}",
            "max_q": f"{max_q:.3f}",
            "episodes": "Previous Training",
            "duration_s": "N/A"
        }
        
        return render_template(
            "q_learning_results.html",
            q_table=q_table.tolist(),
            q_table_pets=pets,
            policy=policy,
            comparison=comparison
        )