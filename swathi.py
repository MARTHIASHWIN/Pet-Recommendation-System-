from pyswip import Prolog
import matplotlib.pyplot as plt

# Initialize Prolog engine
prolog = Prolog()

# -------- Prolog Knowledge Base --------
kb = """
:- dynamic startup/7.

% Facts: startup(Name, TeamQuality, ProductStage, MarketSize, FundingStage, RiskLevel, Score)
startup(techspark, excellent, prototype, large, seed, medium, 4).
startup(greenbyte, good, mvp, medium, series_a, low, 5).
startup(foodhub, average, idea, small, pre_seed, high, 2).
startup(autovista, good, beta, large, series_b, low, 6).
startup(learnify, excellent, launch, large, series_a, medium, 7).
startup(minicart, average, prototype, medium, seed, high, 3).

% Rules
investable(S) :-
    startup(S, Team, Stage, Market, _, Risk, Score),
    (Team = excellent ; Team = good),
    (Stage = prototype ; Stage = mvp ; Stage = beta ; Stage = launch),
    (Market = medium ; Market = large),
    (Risk = low ; Risk = medium),
    Score >= 4.

recommend_first(S) :- investable(S), !.

not_investable(S) :- startup(S, _, _, _, _, _, _), \\+ investable(S).

% Investment plan depending on stage
investment_plan(S, Plan) :-
    startup(S, _, _, _, Stage, _, _),
    (
        Stage = pre_seed -> Plan = [research, mentor, pitch_deck];
        Stage = seed -> Plan = [product_dev, hire_team, pitch];
        Stage = series_a -> Plan = [scale_ops, marketing, hire_senior];
        Stage = series_b -> Plan = [expand, automate, global_entry];
        Plan = [follow_up]
    ).

% Remove duplicates
remove_duplicates([], []).
remove_duplicates([H|T], [H|R]) :- exclude(==(H), T, T1), remove_duplicates(T1, R).
"""

# Write and consult Prolog KB
with open("startup_kb.pl", "w") as f:
    f.write(kb)

prolog.consult("startup_kb.pl")

# ---------- User Interaction ----------
print("\nSTARTUP INVESTMENT ADVISOR\n")
user_market = input("Preferred market size? (small/medium/large): ").strip()
user_risk = input("Risk appetite? (low/medium/high): ").strip()

# Optional: Filter dynamically using assertz
# But here we let Prolog facts decide

# ---------- Recommendations ----------
print("\nRecommended Startups to Invest In:")
investables = list(prolog.query("investable(S)."))
if investables:
    for s in investables:
        print(" -", s["S"])
else:
    print("No investable startups found.")

# ---------- Recommend First Option (Cut Operation) ----------
print("\nTop Recommendation:")
top = list(prolog.query("recommend_first(S)."))
if top:
    print(" ✅", top[0]['S'])
else:
    print("No top recommendation available.")

# ---------- Unsafe / Not Investable ----------
print("\nStartups NOT recommended:")
bad = list(prolog.query("not_investable(S)."))
for b in bad:
    print(" ❌", b["S"])

# ---------- Investment Plan ----------
if top:
    name = top[0]["S"]
    plan = list(prolog.query(f"investment_plan({name}, P)."))[0]["P"]
    print(f"\nSuggested investment plan for '{name}':")
    for task in plan:
        print(" -", task)

    # ---------- Visualization ----------
    print("\nVisualizing Effort & Risk...")
    # Get score and risk level
    q = list(prolog.query(f"startup({name}, _, _, _, _, Risk, Score)."))[0]
    score = q["Score"]
    risk_level = q["Risk"]

    risk_value = {"low": 1, "medium": 2, "high": 3}[str(risk_level)]
    labels = ["Startup Score", "Risk Level"]
    sizes = [score, risk_value]

    plt.pie(sizes, labels=labels, autopct="%1.1f%%", colors=["#66b3ff", "#ff9999"], startangle=140)
    plt.title(f"Investment Analysis for '{name}'")
    plt.axis("equal")
    plt.show()
