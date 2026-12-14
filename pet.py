from pyswip import Prolog
import matplotlib.pyplot as plt

# --- Setup Prolog ---
prolog = Prolog()

# Knowledge base with new attributes
kb = """
:- dynamic home_type/1, family_size/1, avail_space/1, avail_time/1, budget/1,
           allergy_safe_req/1, pet_type_pref/1, housing_ready/1.

% pet(Name, SpaceNeed, KidFriendly, ActivityLevel, TimeMinutes, CostINR, AllergySafe, Type, Housing)
pet(dog, big, yes, high, 60, 5000, no, mammal, none).
pet(cat, medium, yes, medium, 30, 3000, no, mammal, none).
pet(rabbit, small, yes, low, 20, 1500, yes, mammal, cage).
pet(parrot, small, no, medium, 25, 2000, yes, bird, cage).
pet(goldfish, very_small, yes, low, 10, 500, yes, fish, tank).
pet(turtle, very_small, no, low, 15, 1000, yes, reptile, tank).
pet(hamster, very_small, yes, low, 15, 800, yes, mammal, cage).
pet(koi, big, yes, low, 5, 2000, yes, fish, pond).

% space rating for home type
space(apartment, small).
space(villa, big).
space(flat, medium).
space(hostel, very_small).

% care instructions
care(dog, [walk, play, groom]).
care(cat, [litter_train, groom]).
care(rabbit, [feed, clean_cage]).
care(parrot, [talk, clean_cage]).
care(goldfish, [feed, clean_tank]).
care(turtle, [clean_aquarium]).
care(hamster, [feed, clean_cage]).
care(koi, [feed, clean_pond]).

% space hierarchy
space_fits(very_small, very_small).
space_fits(small, very_small).
space_fits(small, small).
space_fits(medium, very_small).
space_fits(medium, small).
space_fits(medium, medium).
space_fits(big, very_small).
space_fits(big, small).
space_fits(big, medium).
space_fits(big, big).

% main suggestion rule
suggest_pet(Pet) :-
    home_type(H), family_size(S), space(H, SpaceAvail),
    avail_space(UserSpace), avail_time(UserTime), budget(UserBudget),
    allergy_safe_req(AllergyReq), pet_type_pref(TypePref), housing_ready(HousingReq),

    pet(Pet, SpaceNeed, KidFriendly, _, TimeNeed, Cost, AllergySafe, Type, Housing),

    space_fits(SpaceAvail, SpaceNeed),
    space_fits(UserSpace, SpaceNeed),

    (S >= 3 -> KidFriendly = yes ; true),

    UserTime >= TimeNeed,
    UserBudget >= Cost,

    (AllergyReq = yes -> AllergySafe = yes ; true),

    (TypePref = any ; TypePref = Type),

    (HousingReq = none ; HousingReq = Housing).

recommend_first(Pet) :- suggest_pet(Pet), !.

care_list(Pet, List) :- care(Pet, List).

unsafe(Pet) :-
    family_size(S), S >= 3,
    pet(Pet, _, no, _, _, _, _, _, _).
"""

with open("pets.pl", "w") as f:
    f.write(kb)
prolog.consult("pets.pl")

# --- User questions ---
print("\nWelcome to the Pet Matchmaker! Let's find your perfect pet.\n")

home = input("What type of home do you live in? (apartment/villa/flat/hostel): ").strip()
family = int(input("How many people live with you? "))
space_avail = input("How much space do you have for a pet? (very_small/small/medium/big): ").strip()
time_avail = int(input("How many minutes daily can you spend with your pet? "))
budget_inr = int(input("What's your monthly budget for pet care (INR)? "))
allergy_safe = input("Do you need an allergy-safe pet? (yes/no): ").strip()
pet_type = input("What type of pet do you prefer? (mammal/bird/fish/reptile/any): ").strip()
housing = input("Do you already have housing for your pet? (cage/tank/pond/none): ").strip()

# Assert answers into Prolog
prolog.assertz(f"home_type({home})")
prolog.assertz(f"family_size({family})")
prolog.assertz(f"avail_space({space_avail})")
prolog.assertz(f"avail_time({time_avail})")
prolog.assertz(f"budget({budget_inr})")
prolog.assertz(f"allergy_safe_req({allergy_safe})")
prolog.assertz(f"pet_type_pref({pet_type})")
prolog.assertz(f"housing_ready({housing})")

# --- Recommendation ---
rec = list(prolog.query("recommend_first(Pet)."))
if not rec:
    print("\nNo pet matches your preferences right now.")
    exit()

pet = rec[0]["Pet"]
print(f"\nRecommended pet: {pet.capitalize()}")

# Care instructions
care = list(prolog.query(f"care_list({pet}, L)."))[0]["L"]
print("\nCare instructions:")
for c in care:
    print("-", c.replace("_", " "))

# Unsafe pets check
unsafe_pets = list(prolog.query("unsafe(P)."))
if unsafe_pets:
    print("\nPets unsafe for kids in your home:")
    for up in unsafe_pets:
        print("-", up["P"].capitalize())
else:
    print("\nAll recommended pets are kid-friendly.")

# --- Visualization ---
activity_map = {"low": 1, "medium": 2, "high": 3}
pet_data = list(prolog.query(f"pet({pet}, _, _, Level, _, _, _, _, _)."))[0]
activity_level = pet_data["Level"]
care_level = len(care)

labels = ["Activity Level", "Care Effort"]
sizes = [activity_map[str(activity_level)], care_level]

plt.pie(sizes, labels=labels, autopct="%1.1f%%", colors=["#ff9999", "#66b3ff"], startangle=140)
plt.title(f"Effort Breakdown for {pet.capitalize()}")
plt.axis("equal")
plt.show()
