from pyswip import Prolog
import matplotlib.pyplot as plt

kb = """
:- dynamic home_type/1, family_size/1.

pet(dog, big, yes, high).
pet(cat, medium, yes, medium).
pet(rabbit, small, yes, low).
pet(parrot, small, no, medium).
pet(goldfish, very_small, yes, low).
pet(turtle, very_small, no, low).

space(apartment, small).
space(villa, big).
space(flat, medium).
space(hostel, very_small).

care(dog, [walk, play, groom]).
care(cat, [litter_train, groom]).
care(rabbit, [feed, clean]).
care(parrot, [talk, clean_cage]).
care(goldfish, [feed, clean_tank]).
care(turtle, [clean_aquarium]).

suggest_pet(Pet) :-
    home_type(H), family_size(S),
    space(H, Space),
    pet(Pet, Space, KidFriendly, _),
    (S >= 3 -> KidFriendly = yes ; true).       

care_list(Pet, List) :- care(Pet, List).

unsafe(Pet) :-
    family_size(S), S >= 3,
    pet(Pet, _, no, _).

recommend_first(Pet) :- suggest_pet(Pet), !.

total_care_tasks([], 0).
total_care_tasks([Pet|Rest], Total) :-
    care(Pet, Tasks),
    length(Tasks, N),
    total_care_tasks(Rest, RestTotal),
    Total is N + RestTotal.

find_all_pets(Pets) :-
    findall(P, suggest_pet(P), Pets).

not_kid_friendly(Pet) :-
    pet(Pet, _, no, _).

pet_in_list(Pet, [Pet|_]).
pet_in_list(Pet, [_|Tail]) :-
    pet_in_list(Pet, Tail).

best_pet(dog) :- pet(dog, _, _, _), !.
best_pet(cat) :- pet(cat, _, _, _), !.
best_pet(Pet) :- pet(Pet, _, _, _).

big_family :- family_size(S), S > 4.

all_pets_kid_friendly :-        
    \\+ (pet(P, _, no, _)).
"""

with open("pets.pl", "w") as f:
    f.write(kb)

# Initialize Prolog
prolog = Prolog()
prolog.consult("pets.pl")

# Input
home = input("Enter your home type (apartment/villa/flat/hostel): ").strip()
size = int(input("Enter number of family members: ").strip())

# Assert dynamic predicates
prolog.assertz(f"home_type({home})")
prolog.assertz(f"family_size({size})")

# Recommend first pet
res = list(prolog.query("recommend_first(Pet)."))
if not res:
    print("No suitable pet found.")
    exit()

pet = res[0]["Pet"]
print(f"\nRecommended pet: {pet}")

# Care instructions
care = list(prolog.query(f"care_list({pet}, List)."))[0]["List"]
print("Care instructions:")
for c in care:
    print("-", c)

# Unsafe pets
unsafe = list(prolog.query("unsafe(P)."))
if unsafe:
    print("\nPets not safe for kids in your home:")
    for p in unsafe:
        print("-", p["P"])
else:
    print("\nAll recommended pets are safe for your family.")

# Find all suitable pets
all_pets_res = list(prolog.query("find_all_pets(Pets)."))
pets_list = []
if all_pets_res:
    pets_list = all_pets_res[0]["Pets"]
    print("\nAll suitable pets:", pets_list)

# Total care tasks for all suitable pets
if len(pets_list) > 0:
    pets_str = "[" + ",".join(pets_list) + "]"
    total_tasks = list(prolog.query(f"total_care_tasks({pets_str}, Total)."))[0]["Total"]
    print(f"Total care tasks for all suitable pets: {total_tasks}")

# Big family check
is_big_family = bool(list(prolog.query("big_family.")))
print("\nBig family (more than 4 members):", is_big_family)

# Check if all pets are kid friendly
all_kid_friendly = bool(list(prolog.query("all_pets_kid_friendly.")))
print("All pets are kid friendly:", all_kid_friendly)

# Best pet recommendation with priority
best_pet_res = list(prolog.query("best_pet(Pet)."))
if best_pet_res:
    print("Best pet recommendation:", best_pet_res[0]["Pet"])

# Visualization
level_map = {"low": 1, "medium": 2, "high": 3}
activity = list(prolog.query(f"pet({pet}, _, _, L)."))[0]["L"]
care_level = len(care)

sizes = [level_map[str(activity)], care_level]
labels = ["Activity Level", "Care Requirements"]

plt.pie(sizes, labels=labels, autopct="%1.1f%%", colors=["#66b3ff", "#99ff99"], startangle=140)
plt.title(f"Pet Effort Breakdown for {pet.capitalize()}")
plt.axis("equal")
plt.show()
