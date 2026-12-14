
:- dynamic home_type/1, family_size/1, location/1.

% Pet facts: pet(Name, SpaceNeed, GoodWithKids, ActiveLevel)
pet(dog, big, yes, high).
pet(cat, medium, yes, medium).
pet(rabbit, small, yes, low).
pet(parrot, small, no, medium).
pet(goldfish, very_small, yes, low).
pet(turtle, very_small, no, low).

% Mapping home type to space level
space(apartment, small).
space(villa, big).
space(flat, medium).
space(hostel, very_small).

% Pet recommendation rule
suggest_pet(Pet) :-
    home_type(H), family_size(F), location(L),
    space(H, S),
    pet(Pet, S, KidFriendly, _),
    (F >= 3 -> KidFriendly = yes ; true), !.

% Care instructions for pets
pet_care(dog, ["Daily walk", "Needs play", "Obedience training"]).
pet_care(cat, ["Litter box", "Independent", "Likes quiet"]).
pet_care(rabbit, ["Cage cleaning", "Carrot diet", "Gentle handling"]).
pet_care(parrot, ["Talk time", "Clean cage", "Colorful feathers"]).
pet_care(goldfish, ["Clean water", "Daily feed", "Peaceful"]).
pet_care(turtle, ["Aquarium", "Slow-moving", "Low maintenance"]).

% Count number of items in list
count_items([], 0).
count_items([_|T], Count) :- count_items(T, C), Count is C + 1.
