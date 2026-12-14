
:- dynamic home_type/1, family_size/1.

% pet(Name, RequiredSpace, KidFriendly, ActivityLevel)
pet(dog, big, yes, high).
pet(cat, medium, yes, medium).
pet(rabbit, small, yes, low).
pet(parrot, small, no, medium).
pet(goldfish, very_small, yes, low).
pet(turtle, very_small, no, low).

% space(HomeType, SpaceAvailable)
space(apartment, small).
space(villa, big).
space(flat, medium).
space(hostel, very_small).

% care facts
care(dog, [walk, play, grooming]).
care(cat, [litter_training, grooming]).
care(rabbit, [clean_cage, feeding]).
care(parrot, [talking, cage_cleaning]).
care(goldfish, [clean_tank, feed]).
care(turtle, [aquarium_cleaning]).

% rule: suggest_pet/1
suggest_pet(Pet) :-
    home_type(Home),
    family_size(Size),
    space(Home, Space),
    pet(Pet, Space, KidFriendly, _),
    (Size >= 3 -> KidFriendly = yes ; true).

% list all pets suitable
list_suitable_pets(List) :-
    findall(P, suggest_pet(P), Raw),
    remove_duplicates(Raw, List).

% helper: remove_duplicates
remove_duplicates([], []).
remove_duplicates([H|T], [H|R]) :- exclude(==(H), T, T1), remove_duplicates(T1, R).

% care_report/2 returns care list for pet
care_report(Pet, List) :- care(Pet, List).

% rule: unsuitable pets for kids
not_suitable_for_kids(Pet) :- pet(Pet, _, no, _).
has_kids :- family_size(Size), Size >= 3.
bad_pet_for_kids(Pet) :- not_suitable_for_kids(Pet), has_kids.

% cut and negation: stop at first valid pet only
recommend_one(Pet) :- suggest_pet(Pet), !.

% recursive rule: print care list
print_list([]).
print_list([H|T]) :- write('- '), write(H), nl, print_list(T).
