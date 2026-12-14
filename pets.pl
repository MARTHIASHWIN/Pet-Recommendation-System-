% pets.pl
:- dynamic home_type/1, family_size/1, time_available/1,
           budget/1, allergy_safe/1, pet_pref/1, housing_ready/1.

% ----------------------------
% Pet list and base facts
% ----------------------------
pet_list([
    dog_labrador, dog_german_shepherd, dog_pug, dog_beagle, dog_dalmatian, dog_bulldog,
    cat_siamese, cat_persian, cat_mainecoon, cat_bengal, cat_british_shorthair,
    parrot_macaw, parrot_budgie, parrot_cockatiel, parrot_african_grey,
    rabbit_angora, rabbit_dutch, rabbit_lop,
    goldfish, koi, guppy, betta,
    turtle_redslider, turtle_box, snake_python, snake_corn, iguana,
    hamster_syrian, hamster_dwarf, guinea_pig, ferret
]).

% pet(Name, SizePlaceholder, KidsOk, Cost, Type, AllergyOk, HousingNeed)
pet(dog_labrador, _, yes, 4000, mammal, no, none).
pet(dog_german_shepherd, _, yes, 5500, mammal, no, none).
pet(dog_pug, _, yes, 3900, mammal, no, none).
pet(dog_beagle, _, yes, 4500, mammal, no, none).
pet(dog_dalmatian, _, yes, 5000, mammal, no, none).
pet(dog_bulldog, _, yes, 4800, mammal, no, none).

pet(cat_siamese, _, yes, 4100, mammal, no, none).
pet(cat_persian, _, yes, 3000, mammal, no, none).
pet(cat_mainecoon, _, yes, 4500, mammal, no, none).
pet(cat_bengal, _, yes, 3800, mammal, no, none).
pet(cat_british_shorthair, _, yes, 4000, mammal, no, none).

pet(parrot_macaw, _, no, 3500, bird, yes, none).
pet(parrot_budgie, _, yes, 1500, bird, no, cage).
pet(parrot_cockatiel, _, yes, 1700, bird, yes, cage).
pet(parrot_african_grey, _, yes, 3000, bird, no, cage).

pet(rabbit_angora, _, yes, 2000, mammal, yes, cage).
pet(rabbit_dutch, _, yes, 1800, mammal, no, cage).
pet(rabbit_lop, _, yes, 2200, mammal, yes, cage).

pet(goldfish, _, yes, 800, fish, yes, tank).
pet(koi, _, yes, 2000, fish, yes, pond).
pet(guppy, _, yes, 400, fish, yes, tank).
pet(betta, _, yes, 400, fish, yes, tank).

pet(turtle_redslider, _, no, 1200, reptile, yes, tank).
pet(turtle_box, _, yes, 1500, reptile, yes, tank).
pet(snake_python, _, no, 5000, reptile, no, terrarium).
pet(snake_corn, _, no, 3500, reptile, no, terrarium).
pet(iguana, _, no, 4500, reptile, no, terrarium).

pet(hamster_syrian, _, yes, 700, mammal, yes, cage).
pet(hamster_dwarf, _, yes, 600, mammal, no, cage).
pet(guinea_pig, _, yes, 1200, mammal, yes, cage).
pet(ferret, _, yes, 2500, mammal, no, cage).

% ----------------------------
% Space mapping
% ----------------------------
space(apartment, small).
space(villa, big).
space(flat, medium).
space(hostel, vsmall).

% ----------------------------
% Care tasks
% ----------------------------
care(dog_labrador, [walk, play, groom]).
care(dog_german_shepherd, [walk, guard, groom, train]).
care(dog_pug, [walk, groom]).
care(dog_beagle, [walk, play, sniff]).
care(dog_dalmatian, [walk, run, groom]).
care(dog_bulldog, [walk, groom]).

care(cat_siamese, [litter, groom]).
care(cat_persian, [litter, groom, brush]).
care(cat_mainecoon, [litter, groom, brush, play]).
care(cat_bengal, [litter, play, groom]).
care(cat_british_shorthair, [litter, groom]).

care(parrot_macaw, [talk, clean_cage]).
care(parrot_budgie, [talk, clean_cage]).
care(parrot_cockatiel, [talk, clean_cage]).
care(parrot_african_grey, [talk, clean_cage, mimic]).

care(rabbit_angora, [feed, clean_cage]).
care(rabbit_dutch, [feed, clean_cage]).
care(rabbit_lop, [feed, clean_cage]).

care(goldfish, [feed, clean_tank]).
care(koi, [feed, clean_pond]).
care(guppy, [feed, clean_tank]).
care(betta, [feed, clean_tank]).

care(turtle_redslider, [clean_aquarium]).
care(turtle_box, [clean_aquarium]).
care(snake_python, [feed, clean_terrarium]).
care(snake_corn, [feed, clean_terrarium]).
care(iguana, [feed, clean_terrarium]).

care(hamster_syrian, [feed, clean_cage]).
care(hamster_dwarf, [feed, clean_cage]).
care(guinea_pig, [feed, clean_cage]).
care(ferret, [feed, play, clean_cage]).

% ----------------------------
% Derived predicates & helpers
% ----------------------------
care_list(P, L) :- care(P, L).

count_tasks([], 0).
count_tasks([_|T], N) :- count_tasks(T, R), N is R + 1.

care_time(Pet, Minutes) :-
    care(Pet, L),
    count_tasks(L, N),
    Minutes is N * 10.

% ----------------------------
% Recommendation rules (use available dynamic facts)
% ----------------------------
suggest_pet(Pet) :-
    pet_list(All),
    member(Pet, All),
    home_type(H), family_size(F), time_available(T),
    budget(B), allergy_safe(A), pet_pref(Pref), housing_ready(House),
    space(H, HomeSize),
    pet(Pet, _, KidOk, Cost, Type, Aok, Need),

    (Need = none ; Need = House ; Need = HomeSize),

    (F < 4 ; KidOk = yes),

    B >= Cost,

    (A = yes -> Aok = yes ; true),

    (Pref = any ; Pref = Type),

    care(Pet, CareList),
    length(CareList, TaskCount),
    T >= TaskCount,
    !.

recommend_first(P) :- suggest_pet(P), !.
recommend_all(Pet) :- suggest_pet(Pet).

% unsafe: for families with >=4 and pet not kids friendly
unsafe(P) :- family_size(F), F >= 4, pet(P, _, KidOk, _, _, _, _), \+ (KidOk = yes).

% ----------------------------
% Regression-like predicate
% ----------------------------
predict_care(Cost, Kids, Allergy, Time) :-
    Base is Cost / 100,
    KidsAdj is (Kids = yes -> 0 ; 10),
    AllergyAdj is (Allergy = yes -> 0 ; 5),
    Time is Base + KidsAdj + AllergyAdj.

predict_pet(Cost, Kids, Allergy, Type, Need, Pet) :-
    pet(Pet, _, PKids, PCost, Type, PAllergy, Need),
    Diff is abs(PCost - Cost),
    Diff =< 1500,                    % wider tolerance
    (PKids = yes ; Kids = yes),       % partial match for kids
    (PAllergy = yes ; Allergy = yes). % partial match for allergy


% ----------------------------
% Clustering rule (simple rule)
% ----------------------------
assign_cluster(Cost, Kids, Allergy, 0) :- Cost =< 2500.
assign_cluster(Cost, Kids, Allergy, 1) :- Cost > 2500.
