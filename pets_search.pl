% pets_search.pl - Knowledge Base for Pet Transition and Care

% --- 1. Pet Facts (Node Data) ---
% pet(Name, EnergyLevel, KidsOk, PurchaseCost, Type, AllergyOk, Needs)
pet(goldfish, low, yes, 200, fish, yes, low).
pet(hamster_syrian, medium, yes, 500, mammal, no, medium).
pet(rabbit_dutch, medium, yes, 1500, mammal, yes, medium).
pet(dog_pug, medium, yes, 3000, mammal, yes, medium).
pet(cat_siamese, medium, no, 3500, mammal, no, high).
pet(dog_labrador, high, yes, 4000, mammal, yes, high).
pet(koi, low, no, 1500, fish, yes, low).
pet(dog_german_shepherd, high, no, 5500, mammal, no, high).

% Daily Care Time (in Minutes)
care_time(goldfish, 10).
care_time(hamster_syrian, 20).
care_time(rabbit_dutch, 30).
care_time(dog_pug, 60).
care_time(cat_siamese, 45).
care_time(dog_labrador, 90).
care_time(koi, 15).
care_time(dog_german_shepherd, 120).

% Constraint Helper: Checks if daily care time (in minutes) is less than the available time (in hours * 60)
pet_time_ok(none, _). % 'none' always passes the time check
pet_time_ok(Pet, TimeAvailHours) :-
    care_time(Pet, Minutes),
    MaxMinutes is TimeAvailHours * 60,
    Minutes =< MaxMinutes.

% --- 2. Transition Facts (A* Edge Data) ---
% transition(FromPet, ToPet, TransitionCost)
transition(none, goldfish, 200).
transition(none, hamster_syrian, 500).
transition(none, rabbit_dutch, 1500).
transition(none, dog_pug, 3000).

% Upgrades/Transitions
transition(goldfish, koi, 1500).
transition(hamster_syrian, rabbit_dutch, 1000).
transition(rabbit_dutch, dog_pug, 2000).
transition(dog_pug, dog_labrador, 1500). 
transition(dog_labrador, dog_german_shepherd, 1500). 

% --- 3. A* Search Implementation (Cost-optimal Path) ---

% Heuristic Function: Estimate cost based on the difference in care needs.
need_value(low, 1).
need_value(medium, 3).
need_value(high, 5).

% Heuristic: Estimates cost difference based on 'Need' level (admissible)
heuristic(none, Goal, H) :- 
    pet(Goal, _, _, Cost, _, _, _), H is Cost / 2, !. % Stronger heuristic for 'none' start
heuristic(Pet, Goal, H) :-
    (pet(Pet, _, _, _, _, _, NeedP) ; NeedP=low), % Default to low if pet not found (e.g., none)
    pet(Goal, _, _, _, _, _, NeedG),
    need_value(NeedP, VP),
    need_value(NeedG, VG),
    H is max(0, (VG - VP) * 500). % Scaled estimate

% Main A* Predicate: Called from Python
a_star_pet(Start, Goal, Budget, TimeAvail, Path, Cost) :-
    % Check goal existence
    pet(Goal, _, _, _, _, _, _),
    
    % Initial State: [Node, G_Cost, F_Cost]
    heuristic(Start, Goal, H0),
    F0 is 0 + H0,
    
    % Start the search
    a_star_search([[Start, 0, F0]], Goal, Budget, TimeAvail, RevPath, Cost),
    reverse(RevPath, Path).

% A* Search Core Logic
a_star_search([[Goal, G, _]|_], Goal, _, _, [Goal], G).

a_star_search([[Current, G, _]|RestList], Goal, Budget, TimeAvail, Path, Cost) :-
    Current \= Goal,
    
    % Find all valid successors and calculate their costs
    findall(
        [Next, NewG, NewF],
        (
            transition(Current, Next, StepCost),
            NewG is G + StepCost,
            NewG =< Budget,                % Budget Constraint Check (Crucial!)
            pet_time_ok(Next, TimeAvail), % Time Constraint Check (Crucial!)
            heuristic(Next, Goal, H),
            NewF is NewG + H
        ),
        Successors
    ),
    
    % Combine the open list and new successors
    append(RestList, Successors, CombinedList),
    
    % Sort by F value (A* core) and eliminate duplicates by node name
    predsort(compare_f_value, CombinedList, SortedList),
    
    % Recurse on the best (first) node in the sorted list
    a_star_search(SortedList, Goal, Budget, TimeAvail, RevPath, Cost),
    Path = [Current|RevPath].

% Sort helper: sorts lists based on the F-value (third element)
compare_f_value(<, [_, _, F1], [_, _, F2]) :- F1 < F2.
compare_f_value(>, [_, _, F1], [_, _, F2]) :- F1 > F2.
compare_f_value(=, [_, _, F1], [_, _, F2]) :- F1 = F2.


% --- 4. AO* Search Implementation (Optimal Strategy) ---

% care_action(Pet, ActionName, MonthlyCost) - AND nodes in AO*
care_action(goldfish, clean_tank, 100).
care_action(goldfish, feed_pellets, 150).

care_action(dog_pug, walk_daily, 500).
care_action(dog_pug, check_weight, 300).
care_action(dog_pug, feed_high_protein, 800).
care_action(dog_pug, feed_low_carb, 1000).

care_action(cat_siamese, play_weekly, 400).
care_action(cat_siamese, specialized_food, 700).
care_action(cat_siamese, controlled_diet, 900).

% goal_met(Goal, Pet, Actions, MonthlyCost) - OR nodes in AO*
% Maintenance Goal: Basic care
goal_met(maintenance, Pet, Actions, Cost) :-
    Pet = goldfish, 
    care_action(Pet, clean_tank, C1),
    care_action(Pet, feed_pellets, C2),
    Actions = [clean_tank, feed_pellets],
    Cost is C1 + C2.

goal_met(maintenance, dog_pug, Actions, Cost) :-
    care_action(dog_pug, walk_daily, C1),
    care_action(dog_pug, check_weight, C2),
    Actions = [walk_daily, check_weight],
    Cost is C1 + C2.

% Weight Loss Goal: Requires specific diet AND exercise/activity.
goal_met(weight_loss, dog_pug, Actions, Cost) :-
    care_action(dog_pug, feed_low_carb, C1),
    care_action(dog_pug, walk_daily, C2),
    Actions = [feed_low_carb, walk_daily],
    Cost is C1 + C2.

goal_met(weight_loss, cat_siamese, Actions, Cost) :-
    care_action(cat_siamese, controlled_diet, C1),
    care_action(cat_siamese, play_weekly, C2),
    Actions = [controlled_diet, play_weekly],
    Cost is C1 + C2.

% AO* Helper Predicate: Finds all valid strategies based on constraints
valid_strategy(Goal, Budget, TimeAvail, Preference, Strategy, Cost) :-
    % 1. Strategy and Monthly Cost
    goal_met(Goal, Pet, Actions, Cost), 
    
    % 2. Pet Purchase Constraint
    pet(Pet, _, _, PurchaseCost, Type, _, _),
    PurchaseCost =< Budget,
    
    % 3. Time Constraint
    pet_time_ok(Pet, TimeAvail),
    
    % 4. Preference Constraint
    (Preference = any ; Type = Preference),
    
    % 5. Format the strategy result for Python parsing (pet:action1,action2:cost)
    atomic_list_concat(Actions, ',', ActionAtom),
    format(atom(Strategy), '~w:~w:~w', [Pet, ActionAtom, Cost]).


% Main AO* Predicate: Finds the minimum cost solution among all valid strategies
ao_star_pet(Goal, Budget, TimeAvail, Preference, Strategy, MinCost) :-
    % Find all valid strategies and their costs
    findall(Cost-Strategy, 
            valid_strategy(Goal, Budget, TimeAvail, Preference, Strategy, Cost), 
            Strategies),
    
    % Sort by cost (ascending) and retrieve the first (minimum) result
    keysort(Strategies, [MinCost-Strategy|_]).