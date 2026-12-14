:- dynamic node/2, edge/3.

% Node types: or(node, [children]) or and(node, [[childset]])
or(start, [mammal, bird, fish, reptile]).
or(mammal, [dog, cat, rabbit, hamster]).
or(bird, [parrot]).
or(fish, [goldfish, koi]).
or(reptile, [turtle, snake, iguana]).

and(dog, [[dog_labrador], [dog_pug]]).
and(cat, [[cat_siamese], [cat_persian]]).
and(parrot, [[parrot_budgie], [parrot_macaw]]).
and(turtle, [[turtle_box]]).
and(snake, [[snake_python]]).
and(iguana, [[iguana]]).

% Cost of leaf pets
cost(dog_labrador, 4).
cost(dog_pug, 3).
cost(cat_siamese, 3).
cost(cat_persian, 2).
cost(parrot_budgie, 2).
cost(parrot_macaw, 4).
cost(goldfish, 1).
cost(koi, 2).
cost(turtle_box, 3).
cost(snake_python, 5).
cost(iguana, 4).

% -------------------
% AO* Implementation
% -------------------
ao_star(Node, Strategy, Cost) :-
    (   and(Node, Sets) ->
        best_and_set(Sets, Strategy, Cost)
    ;   or(Node, Children) ->
        best_or_choice(Children, Strategy, Cost)
    ;   cost(Node, Cost), Strategy = [Node]
    ).

best_and_set([], [], 0).
best_and_set([Set|_], Strat, Cost) :-
    maplist(ao_star, Set, SubStrats, SubCosts),
    flatten(SubStrats, Strat),
    sum_list(SubCosts, Cost).

best_or_choice([Child|Rest], Strat, Cost) :-
    ao_star(Child, Strat, Cost),
    \+ (member(Other, Rest), ao_star(Other, _, OtherCost), OtherCost < Cost).
