:- dynamic edge/3, heuristic/2.

% -------------------
% Graph Edges (edge(From, To, Cost))
% -------------------
edge(start, mammal, 1).
edge(start, bird, 1).
edge(start, fish, 1).
edge(start, reptile, 1).

edge(mammal, dog, 2).
edge(mammal, cat, 2).
edge(mammal, rabbit, 2).
edge(mammal, hamster, 2).

edge(bird, parrot, 2).

edge(fish, goldfish, 1).
edge(fish, koi, 2).

edge(reptile, turtle, 2).
edge(reptile, snake, 3).
edge(reptile, iguana, 4).

% Connect to individual pets with cost
edge(dog, dog_labrador, 4).
edge(dog, dog_pug, 3).
edge(cat, cat_persian, 2).
edge(cat, cat_siamese, 3).
edge(parrot, parrot_budgie, 2).
edge(parrot, parrot_macaw, 4).
edge(goldfish, goldfish, 1).
edge(koi, koi, 2).
edge(turtle, turtle_box, 3).
edge(snake, snake_python, 5).
edge(iguana, iguana, 4).

% -------------------
% Heuristic (estimate cost to goal)
% -------------------
heuristic(_, 1).

% -------------------
% A* Implementation
% -------------------
a_star(Start, Goal, Path, Cost) :-
    astar([[Start, 0]], Goal, [], RevPath, Cost),
    reverse(RevPath, Path).

astar([[Goal, C]|_], Goal, Visited, [Goal|Visited], C).
astar([[Node, C]|Rest], Goal, Visited, Path, Cost) :-
    findall([Next, NewC],
            (edge(Node, Next, Step), \+ memberchk(Next, Visited), NewC is C+Step),
            Children),
    append(Rest, Children, NewOpen),
    sort(2, @=<, NewOpen, Sorted),
    astar(Sorted, Goal, [Node|Visited], Path, Cost).
