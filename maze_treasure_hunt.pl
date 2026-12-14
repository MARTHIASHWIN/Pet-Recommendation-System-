:- dynamic wall/2, pit/2, treasure/2.

% Maze size
size(4,4).

% Walls
wall(2,2).
wall(3,1).

% Pits
pit(2,3).
pit(4,2).

% Treasures
treasure(1,3).
treasure(3,3).
treasure(4,3).

% Check if cell is valid
valid(X,Y) :-
    size(MaxX,MaxY),
    X >= 1, X =< MaxX,
    Y >= 1, Y =< MaxY,
    \+ wall(X,Y),
    \+ pit(X,Y).

% Legal moves
move(pos(X,Y), pos(X1,Y)) :- X1 is X+1, valid(X1,Y).
move(pos(X,Y), pos(X1,Y)) :- X1 is X-1, valid(X1,Y).
move(pos(X,Y), pos(X,Y1)) :- Y1 is Y+1, valid(X,Y1).
move(pos(X,Y), pos(X,Y1)) :- Y1 is Y-1, valid(X,Y1).

% Check if a position has treasure
treasure_cell(pos(X,Y)) :- treasure(X,Y).

% Recursive path with treasure tracking
path(Current, Goal, Visited, TreasuresCollected, [Current|Path], TotalTreasures) :-
    Current = Goal,
    reverse(Visited, VisitedPath),
    print_path(VisitedPath, TreasuresCollected),
    length(TreasuresCollected, TotalTreasures),
    Path = [].

path(Current, Goal, Visited, Treasures, [Current|Path], TotalTreasures) :-
    move(Current, Next),
    \+ member(Next, Visited),
    (treasure_cell(Next) -> NewTreasures = [Next|Treasures] ; NewTreasures = Treasures),
    path(Next, Goal, [Next|Visited], NewTreasures, Path, TotalTreasures).

% Print path with treasures
print_path([], _).
print_path([pos(X,Y)|Rest], Treasures) :-
    (member(pos(X,Y), Treasures) ->
        format('At (~w,~w): Treasure collected!~n',[X,Y])
    ; format('At (~w,~w)~n',[X,Y])),
    print_path(Rest, Treasures).

% Start search
maze_treasure_hunt :-
    path(pos(1,1), pos(4,4), [pos(1,1)], [], _, Total),
    format('Total treasures collected: ~w~n', [Total]).
