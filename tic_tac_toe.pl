:- dynamic cell/2.

% Initialize empty board
init_board :-
    retractall(cell(_,_)),
    forall(between(1,9,N), assert(cell(N, empty))).

% Winning lines
winning_line([1,2,3]).
winning_line([4,5,6]).
winning_line([7,8,9]).
winning_line([1,4,7]).
winning_line([2,5,8]).
winning_line([3,6,9]).
winning_line([1,5,9]).
winning_line([3,5,7]).

% Valid move
valid_move(Pos) :- cell(Pos, empty).

% Make move
make_move(Pos, Player) :-
    valid_move(Pos),
    retract(cell(Pos, empty)),
    assert(cell(Pos, Player)).

% Undo move
undo_move(Pos) :-
    retract(cell(Pos, _)),
    assert(cell(Pos, empty)).

% Check win
win(Player) :-
    winning_line([A,B,C]),
    cell(A, Player),
    cell(B, Player),
    cell(C, Player).

% Find blocking or winning move
best_move(Player, Move) :-
    valid_move(Move),
    make_move(Move, Player),
    (win(Player) -> true ; undo_move(Move), fail).

% Get all valid moves
valid_moves(Moves) :-
    findall(Pos, valid_move(Pos), Moves).
