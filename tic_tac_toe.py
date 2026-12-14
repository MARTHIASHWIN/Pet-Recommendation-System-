from pyswip import Prolog

prolog = Prolog()
prolog.consult("tic_tac_toe.pl")

# Initialize board
list(prolog.query("init_board."))

def print_board():
    board = []
    for i in range(1,10):
        cell = list(prolog.query(f"cell({i}, X)."))[0]['X']
        if cell == 'empty':
            board.append(str(i))
        else:
            board.append(cell)
    print(f"{board[0]} | {board[1]} | {board[2]}")
    print("--+---+--")
    print(f"{board[3]} | {board[4]} | {board[5]}")
    print("--+---+--")
    print(f"{board[6]} | {board[7]} | {board[8]}")

def player_move(player):
    pos = int(input(f"Player {player}, enter position (1-9): "))
    if list(prolog.query(f"valid_move({pos}).")):
        list(prolog.query(f"make_move({pos}, {player})."))
    else:
        print("Invalid move, try again.")
        player_move(player)

def check_win(player):
    return bool(list(prolog.query(f"win({player}).")))

# Game loop
turn = 'x'
while True:
    print_board()
    player_move(turn)
    if check_win(turn):
        print_board()
        print(f"Player {turn} wins!")
        break
    # Switch turn
    turn = 'o' if turn == 'x' else 'x'
    # Check for draw
    if not list(prolog.query("valid_moves(L), L=[].")):
        print_board()
        print("Draw!")
        break
