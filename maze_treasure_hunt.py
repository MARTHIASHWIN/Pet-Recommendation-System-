from pyswip import Prolog

prolog = Prolog()
prolog.consult("maze_treasure_hunt.pl")

def explore_maze():
    print("Logical Maze Treasure Hunt:")
    list(prolog.query("maze_treasure_hunt."))

if __name__ == "__main__":
    explore_maze()
