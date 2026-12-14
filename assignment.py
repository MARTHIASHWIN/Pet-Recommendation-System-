from pyswip import Prolog
import networkx as nx
import matplotlib.pyplot as plt

prolog = Prolog()

prolog.assertz("father(john, mary)")
prolog.assertz("father(john, tom)")
prolog.assertz("mother(susan, mary)")
prolog.assertz("mother(susan, tom)")
prolog.assertz("grandfather(saran, tom)")
prolog.assertz("grandmother(sharmi, mary)")
prolog.assertz("father(tom, anna)")
prolog.assertz("mother(lisa, anna)")
prolog.assertz("father(alex, ben)")
prolog.assertz("mother(mary, ben)")
prolog.assertz("father(michael, john)")
prolog.assertz("mother(linda, john)")
prolog.assertz("father(saran, susan)")
prolog.assertz("mother(sharmi, susan)")


prolog.assertz("parent(X, Y) :- father(X, Y)")
prolog.assertz("parent(X, Y) :- mother(X, Y)")
prolog.assertz("sibling(X, Y) :- parent(Z, X), parent(Z, Y), X \\= Y")
prolog.assertz("grandfather(X, Y) :- father(X, Z), parent(Z, Y)")
prolog.assertz("grandmother(X, Y) :- mother(X, Z), parent(Z, Y)")
prolog.assertz("spouse(X, Y) :- husband(X, Y)")

print("Children of John:")
for result in prolog.query("father(john, X)"):
    print(f" - {result['X']}")

print("\nChildren of Susan:")
for result in prolog.query("mother(susan, X)"):
    print(f" - {result['X']}")

print("\nSiblings of Mary:")
for result in prolog.query("sibling(mary, X)"):
    print(f" - {result['X']}")

print("\nGrandparent relationships:")
for result in prolog.query("grandfather(X, Y)"):
    print(f" - {result['X']} is grandfather of {result['Y']}")
for result in prolog.query("grandmother(X, Y)"):
    print(f" - {result['X']} is grandmother of {result['Y']}")

print("\nFather of John:")
for result in prolog.query("father(X, john)"):
    print(f" - {result['X']} is father of John")

print("\nParents of Susan:")
for result in prolog.query("parent(X, susan)"):
    print(f" - {result['X']}")

G = nx.DiGraph()

for result in prolog.query("parent(X, Y)"):
    G.add_edge(result["X"], result["Y"])

plt.figure(figsize=(12, 8))
pos = nx.spring_layout(G, seed=42)
nx.draw(
    G, pos,
    with_labels=True,
    node_color='lightblue',
    node_size=3000,
    font_size=10,
    font_weight='bold',
    arrows=True,
    arrowsize=20,
    arrowstyle='-|>'
)
plt.title("Simple Family Tree Visualization")
plt.tight_layout()
plt.show()
