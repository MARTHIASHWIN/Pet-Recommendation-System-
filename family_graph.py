from pyswip import Prolog
import networkx as nx
import matplotlib.pyplot as plt

prolog = Prolog()

# Facts
prolog.assertz("father(john, mary)")
prolog.assertz("father(john, tom)")
prolog.assertz("mother(susan, mary)")
prolog.assertz("mother(susan, tom)")
prolog.assertz("spouse(john, susan)")
prolog.assertz("spouse(susan, john)")

prolog.assertz("father(mark, john)")
prolog.assertz("mother(linda, john)")
prolog.assertz("father(mark, emma)")
prolog.assertz("mother(linda, emma)")

prolog.assertz("sister(emma, john)")
prolog.assertz("mother(emma, kevin)")

prolog.assertz("father(david, kevin)")
prolog.assertz("mother(emma, lucy)")
prolog.assertz("father(david, lucy)")
prolog.assertz("spouse(emma, david)")
prolog.assertz("spouse(david, emma)")

# Rules
prolog.assertz("parent(X, Y) :- father(X, Y)")
prolog.assertz("parent(X, Y) :- mother(X, Y)")
prolog.assertz("sibling(X, Y) :- parent(Z, X), parent(Z, Y), X \\= Y")
prolog.assertz("grandparent(X, Y) :- parent(X, Z), parent(Z, Y)")
prolog.assertz("uncle(X, Y) :- sibling(X, Z), parent(Z, Y)")
prolog.assertz("aunt(X, Y) :- sibling(X, Z), parent(Z, Y)")
prolog.assertz("nephew(X, Y) :- parent(Z, X), sibling(Y, Z)")
prolog.assertz("niece(X, Y) :- parent(Z, X), sibling(Y, Z)")

# Output
print("Children of John:")
for r in prolog.query("father(john, X)"):
    print(f" - {r['X']}")

print("\nSiblings of Mary:")
for r in prolog.query("sibling(mary, X)"):
    print(f" - {r['X']}")

print("\nGrandparent relationships:")
for r in prolog.query("grandparent(X, Y)"):
    print(f" - {r['X']} is grandparent of {r['Y']}")

print("\nNieces of John:")
for r in prolog.query("niece(X, john)"):
    print(f" - {r['X']} is niece of john")

print("\nNephews of John:")
for r in prolog.query("nephew(X, john)"):
    print(f" - {r['X']} is nephew of john")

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
