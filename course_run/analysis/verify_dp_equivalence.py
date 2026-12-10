"""Check equality of the two Bellman transition values for a nonnegative penalty."""
import sympy as sp


def main():
    a, b = sp.symbols("a b", real=True)
    gap, distance = sp.symbols("gap distance", nonnegative=True)
    direct = sp.Max(a, b - gap)
    prefix = sp.Max(a, sp.Max(a, b) - gap)
    for case in ({a: b + distance}, {b: a + distance}):
        difference = sp.simplify((direct - prefix).subs(case))
        if difference != 0:
            raise ValueError(f"Transition values differ: {difference}")
    print(f"SymPy {sp.__version__}: transition values agree in both orderings.")


if __name__ == "__main__":
    main()
