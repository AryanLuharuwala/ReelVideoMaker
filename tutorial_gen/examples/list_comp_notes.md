# List comprehensions in Python — concise reference

A list comprehension is syntactic sugar for building a list by transforming
an iterable. Form: `[expr for item in iterable if condition]`.

The if clause is optional. Multiple `for` clauses nest, evaluated left to right:
`[(x, y) for x in xs for y in ys]` is equivalent to a nested loop.

## When to use

List comprehensions are clearer than `map`/`filter` for simple cases because the
output expression is visible up front. They're also faster than equivalent
`for`-loop appends because CPython skips per-iteration `LOAD_METHOD` and `CALL`
opcodes for the `.append` call.

## When not to use

If the body would need multiple statements, or you don't actually need the list
(you're iterating once and discarding), prefer a generator expression
(parentheses instead of brackets) or a plain loop. Comprehensions with side
effects are usually a bug.

## Variants

- Dict comprehension: `{k: v for k, v in pairs}`
- Set comprehension: `{x for x in items}`
- Generator expression: `(x for x in items)` — lazy, no list in memory

## Performance

For 1M integers, `[x*2 for x in range(1_000_000)]` runs in ~50ms on CPython 3.12;
the equivalent loop with `.append` is ~80ms. The gap closes for complex bodies.
