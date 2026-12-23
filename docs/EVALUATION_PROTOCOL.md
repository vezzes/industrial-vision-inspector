# Evaluation protocol and how it evolved

The protocol itself is in the module docstring of `src/ivi/evaluate.py`; the numbers are in `results/evaluation.json`. This page records how the protocol came about, so the numbers can be trusted.

The product changed twice during development, each time at the owner's request: biscuits, then round cheese wheels,
then the euro-block. **The biscuit and round-cheese runs were discarded** and none of their numbers are reported. Design
choices that were made while looking at biscuit and round-cheese **development seeds (below 1000)**: median pooling,
the 5 % memory subsample, the 1 % target false-reject rate. They were not tuned on the test seeds (2000-2005,
3000-3006), and the euro-block was checked on development seeds before the final run. Changes made **before** the final run, and why:

1. The illumination stress was first only +-20 % wobble. A smoke run with a small model showed it did not separate
   flat-field on from off, so constant 35 % dimming was added **next to** it, not instead of it.
2. The defect severity range was 0.3-1.0. Development runs saturated at 100 % recall for most kinds, so the range was
   widened to 0.1-1.0 to show where detection stops.
3. Bugs found by the test-suite or by a clean install **before** the final run, all fixed with regression tests: the
   belt-speed estimate was dragged down by products cut off by the frame edge (the reject could fire ~35 px late); the
   evaluation counted products across streams by a colliding id (phantom "double decisions"), and counted products
   still on the belt at the end as "without decision"; defects were drawn partly outside the product outline (the
   defect mask is now cut to the block); and `pytorchcv` was missing from the dependencies.

The protocol was run once on the final code; nothing was re-run after seeing its results. The figures in `docs/` were
regenerated with the final model afterwards and are illustrations, not measurements.
