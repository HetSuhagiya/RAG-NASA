# Reranking development run

[Side-by-side report](reranking.html) · [Rankings](reranked.json) · [Qwen answers](reranked_answers.json) · [Original review](review.md)

The local MS MARCO MiniLM cross-encoder rescored the same ten Qdrant candidates per question. Median additional scoring time was 20.6 ms on Apple MPS, excluding model load and initial retrieval. The 30 test questions were excluded.

| Measure on 60 answerable questions | Original | Reranked |
| --- | ---: | ---: |
| First passage matches a labelled source | 39 | 44 |
| Complete evidence at three | 44 | 46 |
| At least one match at five | 54 | 55 |
| Complete evidence at five | 50 | 49 |
| Mean evidence recall at five | 86.7% | 86.7% |
| Mean reciprocal rank at five | 0.746 | 0.811 |

At five passages, Q019, Q035 and Q079 gained complete labelled evidence. Q030, Q066, Q070 and Q080 lost it. Unlabelled alternatives may still contain an answer.

## Answer review

The same core-fact rubric as the [original review](review.md) applies. This is a single assistant-reviewed development run with no independent grader. A different answer can reflect generation variability as well as passage selection and order.

- Q012 is ambiguous. The reranked answer cites a 3:45 pm launch-kit estimate. The reference uses 3:53 pm from the later landing kit. Both times appear in the corpus. Specify the edition before using this question for model selection.
- Q019 recovered the 900 W peak demand.
- Q030 gives low mass but omits larger, faster blades. Q037 describes rover mapping instead of helicopter motion tracking.
- Q038 confuses the interval after landing with the ten sols following shield release despite the first passage giving the correct interval.
- Q043 recovers the rotor manufacturer but leaves the landing gear unanswered.
- Q057 recovers the main relay distinction but adds an unsupported ten-minute delay to initial MRO readability. The source describes later replays.
- Q079 recovers the missing MRO relay. Q066 declines, Q070 omits Jim Bell, Q080 omits the core diameter, and Q081 incorrectly places the rover at the helipad.

Using the original reference strictly, 41/60 reranked answers met the core-fact criterion versus 47/60 originally. Gains were Q019 and Q079. Regressions were Q012, Q030, Q037, Q038, Q066, Q070, Q080 and Q081. Accepting the alternative Q012 estimate gives 42/60. Both runs declined all ten unsupported controls.

Keep the original five-passage search for now. Improved early ranking did not translate into more complete answers. A shorter context experiment should compare both approaches at the same depth.
