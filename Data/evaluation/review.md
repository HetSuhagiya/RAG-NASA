# Qwen3 development review

[Compare the answers and expand their sources](comparison.html) · [Raw results](comparison.json)

This is an assistant review of the core requested facts in one run. A complete response gives every requested fact with the right units and timing. Equivalent units and paraphrases count. A partial response omits a requested fact. A refusal on an answerable question counts as a miss, even if declining is reasonable given the retrieved passages. Citation coverage is scored separately. Extra claims were not exhaustively checked.

## Cases to inspect

| Question | Top five retrieved passages | Labelled context |
| --- | --- | --- |
| Q003 · Instrument payload | Gives seven instruments but omits the 59 kg total. The 45 kg turret is a different measurement. | Gives both facts. |
| Q019 · Peak electrical demand | Declines. | Gives 900 W. |
| Q035 · Joystick | Declines without correcting the premise. | Also declines despite explicit evidence of autonomous flight. |
| Q041 · Flight test blocks | Declines despite the first passage explicitly saying three sols. | Gives three sols without an inline citation. |
| Q043 · Rotor manufacturer | Declines. | Names AeroVironment. |
| Q046 · Petrol tank | Declines without correcting the premise. | Also declines despite evidence of solar charging and batteries. |
| Q050 · Controlled flight | Gives January 2018, the full-function test. Its cited passage explicitly identifies 2016 as the controlled flight milestone. | Gives 2016. |
| Q057 · Orbiter relays | Describes MRO backup replays and MAVEN delays but omits the near-real-time MRO relay. | Distinguishes both correctly. |
| Q068 · Name and rotor builder | Gives Vaneeza Rupani but omits the rotor manufacturer. | Also identifies AeroVironment. |
| Q072 · Retreat and safety margin | Gives the 100 m retreat but discusses flight range instead of the 15 m boundary. | Gives both distances. |
| Q075 · Project manager and helicopter name | Gives John McNamee but omits Vaneeza Rupani. | Gives both names. |
| Q077 · Two milestones | Gives the wrong year for controlled flight. | Gives the correct year but adds an unsupported month, January. Neither response earns full credit. |
| Q079 · Measurements and relay | Gives MEDLI2 measurements but omits the orbiter. | Gives both facts but cites only the MEDLI2 source. |
| Q081 · Rover waiting location | Correctly identifies Twitcher’s Point. | Incorrectly puts the rover on the helipad. |

## Interpretation

For the 60 answerable questions, 47 retrieved-context answers and 56 labelled-context answers met the core-fact criterion. The ten retrieved-only misses were Q003, Q019, Q041, Q043, Q050, Q057, Q068, Q072, Q075 and Q079. Three questions missed in both conditions (Q035, Q046 and Q077), and Q081 missed with labelled context alone. This is a qualitative development review, not an independent accuracy estimate.

Prioritise a controlled test of a shorter, reranked context for Q041 and Q050. Check false-premise handling separately on Q035 and Q046. Keep the test split reserved.

All ten unsupported development questions received the requested refusal in both conditions. Only the retrieved condition tested refusal with distracting evidence. The labelled condition supplied no passages for these questions.
