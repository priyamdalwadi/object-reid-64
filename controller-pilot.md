# Paired physical controller pilot

Following [the reviewed plan](REPLAY-PLAN.md), recorder version 4a80e27 saved 20 local PNGs and replayed both layouts on identical inputs with shared masks and features. The mug and white controller were enrolled. One black controller was unfamiliar. Three lighting conditions produced six known and three unfamiliar queries. Memory is 64 bytes per enrolled appearance per method, excluding shared models, temporary workspace and the separate local research archive.

| Input | Known hits original | Known hits guard | Original false accepts / scored | Guard false accepts / scored |
|---|---:|---:|---:|---:|
| Background subtraction | 2/6 | 2/6 | 2/2 | 0/2 |
| YOLO box | 6/6 | 6/6 | 3/3 | 3/3 |
| YOLO mask | 6/6 | 6/6 | 3/3 | 0/3 |

The original mask matcher chose white for all three black controller queries. Each guarded mask decision changed to unknown through the brightness veto. The box included floor pixels and the enrolled white median range was much darker, consistent with the guard never firing on those boxes. Background subtraction left four known trials and one unfamiliar trial unscored. Unscored queries cannot demonstrate successful rejection.

Physical poses were aligned by eye with the screen arrow. The intended 70 to 160 degree gap was not measured. Exposure and object centering varied. One unfamiliar controller under three lights does not establish a sub-1% false-match rate or generalization to similar-color objects. No digital rotations or artificial lighting changes were applied to the saved images. No images or raw logs are published.
