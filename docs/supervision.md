# roboflow/supervision

**Repo:** https://github.com/roboflow/supervision (MIT license)
**What I did with it:** used it on my own photos and opened a pull request: https://github.com/roboflow/supervision/pull/3463

## What I did

I installed supervision with YOLOv8n and tried it on 11 of my own photos. In one crowded photo, some labels near the top edge were cut off or not visible. `smart_position=True` fixed it, but the guide did not mention this option, so I opened a pull request that adds a tip to the guide and updates the docstring.

## What I learned

I learned the difference between YOLO and supervision. YOLO is the model: it looks at a photo and says "there is an 89% chance that this is here". Supervision does not find anything by itself. It takes those results and draws boxes, filters or counts them.

## What I think

The model I used knows only 80 objects, and that felt like too few. It got many of my objects wrong and missed some cats, but it was very good at finding people. This limit comes from the YOLO model, not from supervision, so another model would work with the same supervision code.

It made me think of football. There is a football match video in the README. When I was little, I wondered how commentators could recognise players from so far away. Today a tool like this could put a box and an ID on every player. Knowing the player's name would need one more step, such as reading the shirt number.
