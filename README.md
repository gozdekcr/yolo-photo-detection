# YOLO Photo Detection

I ran a ready-made YOLO model on 11 of my own photos to see what it finds, what it gets wrong, and how the confidence threshold changes the results.

| Sushi (0.25) | Me feeding cats (0.25) |
|---|---|
| ![Sushi labelled as donut and sandwich](results/photo4_conf25.jpeg) | ![A black cat labelled as a dog](results/photo1_conf25.jpeg) |

## How it works

- **Model:** YOLOv8n from [Ultralytics](https://github.com/ultralytics/ultralytics), already trained on 80 object types. I did not train it.
- **Drawing and filtering:** [supervision](https://github.com/roboflow/supervision)
- **Thresholds:** 0.1, 0.25 and 0.6. A threshold of 0.6 means "only show objects you are at least 60% sure about".

## Run it

```bash
pip install -r requirements.txt
python detect.py
python count_cats.py
```

`detect.py` saves every photo at three thresholds in `results/`. `count_cats.py` counts only the cats.

## Effect of the threshold

| Threshold | Objects found in 11 photos | What I saw |
|---|---|---|
| 0.1 | 85 | Many wrong labels, such as pens called toothbrushes |
| 0.25 | 54 | Fewer wrong labels |
| 0.6 | 24 | Fewest wrong labels, but nothing at all in photos 5 and 8 |

I would choose 0.6 because it has the least nonsense, but it is not zero. Sometimes the model is very sure about a wrong answer. The higher threshold also has a cost: in photo 2, the laptop and the teddy bear were found correctly at 0.25 but disappear at 0.6.

## Wrong detections

| Object | What the model said | Why |
|---|---|---|
| Sushi | Donut (0.63), sandwich (0.39) | Sushi is not one of its 80 objects, so it picks something similar |
| Pens | Toothbrush, knife | Pens are not in its list either |
| Black cat | Dog (0.68) | Its face is hidden and only its back is visible |
| Tabby cat | Not found, even at 0.1 | A missed object, so a lower threshold does not help |

The funniest mistake was the sushi called a donut. I can understand sushi, but a pen is a very common object. I think the model should be trained on it too, so it has more options.

## The most surprising detection

In photo 8, at 0.1, the model found a person (0.13) at the right edge. Only a small part of a coat and an arm is visible there, and it was still right. It missed a cat that is seen from above, but it could recognise a person from the edge of a coat. My guess is that it saw many more people than cats during training.

This correct answer disappears at 0.25, because the model was only 13% sure.

![A person found at the right edge of photo 8](results/photo8_conf10.jpeg)

## Counting one class: cats

At 0.25 the model counted 3 cats. There are really 5, so it missed 2, both in photo 1. Everything it called a cat was really a cat. This is only 5 cats in 11 photos, so it does not show how good the model is in general.

## Labels cut off at the edge

In photo 2 some labels were cut off or missing because their boxes were close to the top of the photo. Setting `smart_position=True` in supervision's `LabelAnnotator` fixed it.

| Before | After |
|---|---|
| ![Labels cut off at the top](label-fix/before.jpeg) | ![All labels visible](label-fix/after.jpeg) |

## What I learned

- A high confidence score does not mean the answer is right.
- The model can only name objects it was trained on.
- Raising the threshold removes wrong labels, but it removes correct ones too.
