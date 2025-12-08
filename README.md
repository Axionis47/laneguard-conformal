# Road segmentation with SegFormer and LoRA

**Siddharth Yalamanchili** · Rutgers University, New Brunswick<br>
[Master’s Research Project](https://msds-stat.rutgers.edu/msds-academics/msds-req) · M.S. in Statistics, Data Science specialization · December 2025

I fine-tuned SegFormer-B0 to mark the visible road in a single camera image.
I then projected the road mask onto a ground grid to show the road from above.

![A snowy street, the reference mask, the predicted road, and the top view](docs/figures/road-example.png)

Green shows road. Orange marks areas with no reference label.
In this example, the model also marks some snow and part of the hood as road.
[Image and labels from BDD100K](docs/figures/BDD100K-LICENSE.rst)

## Why I used LoRA

**SegFormer-B0 could already segment roads.** The model trained on Cityscapes recognized 19 classes, including road.
I could get a road mask without further training by keeping only the pixels it classified as road.

My goal was to adapt the model to BDD100K driving scenes on my local machine.
Training only the decoder would leave the encoder’s image features unchanged.
Low-rank adaptation (LoRA) let me adjust those features while keeping the original encoder weights fixed.
I trained [about 86% fewer parameters](docs/methodology.md#what-i-trained) than full fine-tuning would require.

## My contribution

1. **Prepared the training data.** I mapped the BDD100K labels to road and background.
   I excluded unlabeled pixels from training and evaluation.
2. **Fine-tuned the model.** I replaced the classifier with one that scores road and background.
   I added 32 LoRA adapters to the encoder and trained them with the decoder.
   The program marks a pixel as road when its road score exceeds its background score.
3. **Built the top view.** I projected the predicted mask onto a 200 × 200 ground grid.
   For each cell, the program uses camera height, tilt, and focal length to find the corresponding image pixel.
   It copies the pixel’s label into the cell. Black cells fall outside the image.

[See how LoRA changes a prediction](docs/methodology.md#how-lora-changes-the-prediction) · [Follow one pixel onto the grid](docs/methodology.md#worked-example)

## Run a prediction

Install the package from the project directory with Python 3.12 and `uv`.

```sh
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e .
```

The repository excludes the dataset and trained weights.
[Train a model](docs/methodology.md#train-the-model) or use an existing RoadSeg checkpoint.
Save a camera image as `frame.jpg` and run the command below.

```sh
roadseg predict frame.jpg --checkpoint outputs/road/best_checkpoint.pt
```

Open `outputs/predictions/frame/overlay.png` for the road mask on the image.
Open `outputs/predictions/frame/bev_vis.png` for the top view.

**Use the output for research only.** The grid assumes a flat road and estimated camera settings.

[Python example](docs/methodology.md#use-python) · [Output files](docs/methodology.md#prediction-files) · [Technical guide](docs/methodology.md)
