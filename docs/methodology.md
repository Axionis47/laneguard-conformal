# Road segmentation and ground projection

[Project overview](../README.md) · [Worked example](#worked-example) · [Training](#train-the-model) · [Prediction files](#prediction-files)

## Why I used LoRA

For my master’s research project at Rutgers, I studied how to adapt a road segmentation model to a new dataset.
I started with [NVIDIA’s SegFormer-B0 model trained on Cityscapes](https://huggingface.co/nvidia/segformer-b0-finetuned-cityscapes-512-1024/tree/7a91500a7086b805eeb868719ea5542a3e0bdeb3).

The original model gives each pixel 19 scores. Class 0 is road.
To get a road mask, select the class with the highest score at each pixel.
Keep the pixels where class 0 has the highest score. This requires no additional training.

That conversion changes the output labels. The model still uses the features it learned from Cityscapes.
I wanted to adapt two parts of the model to BDD100K while training on my local machine.

- **The encoder extracts image features.** I used low-rank adaptation (LoRA) to train small corrections in its attention layers.
  This let BDD100K examples change the features while the original encoder weights stayed fixed.
- **The decoder classifies each pixel.** I replaced its 19-class classifier with a two-class classifier.
  I trained the decoder and the new classifier on the road and background labels.

![SegFormer-B0 converts an RGB image into a road mask. The same mask supplies the overlay and the top view.](figures/pipeline.svg)

## What I trained

The [model](../src/roadseg/model.py) uses the following parameter counts with the [default settings](../src/roadseg/config.py).

| Component | Parameters | During training |
| --- | ---: | --- |
| Original SegFormer-B0 encoder | 3,319,392 | Fixed |
| 32 LoRA adapters in the encoder | 131,072 | Updated |
| Decoder with the two-class classifier | 395,266 | Updated |

The [optimizer](../src/roadseg/training.py) updates 526,338 parameters in the adapters and decoder.
Full fine-tuning of the same binary model without adapters would update 3,714,658 parameters.
Training the adapters and decoder reduces the trainable parameter count by 85.8%.
To assess accuracy, [evaluate the predicted masks](#evaluate-a-checkpoint) on separate images.

The `--head-only` option trains the decoder with the new classifier and leaves out the adapters.
This option still replaces the original 19-class classifier.

### How I prepared the labels

The [data loader](../src/roadseg/data.py) reads BDD100K semantic segmentation masks.
Each pixel contains a training ID. In the binary mask, 1 means road and 0 means background.

| BDD100K ID | Meaning | Target |
| --- | --- | --- |
| 0 | Road | 1 |
| 1 to 18 | Other labeled classes | 0 |
| 255 | No label | 255, excluded from loss and evaluation |

The loader resizes images with bilinear interpolation.
It uses nearest-neighbor interpolation for masks to preserve the class IDs.
It applies the same ImageNet normalization during training, evaluation, and prediction.
During training, it flips each image and its mask horizontally with a probability of 0.5.

## How LoRA changes the prediction

The encoder has eight attention blocks.
Each block has a query, key, value, and output projection.
I added one adapter to each projection.

Each adapter processes the same input as the original projection.
Matrix `A` reduces the input to 16 values. Matrix `B` maps these values back to the output size.
The layer adds this correction to the original output.

```text
scale = alpha / rank = 32 / 16 = 2
output = original_projection(x) + 2 × B(A(x))
```

Matrix `B` starts at zero, so the initial correction is zero.
During training, the adapter applies dropout with probability 0.1 between the two matrices.
The training code calculates the cross-entropy loss for each labeled pixel.
It uses the resulting gradients to update the adapters and decoder.

During prediction, the program loads the learned matrices from the checkpoint and turns off dropout.
The adapters still apply their corrections. The decoder uses the resulting features to score road and background.

### From the image to the road mask

The [prediction pipeline](../src/roadseg/inference.py) uses the image dimensions from the checkpoint.

1. The program corrects the image orientation and converts the image to RGB.
2. It resizes the image to the input size in the checkpoint and normalizes the colors.
3. SegFormer produces background and road scores. Bilinear interpolation brings both score maps to the input size.
4. The program assigns 1 if the road score is higher. Otherwise, it assigns 0.
5. It restores the mask to the original image size with nearest-neighbor interpolation.

The program uses the binary mask for both outputs.
It adds a green tint to road pixels for the overlay. It reads the binary labels directly for the top view.

### From the mask to the top view

I used [inverse perspective mapping](../src/roadseg/projection.py) to show the road from above.
This step uses camera geometry and the predicted mask. It requires no additional model training.
The program starts with a 200 × 200 grid on a flat ground plane.
Each cell represents a position to the left or right of the camera and a distance ahead.
The top row is 50 metres ahead. The bottom row is 3 metres ahead.
The grid extends 10 metres to each side of the camera.

The program calculates where each ground position would appear in the image.
It rounds the image coordinates to the nearest pixel and copies that pixel’s label.
If the coordinates fall outside the image, the program marks the cell as invalid.
Black areas on the lower left and right show where the camera view is too narrow to cover the grid.
The camera settings are estimates. A hill or a change in camera tilt can move the road boundary in the top view.
Do not use this grid to measure distances or to control a vehicle.

## Worked example

The left panel shows the prediction for BDD100K image `7d06fefd-f7be05a6.jpg`.
The right panel shows the projected mask. The letters identify corresponding positions.

![Point A maps to the green road. Point B maps to background above a parked car. Point C lies outside the camera image.](figures/projection.png)

### How the model classified points A and B

This example uses a 288 × 160 model input and a 1280 × 720 camera image (width × height).
All coordinates start at zero. Each pair gives the column first and the row second.

| Point | Model pixel | Background score | Road score | Original image pixel | Grid cell | Result |
| --- | --- | ---: | ---: | --- | --- | --- |
| A | (174, 111) | −0.700 | 0.327 | (775, 500) | (110, 178) | Road |
| B | (144, 84) | 2.101 | −1.749 | (642, 380) | (100, 120) | Background |

The scores are logits. They can be negative.
At A, the road score is higher. The restored mask contains 1 at image pixel (775, 500).
At B, the background score is higher. The mask contains 0 at (642, 380).

### How the program filled grid cell A

The grid has 200 positions on each axis. The indices go from 0 to 199.
The horizontal position `x` goes from −10 to 10 metres. The forward distance `y` goes from 50 to 3 metres.
Cell (110, 178) is 1.06 metres to the right and 7.96 metres ahead.

The [camera settings](../src/roadseg/config.py) assume a height of 1.5 metres and a downward tilt of 0.05 radians.
The image center is (640, 360). The estimated focal length is 0.8 × 1280 = 1024 pixels.

```text
x = −10 + 20 × 110 / 199
y =  50 − 47 × 178 / 199
depth  = y × cos(0.05) + 1.5 × sin(0.05)
offset = 1.5 × cos(0.05) − y × sin(0.05)
column = 640 + 1024 × x / depth       ≈ 774.66
row    = 360 + 1024 × offset / depth  ≈ 500.40
```

The nearest pixel is (775, 500). The program copies its road label into cell (110, 178).
Python arrays use the row index first. Thus, `bev_mask[178, 110]` receives `mask[500, 775]`.

At B, the image shows a building. The grid copies the background label even if a road continues behind the parked car.
At C, cell (20, 188) projects outside the left edge of the image. The validity mask contains 0 there.

## Train the model

1. [Install the package](../README.md#run-a-prediction).
2. Get the [BDD100K 10K images and semantic segmentation labels](https://github.com/bdd100k/bdd100k/blob/master/doc/source/download.rst).
3. Arrange the files as shown below.

   ```text
   data/bdd100k_seg/bdd100k/seg/
     images/train/<name>.jpg
     images/val/<name>.jpg
     labels/train/<name>_train_id.png
     labels/val/<name>_train_id.png
   ```

   Each image needs a single-channel mask of the same size.
   Keep the training and validation images separate.
   If the data is elsewhere, set `ADAS_DATA_ROOT` to the directory that contains `images` and `labels`.

4. Start training in a new output directory.

   ```sh
   roadseg train --output-dir outputs/road
   ```

The first run downloads the base weights. The default input size is 512 × 512 pixels.
Reduce `--batch-size` if memory is limited. Set `--image-size HEIGHT WIDTH` to change the input size.

The [training loop](../src/roadseg/training.py) saves the settings in `config.json` and the scores in `training_results.json`.
It saves the checkpoint with the lowest validation loss as `best_checkpoint.pt`.
Use this file for [prediction](../README.md#run-a-prediction).

### Continue an interrupted run

Use the last complete epoch. The checkpoint restores the original settings, optimizer, learning rate schedule, and random state.

```sh
roadseg train --resume-from outputs/road/last_checkpoint.pt
```

### Evaluate a checkpoint

```sh
roadseg evaluate --checkpoint outputs/road/best_checkpoint.pt
```

The command reads the validation split. The JSON field `drivable_iou` gives the road intersection over union (IoU).
The [metric](../src/roadseg/metrics.py) counts pixels that both masks mark as road.
It divides this count by the number of pixels that either mask marks as road. It excludes unlabeled pixels.
Use a separate set of images for a final test. The validation images influence checkpoint selection.

## Use Python

Load the checkpoint once. Reuse the pipeline for each image.

```python
from PIL import Image
from roadseg.inference import InferencePipeline

pipeline = InferencePipeline("outputs/road/best_checkpoint.pt")
with Image.open("frame.jpg") as frame:
    result = pipeline.predict(frame)
mask = result["mask"]
bev_mask = result["bev_mask"]
valid = result["bev_valid"]
```

The pipeline also accepts an RGB array with data type `uint8` and shape `(height, width, 3)`.

## Prediction files

The [prediction command](../README.md#run-a-prediction) saves five files in `outputs/predictions/<image name>/` by default.
The Python result uses the file names without the `.png` extension as keys.

| File | Contents |
| --- | --- |
| `mask.png` | Road mask at the corrected image size |
| `overlay.png` | Camera image with the predicted road in green |
| `bev_mask.png` | Road mask in the top view |
| `bev_valid.png` | Cells that project inside the camera image |
| `bev_vis.png` | Green road, gray background, and black area outside the camera view |

Binary masks use 0 and 1 in Python. The PNG files use 0 and 255.
Use `bev_valid` to distinguish background from cells outside the image.

## Check the software

Install the development dependencies in the active environment. The tests run offline.

```sh
uv pip install -e '.[dev]'
pytest -q
ruff check src tests
ruff format --check src tests
mypy src
```

## References

- Xie et al. [SegFormer architecture](https://arxiv.org/abs/2105.15203).
- Hu et al. [Low-rank adaptation](https://arxiv.org/abs/2106.09685).
- Yu et al. [BDD100K dataset](https://arxiv.org/abs/1805.04687). The [data license](figures/BDD100K-LICENSE.rst) applies to the example image and labels.
