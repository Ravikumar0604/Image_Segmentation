# Image_Segmentation

# RMDS Semantic Segmentation Assignment

This project implements a semantic-segmentation workflow for four target
object classes---**person, car, chair, and clock**---plus the
**background** class.

The main implementation is provided in `ravikumar.ipynb`.

## Project overview

The notebook covers:

1.  Loading a COCO-format dataset, including polygon and RLE
    segmentation annotations.
2.  Mapping the original 24 source categories to five classes:
    -   `0` --- background
    -   `1` --- person
    -   `2` --- car
    -   `3` --- chair
    -   `4` --- clock
3.  Creating stratified training, validation, and test splits. Images
    containing the minority `clock` class are split separately to help
    preserve clock examples in each subset.
4.  Exploring and visualising the dataset and sample masks.
5.  Training and evaluating U-Net models with a ResNet-34 encoder.
6.  Comparing the U-Net results with a fine-tuned SegFormer-B0 model
    pretrained on ADE20K.
7.  Running ablation experiments for loss function, clock-class
    oversampling, and encoder pretraining.
8.  Evaluating predictions with per-class Intersection over Union (IoU),
    Dice score, mean IoU, and a confusion matrix.
9.  Visualising predictions on held-out test images and evaluating
    optional Gemini-generated images.

## Models and experiments

### U-Net with ResNet-34

The notebook trains four U-Net experiment configurations:

  -----------------------------------------------------------------------
  Run               Loss              Sampler           Encoder
                                                        initialisation
  ----------------- ----------------- ----------------- -----------------
  A                 Plain             Random            ImageNet
                    cross-entropy                       pretrained

  B                 Weighted          Random            ImageNet
                    cross-entropy +                     pretrained
                    Dice                                

  C                 Weighted          Clock             ImageNet
                    cross-entropy +   oversampling      pretrained
                    Dice                                

  D                 Weighted          Clock             From scratch
                    cross-entropy +   oversampling      
                    Dice                                
  -----------------------------------------------------------------------

These runs are designed to examine the effect of the loss function (A
vs. B), clock-class oversampling (B vs. C), and encoder pretraining (C
vs. D).

### SegFormer comparison

A SegFormer-B0 model pretrained on ADE20K is fine-tuned as a comparison
architecture.

## Requirements

The notebook installs the following project-specific packages:

-   `pycocotools`
-   `segmentation-models-pytorch`
-   `albumentations`
-   `transformers`
-   `timm`

It also uses common Python data-science and deep-learning libraries,
including PyTorch, NumPy, pandas, Matplotlib, and Pillow.

The notebook is written for a Google Colab-style environment and uses
`/content/` paths. A GPU runtime is recommended for model training.

## Dataset setup

1.  Open `ravikumar.ipynb` in Google Colab (or adapt its paths for your
    own environment).
2.  Upload the dataset ZIP file to the Colab session's `/content/`
    directory.
3.  Run the setup and package-installation cells.
4.  Run the dataset-unpacking cell. It automatically selects a ZIP file
    found in `/content/` and extracts it to `/content/data/`.
5.  The notebook expects the extracted dataset to contain:
    -   `images/` --- image files
    -   `annotations.json` --- COCO-format annotations

The notebook then uses `/content/data/images` and
`/content/data/annotations.json`.

**Important:** The dataset ZIP is not included in this repository by the
notebook itself. Make sure you have access to the correct dataset before
running the full workflow.

## How to run

1.  Start a Google Colab notebook runtime. A GPU runtime is recommended.
2.  Upload `ravikumar.ipynb` and the dataset ZIP.
3.  Run the notebook cells in order, from top to bottom.
4.  If imports fail immediately after package installation, restart the
    runtime and run the notebook again, as noted in the notebook.
5.  Review the generated dataset visualisations, training results, and
    test metrics.

For the optional Gemini-image evaluation:

1.  Create `/content/gemini_test/` in the Colab session.
2.  Upload the 10 generated test images into that folder.
3.  Run the final evaluation cell.
4.  The notebook writes the prompt used to generate the images to
    `outputs/gemini_prompt.txt` for reuse.

## Outputs

The notebook creates an `outputs/` directory containing evaluation
results and figures. Files explicitly saved by the notebook include:

-   `outputs/test_metrics.csv` --- test-set metric summary
-   `outputs/gemini_prompt.txt` --- prompt for the optional
    Gemini-generated image evaluation
-   `outputs/figures/sanity_samples.png` --- sample images and masks
-   `outputs/figures/per_class_iou.png` --- per-class IoU visualisation
-   `outputs/figures/confusion_best.png` --- confusion matrix
-   `outputs/figures/training_curves.png` --- training curves
-   `outputs/figures/qualitative_test.png` --- qualitative predictions
    on held-out test images
-   `outputs/figures/qualitative_gemini.png` --- qualitative predictions
    on Gemini-generated images, when that optional evaluation is run

The notebook may display additional plots during execution.

## Evaluation metrics

The notebook uses:

-   **IoU (Intersection over Union):** overlap between predicted and
    ground-truth pixels for a class.
-   **Dice score:** another measure of segmentation overlap.
-   **Mean IoU:** average IoU across the evaluated classes.
-   **Confusion matrix:** summary of pixel-level class prediction
    errors.

See the notebook's metric and test-evaluation sections for the
implementation and reported values.

## Notes

-   The `clock` class is a minority class in the dataset (the notebook
    notes 48 clock-containing images out of 700), so the split strategy
    and oversampling experiment focus on retaining and learning this
    class.
-   The notebook expects the target class names to be present in the
    COCO category annotations.
-   Run cells in order because later sections depend on variables,
    datasets, and models created earlier.
-   Actual performance metrics depend on the dataset, runtime, training
    execution, and model checkpoints; they are not specified in this
    README.
