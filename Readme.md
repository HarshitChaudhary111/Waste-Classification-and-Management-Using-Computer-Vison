# Waste Image Classification with EfficientNet-B0

A computer vision project that classifies a waste item from a photo. The PyTorch training notebook fine-tunes EfficientNet-B0 on TrashNet, and the Streamlit app runs inference on CPU. Upload a JPG, JPEG, or PNG to see the predicted category, the scores for all six classes, and a disposal suggestion.

**Classes:** Cardboard · Glass · Metal · Paper · Plastic · Trash

[Run locally](#run-locally) · [Validation results](#validation-results) · [Training notebook](waste-classification-11.ipynb)

## Run locally

Use Python 3.12 and run these commands from the repository root. The app uses the included `Best_Waste_Model.pth` checkpoint, so you can run it without the training dataset.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install streamlit==1.56.0 Pillow==12.2.0
python -m streamlit run app.py
```

On macOS or Linux, activate the environment with `source .venv/bin/activate`. On macOS, omit the CPU index URL and install PyTorch from the default package index.

Open [localhost:8501](http://localhost:8501) and upload a photo of one item. On first launch, TorchVision may download the ImageNet initialization weights before the app loads its local checkpoint.

## Model and training

```mermaid
flowchart LR
    A["Uploaded photo"] --> B["RGB · 224 × 224 · ImageNet normalization"]
    B --> C["EfficientNet-B0"]
    C --> D["Predicted class and disposal suggestion"]
```

The [training notebook](waste-classification-11.ipynb) loads **2,527 TrashNet images** arranged in six class folders. It starts with ImageNet-pretrained weights and trains the last feature block and a new six-class classification head. The training run uses AdamW at a learning rate of `1e-4`, cross-entropy loss, a batch size of 32, and 10 epochs.

To rerun the experiment, attach the TrashNet dataset in Kaggle and run the notebook from top to bottom. For a local run, install `numpy`, `matplotlib`, and `scikit-learn` in the same environment, open the notebook in Jupyter, set `DATA_PATH` to the `dataset-resized` directory, and change the `/kaggle/working/` checkpoint paths to a writable local directory. The notebook uses CUDA when available.

## Validation results

The saved notebook run reached **84.19% validation accuracy** (426 of 506 images) and **81.85% macro F1** at epoch 10. Macro F1 and per-class recall were calculated from the notebook's saved confusion matrix.

| Class | Correct / validation images | Recall |
| --- | ---: | ---: |
| Cardboard | 75 / 85 | 88.24% |
| Glass | 87 / 102 | 85.29% |
| Metal | 63 / 76 | 82.89% |
| Paper | 115 / 124 | 92.74% |
| Plastic | 70 / 88 | 79.55% |
| Trash | 16 / 31 | 51.61% |

Trash had the lowest recall. Glass was the most frequent incorrect prediction for plastic, accounting for 11 of the 18 plastic errors.

### Evaluation limits

- The notebook uses one unseeded 80/20 train–validation split. Scores can vary across runs, and performance on an independent test set is still unmeasured.
- The Streamlit app loads `Best_Waste_Model.pth`, which differs from `best_model.pth`. The table describes the saved notebook run. The app checkpoint needs its own evaluation.
- The classifier returns one label from six classes for every image. Photos with multiple items or unfamiliar objects can produce misleading scores. Disposal suggestions are general and may differ from local recycling rules.

## Repository guide

| File | Purpose |
| --- | --- |
| [`app.py`](app.py) | Streamlit upload interface, preprocessing, and CPU inference |
| [`waste-classification-11.ipynb`](waste-classification-11.ipynb) | Training loop, validation curves, and confusion matrix |
| [`Best_Waste_Model.pth`](Best_Waste_Model.pth) | Checkpoint loaded by the Streamlit app |
| [`best_model.pth`](best_model.pth) | Checkpoint with the filename used by the notebook's best-validation save step |
| [`Download_Taco_Dataset.py`](Download_Taco_Dataset.py) and [`fix_annonation.py`](fix_annonation.py) | Dataset preparation scripts for the TACO exploration |

## Next experiments

- Evaluate a single documented app checkpoint on a fixed, deduplicated train/validation/test split.
- Compare class-weighted loss and training-time augmentation against the current training recipe, tracking trash recall and plastic-to-glass errors.
- Measure generalization on a separate set of phone photos with varied lighting and backgrounds.
