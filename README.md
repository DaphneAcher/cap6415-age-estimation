# Generative Prompt Age Estimation

CAP6415 — Graduate Computer Vision | Florida Atlantic University

## Overview

This project estimates the age specified in a generative image prompt from its resulting portrait. The task is regression: output a continuous age for each image. The competition metric is root mean squared error (RMSE), where lower is better.

**Submitted approach:** DINOv2 ViT-L/14 (frozen) at 630 × 630 pixels, horizontal-flip test-time augmentation, L2-normalized CLS embeddings, and an RBF support vector regressor.

| Result | RMSE |
|---|---:|
| Mean-age baseline (local validation) | 29.0920 |
| Final single-model development validation | 5.3029 |
| Best experimental ensemble (not submitted) | 5.2756 |
| Public leaderboard (reported Dec 8, 2026) | **5.26** |

Reported public rank: 14 of 30 at the time of submission. The final single model reduced development-validation RMSE by **81.77%** relative to the mean baseline. Public and local scores are from different samples, and no private leaderboard result is reported here.

## Repository contents

- `Final_Solution.ipynb`: streamlined end-to-end reconstruction of the submitted method, including optional reuse of the original fitted SVR.
- `Age_Estimation_Experiments.ipynb`: historical development code and selected original aggregate outputs; not intended for a sequential run-all.
- `experiment_results.csv`: comparison of completed experiments.
- `requirements.txt`: dependencies (original exact package versions were not recorded).

## Dataset and evaluation

The competition provides 424 labeled training images (`Image`, `Age`; ages 4–103) and 96 test filenames. The original archive includes the 48 public test images; the separately released archive supplies the remaining 48. Training data were split into 339 training and 85 development-validation examples using scikit-learn `train_test_split(test_size=0.2, random_state=42)`. The mean-age baseline predicts the mean of the training split for every validation image.

RMSE = sqrt(mean((predicted_age − target_age)²)). Hyperparameters are selected using five-fold cross-validation inside the training partition; model variants are compared on the 85 validation examples. Since the validation partition was reused for model selection, its score should be treated as a development estimate, not an unbiased final test result. After selecting the final architecture and parameters, the regressor is refit on all 424 labeled images. No private or public test labels are used for training.

## Final architecture

```mermaid
flowchart TD
    A[RGB portrait] --> B[Resize 630 × 630 + ImageNet normalization]
    B --> C[Original image]
    B --> D[Horizontal flip]
    C --> E[Frozen DINOv2 ViT-L/14]
    D --> E
    E --> F[Average CLS embeddings]
    F --> G[L2 normalization: 1024 features]
    G --> H[RBF SVR]
    H --> I[Continuous age prediction]
```

DINOv2 provides transferable visual features without training a large neural network from scratch on only 424 images. The Large model gave lower validation error than the Base model. Increasing the input resolution from 448 to 630 improved the Large SVR result from 5.4120 to 5.3029. The 630 resolution is divisible by the 14-pixel patch size. Flip averaging reduces sensitivity to horizontal orientation. The RBF kernel captures nonlinear relationships between embeddings and ages; normalization makes embedding magnitudes consistent.

### Hyperparameters

| Parameter | Value |
|---|---|
| Backbone | `dinov2_vitl14`, official pretrained weights |
| Backbone mode | frozen, eval, inference mode |
| Resize | 630 × 630 |
| ImageNet mean | [0.485, 0.456, 0.406] |
| ImageNet std | [0.229, 0.224, 0.225] |
| Embedding dimension | 1024 |
| Extraction batch size | 1 |
| SVR kernel | RBF |
| C | 100 |
| gamma | 0.5 |
| epsilon | 0.5 |
| CV | 5-fold, shuffled, seed 42 |

The grid included C = [10, 30, 100, 300], gamma = [0.1, 0.5, 1, 2, 5], epsilon = [0.5, 1, 2]. Selection used negative mean squared error; reporting uses RMSE.

## Experiment progression

| Method | Input | Local validation RMSE |
|---|---:|---:|
| Mean age baseline | — | 29.0920 |
| Frozen ResNet18 | 224 | 12.5587 |
| Fine-tuned ResNet18 | 224 | 7.9666 |
| Fine-tuned ResNet18 + flip TTA | 224 | 7.9628 |
| SE-ResNeXt50 age estimator | 224 | 14.7684 |
| SE-ResNeXt50 + linear calibration | 224 | 14.2702 |
| DINOv2 Base + Ridge | 224 | 6.8821 |
| DINOv2 Base + SVR | 224 | 6.4050 |
| DINOv2 Base + KRR | 224 | 6.3917 |
| DINOv2 Base + KRR | 448 | 6.1858 |
| DINOv2 Base + SVR | 448 | 6.0778 |
| Base multi-resolution features + SVR | 224/448 | 6.1973 |
| Base multi-resolution features + KRR | 224/448 | 6.2227 |
| Base four-model prediction ensemble | 224/448 | 6.1372 |
| DINOv2 Large + KRR | 448 | 5.7026 |
| DINOv2 Large + SVR | 448 | 5.4120 |
| DINOv2 Large + SVR (submitted method) | 630 | 5.3029 |
| Large prediction ensemble | 448/630 | 5.3408 |
| Large CLS + pooled patches + SVR | 630 | 5.6556 |
| 90% Large 630 SVR + 10% ResNet18 | 630/224 | 5.2756 |

The ResNet18 experiment trained a replacement linear head, then unfroze the final residual block with a smaller learning rate. A separate pretrained age-estimation network and its calibration performed worse on the generative-prompt target. DINOv2 features with ridge, kernel ridge, and SVR were more successful. Multi-resolution fusion and global/patch pooling did not improve on the selected model. A small ResNet ensemble improved validation RMSE by only 0.51%; the submitted single model was retained to avoid additional complexity and uncertain generalization. PLS and DINOv2 Giant were proposed but not completed because a working GPU runtime could not be allocated; they are not reported as successful experiments.

## Reproduction in Google Colab

1. Obtain the original competition dataset and separately released test set through authorized course access. Do not redistribute them.
2. Open `Final_Solution.ipynb` in Colab. Select a GPU runtime and confirm `torch.cuda.is_available()` is true. The original run used GPU inference; a working CUDA runtime is required by the cleaned notebook.
3. Upload `cap6415-competition-generative-prompt-age-estimation.zip` and `GenerativePromptAgeEstimation-testset.zip` to `/content`. The first can also have a browser-added numeric suffix.
4. The notebook uses the installed Colab PyTorch/torchvision stack. If dependencies are missing, install compatible packages from `requirements.txt`. Internet access is needed for the official DINOv2 Hub weights.
5. Run the notebook in order. By default, it recreates the development split, extracts features, repeats the grid search, prints validation RMSE, and refits on all 424 training images. Set `RUN_GRID_SEARCH=False` to train using the recorded parameters instead.
6. Alternatively, upload the original `final_svr.joblib` from the local model backup and set `REUSE_SAVED_MODEL=True` before running. This skips training and uses the original estimator with the same DINOv2 feature extraction. Only load trusted joblib files.
7. The final cells create `reproduced_submission.csv`, verify 96 unique filenames in the sample CSV order and finite predictions, and download it. The original submission used continuous, unrounded predictions.

### Reproducibility notes

The original run saved `final_svr.joblib`, `dino_large_630_svr.joblib`, and `dino_submission.csv`. Keep these separately; competition data and prediction files are not distributed here. If course rules allow distributing model weights, the original fitted regressor can be added to a restricted course repository for easier reproduction. The original notebook used the DINOv2 Hub `main` branch and did not record a Git commit or exact package versions, so bitwise-identical results are not guaranteed on different environments. The cleaned notebook was reconstructed from the successful notebook and statically checked, but it has not been rerun end-to-end due to the loss of GPU access. Historical experiment cells include interactive execution order and checkpoint dependencies; use the streamlined notebook for the final method.

## References and external resources

- Oquab et al., *DINOv2: Learning Robust Visual Features without Supervision* — https://arxiv.org/abs/2304.07193
- Official DINOv2 implementation and pretrained weights — https://github.com/facebookresearch/dinov2
- scikit-learn SVR — https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVR.html
- scikit-learn GridSearchCV — https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GridSearchCV.html
- Torchvision ResNet18 — https://pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html
- Age-estimation checkpoint used in rejected experiment — https://huggingface.co/public-data/yu4u-age-estimation-pytorch
- Competition — https://www.kaggle.com/competitions/cap6415-competition-generative-prompt-age-estimation
