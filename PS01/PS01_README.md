# Problem Set 01: Pneumonia Classification Using a CNN

## Objective

The aim of this problem set was to classify paediatric chest X-ray images (ages 1 to 5) into two classes: **NORMAL** and **PNEUMONIA**. I used a Convolutional Neural Network (CNN) for this task.

## Dataset

The supplied ZIP file contains the original `train`, `val` and `test` folders. I kept these splits unchanged. The image counts found in the ZIP are:

| Split | NORMAL | PNEUMONIA | Total |
|---|---:|---:|---:|
| Train | 1,341 | 3,875 | 5,216 |
| Validation | 8 | 8 | 16 |
| Test | 234 | 390 | 624 |
| **Total** | **1,583** | **4,273** | **5,856** |

The assignment description mentions 5,863 images, but the ZIP file provided for this work contains 5,856 images in the expected folders. I checked the archive contents separately: the remaining entries were 9 folders and 4 hidden macOS metadata files. There were no other image files outside the expected folders. All 5,856 images were extracted and opened successfully. I could not determine why the assignment count is seven images higher, so this difference may need to be checked with the instructor.

The original image sizes ranged from 384 to 2,916 pixels in width and 127 to 2,713 pixels in height. Most images were grayscale (5,573); the other 283 were RGB images. All images were converted to grayscale before training. The duplicate check found no identical image files shared between the three splits.

The dataset is not included in this repository. The notebook reads the ZIP file from `My Drive/My_Assignment` in Google Drive.

## Approach and Methodology

First, I checked the class counts, image sizes and whether any images could not be opened. The training set contains many more pneumonia images than normal images, so I used class weights calculated from the training set to give more importance to the smaller class.

For preprocessing, I converted the images to grayscale, resized them to **150 × 150** pixels and scaled pixel values to the range 0 to 1. I applied small rotations, zooms and shifts to training images only. I did not use horizontal flipping because it would reverse the position of the heart in the X-ray.

The CNN has four convolutional and max-pooling blocks with 32, 64, 128 and 128 filters. These are followed by a flatten layer, a dense layer with 128 units, dropout (0.5) and a sigmoid output layer. I trained it with the Adam optimizer (learning rate 0.0005) and binary cross-entropy loss.

The run completed the full 20 epochs. The learning rate was reduced once, at epoch 13. The lowest validation loss was at epoch 19, so the notebook restored the weights from that epoch. The test set was used only for the final evaluation. The prediction threshold was 0.5, with PNEUMONIA treated as the positive class.

## Findings

The model achieved **87.50% accuracy** on the test set (546 correct predictions out of 624). The majority-class baseline, which always predicts PNEUMONIA, is 62.50%.

| Class | Precision | Recall | F1-score |
|---|---:|---:|---:|
| NORMAL | 0.9588 | 0.6966 | 0.8069 |
| PNEUMONIA | 0.8436 | 0.9821 | 0.9076 |

The confusion matrix was:

| Actual class | Predicted NORMAL | Predicted PNEUMONIA |
|---|---:|---:|
| NORMAL | 163 | 71 |
| PNEUMONIA | 7 | 383 |

The model identified 383 of the 390 pneumonia images and missed 7. However, it also classified 71 of the 234 normal images as pneumonia. This is the main weakness in the result: the model detected most pneumonia cases, but it also produced a noticeable number of false alarms for normal images. The balanced accuracy was 0.8393.

Training accuracy reached 97.58%. Validation accuracy changed quite a lot during training, from 62.5% to 100%. The validation folder has only 16 images, so one image changes its accuracy by 6.25 percentage points. For this reason, the 100% validation score at epoch 19 should not be taken as a reliable estimate of performance. The test accuracy of 87.50% gives a more useful result for this run.

## Limitations

- The validation set has only 16 images, which makes validation results unstable and model selection less reliable.
- Resizing every image to a square 150 × 150 shape may change its proportions and remove some fine details.
- The duplicate check finds identical files, but it cannot confirm whether images from the same patient appear in different splits.
- The images are from one dataset of young children. The model has not been tested on images from other hospitals or age groups.
- This is an academic project, not a medical diagnostic system.

## Conclusion

The CNN achieved 87.50% test accuracy and found most of the pneumonia images. It missed 7 pneumonia cases, but it also labelled 71 normal images as pneumonia. The small validation set makes the training results less dependable, so the test result is more useful when judging this model. A larger validation set and testing a pretrained CNN would be reasonable next steps. The model should not be used to make medical decisions.

## How to Run

1. Upload `Problem_Set_01_CNN.ipynb` to Google Colab.
2. Place the dataset ZIP file in `My Drive/My_Assignment` in Google Drive.
3. Select a GPU runtime (T4 GPU, if available).
4. Choose **Runtime → Run all** and allow the notebook to access Google Drive.
