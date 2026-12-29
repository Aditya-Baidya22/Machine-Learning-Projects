# Problem Set 01: Pneumonia Classification Using a CNN

## Objective

In this problem set, I built a Convolutional Neural Network (CNN) to classify paediatric chest X-ray images as NORMAL or PNEUMONIA. The images are anterior-posterior chest X-rays of children aged 1 to 5. The code is in `Problem_Set_01_CNN.ipynb`.

## Dataset

The ZIP file has three folders, `train`, `val` and `test`, and I kept these splits as they were given.

The training set has 5,216 images (1,341 NORMAL and 3,875 PNEUMONIA). The validation set has only 16 images (8 of each class). The test set has 624 images (234 NORMAL and 390 PNEUMONIA). In total, there are 5,856 images, of which 1,583 are NORMAL and 4,273 are PNEUMONIA.

The assignment mentions 5,863 images, which is 7 more than I found. I checked the contents of the ZIP file separately. Apart from the 5,856 images, it only had 9 folders and 4 hidden macOS metadata files. There were no other image files outside the expected folders. All 5,856 images were extracted and opened successfully. I could not find out why the numbers are different, so this may need to be checked with the instructor.

The image widths ranged from 384 to 2,916 pixels and the heights ranged from 127 to 2,713 pixels. There were 5,573 grayscale images and 283 RGB images. I also checked for identical image files shared between the three splits and found none.

The dataset is not included in this repository. The notebook reads the ZIP file from `My Drive/My_Assignment` in Google Drive.

## Approach and Methodology

### Preprocessing

First, I checked the class counts, the image sizes and whether every image could be opened. I then converted all images to grayscale, resized them to 150 × 150 pixels and scaled the pixel values to between 0 and 1.

For data augmentation, I applied small rotations, zooms and shifts to the training images only. I did not flip the images horizontally because this would move the heart to the wrong side.

The training set has many more PNEUMONIA images than NORMAL images. To handle this, I used class weights calculated from the training set, which give more importance to the NORMAL class.

### CNN Model

The model has four convolution and max-pooling blocks with 32, 64, 128 and 128 filters. These are followed by a flatten layer, a dense layer with 128 units, dropout (0.5) and a sigmoid output layer.

### Training and Evaluation

I used the Adam optimizer with a learning rate of 0.0005 and binary cross-entropy loss. The maximum number of epochs was 20. I used early stopping based on validation loss, and the learning rate was reduced when the training loss stopped improving.

The training ran for all 20 epochs, and the learning rate was reduced once, at epoch 13. The lowest validation loss was at epoch 19, so the weights from that epoch were restored.

The test set was used only for the final evaluation. I used a threshold of 0.5 and treated PNEUMONIA as the positive class. I measured accuracy, precision, recall, F1-score and the confusion matrix. The training and validation accuracy and loss graphs are in the notebook.

## Findings

### Test Results

The model got 87.50% accuracy on the test set, with 546 correct predictions out of 624. A baseline that always predicts PNEUMONIA would get 62.50% accuracy. The balanced accuracy of the model was 0.8393.

For the PNEUMONIA class, the precision was 0.8436, the recall was 0.9821 and the F1-score was 0.9076. For the NORMAL class, the precision was 0.9588, the recall was 0.6966 and the F1-score was 0.8069.

### Confusion Matrix

Out of 390 pneumonia images, the model classified 383 correctly and missed 7. Out of 234 normal images, it classified 163 correctly and labelled 71 as pneumonia.

This shows that the model is good at finding pneumonia cases, but it gives quite a few false alarms for normal images. This is the main weakness of the model.

### Training and Validation

Training accuracy reached 97.58% by the last epoch. Validation accuracy changed a lot during training, from 62.5% to 100%. Since there are only 16 validation images, one image changes the accuracy by 6.25 percentage points. So the 100% validation accuracy at epoch 19 is not a reliable measure of performance. The test accuracy of 87.50% is more useful for judging this model.

## Limitations

- The validation set has only 16 images, so the validation results are unstable and choosing the best model is less reliable.
- Resizing every image to 150 × 150 may change its proportions and remove some fine details.
- The duplicate check only finds identical files. It cannot confirm whether images of the same patient are in different splits.
- All images come from one dataset of young children. The model has not been tested on other hospitals or age groups.
- This is an academic project and not a medical diagnostic system.

## Conclusion

The CNN achieved 87.50% test accuracy and found most of the pneumonia cases, missing only 7. However, it also labelled 71 normal images as pneumonia. As next steps, a larger validation set and a pretrained CNN could be tried. This model should not be used to make medical decisions.
