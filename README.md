# U-Net Pedestrian Segmentation

## Student Information
- Student: Belek Alisherov
- Student ID: 55879
- Course: Deep Learning
- Assignment: Lab 4

## Project Overview
This project implements a U-Net deep learning model for binary semantic segmentation of pedestrians in street images using TensorFlow and Keras.

## Dataset
- Penn-Fudan Pedestrian Dataset
- Total images: 170
- Training images: 118
- Validation images: 26
- Testing images: 26
- Input resolution: 128 × 128 RGB
- Classes: Background and Pedestrian

## Model Architecture
- U-Net encoder-decoder architecture
- Skip connections
- Sigmoid output activation
- Total model parameters: 7,760,097
- Optimizer: Adam
- Loss: Binary Cross-Entropy combined with Dice Loss

## Model Performance

| Metric | Test Result |
|---|---:|
| Pixel Accuracy | 90.14% |
| Dice Score | 66.75% |
| Intersection over Union | 51.35% |
| Training Time | 117.62 seconds |
| Completed Epochs | 24 |

## Live Application

https://unet-pedestrian-belek.streamlit.app/

## Application Features
- Five built-in test images
- Custom image upload
- Ground truth visualization for sample images
- Predicted binary segmentation masks
- Green segmentation overlays
- Adjustable segmentation threshold
- Dice and IoU calculation for labeled samples
- Training and evaluation graphs

## Application Testing

All five built-in test images and an external uploaded image were successfully processed.

| Sample | Dice Score | IoU |
|---|---:|---:|
| 1 | 0.6400 | 0.4706 |
| 2 | 0.5398 | 0.3697 |
| 3 | 0.7933 | 0.6575 |
| 4 | 0.6373 | 0.4677 |
| 5 | 0.5882 | 0.4166 |

## Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Limitations
- Limited training dataset.
- Low image resolution may reduce boundary accuracy.
- Small or overlapping pedestrians may be missed.
- Background regions may occasionally be incorrectly segmented.

Future improvements include larger datasets, data augmentation and higher input resolution.

## References
- Penn-Fudan Dataset: https://www.cis.upenn.edu/~jshi/ped_html/
- U-Net: https://arxiv.org/abs/1505.04597
- TensorFlow: https://www.tensorflow.org/

## Conclusion
The U-Net model was successfully trained, evaluated and deployed as an interactive Streamlit application. The project demonstrates binary semantic segmentation of pedestrians and provides visual and quantitative evaluation results.

This application is intended for educational purposes.
