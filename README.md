# RadiaSense

RadiaSense is a chest X-ray screening demo. It says whether an image looks normal or abnormal and shows a heatmap of the area that affected the result.

live demo:https://radiasense-nqdtyrjyu6hybvfh8e2lu3.streamlit.app/

**This is a student project, not a medical device. Do not use it for any health decision.**

## What it does
- Reads X-ray images (jpg or png), converts them to 64 x 64 grey images
- Trains Logistic Regression and Random Forest, and keeps the one that finds more abnormal cases
- Uses class weights in case there are fewer abnormal images
- Shows an occlusion heatmap: it replaces small squares of the image with the average image and checks how much the result changes
- Streamlit app to upload an image or generate a sample

## How to run
```
pip install -r requirements.txt
python train.py
streamlit run app.py
```

To use real images, make a `data` folder next to `train.py` with one folder per class:
```
data/
  normal/      (or NORMAL)
  abnormal/    (or PNEUMONIA)
```
Without a `data` folder, the code makes fake X-ray images so it still runs. Public chest X-ray datasets are available on Kaggle. Keep `data` out of GitHub (it is large) and train on your own computer or Colab.

## Files
- `train.py` - data loading, fake image maker, training, heatmap
- `app.py` - Streamlit app
- `requirements.txt` - required libraries

## Results
Tested on 450 fake images (about half abnormal). Logistic Regression was selected.

| Metric | Result |
|---|---|
| Accuracy | 90.67% |
| Abnormal found (recall) | 87.39% |
| Precision | 93.27% |
| Missed abnormal | 28 |
| False alarms | 14 |

Note: these are computer drawn images, not real X-rays, so the numbers say nothing about real medical performance.

## Limits and future improvements
- Uses basic machine learning on pixels, not a deep CNN
- Heatmap is an occlusion map, not Grad-CAM
- Only normal vs abnormal, no multi-label or segmentation
- Next steps: ResNet transfer learning with PyTorch, Grad-CAM, a real dataset (NIH ChestX-ray14), report generation
