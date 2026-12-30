# 53BP1 foci deep-learning model

Small U-Net (~0.5M parameters) that takes the whole image and outputs (1) a nuclei map and (2) a heatmap of 53BP1 foci.
Foci are then read off as peaks of the heatmap that fall inside nuclei.

## Run (Mac, Colab, or any machine with PyTorch)
    pip install torch scikit-image pillow numpy
    python prep_data.py "<path>/96h flash vs conv" data     # already done; data/ is included
    python train.py                                         # ~10-20 min on an M-series Mac
    python infer.py "<path>/96h flash vs conv" results      # counts + green-circle overlays

## Honest status
- The training labels are the classical script's detections (weak labels), not hand labels. The model learns to
  imitate the script; it is more consistent and can learn context, but it is not more "correct" until labels are corrected.
- To fix labels: look at results/*_overlay.png, then add edits/<image>.csv with lines `add,y,x` or `remove,y,x`
  (pixel coordinates). Retrain; train.py applies the edits automatically. ~50-100 corrected dots is a good start.
- Held-out images (about 1 in 5 per group) are never used in training. train.py prints precision/recall against
  the labels on them. Against script labels this measures agreement, not truth. Real accuracy needs hand counts on held-out images.
- This code was written and syntax/logic-checked in a workspace without PyTorch, so train.py has not been run end to end yet.
  If it errors, send me the traceback.

## Added: numpy_cnn.py (trained here, no PyTorch needed)
A 4-layer fully-convolutional network written in plain NumPy with hand-coded backprop (checked against numerical gradients).
Trained on 41 images, 12 held out (every 5th image per group). Detection cutoff 0.75 was picked on training images only.
Held-out agreement with the script's labels: precision 0.88, recall 0.90, F1 0.89; per-image count correlation r = 0.98.
This shows the learning pipeline works end to end. It agrees with the script, which is not the same as being correct:
real accuracy still needs hand-counted images. The PyTorch U-Net (train.py) is the main model to grow from here.
Run: python numpy_cnn.py   (about 5 minutes on 2 CPU cores)

## Added: tissue (mouse lung IHC, brightfield) -- read the caveats
Files: tissue_seg.py, tissue_prep.py, train_tissue.py, tissue_infer.py, tissue_per_image.csv, tissue_overlays/, tissue_data/.
Run from this folder:
    python tissue_prep.py "<path>/Tissue/IHC 3-4-25"     # nuclei + dark foci -> tissue_data/, tissue_overlays/, tissue_per_image.csv
    python train_tissue.py                                # U-Net on the weak tissue labels -> model_tissue.pt
    python tissue_infer.py "<path>/Tissue/IHC 3-4-25" results_tissue
What the tissue images are: 18 fields, 3 groups x 2 animals x 3 fields. The stain is nuclear 53BP1 (red-brown) with blue counterstain.
- 6 fields are 10x-like: nuclei can be found, foci cannot be resolved. The "fraction of red nuclei" is NOT a usable readout
  (the colour score has no two clear groups, and control came out highest), so no positivity numbers should be quoted.
- 12 fields are higher magnification and show dark dots (likely foci) inside nuclei. Those get a classical foci count.
- train_tissue.py / tissue_infer.py were compile-checked here but NOT run (no PyTorch in the build workspace). The train/test split
  holds out one whole animal per group, leaving only 9 training fields: treat any score as a smoke test, not a result.
- Weak labels again: the model learns the classical detector, so agreement is not accuracy. Zoom varies between fields, and the
  fixed-size detector counts differently at different zoom, so only compare fields at similar magnification.
- Proper tissue work needs hand-marked foci on a few fields and consistent imaging (same objective for every field).

## Added: hand counts with Fiji (real accuracy)
1. `python make_count_set.py` -> count_set/count_01.png ... (24 blind images) and count_key.csv (do not open yet).
2. In Fiji: open an image, Plugins > Analyze > Cell Counter > Cell Counter, Initialize, choose type 1, click every focus inside a nucleus,
   Save Markers (XML). Put the files in handcounts/ (names containing count_NN). A second person's files go in handcounts_B/.
3. `python handcount_eval.py` -> precision/recall/F1 of the script and U-Net against your counts on the 12 test images (hand_eval.csv).
4. `python handcount_finetune.py` -> fine-tunes model.pt on the 12 train-role hand counts (test images never trained on), writes model_hand.pt.
handcount_eval.py was tested here on synthetic Fiji XML (script scoring only). The U-Net parts and handcount_finetune.py need PyTorch and
have only been compile-checked, so send the traceback if anything fails.

## Update 2026-12-30: hand-count results
- handcounts/ = Sresta's 24 Fiji click files (all 24 count_NN.csv; X,Y columns). handcounts_B_claude/ = Claude's 12 test-image counts (second opinion, not ground truth; Claude saw group names).
- model.pt = U-Net retrained here on script labels (held-out F1 0.88 vs script labels). model_script.pt = copy of it. model_hand.pt = fine-tuned on the 12 hand-labelled training images.
- Against Sresta's clicks on the 12 test images (6 px): script P 0.92 R 0.82 F1 0.86; U-Net P 0.86 R 0.89 F1 0.88; fine-tuned U-Net P 0.77 R 0.91 F1 0.83; Claude vs Sresta F1 ~0.88.
- On the 12 train-role images the script scores F1 0.75 vs hand clicks (harder images).
- Earlier numpy_cnn results (results_numpy_cnn.txt, F1 0.62) are from the old NumPy network, not this U-Net.
