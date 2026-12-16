# model_artifacts/

This folder stands in for the notebook's `BASE_DIR = /content/drive/MyDrive/QCNN_Thesis`.
Copy the **contents** of that Drive folder here, without renaming anything. The app reads the same paths the notebook writes:

```
model_artifacts/
├── BloodMNIST/
│   ├── bloodmnist_70_30_split.npz            # CELL 6/7: test images for the input picker
│   ├── bloodmnist_labels.json                # CELL 6/7: class names
│   ├── QSwin-ring_Classifier/
│   │   ├── bloodmnist_qswin-ring_best.pth    # CELL 13: checkpoint (included; used automatically)
│   │   ├── bloodmnist_qswin-ring_results.json      # CELL 17: comparison table
│   │   ├── bloodmnist_qswin-ring_predictions.npz   # CELL 16: confusion matrix + parity test
│   │   └── bloodmnist_qswin-ring_history.csv       # CELL 14: training curve
│   ├── QSwin-grid_Classifier/
│   │   └── bloodmnist_qswin-grid_best.pth    # included (all 10 QSwin checkpoints are)
│   ├── SwinTransformer_Classifier/ ...       # only *_results.json / *_predictions.npz are used
│   ├── UNet_Classifier/ ...
│   └── ...
├── BreastMNIST/ ...
├── DermaMNIST/ ...
├── PneumoniaMNIST/ ...
└── RetinaMNIST/ ...
```

Every file is optional. Without it, the app shows what's missing instead of making something up:

| Missing | Effect |
|---|---|
| `*_best.pth` | That dataset / variant runs with random weights (and the app says so) |
| `*_results.json` next to a checkpoint | Saved metrics can't be confirmed to belong to that checkpoint; the app matches them by best epoch and validation loss and warns when they differ |
| `*_split.npz` | No test-set picker; upload an image instead |
| `*_labels.json` | Class names come from `medmnist.INFO`, the source CELL 6 used |
| `*_results.json` | The comparison falls back to the values printed in the notebook; anything else is N/A |

You can also leave the folder where it is and point to it:
`QSWIN_BASE_DIR=/path/to/QCNN_Thesis`.
