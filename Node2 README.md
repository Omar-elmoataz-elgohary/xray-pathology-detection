%%{init: {'theme': 'dark', 'themeVariables': {'primaryColor': '#262626', 'primaryTextColor': '#f3f4f6', 'primaryBorderColor': '#6b7280', 'lineColor': '#9ca3af', 'secondaryColor': '#1f2937', 'tertiaryColor': '#111827'}}}%%
flowchart TD
    %% Input & Shared Preprocessing (dataset.py)
    Input([X-Ray Images & CSV Splits]) --> Preproc[dataset.py: XRayDataset]
    Preproc --> Pad[Resize & PadIfNeeded to 512 x 512]
    Pad --> Norm[Normalization + 3-Channel Tensor]

    %% Branching by Split Mode
    Norm -->|is_train = True| Aug[Train Augmentations: Rotate ±15° & Flip]
    Norm -->|is_train = False| Det[Deterministic Val / Test Transform]

    %% Training Pipeline (2_train_classifier.py)
    Aug --> Model[2_train_classifier.py: ConvNeXt-Tiny in12k_ft_in1k]
    Model --> Loss[Weighted BCE pos_weight = 4.49 + CUDA AMP]
    Loss --> PhaseA[Phase A Epochs 1–3: Frozen Backbone Head Warmup]
    PhaseA --> PhaseB[Phase B Epochs 4–20: Full Backbone Fine-Tuning]

    %% Validation & Checkpoint Saving
    PhaseB --> ValLoop[Per-Epoch Validation Loop]
    Det -->|splits/val.csv| ValLoop
    ValLoop --> BestCkpt[Save Best Checkpoint: weights/convnext_tiny_best.pth]

    %% Evaluation & Export Pipeline (3_evaluate_node2.py)
    BestCkpt --> EvalEngine[3_evaluate_node2.py: Deterministic Inference]
    Det -->|splits/val.csv & test.csv| EvalEngine

    EvalEngine --> Sigmoid[Sigmoid Probabilities & Threshold 0.50 Metrics]
    Sigmoid --> ValOut[predictions/node2_val_preds.csv]
    Sigmoid --> TestOut[predictions/node2_test_preds.csv]
    Sigmoid --> Metrics[Val AUROC: 0.9717 | Locked Test AUROC: 0.9522]

    %% Styling matching reference diagram
    classDef blueNode fill:#dbeafe,stroke:#93c5fd,color:#0f172a,stroke-width:1.5px;
    classDef greenNode fill:#dcfce7,stroke:#86efac,color:#0f172a,stroke-width:1.5px;
    classDef darkNode fill:#222222,stroke:#666666,color:#f3f4f6,stroke-width:1px;

    class Input,EvalEngine blueNode;
    class PhaseB,BestCkpt,Metrics greenNode;
    class Preproc,Pad,Norm,Aug,Det,Model,Loss,PhaseA,ValLoop,Sigmoid,ValOut,TestOut darkNode;
