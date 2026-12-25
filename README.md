# Far-Field Automatic Speech Recognition (ASR) with CHiME-6

An experimental far-field speech recognition pipeline built around **OpenAI Whisper-Tiny**, multi-channel microphone audio, and the **CHiME-6** corpus. This project investigates spatial audio processing and training-data strategies for speech recorded in real domestic environments, where reverberation, background noise, speaker movement, and microphone distance make transcription difficult.

> **Research notebook:** [Far_Field_ASR_Advanced_ipymb_clean.ipynb](./Far_Field_ASR_Advanced_ipymb_clean.ipynb)
> Designed primarily for Google Colab with Google Drive storage and a GPU runtime.

## 1. Project objectives

The notebook implements an experimental end-to-end workflow to:
- Audit CHiME-6 transcription metadata, sessions, speakers, and audio availability.
- Separate training/validation material from the held-out test session to reduce data leakage.
- Inspect audio and transcript quality before building training manifests.
- Compare single-channel audio with multi-channel GCC-PHAT beamforming variants.
- Establish a zero-shot Whisper-Tiny baseline.
- Compare fine-tuning configurations and training strategies.
- Evaluate final systems on held-out CHiME-6 Test S06.
- Analyze recognition errors and generate research figures/reports.
- Provide an interactive Gradio demonstration.

## 2. Methods and pipeline

### 2.1 Dataset audit and leakage control

The notebook searches for the CHiME-6 source archives and audits transcription metadata to build a session-level inventory. It records session IDs, speaker IDs, recording locations, utterance counts, and duration-filtered utterances. The workflow keeps source archives read-only and separates working files, caches, manifests, checkpoints, logs, figures, and final model artifacts. S06 is reserved for final testing rather than model selection.

### 2.2 Audio quality inspection and segmentation

Audio and transcript metadata are inspected before the final manifest is prepared. The notebook applies duration checks and creates audio segments for model input. Audio is converted/cached as mono WAV at **16 kHz** for the Whisper pipeline. Persistent Google Drive storage is used for reusable extracted assets and checkpoints, while temporary processing can use Colab local storage.

### 2.3 Multi-channel signal processing

The project investigates multi-channel microphone signals using GCC-PHAT-based time-delay estimation and beamforming:
- **Single-channel reference:** one microphone channel without multi-channel combination.
- **Standard GCC-PHAT / Delay-and-Sum (DAS):** estimate relative channel delays, align signals, and combine them.
- **Quality-Weighted GCC-PHAT (QW-GCC-PHAT / QW-DAS):** use estimated cross-correlation peak quality to weight channel contributions.

The notebook includes GCC-PHAT calibration/configuration and comparisons of signal-processing variants. The Gradio demo also includes a four-channel QW-GCC-PHAT beamforming implementation.

### 2.4 Whisper-Tiny baseline and fine-tuning

The ASR backbone is **Whisper-Tiny** from Hugging Face (`openai/whisper-tiny`). The notebook evaluates the pretrained model in a zero-shot setting and explores fine-tuning configurations:
- **Stage 1:** architecture and learning-rate candidate selection.
- **Stage 2 full-scale:** full fine-tuning using the larger training subset.
- **Stage 2 duration-balanced:** a separate training strategy that balances utterance durations to reduce the influence of very short utterances.
- Checkpointing and resumable training logic for long-running Colab sessions.

Model weights and generated checkpoints are not stored in this repository.

### 2.5 Decoding and error analysis

The notebook includes an **Anti-Loop guard** to detect and reduce repeated text loops in generated transcriptions. It computes corpus-level and content-word recognition metrics and performs detailed error analysis.

Metrics include:
- **WER (Word Error Rate):** word-level substitutions, deletions, and insertions relative to the reference.
- **CER (Character Error Rate):** character-level edit rate.
- Additional diagnostics such as utterance-level WER, error counts, and runtime/RTF where calculated.

### 2.6 Statistical analysis and visualization

The notebook creates comparison tables, prediction exports, acoustic diagnostics, and publication-oriented figures. It includes paired statistical comparisons, including Wilcoxon signed-rank and bootstrap procedures in the relevant analysis cells, and saves reports/figures to Google Drive.

### 2.7 Interactive demonstration

The final section launches a **Gradio** interface to compare transcription outputs from Whisper-Tiny zero-shot, the Stage 1 checkpoint (when available), and the Stage 2 duration-balanced checkpoint (when available). The demo reads audio and model artifacts from the configured Google Drive project directory. It is launched from the notebook runtime, not hosted as a permanent public service.

## 3. Repository structure

```text
far-field-asr-chime6/
├── Far_Field_ASR_Advanced_ipymb_clean.ipynb
├── README.md
└── requirements.txt
```

The notebook creates this working structure in Google Drive:

```text
Far_Field_ASR_Advanced/
├── configs/
├── audit_reports/
├── manifests/
├── checkpoints/
├── logs/
├── figures/
├── final_model/
└── persistent_cache/
    ├── raw_transcriptions/
    ├── raw_floorplans/
    └── extracted_audio/
```

Temporary working data is also placed under `/content/chime6_advanced_work` in Colab. Exact artifacts depend on which notebook sections are executed.

## 4. Dataset and required source files

The CHiME-6 dataset is **not included** in this repository. Obtain it separately and comply with its official terms of use and access requirements.

The notebook expects these archive filenames to be discoverable under `/content/drive/MyDrive/`:
- `CHiME6_train.tar.gz`
- `CHiME6_transcriptions.tar.gz`
- `CHiME6_floorplans.tar.gz`

Place the archives in Google Drive or update the paths/configuration in the notebook. The notebook stops with a file-not-found error if required archives cannot be located.

**Do not upload CHiME-6 audio, transcripts, floorplans, private dataset mirrors, or model checkpoints to this repository.** Keep research data and generated artifacts in storage permitted by the dataset terms.

## 5. Environment and dependencies

The intended environment is **Google Colab**. A GPU runtime is recommended for fine-tuning and inference; CPU execution may be substantially slower and may require smaller batch sizes.

Packages used across the notebook include:
- PyTorch
- Transformers
- NumPy and pandas
- SciPy
- librosa and SoundFile
- Matplotlib and Pillow
- tqdm and psutil
- jiwer
- Gradio

Some Colab environments already provide core packages such as PyTorch, NumPy, and pandas. Install missing packages as needed. The notebook includes inline installation for `gradio` and `jiwer` in the demo/evaluation flow. See [requirements.txt](./requirements.txt).

Because Colab and Transformers APIs change over time, record the exact Python, PyTorch, CUDA, Transformers, and GPU versions used when reproducing results.

## 6. How to run

1. Open [the notebook](./Far_Field_ASR_Advanced_ipymb_clean.ipynb) in GitHub and choose **Open in Colab**, or upload it to Google Colab.
2. Select a GPU runtime in **Runtime → Change runtime type** when available.
3. Run the initialization cell and authorize Google Drive access.
4. Place the three CHiME-6 archives listed above in Google Drive.
5. Confirm configured Drive paths and available storage.
6. Run notebook cells **in order** because later stages depend on configuration, manifests, extracted audio, and checkpoints created earlier.
7. Check generated logs and audit reports in the project Drive directory.
8. Run the final Gradio cell after the expected audio metadata and model checkpoints are available.

For a fresh run, do not assume checkpoints or cached audio exist. For a resumed run, verify that checkpoint directories correspond to the intended experiment/configuration.

## 7. Reported result

The project report records this result for the **Stage 2 Duration-Balanced** configuration on held-out **CHiME-6 Test S06**:

| Evaluation item | Reported value |
|---|---:|
| Test segments | 4,200 |
| Word Error Rate (WER) | 83.97% |
| Character Error Rate (CER) | 64.09% |

These are reported values for that experiment and split, not a general performance guarantee. Do not directly compare them with results from different splits, preprocessing, normalization, or evaluation protocols.

## 8. Reproducibility notes

- The notebook sets a global random seed and configures deterministic behavior where supported; exact reproducibility across hardware/software environments is not guaranteed.
- Preserve the separation between training/validation and final S06 test evaluation when modifying experiments.
- Keep source dataset archives read-only and separate generated artifacts from original archives.
- Record changes to manifests, model configuration, training duration, and decoding settings.
- Review paths and runtime assumptions before running outside Google Colab.

## 9. Limitations

- This repository contains the notebook and package list, not the CHiME-6 dataset or trained model weights.
- The workflow expects specific archive names and Google Drive directory conventions.
- Training performance depends on GPU memory and Colab runtime limits.
- Results may vary with library versions, hardware, data preparation, and decoding settings.
- The reported WER remains high in absolute terms; this is an experimental pipeline and basis for further investigation, not a production-ready ASR system.

## 10. Citation and attribution

If you use this repository in academic work, cite the CHiME-6 dataset and Whisper model according to their official publications/documentation. Cite this repository using its GitHub URL and the version/commit used. Add a formal project citation here if one is assigned.

---

**Author:** David Iqbal Maulidin  
**Project:** Far-Field Automatic Speech Recognition using Whisper-Tiny and CHiME-6
