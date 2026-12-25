# Far-Field Automatic Speech Recognition (ASR) — CHiME-6

This repository contains a Google Colab notebook for an experimental far-field automatic speech recognition pipeline using the CHiME-6 dataset and Whisper-Tiny.

## Project overview

The notebook explores:
- Multi-channel audio processing with GCC-PHAT beamforming / Delay-and-Sum (DAS).
- Quality-weighted GCC-PHAT (QW-GCC-PHAT).
- Whisper-Tiny fine-tuning and training strategies, including duration-balanced sampling.
- Decoding safeguards (Anti-Loop guard).
- Evaluation using Word Error Rate (WER) and Character Error Rate (CER).
- A Gradio interface for demonstration.

## Repository contents

- `Far_Field_ASR_Advanced_ipymb.ipynb` — main Google Colab notebook.
- `requirements.txt` — Python package dependencies.

## Dataset

**CHiME-6 audio and annotations are not included in this repository.** Obtain the dataset separately and follow the dataset's official access terms and license. Update the dataset and Google Drive paths in the notebook to match your environment.

## Running the notebook

1. Open the notebook in Google Colab.
2. Connect Google Drive when prompted.
3. Obtain CHiME-6 separately and configure the dataset paths used in the notebook.
4. Run the cells in order.
5. Install any required packages as indicated in the notebook.

A GPU-enabled Colab runtime is recommended for model fine-tuning and inference.

## Reported experimental results

The accompanying project report records the following held-out S06 evaluation for the Duration-Balanced training configuration:
- Test segments: 4,200
- WER: 83.97%
- CER: 64.09%

These figures describe the reported experiment and are not a guarantee of results on other environments or dataset splits.

## Notes

- This is an academic/research project.
- Dataset files, model checkpoints, generated audio, and other large artifacts are intentionally not included.
- Review all paths and environment-specific settings before running.

