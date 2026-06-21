# SERSAL
[ICLR 2025] Small Models are LLM Knowledge Triggers on Medical Tabular Prediction

**[<u>SERSAL</u>](https://proceedings.iclr.cc/paper_files/paper/2025/file/5c8236f62e33b5224634069e64cb271a-Paper-Conference.pdf)** is an unsupervised self-prompting method that improves LLM tabular prediction and statistically alleviates their inherent numerical insensitivity—without requiring any real label information.

This repo provides a minimal implementation of single-loop SERSAL and processed meidcal tabular data in the main experiment (Table 2) for educational and experimental purposes.

### 🌟 Potential Application

- Cold Start: obtain an improved LLM reasoning result for unlabled tabular data.

- Label Correction: rectify LLM annotations before manual calibration.

## Data

We provide 10 medical diagnosis tabular datasets and their ChatGPT-3.5 response in this [<u>link</u>](https://drive.google.com/uc?export=download&id=1EiabS2jIN1Hgfy1T2GwRfxQf1KVBDAhW).