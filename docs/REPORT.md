Foundation models learn general representations through pretraining on large datasets and adapt them to downstream tasks. The approach developed in natural language processing (NLP), with models such as LLaMA, BERT, and GPT, and is now being applied to time series for classification, anomaly detection, forescasting and trend analysis. However time series data hold information that can be represented across different modalities such as scalogram images, which open the possibility of computer vision models to be used as well. This research is centered on studying the potential of LeJEPA in comparison with generalist and domain specific time series foundation models when dealing with physiological signals, specifically in downstreams tasks related to cognitive state estimation. 

The **hypothesis** is that LeJEPA can extract representations useful for physiological classification from scalograms, even though it was not pretrained on them. Its performance depends on whether the CWT captures signal patterns relevant to the downstream task, and may vary with the choice of wavelet and other transformation settings.


> **IMPORTANT:** This is an exploratory study intended to inform future work on LeJEPA models for time series. The image-based approach has limitations: e.g., a longer context window must be represented within the same fixed-size model input, which can make fine temporal patterns harder to distinguish.

## Introduction


Foundation models learn general representations through pretraining on large datasets and adapt them to downstream tasks. The approach developed in natural language processing (NLP), with models such as LLaMA, BERT, and GPT, and is now being applied to time series for classification, anomaly detection, forecasting and trend analysis.

[LeJEPA](https://arxiv.org/abs/2511.08544) is a self-supervised learning approach based on joint embedding predictive architectures. It learns representations by encouraging agreement between different views of the same input and uses Sketched Isotropic Gaussian Regularization (SIGReg) to prevent the representations from collapsing to a constant. This approach has shown competitive performance on image benchmarks, while the related [LeVJEPA](https://arxiv.org/abs/2608.27395) extends the objective to video. LeVJEPA is an inspiration for this research because both video and time-series data have a temporal dimension.

The CWT provides a bridge between the time series and visual domains by representing the signal as a scalogram, where changes over time and frequency can be observed in an image. The choice of wavelet, frequency range, and window length determines which signal dynamics are presented to the visual encoder. An [image-pretrained LeJEPA vision transformer](https://huggingface.co/OK-AI/lejepa-vits16-pretrain-in1k) can therefore provide an initial way to explore time-series representations without first training a new encoder. This is a proxy for the research direction: it measures the transfer of an existing image model through a chosen representation, rather than directly evaluating a LeJEPA model pretrained on time series.

Previous work has considered CWT scalograms as a way to represent time-varying frequency information in images suitable for computer vision models. A [study using CWT scalograms](https://link.springer.com/article/10.1007/s10278-026-02417-w) highlights how this representation brings temporal and frequency information together, making it possible to process time series with image architectures.

The CWT also allows different representations to be explored without retraining the pretrained LeJEPA model, even though it was not originally trained on scalogram images. Different wavelets can emphasize different patterns and may provide alternative views for future fine-tuning. The present comparison uses a fixed wavelet configuration and a trained downstream classifier, so it does not test wavelet augmentation or zero-shot classification. It can instead serve as an initial baseline against which future time-series LeJEPA models and transformation choices may be compared.

### Physiological signals

Physiological time series provide a setting for studying these representations because the same types of signals can support different tasks in clinical and wearable settings. The difficulty depends on the relationship between the signal and the task: a pattern may be distinguishable across participants for one outcome, while differences between participants make another outcome harder to estimate. This makes it possible to study representation learning across tasks with different requirements. For example, cognitive state estimation can be difficult because labels may rely on self-reports or experimental conditions, while physiological responses vary between participants. Public datasets cover tasks such as stress detection, engagement, and sleep stages, providing different settings in which to evaluate a model.

In this research, we explore whether an image-pretrained LeJEPA model can extract useful representations from physiological time series converted into scalograms. We compare its representations with those from generalist and domain-specific time-series foundation models, beginning with stress classification. The comparison provides an initial baseline for possible future LeJEPA models designed directly for time series.

## Experiments


**Dataset**. We use the [WESAD dataset](https://ubi29.informatik.uni-siegen.de/usi/data_wesad.html), a multimodal dataset collected from 15 participants during a laboratory study on stress and affect detection. The dataset includes physiological and motion signals from chest-worn and wrist-worn devices. For this research, we use the electrocardiogram (ECG) recorded by the chest-worn device and focus on the baseline and stress conditions as a binary classification task.

The chest ECG was originally sampled at 700 Hz and is downsampled to 256 Hz. For each participant and condition, the signal is divided into non-overlapping windows of 2 seconds. These windows are used as the common dataset for all models, with labels identifying the baseline and stress conditions.

**Embedding Models**. We tried these models:

- **[Chronos-T5 base](https://arxiv.org/abs/2403.07815):** Scales and quantizes input values into tokens processed by a Transformer. We average the encoder outputs across the sequence to obtain one embedding per window.

- **[MOMENT-1-large](https://proceedings.mlr.press/v235/goswami24a.html):** Divides the input into patches and processes them with a Transformer encoder. We use it in embedding mode.

- **[NormWear](https://arxiv.org/abs/2412.09758):** Applies the CWT with a Ricker wavelet to the original signal and its first and second differences. The resulting time-frequency representations are divided into patches and processed by a Vision Transformer encoder. Its encoder blocks use self-attention and feed-forward networks, with fusion blocks sharing information between sensor channels. The final classification token provides the signal embedding.

- **[TS-JEPA](https://arxiv.org/abs/2509.25449):** Applies a joint embedding predictive architecture to time series, learning representations by predicting masked parts of a signal from its visible context. We use the last 320 samples of each window as 10 patches of 32 samples, and sum the encoder outputs across patches to obtain the embedding.

- **[LeJEPA ViT-S/16](https://arxiv.org/abs/2511.08544) (complex Morlet, `cmor1.5-1.0`):** Each window is converted into a scalogram using the CWT with 100 frequencies between 1 and 65 Hz. The resulting image is passed to the [image-pretrained encoder](https://huggingface.co/OK-AI/lejepa-vits16-pretrain-in1k) to obtain an embedding.

To compare LeJEPA with other vision models, we also evaluate CLIP, DINOv2, and SigLIP2. All four models receive scalograms generated from the same ECG windows using the complex Morlet CWT settings described above, and their embeddings follow the same downstream evaluation protocol.

- **[CLIP ViT-B/32](https://arxiv.org/abs/2103.00020):** A vision-language model trained to align images and text. We use its projected image embedding.

- **[DINOv2 base](https://arxiv.org/abs/2304.07193):** A self-supervised vision model trained to produce general-purpose image features. We use the pooled output of its vision encoder.

- **[SigLIP2 base](https://arxiv.org/abs/2502.14786):** A vision-language model trained with image-text alignment and additional objectives for visual representation learning. We use the pooled output of its vision encoder.

**Evaluation Protocols**. We use leave-k--out (k = 3) cross validation through the participants. a logistic regression classifier is trained on embeddings from the remaining participants and evaluated separately for each held-out participant.

The participant split tests transfer to participants excluded from the downstream classifier's training data. It does not by itself establish that the evaluation data were absent from the models' original pretraining corpora. [Research on time-series foundation model evaluation](https://arxiv.org/abs/2510.13654) highlights pretraining overlap and related forms of information leakage as risks for benchmarking; this is a consideration when interpreting results for pretrained checkpoints whose data provenance is not fully known.

- **Linear probing:** The classifier is trained using all available training embeddings. We evaluate accuracy, balanced accuracy, macro F1, Matthews correlation coefficient, and AUROC for each participant.

- **Data scarcity:** The classifier is trained using 1%, 5%, 10%, 25%, 50%, or 100% of the training samples from each class. Sampling is repeated with three seeds, and balanced accuracy and AUROC are averaged across seeds for each participant.

- **Noise stress:** The classifier is trained on clean embeddings and evaluated on clean signals and signals with added Gaussian noise at 0, 10, and 20 dB signal-to-noise ratios. Noisy signals are embedded again before evaluation. Three noise realizations are used, and balanced accuracy and AUROC are averaged across seeds for each participant.

### Results

Results are reported as mean ± sample standard deviation across the 15 participant groups. For data scarcity and noise stress, each participant's score is first averaged across the three seeds; those tables report AUROC. LeJEPA appears in both model groups as a comparison reference. Bold values mark the highest mean in each table column.

**Linear probing**

**Time-series models**

Chronos has the highest mean AUROC (0.883). LeJEPA reaches 0.826, below MOMENT (0.839) but slightly above NormWear (0.820) and TS-JEPA (0.749).

| Model | AUROC | Balanced accuracy | Accuracy | Macro F1 | MCC |
|---|---:|---:|---:|---:|---:|
| Chronos-T5 base | **0.883 ± 0.134** | **0.779 ± 0.165** | **0.780 ± 0.178** | **0.749 ± 0.198** | **0.585 ± 0.296** |
| MOMENT-1-large | 0.839 ± 0.192 | 0.744 ± 0.187 | 0.752 ± 0.194 | 0.713 ± 0.217 | 0.515 ± 0.358 |
| LeJEPA ViT-S/16 (complex Morlet) | 0.826 ± 0.154 | 0.729 ± 0.148 | 0.734 ± 0.155 | 0.705 ± 0.170 | 0.474 ± 0.279 |
| NormWear | 0.820 ± 0.187 | 0.678 ± 0.152 | 0.669 ± 0.166 | 0.627 ± 0.189 | 0.383 ± 0.294 |
| TS-JEPA | 0.749 ± 0.243 | 0.670 ± 0.154 | 0.692 ± 0.140 | 0.629 ± 0.183 | 0.356 ± 0.311 |

**Vision models**

SigLIP2 leads with 0.844 mean AUROC. LeJEPA follows at 0.826, just ahead of DINOv2 (0.823) and CLIP (0.813).

| Model | AUROC | Balanced accuracy | Accuracy | Macro F1 | MCC |
|---|---:|---:|---:|---:|---:|
| SigLIP2 base (complex Morlet) | **0.844 ± 0.127** | 0.734 ± 0.130 | 0.734 ± 0.122 | 0.708 ± 0.134 | 0.479 ± 0.236 |
| LeJEPA ViT-S/16 (complex Morlet) | 0.826 ± 0.154 | 0.729 ± 0.148 | 0.734 ± 0.155 | 0.705 ± 0.170 | 0.474 ± 0.279 |
| DINOv2 base (complex Morlet) | 0.823 ± 0.168 | **0.735 ± 0.165** | **0.744 ± 0.178** | **0.717 ± 0.185** | **0.489 ± 0.322** |
| CLIP ViT-B/32 (complex Morlet) | 0.813 ± 0.174 | 0.722 ± 0.159 | 0.737 ± 0.150 | 0.707 ± 0.163 | 0.458 ± 0.306 |

**Data scarcity**

**Time-series models**

Chronos leads across all training fractions. With 1% of the data, LeJEPA reaches 0.803 AUROC, above MOMENT (0.791), NormWear (0.749), and TS-JEPA (0.576). At 100%, LeJEPA reaches 0.826, below Chronos and MOMENT but above NormWear and TS-JEPA.

| Model | 1% | 5% | 10% | 25% | 50% | 100% |
|---|---:|---:|---:|---:|---:|---:|
| Chronos-T5 base | **0.842 ± 0.116** | **0.853 ± 0.123** | **0.847 ± 0.145** | **0.863 ± 0.134** | **0.872 ± 0.132** | **0.882 ± 0.135** |
| MOMENT-1-large | 0.791 ± 0.241 | 0.795 ± 0.240 | 0.806 ± 0.239 | 0.825 ± 0.216 | 0.828 ± 0.206 | 0.839 ± 0.192 |
| LeJEPA ViT-S/16 (complex Morlet) | 0.803 ± 0.150 | 0.817 ± 0.158 | 0.804 ± 0.184 | 0.801 ± 0.185 | 0.811 ± 0.173 | 0.826 ± 0.154 |
| NormWear | 0.749 ± 0.165 | 0.799 ± 0.165 | 0.806 ± 0.173 | 0.814 ± 0.180 | 0.822 ± 0.182 | 0.820 ± 0.187 |
| TS-JEPA | 0.576 ± 0.092 | 0.675 ± 0.192 | 0.703 ± 0.211 | 0.732 ± 0.228 | 0.742 ± 0.236 | 0.749 ± 0.243 |

**Vision models**

LeJEPA remains between 0.801 and 0.826 across the tested fractions. At 100%, SigLIP2 leads at 0.844; LeJEPA (0.826) is slightly above DINOv2 (0.823) and CLIP (0.813).

| Model | 1% | 5% | 10% | 25% | 50% | 100% |
|---|---:|---:|---:|---:|---:|---:|
| LeJEPA ViT-S/16 (complex Morlet) | 0.803 ± 0.150 | 0.817 ± 0.158 | 0.804 ± 0.184 | 0.801 ± 0.185 | 0.811 ± 0.173 | 0.826 ± 0.154 |
| CLIP ViT-B/32 (complex Morlet) | **0.810 ± 0.117** | 0.806 ± 0.151 | 0.802 ± 0.162 | 0.799 ± 0.173 | 0.803 ± 0.175 | 0.813 ± 0.174 |
| DINOv2 base (complex Morlet) | 0.798 ± 0.142 | **0.837 ± 0.143** | **0.843 ± 0.146** | **0.832 ± 0.154** | 0.829 ± 0.159 | 0.823 ± 0.169 |
| SigLIP2 base (complex Morlet) | 0.800 ± 0.127 | 0.820 ± 0.123 | 0.817 ± 0.127 | 0.817 ± 0.137 | **0.838 ± 0.127** | **0.844 ± 0.127** |

**Noise stress**

**Time-series models**

At 0 dB, NormWear has the highest mean AUROC (0.743). LeJEPA reaches 0.610, below TS-JEPA (0.619) but above MOMENT (0.579) and Chronos (0.532).

| Model | Clean | 20 dB | 10 dB | 0 dB |
|---|---:|---:|---:|---:|
| Chronos-T5 base | **0.883 ± 0.134** | 0.789 ± 0.176 | 0.636 ± 0.127 | 0.532 ± 0.085 |
| MOMENT-1-large | 0.839 ± 0.192 | **0.835 ± 0.195** | **0.801 ± 0.193** | 0.579 ± 0.150 |
| LeJEPA ViT-S/16 (complex Morlet) | 0.826 ± 0.154 | 0.787 ± 0.171 | 0.720 ± 0.198 | 0.610 ± 0.121 |
| NormWear | 0.820 ± 0.187 | 0.809 ± 0.193 | 0.778 ± 0.195 | **0.743 ± 0.166** |
| TS-JEPA | 0.749 ± 0.243 | 0.733 ± 0.234 | 0.675 ± 0.189 | 0.619 ± 0.132 |

**Vision models**

At 0 dB, DINOv2 leads at 0.635. LeJEPA reaches 0.610, above CLIP (0.596) and SigLIP2 (0.534), compared with 0.826 on clean data.

| Model | Clean | 20 dB | 10 dB | 0 dB |
|---|---:|---:|---:|---:|
| LeJEPA ViT-S/16 (complex Morlet) | 0.826 ± 0.154 | 0.787 ± 0.171 | 0.720 ± 0.198 | 0.610 ± 0.121 |
| CLIP ViT-B/32 (complex Morlet) | 0.813 ± 0.174 | 0.754 ± 0.183 | 0.699 ± 0.214 | 0.596 ± 0.178 |
| DINOv2 base (complex Morlet) | 0.823 ± 0.168 | **0.801 ± 0.173** | **0.749 ± 0.164** | **0.635 ± 0.124** |
| SigLIP2 base (complex Morlet) | **0.844 ± 0.127** | 0.791 ± 0.151 | 0.691 ± 0.160 | 0.534 ± 0.109 |

Scores vary substantially between participants, and these results are descriptive rather than evidence of statistical significance. They are limited to the selected dataset, preprocessing, and model checkpoints.

## Appendix

### Evaluation figures

**Linear probing**

<img src="../assets/linear_probing_auroc.png" alt="Linear probing AUROC by model and participant" width="450">

*Figure 1. Distribution of participant AUROC scores for linear probing across models.*

### t-SNE visualizations

<table>
<tr>
<td><img src="../assets/tsne_chronos.png" alt="Chronos-T5 base t-SNE" width="320"></td>
<td><img src="../assets/tsne_moment.png" alt="MOMENT-1-large t-SNE" width="320"></td>
<td><img src="../assets/tsne_normwear.png" alt="NormWear t-SNE" width="320"></td>
<td><img src="../assets/tsne_tsjepa.png" alt="TS-JEPA t-SNE" width="320"></td>
<td><img src="../assets/tsne_lejepa_complex_morlet.png" alt="LeJEPA complex Morlet t-SNE" width="320"></td>
</tr>
</table>

*Figure 2. t-SNE projections of embeddings for Chronos-T5 base, MOMENT-1-large, NormWear, TS-JEPA, and LeJEPA ViT-S/16 with complex Morlet, from left to right. Colors indicate the baseline and stress conditions.*

<table>
<tr>
<td><img src="../assets/tsne_lejepa_complex_morlet.png" alt="LeJEPA complex Morlet t-SNE" width="320"></td>
<td><img src="../assets/tsne_clip.png" alt="CLIP t-SNE" width="320"></td>
<td><img src="../assets/tsne_dinov2.png" alt="DINOv2 t-SNE" width="320"></td>
<td><img src="../assets/tsne_siglip2.png" alt="SigLIP2 t-SNE" width="320"></td>
</tr>
</table>

*t-SNE projections of LeJEPA, CLIP, DINOv2, and SigLIP2 embeddings from complex Morlet scalograms, from left to right. Colors indicate the baseline and stress conditions.*

<table>
<tr>
<td><img src="../assets/tsne_lejepa_complex_morlet.png" alt="LeJEPA complex Morlet t-SNE" width="320"></td>
<td><img src="../assets/tsne_lejepa_morl.png" alt="LeJEPA Morlet t-SNE" width="320"></td>
<td><img src="../assets/tsne_lejepa_mexh.png" alt="LeJEPA Mexican hat t-SNE" width="320"></td>
<td><img src="../assets/tsne_lejepa_gaus1.png" alt="LeJEPA gaus1 t-SNE" width="320"></td>
</tr>
</table>

*t-SNE projections of LeJEPA embeddings using complex Morlet, Morlet, Mexican hat, and gaus1 wavelets, from left to right. Colors indicate the baseline and stress conditions.*

### Wavelet visualizations

<table>
<tr>
<td><img src="../assets/wavelet_baseline_signal.png" alt="Baseline signal" width="250"></td>
<td><img src="../assets/wavelet_cmor_baseline_scalogram.png" alt="Complex Morlet baseline scalogram" width="250"></td>
<td><img src="../assets/wavelet_cmor_baseline_surface.png" alt="Complex Morlet baseline surface" width="250"></td>
</tr>
</table>

*Figure 3. Baseline window: original signal, complex Morlet scalogram, and CWT magnitude surface, from left to right.*

<table>
<tr>
<td><img src="../assets/wavelet_tsst_signal.png" alt="TSST signal" width="250"></td>
<td><img src="../assets/wavelet_cmor_tsst_scalogram.png" alt="Complex Morlet TSST scalogram" width="250"></td>
<td><img src="../assets/wavelet_cmor_tsst_surface.png" alt="Complex Morlet TSST surface" width="250"></td>
</tr>
</table>

*Figure 4. TSST window: original signal, complex Morlet scalogram, and CWT magnitude surface, from left to right.*

<img src="../assets/wavelet_mother_wavelets.png" alt="Complex Morlet, Morlet, Mexican hat, and gaus1 wavelets" width="900">

*Mother wavelets: complex Morlet, Morlet, Mexican hat, and gaus1, from left to right.*

Can different wavelets be used for data augmentation during fine-tuning? Different wavelets can emphasize different time-frequency patterns in the same signal, providing multiple views of each training window.

<table>
<tr>
<td><img src="../assets/wavelet_cmor_baseline_scalogram.png" alt="Complex Morlet baseline scalogram" width="250"></td>
<td><img src="../assets/wavelet_morl_baseline_scalogram.png" alt="Morlet baseline scalogram" width="250"></td>
<td><img src="../assets/wavelet_mexh_baseline_scalogram.png" alt="Mexican hat baseline scalogram" width="250"></td>
<td><img src="../assets/wavelet_gaus1_baseline_scalogram.png" alt="Gaus1 baseline scalogram" width="250"></td>
</tr>
</table>

*Figure 5. Scalograms of the baseline window using complex Morlet, Morlet, Mexican hat, and gaus1 wavelets, from left to right.*

<table>
<tr>
<td><img src="../assets/wavelet_cmor_baseline_surface.png" alt="Complex Morlet baseline surface" width="250"></td>
<td><img src="../assets/wavelet_morl_baseline_surface.png" alt="Morlet baseline surface" width="250"></td>
<td><img src="../assets/wavelet_mexh_baseline_surface.png" alt="Mexican hat baseline surface" width="250"></td>
<td><img src="../assets/wavelet_gaus1_baseline_surface.png" alt="Gaus1 baseline surface" width="250"></td>
</tr>
</table>

*CWT magnitude surfaces of the baseline window using complex Morlet, Morlet, Mexican hat, and gaus1 wavelets, from left to right.*

<table>
<tr>
<td><img src="../assets/wavelet_cmor_tsst_surface.png" alt="Complex Morlet TSST surface" width="250"></td>
<td><img src="../assets/wavelet_morl_tsst_surface.png" alt="Morlet TSST surface" width="250"></td>
<td><img src="../assets/wavelet_mexh_tsst_surface.png" alt="Mexican hat TSST surface" width="250"></td>
<td><img src="../assets/wavelet_gaus1_tsst_surface.png" alt="Gaus1 TSST surface" width="250"></td>
</tr>
</table>

*CWT magnitude surfaces of the TSST window using complex Morlet, Morlet, Mexican hat, and gaus1 wavelets, from left to right.*
