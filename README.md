# QuAC: Quality-adaptive Activation
Quality-Adaptive Activation for Degraded Image Understanding

[![Paper](https://img.shields.io/badge/Paper-PDF-red)](https://arxiv.org/abs/XXXX.XXXXX)
[![project](https://img.shields.io/badge/Project-QuAC-blue)](https://github.com/IIP-Lab-XDU/QuAC.git)
![Python 3.8+](https://img.shields.io/badge/Python-3.8%2B-green)
![PyTorch 1.9+](https://img.shields.io/badge/PyTorch-1.9%2B-orange)

**QuAC** is a novel **Q**uality-**a**daptive **A**ctivation that enables deep networks to dynamically adjust feature representations based on input image quality, significantly enhancing robustness against various degradations.

# Abstract
Degraded image understanding remains a significant challenge in computer vision. To mitigate the domain shift between high-quality and low-quality image distributions, we propose an adaptation approach based on activation functions rather than adjusting convolutional parameters. First, inspired by physiological findings in the human visual system, we introduce Quality-adaptive Activation (QuAC), a novel concept that automatically adjusts neuron activations based on input image quality to enhance essential semantic representations. Second, we implement Quality-adaptive meta-ACON (Q-ACON), which incorporates hyperparameters learned from image quality assessment functions. Q-ACON is efficient, flexible, and plug-and-play. Extensive experiments demonstrate that it consistently improves the performance of various networks—including convolutional neural networks, transformers, and diffusion models—against challenging degradations across multiple vision tasks, such as semantic segmentation, object detection, image classification, and image restoration. Furthermore, QuAC integrates effectively with existing techniques like knowledge distillation and image restoration, and can be extended to other activation functions. 

# Pipeline
<p align="center">
  <img src="assets/fig_quac_pipeline.png" alt="fig_quac_pipeline" width="600"/>
  <br>
  <!-- <em>图1: QuAC整体框架示意图</em> -->
</p>

<!-- ## 🔥 News
* **[2025.12.03]** QuAC code will to release!  -->
<!-- * **[2025.12.03]** Paper released at arxiv! -->
<!-- * **[2025.XX.XX]** Paper accetped at ! -->

## ✨ Key Features

- **🔌 Plug-and-Play**: Seamlessly integrated into existing CNNs as a replacement for or an addition to standard activation layers.
- **🎯 Quality-aware**: Employs IQA methods (e.g., BRISQUE, CONTRIQUE) to extract image quality features 
- **⚡ Effective & Efficient**: Significant performance gains with minimal computational overhead
- **🎯 Versatile**: Proven effective in segmentation, classification, detection, and image restoration


## 📈 Visual Results

### Activation Distribution Alignment
<!-- 激活分布对比图![Activation Distribution] -->
*QuAC reduces the activation distribution gap between HQ and LQ images (KLD: 0.216→0.205)*
<p align="center">
  <img src="assets/fig_mtv_dist.png" alt="fig_mtv_dist" width="600"/>
  <br>
</p>
<!-- (assets/fig_mtv_dist.png) -->

### Qualitative Comparisons
*QuAC produces clearer structures and fewer artifacts in image restoration tasks*

<p align="center">
  <img src="assets/fig_ast_sinsr.png" alt="fig_ast_sinsr" width="600"/>
  <br>
  <!-- <em>图2: AST\SinST</em> -->
</p>


*QuAC generates segmentation results with clearer boundaries and more complete structures in complex scenes, significantly outperforming other methods.*
<p align="center">
  <img src="assets/fig_sam.png" alt="fig_sam" width="600"/>
  <br>
  <!-- <em>图4: RobustSAM</em> -->
</p>

*QuAC improves segmentation accuracy on degraded images under challenging scenarios.*
<p align="center">
  <img src="assets/fig_face_lq_hq.png" alt="fig_face_lq_hq" width="600"/>
  <br>
  <!-- <em>图5: SegNeXt</em> -->
</p>


## 🚀 Quick Start

### Installation
```bash
git clone https://github.com/IIP-Lab-XDU/QuAC.git
cd QuAC
pip install -r requirements.txt
```

## Q-ACON Integration Details

Q-ACON is a plug-and-play module that can be flexibly inserted into different backbone networks. The table below summarizes the complete configurations for each backbone network. 

### Configuration Table

| Model | Quality Feature | Random Seed | Degradation Source | Insertion Position |
| :--- | :--- | :--- | :--- | :--- |
| **ResNet** | BRISQUE (36-d) | 0 | Real (CODaN) | After 4th conv block, before avg pooling |
| **SegNeXt** | BRISQUE (36-d) | 1769036558 | Synthetic (CodeFormer) | Replace two activations in Hamburger module |
| **RobustSAM** | Adaptive: CONTRIQUE (2048-d) / BRISQUE (36-d) | 281183504 | Synthetic (CodeFormer + RobustSAM official distortions) | At end of AMFG in MaskDecoder, before fusion |
| **YOLOv11** | CONTRIQUE (2048-d) | 1234 | Real (HazyDet) | In C3k2 module |
| **RADet** | CONTRIQUE (2048-d) | None (default PyTorch) | Synthetic (CodeFormer) | At end of decoder head |
| **DiffUIR** | CONTRIQUE (2048-d) | 10 | Synthetic (low-resolution SR datasets) | In decoding stage |
| **AST** | CONTRIQUE (2048-d) | 1234 | Synthetic (rain-degraded datasets) | At encoder end, bottleneck, decoder start (three places) |
| **SinSR** | CONTRIQUE (2048-d) | 123456 | Synthetic (low-resolution SR datasets) | In output layer |

> **Degradation generation strategy:** For tasks whose datasets inherently contain low-quality images (e.g., deraining, super-resolution, and low-quality recognition tasks such as CODaN and HazyDet), we directly use the provided image pairs without additional synthetic construction. For tasks whose datasets consist primarily of high-quality images (e.g., face parsing with SegNeXt, object detection with RADet), we adopt CodeFormer's pipeline to synthesize hybrid degradations. For RobustSAM, we employ two complementary synthetic degradation sources: CodeFormer for hybrid degradations and the official dataset construction code for 15 single-type distortions.

### Hybrid Degradations (CodeFormer)

The degradation procedure is formulated as:

$$I_l = \left\lbrace\left[(I_h \otimes k_\sigma)_{\downarrow r} + n_\delta\right]_{\mathrm{JPEG}_q}\right\rbrace_{\uparrow r}$$

where $I_h$ undergoes Gaussian blurring with kernel $k_\sigma$, downsampling by factor $r$, random noise addition $n_\delta$, JPEG compression with quality $q$, and finally upsampling to the original size. Following CodeFormer, we construct **five degradation levels** (LQ1–LQ5) for task-specific datasets, with higher level indicating more severe degradation. We randomly choose the degradation parameters in separate intervals, as shown below:

| Level | $k_\sigma$ | $\sigma$ | $r$ | $\delta$ | $q$ |
| :--- | :--- | :--- | :--- | :--- | :--- |
| LQ1 | 41 | [1.0, 2.4] | [1.5, 1.7] | [0, 5] | [85, 90] |
| LQ2 | 41 | [2.5, 4.9] | [1.8, 2.0] | [5, 10] | [75, 80] |
| LQ3 | 41 | [5.0, 7.4] | [3.0, 3.2] | [10, 15] | [65, 70] |
| LQ4 | 41 | [7.5, 10.9] | [4.2, 4.4] | [15, 20] | [55, 60] |
| LQ5 | 41 | [11, 15] | [4.6, 4.8] | [25, 30] | [45, 50] |

## 📚 Citation

If you find our work useful in your research, please cite our paper

## 🙏 **Acknowledgements**  
We would like to express our gratitude to the following projects [**ACON**](https://github.com/nmaac/acon) and [**CONTRIQUE**](https://github.com/pavancm/CONTRIQUE)

## 📢 Contact
For questions or discussions, please open an issue or contact: wwhan@stu.xidian.edu.cn
