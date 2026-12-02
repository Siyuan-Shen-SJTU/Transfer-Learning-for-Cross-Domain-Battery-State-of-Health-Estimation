# Domain-adaptation baselines

## TLLib-DANN

The battery benchmark adapts the regression example in the Transfer Learning Library. A tabular MLP processes the 14 descriptors. The optimization combines source SOH regression with adversarial discrimination of source and target features. A warm-start gradient-reversal coefficient controls the domain gradient, and the discriminator uses two 1,024-unit hidden layers. The Python adapter implements this objective in PyTorch using the original experiment's network, optimizer and learning-rate schedule. [Transfer Learning Library regression example at the recorded revision](https://github.com/thuml/Transfer-Learning-Library/blob/c4aa59eb565650a552b809411601d0589efbbfe4/examples/domain_adaptation/image_regression/dann.py) · [Ganin et al., Domain-Adversarial Training of Neural Networks](https://jmlr.org/papers/v17/15-239.html)

## DSAN-LMMD

The battery adapter combines a continuous SOH regression head with a ten-bin auxiliary classification head. Source-training SOH quantiles define the bins. Target bin probabilities and source memberships weight the Gaussian kernels in the local maximum mean discrepancy loss. The tabular backbone, auxiliary loss and continuous regressor are the project-specific adaptation of Zhu et al.'s image-classification method. [Reference implementation and paper citation](https://github.com/easezyc/deep-transfer-learning/tree/2969ed6c740d04283aa54af4e2c267cb980c96fe/UDA/pytorch1.0/DSAN)

## Evaluation protocol

The feature order and source validation split are fixed in the package. Both methods fit the feature standardizer on 8,498 labeled source-training observations and select the checkpoint by RMSE on 945 source-validation observations. The domain-alignment objective also uses the 3,984 unlabeled target inputs. After prediction, stage 3 joins observed SOH values and selects the same 1,500 manuscript sample IDs for all four methods. The SOH labels are rounded to the original plotting manifest's float32 precision. The evaluation IDs are reconstructed directly from the root Excel workbooks by repeating the original row ordering and sampling procedure.

# Physics-based reference models

The seed-42 target-domain results use 14 capacity descriptors and one normalized
within-sheet curve index. The scaler is fitted on the 8,498 source training
rows. Training uses the 6,107 adjacent pairs for which both rows belong to the
source training split. The checkpoint is selected by RMSE on 945 source
validation rows. The two methods use source data for both fitting and model selection.

## PIKAN

The project adaptation uses the efficient KAN encoder, predictor and dynamics
networks with a supervised error, a dynamics residual (weight 0.5) and an
adjacent-pair monotonicity penalty (weight 0.2). The archived seed-42 run used
epoch 122. [Liu et al., Journal of Energy Storage](https://doi.org/10.1016/j.est.2026.120860)
and [authors' code at the recorded revision](https://github.com/USTC-AI4EEE/PIKAN/tree/c8087c41e2a31831f9f6518fb03858c38e711bee).

The authors identify Blealtan's efficient-kan implementation in
`Model/efficient_kan.py`. The bundled layer in `efficient_kan.py`
comes directly from its MIT-licensed upstream. Its Python syntax tree matches
the layer in the PIKAN checkout used for the archived benchmark. The upstream
copyright and license accompany the file. [Pinned KAN implementation](https://github.com/Blealtan/efficient-kan/blob/7b6ce1c87f18c8bc90c208f6b494042344216b11/src/efficient_kan/kan.py).

In a full seed-42 retraining check from the distributed workbooks, the 1,500-row PIKAN MAE was 0.04084. Evaluating the supplied PIKAN weights on those same rows reproduced the archived MAE of 0.04046. Repeated seed-42 initializations on the test machine produced small floating-point differences in the spline coefficients.

## PINN4SOH

The project adaptation uses the sinusoidal solution and dynamics networks
and the same three-term training objective. The dynamics network receives
the partial derivative with respect to curve position as well as the descriptor
derivatives. The archived seed-42 run used epoch 10.
[Wang et al., Nature Communications](https://doi.org/10.1038/s41467-024-48779-z)
and [authors' code at the recorded revision](https://github.com/wang-fujin/PINN4SOH/tree/bf7a93148de6a7e249c1b053bd60fe3c9a3dc1f0).

## Reproduction check

On the original PyTorch 2.11.0+cu128 GPU environment, the four numbered
entries reproduced all 1,500 per-sample predictions from the previous release
at CSV precision using the root Excel workbooks and the four seed-42 checkpoints.
Each entry was also tested for one training epoch with only the workbooks and
source code available as inputs.

## Third-party notices

### TLLib-DANN

Copyright (c) 2018 The Python Packaging Authority

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

### DSAN-LMMD

MIT License

Copyright (c) 2021 Yongchun Zhu

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

### efficient-kan

MIT License

Copyright (c) 2024 Huanqi Cao

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
