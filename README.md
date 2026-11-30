# PCFusion
This is official Pytorch implementation of "PCFusion: An Analytic Imaging Prior and Causal Intervention\\
Gate for Infrared and Visible Image Fusion"

# Framework
The overall framework of the proposed PCFusion.



## Recommended Environment
Environment required for installing code

Run `pip install -r requirements.txt`

 - [ ] torch>=1.13.0
 - [ ] torchvision>=0.14.0
 - [ ] numpy>=1.21.0
 - [ ] Pillow>=9.0.0
 - [ ] tqdm>=4.64.0
 - [ ] einops>=0.6.0
 - [ ] PyWavelets>=1.4.0
 - [ ] natsort>=8.2.0
 - [ ] mamba-ssm>=1.2.0


# To Train
Modify training, testing parameters, and dataset paths within `train_pcfusion.py`

Run `python train_pcfusion.py`.

# To Test

Run `python infer_pcfusion.py`.
# PCFusion
