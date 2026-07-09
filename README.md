# Generative Image Modelling Toolkit

A progressive study of Generative Adversarial Network architectures in PyTorch, moving from fully connected generation with Vanilla GANs to convolutional generation with DCGANs and class-conditioned generation with cGANs.

Experiments on MNIST, Fashion-MNIST, and CIFAR-10 explored how convolutional architectures improve spatial structure and how conditional generation quality varies across CIFAR-10 classes.

## Project Highlights

- Progressed from fully connected GANs to convolutional and class-conditioned architectures, studying the limitations addressed at each stage.
- DCGAN generated more coherent spatial structures on CIFAR-10 than the fully connected Vanilla GAN architecture.
- Conditional generation produced noticeably different results across classes: horse samples developed more recognizable silhouettes, while airplane generation remained inconsistent even after extended training.
- Increasing cGAN training from 50 to 100 epochs did not consistently improve airplane generation, suggesting that longer optimization alone was insufficient to improve class fidelity.
- Implemented separate conditioning representations for the generator and discriminator while keeping the core adversarial training process visible and interpretable.

## Model Progression

### Vanilla GAN

The Vanilla GAN uses fully connected neural networks for both the generator and discriminator.

The generator transforms a random latent noise vector into an image through a sequence of linear layers, while the discriminator performs binary classification to distinguish real images from generated images.

This architecture was initially explored on MNIST and Fashion-MNIST. While fully connected layers could generate samples from these simpler image distributions, the architecture did not explicitly preserve spatial relationships between neighbouring pixels, motivating the transition to convolutional GANs.

### Deep Convolutional GAN (DCGAN)

DCGAN replaces the fully connected architecture with convolutional neural networks.

The generator uses `ConvTranspose2d` layers to progressively transform the latent vector into a 32×32 RGB image. The discriminator uses `Conv2d` layers to extract spatial features and classify images as real or generated.

Batch normalization was used to stabilize training, while LeakyReLU activations reduced the risk of dead neurons in the discriminator. Maintaining useful discriminator gradients is particularly important in adversarial training because the generator depends on this feedback to improve its outputs.

### Conditional GAN (cGAN)

The Conditional GAN extends the DCGAN architecture by providing class information to both the generator and discriminator.

CIFAR-10 contains 10 classes, so each class label is converted into a 10-dimensional one-hot encoded vector.

The generator receives a concatenated input of shape `(B, 110, 1, 1)`:

- 100 channels of random latent noise
- 10 channels representing the one-hot encoded class label

The discriminator requires spatial input because it processes 32×32 RGB images. The one-hot label is therefore expanded from `(B, 10, 1, 1)` to `(B, 10, 32, 32)` and concatenated with the three RGB image channels.

The discriminator consequently receives an input of shape `(B, 13, 32, 32)`:

- 3 RGB image channels
- 10 spatial class-label channels

This changes the discriminator's task from simply determining whether an image is real or generated to determining whether the image is both realistic and consistent with the provided class condition.

## Results

### DCGAN — CIFAR-10 Generation

The DCGAN was trained on CIFAR-10 for 75 epochs.

Compared with the fully connected Vanilla GAN architecture, generated samples showed more coherent spatial structures. However, output quality remained inconsistent across samples, illustrating the instability of adversarial training on more complex RGB images.

![DCGAN Final Results](images/dcgan_final.png)

### cGAN — Horse Generation

The cGAN was conditioned to generate images from the CIFAR-10 horse class.

By epoch 50, several generated samples showed recognizable animal-like silhouettes and class-related visual characteristics. However, generation quality remained inconsistent across samples.

![cGAN Horse Epoch 50](images/cgan_horse_epoch50.png)

### cGAN — Airplane Generation at Epoch 50

The same architecture was evaluated using the CIFAR-10 airplane class.

At epoch 50, generated samples showed inconsistent class fidelity. Some images contained angular structures and sky-like backgrounds, but many samples remained difficult to identify as airplanes.

![cGAN Airplane Epoch 50](images/cgan_airplane_epoch50.png)

### cGAN — Airplane Generation at Epoch 100

Training was extended from 50 to 100 epochs to investigate whether additional optimization would improve airplane generation.

The results did not show a consistent improvement in image quality. Despite twice the training duration, airplane samples remained less recognizable than the horse samples generated by the same architecture.

![cGAN Airplane Epoch 100](images/cgan_airplane_epoch100.png)

## Key Observations

- Moving from fully connected layers to convolutional architectures improved the model's ability to represent spatial image structure.
- Conditioning both the generator and discriminator enabled class-specific image generation using CIFAR-10 labels.
- Generation quality varied noticeably between classes. Horse samples developed more recognizable structures than airplane samples.
- Extending airplane training from 50 to 100 epochs did not produce a consistent improvement in generation quality.
- The difference between horse and airplane outputs suggests that longer training alone was not sufficient to improve class fidelity with the current conditioning approach.
- Generator and discriminator losses fluctuated significantly during training, reinforcing that adversarial loss values alone are insufficient for evaluating generated image quality.

## Engineering Decisions

- Used `BCEWithLogitsLoss` instead of a separate sigmoid activation followed by binary cross-entropy loss for improved numerical stability.
- Used `ConvTranspose2d` layers in the generator to progressively transform latent noise into spatial image representations.
- Used `Conv2d` layers in the discriminator to extract spatial features from RGB images.
- Used Adam optimization with `beta1 = 0.5` and `beta2 = 0.999` for adversarial training.
- Used separate label representations for the generator and discriminator. The generator receives compact `10×1×1` class tensors, while the discriminator receives spatial `10×32×32` label maps.
- Detached generated images during discriminator optimization using `.detach()` to prevent discriminator backpropagation from updating generator parameters.
- Used fixed latent noise during visualization so changes in generated samples could be compared across training epochs.

## Model Comparison

| Model | Dataset | Architecture | Conditioning | Primary Observation |
|---|---|---|---|---|
| Vanilla GAN | MNIST / Fashion-MNIST | Fully Connected | None | Generated samples from simpler image distributions but lacked explicit spatial modelling |
| DCGAN | CIFAR-10 | Convolutional | None | Improved spatial feature representation on RGB images |
| Conditional GAN | CIFAR-10 | Convolutional | Class Labels | Enabled class-specific generation, with generation quality varying across classes |

## Training Configuration

| Parameter | Value |
|---|---|
| Framework | PyTorch |
| Dataset | CIFAR-10 |
| Image Size | 32×32 RGB |
| Latent Dimension | 100 |
| Batch Size | 64 |
| Optimizer | Adam |
| Learning Rate | 0.0002 |
| Beta 1 | 0.5 |
| Beta 2 | 0.999 |
| Loss Function | BCEWithLogitsLoss |

## Repository Structure

```text
generative-image-modelling-toolkit/
│
├── images/
│   ├── dcgan_final.png
│   ├── cgan_horse_epoch50.png
│   ├── cgan_airplane_epoch50.png
│   └── cgan_airplane_epoch100.png
│
├── .gitignore
├── README.md
├── cgan.py
├── dcgan.py
├── gan.py
└── requirements.txt
```

## Installation and Usage

Clone the repository:

```bash
git clone https://github.com/RadicalAxis/generative-image-modelling-toolkit.git
cd generative-image-modelling-toolkit
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Run any of the three training scripts:

​```bash
python gan.py      # Vanilla GAN (MNIST / Fashion-MNIST)
python dcgan.py     # DCGAN (CIFAR-10)
python cgan.py      # Conditional GAN (CIFAR-10)
​```

The relevant dataset will be downloaded automatically when a script is executed.

Trained generator and discriminator weights are saved after training under `checkpoints/`.

## Future Work

- Implement Pix2Pix for paired image-to-image translation.
- Explore alternative conditioning mechanisms for improved class fidelity.
- Add quantitative evaluation metrics such as Fréchet Inception Distance (FID).
- Compare conditional generation performance across all CIFAR-10 classes.

## Technologies

Python · PyTorch · Torchvision · Matplotlib · Deep Learning · Computer Vision · Generative Adversarial Networks
