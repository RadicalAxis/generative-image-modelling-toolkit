import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

import matplotlib.pyplot as plt


# ==========================================
# Configuration
# ==========================================

device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

batch_size = 64
learning_rate = 0.0002
beta1 = 0.5
beta2 = 0.999
num_epochs = 75

latent_dim = 100


# ==========================================
# Dataset
# ==========================================

transform = transforms.Compose(
    [
        transforms.ToTensor(),

        transforms.Normalize(
            (0.5, 0.5, 0.5),  # Mean of RGB channels
            (0.5, 0.5, 0.5)   # Standard deviation of RGB channels
        )
    ]
)

dataset = datasets.CIFAR10(
    root="./data",
    train=True,
    transform=transform,
    download=True
)

train_loader = DataLoader(
    dataset,
    batch_size=batch_size,
    shuffle=True
)


# ==========================================
# Fixed Noise for Visualization
# ==========================================

fixed_noise = torch.randn(
    16,
    latent_dim,
    1,
    1,
    device=device
)


# ==========================================
# Generator
# ==========================================

class Generator(nn.Module):

    def __init__(self):
        super().__init__()

        self.model = nn.Sequential(

            nn.ConvTranspose2d(
                latent_dim,
                512,
                kernel_size=4,
                stride=1,
                padding=0
            ),
            nn.BatchNorm2d(512),
            nn.ReLU(),

            nn.ConvTranspose2d(
                512,
                256,
                kernel_size=4,
                stride=2,
                padding=1
            ),
            nn.BatchNorm2d(256),
            nn.ReLU(),

            nn.ConvTranspose2d(
                256,
                128,
                kernel_size=4,
                stride=2,
                padding=1
            ),
            nn.BatchNorm2d(128),
            nn.ReLU(),

            nn.ConvTranspose2d(
                128,
                3,
                kernel_size=4,
                stride=2,
                padding=1
            ),

            nn.Tanh()
        )

    def forward(self, x):
        return self.model(x)


# ==========================================
# Discriminator
# ==========================================

class Discriminator(nn.Module):

    def __init__(self):
        super().__init__()

        self.model = nn.Sequential(

            nn.Conv2d(
                in_channels=3,
                out_channels=64,
                kernel_size=4,
                stride=2,
                padding=1
            ),
            nn.LeakyReLU(0.2),

            nn.Conv2d(
                in_channels=64,
                out_channels=128,
                kernel_size=4,
                stride=2,
                padding=1
            ),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2),

            nn.Conv2d(
                in_channels=128,
                out_channels=256,
                kernel_size=4,
                stride=2,
                padding=1
            ),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2),

            nn.Conv2d(
                in_channels=256,
                out_channels=1,
                kernel_size=4,
                stride=1,
                padding=0
            )
        )

    def forward(self, x):
        return self.model(x)


# ==========================================
# Initialize Models
# ==========================================

G = Generator().to(device)
D = Discriminator().to(device)


# ==========================================
# Loss Function and Optimizers
# ==========================================

adversarial_loss = nn.BCEWithLogitsLoss()

optimizer_G = torch.optim.Adam(
    G.parameters(),
    lr=learning_rate,
    betas=(beta1, beta2)
)

optimizer_D = torch.optim.Adam(
    D.parameters(),
    lr=learning_rate,
    betas=(beta1, beta2)
)


# ==========================================
# Training Loop
# ==========================================

for epoch in range(num_epochs):

    for real_images, _ in train_loader:

        real_images = real_images.to(device)

        current_batch_size = real_images.size(0)


        # ==========================================
        # Train Discriminator
        # ==========================================

        # Train discriminator on real images

        real_predictions = D(real_images)

        real_labels = torch.ones_like(
            real_predictions
        )

        real_loss = adversarial_loss(
            real_predictions,
            real_labels
        )


        # Train discriminator on generated images

        noise = torch.randn(
            current_batch_size,
            latent_dim,
            1,
            1,
            device=device
        )

        fake_images = G(noise)

        fake_predictions = D(
            fake_images.detach()
        )

        fake_labels = torch.zeros_like(
            fake_predictions
        )

        fake_loss = adversarial_loss(
            fake_predictions,
            fake_labels
        )


        # Calculate total discriminator loss

        d_loss = real_loss + fake_loss

        optimizer_D.zero_grad()

        d_loss.backward()

        optimizer_D.step()


        # ==========================================
        # Train Generator
        # ==========================================

        noise = torch.randn(
            current_batch_size,
            latent_dim,
            1,
            1,
            device=device
        )

        fake_images = G(noise)

        predictions = D(fake_images)

        # Generator wants the discriminator to
        # classify generated images as real

        generator_labels = torch.ones_like(
            predictions
        )

        g_loss = adversarial_loss(
            predictions,
            generator_labels
        )

        optimizer_G.zero_grad()

        g_loss.backward()

        optimizer_G.step()


    # ==========================================
    # Print Training Progress
    # ==========================================

    print(
        f"Epoch {epoch + 1}/{num_epochs}",
        f"D Loss: {d_loss.item():.4f}",
        f"G Loss: {g_loss.item():.4f}"
    )


    # ==========================================
    # Visualize Generated Images
    # ==========================================

    if (epoch + 1) % 5 == 0:

        with torch.no_grad():

            samples = G(fixed_noise)

            fig, axes = plt.subplots(
                4,
                4,
                figsize=(6, 6)
            )

            for i in range(16):

                row = i // 4
                col = i % 4

                image = (
                    samples[i]
                    .detach()
                    .cpu()
                    .permute(1, 2, 0)
                )

                # Convert image values from
                # [-1, 1] back to [0, 1]

                image = (image + 1) / 2

                axes[row, col].imshow(image)
                axes[row, col].axis("off")

            plt.show()