import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader


import matplotlib.pyplot as plt
import os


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
num_epochs = 50

latent_dim = 100
sample_class = 0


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
                latent_dim + 10,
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
                in_channels=13,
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

    for real_images, labels in train_loader:

        real_images = real_images.to(device)
        labels = labels.to(device)

        current_batch_size = real_images.size(0)


        # ------------------------------------------
        # Prepare Conditional Labels
        # ------------------------------------------

        one_hot_labels = F.one_hot(
            labels,
            num_classes=10
        ).float()

        one_hot_labels = one_hot_labels.unsqueeze(2)
        one_hot_labels = one_hot_labels.unsqueeze(3)

        # Generator receives labels of shape:
        # (batch_size, 10, 1, 1)

        generator_labels = one_hot_labels

        # Discriminator receives spatial label maps:
        # (batch_size, 10, 32, 32)

        discriminator_labels = one_hot_labels.repeat(
            1,
            1,
            32,
            32
        )


        # ==========================================
        # Train Discriminator
        # ==========================================

        # Train discriminator on real images

        real_input = torch.cat(
            (real_images, discriminator_labels),
            dim=1
        )

        real_pred = D(real_input)

        real_labels = torch.ones_like(real_pred)

        real_loss = adversarial_loss(
            real_pred,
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

        noise = torch.cat(
            (noise, generator_labels),
            dim=1
        )

        fake_images = G(noise)

        fake_input = torch.cat(
            (fake_images, discriminator_labels),
            dim=1
        )

        fake_preds = D(fake_input.detach())

        fake_labels = torch.zeros_like(fake_preds)

        fake_loss = adversarial_loss(
            fake_preds,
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

        noise = torch.cat(
            (noise, generator_labels),
            dim=1
        )

        fake_images = G(noise)

        fake_input = torch.cat(
            (fake_images, discriminator_labels),
            dim=1
        )

        predictions = D(fake_input)

        # Generator wants the discriminator to
        # classify generated images as real

        g_labels = torch.ones_like(predictions)

        g_loss = adversarial_loss(
            predictions,
            g_labels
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

            fixed_labels = torch.full(
                (16,),
                sample_class,
                device=device
            )

            fixed_labels = F.one_hot(
                fixed_labels,
                num_classes=10
            ).float()

            fixed_labels = fixed_labels.unsqueeze(2)
            fixed_labels = fixed_labels.unsqueeze(3)

            fixed_input = torch.cat(
                (fixed_noise, fixed_labels),
                dim=1
            )

            samples = G(fixed_input)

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

                image = (image + 1) / 2

                axes[row, col].imshow(image)
                axes[row, col].axis("off")

            plt.show()


# ==========================================
# Save Trained Models
# ==========================================

os.makedirs("checkpoints", exist_ok=True)

torch.save(
    G.state_dict(),
    "checkpoints/generator.pth"
)

torch.save(
    D.state_dict(),
    "checkpoints/discriminator.pth"
)