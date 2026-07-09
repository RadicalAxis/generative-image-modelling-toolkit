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
num_epochs = 50

latent_dim = 100


# ==========================================
# Dataset
# ==========================================

transform = transforms.Compose(
    [
        transforms.ToTensor(),
        transforms.Normalize(
            (0.5,),
            (0.5,)
        )
    ]
)

dataset = datasets.FashionMNIST(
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
    device=device
)


# ==========================================
# Generator
# ==========================================

class Generator(nn.Module):

    def __init__(self):
        super().__init__()

        self.model = nn.Sequential(

            nn.Linear(
                latent_dim,
                256
            ),
            nn.ReLU(),

            nn.Linear(
                256,
                512
            ),
            nn.ReLU(),

            nn.Linear(
                512,
                1024
            ),
            nn.ReLU(),

            nn.Linear(
                1024,
                784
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

            nn.Linear(
                784,
                512
            ),
            nn.LeakyReLU(0.2),

            nn.Linear(
                512,
                256
            ),
            nn.LeakyReLU(0.2),

            nn.Linear(
                256,
                1
            ),

            nn.Sigmoid()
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

adversarial_loss = nn.BCELoss()

optimizer_G = torch.optim.Adam(
    G.parameters(),
    lr=learning_rate
)

optimizer_D = torch.optim.Adam(
    D.parameters(),
    lr=learning_rate
)


# ==========================================
# Training Loop
# ==========================================

for epoch in range(num_epochs):

    for real_images, _ in train_loader:

        real_images = real_images.to(device)

        current_batch_size = real_images.size(0)

        # Flatten images from:
        # (batch_size, 1, 28, 28)
        # to:
        # (batch_size, 784)

        real_images = real_images.view(
            current_batch_size,
            784
        )


        # ==========================================
        # Train Discriminator
        # ==========================================

        # Train discriminator on real images

        real_predictions = D(real_images)

        real_labels = torch.ones(
            current_batch_size,
            1,
            device=device
        )

        real_loss = adversarial_loss(
            real_predictions,
            real_labels
        )


        # Train discriminator on generated images

        noise = torch.randn(
            current_batch_size,
            latent_dim,
            device=device
        )

        fake_images = G(noise)

        fake_predictions = D(
            fake_images.detach()
        )

        fake_labels = torch.zeros(
            current_batch_size,
            1,
            device=device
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
            device=device
        )

        fake_images = G(noise)

        predictions = D(fake_images)

        # Generator wants the discriminator to
        # classify generated images as real

        generator_labels = torch.ones(
            current_batch_size,
            1,
            device=device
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

            samples = samples.view(
                16,
                28,
                28
            )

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
                    .numpy()
                )

                # Convert image values from
                # [-1, 1] back to [0, 1]

                image = (image + 1) / 2

                axes[row, col].imshow(
                    image,
                    cmap="gray"
                )

                axes[row, col].axis("off")

            plt.show()