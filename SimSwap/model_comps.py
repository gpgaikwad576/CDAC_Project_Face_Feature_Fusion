#%%
import torch
import torch.nn as nn
import torch.nn.functional as F
#%%
class F_mapping(nn.Module):

    def __init__(self, latent_size=512, n_blocks=9, hidden_size=256):
        super(F_mapping, self).__init__()

        self.n_blocks = n_blocks

        self.fc1 = nn.Linear(latent_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, latent_size * n_blocks)

        self.activation = nn.LeakyReLU(0.2)

    def forward(self, z):
        out = self.activation(self.fc1(z))
        out = self.activation(self.fc2(out))
        out = self.fc3(out)

        # Reshape to [B, n_blocks, latent_size]
        out = out.view(-1, self.n_blocks, out.size(-1) // self.n_blocks)

        return out
#%%
class DownBlockPatch(nn.Module):

    def __init__(self, in_channels, out_channels):
        super(DownBlockPatch, self).__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=2, padding=1),
            nn.InstanceNorm2d(out_channels),
            nn.ReLU(True)
        )

    def forward(self, x):
        return self.conv(x)
#%%
class UpBlockPatch(nn.Module):

    def __init__(self, in_channels, out_channels):
        super(UpBlockPatch, self).__init__()

        self.conv = nn.Sequential(
            nn.ConvTranspose2d(in_channels, out_channels,
                             kernel_size=4, stride=2, padding=1),
            nn.InstanceNorm2d(out_channels),
            nn.ReLU(True)
        )

    def forward(self, x):
        return self.conv(x)
#%%
class AdaptiveInstanceNorm(nn.Module):

    def __init__(self, num_features, latent_size=512):
        super(AdaptiveInstanceNorm, self).__init__()

        self.norm = nn.InstanceNorm2d(num_features, affine=False)

        # Style transformation: predicts scale (gamma) and shift (beta)
        self.fc = nn.Linear(latent_size, num_features * 2)

    def forward(self, x, style):

        h = self.norm(x)

        style_params = self.fc(style)
        gamma, beta = style_params.chunk(2, dim=1)

        gamma = gamma.unsqueeze(2).unsqueeze(3)
        beta = beta.unsqueeze(2).unsqueeze(3)

        out = gamma * h + beta

        return out
#%%
class ResBlock_Adain(nn.Module):
    """
    Residual block with Adaptive Instance Normalization
    """

    def __init__(self, dim, latent_size=512):
        super(ResBlock_Adain, self).__init__()

        self.conv1 = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1)

        self.norm1 = AdaptiveInstanceNorm(dim, latent_size)
        self.norm2 = AdaptiveInstanceNorm(dim, latent_size)

        self.activation = nn.ReLU(True)

    def forward(self, x, style):
        """
        Args:
            x: Feature map [B, C, H, W]
            style: Style code [B, latent_size]

        Returns:
            out: Output feature map [B, C, H, W]
        """
        residual = x

        out = self.conv1(x)
        out = self.norm1(out, style)
        out = self.activation(out)

        out = self.conv2(out)
        out = self.norm2(out, style)

        out = out + residual
        return out
#%%
class Generator_Adain_Upsample(nn.Module):
    """
    Generator model for face swapping using AdaIN
    Architecture: Encoder -> AdaIN Residual Blocks -> Decoder
    """

    def __init__(self, input_nc=3, output_nc=3, latent_size=512, n_blocks=9, ngf=64):
        super(Generator_Adain_Upsample, self).__init__()

        self.n_blocks = n_blocks

        # ============ Encoder ============
        self.encoder = nn.Sequential(
            nn.ReflectionPad2d(3),
            nn.Conv2d(input_nc, ngf, kernel_size=7, padding=0),
            nn.InstanceNorm2d(ngf),
            nn.ReLU(True)
        )

        # Downsampling layers
        self.down1 = DownBlockPatch(ngf, ngf * 2)      # 64 -> 128
        self.down2 = DownBlockPatch(ngf * 2, ngf * 4)  # 128 -> 256

        # ============ Style Mapping Network ============
        self.mapping = F_mapping(latent_size, n_blocks=n_blocks)

        # ============ AdaIN Residual Blocks ============
        self.res_blocks = nn.ModuleList()
        for i in range(n_blocks):
            self.res_blocks.append(ResBlock_Adain(ngf * 4, latent_size))

        # ============ Decoder ============
        # Upsampling layers
        self.up1 = UpBlockPatch(ngf * 4, ngf * 2)  # 256 -> 128
        self.up2 = UpBlockPatch(ngf * 2, ngf)      # 128 -> 64

        # Final output layer
        self.decoder = nn.Sequential(
            nn.ReflectionPad2d(3),
            nn.Conv2d(ngf, output_nc, kernel_size=7, padding=0),
            nn.Tanh()
        )

    def forward(self, x, latent):
        """
        Forward pass

        Args:
            x: Target image [B, 3, H, W] normalized to [-1, 1]
            latent: Source latent code [B, 512]

        Returns:
            out: Swapped face [B, 3, H, W] in range [-1, 1]
        """
        # Encode target image
        out = self.encoder(x)      # [B, 64, H, W]
        out = self.down1(out)      # [B, 128, H/2, W/2]
        out = self.down2(out)      # [B, 256, H/4, W/4]

        # Map latent to style codes for each block
        style_codes = self.mapping(latent)  # [B, n_blocks, 512]

        # Apply residual blocks with AdaIN
        for i, res_block in enumerate(self.res_blocks):
            out = res_block(out, style_codes[:, i])

        # Decode
        out = self.up1(out)   # [B, 128, H/2, W/2]
        out = self.up2(out)   # [B, 64, H, W]
        out = self.decoder(out)  # [B, 3, H, W]

        return out
#%%
class Discriminator(nn.Module):
    """
    PatchGAN Discriminator
    Classifies whether image patches are real or fake
    """

    def __init__(self, input_nc=3, ndf=64, n_layers=3):
        super(Discriminator, self).__init__()

        # Build discriminator architecture
        sequence = [
            nn.Conv2d(input_nc, ndf, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, True)
        ]

        nf_mult = 1
        for n in range(1, n_layers):
            nf_mult_prev = nf_mult
            nf_mult = min(2 ** n, 8)
            sequence += [
                nn.Conv2d(ndf * nf_mult_prev, ndf * nf_mult,
                         kernel_size=4, stride=2, padding=1),
                nn.InstanceNorm2d(ndf * nf_mult),
                nn.LeakyReLU(0.2, True)
            ]

        nf_mult_prev = nf_mult
        nf_mult = min(2 ** n_layers, 8)
        sequence += [
            nn.Conv2d(ndf * nf_mult_prev, ndf * nf_mult,
                     kernel_size=4, stride=1, padding=1),
            nn.InstanceNorm2d(ndf * nf_mult),
            nn.LeakyReLU(0.2, True)
        ]

        # Final classification layer
        sequence += [
            nn.Conv2d(ndf * nf_mult, 1, kernel_size=4, stride=1, padding=1)
        ]

        self.model = nn.Sequential(*sequence)

    def forward(self, x):
        """
        Args:
            x: Input image [B, 3, H, W]

        Returns:
            out: Discriminator scores [B, 1, H', W']
        """
        return self.model(x)
#%%
def create_generator(latent_size=512, n_blocks=9, ngf=64):
    """
    Create generator model

    Args:
        latent_size: Size of latent code (default: 512 for ArcFace)
        n_blocks: Number of residual blocks (default: 9)
        ngf: Number of generator filters (default: 64)

    Returns:
        generator: Generator model
    """
    return Generator_Adain_Upsample(
        input_nc=3,
        output_nc=3,
        latent_size=latent_size,
        n_blocks=n_blocks,
        ngf=ngf
    )
#%%
def create_discriminator(input_nc=3, ndf=64, n_layers=3):
    """
    Create discriminator model

    Args:
        input_nc: Number of input channels (default: 3 for RGB)
        ndf: Number of discriminator filters (default: 64)
        n_layers: Number of layers (default: 3)

    Returns:
        discriminator: Discriminator model
    """
    return Discriminator(input_nc=input_nc, ndf=ndf, n_layers=n_layers)
#%%
def load_generator_checkpoint(checkpoint_path, device='cuda', latent_size=512, n_blocks=9):
    """
    Load generator from checkpoint file

    Args:
        checkpoint_path: Path to checkpoint file (.pth)
        device: Device to load model on ('cuda' or 'cpu')
        latent_size: Latent code size (default: 512)
        n_blocks: Number of residual blocks (default: 9)

    Returns:
        generator: Loaded generator model in eval mode
    """
    # Create model
    generator = create_generator(latent_size=latent_size, n_blocks=n_blocks)

    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)

    # Handle different checkpoint formats
    if isinstance(checkpoint, dict):
        if 'netG_state_dict' in checkpoint:
            state_dict = checkpoint['netG_state_dict']
        elif 'generator' in checkpoint:
            state_dict = checkpoint['generator']
        elif 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        elif 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        else:
            # Assume checkpoint is the state dict itself
            state_dict = checkpoint
    else:
        state_dict = checkpoint

    # Load weights
    generator.load_state_dict(state_dict)
    generator = generator.to(device)
    generator.eval()

    print(f"✓ Loaded generator from {checkpoint_path}")

    return generator
#%%
def initialize_weights(model):
    """
    Initialize model weights using Xavier/He initialization

    Args:
        model: PyTorch model
    """
    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0, 0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, (nn.BatchNorm2d, nn.InstanceNorm2d)):
            if m.weight is not None:
                nn.init.constant_(m.weight, 1)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
#%%
# ============ Compatibility Functions ============

def create_model(args):
    """
    Create model based on arguments (for compatibility with original code)

    Args:
        args: Arguments object with model configuration

    Returns:
        model: Generator model
    """
    latent_size = getattr(args, 'latent_size', 512)
    n_blocks = getattr(args, 'n_blocks', 9)
    ngf = getattr(args, 'ngf', 64)

    model = create_generator(latent_size=latent_size, n_blocks=n_blocks, ngf=ngf)
    initialize_weights(model)

    return model
#%%
def define_D(input_nc=3, ndf=64, n_layers_D=3, norm='instance'):
    """
    Define discriminator (for compatibility with original code)

    Args:
        input_nc: Number of input channels
        ndf: Number of filters
        n_layers_D: Number of layers
        norm: Normalization type (not used, always InstanceNorm)

    Returns:
        discriminator: Discriminator model
    """
    model = create_discriminator(input_nc=input_nc, ndf=ndf, n_layers=n_layers_D)
    initialize_weights(model)

    return model
#%%
# ============ Testing ============

def test_models():
    """
    Test function to verify models work correctly
    """
    print("Testing model creation...")

    # Test generator
    print("\n1. Testing Generator:")
    generator = create_generator()
    print(f"   ✓ Generator created")
    print(f"   Parameters: {sum(p.numel() for p in generator.parameters()):,}")

    # Test forward pass
    dummy_target = torch.randn(2, 3, 128, 128)
    dummy_latent = torch.randn(2, 512)

    with torch.no_grad():
        output = generator(dummy_target, dummy_latent)

    print(f"   Input shape: {dummy_target.shape}")
    print(f"   Latent shape: {dummy_latent.shape}")
    print(f"   Output shape: {output.shape}")
    assert output.shape == dummy_target.shape, "Output shape mismatch!"
    print(f"   ✓ Forward pass successful")

    # Test discriminator
    print("\n2. Testing Discriminator:")
    discriminator = create_discriminator()
    print(f"   ✓ Discriminator created")
    print(f"   Parameters: {sum(p.numel() for p in discriminator.parameters()):,}")

    with torch.no_grad():
        disc_output = discriminator(dummy_target)

    print(f"   Input shape: {dummy_target.shape}")
    print(f"   Output shape: {disc_output.shape}")
    print(f"   ✓ Forward pass successful")

    print("\n✓ All tests passed!")


if __name__ == "__main__":
    test_models()