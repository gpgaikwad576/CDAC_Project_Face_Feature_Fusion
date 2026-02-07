#%%
import os
import sys
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import tensorboard
from torch.utils.tensorboard import SummaryWriter
import cv2
from tqdm import tqdm
#%%
from model_comps import create_generator, create_discriminator
from iresnet import iresnet50
from embedding_fusion import EmbeddingFusion
from multi_source_dataset import MultiSourceFaceDataset
#%%

if not torch.cuda.is_available():
    print("CUDA not available, patching model for CPU training...")

    # Save original cuda method
    original_cuda = torch.nn.Module.cuda


    # Override cuda() to use cpu() instead
    def cpu_fallback(self, device=None):
        return self.cpu()


    torch.nn.Module.cuda = cpu_fallback

"""

changes -> github reswapper

"""

from models.projected_model import fsModel

class MultiSourceTrainer:

    def __init__(self, args):
        self.args = args
        self.device =torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        emap_path = 'emap.npy'
        self.emap = np.load(emap_path)
        print(f"Loaded emap from {emap_path}")

        print(f"using device: {self.device}")

        # creating the directories
        self.checkpoint_dir = os.path.join('checkpoints', args.name)
        self.sample_dir = os.path.join('samples', args.name)
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        os.makedirs(self.sample_dir, exist_ok=True)

        # Initialize tensorboard
        if args.use_tensorboard:
            self.writer = SummaryWriter(os.path.join('runs', args.name))
        else:
            self.writer = None
        # to track the progress

        model = fsModel()

        class ModelOptions:
            pass

        opt = ModelOptions()
        opt.isTrain = True
        opt.gpu_ids = [0] if torch.cuda.is_available() else []
        opt.checkpoints_dir = args.load_pretrain if args.load_pretrain else 'checkpoints'
        opt.name = args.name
        opt.which_epoch = 'latest'
        opt.continue_train = bool(args.load_pretrain)
        opt.load_pretrain = args.load_pretrain
        opt.load_optimizer = args.load_optimizer
        opt.lr_g = args.lr_g
        opt.lr_d = args.lr_d
        opt.beta1 = 0.0
        opt.verbose = False

        model.initialize(opt)

        # Setup models
        self._setup_models(model)

        # Setup optimizers
        self._setup_optimizers(model)

        # Setup data
        self._setup_data()

        # Setup losses
        self._setup_losses()

        # Training state
        self.current_step = 0


    def _setup_models(self, model):
        """Initialize all models"""
        print("Setting up models...")

        # Generator
        # self.netG = create_generator(
        #     latent_size=512,
        #     n_blocks=self.args.n_blocks
        # )

        """
        CHANGE
        """
        self.netG = model.netG
        self.netG = self.netG.to(self.device)

        # Discriminator
        # self.netD = create_discriminator(
        #     input_nc=3,
        #     ndf=64,
        #     n_layers=3,
        # )
        """
        CHANGE
        """
        self.netD = model.netD
        self.netD = self.netD.to(self.device)

        # ArcFace for feature extraction - frozen
        self.arcface = iresnet50(fp16=False)
        arcface_weights = torch.load('arcface_w600k_r50.pth', map_location=self.device)
        self.arcface.load_state_dict(arcface_weights)
        self.arcface = self.arcface.to(self.device)
        self.arcface.eval()

        # Freeze ArcFace
        for param in self.arcface.parameters():
            param.requires_grad = False

        # Embedding fusion module
        self.fusion_module = EmbeddingFusion(
            # fusion_method=self.args.fusion_method,
            embedding_dim=512
        )

        print(f"Generator parameters: {sum(p.numel() for p in self.netG.parameters()):,}")
        print(f"Discriminator parameters: {sum(p.numel() for p in self.netD.parameters()):,}")

    def _setup_optimizers(self, model):
        """Setup optimizers for generator and discriminator"""

        """
        CHANGE
        """
        # self.optimizer_G = optim.Adam(
        #     self.netG.parameters(),
        #     lr=self.args.lr_g,
        #     betas=(0.0, 0.999)
        # )

        self.optimizer_G = model.optimizer_G
        self.optimizer_D = model.optimizer_D

        # self.optimizer_D = optim.Adam(
        #     self.netD.parameters(),
        #     lr=self.args.lr_d,
        #     betas=(0.0, 0.999)
        # )

    def _setup_data(self):
        """Setup datasets and dataloaders"""
        print("Setting up datasets...")

        # Training dataset
        self.train_dataset = MultiSourceFaceDataset(
            data_root=self.args.dataset,
            num_sources=self.args.num_sources,
            min_sources=self.args.min_sources,
            image_size=self.args.image_size,
            is_train=True
        )

        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=self.args.batchSize,
            shuffle=True,
            num_workers=self.args.num_workers,
            drop_last=True
        )

        print(f"Training samples: {len(self.train_dataset)}")

    def _setup_losses(self):
        """Setup loss functions"""
        # Adversarial loss
        self.criterion_GAN = nn.MSELoss()

        # L1 reconstruction loss
        self.criterion_L1 = nn.L1Loss()

        # Perceptual loss (using ArcFace features)
        self.criterion_feat = nn.L1Loss()

        # Cosine similarity loss for identity (more effective than L1 for embeddings)
        self.criterion_cos = nn.CosineSimilarity(dim=1)

    def extract_arcface_features(self, images):
        """
        Extract ArcFace embeddings from images

        Args:
            images: Tensor of shape [B, 3, H, W] normalized to [-1, 1]

        Returns:
            embeddings: Tensor of shape [B, 512]
        """
        # ArcFace expects [B, 3, 112, 112] with values in [0, 255]
        # First denormalize from [-1, 1] to [0, 1]
        images_01 = (images + 1.0) / 2.0

        # Resize to 112x112
        images_resized = torch.nn.functional.interpolate(
            images_01,
            size=(112, 112),
            mode='bilinear',
            align_corners=False
        )

        # Scale to [0, 255]
        images_255 = images_resized * 255.0

        # Extract features
        with torch.no_grad():
            embeddings = self.arcface(images_255)

        return embeddings


    def apply_emap_transform(self, embeddings):
        """
        Apply emap transformation to embeddings

        Args:
            embeddings: numpy array or torch tensor of shape [B, 512]

        Returns:
            transformed: Tensor of shape [B, 512]
        """
        if isinstance(embeddings, torch.Tensor):
            embeddings_np = embeddings.cpu().numpy()
        else:
            embeddings_np = embeddings

        # Apply transformation
        transformed_np = np.dot(embeddings_np, self.emap)

        # Normalize
        transformed_np = transformed_np / np.linalg.norm(
            transformed_np, axis=1, keepdims=True
        )

        ## Convert back to tensor
        transformed = torch.from_numpy(transformed_np).float().to(self.device)

        return transformed

    def fuse_source_embeddings(self, source_images_batch):
        """
        Extract and fuse embeddings from multiple source images

        Args:
            source_images_batch: Tensor of shape [B, num_sources, 3, H, W]

        Returns:
            unified_embeddings: Tensor of shape [B, 512]
        """
        batch_size, num_sources, C, H, W = source_images_batch.shape

        # Reshape to [B*num_sources, 3, H, W]
        source_images_flat = source_images_batch.view(-1, C, H, W)

        # Extract embeddings
        all_embeddings = self.extract_arcface_features(source_images_flat)

        # Reshape back to [B, num_sources, 512]
        all_embeddings = all_embeddings.view(batch_size, num_sources, -1)

        # Fuse embeddings for each sample in batch
        unified_embeddings = []
        for i in range(batch_size):
            embeddings = all_embeddings[i].cpu().numpy()  # [num_sources, 512]
            unified = self.fusion_module.fn_fusion(embeddings)
            unified_embeddings.append(unified)

        # Stack into batch
        unified_embeddings = np.vstack(unified_embeddings)  # [B, 512]
        unified_embeddings = torch.from_numpy(unified_embeddings).float().to(self.device)

        return unified_embeddings


    # def train_step(self, batch):
    #     """
    #     Single training step
    #
    #     Args:
    #         batch: Dictionary from dataloader
    #
    #     Returns:
    #         losses: Dictionary of loss values
    #     """
    #     source_images = batch['source_images'].to(self.device)  # [B, num_sources, 3, H, W]
    #     target_images = batch['target_image'].to(self.device)   # [B, 3, H, W]
    #
    #     # Extract and fuse source embeddings
    #     unified_embeddings = self.fuse_source_embeddings(source_images)
    #
    #     # Apply emap transformation
    #     source_latents = self.apply_emap_transform(unified_embeddings)
    #
    #     # Generate fake images
    #     fake_images = self.netG(target_images, source_latents)
    #
    #     # ========== Train Discriminator ==========
    #     self.optimizer_D.zero_grad()
    #
    #     # Real loss
    #     pred_real = self.netD(target_images, None)
    #     if isinstance(pred_real, tuple):
    #         loss_D_real = sum([self.criterion_GAN(p, torch.ones_like(p)) for p in pred_real]) / len(pred_real)
    #     else:
    #         loss_D_real = self.criterion_GAN(pred_real, torch.ones_like(pred_real))
    #
    #     # Fake loss
    #     pred_fake = self.netD(fake_images.detach())
    #     if isinstance(pred_fake, tuple):
    #         loss_D_fake = sum([self.criterion_GAN(p, torch.zeros_like(p)) for p in pred_fake]) / len(pred_fake)
    #     else:
    #         loss_D_fake = self.criterion_GAN(pred_fake, torch.zeros_like(pred_fake))
    #
    #     # Combined loss
    #     loss_D = (loss_D_real + loss_D_fake) * 0.5
    #     loss_D.backward()
    #     self.optimizer_D.step()
    #
    #     # ========== Train Generator ==========
    #     self.optimizer_G.zero_grad()
    #
    #     # Adversarial loss
    #     pred_fake = self.netD(fake_images)
    #     if isinstance(pred_fake, tuple):
    #         loss_G_GAN = sum([self.criterion_GAN(p, torch.ones_like(p)) for p in pred_fake]) / len(pred_fake)
    #     else:
    #         loss_G_GAN = self.criterion_GAN(pred_fake, torch.ones_like(pred_fake))
    #
    #     # Reconstruction loss
    #     loss_G_L1 = self.criterion_L1(fake_images, target_images)
    #
    #     # Feature matching loss (perceptual)
    #     # Extract features from real and fake
    #     feat_real = self.extract_arcface_features(target_images)
    #     feat_fake = self.extract_arcface_features(fake_images)
    #     loss_G_feat = self.criterion_feat(feat_fake, feat_real)
    #
    #     # Identity preservation loss
    #     # The generated face should have similar identity to source
    #     loss_G_id = self.criterion_feat(feat_fake, unified_embeddings)
    #
    #     # Combined generator loss
    #     loss_G = (
    #         loss_G_GAN +
    #         self.args.lambda_L1 * loss_G_L1 +
    #         self.args.lambda_feat * loss_G_feat +
    #         self.args.lambda_id * loss_G_id
    #     )
    #
    #     loss_G.backward()
    #     self.optimizer_G.step()
    #
    #     # Return losses
    #     losses = {
    #         'D_total': loss_D.item(),
    #         'D_real': loss_D_real.item(),
    #         'D_fake': loss_D_fake.item(),
    #         'G_total': loss_G.item(),
    #         'G_GAN': loss_G_GAN.item(),
    #         'G_L1': loss_G_L1.item(),
    #         'G_feat': loss_G_feat.item(),
    #         'G_id': loss_G_id.item()
    #     }
    #
    #     return losses, fake_images

    def train_step(self, batch):
        """
        Single training step
        """
        source_images = batch['source_images'].to(self.device)  # [B, num_sources, 3, H, W]
        target_images = batch['target_image'].to(self.device)  # [B, 3, H, W]

        # Extract and fuse source embeddings
        unified_embeddings = self.fuse_source_embeddings(source_images)

        # Apply emap transformation
        source_latents = self.apply_emap_transform(unified_embeddings)

        # Generate fake images
        fake_images = self.netG(target_images, source_latents)

        # ========== Train Discriminator ==========
        self.optimizer_D.zero_grad()

        # Real loss
        pred_real = self.netD(target_images, None)
        # FIX: Filter out dictionaries (features) and only keep Tensors (logits)
        if isinstance(pred_real, (tuple, list)):
            valid_preds = [p for p in pred_real if isinstance(p, torch.Tensor)]
            loss_D_real = sum([self.criterion_GAN(p, torch.ones_like(p)) for p in valid_preds]) / len(valid_preds)
        else:
            loss_D_real = self.criterion_GAN(pred_real, torch.ones_like(pred_real))

        # Fake loss
        pred_fake = self.netD(fake_images.detach(), None)
        # FIX: Filter out dictionaries (features)
        if isinstance(pred_fake, (tuple, list)):
            valid_preds = [p for p in pred_fake if isinstance(p, torch.Tensor)]
            loss_D_fake = sum([self.criterion_GAN(p, torch.zeros_like(p)) for p in valid_preds]) / len(valid_preds)
        else:
            loss_D_fake = self.criterion_GAN(pred_fake, torch.zeros_like(pred_fake))

        # Combined loss
        loss_D = (loss_D_real + loss_D_fake) * 0.5
        loss_D.backward()
        self.optimizer_D.step()

        # ========== Train Generator ==========
        self.optimizer_G.zero_grad()

        # Adversarial loss
        pred_fake = self.netD(fake_images, None)
        # FIX: Filter out dictionaries (features)
        if isinstance(pred_fake, (tuple, list)):
            valid_preds = [p for p in pred_fake if isinstance(p, torch.Tensor)]
            loss_G_GAN = sum([self.criterion_GAN(p, torch.ones_like(p)) for p in valid_preds]) / len(valid_preds)
        else:
            loss_G_GAN = self.criterion_GAN(pred_fake, torch.ones_like(pred_fake))

        # Reconstruction loss
        loss_G_L1 = self.criterion_L1(fake_images, target_images)

        # Feature matching loss (perceptual) - disabled by default as it pushes toward target
        feat_fake = self.extract_arcface_features(fake_images)
        if self.args.lambda_feat > 0:
            feat_real = self.extract_arcface_features(target_images)
            loss_G_feat = self.criterion_feat(feat_fake, feat_real)
        else:
            loss_G_feat = torch.tensor(0.0, device=self.device)

        # Identity preservation loss using COSINE SIMILARITY
        # The generated face should have similar identity to SOURCE (not target!)
        # Cosine similarity ranges from -1 to 1, we want to maximize it (minimize 1 - cos_sim)
        cos_sim = self.criterion_cos(feat_fake, unified_embeddings)
        loss_G_id = (1.0 - cos_sim).mean()  # Convert to loss (0 when identical)

        # Combined generator loss
        loss_G = (
                loss_G_GAN +
                self.args.lambda_L1 * loss_G_L1 +
                self.args.lambda_feat * loss_G_feat +
                self.args.lambda_id * loss_G_id
        )

        loss_G.backward()
        self.optimizer_G.step()

        # Return losses
        losses = {
            'D_total': loss_D.item(),
            'D_real': loss_D_real.item(),
            'D_fake': loss_D_fake.item(),
            'G_total': loss_G.item(),
            'G_GAN': loss_G_GAN.item(),
            'G_L1': loss_G_L1.item(),
            'G_feat': loss_G_feat.item(),
            'G_id': loss_G_id.item()
        }

        return losses, fake_images

    def train(self):
        """Main training loop"""
        print(f"\nStarting training from step {self.current_step}...")
        print(f"Total steps: {self.args.total_steps}")

        while self.current_step < self.args.total_steps:
            for batch in tqdm(self.train_loader, desc=f"Step {self.current_step}"):
                # Training step
                losses, fake_images = self.train_step(batch)

                # Log losses
                if self.writer and self.current_step % self.args.log_freq == 0:
                    for key, value in losses.items():
                        self.writer.add_scalar(f'Loss/{key}', value, self.current_step)

                # Print losses
                if self.current_step % self.args.print_freq == 0:
                    loss_str = ', '.join([f"{k}: {v:.4f}" for k, v in losses.items()])
                    print(f"\nStep {self.current_step}: {loss_str}")

                # Save samples
                if self.current_step % self.args.sample_freq == 0:
                    self.save_samples(batch, fake_images)

                # Save checkpoint
                if self.current_step % self.args.model_freq == 0:
                    self.save_checkpoint()

                self.current_step += 1

                if self.current_step >= self.args.total_steps:
                    break

        print("\nTraining completed!")
        self.save_checkpoint(final=True)

    def save_samples(self, batch, fake_images):
        """Save sample images"""
        target_images = batch['target_image']
        source_images = batch['source_images']

        # Take first sample from batch
        target = target_images[0].cpu()
        sources = source_images[0].cpu()  # [num_sources, 3, H, W]
        fake = fake_images[0].cpu()

        # Denormalize from [-1, 1] to [0, 255]
        def denorm(img):
            img = (img + 1.0) / 2.0
            img = img.clamp(0, 1)
            img = (img * 255).byte()
            return img.permute(1, 2, 0).numpy()

        target_img = denorm(target)
        fake_img = denorm(fake)

        # Create grid with source images, target, and result
        num_sources = sources.shape[0]
        source_imgs = [denorm(sources[i]) for i in range(num_sources)]

        # Concatenate horizontally
        grid = np.concatenate(source_imgs + [target_img, fake_img], axis=1)

        # Save
        save_path = os.path.join(self.sample_dir, f'step_{self.current_step}.jpg')
        cv2.imwrite(save_path, cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))

        print(f"Saved sample to {save_path}")

    def save_checkpoint(self, final=False):
        """Save model checkpoint"""
        suffix = 'final' if final else str(self.current_step)

        checkpoint = {
            'step': self.current_step,
            'netG_state_dict': self.netG.state_dict(),
            'netD_state_dict': self.netD.state_dict(),
            'optimizer_G_state_dict': self.optimizer_G.state_dict(),
            'optimizer_D_state_dict': self.optimizer_D.state_dict(),
            'args': self.args
        }

        checkpoint_path = os.path.join(self.checkpoint_dir, f'checkpoint_{suffix}.pth')
        torch.save(checkpoint, checkpoint_path)
        print(f"Saved checkpoint to {checkpoint_path}")

    def _load_checkpoint(self):
        """Load checkpoint from directory"""
        if not os.path.isdir(self.args.load_pretrain):
            print(f"Checkpoint directory {self.args.load_pretrain} not found")
            return

        # Find latest checkpoint
        checkpoints = [
            f for f in os.listdir(self.args.load_pretrain)
            if f.startswith('checkpoint_') and f.endswith('.pth')
        ]

        if not checkpoints:
            print("No checkpoints found")
            return

        # Load latest
        latest_checkpoint = sorted(checkpoints)[-1]
        checkpoint_path = os.path.join(self.args.load_pretrain, latest_checkpoint)

        print(f"Loading checkpoint from {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        self.netG.load_state_dict(checkpoint['netG_state_dict'])
        self.netD.load_state_dict(checkpoint['netD_state_dict'])

        if self.args.load_optimizer:
            self.optimizer_G.load_state_dict(checkpoint['optimizer_G_state_dict'])
            self.optimizer_D.load_state_dict(checkpoint['optimizer_D_state_dict'])

        self.current_step = checkpoint['step']
        print(f"Resumed from step {self.current_step}")


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser()

    # Dataset
    parser.add_argument('--dataset', type=str, required=True, help='Path to dataset')
    parser.add_argument('--num_sources', type=int, default=5, help='Number of source images')
    parser.add_argument('--min_sources', type=int, default=3, help='Minimum source images')
    parser.add_argument('--image_size', type=int, default=128, help='Image size')
    parser.add_argument('--n_blocks', type=int, default=6, help='number of ResNet blocks in the generator')

    # Training
    parser.add_argument('--name', type=str, default='multi_source_reswapper', help='Experiment name')
    parser.add_argument('--batchSize', type=int, default=4, help='Batch size')
    parser.add_argument('--total_steps', type=int, default=100000, help='Total training steps')
    parser.add_argument('--lr_g', type=float, default=0.00005, help='Generator learning rate')
    parser.add_argument('--lr_d', type=float, default=0.0001, help='Discriminator learning rate')

    # Loss weights
    # NOTE: Reduced L1 to prevent "copy target" behavior during same-identity training
    # Removed feat loss (was pushing toward target identity)
    # Increased id loss to force model to use source embedding
    parser.add_argument('--lambda_L1', type=float, default=2.0, help='L1 loss weight (reduced to prevent target copying)')
    parser.add_argument('--lambda_feat', type=float, default=0.0, help='Feature loss weight (disabled - pushes toward target)')
    parser.add_argument('--lambda_id', type=float, default=30.0, help='Identity loss weight (increased to enforce source identity)')

    # Fusion
    parser.add_argument('--fusion_method', type=str, default='weighted_average',
                       choices=['average', 'weighted_average', 'median', 'max_pooling'],
                       help='Embedding fusion method')

    # Logging
    parser.add_argument('--use_tensorboard', type=str, default='True', help='Use tensorboard')
    parser.add_argument('--print_freq', type=int, default=100, help='Print frequency')
    parser.add_argument('--log_freq', type=int, default=50, help='Tensorboard log frequency')
    parser.add_argument('--sample_freq', type=int, default=1000, help='Sample save frequency')
    parser.add_argument('--model_freq', type=int, default=5000, help='Model save frequency')

    # Model loading
    parser.add_argument('--load_pretrain', type=str, default='', help='Load pretrained model')
    parser.add_argument('--load_optimizer', type=str, default='False', help='Load optimizer state')

    # Other
    parser.add_argument('--num_workers', type=int, default=4, help='Number of data loading workers')

    args = parser.parse_args()

    # Convert string bools
    args.use_tensorboard = args.use_tensorboard.lower() == 'true'
    args.load_optimizer = args.load_optimizer.lower() == 'true'

    return args


if __name__ == '__main__':
    args = parse_args()

    print("=" * 80)
    print("Multi-Source Face Swapping Training")
    print("=" * 80)
    print("\nArguments:")
    for arg, value in vars(args).items():
        print(f"  {arg}: {value}")
    print("=" * 80)

    # Create trainer and start training
    trainer = MultiSourceTrainer(args)
    trainer.train()