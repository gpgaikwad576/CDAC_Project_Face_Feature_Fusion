"""
Multi-Source Face Dataset for Training
Handles loading multiple source images per identity for embedding fusion
"""

import os
import random
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset
from PIL import Image
from torchvision import transforms
from collections import defaultdict
import glob


class MultiSourceFaceDataset(Dataset):
    """
    Dataset that loads multiple source images per identity for training
    the face swapping model with unified embeddings
    """
    
    def __init__(
        self, 
        data_root, 
        num_sources=5,
        min_sources=3,
        image_size=128,
        is_train=True,
        transform=None
    ):
        """
        Args:
            data_root: Root directory of dataset (e.g., VGGFace2-HQ)
            num_sources: Target number of source images per identity
            min_sources: Minimum number of source images required
            image_size: Size to resize images to
            is_train: Whether this is training or validation set
            transform: Optional torchvision transforms
        """
        self.data_root = data_root
        self.num_sources = num_sources
        self.min_sources = min_sources
        self.image_size = image_size
        self.is_train = is_train
        
        # Setup transforms
        if transform is None:
            self.transform = transforms.Compose([
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
            ])
        else:
            self.transform = transform
        
        # Group images by identity
        print(f"Loading dataset from {data_root}...")
        self.identity_groups = self._group_by_identity()
        
        # Filter identities that don't have enough images
        self.valid_identities = [
            identity for identity, paths in self.identity_groups.items()
            if len(paths) >= min_sources
        ]
        
        print(f"Found {len(self.valid_identities)} identities with >= {min_sources} images")
        
        # Create training pairs
        self.data_pairs = self._create_data_pairs()
        print(f"Created {len(self.data_pairs)} training pairs")
    
    def _group_by_identity(self):
        """
        Group images by identity/person
        
        For VGGFace2-HQ structure: data_root/identity_name/image.jpg
        
        Returns:
            identity_groups: Dict {identity_id: [list of image paths]}
        """
        identity_groups = defaultdict(list)
        # adding a new image, it creates the new empty list fo them instead of crashing
        
        # Check dataset structure
        if os.path.isdir(self.data_root):
            # VGGFace2-HQ structure: identity folders
            # extract all the identities and make a list of them
            identity_dirs = [
                d for d in os.listdir(self.data_root)
                if os.path.isdir(os.path.join(self.data_root, d))
            ]
            
            for identity in identity_dirs:
                identity_path = os.path.join(self.data_root, identity)
                
                # Get all images for this identity
                image_files = []
                for ext in ['*.jpg', '*.png', '*.jpeg', '*.JPG', '*.PNG']:
                    image_files.extend(glob.glob(os.path.join(identity_path, ext)))
                
                if len(image_files) > 0:
                    identity_groups[identity] = sorted(image_files)
        # this give images with same identity in a sorted manner.
        # preloaded because it is better
        return identity_groups
    
    def _create_data_pairs(self):
        """
        Create training pairs of (source_images, target_image)
        For each identity, we sample multiple source images and one target
        
        Returns:
            data_pairs: List of tuples (identity, source_indices, target_index)
        """
        data_pairs = []
        
        for identity in self.valid_identities:
            images = self.identity_groups[identity]
            num_images = len(images)
            
            # Create multiple pairs per identity
            # More pairs for identities with more images
            num_pairs = min(num_images, 10)
            
            for _ in range(num_pairs):
                # Randomly select target
                # target_idx = random.randint(0, num_images - 1)

                # the front face is generally at the first place in vggface
                target_idx = 0

                # Select source images (different from target)
                available_indices = [i for i in range(num_images) if i != target_idx]
                
                # Sample source images
                if len(available_indices) >= self.num_sources:
                    source_indices = random.sample(available_indices, self.num_sources)
                else:
                    # If not enough images, sample with replacement
                    source_indices = random.choices(available_indices, k=self.num_sources)
                
                data_pairs.append((identity, source_indices, target_idx))
        
        return data_pairs
    
    def _load_image(self, image_path):
        """
        Load and preprocess a single image
        
        Args:
            image_path: Path to image file
            
        Returns:
            image_tensor: Preprocessed image tensor
        """
        try:
            # Load image
            image = Image.open(image_path).convert('RGB')
            
            # Apply transforms
            if self.transform:
                image_tensor = self.transform(image)
            else:
                image_tensor = transforms.ToTensor()(image)
            
            return image_tensor
            
        except Exception as e:
            print(f"Error loading image {image_path}: {e}")
            # Return a black image as fallback
            return torch.zeros(3, self.image_size, self.image_size)
    
    def __len__(self):
        return len(self.data_pairs)
    
    def __getitem__(self, idx):
        """
        Get a training sample
        
        Returns:
            sample: Dictionary containing:
                - 'source_images': Tensor of shape [num_sources, 3, H, W]
                - 'target_image': Tensor of shape [3, H, W]
                - 'identity': String identity name
                - 'source_paths': List of source image paths
                - 'target_path': Target image path
        """
        identity, source_indices, target_idx = self.data_pairs[idx]
        
        # Get image paths
        all_images = self.identity_groups[identity]
        source_paths = [all_images[i] for i in source_indices]
        target_path = all_images[target_idx]
        
        # Load source images
        source_images = []
        for src_path in source_paths:
            img_tensor = self._load_image(src_path)
            source_images.append(img_tensor)
        
        source_images = torch.stack(source_images)  # [num_sources, 3, H, W]
        
        # Load target image
        target_image = self._load_image(target_path)  # [3, H, W]
        
        sample = {
            'source_images': source_images,
            'target_image': target_image,
            'identity': identity,
            'source_paths': source_paths,
            'target_path': target_path
        }
        
        return sample


class SingleTargetMultiSourceDataset(Dataset):
    """
    Alternative dataset structure where we want to swap multiple source identities
    onto a fixed set of target faces
    """
    
    def __init__(
        self,
        source_data_root,
        target_data_root,
        num_sources=5,
        image_size=128,
        transform=None
    ):
        """
        Args:
            source_data_root: Directory with source identities
            target_data_root: Directory with target faces
            num_sources: Number of source images per identity
            image_size: Image size
            transform: Optional transforms
        """
        self.source_data_root = source_data_root
        self.target_data_root = target_data_root
        self.num_sources = num_sources
        self.image_size = image_size
        
        if transform is None:
            self.transform = transforms.Compose([
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
            ])
        else:
            self.transform = transform
        
        # Load source identities
        self.source_groups = self._load_sources()
        self.source_identities = list(self.source_groups.keys())
        
        # Load target images
        self.target_images = self._load_targets()
        
        print(f"Loaded {len(self.source_identities)} source identities")
        print(f"Loaded {len(self.target_images)} target images")
    
    def _load_sources(self):
        """Load source images grouped by identity"""
        source_groups = defaultdict(list)
        
        for identity in os.listdir(self.source_data_root):
            identity_path = os.path.join(self.source_data_root, identity)
            if os.path.isdir(identity_path):
                images = []
                for ext in ['*.jpg', '*.png', '*.jpeg']:
                    images.extend(glob.glob(os.path.join(identity_path, ext)))
                
                if len(images) >= self.num_sources:
                    source_groups[identity] = images
        
        return source_groups
    
    def _load_targets(self):
        """Load all target images"""
        target_images = []
        for ext in ['*.jpg', '*.png', '*.jpeg']:
            target_images.extend(glob.glob(os.path.join(self.target_data_root, ext)))
        return target_images
    
    def _load_image(self, path):
        """Load and transform image"""
        image = Image.open(path).convert('RGB')
        return self.transform(image)
    
    def __len__(self):
        return len(self.source_identities) * len(self.target_images)
    
    def __getitem__(self, idx):
        """Get training sample"""
        # Map idx to source and target
        source_idx = idx // len(self.target_images)
        target_idx = idx % len(self.target_images)
        
        source_identity = self.source_identities[source_idx]
        source_paths = random.sample(
            self.source_groups[source_identity], 
            self.num_sources
        )
        target_path = self.target_images[target_idx]
        
        # Load images
        source_images = torch.stack([
            self._load_image(path) for path in source_paths
        ])
        target_image = self._load_image(target_path)
        
        return {
            'source_images': source_images,
            'target_image': target_image,
            'identity': source_identity,
            'source_paths': source_paths,
            'target_path': target_path
        }


def test_dataset():
    """Test the dataset loading"""
    print("Testing MultiSourceFaceDataset...")
    
    # You need to update this path to your actual dataset
    data_root = "datasets/VGGFace2-HQ"
    
    if not os.path.exists(data_root):
        print(f"Dataset path {data_root} does not exist. Please update the path.")
        return
    
    # Create dataset
    dataset = MultiSourceFaceDataset(
        data_root=data_root,
        num_sources=5,
        min_sources=3,
        image_size=128,
        is_train=True
    )
    
    print(f"\nDataset size: {len(dataset)}")
    
    # Test loading a sample
    if len(dataset) > 0:
        sample = dataset[0]
        print(f"\nSample structure:")
        print(f"  Source images shape: {sample['source_images'].shape}")
        print(f"  Target image shape: {sample['target_image'].shape}")
        print(f"  Identity: {sample['identity']}")
        print(f"  Number of source paths: {len(sample['source_paths'])}")
        
        # Create DataLoader
        from torch.utils.data import DataLoader
        
        dataloader = DataLoader(
            dataset,
            batch_size=2,
            shuffle=True,
            num_workers=0
        )
        
        print(f"\nTesting DataLoader...")
        for i, batch in enumerate(dataloader):
            print(f"Batch {i}:")
            print(f"  Source images: {batch['source_images'].shape}")
            print(f"  Target images: {batch['target_image'].shape}")
            if i >= 2:
                break
        
        print("\n✓ Dataset test completed!")
    else:
        print("Dataset is empty. Check your data path and structure.")


if __name__ == "__main__":
    test_dataset()
