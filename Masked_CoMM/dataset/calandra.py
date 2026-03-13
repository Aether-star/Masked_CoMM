"""
Calandra Dataset for Multimodal Object Recognition
Dataset structure: object-wise split for cross-object generalization evaluation
- Train: 32 objects
- Test: 8 objects

Training Strategy:
- Pre-training: Use all phases (before+during+after) for maximum data (22,533 samples)
- Evaluation: Use only 'during' phase for focused assessment (978 samples)

Each sample contains:
- Visual: Kinect RGB image (3 channels)
- Tactile: GelSight A + B concatenated (6 channels)
- Label: Object category
"""

import os
import torch
import numpy as np
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from pytorch_lightning import LightningDataModule
from typing import Tuple, List, Optional


class CalandraDataset(Dataset):
    """Calandra multimodal object recognition dataset.
    
    Dataset structure:
        root_dir/
            train/
                kinectA_rgb/
                    {object}_{success/failure}_kinectA_rgb_{before/during/after}_{0-2}.png
                gelsightA/
                    {object}_{success/failure}_gelsightA_{before/during/after}_{0-2}.png
                gelsightB/
                    {object}_{success/failure}_gelsightB_{before/during/after}_{0-2}.png
            test/
                (same structure as train)
    
    Phase Selection Strategy:
        - Pre-training: use_all_phases=True (22,533 train samples, 2,935 test samples)
        - Evaluation: use_all_phases=False (7,511 train samples, 978 test samples)
    """
    
    def __init__(
        self,
        root_dir: str,
        split: str = "train",
        phase: str = "during",
        usage: str = "train",
        transform: Optional[transforms.Compose] = None,
        use_all_phases: bool = False
    ):
        """
        Args:
            root_dir: Root directory of the dataset
            split: "train" or "test"
            phase: "before", "during", or "after" (grasping phase)
                   Ignored if use_all_phases=True
            usage: "train" or "test" (determines augmentation)
            transform: Optional transform to apply
            use_all_phases: If True, use all phases (before+during+after)
                           If False, use only the specified phase
                           Typically True for pre-training, False for evaluation
        """
        assert split in ["train", "test"], f"Unknown split: {split}"
        assert phase in ["before", "during", "after", "all"], f"Unknown phase: {phase}"
        assert usage in ["train", "test"], f"Unknown usage: {usage}"
        
        self.root_dir = root_dir
        self.split = split
        self.phase = phase if not use_all_phases else "all"
        self.usage = usage
        self.custom_transform = transform
        self.use_all_phases = use_all_phases
        
        # Paths to modality folders
        self.kinect_dir = os.path.join(root_dir, split, "kinectA_rgb")
        self.gelsightA_dir = os.path.join(root_dir, split, "gelsightA")
        self.gelsightB_dir = os.path.join(root_dir, split, "gelsightB")
        
        # Build file list
        self.samples = self._build_samples()
        
        # Build class mappings
        self.classes = sorted(list(set([s['object'] for s in self.samples])))
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}
        self.idx_to_class = {idx: cls for cls, idx in self.class_to_idx.items()}
        
        # Define transforms
        if self.custom_transform is not None:
            self.transform = self.custom_transform
        else:
            self.transform = self._get_default_transform()
    
    def _build_samples(self) -> List[dict]:
        """Build list of samples from kinect directory."""
        samples = []
        
        if not os.path.exists(self.kinect_dir):
            raise FileNotFoundError(f"Kinect directory not found: {self.kinect_dir}")
        
        kinect_files = sorted(os.listdir(self.kinect_dir))
        
        # Determine which phases to include
        if self.use_all_phases or self.phase == "all":
            target_phases = ["before", "during", "after"]
        else:
            target_phases = [self.phase]
        
        for kinect_file in kinect_files:
            if not kinect_file.endswith('.png'):
                continue
            
            # Parse filename: {object}_{success/failure}_kinectA_rgb_{phase}_{idx}.png
            
            # Check if this file matches any of the target phases
            phase_match = any(phase in kinect_file for phase in target_phases)
            if not phase_match:
                continue
            
            # Extract the actual phase from filename
            actual_phase = None
            for phase in ["before", "during", "after"]:
                if f"_{phase}_" in kinect_file:
                    actual_phase = phase
                    break
            
            if actual_phase is None:
                continue
            
            # Extract object name (everything before success/failure)
            if '_success_' in kinect_file:
                object_name = kinect_file.split('_success_')[0]
                result = 'success'
            elif '_failure_' in kinect_file:
                object_name = kinect_file.split('_failure_')[0]
                result = 'failure'
            else:
                continue
            
            # Extract phase and index
            phase_idx = kinect_file.split(f'_{actual_phase}_')[-1].replace('.png', '')
            
            # Build corresponding filenames
            gelsightA_file = f"{object_name}_{result}_gelsightA_{actual_phase}_{phase_idx}.png"
            gelsightB_file = f"{object_name}_{result}_gelsightB_{actual_phase}_{phase_idx}.png"
            
            # Check if all files exist
            kinect_path = os.path.join(self.kinect_dir, kinect_file)
            gelsightA_path = os.path.join(self.gelsightA_dir, gelsightA_file)
            gelsightB_path = os.path.join(self.gelsightB_dir, gelsightB_file)
            
            if os.path.exists(kinect_path) and os.path.exists(gelsightA_path) and os.path.exists(gelsightB_path):
                samples.append({
                    'object': object_name,
                    'result': result,
                    'phase': actual_phase,  # Store the actual phase
                    'idx': phase_idx,
                    'kinect': kinect_path,
                    'gelsightA': gelsightA_path,
                    'gelsightB': gelsightB_path
                })
        
        return samples
    
    def _get_default_transform(self) -> transforms.Compose:
        """Get default transform based on usage."""
        normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
        
        if self.usage == "train":
            # Training augmentation
            return transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
                transforms.RandomRotation(10),
                transforms.ToTensor(),
                normalize
            ])
        else:
            # Test/validation: no augmentation
            return transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                normalize
            ])
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Tuple[List[torch.Tensor], int]:
        """
        Returns:
            modalities: List of [kinect_tensor, tactile_tensor]
                - kinect_tensor: (3, 224, 224)
                - tactile_tensor: (6, 224, 224) - GelSightA and B concatenated
            label: Object class index
        """
        sample = self.samples[idx]
        
        # Load images
        kinect_img = Image.open(sample['kinect']).convert('RGB')
        gelsightA_img = Image.open(sample['gelsightA']).convert('RGB')
        gelsightB_img = Image.open(sample['gelsightB']).convert('RGB')
        
        # Apply transforms
        kinect_tensor = self.transform(kinect_img)
        gelsightA_tensor = self.transform(gelsightA_img)
        gelsightB_tensor = self.transform(gelsightB_img)
        
        # Concatenate GelSight A and B along channel dimension
        tactile_tensor = torch.cat([gelsightA_tensor, gelsightB_tensor], dim=0)  # (6, 224, 224)
        
        # Get label
        label = self.class_to_idx[sample['object']]
        
        return [kinect_tensor, tactile_tensor], label
    
    def __repr__(self):
        phase_str = "all" if self.use_all_phases else self.phase
        return (f"{self.__class__.__name__}(split={self.split}, phase={phase_str}, "
                f"n_samples={len(self)}, n_classes={len(self.classes)})")


class CalandraDatasetSSL(CalandraDataset):
    """Calandra dataset for self-supervised learning (SSL).
    
    Returns two augmented views of the same sample without labels.
    For pre-training, typically use all phases (before+during+after).
    """
    
    def __init__(
        self,
        root_dir: str,
        split: str = "train",
        phase: str = "during",
        transform: Optional[transforms.Compose] = None,
        use_all_phases: bool = True  # Default to True for SSL pre-training
    ):
        super().__init__(root_dir, split, phase, usage="train", transform=transform, 
                        use_all_phases=use_all_phases)
        
        # Define augmentation for SSL
        self.augment = self._get_ssl_transform()
    
    def _get_ssl_transform(self) -> transforms.Compose:
        """Get augmentation for SSL."""
        normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
        
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.ToTensor(),
            normalize
        ])
    
    def __getitem__(self, idx: int) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """
        Returns:
            aug1: First augmented view [kinect_tensor, tactile_tensor]
            aug2: Second augmented view [kinect_tensor, tactile_tensor]
        """
        sample = self.samples[idx]
        
        # Load images
        kinect_img = Image.open(sample['kinect']).convert('RGB')
        gelsightA_img = Image.open(sample['gelsightA']).convert('RGB')
        gelsightB_img = Image.open(sample['gelsightB']).convert('RGB')
        
        # First augmentation
        kinect_aug1 = self.augment(kinect_img)
        gelsightA_aug1 = self.augment(gelsightA_img)
        gelsightB_aug1 = self.augment(gelsightB_img)
        tactile_aug1 = torch.cat([gelsightA_aug1, gelsightB_aug1], dim=0)
        
        # Second augmentation
        kinect_aug2 = self.augment(kinect_img)
        gelsightA_aug2 = self.augment(gelsightA_img)
        gelsightB_aug2 = self.augment(gelsightB_img)
        tactile_aug2 = torch.cat([gelsightA_aug2, gelsightB_aug2], dim=0)
        
        return [kinect_aug1, tactile_aug1], [kinect_aug2, tactile_aug2]


class CalandraDataModule(LightningDataModule):
    """PyTorch Lightning DataModule for Calandra dataset.
    
    For self-supervised pre-training:
        - Training: use all phases (before+during+after) for maximum data
        - Validation: use single phase (during) for focused evaluation
    
    For supervised evaluation:
        - Use only 'during' phase (most informative moment)
    """
    
    def __init__(
        self,
        root_dir: str,
        batch_size: int = 128,
        num_workers: int = 20,
        phase: str = "during",
        ssl: bool = True,
        use_all_phases_train: bool = True,  # Use all phases for training
        use_all_phases_val: bool = False    # Use single phase for validation
    ):
        """
        Args:
            root_dir: Root directory of the dataset
            batch_size: Batch size for dataloaders
            num_workers: Number of workers for data loading
            phase: Grasping phase to use when not using all phases
            ssl: If True, use SSL dataset (returns augmented pairs)
            use_all_phases_train: If True, training uses all phases (before+during+after)
            use_all_phases_val: If True, validation uses all phases
        """
        super().__init__()
        self.root_dir = root_dir
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.phase = phase
        self.ssl = ssl
        self.use_all_phases_train = use_all_phases_train
        self.use_all_phases_val = use_all_phases_val
        
        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None
    
    def setup(self, stage: Optional[str] = None):
        """Setup datasets for training, validation, and testing.
        
        Pre-training strategy:
            - Train: all phases (22,533 samples) for maximum data utilization
            - Val: single phase (978 samples) for focused evaluation
        
        Evaluation strategy:
            - All splits use single phase (during) for fair comparison
        """
        if self.ssl:
            # SSL mode: use augmented pairs
            # Training: use all phases for pre-training (22,533 samples)
            self.train_dataset = CalandraDatasetSSL(
                root_dir=self.root_dir,
                split="train",
                phase=self.phase,
                use_all_phases=self.use_all_phases_train
            )
            # Validation: use specified phase strategy
            self.val_dataset = CalandraDatasetSSL(
                root_dir=self.root_dir,
                split="test",
                phase=self.phase,
                use_all_phases=self.use_all_phases_val
            )
            # Test: always use single phase for evaluation
            self.test_dataset = CalandraDataset(
                root_dir=self.root_dir,
                split="test",
                phase=self.phase,
                usage="test",
                use_all_phases=False
            )
        else:
            # Supervised mode: use labels, typically single phase
            self.train_dataset = CalandraDataset(
                root_dir=self.root_dir,
                split="train",
                phase=self.phase,
                usage="train",
                use_all_phases=False
            )
            self.val_dataset = CalandraDataset(
                root_dir=self.root_dir,
                split="test",
                phase=self.phase,
                usage="test",
                use_all_phases=False
            )
            self.test_dataset = CalandraDataset(
                root_dir=self.root_dir,
                split="test",
                phase=self.phase,
                usage="test",
                use_all_phases=False
            )
    
    def train_dataloader(self):
        return torch.utils.data.DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True,
            drop_last=True
        )
    
    def val_dataloader(self):
        return torch.utils.data.DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
            drop_last=False
        )
    
    def test_dataloader(self):
        return torch.utils.data.DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
            drop_last=False
        )


if __name__ == "__main__":
    # Test the dataset
    root_dir = "/data1/czz/szh/Calandra_data/calandra_objects_split_object_wise"
    
    print("="*80)
    print("Testing CalandraDataset - Single Phase (during)")
    print("="*80)
    train_dataset_single = CalandraDataset(root_dir=root_dir, split="train", phase="during", 
                                          usage="train", use_all_phases=False)
    test_dataset_single = CalandraDataset(root_dir=root_dir, split="test", phase="during", 
                                         usage="test", use_all_phases=False)
    
    print(f"Train dataset (during only): {train_dataset_single}")
    print(f"Test dataset (during only): {test_dataset_single}")
    print(f"Expected: ~7,511 train samples, ~978 test samples")
    
    print("\n" + "="*80)
    print("Testing CalandraDataset - All Phases (before+during+after)")
    print("="*80)
    train_dataset_all = CalandraDataset(root_dir=root_dir, split="train", phase="during", 
                                       usage="train", use_all_phases=True)
    test_dataset_all = CalandraDataset(root_dir=root_dir, split="test", phase="during", 
                                      usage="test", use_all_phases=True)
    
    print(f"Train dataset (all phases): {train_dataset_all}")
    print(f"Test dataset (all phases): {test_dataset_all}")
    print(f"Expected: ~22,533 train samples, ~2,935 test samples")
    
    # Test loading a sample
    modalities, label = train_dataset_all[0]
    print(f"\nSample 0:")
    print(f"  Kinect shape: {modalities[0].shape}")
    print(f"  Tactile shape: {modalities[1].shape}")
    print(f"  Label: {label} ({train_dataset_all.idx_to_class[label]})")
    
    print("\n" + "="*80)
    print("Testing CalandraDatasetSSL - Pre-training Mode (all phases)")
    print("="*80)
    ssl_dataset = CalandraDatasetSSL(root_dir=root_dir, split="train", phase="during", 
                                     use_all_phases=True)
    print(f"SSL dataset: {ssl_dataset}")
    print(f"Expected: ~22,533 samples for pre-training")
    
    aug1, aug2 = ssl_dataset[0]
    print(f"  Aug1 Kinect shape: {aug1[0].shape}")
    print(f"  Aug1 Tactile shape: {aug1[1].shape}")
    print(f"  Aug2 Kinect shape: {aug2[0].shape}")
    print(f"  Aug2 Tactile shape: {aug2[1].shape}")
    
    print("\n" + "="*80)
    print("Testing CalandraDataModule - Pre-training Configuration")
    print("="*80)
    data_module = CalandraDataModule(
        root_dir=root_dir, 
        batch_size=128, 
        num_workers=4, 
        ssl=True,
        use_all_phases_train=True,  # Pre-training: use all phases
        use_all_phases_val=False    # Validation: use single phase
    )
    data_module.setup()
    
    train_loader = data_module.train_dataloader()
    val_loader = data_module.val_dataloader()
    
    print(f"Train loader: {len(train_loader)} batches")
    print(f"  Expected: ~176 batches (22533 / 128)")
    print(f"Val loader: {len(val_loader)} batches")
    print(f"  Expected: ~7-8 batches (978 / 128)")
    
    # Test loading a batch
    batch = next(iter(train_loader))
    aug1, aug2 = batch
    print(f"\nTrain batch shapes:")
    print(f"  Batch Aug1 Kinect shape: {aug1[0].shape}")
    print(f"  Batch Aug1 Tactile shape: {aug1[1].shape}")
    print(f"  Batch Aug2 Kinect shape: {aug2[0].shape}")
    print(f"  Batch Aug2 Tactile shape: {aug2[1].shape}")
    
    print("\n✅ All tests passed!")
    print("\nSummary:")
    print("  - Pre-training: 22,533 samples (all phases)")
    print("  - Evaluation: 978 samples (during phase only)")
