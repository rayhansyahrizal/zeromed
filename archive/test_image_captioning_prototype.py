import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
import os
import json
import re
import random
import numpy as np
from transformers import Blip2Processor, Blip2ForConditionalGeneration
from torchvision.models import resnet18, ResNet18_Weights
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from tqdm import tqdm
import traceback

# Set random seeds for reproducibility
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)

class ImageDataset(Dataset):
    def __init__(self, image_dir, caption_file, transform=None):
        self.image_dir = image_dir
        self.transform = transform
        
        with open(caption_file, 'r') as f:
            self.captions = json.load(f)
            
        # Convert ID-based captions to UUID-based for direct access
        self.uuid_captions = {}
        for img_id, data in self.captions.items():
            if isinstance(data, dict) and 'uuid' in data:
                self.uuid_captions[data['uuid']] = {
                    'caption': data['caption'],
                    'original_id': img_id
                }
                
        self.image_uuids = list(self.uuid_captions.keys())
        
    def __len__(self):
        return len(self.image_uuids)
        
    def __getitem__(self, idx):
        uuid = self.image_uuids[idx]
        img_path = os.path.join(self.image_dir, f"{uuid}.jpg")
        
        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
            
        return {
            'image': image,
            'uuid': uuid,
            'caption': self.uuid_captions[uuid]['caption']
        }

class SelfSupervisedFeatureExtractor(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        # Use ResNet18 with modern weights for better transfer learning
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        resnet = resnet18(weights=weights)
        
        # Remove the final classification layer and flatten output
        self.backbone = nn.Sequential(
            *list(resnet.children())[:-2],  # Keep the last conv layer
            nn.AdaptiveAvgPool2d((1, 1)),  # Global average pooling
            nn.Flatten()  # Flatten to vector
        )
        
        # Add projection head for self-supervised learning
        self.projection = nn.Sequential(
            nn.Linear(512, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Linear(512, 256)
        )
        
    def forward(self, x):
        features = self.backbone(x)
        projected = self.projection(features)
        # Normalize embeddings for cosine similarity
        return F.normalize(projected, p=2, dim=1)

class PrototypeSampler:
    def __init__(self, k=5, diversity_weight=0.3):
        self.k = k
        self.diversity_weight = diversity_weight
        
    def compute_cosine_similarity(self, query_embedding, database_embeddings):
        # Ensure shapes are correct for broadcasting
        if len(query_embedding.shape) == 1:
            query_embedding = query_embedding.unsqueeze(0)
        if len(database_embeddings.shape) == 1:
            database_embeddings = database_embeddings.unsqueeze(0)
            
        # Compute cosine similarity
        return F.cosine_similarity(
            query_embedding.unsqueeze(1),  # Shape: [1, 1, dim]
            database_embeddings.unsqueeze(0),  # Shape: [1, N, dim]
            dim=2  # Compare along feature dimension
        ).squeeze()  # Result shape: [N]
    
    def select_diverse_prototypes(self, similarities, embeddings, k):
        selected = []
        selected_indices = []
        
        # Convert to CPU for numpy operations if needed
        similarities = similarities.cpu().numpy()
        
        # Select first prototype (most similar)
        first_idx = np.argmax(similarities)
        selected.append(embeddings[first_idx])
        selected_indices.append(first_idx)
        
        # Create mask for remaining indices
        mask = np.ones_like(similarities, dtype=bool)
        mask[first_idx] = False
        
        while len(selected) < k and mask.any():
            # Compute similarity scores for remaining candidates
            sim_scores = similarities[mask]
            
            # Compute diversity scores
            div_scores = np.zeros_like(sim_scores)
            if selected:
                selected_tensor = torch.stack(selected).to(embeddings.device)
                remaining_embeddings = embeddings[mask]
                
                # Compute average similarity to selected prototypes
                for i in range(len(remaining_embeddings)):
                    div_scores[i] = -torch.mean(F.cosine_similarity(
                        remaining_embeddings[i].unsqueeze(0),
                        selected_tensor,
                        dim=1
                    )).item()
            
            # Combine scores
            scores = (1 - self.diversity_weight) * sim_scores + \
                    self.diversity_weight * div_scores
            
            # Select best candidate
            local_best_idx = np.argmax(scores)
            global_best_idx = np.arange(len(similarities))[mask][local_best_idx]
            
            selected.append(embeddings[global_best_idx])
            selected_indices.append(global_best_idx)
            mask[global_best_idx] = False
        
        return selected_indices

class MedicalImageCaptioner:
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Initialize feature extractor
        print("Initializing feature extractor...")
        self.feature_extractor = SelfSupervisedFeatureExtractor().to(self.device)
        self.feature_extractor.eval()
        
        # Initialize BLIP-2 model
        print("Loading BLIP-2 model...")
        cache_dir = os.path.join(os.path.expanduser("~"), ".cache", "zeromed")
        os.makedirs(cache_dir, exist_ok=True)
        
        self.processor = Blip2Processor.from_pretrained(
            "Salesforce/blip2-opt-2.7b",
            cache_dir=cache_dir
        )
        self.blip_model = Blip2ForConditionalGeneration.from_pretrained(
            "Salesforce/blip2-opt-2.7b",
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            cache_dir=cache_dir
        ).to(self.device)
        
        # Initialize prototype sampler with more emphasis on similarity
        self.prototype_sampler = PrototypeSampler(k=5, diversity_weight=0.3)
        
        # Initialize database
        self.database_embeddings = None
        self.database_uuids = None
        self.database_captions = None
        
    def extract_features(self, image_tensor):
        self.feature_extractor.eval()  # Ensure eval mode
        with torch.no_grad():
            if image_tensor.dim() == 3:
                image_tensor = image_tensor.unsqueeze(0)
            return self.feature_extractor(image_tensor)
            
    def build_database(self, train_dataset):
        """Build the database of image embeddings and captions."""
        self.feature_extractor.eval()
        embeddings = []
        uuids = []
        captions = []
        
        with torch.no_grad():
            for item in tqdm(train_dataset, desc="Building database"):
                try:
                    # Extract image features
                    image_tensor = item['image'].unsqueeze(0).to(self.device)
                    embedding = self.extract_features(image_tensor)
                    
                    # Store results
                    embeddings.append(embedding.squeeze())
                    uuids.append(item['uuid'])
                    captions.append(item['caption'])
                except Exception as e:
                    print(f"Error processing item: {str(e)}")
                    continue
        
        if embeddings:
            self.database_embeddings = torch.stack(embeddings)
            self.database_uuids = uuids
            self.database_captions = captions
            print(f"Database built with {len(embeddings)} items")
        else:
            raise ValueError("No valid embeddings were generated")
            
    def generate_caption(self, image_path, prototypes):
        try:
            # Load and preprocess image
            image = Image.open(image_path).convert('RGB')
            
            # Prepare image for feature extraction
            transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                  std=[0.229, 0.224, 0.225])
            ])
            image_tensor = transform(image).to(self.device)
            
            # Extract features and find prototypes
            query_embedding = self.extract_features(image_tensor)
            
            if self.database_embeddings is None or len(self.database_embeddings) == 0:
                raise ValueError("Database is empty. Please build database first.")
            
            # Compute similarities and select prototypes
            similarities = self.prototype_sampler.compute_cosine_similarity(
                query_embedding,
                self.database_embeddings
            )
            
            prototype_indices = self.prototype_sampler.select_diverse_prototypes(
                similarities,
                self.database_embeddings,
                self.prototype_sampler.k
            )
            
            # Get prototype captions
            prototype_captions = [self.database_captions[idx] for idx in prototype_indices]
            
            # Create context from prototype captions
            context = "Similar medical images are described as: " + \
                     " ".join(prototype_captions[:3])  # Use top 3 for context
            
            # Process image and text inputs for BLIP-2
            inputs = self.processor(
                images=image,
                text=context,
                return_tensors="pt"
            ).to(self.device, torch.float16 if torch.cuda.is_available() else torch.float32)
            
            # Generate caption
            generated_ids = self.blip_model.generate(
                **inputs,
                do_sample=True,
                num_beams=5,
                max_length=100,
                min_length=10,
                top_p=0.9,
                repetition_penalty=1.5,
                length_penalty=1.0
            )
            
            # Decode the generated caption
            generated_caption = self.processor.batch_decode(
                generated_ids,
                skip_special_tokens=True
            )[0].strip()
            
            return generated_caption
            
        except Exception as e:
            print(f"Error generating caption: {str(e)}")
            traceback.print_exc()
            return None
    
    def get_prototypes(self, image_tensor):
        if self.database_embeddings is None:
            raise ValueError("Database not built. Call build_database first.")
            
        query_embedding = self.extract_features(image_tensor.unsqueeze(0).to(self.device))
        similarities = self.prototype_sampler.compute_cosine_similarity(
            query_embedding.squeeze(),
            self.database_embeddings.to(self.device)
        )
        
        prototype_indices = self.prototype_sampler.select_diverse_prototypes(
            similarities,
            self.database_embeddings.to(self.device),
            self.prototype_sampler.k
        )
        
        return [
            {
                'uuid': self.database_uuids[idx],
                'caption': self.database_captions[idx],
                'similarity': similarities[idx].item()
            }
            for idx in prototype_indices
        ]
        
def main():
    # Initialize captioner
    captioner = MedicalImageCaptioner()
    
    # Setup paths
    train_dir = '/home/rayhan/zero-med/Datasets/pubmed_processed/train'
    test_dir = '/home/rayhan/zero-med/Datasets/pubmed_processed/test'
    
    # Create datasets
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    train_dataset = ImageDataset(
        os.path.join(train_dir, 'images'),
        os.path.join(train_dir, 'captions', 'captions.json'),
        transform=transform
    )
    
    test_dataset = ImageDataset(
        os.path.join(test_dir, 'images'),
        os.path.join(test_dir, 'captions', 'captions.json'),
        transform=transform
    )
    
    # Build prototype database
    captioner.build_database(train_dataset)
    
    # Test on first 10 images
    print("\nGenerating captions...\n")
    results = []
    
    for i in range(min(10, len(test_dataset))):
        test_item = test_dataset[i]
        image_path = os.path.join(test_dir, 'images', f"{test_item['uuid']}.jpg")
        
        print(f"Processing image {i+1}/10: {test_item['uuid']}")
        
        # Get prototypes and generate caption
        prototypes = captioner.get_prototypes(test_item['image'])
        generated_caption = captioner.generate_caption(image_path, prototypes)
        
        # Calculate metrics
        def calculate_bleu(reference, candidate, n):
            ref_tokens = reference.lower().split()
            cand_tokens = candidate.lower().split()
            
            if n == 1:
                ref_ngrams = set(ref_tokens)
                cand_ngrams = set(cand_tokens)
            else:
                ref_ngrams = set(' '.join(ref_tokens[i:i+n]) for i in range(len(ref_tokens)-n+1))
                cand_ngrams = set(' '.join(cand_tokens[i:i+n]) for i in range(len(cand_tokens)-n+1))
            
            matches = len(ref_ngrams.intersection(cand_ngrams))
            if not matches or not cand_ngrams:
                return 0
            return matches / len(cand_ngrams)
        
        def calculate_rouge_l(reference, candidate):
            ref_tokens = reference.lower().split()
            cand_tokens = candidate.lower().split()
            
            if not ref_tokens or not cand_tokens:
                return 0
                
            lcs_table = [[0] * (len(cand_tokens) + 1) for _ in range(len(ref_tokens) + 1)]
            
            for i in range(1, len(ref_tokens) + 1):
                for j in range(1, len(cand_tokens) + 1):
                    if ref_tokens[i-1] == cand_tokens[j-1]:
                        lcs_table[i][j] = lcs_table[i-1][j-1] + 1
                    else:
                        lcs_table[i][j] = max(lcs_table[i-1][j], lcs_table[i][j-1])
            
            lcs_length = lcs_table[-1][-1]
            if lcs_length == 0:
                return 0
            return lcs_length / len(cand_tokens)
        
        # Calculate metrics
        bleu1 = calculate_bleu(test_item['caption'], generated_caption, 1)
        bleu2 = calculate_bleu(test_item['caption'], generated_caption, 2)
        rouge_l = calculate_rouge_l(test_item['caption'], generated_caption)
        
        # Print results
        print(f"Ground truth: {test_item['caption']}")
        print(f"Generated  : {generated_caption}")
        print(f"Metrics    : BLEU-1={bleu1:.3f}, BLEU-2={bleu2:.3f}, ROUGE-L={rouge_l:.3f}\n")
        
        # Store results
        results.append({
            'image': f"{test_item['uuid']}.jpg",
            'ground_truth': test_item['caption'],
            'generated': generated_caption,
            'metrics': {
                'bleu1': bleu1,
                'bleu2': bleu2,
                'rouge_l': rouge_l
            }
        })
    
    # Calculate and print average metrics
    avg_bleu1 = sum(r['metrics']['bleu1'] for r in results) / len(results)
    avg_bleu2 = sum(r['metrics']['bleu2'] for r in results) / len(results)
    avg_rouge_l = sum(r['metrics']['rouge_l'] for r in results) / len(results)
    
    print("\nAverage Metrics across 10 images:")
    print(f"BLEU-1     : {avg_bleu1:.3f}")
    print(f"BLEU-2     : {avg_bleu2:.3f}")
    print(f"ROUGE-L    : {avg_rouge_l:.3f}")
    
    # Save results
    output_file = 'test_results_prototype.json'
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)

if __name__ == "__main__":
    main()
