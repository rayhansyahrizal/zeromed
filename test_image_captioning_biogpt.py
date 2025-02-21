import torch
import torch.nn as nn
from PIL import Image
import torchvision.models as models
import torchvision.transforms as transforms
import json
import os
import re
from transformers import AutoTokenizer, AutoModelForCausalLM, Blip2Processor, Blip2ForConditionalGeneration
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

class MedicalImageCaptioning:
    def __init__(self):
        """Initialize the models and processors"""
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load BLIP-2 for base image captioning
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
        )
        self.blip_model = self.blip_model.to(self.device)
        print("BLIP-2 model loaded successfully!")
        
        # Load ResNet for feature extraction (similarity matching)
        self.feature_extractor = models.resnet50(pretrained=True)
        self.feature_extractor = nn.Sequential(*list(self.feature_extractor.children())[:-1])
        self.feature_extractor = self.feature_extractor.to(self.device)
        self.feature_extractor.eval()
        
        # Image preprocessing for ResNet
        self.preprocess = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        # Initialize empty database
        self.database = []
        self.prototype_threshold = 0.6
    
    def extract_image_features(self, image_path):
        """Extract features from image using ResNet"""
        image = Image.open(image_path).convert('RGB')
        image = self.preprocess(image).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            features = self.feature_extractor(image)
            
        return features.squeeze().cpu().numpy()
    
    def build_prototypes(self, train_dir):
        """Build database of image prototypes from training data"""
        print("Loading image embedding database...")
        
        image_dir = os.path.join(train_dir, 'images')
        caption_file = os.path.join(train_dir, 'captions', 'captions.json')
        
        if not os.path.exists(caption_file):
            print(f"Caption file not found: {caption_file}")
            return
            
        with open(caption_file, 'r') as f:
            captions = json.load(f)
        
        # Build database
        self.database = []  # Reset database
        for image_id, caption_data in captions.items():
            if not isinstance(caption_data, dict):
                print(f"Skipping {image_id}: Invalid caption data format")
                continue
                
            image_uuid = caption_data.get('uuid')
            if not image_uuid:
                print(f"Skipping {image_id}: No UUID found")
                continue
                
            image_filename = f"{image_uuid}.jpg"
            image_path = os.path.join(image_dir, image_filename)
            
            if not os.path.exists(image_path):
                print(f"Skipping {image_id}: Image file not found at {image_path}")
                continue
                
            try:
                features = self.extract_image_features(image_path)
                self.database.append({
                    'image_name': image_filename,
                    'caption': caption_data['caption'],
                    'features': features
                })
                if len(self.database) % 100 == 0:
                    print(f"Processed {len(self.database)} images...")
            except Exception as e:
                print(f"Error processing {image_filename}: {str(e)}")
                continue
        
        print(f"Loaded database with {len(self.database)} images")
    
    def find_similar_prototypes(self, image_path, k=5, similarity_threshold=0.6):
        """Find similar prototype images based on feature similarity"""
        if not self.database:
            return "No similar images found in database."
            
        query_features = self.extract_image_features(image_path)
        
        # Calculate similarities
        similarities = []
        for entry in self.database:
            sim = cosine_similarity(
                query_features.reshape(1, -1),
                entry['features'].reshape(1, -1)
            )[0][0]
            similarities.append((sim, entry['caption']))
        
        # Sort by similarity
        similarities.sort(reverse=True)
        
        # Filter by threshold and get top-k
        similar_captions = [
            caption for sim, caption in similarities 
            if sim >= similarity_threshold
        ][:k]
        
        if not similar_captions:
            return "No similar images found above threshold."
            
        return similar_captions
    
    def generate_caption(self, image_path, similar_prototypes):
        """Generate medical image caption using BLIP-2 with medical context"""
        try:
            # Load and preprocess image
            image = Image.open(image_path).convert('RGB')
            inputs = self.processor(images=image, return_tensors="pt").to(self.device)
            
            # Extract stain and magnification patterns
            stain_pattern = r'\((.*?(?:stain|IHC|H&E).*?)\)'
            magnification_pattern = r'(?:x|×)(\d+)'
            
            # Process similar prototypes
            if isinstance(similar_prototypes, str):
                # No similar prototypes found, generate basic caption
                prompt = "Describe this medical microscopy image in detail, including any visible structures, staining methods if apparent, and magnification if visible:"
                
                generated_ids = self.blip_model.generate(
                    **inputs,
                    prompt=prompt,
                    max_new_tokens=100,
                    min_new_tokens=30,
                    do_sample=True,
                    top_k=50,
                    top_p=0.95,
                    temperature=0.7,
                    num_return_sequences=1
                )
                
                caption = self.processor.decode(generated_ids[0], skip_special_tokens=True)
                return caption
            
            # Extract staining and magnification info from similar captions
            stains = []
            magnifications = []
            reference_descriptions = []
            
            for caption in similar_prototypes:
                # Extract stain info
                stain_match = re.search(stain_pattern, caption)
                if stain_match:
                    stains.append(stain_match.group(1))
                    
                # Extract magnification
                mag_match = re.search(magnification_pattern, caption)
                if mag_match:
                    magnifications.append(mag_match.group(1))
                    
                # Clean caption for reference
                clean_caption = re.sub(r'\([^)]*\)', '', caption).strip()
                reference_descriptions.append(clean_caption)
            
            # Create context-aware prompt
            context = ""
            if reference_descriptions:
                context = "Similar images show: " + "; ".join(reference_descriptions[:3]) + ". "
            if stains:
                context += f"Common staining methods: {', '.join(set(stains))}. "
            if magnifications:
                context += f"Typical magnifications: x{', x'.join(set(magnifications))}. "
                
            prompt = f"{context}Describe this medical microscopy image in detail:"
            
            # Generate caption
            generated_ids = self.blip_model.generate(
                **inputs,
                prompt=prompt,
                max_new_tokens=100,
                min_new_tokens=30,
                do_sample=True,
                top_k=50,
                top_p=0.95,
                temperature=0.7,
                num_return_sequences=1
            )
            
            caption = self.processor.decode(generated_ids[0], skip_special_tokens=True)
            
            # Add staining and magnification if not present
            if stains and not re.search(stain_pattern, caption):
                most_common_stain = max(set(stains), key=stains.count)
                caption += f" ({most_common_stain})"
                
            if magnifications and not re.search(magnification_pattern, caption):
                most_common_mag = max(set(magnifications), key=magnifications.count)
                if not caption.endswith(')'):
                    caption += f" (x{most_common_mag})"
                else:
                    caption = caption[:-1] + f", x{most_common_mag})"
                    
            return caption
            
        except Exception as e:
            print(f"Error generating caption: {str(e)}")
            return "Error generating caption"

def main():
    """Main function to test the image captioning system"""
    # Initialize captioner
    captioner = MedicalImageCaptioning()
    
    # Build prototype database
    train_dir = '/home/rayhan/zero-med/Datasets/pubmed_processed/train'
    captioner.build_prototypes(train_dir)
    
    # Test on some images
    test_dir = '/home/rayhan/zero-med/Datasets/pubmed_processed/test'
    test_image_dir = os.path.join(test_dir, 'images')
    test_caption_file = os.path.join(test_dir, 'captions', 'captions.json')
    
    # Load test captions
    with open(test_caption_file, 'r') as f:
        test_captions = json.load(f)
    
    print("\nGenerating captions...\n")
    
    # Process first 10 test images
    results = []
    for i, (image_id, caption_data) in enumerate(list(test_captions.items())[:10]):
        print(f"Processing image {i+1}/10 (ID: {image_id})")
        
        # Get image UUID and caption from caption data
        if not isinstance(caption_data, dict):
            print(f"Skipping {image_id}: Invalid caption data format")
            continue
            
        image_uuid = caption_data.get('uuid')
        if not image_uuid:
            print(f"Skipping {image_id}: No UUID found")
            continue
            
        image_filename = f"{image_uuid}.jpg"
        ground_truth = caption_data['caption']
        
        # Generate caption
        image_path = os.path.join(test_image_dir, image_filename)
        if not os.path.exists(image_path):
            print(f"Skipping {image_id}: Image file not found at {image_path}")
            continue
            
        print(f"Processing image: {image_filename}")
        similar_prototypes = captioner.find_similar_prototypes(image_path)
        generated_caption = captioner.generate_caption(image_path, similar_prototypes)
        
        # Calculate metrics
        def calculate_bleu(reference, candidate, n):
            """Calculate BLEU-N score"""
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
            """Calculate ROUGE-L score"""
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
        
        bleu1 = calculate_bleu(ground_truth, generated_caption, 1)
        bleu2 = calculate_bleu(ground_truth, generated_caption, 2)
        rouge_l = calculate_rouge_l(ground_truth, generated_caption)
        
        # Print results
        print(f"Ground truth: {ground_truth}")
        print(f"Generated  : {generated_caption}")
        print(f"Metrics    : BLEU-1={bleu1:.3f}, BLEU-2={bleu2:.3f}, ROUGE-L={rouge_l:.3f}\n")
        
        # Store results
        results.append({
            'image_name': image_filename,
            'ground_truth': ground_truth,
            'generated_caption': generated_caption,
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
    
    print("Average Metrics across 10 images:")
    print(f"BLEU-1     : {avg_bleu1:.3f}")
    print(f"BLEU-2     : {avg_bleu2:.3f}")
    print(f"ROUGE-L    : {avg_rouge_l:.3f}")
    
    # Save results
    output_file = 'test_results_blip2.json'
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)

if __name__ == "__main__":
    main()
