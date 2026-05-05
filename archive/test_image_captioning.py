import os
import sys
import json
import torch
import base64
import numpy as np
from tqdm import tqdm
from PIL import Image
import torchvision.transforms as transforms
from io import BytesIO
from transformers import (
    AutoTokenizer, AutoModelForCausalLM, AutoModelForSeq2SeqLM, 
    AutoProcessor, AutoModel, VisionEncoderDecoderModel,
    ViTFeatureExtractor, GPT2TokenizerFast, T5ForConditionalGeneration, T5Tokenizer
)
from torchvision.models import resnet50, ResNet50_Weights
import nltk
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_score import rouge_scorer
import re
import datetime
from sklearn.cluster import KMeans
from collections import Counter
import random
from torch.nn.functional import normalize
from torch import nn
import torch.nn.functional as F
from sklearn.metrics.pairwise import cosine_similarity

class MedicalImageCaptioning:
    def __init__(self, prototype_threshold=0.6, device='cuda'):
        """Initialize the captioner with T5 model and device"""
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load T5 model for image captioning
        self.model_name = "t5-base"
        self.tokenizer = T5Tokenizer.from_pretrained(self.model_name)
        self.model = T5ForConditionalGeneration.from_pretrained(self.model_name)
        self.model.eval()
        self.model.to(device)
        
        # Load ResNet model for feature extraction
        self.resnet = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
        self.resnet.eval()
        self.resnet.to(device)
        
        # Configure model for better medical text generation
        self.model.config.max_length = 150
        self.model.config.min_length = 30
        self.model.config.length_penalty = 2.0
        self.model.config.early_stopping = True
        self.model.config.no_repeat_ngram_size = 3
        self.model.config.num_beams = 5
        self.model.config.temperature = 0.7
        self.model.config.top_k = 50
        self.model.config.top_p = 0.95
        self.model.config.repetition_penalty = 1.2
        
        self.prototype_threshold = prototype_threshold
        self.database = []
        
        # Image preprocessing
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def extract_image_features(self, image_path):
        """Extract features from image using ResNet"""
        image = Image.open(image_path).convert('RGB')
        image = self.transform(image).unsqueeze(0).to(self.device)
        with torch.no_grad():
            features = self.resnet(image)
        return features.cpu().numpy()[0]

    def find_similar_prototypes(self, image_path, k=5):
        """Find similar images using cosine similarity"""
        if len(self.database) == 0:
            return []
        
        # Extract features for the query image
        query_features = self.extract_image_features(image_path)
        
        # Calculate similarities with all prototypes
        similarities = []
        for prototype in self.database:
            sim = cosine_similarity([query_features], [prototype['features']])[0][0]
            if sim > self.prototype_threshold:
                similarities.append((sim, prototype))
        
        # Sort by similarity score
        similarities.sort(key=lambda x: x[0], reverse=True)
        
        # Return top k prototypes
        return [p for _, p in similarities[:k]]

    def generate_caption(self, image_path, similar_prototypes):
        """Generate caption using T5 model with similar prototypes as context"""
        if len(similar_prototypes) == 0:
            return "No similar images found in database."
        
        # Extract staining and magnification patterns
        stain_pattern = r'(?i)(H&E|HE|IHC|Papanicolaou|DAB|Hx|Giemsa|PAS)\s*(?:stain)?'
        mag_pattern = r'(?i)(?:x|×)?\s*(\d+)'
        
        stains = []
        magnifications = []
        reference_descriptions = []
        
        for p in similar_prototypes:
            caption = p['caption']
            # Extract stain and magnification
            stain_match = re.search(stain_pattern, caption)
            if stain_match:
                stains.append(stain_match.group(1))
            mag_match = re.search(mag_pattern, caption)
            if mag_match:
                magnifications.append(mag_match.group(1))
            
            # Clean caption
            caption = re.sub(r'\([^)]*\)', '', caption)  # Remove parentheses and contents
            caption = re.sub(r'[Ff]igure \d+[:.]\s*', '', caption)  # Remove figure references
            caption = re.sub(stain_pattern, '', caption)  # Remove stain info
            caption = re.sub(mag_pattern, '', caption)   # Remove magnification
            caption = re.sub(r'\s+', ' ', caption).strip()  # Clean whitespace
            if caption:
                reference_descriptions.append(caption)
        
        # Get most common stain and magnification
        most_common_stain = max(set(stains), key=stains.count) if stains else None
        most_common_mag = max(set(magnifications), key=magnifications.count) if magnifications else None
        
        # Create a simple prompt with reference cases
        ref_cases = reference_descriptions[:3]
        prompt = (
            "Summarize this microscopic image based on these similar cases:\n" + 
            "\n".join(ref_cases) + "\n\n" +
            "Summary:"
        )
        
        # Generate initial caption
        inputs = self.tokenizer(prompt, return_tensors="pt", max_length=512, truncation=True)
        input_ids = inputs.input_ids.to(self.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                input_ids,
                max_length=self.model.config.max_length,
                min_length=self.model.config.min_length,
                num_beams=self.model.config.num_beams,
                no_repeat_ngram_size=self.model.config.no_repeat_ngram_size,
                length_penalty=self.model.config.length_penalty,
                early_stopping=self.model.config.early_stopping,
                temperature=self.model.config.temperature,
                do_sample=True,
                top_k=self.model.config.top_k,
                top_p=self.model.config.top_p,
                repetition_penalty=self.model.config.repetition_penalty
            )
        
        caption = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Clean up the generated caption
        caption = re.sub(r'Summarize this.*similar cases:', '', caption)
        caption = re.sub(r'Summary:', '', caption)
        caption = re.sub(r'False\s*[>gt;]\s*', '', caption)
        caption = re.sub(r'True\s*[>gt;]\s*', '', caption)
        caption = re.sub(r'not_[\w.@/]+', '', caption)
        caption = re.sub(r'apologies[^.]*\.', '', caption)
        caption = re.sub(r'Generate.*description\.?', '', caption)
        caption = re.sub(r'Describe.*manner\.?', '', caption)
        caption = re.sub(r'\s+', ' ', caption).strip()
        
        # Remove any remaining reference cases from output
        for ref in ref_cases:
            caption = caption.replace(ref, '')
        
        # Clean up any artifacts from reference removal
        caption = re.sub(r'\s+', ' ', caption)
        caption = re.sub(r'[,\s]*\.[,\s]*', '. ', caption)
        caption = re.sub(r'^\W+|\W+$', '', caption)
        caption = re.sub(r'[^a-zA-Z0-9\s\.,\(\)]+', '', caption)  # Remove non-standard characters
        
        # Ensure proper sentence structure
        if caption and not caption[0].isupper():
            caption = caption[0].upper() + caption[1:]
        if caption and not caption.endswith('.'):
            caption += '.'
            
        # Add stain and magnification if available
        if most_common_stain and most_common_mag:
            caption = f"{caption} ({most_common_stain} stain, x{most_common_mag})"
        elif most_common_stain:
            caption = f"{caption} ({most_common_stain} stain)"
        elif most_common_mag:
            caption = f"{caption} (x{most_common_mag})"
            
        return caption

    def build_prototypes(self, train_dir):
        """Build database of image features and captions"""
        print("Loading image embedding database...")
        
        images_dir = os.path.join(train_dir, 'images')
        captions_dir = os.path.join(train_dir, 'captions')
        captions_file = os.path.join(captions_dir, 'captions.json')
        
        # Clear existing database
        self.database = []
        
        # Load captions from JSON
        with open(captions_file, 'r') as f:
            captions_data = json.load(f)
            train_captions = {item['uuid'] + '.jpg': item['caption'] 
                            for item in captions_data.values()}
        
        # Process each image
        for image_id, caption in train_captions.items():
            image_path = os.path.join(images_dir, image_id)
            
            try:
                # Extract features
                features = self.extract_image_features(image_path)
                
                # Store in database
                self.database.append({
                    'image_id': image_id,
                    'features': features,
                    'caption': caption
                })
                
            except Exception as e:
                print(f"Error processing {image_id}: {str(e)}")
                continue
        
        print(f"Loaded database with {len(self.database)} images\n")

def evaluate_captions(generated, ground_truth):
    """Calculate evaluation metrics between generated and ground truth captions"""
    from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
    from rouge_score import rouge_scorer
    import nltk
    
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        nltk.download('punkt')
    
    # Basic sentence tokenization
    def tokenize(text):
        # Normalize text
        text = text.lower().strip()
        # Simple tokenization
        return nltk.word_tokenize(text)
    
    # Initialize BLEU smoothing
    smoothie = SmoothingFunction().method1
    
    # Tokenize both captions
    gen_tokens = tokenize(generated)
    ref_tokens = tokenize(ground_truth)
    
    # Calculate BLEU scores with smoothing
    bleu1 = sentence_bleu([ref_tokens], gen_tokens, weights=(1.0, 0, 0, 0), smoothing_function=smoothie)
    bleu2 = sentence_bleu([ref_tokens], gen_tokens, weights=(0.5, 0.5, 0, 0), smoothing_function=smoothie)
    
    # Calculate ROUGE-L score (looks at longest common subsequence)
    scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
    rouge_scores = scorer.score(ground_truth, generated)
    rouge_l = rouge_scores['rougeL'].fmeasure
    
    return {
        'bleu1': float(bleu1),
        'bleu2': float(bleu2),
        'rouge_l': float(rouge_l)
    }

def calculate_average_metrics(results):
    avg_metrics = {
        'bleu1': float(np.mean([r['metrics']['bleu1'] for r in results])),
        'bleu2': float(np.mean([r['metrics']['bleu2'] for r in results])),
        'rouge_l': float(np.mean([r['metrics']['rouge_l'] for r in results]))
    }
    return avg_metrics

def load_captions(captions_file):
    with open(captions_file, 'r') as f:
        data = json.load(f)
        captions = {item['uuid'] + '.jpg': item['caption'] 
                    for item in data.values()}
    return captions

def main():
    # Set random seed for reproducibility
    random.seed(42)
    
    # Set paths
    train_dir = "/home/rayhan/zero-med/Datasets/pubmed_processed/train"
    test_dir = "/home/rayhan/zero-med/Datasets/pubmed_processed/test"
    
    # Load test captions
    test_captions = {}
    test_captions_dir = os.path.join(test_dir, 'captions')
    test_images_dir = os.path.join(test_dir, 'images')
    
    # Load test captions from JSON file
    with open(os.path.join(test_captions_dir, 'captions.json'), 'r') as f:
        captions_data = json.load(f)
        test_captions = {item['uuid'] + '.jpg': item['caption'] 
                        for item in captions_data.values()}
    
    # Randomly select 10 test images
    test_image_ids = random.sample(list(test_captions.keys()), 10)
    
    captioner = MedicalImageCaptioning()
    
    # Build database
    captioner.build_prototypes(train_dir)
    
    results = []
    total_metrics = {
        'bleu1': 0,
        'bleu2': 0,
        'rouge_l': 0
    }
    
    print("\nGenerating captions...")
    for image_id in test_image_ids:
        print(f"\nProcessing image: {image_id}")
        ground_truth = test_captions[image_id]
        image_path = os.path.join(test_images_dir, image_id)
        
        # Generate caption
        similar_prototypes = captioner.find_similar_prototypes(image_path)
        generated = captioner.generate_caption(image_path, similar_prototypes)
        
        metrics = evaluate_captions(generated, ground_truth)
        print(f"Ground truth: {ground_truth}")
        print(f"Generated  : {generated}")
        print(f"Metrics    : BLEU-1={metrics['bleu1']:.3f}, BLEU-2={metrics['bleu2']:.3f}, "
              f"ROUGE-L={metrics['rouge_l']:.3f}")
        
        results.append({
            'image': image_id,
            'ground_truth': ground_truth,
            'generated': generated,
            'metrics': metrics
        })
        
        for metric in total_metrics:
            total_metrics[metric] += metrics[metric]
    
    # Calculate averages
    num_images = len(test_image_ids)
    avg_metrics = {k: v/num_images for k, v in total_metrics.items()}
    
    print(f"\nAverage Metrics across {num_images} images:")
    print(f"BLEU-1     : {avg_metrics['bleu1']:.3f}")
    print(f"BLEU-2     : {avg_metrics['bleu2']:.3f}")
    print(f"ROUGE-L    : {avg_metrics['rouge_l']:.3f}")
    
    # Save results
    with open('test_results.json', 'w') as f:
        json.dump(results, f, indent=2)

if __name__ == "__main__":
    main()
