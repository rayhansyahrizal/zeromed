import os
import sys
import json
import torch
import base64
import numpy as np
from tqdm import tqdm
from PIL import Image
from io import BytesIO
from transformers import GPT2LMHeadModel, GPT2Tokenizer
from timm import create_model
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics.pairwise import cosine_similarity
from torchvision import transforms

# Add MedImageInsights to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'MedImageInsights'))
from medimageinsightmodel import MedImageInsight

class MedicalImageCaptioning:
    def __init__(self, prototype_threshold=0.8):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Load models
        print("Loading models...")
        self.vision_model = create_model('resnet50', pretrained=True)
        self.vision_model.fc = nn.Identity()  # Remove classification layer
        self.vision_model = self.vision_model.to(self.device)
        self.vision_model.eval()
        
        # Initialize GPT-2 with medical domain config
        self.tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
        self.text_model = GPT2LMHeadModel.from_pretrained('gpt2')
        self.text_model = self.text_model.to(self.device)
        self.text_model.eval()
        
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            
        self.prototype_threshold = prototype_threshold
        self.prototypes = []
        self.captions_data = None
        
        # Image preprocessing
        self.image_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                              std=[0.229, 0.224, 0.225])
        ])
    
    def load_captions(self, captions_file):
        """Load image captions from JSON file"""
        with open(captions_file, 'r') as f:
            data = json.load(f)
            # Create a mapping from UUID to caption
            self.captions_data = {item['uuid'] + '.jpg': item['caption'] 
                                for item in data.values()}
            
    def read_image(self, image_path):
        """Read and preprocess image"""
        try:
            image = Image.open(image_path).convert('RGB')
            image_tensor = self.image_transform(image).unsqueeze(0)
            
            # Convert to base64 for storage
            buffered = BytesIO()
            image.save(buffered, format="JPEG")
            img_str = base64.b64encode(buffered.getvalue()).decode()
            
            return image_tensor, img_str
            
        except Exception as e:
            print(f"Error reading image {image_path}: {str(e)}")
            return None, None
    
    def get_image_embedding(self, image_tensor):
        """Get image embedding using vision model"""
        with torch.no_grad():
            image_tensor = image_tensor.to(self.device)
            embedding = self.vision_model(image_tensor)
            # Normalize embedding
            embedding = F.normalize(embedding, p=2, dim=1)
            return embedding
    
    def build_prototypes(self, train_dir):
        """Build prototype embeddings from training set"""
        print("Building prototypes from training dataset...")
        images_dir = os.path.join(train_dir, "images")
        
        for img_file in tqdm(os.listdir(images_dir)):
            if not img_file.endswith(('.jpg', '.jpeg')):
                continue
                
            img_path = os.path.join(images_dir, img_file)
            image_tensor, base64_image = self.read_image(img_path)
            
            if image_tensor is None:
                continue
            
            # Get image embedding
            embedding = self.get_image_embedding(image_tensor)
            
            # Get corresponding caption
            uuid = img_file.replace('.jpg', '')
            caption = ""
            for entry in self.captions_data.values():
                if entry['uuid'] == uuid:
                    caption = entry['caption']
                    break
            
            if caption:
                self.prototypes.append({
                    'embedding': embedding.cpu().numpy(),
                    'caption': caption,
                    'uuid': uuid
                })
        
        print(f"Built {len(self.prototypes)} prototypes")
    
    def get_similar_prototypes(self, base64_image):
        """Find similar prototypes using cosine similarity"""
        # Convert base64 back to image tensor
        try:
            img_data = base64.b64decode(base64_image)
            image = Image.open(BytesIO(img_data)).convert('RGB')
            image_tensor = self.image_transform(image).unsqueeze(0)
            
            # Get embedding for input image
            query_embedding = self.get_image_embedding(image_tensor).cpu().numpy()
            
            # Calculate similarities
            similarities = []
            for proto in self.prototypes:
                sim = cosine_similarity(query_embedding, proto['embedding'])[0][0]
                similarities.append((sim, proto))
            
            # Sort by similarity
            similarities.sort(reverse=True)
            return similarities
            
        except Exception as e:
            print(f"Error processing image: {str(e)}")
            return []
    
    def generate_caption(self, base64_image, similar_prototypes):
        """Generate caption using similar prototypes as context"""
        if not similar_prototypes:
            return "Unable to find sufficiently similar reference images for captioning."
            
        # Create a more focused medical prompt with specific instructions
        prompt = (
            "You are a medical image analysis expert. Generate a precise, technical description "
            "of medical images focusing on histological, pathological, and anatomical features.\n\n"
            "Here are examples of good medical image descriptions:\n"
        )
        
        # Use top 3 most similar prototypes with high similarity
        used_examples = 0
        for sim, proto in similar_prototypes:
            if sim >= self.prototype_threshold and used_examples < 3:
                prompt += f"Image {used_examples + 1}: {proto['caption']}\n"
                used_examples += 1
        
        prompt += (
            "\nNow, describe the current medical image in a similar technical style. "
            "Focus on: staining methods, cellular features, magnification, and visible pathological changes. "
            "Keep the description concise and medical. Description:"
        )
        
        try:
            # Generate caption with controlled parameters
            inputs = self.tokenizer(prompt, return_tensors="pt", padding=True, truncation=True, max_length=256)
            inputs = inputs.to(self.device)
            
            with torch.no_grad():
                outputs = self.text_model.generate(
                    inputs.input_ids,
                    max_length=75,  # Shorter for more focused descriptions
                    min_length=20,
                    num_return_sequences=3,  # Generate multiple and pick best
                    temperature=0.7,
                    top_p=0.9,
                    repetition_penalty=1.2,
                    pad_token_id=self.tokenizer.pad_token_id,
                    no_repeat_ngram_size=3,
                    do_sample=True,
                    early_stopping=True
                )
            
            # Score and select best caption
            best_caption = None
            best_score = -1
            
            for output in outputs:
                caption = self.tokenizer.decode(output, skip_special_tokens=True)
                generated_part = caption.split("Description:")[-1].strip()
                
                # Score based on medical terms presence
                score = 0
                medical_terms = ['stain', 'cell', 'tissue', 'microscop', 'histolog', 'patholog',
                               'magnification', 'x', 'specimen', 'biopsy', 'lesion', 'nuclear',
                               'cytoplasm', 'immunohistochemical', 'h&e']
                
                for term in medical_terms:
                    if term in generated_part.lower():
                        score += 1
                
                # Penalize non-medical narrative
                narrative_terms = ['patient', 'doctor', 'hospital', 'symptom', 'treatment', 'medication']
                for term in narrative_terms:
                    if term in generated_part.lower():
                        score -= 1
                
                if score > best_score:
                    best_score = score
                    best_caption = generated_part
            
            if best_caption:
                # Clean up the caption
                sentences = [s.strip() for s in best_caption.split('.') if s.strip()]
                if sentences:
                    # Select the most medical sentence
                    best_sentence = max(sentences, 
                                     key=lambda s: sum(term in s.lower() 
                                                     for term in medical_terms))
                    return best_sentence + '.'
            
            return best_caption + '.' if not best_caption.endswith('.') else best_caption
            
        except Exception as e:
            print(f"Error generating caption: {str(e)}")
            return "Error generating caption for this image."

def main():
    # Initialize
    captioner = MedicalImageCaptioning()
    
    # Load captions
    captioner.load_captions("/home/rayhan/zero-med/Datasets/pubmed_set/captions.json")
    
    # Build prototypes from dataset
    print("Building prototypes from dataset...")
    captioner.build_prototypes("/home/rayhan/zero-med/Datasets/pubmed_set")
    
    # Example: Generate caption for a test image
    test_image_path = "/home/rayhan/zero-med/Datasets/pubmed_set/images/0ac8985e-803b-47e0-9a8a-7419c780450d.jpg"
    if os.path.exists(test_image_path):
        pil_image, base64_image = captioner.read_image(test_image_path)
        similar_prototypes = captioner.get_similar_prototypes(base64_image)
        caption = captioner.generate_caption(base64_image, similar_prototypes)
        print(f"Generated Caption: {caption}")

if __name__ == "__main__":
    main()
