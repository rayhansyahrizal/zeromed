#!/usr/bin/env python3
"""
Build COCO RAG Database using CLIP Vision Encoder
Based on RLCF implementation for consistency with TTA system
"""

import os
import sys
import json
import torch
import numpy as np
from PIL import Image
from tqdm import tqdm
from argparse import ArgumentParser

# Add RLCF path to use their CLIP implementation
sys.path.append(os.path.join(os.getcwd(), 'RLCF'))

try:
    from image_llm.clip import clip
    CLIP_AVAILABLE = True
    print("✅ Using RLCF CLIP implementation")
except ImportError:
    print("⚠️  RLCF CLIP not available, falling back to OpenAI CLIP")
    try:
        import clip
        CLIP_AVAILABLE = True
    except ImportError:
        print("❌ No CLIP implementation found. Please install: pip install git+https://github.com/openai/CLIP.git")
        CLIP_AVAILABLE = False

def build_coco_database_with_clip(
    coco_train_json="RLCF/dataset/annotations/coco2014/coco_karpathy_train.json",
    coco_train_images="RLCF/dataset/coco/train2014/",
    output_path='MedImageInsights/coco_rag_database_clip.json',
    clip_model_type="ViT-B/32",
    max_samples=10000,
    batch_size=32
):
    """Build COCO database using CLIP vision encoder (same as RLCF implementation)"""
    
    if not CLIP_AVAILABLE:
        raise ImportError("CLIP is required for this script")
    
    print("🚀 Building COCO RAG Database using CLIP Vision Encoder")
    print("=" * 60)
    
    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"📱 Device: {device}")
    
    # Load CLIP model (same as RLCF)
    print(f"🔄 Loading CLIP model: {clip_model_type}")
    try:
        clip_model, preprocess = clip.load(clip_model_type, device=device, jit=False)
        clip_model.float()
        clip_model.eval()
        print(f"✅ CLIP model loaded successfully")
    except Exception as e:
        print(f"❌ Error loading CLIP model: {e}")
        return False
    
    # Load COCO annotations
    print(f"📂 Loading COCO annotations from: {coco_train_json}")
    if not os.path.exists(coco_train_json):
        print(f"❌ Annotation file not found: {coco_train_json}")
        return False
    
    try:
        with open(coco_train_json, 'r') as f:
            coco_data = json.load(f)
        print(f"✅ Loaded {len(coco_data)} annotation entries")
    except Exception as e:
        print(f"❌ Error loading annotations: {e}")
        return False
    
    # Verify images directory
    if not os.path.exists(coco_train_images):
        print(f"❌ Images directory not found: {coco_train_images}")
        return False
    
    # Limit samples for efficiency
    if max_samples and len(coco_data) > max_samples:
        coco_data = coco_data[:max_samples]
        print(f"🔢 Limited to {max_samples} samples for efficiency")
    
    print(f"🖼️  Processing {len(coco_data)} COCO images...")
    print(f"📦 Batch size: {batch_size}")
    
    # Process images in batches
    database = []
    successful_count = 0
    failed_count = 0
    
    for i in tqdm(range(0, len(coco_data), batch_size), desc="Processing batches"):
        batch_items = coco_data[i:i + batch_size]
        batch_images = []
        valid_items = []
        
        # Prepare batch
        for item in batch_items:
            image_path = os.path.join(coco_train_images, item['image'])
            
            if os.path.exists(image_path):
                try:
                    image = Image.open(image_path).convert('RGB')
                    # Use CLIP preprocessing (same as RLCF)
                    processed_image = preprocess(image)
                    batch_images.append(processed_image)
                    valid_items.append(item)
                except Exception as e:
                    failed_count += 1
                    if failed_count <= 5:  # Show first 5 errors
                        print(f"⚠️  Error loading {image_path}: {e}")
                    continue
            else:
                failed_count += 1
                if failed_count <= 5:  # Show first 5 errors
                    print(f"⚠️  Image not found: {image_path}")
        
        # Process batch if not empty
        if batch_images:
            try:
                # Stack images and extract CLIP features (same as RLCF)
                batch_tensor = torch.stack(batch_images).to(device)
                
                with torch.no_grad():
                    with torch.cuda.amp.autocast():
                        # Extract CLIP image embeddings (same method as RLCF)
                        clip_embeddings = clip_model.encode_image(batch_tensor).to(device, dtype=torch.float32)
                        # Normalize (optional, but often beneficial for retrieval)
                        clip_embeddings = clip_embeddings / clip_embeddings.norm(2, -1, keepdim=True)
                        embeddings = clip_embeddings.cpu().numpy()
                
                # Add to database
                for item, embedding in zip(valid_items, embeddings):
                    # Use first caption if multiple available
                    caption = item['caption'][0] if isinstance(item['caption'], list) else item['caption']
                    
                    database.append({
                        'id': os.path.basename(item['image']).split('.')[0],
                        'image_path': os.path.join(coco_train_images, item['image']),
                        'caption': caption,
                        'embedding': embedding.tolist()
                    })
                    successful_count += 1
                    
            except Exception as e:
                print(f"❌ Error processing batch {i//batch_size + 1}: {e}")
                continue
    
    print(f"\n📊 Processing Results:")
    print(f"   ✅ Successfully processed: {successful_count} images")
    print(f"   ❌ Failed to process: {failed_count} images")
    print(f"   📈 Success rate: {successful_count/(successful_count+failed_count)*100:.1f}%")
    
    if not database:
        print("❌ No images were successfully processed!")
        return False
    
    # Save database
    print(f"💾 Saving database to: {output_path}")
    try:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, 'w') as f:
            json.dump({'images': database}, f, indent=2)
        print(f"✅ Database saved successfully")
    except Exception as e:
        print(f"❌ Error saving database: {e}")
        return False
    
    # Print statistics
    print(f"\n📊 Database Statistics:")
    print(f"   🖼️  Total images: {len(database)}")
    print(f"   🤖 CLIP model: {clip_model_type}")
    print(f"   📐 Embedding dimension: {len(database[0]['embedding']) if database else 'N/A'}")
    print(f"   📝 Sample caption: {database[0]['caption'][:100]}..." if database else "")
    print(f"   💾 Database size: {os.path.getsize(output_path) / (1024*1024):.1f} MB" if os.path.exists(output_path) else "")
    
    print("\n🎉 COCO CLIP database creation completed successfully!")
    return True

def main():
    parser = ArgumentParser(description="Build COCO RAG Database using CLIP Vision Encoder")
    
    parser.add_argument('--coco_train_json', 
                        default='RLCF/dataset/annotations/coco2014/coco_karpathy_train.json',
                        help='Path to COCO training annotations JSON file')
    
    parser.add_argument('--coco_train_images', 
                        default='RLCF/dataset/coco/train2014/',
                        help='Path to COCO training images directory')
    
    parser.add_argument('--output_path', 
                        default='MedImageInsights/coco_rag_database_clip.json',
                        help='Output path for the RAG database')
    
    parser.add_argument('--clip_model_type', 
                        default='ViT-B/32',
                        choices=['RN50', 'RN101', 'RN50x4', 'RN50x16', 'RN50x64', 
                                'ViT-B/32', 'ViT-B/16', 'ViT-L/14', 'ViT-L/14@336px'],
                        help='CLIP model type to use')
    
    parser.add_argument('--max_samples', 
                        type=int, 
                        default=10000,
                        help='Maximum number of samples to process (None for all)')
    
    parser.add_argument('--batch_size', 
                        type=int, 
                        default=32,
                        help='Batch size for processing images')
    
    args = parser.parse_args()
    
    print("🚀 COCO RAG Database Builder")
    print(f"📋 Configuration:")
    print(f"   📂 Annotations: {args.coco_train_json}")
    print(f"   🖼️  Images: {args.coco_train_images}")
    print(f"   💾 Output: {args.output_path}")
    print(f"   🤖 CLIP Model: {args.clip_model_type}")
    print(f"   🔢 Max Samples: {args.max_samples}")
    print(f"   📦 Batch Size: {args.batch_size}")
    print()
    
    # Run the database creation
    success = build_coco_database_with_clip(
        coco_train_json=args.coco_train_json,
        coco_train_images=args.coco_train_images,
        output_path=args.output_path,
        clip_model_type=args.clip_model_type,
        max_samples=args.max_samples,
        batch_size=args.batch_size
    )
    
    if success:
        print("\n🎯 Next Steps:")
        print(f"1. Update RAG database path in your scripts to: {args.output_path}")
        print("2. Run RAG+TTA experiments with COCO dataset")
        print("3. Compare results with medical database")
    else:
        print("\n❌ Database creation failed. Please check the error messages above.")
        sys.exit(1)

if __name__ == "__main__":
    main() 