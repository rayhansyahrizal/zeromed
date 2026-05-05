#!/usr/bin/env python3
"""
Debug script to test why ROUGE-2, CIDEr, and CLIPScore are returning zero
"""

import sys
import numpy as np

# Test ROUGE-2 specifically
def test_rouge2():
    print("🔍 TESTING ROUGE-2...")
    
    try:
        from rouge_score import rouge_scorer
        scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
        
        # Test examples - some should have ROUGE-2 > 0
        test_cases = [
            # Good overlap case
            {
                'reference': 'chest x-ray shows bilateral pulmonary infiltrates',
                'candidate': 'bilateral pulmonary infiltrates are visible on chest radiograph'
            },
            # Poor overlap case (your scenario)
            {
                'reference': 'ct scan shows liver lesion',
                'candidate': 'medical scan of abdominal region'  
            },
            # No bigram overlap
            {
                'reference': 'heart shows normal size',
                'candidate': 'brain appears healthy'
            }
        ]
        
        for i, case in enumerate(test_cases, 1):
            scores = scorer.score(case['reference'], case['candidate'])
            print(f"\n  Test {i}:")
            print(f"    Reference: {case['reference']}")
            print(f"    Candidate: {case['candidate']}")
            print(f"    ROUGE-1: {scores['rouge1'].fmeasure:.3f}")
            print(f"    ROUGE-2: {scores['rouge2'].fmeasure:.3f}")
            print(f"    ROUGE-L: {scores['rougeL'].fmeasure:.3f}")
            
            # Analyze why ROUGE-2 is 0
            ref_words = case['reference'].lower().split()
            cand_words = case['candidate'].lower().split()
            
            ref_bigrams = set([f"{ref_words[i]} {ref_words[i+1]}" for i in range(len(ref_words)-1)])
            cand_bigrams = set([f"{cand_words[i]} {cand_words[i+1]}" for i in range(len(cand_words)-1)])
            
            print(f"    Reference bigrams: {ref_bigrams}")
            print(f"    Candidate bigrams: {cand_bigrams}")
            print(f"    Overlapping bigrams: {ref_bigrams.intersection(cand_bigrams)}")
        
        return True
        
    except Exception as e:
        print(f"❌ ROUGE test failed: {str(e)}")
        return False

# Test CIDEr specifically
def test_cider():
    print("\n🔍 TESTING CIDEr...")
    
    try:
        from pycocoevalcap.cider.cider import Cider
        from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer
        
        cider_scorer = Cider()
        tokenizer = PTBTokenizer()
        
        # Test with different sizes
        test_sizes = [5, 10, 20]  # Your original had 5 samples
        
        for size in test_sizes:
            print(f"\n  Testing with {size} samples...")
            
            # Create mock data with some similarity patterns
            gts = {}
            res = {}
            
            base_references = [
                "chest x-ray shows normal heart size",
                "ct scan reveals liver lesion", 
                "mri demonstrates brain abnormality",
                "ultrasound shows kidney stones",
                "fluoroscopy guided procedure successful"
            ]
            
            base_candidates = [
                "normal heart visible on chest radiograph",
                "liver shows abnormal lesion on ct",
                "brain scan reveals structural changes", 
                "kidney imaging shows stone formation",
                "imaging guided intervention completed"
            ]
            
            for i in range(size):
                ref_idx = i % len(base_references)
                cand_idx = i % len(base_candidates)
                
                gts[i] = [{'caption': base_references[ref_idx]}]
                res[i] = [{'caption': base_candidates[cand_idx]}]
            
            # Tokenize
            try:
                gts_tokenized = tokenizer.tokenize(gts)
                res_tokenized = tokenizer.tokenize(res)
                
                # Compute CIDEr
                cider_score, scores_array = cider_scorer.compute_score(gts_tokenized, res_tokenized)
                print(f"    CIDEr Score: {cider_score:.3f}")
                print(f"    Individual scores: {scores_array[:3]}...")  # Show first 3
                
                if cider_score == 0.0:
                    print(f"    ⚠️  CIDEr is 0 - likely due to insufficient similarity patterns")
                
            except Exception as e:
                print(f"    ❌ CIDEr computation failed: {str(e)}")
        
        return True
        
    except Exception as e:
        print(f"❌ CIDEr test failed: {str(e)}")
        return False

# Test CLIPScore specifically  
def test_clip():
    print("\n🔍 TESTING CLIPScore...")
    
    try:
        import clip
        import torch
        from PIL import Image
        
        print("  Loading CLIP model...")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"  Using device: {device}")
        
        try:
            model, preprocess = clip.load("ViT-B/32", device=device)
            print("  ✅ CLIP model loaded successfully")
            
            # Create a test image
            test_image = Image.new('RGB', (224, 224), color='red')
            
            # Test captions
            test_captions = [
                "a red colored image",
                "medical scan of chest", 
                "this is completely unrelated text about cars"
            ]
            
            for caption in test_captions:
                try:
                    # Preprocess
                    image_input = preprocess(test_image).unsqueeze(0).to(device)
                    text_input = clip.tokenize([caption]).to(device)
                    
                    # Compute features
                    with torch.no_grad():
                        image_features = model.encode_image(image_input)
                        text_features = model.encode_text(text_input)
                        
                        # Normalize
                        image_features /= image_features.norm(dim=-1, keepdim=True)
                        text_features /= text_features.norm(dim=-1, keepdim=True)
                        
                        # Similarity
                        similarity = (image_features @ text_features.T).item()
                    
                    print(f"    Caption: '{caption}'")
                    print(f"    Similarity: {similarity:.3f} ({similarity*100:.1f}%)")
                    
                except Exception as e:
                    print(f"    ❌ Error with caption '{caption}': {str(e)}")
            
            return True
            
        except Exception as e:
            print(f"  ❌ Failed to load CLIP model: {str(e)}")
            print(f"  This is likely why CLIPScore is 0 in your results")
            
            # Check specific import issues
            try:
                import torch
                print(f"  PyTorch version: {torch.__version__}")
                print(f"  CUDA available: {torch.cuda.is_available()}")
            except:
                pass
                
            return False
        
    except ImportError as e:
        print(f"❌ CLIP import failed: {str(e)}")
        print("  Install with: pip install clip-by-openai")
        return False

# Test your actual data scenario
def test_real_scenario():
    print("\n🔍 TESTING REAL SCENARIO (5 samples, medical captions)...")
    
    # Simulate your actual data
    mock_results = [
        {
            'ground_truth': 'CT-guided rhizotomy needle placement in spine',
            'generated': 'Medical scan showing spinal intervention with needle guidance',
        },
        {
            'ground_truth': 'Fluoroscopy shows catheter position in vessel',
            'generated': 'Interventional radiology procedure with catheter visible',
        },
        {
            'ground_truth': 'X-ray demonstrates fracture in bone',
            'generated': 'Radiographic image shows bone abnormality',
        },
        {
            'ground_truth': 'MRI reveals brain tumor lesion',
            'generated': 'Brain imaging displays pathological findings',
        },
        {
            'ground_truth': 'Ultrasound guided biopsy procedure',
            'generated': 'Medical ultrasound with biopsy needle placement',
        }
    ]
    
    # Test ROUGE-2 on this data
    try:
        from rouge_score import rouge_scorer
        scorer = rouge_scorer.RougeScorer(['rouge2'], use_stemmer=True)
        
        rouge2_scores = []
        for i, case in enumerate(mock_results):
            score = scorer.score(case['ground_truth'], case['generated'])
            rouge2_score = score['rouge2'].fmeasure
            rouge2_scores.append(rouge2_score)
            
            print(f"  Sample {i+1}:")
            print(f"    GT: {case['ground_truth']}")
            print(f"    Gen: {case['generated']}")
            print(f"    ROUGE-2: {rouge2_score:.3f}")
        
        avg_rouge2 = np.mean(rouge2_scores)
        print(f"\n  Average ROUGE-2: {avg_rouge2:.3f}")
        
        if avg_rouge2 == 0.0:
            print("  ⚠️  This explains why your ROUGE-2 is 0!")
            print("  ➡️  Your generated captions have different word patterns than ground truth")
        
    except Exception as e:
        print(f"❌ Real scenario test failed: {str(e)}")

if __name__ == "__main__":
    print("🧪 DEBUGGING ZERO METRICS")
    print("="*50)
    
    rouge_ok = test_rouge2()
    cider_ok = test_cider() 
    clip_ok = test_clip()
    
    test_real_scenario()
    
    print(f"\n📊 SUMMARY:")
    print(f"  ROUGE-2: {'✅ Working' if rouge_ok else '❌ Failed'}")
    print(f"  CIDEr: {'✅ Working' if cider_ok else '❌ Failed'}")  
    print(f"  CLIPScore: {'✅ Working' if clip_ok else '❌ Failed'}")
    
    print(f"\n💡 RECOMMENDATIONS:")
    if not rouge_ok:
        print(f"  - Install rouge-score: pip install rouge-score")
    if not cider_ok:
        print(f"  - Install pycocoevalcap: pip install pycocoevalcap")
    if not clip_ok:
        print(f"  - Fix CLIP installation (likely PyTorch compatibility issue)")
        print(f"  - Try: pip install ftfy regex tqdm")
        print(f"  - Then: pip install git+https://github.com/openai/CLIP.git") 