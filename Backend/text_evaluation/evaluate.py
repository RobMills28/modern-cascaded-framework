#!/usr/bin/env python3
import sys
from pathlib import Path

def evaluate_texts(original_file, final_file):
    # Install packages if needed
    try:
        from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
        from rouge_score import rouge_scorer
        from sentence_transformers import SentenceTransformer
        import bert_score
    except ImportError:
        print("Installing required packages...")
        import subprocess
        subprocess.check_call([sys.executable, "-m", "pip", "install", 
                             "nltk", "rouge-score", "sentence-transformers", "bert-score"])
        import nltk
        nltk.download('punkt', quiet=True)
        from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
        from rouge_score import rouge_scorer
        from sentence_transformers import SentenceTransformer
        import bert_score
    
    # Read files
    original = Path(original_file).read_text().strip()
    final = Path(final_file).read_text().strip()
    
    # Calculate metrics
    ref_tokens = original.lower().split()
    cand_tokens = final.lower().split()
    bleu = sentence_bleu([ref_tokens], cand_tokens)
    
    scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
    rouge = scorer.score(original, final)['rougeL'].fmeasure
    
    P, R, F1 = bert_score.score([final], [original], lang='en', verbose=False)
    bert_f1 = float(F1.mean())
    
    # Print results
    print(f"BLEU: {bleu:.4f}")
    print(f"ROUGE-L: {rouge:.4f}")
    print(f"BERT F1: {bert_f1:.4f}")

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python evaluate.py original.txt final.txt")
        sys.exit(1)
    
    evaluate_texts(sys.argv[1], sys.argv[2])