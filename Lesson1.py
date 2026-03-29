# Sentiment analysis using Hugging Face Transformers

import sys
from transformers import pipeline

def main(sentences):
    # safetensors uses mmap, which kept crashing python for me with a memory leak
    classifier = pipeline("sentiment-analysis", model_kwargs={"use_safetensors": False})
    results = classifier(sentences)

    for sentence, result in zip(sentences, results):
        print(f"{sentence!r} -> {result['label']} ({result['score']:.4f})")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 Lesson1.py \"sentence 1\" \"sentence 2\" ...")
        sys.exit(1)
    main(sys.argv[1:])
