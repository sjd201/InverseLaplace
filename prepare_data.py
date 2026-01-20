import numpy as np
import tiktoken
from datasets import load_dataset

def prepare_data(train_tokens=1_000_000, valid_tokens=30_000):
    enc = tiktoken.get_encoding('gpt2')

    # Load TinyStories dataset
    print("Loading TinyStories dataset...")
    dataset = load_dataset(
        "roneneldan/TinyStories",
        split="train",
        streaming=True
    )

    total_needed = train_tokens + valid_tokens
    all_tokens = []
    doc_count = 0

    print(f"Collecting {total_needed:,} tokens...")
    for example in dataset:
        tokens = enc.encode(example['text'])
        all_tokens.extend(tokens)
        doc_count += 1

        if doc_count % 100 == 0:
            print(f"  Processed {doc_count:,} docs, {len(all_tokens):,} tokens")

        if len(all_tokens) >= total_needed:
            break

    all_tokens = np.array(all_tokens[:total_needed], dtype=np.uint16)
    print(f"Collected {len(all_tokens):,} tokens from {doc_count:,} documents")

    # Split into train and valid
    train_data = all_tokens[:train_tokens]
    valid_data = all_tokens[train_tokens:train_tokens + valid_tokens]

    # Save
    np.save('TinyStories_train.npy', train_data)
    np.save('TinyStories_valid.npy', valid_data)

    print(f"Saved TinyStories_train.npy: {len(train_data):,} tokens")
    print(f"Saved TinyStories_valid.npy: {len(valid_data):,} tokens")


if __name__ == "__main__":
    prepare_data()
