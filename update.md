# Training Results Update

## Model Configuration

- **Vocabulary**: V = 50,257 (GPT-2 tokenizer)
- **Banks**: B = 5 (exponential decay buffers)
- **Max time constant**: Tmax = 16
- **After window**: 6 tokens
- **Learning rate**: 0.01
- **Contrastive suppression**: C = 30
- **Weight caps**: W_bidir = 200,000 nnz, W_future = 500,000 nnz

## Weight Matrices

| Matrix | Shape | Purpose |
|--------|-------|---------|
| W_future | (251285, 251285) | Predicts future context x_after from past context x_before |
| W_bidir | (502570, 50257) | Predicts target token from concatenated [x_before, x_after_pred] |

## Training Runs

### Run 1: Initial Training (0 → 500k tokens)

| Step | Train Rank | Train Top-1 | Oracle Rank | Oracle Top-1 | W_future nnz | tok/s |
|------|------------|-------------|-------------|--------------|--------------|-------|
| 50k | 10.0 | 20.9% | 10.0 | 20.9% | 513,612 | 44 |
| 100k | 7.0 | 22.6% | 7.0 | 23.6% | 526,847 | 43 |
| 150k | 6.0 | 23.8% | 6.0 | 25.3% | 532,976 | 42 |
| 200k | 5.0 | 25.3% | 5.0 | 26.8% | 526,119 | 43 |
| 250k | 5.0 | 25.4% | 5.0 | 27.3% | 522,690 | 43 |
| 300k | 6.0 | 24.5% | 6.0 | 26.4% | 502,426 | 43 |
| 350k | 6.0 | 25.5% | 6.0 | 26.9% | 508,020 | 43 |
| 400k | 6.0 | 25.3% | 6.0 | 26.8% | 513,727 | 44 |
| 450k | 6.0 | 25.6% | 6.0 | 26.9% | 519,330 | 44 |
| **500k** | **5.0** | **25.7%** | **5.0** | **27.4%** | 524,256 | 44 |

### Run 2: Continue Training (500k → 1M tokens)

| Step | Train Rank | Train Top-1 | Oracle Rank | Oracle Top-1 | W_future nnz | tok/s |
|------|------------|-------------|-------------|--------------|--------------|-------|
| 50k | 5.0 | 25.7% | 5.0 | 27.2% | 522,692 | 41 |
| 100k | 5.0 | 25.6% | 5.0 | 27.3% | 521,921 | 43 |
| 150k | 5.0 | 26.4% | 5.0 | 28.3% | 500,555 | 43 |
| 200k | 4.0 | 27.3% | 4.0 | 29.5% | 502,441 | 43 |
| 250k | 4.0 | 27.2% | 4.0 | 29.2% | 504,392 | 43 |
| 300k | 5.0 | 25.8% | 5.0 | 27.8% | 507,313 | 44 |
| 350k | 5.0 | 26.5% | 5.0 | 27.9% | 509,836 | 44 |
| 400k | 5.0 | 26.4% | 5.0 | 28.0% | 512,763 | 44 |
| 450k | 5.0 | 26.5% | 5.0 | 27.9% | 515,454 | 44 |
| **500k** | **5.0** | **26.6%** | **4.0** | **29.0%** | 517,033 | 44 |

**Cumulative: 1M tokens**

### Run 3: Continue Training (1M → 1.25M tokens)

| Step | Train Rank | Train Top-1 | Oracle Rank | Oracle Top-1 | W_future nnz | tok/s |
|------|------------|-------------|-------------|--------------|--------------|-------|
| 50k | 5.0 | 26.3% | 5.0 | 28.0% | 516,614 | 52 |
| 100k | 5.0 | 26.3% | 5.0 | 28.1% | 516,153 | 51 |
| 150k | 5.0 | 27.1% | 4.0 | 29.2% | 516,523 | 50 |
| 200k | 4.0 | 27.8% | 4.0 | 30.2% | 515,882 | 51 |
| **250k** | **4.0** | **27.7%** | **4.0** | **29.9%** | 515,400 | 52 |

**Cumulative: 1.25M tokens**

### Run 4: Continue Training (1.25M → 1.5M tokens)

| Step | Train Rank | Train Top-1 | Oracle Rank | Oracle Top-1 | W_future nnz | tok/s |
|------|------------|-------------|-------------|--------------|--------------|-------|
| 50k | 5.0 | 26.8% | 5.0 | 28.7% | 514,950 | 45 |
| 100k | 5.0 | 26.5% | 4.0 | 28.4% | 515,481 | 48 |
| 150k | 4.0 | 27.3% | 4.0 | 29.6% | 515,605 | 49 |
| 200k | 4.0 | 28.1% | 4.0 | 30.5% | 518,823 | 49 |
| **250k** | **4.0** | **28.0%** | **4.0** | **30.3%** | 521,843 | 48 |

**Cumulative: 1.5M tokens**

### Run 5: Continue Training (1.5M → 2.5M tokens)

| Step | Train Rank | Train Top-1 | Oracle Rank | Oracle Top-1 | W_future nnz | tok/s |
|------|------------|-------------|-------------|--------------|--------------|-------|
| 100k | 5.0 | 26.9% | 4.0 | 28.8% | 529,680 | 51 |
| 200k | 4.0 | 28.0% | 4.0 | 30.3% | 516,581 | 53 |
| 300k | 4.0 | 27.3% | 4.0 | 29.3% | 513,675 | 54 |
| 400k | 5.0 | 26.7% | 5.0 | 28.4% | 502,732 | 53 |
| 500k | 5.0 | 27.0% | 5.0 | 28.9% | 502,362 | 53 |
| 600k | 5.0 | 28.0% | 5.0 | 29.8% | 502,419 | 52 |
| 700k | 5.0 | 27.5% | 5.0 | 29.1% | 509,270 | 52 |
| 800k | 5.0 | 26.1% | 5.0 | 27.8% | 516,207 | 52 |
| **900k** | **5.0** | **27.8%** | **5.0** | **29.2%** | 500,436 | 52 |

**Cumulative: 2.5M tokens**

## Summary

| Milestone | Train Top-1 | Oracle Top-1 | Notes |
|-----------|-------------|--------------|-------|
| 500k | 25.7% | 27.4% | Initial training complete |
| 1M | 26.6% | 29.0% | Improvement continues |
| 1.25M | 27.7% | 29.9% | Approaching plateau |
| 1.5M | 28.0% | 30.3% | Peak oracle performance |
| 2.5M | 27.8% | 29.2% | Model has plateaued |

## Final Model Statistics

- **Total tokens trained**: 2.5M
- **W_bidir**: 200,000 nnz (at cap)
- **W_future**: 500,244 nnz (at cap)
- **Throughput**: ~52 tok/s
- **Train top-1 accuracy**: ~27-28%
- **Oracle top-1 accuracy**: ~29-30%
- **Median rank**: 4-5

## Text Generation Samples (2.5M tokens)

Prompt: "Once upon a time there was a little girl named"
> :. lovedThe little. She was so happy to and she said " "It is that day,, he could

Prompt: "The big brown dog ran through the"
> : the forest.. The She looked "Mommy and smiled said, said, but then, " "That

Prompt: "Tommy wanted to play with his friends but"
> : was very sad, "That sounds like a big box!. She was happy that she he was a brave and. He

Prompt: "One sunny morning, the rabbit hopped into the"
> : machines in a navy sea. One, and the little boy boy named He and. The little girl who lived She

Prompt: "The princess lived in a tall castle and she"
> : felt so much fun!" One day day, she wanted had never seen like she could play tag and he wanted to

## Observations

1. **Rapid early improvement**: Model improved quickly from 20.9% to 25% top-1 in first 200k tokens
2. **Plateau around 27-28%**: Performance stabilized after ~1M tokens
3. **Oracle gap**: ~2% gap between train and oracle suggests W_future prediction is reasonable but not perfect
4. **Weight saturation**: Both matrices hit their caps early and maintained them throughout
5. **Generation quality**: Text is incoherent, capturing local patterns but lacking global coherence - expected for this simple sparse linear architecture
