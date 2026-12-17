# IMDb Sentiment Classification with PyTorch

How can a transformer classify English-language film reviews as positive or negative? This project documents a Colab inference demo and a companion IMDb fine-tuning experiment with a custom PyTorch training loop.

| Notebook | What to look for |
| --- | --- |
| [Sentiment.ipynb](Sentiment.ipynb) | Saved IMDb class counts and two predictions on the same sentence |
| [Sentiment_Training.ipynb](Sentiment_Training.ipynb) | An IMDb fine-tuning workflow with a custom dataset, classifier, training loop, and evaluation |

## Data

Each labeled IMDb record is an English-language movie review with a binary label. The source provides 25,000 labeled reviews in each official split. The saved training preview contains 12,500 negative and 12,500 positive reviews. The fine-tuning notebook samples 6,000 reviews from the official training split and 1,500 from the official test split, balanced by label. The code uses the latter sample for both validation and reporting. [Stanford IMDb dataset card](https://huggingface.co/datasets/stanfordnlp/imdb)

## Saved results

Both demo cells evaluated the sentence “I fell asleep because I was so bored.”

| Classifier | Saved prediction | Model score |
| --- | --- | ---: |
| BERT encoder with a randomly initialized classification head | Positive | 55.29% |
| Hugging Face DistilBERT checkpoint fine-tuned on SST-2 | Negative | 99.97% |

The first row records the behavior of an untrained classification head. The second row demonstrates inference with a model supplied by Hugging Face. Both percentages describe individual predictions. The fine-tuning notebook has no saved IMDb evaluation metrics. [SST-2 checkpoint model card](https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english)

![Saved Colab prediction for the example sentence](Screenshot%20%281624%29.png)

## Fine-tuning design

1. Tokenize reviews to a maximum sequence length of 128 tokens and batch them with a PyTorch `DataLoader`.
2. Read the DistilBERT representation at the first token and apply dropout and a two-class linear head.
3. Measure the accuracy of the initial head, then fine-tune the encoder and head for one epoch using AdamW, cross-entropy, and gradient clipping.
4. Report accuracy, precision, recall, F1, ROC-AUC, and a confusion matrix on the evaluation sample.

Long reviews are truncated, so the classifier can miss evidence near the end. To report performance after tuning, take validation examples from the official training split and reserve the official test split for final evaluation. A single example gives no estimate of generalization or score calibration.

## Open or rerun

- **Read the evidence.** Open [the saved demo notebook](Sentiment.ipynb) on GitHub. The screenshot provides a static view of the pretrained model's prediction.
- **Repeat the demo.** Open the notebook in Google Colab, run its setup cell, then run the SST-2 checkpoint section and enter an English sentence. The setup downloads packages and the inference cell downloads model files.
- **Run the IMDb experiment.** Open [the training notebook](Sentiment_Training.ipynb) in Colab, select a GPU runtime, and run it from top to bottom. The setup installs dependencies and the data cell fetches IMDb. The evaluation cell prints the metrics, and the final inference cell evaluates three example sentences with the in-memory model.
