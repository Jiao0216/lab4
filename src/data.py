"""Dataset loading, preparation, and tokenization helpers."""

import json

from . import config

PROMPT_TEMPLATE = "Classify the software issue.\nIssue: {text}\nCategory:"


def build_prompt(text):
    """Return the inference prompt used for one issue text."""
    return PROMPT_TEMPLATE.format(text=text)


def load_dataset(path):
    """Load a JSON list of labeled issue examples."""
    with open(path, encoding="utf-8") as handle:
        raw_examples = json.load(handle)
    if not isinstance(raw_examples, list):
        raise ValueError(f"{path} must contain a JSON list of examples")
    return [prepare_example(example) for example in raw_examples]


def prepare_example(example):
    """Validate and normalize one issue example."""
    if not isinstance(example, dict):
        raise ValueError("example must be a dict with 'text' and 'label' keys")

    text = example.get("text")
    label = example.get("label")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("example['text'] must be a non-empty string")
    if not isinstance(label, str) or not label.strip():
        raise ValueError("example['label'] must be a non-empty string")

    return {"text": text.strip(), "label": label.strip().lower()}


def tokenize_dataset(dataset, tokenizer, max_length=config.MAX_LENGTH):
    """Tokenize prepared examples with a Hugging Face tokenizer."""
    tokenized = []
    for example in dataset:
        example = prepare_example(example)
        # The model is a causal LM, so the label is part of the training text.
        training_text = f"{build_prompt(example['text'])} {example['label']}"
        encoded = tokenizer(
            training_text,
            truncation=True,
            max_length=max_length,
            padding="max_length",
        )
        features = dict(encoded)
        features["labels"] = list(features["input_ids"])
        tokenized.append(features)
    return tokenized
