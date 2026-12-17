"""Evaluation helpers for base and fine-tuned models."""

import os

from . import config
from .data import build_prompt, load_dataset
from .model import load_base_model, load_tokenizer


def load_finetuned_model(model_name, adapter_path):
    """Load a base model with a saved PEFT adapter."""
    from peft import PeftModel

    if not os.path.isdir(adapter_path):
        raise FileNotFoundError(
            f"No adapter found at {adapter_path}. Run 'make train' first."
        )

    tokenizer = load_tokenizer(adapter_path)
    model = PeftModel.from_pretrained(load_base_model(model_name), adapter_path)
    model.eval()
    return model, tokenizer


def predict(model, tokenizer, text, max_new_tokens=8):
    """Generate a label prediction for one issue."""
    prompt = build_prompt(text)
    inputs = tokenizer(prompt, return_tensors="pt")
    output_ids = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
    )
    decoded = tokenizer.decode(output_ids[0], skip_special_tokens=True)

    # Keep only the text the model added after the prompt.
    completion = decoded[len(prompt):] if decoded.startswith(prompt) else decoded
    if "Category:" in completion:
        completion = completion.split("Category:")[-1]

    words = completion.strip().split()
    return words[0].strip(".,:;").lower() if words else ""


def evaluate_model(model, tokenizer, test_data):
    """Calculate total examples, correct predictions, and accuracy."""
    predictions = []
    correct_predictions = 0

    for example in test_data:
        expected = example["label"].strip().lower()
        try:
            predicted = predict(model, tokenizer, example["text"])
        except Exception:
            # A model that cannot answer scores the example as incorrect.
            predicted = ""
        is_correct = predicted == expected
        correct_predictions += int(is_correct)
        predictions.append(
            {
                "text": example["text"],
                "expected": expected,
                "predicted": predicted,
                "correct": is_correct,
            }
        )

    total_examples = len(test_data)
    accuracy = correct_predictions / total_examples if total_examples else 0.0
    return {
        "total_examples": total_examples,
        "correct_predictions": correct_predictions,
        "accuracy": accuracy,
        "predictions": predictions,
    }


def report(name, result):
    """Print one evaluation result."""
    print(f"\n{name}")
    print(
        f"Accuracy: {result['accuracy']:.0%} "
        f"({result['correct_predictions']}/{result['total_examples']})"
    )
    for prediction in result["predictions"]:
        mark = "ok  " if prediction["correct"] else "wrong"
        print(
            f"  [{mark}] expected={prediction['expected']} "
            f"predicted={prediction['predicted'] or '(none)'} "
            f"| {prediction['text']}"
        )


def main():
    """Compare the base model with the fine-tuned adapter."""
    test_data = load_dataset(config.TEST_PATH)

    tokenizer = load_tokenizer(config.MODEL_NAME)
    base_model = load_base_model(config.MODEL_NAME)
    report("Base Model", evaluate_model(base_model, tokenizer, test_data))

    model, tuned_tokenizer = load_finetuned_model(
        config.MODEL_NAME, config.OUTPUT_DIR
    )
    report("Fine-Tuned Model", evaluate_model(model, tuned_tokenizer, test_data))


if __name__ == "__main__":
    main()
