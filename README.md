# LLMOps Assignment 2: ModelOps

Assignment 2 builds on PromptOps from Assignment 1 by adapting a lightweight Hugging Face language model with parameter-efficient LoRA fine-tuning.

## Objective

You will build the workflow:

```text
Dataset -> Prepare -> Tokenize -> Fine-Tune -> Save Model -> Evaluate -> Compare
```

The task is software issue classification using a small labeled dataset. The instructor-selected starter model is configured as `sshleifer/tiny-gpt2` in `src/config.py`. Do not replace it unless instructed.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
make install
```

## Test-Driven Workflow

Start by running the tests. The starter repository intentionally contains real failing tests because many functions contain `# TODO: STUDENT IMPLEMENT` placeholders.

```bash
make test
```

Then:

1. Read each failing test.
2. Find the associated TODO in `src/`.
3. Ask GitHub Copilot to explain or implement the missing behavior.
4. Implement and review the code.
5. Run `make test` again.
6. Run linting and the complete check.

Unit tests use small fakes and mocks where possible. They should not download a model or perform a training run.

## Required Commands

```bash
make install
make test
make lint
make check
make train
make evaluate
```

Run `make check` before submitting. All tests and Ruff checks must pass.

## Assignment Tasks

Complete the TODOs in:

- `src/config.py`: return training settings.
- `src/data.py`: load, validate, and tokenize examples.
- `src/model.py`: load the model and tokenizer, configure PEFT/LoRA, and prepare the model.
- `src/train.py`: create a Trainer, run training, and save adapter artifacts.
- `src/evaluate.py`: load the adapter, predict labels, and calculate evaluation results.
- `tests/`: complete or improve the tests marked with TODOs as part of your engineering work.

Use LoRA/PEFT rather than full-model fine-tuning. Keep the dataset and training settings small enough for modest hardware.

## Evaluation Report

Measured with `make train` followed by `make evaluate` on the six examples in
`data/test.json`, using the starter model `sshleifer/tiny-gpt2`.

```text
Base Model
Accuracy: 0%

Fine-Tuned Model
Accuracy: 0%
```

Training ran 3 steps over 6 examples for 1 epoch. LoRA on the fused `c_attn`
projection left 128 of 102,842 parameters trainable (0.12%), and the training
loss stayed flat at about 10.81 (10.8124, 10.8134, 10.8134).

1. Did fine-tuning improve the results?

No. Both models scored 0/6, and the fine-tuned model returned exactly the same
six predictions as the base model, so the adapter changed nothing measurable.
The predictions were words such as "stairs" and "factors" rather than any of
the six category names, so the model never produced a valid label at all.

2. Which examples were difficult?

All six were, because none produced a label from the allowed set. The only
visible pattern is that the two examples mentioning a user or a database were
answered "factors" while the other four were answered "stairs", which tracks
surface wording rather than meaning. Per-class difficulty cannot be ranked from
a run where every class scores zero.

3. What effect did the training data have?

Very little. Six examples with one example per class give no repeated signal
for any label, and one epoch over a batch size of 2 is only three optimizer
steps. The near-constant loss shows the 128 trainable parameters barely moved,
which matches the unchanged predictions.

4. What would you change in the dataset?

Add many more examples per label, with varied phrasing for the same category,
so each class is seen repeatedly. Keep the classes balanced, hold out a
separate validation split instead of testing on six examples, and add the
confusable cases on purpose, such as a timeout that is a configuration problem
versus a networking problem. Scoring would also be fairer if generation were
constrained to the six label strings.

5. What are the limitations of this experiment?

`sshleifer/tiny-gpt2` is a tiny test checkpoint (about 2.5 MB) that was never
trained to follow instructions or to classify, so it cannot do this task
whatever the adapter learns; the model, not the pipeline, is the limiting
factor. The run is also a single seed with no variance analysis, a 6/6
train-test split, one epoch, and greedy decoding, and accuracy is judged by an
exact match on the first generated word. The result shows that the ModelOps
workflow runs end to end, not that LoRA is ineffective.

## Copilot Policy

GitHub Copilot may help explain Hugging Face, datasets, PEFT/LoRA, Trainer, test failures, and Ruff errors. You remain responsible for reviewing, understanding, and validating the generated code.
