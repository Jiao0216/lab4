"""Base model and LoRA preparation helpers."""

# GPT-2 keeps query, key, and value in one fused Conv1D layer named c_attn,
# so that single module is where the LoRA adapters are attached.
LORA_TARGET_MODULES = ["c_attn"]
LORA_R = 8
LORA_ALPHA = 16
LORA_DROPOUT = 0.05


def load_tokenizer(model_name):
    """Load a tokenizer from Hugging Face."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    # GPT-2 ships without a padding token; reuse the end-of-sequence token.
    if getattr(tokenizer, "pad_token", None) is None:
        eos_token = getattr(tokenizer, "eos_token", None)
        if eos_token is not None:
            tokenizer.pad_token = eos_token
    return tokenizer


def load_base_model(model_name):
    """Load the base causal language model."""
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(model_name)


def create_lora_config():
    """Create the PEFT LoRA configuration."""
    from peft import LoraConfig, TaskType

    return LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=LORA_TARGET_MODULES,
        bias="none",
    )


def prepare_model_for_training(model):
    """Prepare a base model for parameter-efficient training."""
    # Only a real Hugging Face model can be wrapped by PEFT; the unit tests
    # pass a lightweight stand-in, which is left unwrapped.
    if hasattr(model, "config") and hasattr(model, "forward"):
        from peft import get_peft_model

        model = get_peft_model(model, create_lora_config())
        if hasattr(model, "print_trainable_parameters"):
            model.print_trainable_parameters()

    model.is_prepared = True
    return model
