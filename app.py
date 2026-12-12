import os

# Hugging Face ZeroGPU: `spaces` must be imported before torch touches CUDA.
# Locally (no `spaces` package) the decorator is a no-op.
try:
    import spaces
    gpu = spaces.GPU
except ImportError:
    def gpu(fn):
        return fn

import gradio as gr
import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel, AutoTokenizer

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_NAME = "distilgpt2"

# ── Same architecture as the notebook ──────────────────────
class AttentionPooling(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1)
        )
        self.dropout = nn.Dropout(0.1)

    def forward(self, hidden_states, attention_mask):
        scores = self.attention(hidden_states).squeeze(-1)
        scores = scores.masked_fill(~attention_mask.bool(), torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores.float(), dim=1).type_as(scores)
        weights = self.dropout(weights)
        pooled = torch.sum(hidden_states * weights.unsqueeze(-1), dim=1)
        return pooled


class ImprovedSentimentClassifier(nn.Module):
    def __init__(self, model_name, num_labels, use_lora=False, freeze_base=False):
        super().__init__()
        self.config = AutoConfig.from_pretrained(model_name)
        self.encoder = AutoModel.from_pretrained(model_name)
        self.encoder.config.pad_token_id = self.encoder.config.eos_token_id
        self.encoder.config.use_cache = False

        if freeze_base:
            for p in self.encoder.parameters():
                p.requires_grad = False

        if use_lora:
            from peft import LoraConfig, TaskType, get_peft_model
            lora_config = LoraConfig(
                r=16, lora_alpha=32, target_modules=['c_attn', 'c_proj'],
                lora_dropout=0.1, bias='none', task_type=TaskType.SEQ_CLS
            )
            self.encoder = get_peft_model(self.encoder, lora_config)

        H = self.config.hidden_size
        self.pooler = AttentionPooling(H)
        self.norm = nn.LayerNorm(H)
        self.dropout = nn.Dropout(0.3)
        self.classifier = nn.Sequential(
            nn.Linear(H, 512), nn.ReLU(), nn.Dropout(0.3), nn.Linear(512, num_labels)
        )

    def forward(self, input_ids, attention_mask):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        hidden_states = outputs.last_hidden_state
        attn_pooled = self.pooler(hidden_states, attention_mask)
        mask_sum = attention_mask.sum(dim=1, keepdim=True).clamp(min=1e-9)
        mean_pooled = (hidden_states * attention_mask.unsqueeze(-1)).sum(dim=1) / mask_sum
        pooled = 0.8 * attn_pooled + 0.2 * mean_pooled
        pooled = self.norm(pooled)
        pooled = self.dropout(pooled)
        return self.classifier(pooled)


# ── Load tokenizer (shared across both tasks) ──────────────
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
tokenizer.pad_token = tokenizer.eos_token

SST5_LABELS = ['Very Negative', 'Negative', 'Neutral', 'Positive', 'Very Positive']
IMDB_LABELS = ['Negative', 'Positive']

# ── Load your trained LoRA student models ──────────────────
# The checkpoints hold only the trained weights (LoRA adapters + pooling/classifier
# head, ~7 MB). The frozen DistilGPT-2 weights come from the Hugging Face Hub.
# The full training checkpoints (best_Student_*.pt, ~350 MB) still work too.
def load_student(num_labels, slim_path, full_path):
    model = ImprovedSentimentClassifier(MODEL_NAME, num_labels=num_labels, use_lora=True)
    path = slim_path if os.path.exists(slim_path) else full_path
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing model weights: {slim_path}")
    state = torch.load(path, map_location="cpu", weights_only=False)["model_state_dict"]
    missing, unexpected = model.load_state_dict(state, strict=False)
    bad = [k for k in missing if "lora_" in k or not k.startswith("encoder.")]
    if bad or unexpected:
        raise RuntimeError(f"Checkpoint mismatch in {path}: missing={bad[:5]} unexpected={unexpected[:5]}")
    print(f"[INFO] Loaded {path}")
    return model.to(DEVICE).eval()


sst_model = load_student(5, "student_sst_lora.pt", "best_Student_SST.pt")
imdb_model = load_student(2, "student_imdb_lora.pt", "best_Student_IMDB.pt")


@gpu
@torch.no_grad()
def predict(text, task):
    model = sst_model if task == "Movie Review (5-class)" else imdb_model
    labels = SST5_LABELS if task == "Movie Review (5-class)" else IMDB_LABELS
    if not text or not text.strip():
        return {}

    enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=256, padding=True)
    input_ids = enc["input_ids"].to(DEVICE)
    attention_mask = enc["attention_mask"].to(DEVICE)

    logits = model(input_ids, attention_mask)
    probs = torch.softmax(logits, dim=-1).squeeze().cpu().numpy()

    return {label: float(p) for label, p in zip(labels, probs)}


demo = gr.Interface(
    fn=predict,
    inputs=[
        gr.Textbox(label="Enter a movie review", lines=4,
                    placeholder="e.g. This film was an absolute masterpiece..."),
        gr.Radio(["Movie Review (5-class)", "Movie Review (Positive/Negative)"],
                  label="Classification type", value="Movie Review (5-class)"),
    ],
    outputs=gr.Label(label="Predicted Sentiment"),
    title="Efficient Sentiment Classification (LoRA + Knowledge Distillation)",
    description=(
        "A GPT-2-based sentiment classifier fine-tuned with LoRA and distilled "
        "from a larger teacher model — 97.85% fewer trainable parameters while "
        "retaining 96.9% of the teacher's Macro F1 score."
    ),
    examples=[
        ["This film is an absolute masterpiece. Every scene is breathtaking.", "Movie Review (5-class)"],
        ["Dull, predictable, and painfully long.", "Movie Review (Positive/Negative)"],
    ],
)

if __name__ == "__main__":
    demo.launch()
