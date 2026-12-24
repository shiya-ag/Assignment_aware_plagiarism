"""Stage 0.  Run on a GPU (Colab / Kaggle):  pip install transformers datasets accelerate scikit-learn pandas"""
import numpy as np, pandas as pd, torch
from datasets import Dataset
from sklearn.metrics import precision_recall_fscore_support
from sklearn.model_selection import GroupShuffleSplit
from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments

MODEL = "microsoft/codebert-base"
df = pd.read_csv("pairs.csv")
# split by PROBLEM so test problems were never seen in training
tr_i, te_i = next(GroupShuffleSplit(test_size=0.2, random_state=0).split(df, groups=df["problem"]))
train, test = df.iloc[tr_i], df.iloc[te_i].reset_index(drop=True)

tok = AutoTokenizer.from_pretrained(MODEL)
enc = lambda b: tok(b["code_a"], b["code_b"], truncation=True, max_length=512, padding="max_length")
mk = lambda d: Dataset.from_pandas(d[["code_a", "code_b", "label"]]).map(enc, batched=True)

def metrics(p):
    pred = p.predictions.argmax(-1)
    pr, rc, f1, _ = precision_recall_fscore_support(p.label_ids, pred, average="binary", zero_division=0)
    return dict(precision=pr, recall=rc, f1=f1)

model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=2)
args = TrainingArguments("out", num_train_epochs=3, per_device_train_batch_size=8, gradient_accumulation_steps=2,
                         learning_rate=2e-5, fp16=torch.cuda.is_available(), save_strategy="no", report_to="none")
trainer = Trainer(model=model, args=args, train_dataset=mk(train), eval_dataset=mk(test), compute_metrics=metrics)
trainer.train()

pred = trainer.predict(mk(test)).predictions.argmax(-1)
hard = (test["kind"] == "hard_negative").values
pos = (test["kind"] == "positive").values
print("FALSE-POSITIVE RATE on hard negatives:", (pred[hard] == 1).mean())   # your primary metric
print("RECALL on transformed copies:        ", (pred[pos] == 1).mean())
trainer.save_model("codebert-hardneg")
