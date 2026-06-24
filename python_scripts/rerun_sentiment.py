#!/usr/bin/env python3
import pandas as pd
import numpy as np
import warnings
import torch
from transformers import pipeline
from datetime import datetime

warnings.filterwarnings('ignore')

CSV_PATH = "working_papers/clean_reviews_translated.csv"
OUTPUT_CSV = "working_papers/clean_reviews_translated.csv"
COMPARISON_LOG = "working_papers/sentiment_comparison.txt"

df = pd.read_csv(CSV_PATH)
print(f"Loaded {len(df)} reviews")
print(f"Columns: {list(df.columns)}")

old_sentiment = df["ai_sentiment_simple"].copy() if "ai_sentiment_simple" in df.columns else None
old_ai_label = df["ai_sentiment"].copy() if "ai_sentiment" in df.columns else None
old_confidence = df["ai_confidence"].copy() if "ai_confidence" in df.columns else None

print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")

sentiment_pipeline = pipeline(
    "sentiment-analysis",
    model="cardiffnlp/twitter-roberta-base-sentiment-latest",
    tokenizer="cardiffnlp/twitter-roberta-base-sentiment-latest",
    device=0 if torch.cuda.is_available() else -1,
    truncation=True,
    padding=True,
    max_length=512
)

def batch_sentiment(texts, batch_size=32):
    results = []
    total = len(texts)
    for i in range(0, total, batch_size):
        batch = texts[i:i + batch_size]
        batch = [str(t) if t and str(t) != 'nan' else "" for t in batch]
        try:
            preds = sentiment_pipeline(batch)
            results.extend(preds)
        except Exception as e:
            print(f"Error in batch {i // batch_size + 1}: {e}")
            results.extend([{"label": "ERROR", "score": 0.0}] * len(batch))
        if (i // batch_size + 1) % 20 == 0:
            print(f"  Processed {min(i + batch_size, total)}/{total} reviews...")
    return results

texts_to_analyze = df["review_text"].fillna("").values
sentiment_results = batch_sentiment(texts_to_analyze)

df["ai_sentiment"] = [r["label"] for r in sentiment_results]
df["ai_confidence"] = [r["score"] for r in sentiment_results]

sentiment_map = {"positive": "positive", "negative": "negative", "neutral": "neutral", "ERROR": "error"}
df["ai_sentiment_simple"] = df["ai_sentiment"].map(sentiment_map).fillna("other")

df["steam_sentiment"] = df["recommended"].map({1: "positive", 0: "negative"})
df["disagreement"] = df["ai_sentiment_simple"] != df["steam_sentiment"]

print(df["ai_sentiment_simple"].value_counts())
print(df.groupby(["period", "ai_sentiment_simple"]).size().unstack(fill_value=0))
print(f"Disagreement rate: {df['disagreement'].mean() * 100:.1f}%")

if old_sentiment is not None:
    comparison = pd.crosstab(old_sentiment, df["ai_sentiment_simple"],
                             margins=True, margins_name="Total")
    print(comparison)
    changed = (old_sentiment != df["ai_sentiment_simple"]).sum()
    total = len(df)
    print(f"Changed: {changed}/{total} ({changed / total * 100:.2f}%)")

    with open(COMPARISON_LOG, "w") as f:
        f.write(f"Sentiment Comparison Report - {datetime.now()}\n")
        f.write(f"Total reviews: {total}\n")
        f.write(f"Changed: {changed}/{total} ({changed / total * 100:.2f}%)\n\n")
        f.write("OLD sentiment by period:\n")
        for period in ["Pre-controversy", "Post-controversy"]:
            sub_old = old_sentiment[df["period"] == period]
            counts = sub_old.value_counts()
            pcts = sub_old.value_counts(normalize=True).mul(100).round(1)
            f.write(f"  {period}: {counts.to_dict()} ({pcts.to_dict()}%)\n")
        f.write("\nNEW sentiment by period:\n")
        for period in ["Pre-controversy", "Post-controversy"]:
            sub = df[df["period"] == period]
            counts = sub["ai_sentiment_simple"].value_counts()
            pcts = sub["ai_sentiment_simple"].value_counts(normalize=True).mul(100).round(1)
            f.write(f"  {period}: {counts.to_dict()} ({pcts.to_dict()}%)\n")
        f.write("\nComparison matrix:\n")
        f.write(str(comparison) + "\n")
        changed_mask = old_sentiment != df["ai_sentiment_simple"]
        changed_df = df[changed_mask][["id", "period", "ai_sentiment_simple"]].copy()
        changed_df["old_sentiment"] = old_sentiment[changed_mask]
        f.write(f"\nReviews that changed:\n")
        for _, row in changed_df.iterrows():
            f.write(f"  ID={row['id']} | {row['period']} | {row['old_sentiment']} \u2192 {row['ai_sentiment_simple']}\n")

for period in ["Pre-controversy", "Post-controversy"]:
    sub = df[df["period"] == period]
    p_positive = (sub["recommended"] == 1).mean()
    consensus = 1 - (p_positive * (1 - p_positive))
    print(f"  {period}: p_pos={p_positive:.3f}, consensus={consensus:.3f}")

for period in ["Pre-controversy", "Post-controversy"]:
    sub = df[df["period"] == period]
    pos_rate = (sub["recommended"] == 1).mean() * 100
    print(f"  {period}: {pos_rate:.1f}% positive ({sub['recommended'].sum()}/{len(sub)})")

df.to_csv(OUTPUT_CSV, index=False)
print(f"Saved to {OUTPUT_CSV}")
