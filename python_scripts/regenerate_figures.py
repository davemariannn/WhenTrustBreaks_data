#!/usr/bin/env python3
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
from wordcloud import WordCloud, STOPWORDS
import warnings

warnings.filterwarnings('ignore')

plt.rcParams["figure.dpi"] = 300
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["font.size"] = 10
sns.set_theme(style="whitegrid")

CSV = "working_papers/clean_reviews_translated.csv"
TRIGGER_DATE = "2024-08-06"

df = pd.read_csv(CSV)
df["date"] = pd.to_datetime(df["date"])

df["month"] = df["date"].dt.to_period("M").astype(str)
monthly = df.groupby("month").agg(
    review_count=("id", "count"),
    positive_rate=("recommended", lambda x: (x == 1).mean()),
    neg_sentiment=("ai_sentiment_simple", lambda x: (x == "negative").mean()),
    pos_sentiment=("ai_sentiment_simple", lambda x: (x == "positive").mean()),
    neutral_sentiment=("ai_sentiment_simple", lambda x: (x == "neutral").mean())
).reset_index()
monthly["month_dt"] = pd.to_datetime(monthly["month"] + "-01")
monthly["consensus"] = 1 - (monthly["positive_rate"] * (1 - monthly["positive_rate"]))

for col in ["consensus", "neg_sentiment", "pos_sentiment", "neutral_sentiment"]:
    monthly[f"{col}_ma3"] = monthly[col].rolling(3, min_periods=1).mean()

keywords = ["developer", "dev", "refund", "drama", "controversy", "update", "story"]
for kw in keywords:
    monthly[f"kw_{kw}"] = monthly["month"].apply(
        lambda m: df[df["month"] == m]["review_text"].str.lower().str.contains(kw, regex=False).sum()
    )
for kw in keywords:
    monthly[f"kw_{kw}"] = monthly[f"kw_{kw}"] / monthly["review_count"] * 100
    monthly[f"kw_{kw}"] = monthly[f"kw_{kw}"].fillna(0)
    monthly[f"kw_{kw}_ma3"] = monthly[f"kw_{kw}"].rolling(3, min_periods=1).mean()

fig, ax = plt.subplots(1, 1, figsize=(8, 4))
ax.bar(monthly["month_dt"], monthly["review_count"],
       width=20, color="#2E86AB", edgecolor="white", linewidth=0.5)
ax.axvline(pd.Timestamp(TRIGGER_DATE), color="red", linestyle="--", alpha=0.7,
           label="Trigger event (6 Aug 2024)")
ax.set_title("Figure 1: Review Volume Over Time", fontsize=11, fontweight="bold")
ax.set_xlabel("Date")
ax.set_ylabel("Number of Reviews")
ax.xaxis.set_major_locator(mdates.YearLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
ax.legend()
ax.grid(True, alpha=0.3, axis="y")
plt.tight_layout()
plt.savefig("figures/fig1_volume_timeseries.png", dpi=300, bbox_inches="tight")
plt.close()

fig, ax = plt.subplots(1, 1, figsize=(6, 5))
period_order = ["Pre-controversy", "Post-controversy"]
period_stats = []
for p in period_order:
    subset = df[df["period"] == p]
    if len(subset) > 0:
        pos_rate = (subset["recommended"] == 1).mean() * 100
        n = len(subset)
        se = np.sqrt(pos_rate / 100 * (1 - pos_rate / 100) / n) * 100
        period_stats.append({"period": p, "rate": pos_rate, "se": 1.96 * se})
plot_df = pd.DataFrame(period_stats)
colors = ["#2E86AB", "#D81159"]
ax.bar(plot_df["period"], plot_df["rate"], yerr=plot_df["se"],
       color=colors, capsize=5, edgecolor="black", width=0.5)
ax.set_title("Figure 2: Recommendation Rate by Period", fontsize=11, fontweight="bold")
ax.set_ylabel("Positive Recommendation Rate (%)")
ax.set_ylim([0, 100])
ax.grid(True, alpha=0.3, axis='y')
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig("figures/fig2_recommendation_by_period.png", dpi=300, bbox_inches="tight")
plt.close()

fig, ax = plt.subplots(1, 1, figsize=(8, 4))
ax.plot(monthly["month_dt"], monthly["consensus_ma3"],
        color="#D81159", linewidth=2)
ax.fill_between(monthly["month_dt"], monthly["consensus_ma3"],
                alpha=0.3, color="#D81159")
ax.axvline(pd.Timestamp(TRIGGER_DATE), color="gray", linestyle="--", alpha=0.7,
           label="Trigger event (6 Aug 2024)")
ax.set_title("Figure 3: Consensus Metric Over Time (3-Month Rolling Average)",
             fontsize=11, fontweight="bold")
ax.set_xlabel("Date")
ax.set_ylabel("Consensus Metric (0.75–1.0)")
ax.set_ylim([0.7, 1.02])
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=True)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("figures/fig3_consensus_metric.png", dpi=300, bbox_inches="tight")
plt.close()

fig, ax = plt.subplots(1, 1, figsize=(8, 4))
ax.plot(monthly["month_dt"], monthly["pos_sentiment_ma3"],
        color="#2E86AB", linewidth=2, label="Positive")
ax.plot(monthly["month_dt"], monthly["neg_sentiment_ma3"],
        color="#D81159", linewidth=2, label="Negative")
ax.plot(monthly["month_dt"], monthly["neutral_sentiment_ma3"],
        color="#F4A261", linewidth=2, label="Neutral")
ax.axvline(pd.Timestamp(TRIGGER_DATE), color="gray", linestyle="--", alpha=0.7,
           label="Trigger event")
ax.set_title("Figure 4: AI-Sentiment Time Series (3-Month Rolling Average)",
             fontsize=11, fontweight="bold")
ax.set_xlabel("Date")
ax.set_ylabel("Proportion of Reviews")
ax.set_ylim([0, 1.0])
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=4, frameon=True)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("figures/fig4_sentiment_timeseries.png", dpi=300, bbox_inches="tight")
plt.close()

fig, ax = plt.subplots(1, 1, figsize=(8, 5))
keywords_to_plot = ["developer", "refund", "drama", "update"]
colors_kw = ["#2E86AB", "#D81159", "#8F2D56", "#F4A261"]
for kw, color in zip(keywords_to_plot, colors_kw):
    ax.plot(monthly["month_dt"], monthly[f"kw_{kw}_ma3"],
            label=kw, color=color, linewidth=2)
ax.axvline(pd.Timestamp(TRIGGER_DATE), color="gray", linestyle="--", alpha=0.5)
ax.set_title("Figure 5: Keyword Frequency Over Time (3-Month Rolling Average)",
             fontsize=11, fontweight="bold")
ax.set_xlabel("Date")
ax.set_ylabel("Reviews Containing Keyword (per 100 reviews)")
ax.set_ylim([0, 50])
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("figures/fig5_keyword_frequency.png", dpi=300, bbox_inches="tight")
plt.close()

post_reviews = df[df["period"] == "Post-controversy"]["review_text"].dropna()
text = " ".join(post_reviews.tolist())
stopwords = STOPWORDS.union(set([
    "game", "play", "played", "one", "will", "get", "like", "just",
    "really", "even", "also", "well", "much", "many"
]))
wordcloud = WordCloud(
    width=1000, height=600, background_color="white",
    max_words=100, colormap="viridis", stopwords=stopwords
).generate(text)
fig, ax = plt.subplots(1, 1, figsize=(10, 6))
ax.imshow(wordcloud, interpolation="bilinear")
ax.axis("off")
ax.set_title("Figure 6: Word Cloud (Post-Controversy Period)",
             fontsize=11, fontweight="bold", pad=20)
plt.tight_layout()
plt.savefig("figures/fig6_wordcloud_post.png", dpi=300, bbox_inches="tight")
plt.close()
