
# ==========================================
# Step 1: Import Required Libraries
# ==========================================

from datasets import load_dataset
import pandas as pd
from sklearn.model_selection import train_test_split

from config import (
    SEED,
    SAMPLES_PER_CLASS,
    DATASET_NAME,
    DATA_DIR,
    TEST_SIZE
)



# ==========================================
# Step 2: Download Amazon Reviews Dataset
# ==========================================

print("Loading Amazon Reviews Polarity dataset...")

dataset = load_dataset(
    DATASET_NAME,
    split="train",
    streaming=True
)

print("Dataset loaded successfully!")


# ==========================================
# Step 3: Select Balanced Reviews
# ==========================================

rows = {
    0: [],
    1: []
}

seen = set()

for review in dataset.shuffle(seed=SEED, buffer_size=10000):

    text = review["content"].strip()
    label = review["label"]

    # Skip blank reviews and duplicate reviews
    if not text or text in seen:
        continue

    # Select 1,000 reviews from each class
    if len(rows[label]) < SAMPLES_PER_CLASS:

        rows[label].append({
            "text": text,
            "label": label
        })

        seen.add(text)

    # Stop when both classes have 1,000 reviews
    if all(len(rows[i]) == SAMPLES_PER_CLASS for i in [0, 1]):
        break


print("Negative reviews:", len(rows[0]))
print("Positive reviews:", len(rows[1]))


# ==========================================
# Step 4: Create DataFrame
# ==========================================

df = pd.DataFrame(
    rows[0] + rows[1]
)

print("\nDataset Overview:")
print(df.head())

print("\nDataset Shape:", df.shape)

print("\nClass Distribution:")
print(df["label"].value_counts())


# ==========================================
# Step 5: Split Training and Testing Data
# ==========================================

train_df, test_df = train_test_split(
    df,
    test_size=TEST_SIZE,
    stratify=df["label"],
    random_state=SEED
)

print("\nTraining Dataset:", train_df.shape)
print("Testing Dataset:", test_df.shape)

print("\nTraining Class Distribution:")
print(train_df["label"].value_counts())

print("\nTesting Class Distribution:")
print(test_df["label"].value_counts())


# ==========================================
# Step 6: Save Training and Testing Data
# ==========================================

DATA_DIR.mkdir(parents=True, exist_ok=True)

train_df.to_csv(
    DATA_DIR / "train.csv",
    index=False
)

test_df.to_csv(
    DATA_DIR / "test.csv",
    index=False
)

print("\nDataset files saved successfully!")
print("Training file:", DATA_DIR / "train.csv")
print("Testing file:", DATA_DIR / "test.csv")


# ==========================================
# Step 7: Validate Dataset
# ==========================================

assert len(df) == 2000
assert len(train_df) == 1500
assert len(test_df) == 500

assert train_df["label"].value_counts().to_dict() == {0: 750, 1: 750}
assert test_df["label"].value_counts().to_dict() == {0: 250, 1: 250}

print("\nAll validation checks passed!")
