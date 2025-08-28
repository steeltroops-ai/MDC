import pandas as pd

# Load and analyze the training data
df = pd.read_csv('train_labels.csv')

print("=== KAGGLE COMPETITION DATA ANALYSIS ===")
print()
print("Dataset Overview:")
print(f"Total samples: {len(df)}")
print(f"Unique articles: {df['article_id'].nunique()}")
print(f"Unique datasets: {df['dataset_id'].nunique()}")
print()

print("Class Distribution:")
class_counts = df['type'].value_counts()
print(class_counts)
print()

print("Class Percentages:")
class_percentages = df['type'].value_counts(normalize=True) * 100
print(class_percentages)
print()

print("Sample data:")
print(df.head(10))
print()

print("Dataset ID patterns:")
print("DOI patterns:", df['dataset_id'].str.contains('doi.org', na=False).sum())
print("Dryad patterns:", df['dataset_id'].str.contains('dryad', na=False).sum())
print("Zenodo patterns:", df['dataset_id'].str.contains('zenodo', na=False).sum())
print("Other patterns:", len(df) - df['dataset_id'].str.contains('doi.org|dryad|zenodo', na=False).sum())
